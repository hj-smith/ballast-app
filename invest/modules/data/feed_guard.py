"""行情与数据湖公共可靠层：存储态新鲜度递归穿透、两级熔断冷却器、美东夏令时三态时段校验。

设计原则（零外部依赖、线程安全、纯内存/本地状态、多年无人值守自愈）：
1. 存储态新鲜度（Freshness）：将“接口缓存是否命中”与“底层已存储数据是否过时”彻底解耦；
   聚合对象递归穿透所有子项，任何一路过时即把顶层标为 `stale=True`，绝不掩盖局部停更。
2. 两级熔断冷却（FeedCooldownGuard）：
   - Provider 级：遇 HTTP 429 冷却 60s，遇 5xx/超时/断连冷却 20s（带退避重试与抖动）；
   - Symbol 级：单只持续失败标的按 2^n 指数退避（默认 1h -> 6h），成功立即清零，防止坏代码拖垮整批刷新。
3. 美东夏令时三态校验（US Eastern DST）：
   - 显式使用 `ZoneInfo("America/New_York")`（拒绝写死 UTC-5），自动识别夏令时/冬令时；
   - 准确区分 `intraday`（美股盘中实时）、`session_close`（最近已收盘交易日收盘价）与 `stale`（真实过期）。
"""
from __future__ import annotations

import json
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, time as dt_time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

UTC = timezone.utc
BJ = timezone(timedelta(hours=8))
US_EASTERN_TZ = ZoneInfo("America/New_York")
US_REGULAR_OPEN = dt_time(9, 30)
US_REGULAR_CLOSE = dt_time(16, 0)

DEFAULT_PRICE_MAX_AGE_SECONDS = 3600
DEFAULT_RADAR_MAX_AGE_SECONDS = 86400
_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


# ---------------------------------------------------------------------------
# 1. 存储态新鲜度与递归穿透
# ---------------------------------------------------------------------------


def parse_timestamp_utc(value: Any) -> datetime | None:
    """解析 ISO 时间戳 / YYYY-MM-DD / date / datetime 为 aware UTC datetime。"""
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=BJ).astimezone(UTC)
        return value.astimezone(UTC)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, 15, 0, tzinfo=BJ).astimezone(UTC)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
            try:
                d = date.fromisoformat(raw)
                return datetime(d.year, d.month, d.day, 15, 0, tzinfo=BJ).astimezone(UTC)
            except ValueError:
                return None
        cleaned = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        try:
            dt = datetime.fromisoformat(cleaned)
        except ValueError:
            return None
        if dt.tzinfo is None:
            return dt.replace(tzinfo=BJ).astimezone(UTC)
        return dt.astimezone(UTC)
    return None


def freshness_status(
    timestamp: Any,
    max_age_seconds: int = DEFAULT_RADAR_MAX_AGE_SECONDS,
    *,
    now: datetime | None = None,
    explicit_stale: bool | None = None,
) -> dict[str, Any]:
    """计算单个存储时间戳的实时新鲜度状态（与缓存命中无关）。"""
    ref_now = (now or datetime.now(UTC)).astimezone(UTC)
    observed = parse_timestamp_utc(timestamp)
    age_s: float | None = None
    if observed is not None:
        age_s = round((ref_now - observed).total_seconds(), 1)
    max_age = max(1, int(max_age_seconds))
    # 允许 <= 300s 时钟轻微超前（例如收盘日按 15:00 BJ 锚定）
    time_stale = (age_s is None) or (age_s < -300.0) or (age_s > max_age)
    stale = bool(explicit_stale) or time_stale if explicit_stale is not None else time_stale
    return {
        "stale": stale,
        "age_seconds": age_s,
        "max_age_seconds": max_age,
        "observed_at_utc": observed.isoformat().replace("+00:00", "Z") if observed else None,
    }


def decorate_payload_freshness(
    payload: dict[str, Any],
    *,
    max_age_seconds: int = DEFAULT_RADAR_MAX_AGE_SECONDS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """递归装饰聚合载荷的新鲜度：任一子模块过时/不可用，顶层立即穿透 `stale=True` 并列出 `stale_components`。"""
    ref_now = (now or datetime.now(UTC)).astimezone(UTC)
    result = dict(payload)

    if isinstance(result.get("components"), dict):
        decorated_children: dict[str, Any] = {}
        stale_names: list[str] = []
        avail_count = 0
        for name, sub in result["components"].items():
            if isinstance(sub, dict):
                child_max = int(sub.get("max_age_seconds") or max_age_seconds)
                dec = decorate_payload_freshness(sub, max_age_seconds=child_max, now=ref_now)
            else:
                dec = freshness_status(sub, max_age_seconds, now=ref_now)
                dec["available"] = not dec["stale"]
            decorated_children[name] = dec
            if dec.get("available"):
                avail_count += 1
            if dec.get("stale") or not dec.get("available"):
                stale_names.append(str(name))
        result["components"] = decorated_children
        result["available"] = avail_count > 0
        result["stale"] = (not decorated_children) or bool(stale_names)
        result["stale_components"] = stale_names
        result["checked_at_bj"] = ref_now.astimezone(BJ).strftime("%Y-%m-%d %H:%M:%S")
        return result

    ts = (
        result.get("updated_at")
        or result.get("fetched_at_utc")
        or result.get("created_at")
        or result.get("as_of")
        or result.get("snapshot_date")
        or result.get("latest_trading_date")
        or result.get("latest_notice_date")
    )
    explicit_stale = result.get("stale") if isinstance(result.get("stale"), bool) else None
    # 若上游模块自身已给出 explicit_stale（例如按交易日历精确判定），以 explicit_stale 与时间戳校验合并
    st = freshness_status(ts, max_age_seconds, now=ref_now, explicit_stale=explicit_stale)
    result["freshness"] = st
    result["stale"] = st["stale"]
    result["available"] = bool(result.get("available", True)) and (not st["stale"])
    return result


# ---------------------------------------------------------------------------
# 2. 美东夏令时感知 + 美股三态报价校验
# ---------------------------------------------------------------------------


def is_us_market_open(now_utc: datetime | None = None) -> bool:
    """按 America/New_York 真实夏令时规则判断当前是否处于美股常规交易时段（09:30–16:00 ET）。"""
    ref_et = (now_utc or datetime.now(UTC)).astimezone(US_EASTERN_TZ)
    if ref_et.weekday() >= 5:
        return False
    return US_REGULAR_OPEN <= ref_et.time() < US_REGULAR_CLOSE


def last_closed_us_session_date(now_utc: datetime | None = None) -> date:
    """返回美东视角下最近一个已完成收盘的美股交易日（工作日 16:00 ET 之后为当日，否则回退至上一工作日）。"""
    ref_et = (now_utc or datetime.now(UTC)).astimezone(US_EASTERN_TZ)
    if ref_et.weekday() < 5 and ref_et.time() >= US_REGULAR_CLOSE:
        return ref_et.date()
    cand = ref_et.date() - timedelta(days=1)
    while cand.weekday() >= 5:
        cand -= timedelta(days=1)
    return cand


def classify_us_quote_freshness(
    quote_date_or_ts: date | datetime | str | None,
    *,
    now_utc: datetime | None = None,
    intraday_max_age_seconds: int = 900,
    holiday_grace_days: int = 4,
) -> dict[str, Any]:
    """美股/海外指数三态新鲜度校验：`intraday` / `session_close` / `stale`。

    说明：
    - 传入精确 datetime（带时区）且美股开盘中：若距今 <= intraday_max_age_seconds -> `intraday`，否则 `stale`。
    - 传入日期（如腾讯日线 / CBOE 收盘日）或美股休市时段：与美东最近已收盘日比对；
      相等返回 `session_close`；相差在美股法定假期宽限期（默认 4 自然日）内记 `session_close` 并附 `lag_calendar_days`；
      超出宽限期返回 `stale`。
    """
    ref_utc = (now_utc or datetime.now(UTC)).astimezone(UTC)
    ref_et = ref_utc.astimezone(US_EASTERN_TZ)
    market_open = is_us_market_open(ref_utc)
    expected_close_day = last_closed_us_session_date(ref_utc)

    if quote_date_or_ts is None:
        return {
            "state": "stale",
            "stale": True,
            "market_open": market_open,
            "expected_session_date": expected_close_day.isoformat(),
            "quote_date": None,
            "age_seconds": None,
            "et_time": ref_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }

    is_date_only = isinstance(quote_date_or_ts, date) and not isinstance(quote_date_or_ts, datetime)
    if isinstance(quote_date_or_ts, str) and len(quote_date_or_ts.strip()) == 10:
        try:
            quote_date_or_ts = date.fromisoformat(quote_date_or_ts.strip())
            is_date_only = True
        except ValueError:
            pass

    if is_date_only:
        q_day = quote_date_or_ts
        lag_days = (expected_close_day - q_day).days
        # 美股盘中时，日线收盘基准仍应至少追平上一已收盘交易日
        if lag_days <= 0:
            state, stale = "session_close", False
        elif lag_days <= holiday_grace_days:
            state, stale = "session_close", False
        else:
            state, stale = "stale", True
        return {
            "state": state,
            "stale": stale,
            "market_open": market_open,
            "expected_session_date": expected_close_day.isoformat(),
            "quote_date": q_day.isoformat(),
            "lag_calendar_days": lag_days,
            "age_seconds": None,
            "et_time": ref_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }

    obs_utc = parse_timestamp_utc(quote_date_or_ts)
    if obs_utc is None:
        return {
            "state": "stale",
            "stale": True,
            "market_open": market_open,
            "expected_session_date": expected_close_day.isoformat(),
            "quote_date": None,
            "age_seconds": None,
            "et_time": ref_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }

    obs_et = obs_utc.astimezone(US_EASTERN_TZ)
    age_s = round((ref_utc - obs_utc).total_seconds(), 1)
    if market_open:
        if -60.0 <= age_s <= intraday_max_age_seconds:
            state, stale = "intraday", False
        else:
            state, stale = "stale", True
    else:
        lag_days = (expected_close_day - obs_et.date()).days
        if lag_days <= holiday_grace_days and age_s >= -300.0:
            state, stale = "session_close", False
        else:
            state, stale = "stale", True

    return {
        "state": state,
        "stale": stale,
        "market_open": market_open,
        "expected_session_date": expected_close_day.isoformat(),
        "quote_date": obs_et.date().isoformat(),
        "age_seconds": age_s,
        "et_time": ref_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }


# ---------------------------------------------------------------------------
# 3. 两级熔断冷却器（Provider 级 + Symbol 级指数退避）
# ---------------------------------------------------------------------------


class FeedCooldownGuard:
    """线程安全的行情源两级冷却器：防 429 封禁级联 + 防单个坏代码反复拖慢批处理。"""

    def __init__(
        self,
        *,
        rate_limit_cooldown_s: float = 60.0,
        error_cooldown_s: float = 20.0,
        symbol_base_cooldown_s: float = 1800.0,
        symbol_max_cooldown_s: float = 21600.0,
    ) -> None:
        self._lock = threading.Lock()
        self._provider_until: dict[str, tuple[float, str]] = {}
        self._symbol_state: dict[tuple[str, str], dict[str, float]] = {}
        self.rate_limit_cooldown_s = float(rate_limit_cooldown_s)
        self.error_cooldown_s = float(error_cooldown_s)
        self.symbol_base_cooldown_s = float(symbol_base_cooldown_s)
        self.symbol_max_cooldown_s = float(symbol_max_cooldown_s)

    def reset(self) -> None:
        with self._lock:
            self._provider_until.clear()
            self._symbol_state.clear()

    def provider_cooldown_remaining(self, provider: str, *, now: float | None = None) -> float:
        t = time.monotonic() if now is None else now
        with self._lock:
            entry = self._provider_until.get(provider)
            if not entry:
                return 0.0
            return max(0.0, entry[0] - t)

    def trip_provider(self, provider: str, duration_s: float, reason: str, *, now: float | None = None) -> None:
        if duration_s <= 0:
            return
        t = time.monotonic() if now is None else now
        until = t + duration_s
        with self._lock:
            prev = self._provider_until.get(provider)
            if prev is None or until > prev[0]:
                self._provider_until[provider] = (until, reason)

    def symbol_cooldown_remaining(self, provider: str, symbol: str, *, now: float | None = None) -> float:
        t = time.monotonic() if now is None else now
        with self._lock:
            st = self._symbol_state.get((provider, symbol))
            if not st:
                return 0.0
            return max(0.0, st["retry_after"] - t)

    def record_symbol_failure(self, provider: str, symbol: str, *, now: float | None = None) -> int:
        t = time.monotonic() if now is None else now
        with self._lock:
            prev = self._symbol_state.get((provider, symbol), {})
            cnt = int(prev.get("count", 0)) + 1
            cd = min(self.symbol_max_cooldown_s, self.symbol_base_cooldown_s * (2 ** min(cnt - 1, 5)))
            self._symbol_state[(provider, symbol)] = {"count": float(cnt), "retry_after": t + cd}
            return cnt

    def clear_symbol_failure(self, provider: str, symbol: str) -> None:
        with self._lock:
            self._symbol_state.pop((provider, symbol), None)

    def status_snapshot(self, *, now: float | None = None) -> dict[str, Any]:
        t = time.monotonic() if now is None else now
        with self._lock:
            active_providers = {
                p: {"remaining_s": round(until - t, 1), "reason": reason}
                for p, (until, reason) in self._provider_until.items()
                if until > t
            }
            active_symbols = {
                f"{p}:{s}": {"failures": int(st["count"]), "remaining_s": round(st["retry_after"] - t, 1)}
                for (p, s), st in self._symbol_state.items()
                if st["retry_after"] > t
            }
        return {"cooling_providers": active_providers, "cooling_symbols_count": len(active_symbols), "cooling_symbols": active_symbols}


GLOBAL_FEED_GUARD = FeedCooldownGuard()


def fetch_bytes_with_guard(
    provider: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 12.0,
    max_retries: int = 2,
    backoff_base_s: float = 0.35,
    guard: FeedCooldownGuard | None = None,
) -> tuple[bytes, dict[str, str], int]:
    """带两级冷却器 + 抖动退避重试的 HTTP GET 工具。"""
    fg = guard or GLOBAL_FEED_GUARD
    rem = fg.provider_cooldown_remaining(provider)
    if rem > 0:
        raise RuntimeError(f"{provider} 处于熔断冷却期，剩余 {rem:.1f}s")

    req_headers = {"User-Agent": "Mozilla/5.0 (Ballast-FeedGuard/1.0)"}
    if headers:
        req_headers.update(headers)

    attempts = max(0, int(max_retries)) + 1
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers=req_headers, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                hdrs = dict(resp.headers.items())
                status = int(getattr(resp, "status", 200))
                return raw, hdrs, status
        except urllib.error.HTTPError as exc:
            last_exc = exc
            code = int(exc.code)
            if code in _RETRYABLE_HTTP_CODES and attempt < attempts - 1:
                delay = backoff_base_s * (2 ** attempt) + random.uniform(0.0, backoff_base_s * 0.25)
                if delay > 0:
                    time.sleep(delay)
                continue
            if code == 429:
                fg.trip_provider(provider, fg.rate_limit_cooldown_s, "HTTP 429")
            elif code >= 500:
                fg.trip_provider(provider, fg.error_cooldown_s, f"HTTP {code}")
            raise
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            last_exc = exc
            if attempt < attempts - 1:
                delay = backoff_base_s * (2 ** attempt) + random.uniform(0.0, backoff_base_s * 0.25)
                if delay > 0:
                    time.sleep(delay)
                continue
            fg.trip_provider(provider, fg.error_cooldown_s, type(exc).__name__)
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"{provider} 请求失败: {url}")


def fetch_json_with_guard(
    provider: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 12.0,
    max_retries: int = 2,
    guard: FeedCooldownGuard | None = None,
) -> Any:
    """带冷却与重试的 JSON GET 封装。"""
    full_url = url
    if params:
        qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        full_url = f"{url}?{qs}" if "?" not in url else f"{url}&{qs}"
    raw, _, _ = fetch_bytes_with_guard(
        provider, full_url, headers=headers, timeout=timeout, max_retries=max_retries, guard=guard
    )
    return json.loads(raw.decode("utf-8"))
