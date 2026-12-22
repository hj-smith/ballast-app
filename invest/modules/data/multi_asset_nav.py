"""场外基金与积存金的主数据、价格及持仓大类归口。"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import akshare as ak
import pandas as pd
import requests

from invest.platform.calendar import session_close_utc, trading_days_between
from invest.platform.persistence.files import write_parquet
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB, STD_ROOT

from .bars import ADJ_FACTOR_ROOT, LISTED_FUND_DAILY, _read_partitions, load_daily, load_listed_fund_daily
from .etf_actions import build_etf_total_return_series
from .otc_funds import BJ, PINGZHONG_URL, _http_get_text
from .securities import register_custom_security, resolve, universe

OTC_ROOT = STD_ROOT / "otc_funds"
FUND_CATALOG = OTC_ROOT / "all_fund_list.parquet"
USER_FUNDS = OTC_ROOT / "user_funds.json"
GOLD_HISTORY = STD_ROOT / "other_assets" / "gold_au9999.parquet"
CB_ROOT = STD_ROOT / "convertible_bonds"
CB_BASIC_PATH = CB_ROOT / "cb_basic.parquet"
CB_VALUE_DIR = CB_ROOT / "cb_value_daily"
SLEEVES = ("STOCK", "GOLD", "US_EQ", "BOND", "CB", "CASH", "OTHER")
_OVERRIDE_DDL = """CREATE TABLE IF NOT EXISTS asset_sleeve_override (
    security_id TEXT PRIMARY KEY, sleeve TEXT NOT NULL, updated_at TEXT)"""
_CATALOG_COLUMNS = {"基金代码": "code", "基金简称": "name",
                    "基金类型": "fund_type", "拼音缩写": "pinyin_abbr"}


def refresh_all_fund_catalog(force: bool = False) -> pd.DataFrame:
    """全市场代码表按 7 天缓存。"""
    if (not force and FUND_CATALOG.exists()
            and time.time() - FUND_CATALOG.stat().st_mtime < 7 * 86400):
        return pd.read_parquet(FUND_CATALOG)
    # 项目锁定的 AkShare HTTP 入口给 SDK 请求设置连接 10 秒、读取 60 秒的默认超时。
    frame = ak.fund_name_em().rename(columns=_CATALOG_COLUMNS)[list(_CATALOG_COLUMNS.values())]
    frame["code"] = frame["code"].astype(str).str.zfill(6)
    frame = frame.drop_duplicates("code").sort_values("code").reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("天天基金未返回基金名录")
    write_parquet(frame, FUND_CATALOG)
    return frame


def _search_text(text: str) -> str:
    return "".join(text.casefold().split()).replace("（", "(").replace("）", ")")


def _split_share_class(text: str) -> tuple[str, str]:
    match = re.search(r"(?:\(([ac])\)|([ac])类?)$", text)
    return (text[:match.start()], match[1] or match[2]) if match else (text, "")


def search_otc_fund(query: str, limit: int = 10) -> list[dict]:
    query = _search_text(query)
    if not query or limit <= 0:
        return []
    catalog = refresh_all_fund_catalog()
    if re.fullmatch(r"[0-9]{6}", query):
        return catalog.loc[catalog["code"] == query].head(limit).to_dict("records")

    stem, requested_class = _split_share_class(query)
    if not stem:
        stem, requested_class = query, ""
    ranked = []
    for row in catalog.to_dict("records"):
        name = _search_text(row["name"])
        base, share_class = _split_share_class(name)
        if name == query:
            rank = 0
        elif base == stem:
            rank = 1
        elif base.startswith(stem):
            rank = 2
        elif stem in base or query in _search_text(row["pinyin_abbr"] or ""):
            rank = 3
        elif len(stem) >= 3 and re.search(".*?".join(map(re.escape, stem)), base):
            rank = 4
        else:
            continue
        class_mismatch = bool(requested_class and requested_class != share_class)
        ranked.append(((class_mismatch, rank, len(name), row["code"]), row))
    return [row for _, row in sorted(ranked, key=lambda item: item[0])[:limit]]


def _user_funds() -> dict:
    return json.loads(USER_FUNDS.read_text(encoding="utf-8")) if USER_FUNDS.exists() else {}


def _fund_path(code: str):
    return OTC_ROOT / "user_nav" / f"{code}.parquet"


def _js_array(text: str, variable: str) -> list:
    match = re.search(rf"var {variable}\s*=\s*(\[.*?\]);", text, re.S)
    return json.loads(match[1]) if match else []


def _nav_date(milliseconds: int) -> date:
    return datetime.fromtimestamp(milliseconds / 1000, tz=BJ).date()


def _fetch_fund_nav(code: str) -> pd.DataFrame:
    with requests.Session() as session:
        text = _http_get_text(PINGZHONG_URL.format(code=code), session, timeout=15)

    unit = _js_array(text, "Data_netWorthTrend")
    if unit:
        acc = {_nav_date(timestamp): value for timestamp, value
               in _js_array(text, "Data_ACWorthTrend")}
        rows = [{"trading_date": _nav_date(row["x"]), "unit_nav": row["y"],
                 "reported_return": row.get("equityReturn"), "distribution": row.get("unitMoney")}
                for row in unit if row["y"] is not None and row["y"] > 0]
        if not rows:
            raise RuntimeError(f"天天基金 {code} 没有有效的单位净值")
        frame = pd.DataFrame(rows).drop_duplicates("trading_date", keep="last").sort_values("trading_date")
        frame["acc_nav"] = frame["trading_date"].map(acc)
        market_ratio = frame["unit_nav"] / frame["unit_nav"].shift()
        # 普通交易日以原始净值计算精确涨幅，分红与折算日采用来源已调整的日涨幅。
        adjusted_ratio = 1 + pd.to_numeric(frame["reported_return"], errors="coerce") / 100
        action = frame["distribution"].fillna("").ne("")
        if (action.iloc[1:] & adjusted_ratio.iloc[1:].isna()).any():
            raise RuntimeError(f"天天基金 {code} 的分红或折算日缺少复权涨幅")
        ratio = market_ratio.where(~action, adjusted_ratio).fillna(1.0)
        ratio.iloc[0] = 1.0
        frame["adj_nav"] = frame["unit_nav"].iloc[0] * ratio.cumprod()
        return frame[["trading_date", "unit_nav", "acc_nav", "adj_nav"]]

    income = _js_array(text, "Data_millionCopiesIncome")
    if not income:
        raise RuntimeError(f"天天基金 {code} 未返回历史净值或货币基金万份收益")
    # 固定净值货币基金以 1 元/份估值，万份收益折算后逐日再投资；来源未发布累计单位净值。
    frame = pd.DataFrame([(_nav_date(timestamp), amount) for timestamp, amount in income],
                         columns=["trading_date", "income"])
    frame = frame.drop_duplicates("trading_date", keep="last").sort_values("trading_date")
    frame["unit_nav"] = 1.0
    frame["acc_nav"] = float("nan")
    frame["adj_nav"] = (1 + frame.pop("income") / 10000).cumprod()
    return frame


def _merge_history(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    return (pd.concat([old, new], ignore_index=True)
            .drop_duplicates("trading_date", keep="last")
            .sort_values("trading_date").reset_index(drop=True))


def _save_fund(security: dict, nav: pd.DataFrame | None) -> None:
    code = security["code"]
    path = _fund_path(code)
    with closing(sqlite3.connect(BUSINESS_DB, timeout=30)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        if nav is not None:
            if path.exists():
                old = pd.read_parquet(path)
                old_dates = old.set_index("trading_date")["adj_nav"]
                new_dates = nav.set_index("trading_date")["adj_nav"]
                common = old_dates.index.intersection(new_dates.index)
                if common.empty:
                    raise RuntimeError(f"天天基金 {code} 本次净值与已有记录没有共同日期，无法衔接复权")
                # 上游若缩短历史区间，保留旧记录并在两段的边界衔接复权基准。
                first, last = common[0], common[-1]
                if old_dates.index[0] < new_dates.index[0]:
                    old.loc[old["trading_date"] < first, "adj_nav"] *= new_dates.loc[first] / old_dates.loc[first]
                if old_dates.index[-1] > new_dates.index[-1]:
                    old.loc[old["trading_date"] > last, "adj_nav"] *= new_dates.loc[last] / old_dates.loc[last]
                nav = _merge_history(old, nav)
            write_parquet(nav, path)
        records = _user_funds()
        if records.get(code) != security:
            records[code] = security
            USER_FUNDS.parent.mkdir(parents=True, exist_ok=True)
            tmp = USER_FUNDS.with_name(f"{USER_FUNDS.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(USER_FUNDS)


def ensure_otc_fund(code: str, name_hint: str | None = None, fetch_nav: bool = True) -> dict:
    code = str(code).strip()
    if not re.fullmatch(r"[0-9]{6}", code):
        raise ValueError(f"场外基金代码应为 6 位数字：{code}")
    known = _user_funds().get(code, {})
    if (not known or not known.get("fund_type")) and (FUND_CATALOG.exists() or not name_hint):
        known = next(iter(search_otc_fund(code, limit=1)), known)
    name = known.get("name") or name_hint
    if not name:
        raise LookupError(f"基金名录没有 {code}，请提供基金简称")

    nav = _fetch_fund_nav(code) if fetch_nav else None
    start = nav["trading_date"].iloc[0] if nav is not None else None
    security = register_custom_security("OTC", code, name, "OTC_FUND", "OTC_FUND", list_date=start)
    security["fund_type"] = known.get("fund_type", "")
    security["asset_sleeve"] = classify_asset_sleeve(security)
    _save_fund(security, nav)
    return security


def _last_market_day(exchange: str, now: datetime) -> date:
    today = now.astimezone(BJ).date()
    days = trading_days_between(exchange, date.min, today)
    if days[-1] == today and session_close_utc(exchange, today) > now:
        return days[-2]
    return days[-1]


def _extend_gold_from_etf(official: pd.DataFrame, target: date) -> pd.DataFrame:
    last = official["trading_date"].iloc[-1]
    if last >= target:
        return official

    etf_id = resolve("SSE", "518880", target)
    bars = load_daily(etf_id, official["trading_date"].iloc[0], target)
    if bars.empty or bars["trading_date"].iloc[-1] <= last:
        return official
    proxy = bars.set_index("trading_date")["close"].astype(float)
    actual = official.set_index("trading_date")["close"]
    overlap = actual.index.intersection(proxy.index)
    if overlap.empty:
        return official
    anchor = overlap[-1]
    projected = proxy[proxy.index > last] * (actual.loc[anchor] / proxy.loc[anchor])
    extra = projected.rename("close").reset_index().assign(source="ETF_518880_PROXY")
    return _merge_history(official, extra)


def _refresh_gold_history() -> None:
    target = _last_market_day("SSE", datetime.now(timezone.utc))
    try:
        prices = ak.spot_hist_sge(symbol="Au99.99")
        prices = prices.rename(columns={"date": "trading_date"})[["trading_date", "close"]]
        prices = prices.dropna()
        prices = prices[prices["close"] > 0].assign(source="SGE")
        if prices.empty:
            raise RuntimeError("上海黄金交易所未返回 Au99.99 有效日线")
    except (requests.RequestException, ValueError, KeyError, RuntimeError) as error:
        failure = error
        prices = pd.DataFrame(columns=["trading_date", "close", "source"])
    else:
        failure = None

    with closing(sqlite3.connect(BUSINESS_DB, timeout=30)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        old = pd.read_parquet(GOLD_HISTORY) if GOLD_HISTORY.exists() else prices.iloc[:0]
        actual = old[old["source"] == "SGE"]
        official = _merge_history(actual, prices) if not actual.empty and not prices.empty else (
            prices if actual.empty else actual)
        official = official.sort_values("trading_date").drop_duplicates("trading_date", keep="last")
        if official.empty:
            raise failure
        try:
            history = _extend_gold_from_etf(official, target)
        except LookupError:
            history = official
        if failure is not None and (history["trading_date"].iloc[-1] < target
                                    or history["source"].iloc[-1] != "ETF_518880_PROXY"):
            raise failure
        # 原有估算若比当前本地 ETF 更新，保留到同日有正式行情或重新校准的估算。
        write_parquet(_merge_history(old, history) if not old.empty else history, GOLD_HISTORY)


def ensure_gold_accum(
    code: str = "AU9999", name: str = "积存金（Au99.99）", fetch_nav: bool = True,
) -> dict:
    security = register_custom_security("SGE", code, name, "GOLD_ACCUM", "GOLD_ACCUM")
    if fetch_nav:
        _refresh_gold_history()
    security.update(fund_type="", asset_sleeve=classify_asset_sleeve(security))
    return security


def lookup_convertible_bond(code: str = "", name: str = "") -> dict | None:
    """只读查询本地标准可转债主表 `cb_basic.parquet`，按 6 位代码或简称精确匹配存续/历史可转债。"""
    if not CB_BASIC_PATH.is_file():
        return None
    df = pd.read_parquet(CB_BASIC_PATH, columns=["bond_code", "bond_name", "exchange", "is_delisted"])
    clean_code = str(code or "").strip()
    clean_name = re.sub(r"\s+", "", str(name or "").strip())
    hit = pd.DataFrame()
    if re.fullmatch(r"[0-9]{6}", clean_code):
        hit = df[df["bond_code"].astype(str).str.strip() == clean_code]
    if hit.empty and clean_name:
        hit = df[df["bond_name"].astype(str).str.replace(r"\s+", "", regex=True) == clean_name]
    if hit.empty:
        return None
    active = hit[hit["is_delisted"].eq(False)]
    row = (active if not active.empty else hit).iloc[-1]
    ex_raw = str(row["exchange"] or "").strip().upper()
    exch = "SSE" if ex_raw in ("SH", "SSE") or str(row["bond_code"]).startswith(("11", "13")) else "SZSE"
    return {
        "code": str(row["bond_code"]).strip(),
        "name": str(row["bond_name"]).strip(),
        "exchange": exch,
        "is_delisted": bool(row["is_delisted"]),
    }


def ensure_convertible_bond(code: str, name_hint: str | None = None) -> dict:
    """按本地可转债主表登记单券可转债至证券主表，返回带 security_id 的标准证券记录。"""
    found = lookup_convertible_bond(code=code, name=name_hint or "")
    if found is None:
        raise LookupError(f"未在可转债主表中找到 {code or name_hint}")
    security = register_custom_security(found["exchange"], found["code"], found["name"], "CB", "CB")
    security.update(fund_type="", asset_sleeve="CB")
    return security


def _load_cb_price_frame(code: str, start: date, end: date) -> pd.DataFrame:
    if not CB_VALUE_DIR.is_dir():
        return pd.DataFrame(columns=["close"])
    parts = sorted(CB_VALUE_DIR.rglob("*.parquet"))
    if not parts:
        return pd.DataFrame(columns=["close"])
    frames = []
    for p in parts:
        yr_match = re.search(r"year=(\d{4})", str(p))
        if yr_match:
            yr = int(yr_match.group(1))
            if yr < start.year - 1 or yr > end.year:
                continue
        sub = pd.read_parquet(p, columns=["trading_date", "bond_code", "em_close"])
        sub = sub[sub["bond_code"].astype(str).str.strip() == str(code).strip()]
        if not sub.empty:
            frames.append(sub)
    if not frames:
        return pd.DataFrame(columns=["close"])
    df = pd.concat(frames, ignore_index=True)
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.date
    df["close"] = pd.to_numeric(df["em_close"], errors="coerce")
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0].drop_duplicates("trading_date", keep="last").sort_values("trading_date")
    return df.set_index("trading_date")[["close"]].loc[start:end]


def _calendar_exchange(security: dict) -> str:
    exchange = security["exchange"]
    return "SSE" if exchange in ("OTC", "SGE") else exchange


def _price_frame(security: dict, start: date, end: date) -> tuple[pd.DataFrame, str]:
    kind = security["instrument_type"]
    if kind == "OTC_FUND":
        path, field, columns = _fund_path(security["code"]), "unit_nav", ["unit_nav", "adj_nav"]
    elif kind == "GOLD_ACCUM":
        path, field, columns = GOLD_HISTORY, "close", ["close", "source"]
    elif kind == "CB":
        return _load_cb_price_frame(security["code"], start, end), "close"
    elif kind in LISTED_FUND_DAILY:
        return load_listed_fund_daily(security, start, end).set_index("trading_date"), "close"
    elif kind == "STOCK" or kind.startswith("ETF"):
        frame = load_daily(security["security_id"], start, end)
        return frame.set_index("trading_date"), "close"
    else:
        raise ValueError(f"未接入行情的品种：{kind}")
    if not path.exists():
        return pd.DataFrame(columns=columns), field
    frame = pd.read_parquet(path).set_index("trading_date").sort_index()
    return frame.loc[start:end], field


def load_asset_price_series(
    security: dict, start: date, end: date,
) -> tuple[pd.Series, pd.Series]:
    frame, field = _price_frame(security, start, end)
    raw = frame[field].astype(float).dropna().rename("raw_price")
    kind = security["instrument_type"]
    if raw.empty:
        return raw, raw.rename("adj_nav")
    if kind == "OTC_FUND":
        adjusted = frame["adj_nav"].astype(float).dropna()
    elif kind.startswith("ETF"):
        adjusted = build_etf_total_return_series(security["code"], frame.reset_index())
        adjusted = adjusted.set_index("trading_date")["adj_close"]
    elif kind == "STOCK":
        factors = _read_partitions(ADJ_FACTOR_ROOT, date.min, end,
                                   filters=[("security_id", "==", security["security_id"])])
        if not factors.empty:
            ratio = (factors.drop_duplicates("trading_date", keep="last")
                     .set_index("trading_date")["hfq_factor"].sort_index())
            ratio = ratio.reindex(raw.index, method="ffill").fillna(1.0)
            # hfq_factor 在除权日递增，前复权应为 raw * (ratio / ratio.iloc[-1])（修正原代码倒置乘除导致除权跌两倍的缺陷）
            adjusted = raw * (ratio / ratio.iloc[-1])
        else:
            from .corporate_actions import build_stock_total_return_series

            hfq, _ = build_stock_total_return_series(security["security_id"], raw)
            adjusted = hfq * (float(raw.iloc[-1]) / float(hfq.iloc[-1])) if not hfq.empty and float(hfq.iloc[-1]) > 0 else raw
    else:
        adjusted = raw

    # 红利低波 ETF / 联接（512890 / 007466 / 007467，2019-01 才上市）早期（2013-2019）无缝拼接官方中证红利低波全收益指数 H20269（扣 0.6%/年运作费）
    if str(security.get("code") or "") in ("512890", "007466", "007467") and not adjusted.empty and start < adjusted.index[0]:
        div_tri_path = STD_ROOT / "other_assets" / "dividend_tri_indices.parquet"
        if div_tri_path.exists():
            div_df = pd.read_parquet(div_tri_path)
            sub_h = div_df[div_df["code"] == "H20269"].copy()
            if not sub_h.empty:
                sub_h["trading_date"] = pd.to_datetime(sub_h["trading_date"]).dt.date
                h_ser = sub_h.drop_duplicates("trading_date", keep="last").set_index("trading_date")["close"].astype(float).sort_index()
                first_d = adjusted.index[0]
                pre = h_ser.loc[start:first_d]
                if len(pre) >= 2 and float(pre.iloc[-1]) > 0:
                    # 倒推扣 0.60%/年运作费，对齐至首日真实净值
                    n_pre = len(pre) - 1
                    fee_drag = (1.0 - 0.006 / 252.0) ** (-np.arange(n_pre, 0, -1, dtype=float))
                    pre_vals = (pre.iloc[:-1].to_numpy(dtype=float) / float(pre.iloc[-1])) * float(adjusted.iloc[0]) * fee_drag
                    pre_s = pd.Series(pre_vals, index=pre.index[:-1], name="adj_nav")
                    adjusted = pd.concat([pre_s, adjusted]).sort_index()
                    raw = pd.concat([pre_s.rename("raw_price"), raw]).sort_index()

    return raw, adjusted.rename("adj_nav")


def latest_asset_price(
    security: dict, on_date: date,
) -> tuple[Decimal | None, date | None, str | None]:
    days = trading_days_between(_calendar_exchange(security), date.min, on_date)
    start = days[-11] if len(days) >= 11 else date.min
    frame, field = _price_frame(security, start, on_date)
    found = frame[field].dropna()
    if found.empty:
        return None, None, f"{security['code']} 截至 {on_date} 的最近 10 个交易日内没有可用价格"
    price_date = found.index[-1]
    reason = None
    if "source" in frame and frame.at[price_date, "source"] == "ETF_518880_PROXY":
        reason = "上海黄金交易所当日克价缺失，使用 518880 按最近重合日校准的估算"
    return Decimal(str(found.iloc[-1])), price_date, reason


def _has_table(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def classify_asset_sleeve(security: dict) -> str:
    security_id = security.get("security_id")
    if security_id and BUSINESS_DB.exists():
        with closing(sqlite3.connect(f"{BUSINESS_DB.as_uri()}?mode=ro", uri=True)) as conn:
            if _has_table(conn, "asset_sleeve_override"):
                row = conn.execute("SELECT sleeve FROM asset_sleeve_override WHERE security_id=?",
                                   (security_id,)).fetchone()
                if row:
                    return row[0]

    kind = security["instrument_type"]
    name = (security.get("name") or "").upper()
    fund_type = security.get("fund_type")
    if fund_type is None and kind == "OTC_FUND":
        fund_type = _user_funds().get(security["code"], {}).get("fund_type")
    description = f"{name} {fund_type or ''}"
    rule = security.get("rule_class") or kind
    if kind == "CB":
        return "CB"
    if kind == "STOCK":
        return "STOCK"
    if rule in ("GOLD_ACCUM", "ETF_GOLD") or any(word in name for word in ("黄金", "上海金", "金ETF")):
        return "GOLD"
    if any(word in name for word in ("纳指", "纳斯达克", "标普", "美股", "道琼斯", "美国股票", "全球")):
        return "US_EQ"
    if rule == "ETF_MONEY_TRADED" or str(security.get("code") or "") in ("511360", "511880") or any(word in description for word in ("货币", "日利", "现金", "短融")):
        return "CASH"
    if str(security.get("code") or "") in ("511380", "511180") or any(word in description for word in ("可转债", "转债")):
        return "CB"
    if rule == "ETF_BOND" or any(word in description for word in ("债", "国开", "利率", "固收", "信用")):
        return "BOND"
    if rule in ("ETF_CROSS_BORDER_ELIGIBLE", "ETF_CROSS_BORDER_513650", "ETF_COMMODITY_FUTURES") or any(
        word in description for word in ("QDII", "港股", "恒生", "日经", "海外", "商品", "全球", "跨境", "REIT")
    ):
        return "OTHER"
    if rule == "ETF_DOMESTIC_EQUITY" or any(
        word in description for word in ("A股", "偏股", "股票", "混合", "红利", "指数增强", "沪深", "中证", "上证", "深证", "创业板", "科创")
    ):
        return "STOCK"
    return "OTHER"


def set_asset_sleeve_override(security_id: str, sleeve: str) -> None:
    if sleeve not in SLEEVES:
        raise ValueError(f"资产大类无效：{sleeve}")
    with closing(sqlite3.connect(BUSINESS_DB)) as conn, conn:
        conn.execute(_OVERRIDE_DDL)
        conn.execute("""INSERT INTO asset_sleeve_override VALUES (?, ?, ?)
            ON CONFLICT(security_id) DO UPDATE SET sleeve=excluded.sleeve, updated_at=excluded.updated_at""",
                     (security_id, sleeve, datetime.now(timezone.utc).isoformat()))


def refresh_held_multi_assets() -> dict:
    """刷新持仓中的场外资产，返回逐证券行情日期与缺口。"""
    result = {"updated": [], "errors": []}
    if not ACCOUNTS_DB.exists():
        return result
    with closing(sqlite3.connect(f"{ACCOUNTS_DB.as_uri()}?mode=ro", uri=True)) as conn:
        if not _has_table(conn, "ledger_position_lot"):
            return result
        held = {security_id for security_id, qty in conn.execute(
            "SELECT security_id, qty_remaining FROM ledger_position_lot WHERE qty_remaining > 0"
        ) if Decimal(qty) > 0}
    if not held:
        return result

    now = datetime.now(timezone.utc)
    today = now.astimezone(BJ).date()
    target = _last_market_day("SSE", now)
    records = universe(today, ("OTC_FUND", "GOLD_ACCUM"))
    core_feeders = {"000216", "001512", "000834", "017641"}
    records = records[records["security_id"].isin(held) | records["code"].isin(core_feeders)]
    gold_result = None
    for security in records.to_dict("records"):
        code = security["code"]
        identity = {"security_id": security["security_id"], "code": code}
        try:
            if security["instrument_type"] == "GOLD_ACCUM":
                if gold_result is None:
                    history = pd.read_parquet(GOLD_HISTORY) if GOLD_HISTORY.exists() else None
                    if (history is None or not ((history["source"] == "SGE")
                                                & (history["trading_date"] >= target)).any()):
                        _refresh_gold_history()
                    gold_result = latest_asset_price(security, today)
                price, price_date, reason = gold_result
            else:
                path = _fund_path(code)
                if not path.exists() or pd.read_parquet(path)["trading_date"].max() < target:
                    ensure_otc_fund(code, security["name"])
                price, price_date, reason = latest_asset_price(security, today)
            if price is None:
                result["errors"].append({**identity, "error": reason})
                continue
            gap = f"最新已完成交易日 {target} 暂无发布值" if price_date < target else None
            result["updated"].append({
                **identity, "price": price, "price_date": price_date,
                "reason": "；".join(filter(None, (gap, reason))) or None,
            })
        except (requests.RequestException, OSError, RuntimeError, ValueError, LookupError) as error:
            result["errors"].append({**identity, "error": f"{type(error).__name__}: {error}"})
    return result
