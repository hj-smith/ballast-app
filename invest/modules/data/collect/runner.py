"""每日采集串行驱动；错误原文进入逐项记录，失败不阻断后续作业。"""
from __future__ import annotations

import json
import time
import traceback
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date, datetime, timezone
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import certifi
import pandas as pd
import requests
from curl_cffi import requests as curl_requests
from curl_cffi.const import CurlOpt

from invest.platform.calendar import is_trading_day
from invest.platform.persistence.raw import write_http_bytes, write_sdk_frame
from invest.platform.runtime.paths import DATA_ROOT
from . import announcements, boards, fund_flow, news, sw_cons
from .config import CollectConfig
from .jobs import JOBS

BJ = ZoneInfo("Asia/Shanghai")
RUNLOG_ROOT = DATA_ROOT / "runlog"

# 非 push2 稳健采集器与重试接管表（不修改 jobs.py / config.py）
ENHANCED_JOBS = {
    "fund_flow": fund_flow.run,
    "industry_cons": boards.run_industry,
    "concept_cons": boards.run_concept,
    "sw_cons": sw_cons.run,
    "news": news.run,
    "announcements": announcements.run,
}


def _now():
    return datetime.now(timezone.utc).isoformat()


class Context:
    def __init__(self, trade_date, config, sample):
        self.trade_date = trade_date
        self.config = config
        self.sample = sample
        self.last_request = {}
        self.source = ""
        self.dataset = ""
        self.stat = None

    @property
    def detail(self):
        return self.stat["detail"]

    def _wait(self, url):
        host = urlsplit(url).hostname or ""
        # 同一网站的子域合并，PCF 的多个交易所域名也各自合并。
        website = next((site for site in (
            "eastmoney.com", "qq.com", "gtimg.cn", "sina.com.cn", "sse.com.cn", "szse.cn",
            "10jqka.com.cn", "cninfo.com.cn",
        ) if host == site or host.endswith("." + site)), host)
        delay = self.config.eastmoney_interval_seconds if website == "eastmoney.com" else self.config.interval_seconds
        pause = self.last_request.get(website, 0) + delay - time.perf_counter()
        if pause > 0:
            time.sleep(pause)
        return website

    @contextmanager
    def network(self):
        """限速覆盖 SDK 内部分页；仅在当前串行作业运行期间接管请求。"""
        originals = []
        for session_cls in (requests.Session, curl_requests.Session):
            original = session_cls.request
            originals.append((session_cls, original))

            def limited(session, method, url, _original=original,
                        _curl=session_cls is curl_requests.Session, **kwargs):
                website = self._wait(url)
                requested_at = datetime.now(timezone.utc)
                kwargs.setdefault("timeout", self.config.timeout_seconds)
                if _curl:
                    # -X utf8 的 locale 与 Windows libcurl 的 ANSI 文件路径编码不同。
                    # 当前 SDK Session 的证书路径改用 ANSI 字节，证书验证照常开启。
                    ca_path = certifi.where().encode("mbcs")
                    session.curl_options.update({CurlOpt.CAINFO: ca_path, CurlOpt.PROXY_CAINFO: ca_path})
                try:
                    response = _original(session, method, url, **kwargs)
                    write_http_bytes(
                        self.source, self.dataset + "_http", str(response.url),
                        {"method": method, "params": kwargs.get("params"),
                         "data": kwargs.get("data"), "json": kwargs.get("json")},
                        response.content, requested_at, response.status_code)
                    self.stat["raw_http_files"] += 1
                    return response
                finally:
                    self.last_request[website] = time.perf_counter()
            session_cls.request = limited
        try:
            yield
        finally:
            for cls, original in originals:
                cls.request = original

    def item(self, key, source, dataset, fn, params=None):
        self.source, self.dataset = source, dataset
        started = _now()
        t0 = time.monotonic()
        item = {"key": key, "started_at": started}
        self.stat["attempted"] += 1
        try:
            result = fn()
            if isinstance(result, pd.DataFrame):
                path = write_sdk_frame(source, dataset, params or {}, result)
                item.update({"rows": len(result), "raw_path": str(path)})
            elif isinstance(result, dict):
                item["result"] = result
            elif isinstance(result, list):
                item["rows"] = len(result)
            self.stat["ok"] += 1
            item["status"] = "ok"
            print(f"  成功 {self.stat['job']} / {key} {time.monotonic() - t0:.2f} 秒", flush=True)
            return result
        except Exception as error:  # 任务卡要求：逐项报错、继续后续作业，不静默吞错
            self.stat["failed"] += 1
            item.update({"status": "failed", "error": f"{type(error).__name__}: {error}",
                         "traceback": traceback.format_exc()})
            print(f"  失败 {self.stat['job']} / {key}: {item['error']}", flush=True)
            return None
        finally:
            item.update({"finished_at": _now(), "seconds": time.monotonic() - t0})
            self.stat["items"].append(item)


def _save(record, append=False):
    RUNLOG_ROOT.mkdir(parents=True, exist_ok=True)
    is_sample = record.get("sample") is not None
    if is_sample:
        sample_dir = RUNLOG_ROOT / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        path = sample_dir / f"daily_{record['trade_date']}_sample.json"
    else:
        path = RUNLOG_ROOT / f"daily_{record['trade_date']}.json"
    out = record
    if not is_sample and record.get("partial_jobs") and path.exists():
        prev = json.loads(path.read_text(encoding="utf-8"))
        by_job = {j["job"]: j for j in prev.get("jobs", [])}
        order = [j["job"] for j in prev.get("jobs", [])]
        for j in record.get("jobs", []):
            if j["job"] not in by_job:
                order.append(j["job"])
            by_job[j["job"]] = j
        merged_jobs = [by_job[name] for name in order]
        out = {
            **prev,
            "finished_at": record.get("finished_at", prev.get("finished_at")),
            "jobs": merged_jobs,
            "ok": sum(s["ok"] for s in merged_jobs),
            "failed": sum(s["failed"] for s in merged_jobs),
            "estimated_full_seconds": sum(s.get("estimated_full_seconds") or 0 for s in merged_jobs),
            "estimate_complete": all(s.get("estimate_valid") for s in merged_jobs),
        }
        out["status"] = "running" if record.get("status") == "running" else ("failed" if out["failed"] else "ok")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if append and not is_sample:
        with (RUNLOG_ROOT / "run_log.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")
    return path


def _estimate(stat):
    detail = stat["detail"]
    actual = stat["attempted"]
    if stat["job"] == "minute":
        expected = detail.get("universe_count", 0) * len(detail.get("periods", (1, 5)))
    elif stat["job"] in ("pcf", "news"):
        expected = detail.get("scheduled_count", actual)
        expected += sum(item["key"] == "ETF重点名单行情" for item in stat["items"])
    elif stat["job"] in ("concept_cons", "industry_cons"):
        expected = detail.get("scheduled_count", detail.get("universe_count", max(actual - 1, 0))) + detail.get("header_items", 1)
    elif stat["job"] == "sw_cons":
        expected = detail.get("universe_count", max(actual - 3, 0)) + 3
    else:
        expected = actual
    stat["expected_items"] = expected
    stat["estimate_valid"] = stat["failed"] == 0 and actual > 0
    stat["estimated_full_seconds"] = (
        stat["seconds"] * expected / actual if stat["estimate_valid"] else None)
    if stat["job"] == "news" and stat["estimate_valid"] and "http_interval_seconds" in detail:
        # 单只试跑没有等待前序请求，外推不能小于正式串行请求的限速下界。
        stat["estimated_full_seconds"] = max(
            stat["estimated_full_seconds"],
            max(expected - 1, 0) * detail["http_interval_seconds"])


def run_daily(trade_date: date, jobs: list[str] | None = None, sample: int | None = None,
              config: CollectConfig | None = None, force: bool = False) -> dict:
    """运行指定交易日；返回并落盘作业摘要。实际时间存 UTC，控制台用北京时间。"""
    config = config or CollectConfig()
    now_bj = datetime.now(BJ)
    if sample is None and not force and trade_date == now_bj.date() and (now_bj.hour, now_bj.minute) < (15, 5):
        raise RuntimeError(
            f"收盘门禁拦截：当前北京时间 {now_bj:%Y-%m-%d %H:%M:%S} 早于 15:05，"
            f"禁止在盘中写入 {trade_date} 正式全量采集记录（调试请用 sample 或 force=True）"
        )
    aliases = {"concept": "concept_cons", "industry": "industry_cons"}
    if jobs is None:
        names = [aliases.get(name, name) for name in config.jobs]
        if "announcements" not in names:
            names.append("announcements")
    else:
        names = [aliases.get(name, name) for name in jobs]
    selected = [(name, ENHANCED_JOBS.get(name) or JOBS[name]) for name in dict.fromkeys(names)]
    record = {"trade_date": trade_date.isoformat(), "started_at": _now(),
              "config": asdict(config), "sample": sample, "partial_jobs": jobs is not None,
              "jobs": [], "status": "running"}
    t0 = time.monotonic()
    print(f"北京时间 {datetime.now(BJ):%Y-%m-%d %H:%M:%S}，采集交易日 {trade_date}", flush=True)
    from invest.platform.calendar import CalendarCoverageError, refresh_cn_calendar
    try:
        trading_now = is_trading_day("SSE", trade_date)
    except CalendarCoverageError:
        refresh_cn_calendar()
        trading_now = is_trading_day("SSE", trade_date)
    if not trading_now:
        record.update({"status": "non_trading_day", "finished_at": _now(),
                       "seconds": time.monotonic() - t0, "ok": 0, "failed": 0})
        print(f"{trade_date} 非交易日，直接退出；记录 {_save(record, append=True)}", flush=True)
        return record

    ctx = Context(trade_date, config, sample)
    for name, job in selected:
        stat = {"job": name, "started_at": _now(), "ok": 0, "failed": 0,
                "attempted": 0, "raw_http_files": 0, "items": [], "detail": {}}
        ctx.stat = stat
        start = time.monotonic()
        print(f"开始 {name}，北京时间 {datetime.now(BJ):%H:%M:%S}", flush=True)
        try:
            with ctx.network():
                job(ctx)
        except Exception as error:  # job 清单/本地处理失败同样报告，继续下一 job
            stat["failed"] += 1
            stat["items"].append({"key": "作业", "status": "failed",
                                  "error": f"{type(error).__name__}: {error}",
                                  "traceback": traceback.format_exc()})
        stat.update({"finished_at": _now(), "seconds": time.monotonic() - start})
        _estimate(stat)
        record["jobs"].append(stat)
        _save(record)
        estimate = (f"{stat['estimated_full_seconds'] / 60:.1f} 分钟"
                    if stat["estimate_valid"] else "不可外推（有失败或无样本）")
        print(f"结束 {name}：成功 {stat['ok']}，失败 {stat['failed']}，用时 {stat['seconds']:.2f} 秒；"
              f"全量估计 {estimate}", flush=True)

    # 新浪期货主连当日日线常到 17—18 点才陆续发布；16 点首取缺行的，等其余作业跑完再取一次
    other = next((s for s in record["jobs"] if s["job"] == "other_assets"), None)
    if other and any(i["key"] == "futures_main" and i["status"] == "failed" for i in other["items"]):
        from .jobs import _update_futures_main
        print(f"期货主连收尾重取，北京时间 {datetime.now(BJ):%H:%M:%S}", flush=True)
        other["items"] = [i for i in other["items"] if i["key"] != "futures_main"]
        other["failed"] -= 1
        ctx.stat = other
        with ctx.network():
            ctx.item("futures_main", "sina", "other_assets_futures_main", lambda: _update_futures_main(ctx))
        _save(record)

    record.update({"finished_at": _now(), "seconds": time.monotonic() - t0,
                   "ok": sum(s["ok"] for s in record["jobs"]),
                   "failed": sum(s["failed"] for s in record["jobs"]),
                   "estimated_full_seconds": sum(s["estimated_full_seconds"] or 0 for s in record["jobs"]),
                   "estimate_complete": all(s["estimate_valid"] for s in record["jobs"])})
    record["status"] = "failed" if record["failed"] else "ok"
    path = _save(record, append=True)
    completeness = "完整" if record["estimate_complete"] else "仅成功作业，非完整估计"
    print(f"汇总：成功 {record['ok']}，失败 {record['failed']}；用时 {record['seconds']:.2f} 秒；"
          f"全市场预计 {record['estimated_full_seconds'] / 3600:.2f} 小时（{completeness}）；记录 {path}", flush=True)
    for stat in record["jobs"]:
        for item in stat["items"]:
            if item["status"] == "failed":
                print(f"失败原文 [{stat['job']} / {item['key']}] {item['error']}", flush=True)
    return record
