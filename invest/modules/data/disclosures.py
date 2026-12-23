"""定期报告披露清单与公告时观测作业（FIN-2）。

依据《财报正式历史取舍_掌门裁决》第 2 条：每天收盘后按交易所公告查询找出当天发布
定期报告（年报 / 半年报 / 一季报 / 三季报）及其更正 / 补充公告的证券，当晚抓三表；
在公告后第 1 个交易日内抓到的值由 `financials.evidence_at` 标 OBSERVED_AT_PUBLICATION，
之后变了的值标 OBSERVED_CHANGE。

来源：上交所 queryCompanyBulletinNew（BULLETIN_TYPE_DESC 自带定期报告类别）、深交所
annList 的 fixed_disc（定期报告频道）与 listedNotice_disc（从中取更正 / 补充）、
东财 np-anotice 作对照。北交所官网 companyAnnouncement.do 实测对各种参数组合只返回
空列表（见 FIN-2 提问标记），北交所由东财 BJA 覆盖，不另写空转实现。

上交所只给公告日期（SSEDATE），该源的 published_at 记当日 00:00 北京时间，是日期
粒度不是精确发布时刻；深交所与东财给到秒。原始返回全存 raw；std 写
`数据/std/disclosures/day=<day>/<source>.parquet`，一源一文件，重跑只覆盖自己的源。
"""
from __future__ import annotations

import gc
import json
import re
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from invest.modules.data.financials import (
    KEY, fetch_sina_financials, financial_asset_classes, ingest_financials, load_financials,
)
from invest.modules.data.securities import resolve, universe
from invest.platform.calendar import trading_days_between
from invest.platform.persistence.files import write_parquet
from invest.platform.persistence.raw import write_http_bytes
from invest.platform.runtime.paths import STD_ROOT

BJ = timezone(timedelta(hours=8))
DISCLOSURES_ROOT = STD_ROOT / "disclosures"
SSE_URL = "http://query.sse.com.cn/security/stock/queryCompanyBulletinNew.do"
SZSE_URL = "http://www.szse.cn/api/disc/announcement/annList"
EM_URL = "https://np-anotice-stock.eastmoney.com/api/security/ann"
EXCHANGE_PAUSE = 1.0
EM_PAUSE = 6.0
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
SSE_HEADERS = {"Referer": "http://www.sse.com.cn/", "User-Agent": USER_AGENT}
SZSE_HEADERS = {"Referer": "http://www.szse.cn/disclosure/listed/", "User-Agent": USER_AGENT,
                "Content-Type": "application/json"}
EM_HEADERS = {"Referer": "https://data.eastmoney.com/notices/", "User-Agent": USER_AGENT}
COLUMNS = ["security_id", "exchange", "code", "name", "title", "report_type", "notice_kind",
           "report_period", "published_at", "source", "url", "raw_ref", "fetched_at"]
# 深市与沪市标题用词不同：「三季度报告」「第三季度报告」都算三季报；先认半年报再认年报。
# 只认“…报告”整词，不认单写“年报”二字——否则“年报信息披露重大差错责任追究制度”一类文件会被误收。
TITLE_TYPES = (("半年报", ("半年度报告", "中期报告")),
               ("一季报", ("第一季度报告", "一季度报告")),
               ("三季报", ("第三季度报告", "三季度报告")),
               ("年报", ("年度报告",)))
PERIOD_END = {"年报": (12, 31), "半年报": (6, 30), "一季报": (3, 31), "三季报": (9, 30)}


def report_type_of(title: str, label: str = "") -> str | None:
    """定期报告类别；交易所自带类别标签优先，否则按标题用词判，判不出留空。"""
    if label in PERIOD_END:
        return label
    for name, keywords in TITLE_TYPES:
        if any(keyword in title for keyword in keywords):
            return name
    return None


def notice_kind_of(title: str) -> str:
    """更正（含修正 / 重述）与补充分开记；其余是该期报告本身。"""
    if any(word in title for word in ("更正", "修正", "重述")):
        return "更正"
    if "补充" in title:
        return "补充"
    return "定期报告"


def report_period_of(title: str, report_type: str | None) -> date | None:
    """标题里的年份 + 类别定报告期；标题没写年份就不猜。"""
    if report_type is None:
        return None
    match = re.search(r"(20\d{2})\s*年", title)
    if match is None:
        return None
    month, day = PERIOD_END[report_type]
    return date(int(match.group(1)), month, day)


def exchange_of(code: str) -> str:
    """按代码段定交易所：沪 60/68/90 开头，深 00/30/20 开头，其余归北交所。"""
    if code.startswith(("60", "68", "90")):
        return "SSE"
    if code.startswith(("00", "30", "20")):
        return "SZSE"
    return "BSE"


def _row(exchange: str, code: str, name: str, title: str, published_at: datetime,
         source: str, url: str, raw_ref: str, fetched_at: datetime,
         label: str = "") -> dict:
    report_type = report_type_of(title, label)
    return {"security_id": "", "exchange": exchange, "code": code, "name": name,
            "title": title, "report_type": report_type, "notice_kind": notice_kind_of(title),
            "report_period": report_period_of(title, report_type),
            "published_at": published_at.astimezone(timezone.utc), "source": source,
            "url": url, "raw_ref": raw_ref, "fetched_at": fetched_at}


def _jsonp(text: str) -> dict:
    return json.loads(text[text.index("(") + 1: text.rindex(")")])


def _request_with_retry(fn, attempts: int = 3):
    """单页网络瞬断重试（指数退避），避免翻页中途单次 10054 导致整批重来。"""
    last_err = None
    for idx in range(attempts):
        try:
            return fn()
        except (requests.exceptions.RequestException, OSError) as exc:
            last_err = exc
            if idx < attempts - 1:
                time.sleep(2.0 * (idx + 1))
    raise last_err


def fetch_sse_disclosures(day: date) -> list[dict]:
    """上交所全部公告，按 BULLETIN_TYPE_DESC 与标题筛定期报告类；每页至少隔 1 秒。"""
    rows = []
    page = 1
    while True:
        params = {"jsonCallBack": "jsonpCallback", "isPagination": "true",
                  "pageHelp.pageSize": "100", "pageHelp.pageCount": "50",
                  "pageHelp.pageNo": str(page), "pageHelp.beginPage": str(page),
                  "pageHelp.cacheSize": "1", "pageHelp.endPage": str(page),
                  "START_DATE": day.isoformat(), "END_DATE": day.isoformat(),
                  "SECURITY_CODE": "", "TITLE": "", "BULLETIN_TYPE": "", "stockType": "",
                  "productId": "", "reportType2": "DQBG", "reportType": "ALL",
                  "beginDate": day.isoformat(), "endDate": day.isoformat()}
        requested = datetime.now(timezone.utc)
        response = _request_with_retry(
            lambda p=params: requests.get(SSE_URL, params=p, headers=SSE_HEADERS, timeout=60)
        )
        ref = str(write_http_bytes("sse", "queryCompanyBulletinNew", SSE_URL, params,
                                   response.content, requested, response.status_code))
        response.raise_for_status()
        pagehelp = _jsonp(response.text)["pageHelp"]
        fetched_at = datetime.now(timezone.utc)
        for item in (row[0] for row in pagehelp["data"]):
            label = item["BULLETIN_TYPE_DESC"]
            if report_type_of(item["TITLE"], label) is None:
                continue
            rows.append(_row("SSE", item["SECURITY_CODE"], item["SECURITY_NAME"], item["TITLE"],
                             datetime.combine(day, datetime.min.time(), BJ),
                             "sse", "http://www.sse.com.cn" + item["URL"], ref, fetched_at, label))
        time.sleep(EXCHANGE_PAUSE)
        if page >= pagehelp["pageCount"]:
            return rows
        page += 1


def fetch_szse_disclosures(day: date) -> list[dict]:
    """深交所定期报告频道全取；全量公告频道只取其中的更正 / 补充，避免混入无关公告。"""
    rows = []
    for channel, keep_all in (("fixed_disc", True), ("listedNotice_disc", False)):
        page = 1
        while True:
            payload = {"seDate": [day.isoformat(), day.isoformat()],
                       "channelCode": [channel], "pageSize": 50, "pageNum": page}
            requested = datetime.now(timezone.utc)
            response = _request_with_retry(
                lambda pl=payload: requests.post(SZSE_URL, json=pl, headers=SZSE_HEADERS, timeout=60)
            )
            ref = str(write_http_bytes("szse", "annList", SZSE_URL, payload, response.content,
                                       requested, response.status_code))
            response.raise_for_status()
            body = response.json()
            fetched_at = datetime.now(timezone.utc)
            for item in body["data"]:
                if not keep_all and notice_kind_of(item["title"]) == "定期报告":
                    continue
                if report_type_of(item["title"]) is None:
                    continue
                stamp = datetime.strptime(item["publishTime"], "%Y-%m-%d %H:%M:%S")
                rows.append(_row("SZSE", item["secCode"][0], item["secName"][0], item["title"],
                                 stamp.replace(tzinfo=BJ), "szse",
                                 "https://disc.static.szse.cn/download" + item["attachPath"],
                                 ref, fetched_at))
            time.sleep(EXCHANGE_PAUSE)
            if page * 50 >= body["announceCount"]:
                break
            page += 1
    return rows


def fetch_em_disclosures(day: date) -> list[dict]:
    """东财公告作对照，同时覆盖北交所；每页请求前隔 6 秒，限流直接抛原文不重试。"""
    rows = []
    page = 1
    while True:
        params = {"page_size": "100", "page_index": str(page), "ann_type": "A",
                  "client_source": "web", "begin_time": day.isoformat(),
                  "end_time": day.isoformat(), "f_node": "0", "s_node": "0"}
        time.sleep(EM_PAUSE)
        requested = datetime.now(timezone.utc)
        response = requests.get(EM_URL, params=params, headers=EM_HEADERS, timeout=60)
        ref = str(write_http_bytes("eastmoney", "np_anotice", EM_URL, params, response.content,
                                   requested, response.status_code))
        response.raise_for_status()
        payload = json.loads(response.text)
        if not payload["success"]:
            raise RuntimeError(response.text)
        data = payload["data"]
        fetched_at = datetime.now(timezone.utc)
        for item in data["list"]:
            if report_type_of(item["title"]) is None:
                continue
            codes = [c for c in item["codes"] if "A" in c["ann_type"].split(",")]
            if not codes:
                continue
            code = codes[0]["stock_code"]
            stamp = datetime.strptime(item["display_time"][:19], "%Y-%m-%d %H:%M:%S")
            rows.append(_row(exchange_of(code), code, codes[0]["short_name"], item["title"],
                             stamp.replace(tzinfo=BJ), "eastmoney",
                             f"https://data.eastmoney.com/notices/detail/{code}/{item['art_code']}.html",
                             ref, fetched_at))
        if page * 100 >= data["total_hits"]:
            return rows
        page += 1


def fetch_disclosures(day: date) -> dict:
    """当天定期报告清单：交易所为主、东财对照，逐源落 std 与 raw，返回条数与对不上身份的条目。"""
    folder = DISCLOSURES_ROOT / f"day={day.isoformat()}"
    unmatched, counts = [], {}
    for source, fetcher in (("sse", fetch_sse_disclosures), ("szse", fetch_szse_disclosures),
                            ("eastmoney", fetch_em_disclosures)):
        frame = pd.DataFrame(fetcher(day), columns=COLUMNS)
        frame = frame.drop_duplicates(["source", "code", "title"]).sort_values(["code", "title"])
        for index, row in frame.iterrows():
            try:
                frame.loc[index, "security_id"] = resolve(row["exchange"], row["code"], day)
            except LookupError:
                unmatched.append({"source": source, "exchange": row["exchange"],
                                  "code": row["code"], "title": row["title"]})
        write_parquet(frame, folder / f"{source}.parquet")
        counts[source] = len(frame)
    return {"day": day.isoformat(), "rows": sum(counts.values()), "sources": counts,
            "unmatched": unmatched}


def load_disclosures(day: date) -> pd.DataFrame:
    """某天全部来源的定期报告清单（std）。"""
    files = sorted((DISCLOSURES_ROOT / f"day={day.isoformat()}").glob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def ingest_new_disclosures(day: date, root: Path | None = None) -> dict:
    """按 day 与前一交易日清单抓三表入库；证据类型由公告日期与观察时刻自动判定。"""
    days = trading_days_between("SSE", day - timedelta(days=10), day)[-2:]
    events = pd.concat([load_disclosures(one) for one in days], ignore_index=True)
    stocks = universe(day)
    classes = financial_asset_classes()
    securities, unmatched = {}, []
    for (exchange, code), part in events.groupby(["exchange", "code"], sort=True):
        listed = stocks[(stocks.exchange == exchange) & (stocks.code == code)]
        if listed.empty:
            unmatched.append({"exchange": exchange, "code": code,
                              "titles": sorted(part.title.unique())})
            continue
        security = listed.iloc[0].to_dict()
        security["asset_class"], security["classification_ref"] = classes.get(
            code, ("GENERIC", "申万银行/保险官方成分之外;工商映射"))
        securities[security["security_id"]] = security
    if not securities:
        return {"day": day.isoformat(), "days": [one.isoformat() for one in days],
                "events": len(events), "securities": 0, "fetched": [],
                "failed": [], "rows_added": 0,
                "rows_added_by_evidence": {},
                "unmatched": unmatched}
    previous = load_financials(security_ids=list(securities.keys()), root=root)
    latest = {tuple(row[key] for key in KEY): row for row in
              previous.sort_values("version_seen_at").to_dict("records")} if not previous.empty else {}
    del previous
    evidence, fetched, failed, added = Counter(), [], [], 0
    for security in securities.values():
        try:
            frame = fetch_sina_financials(security)
        except Exception as error:
            failed.append({"code": security["code"], "error": repr(error)})
            continue
        for row in frame.sort_values("version_seen_at").to_dict("records"):
            key = tuple(row[name] for name in KEY)
            old = latest.get(key)
            if old is not None and old["value"] == row["value"]:
                continue
            evidence["OBSERVED_CHANGE" if old is not None else row["pit_evidence"]] += 1
            latest[key] = row
        rows = ingest_financials(frame, root=root)
        added += rows
        fetched.append({"code": security["code"], "rows": rows})
    del latest
    gc.collect()
    return {"day": day.isoformat(), "days": [one.isoformat() for one in days],
            "events": len(events), "securities": len(securities), "fetched": fetched,
            "failed": failed, "rows_added": added,
            "rows_added_by_evidence": dict(sorted(evidence.items())),
            "unmatched": unmatched}
