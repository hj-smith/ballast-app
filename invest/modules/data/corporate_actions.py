"""公司行动（派息、送股、转增、配股）逐行动入库与对账。

依据《新系统设计说明 v0.4》§3.3、§3.4 与派活单 INV-015：
- std `数据/std/corporate_actions/corporate_actions.parquet`，一行一个行动：同一天的派息和
  送股是两行，不压成一行；业务键 `security_id + action_type + (ex_date 或 announce_date)`，
  同键多源时一行一源存（`source` 区分），不覆盖。
- 每股金额、比例一律"每股"口径：新浪、巨潮、东财原文都是"每 10 股"，入库时除 10
  （"10 派 3"存 0.3，"10 送 2"存 0.2）；不适用的列为 None，不用 0 代替。
- `available_at` 按 B1 规则用 `available_at(exchange, announce_date)`：只有日期的公告 → 次一交易日开盘。
- 三个源各自的边界：新浪（主源，逐只，分红表 + 配股表）没有派息日和原文方案文字；巨潮有
  派息日、股份到账日和原文方案文字，但没有配股；东财（对照，按报告期全市场一次拉）只有
  送转比例、现金分红比例和公告日期。缺的照实为 None，不猜。
- 新浪配股表没有进度列，配股行的 `plan_status` 为 None（不猜"实施"）；东财的表是配股之外
  的现金分红与送转，不产 RIGHTS 行。
- 巨潮接口只对股票有历史分红表；非股票不调巨潮。ETF 分红另走新浪 getJJFHAll
  （主源，每十份除十、使用场内日期）与东财 fund_fh_em（年度对照，元/份）。ETF 的 std
  只写新浪场内主源，东财全部留 raw 与 scratch 对照，避免场内/场外日期键不同而重复派息。基金历史表
  没有公告日，announce_date / available_at 留空；实施状态按已定基金分红记录的表语义标记。
- 复权因子对账用 §3.4 的交易所口径算除权参考价，与新浪后复权因子在除权日前后的比值比，
  差在万分之五以内算对上。因子由 `modules.data.bars` 落在 `std/adj_factor`，本卡只读。
"""
from __future__ import annotations

import ast
import json
import time
from pathlib import Path
from datetime import date, datetime, timedelta, timezone

import akshare as ak
import pandas as pd
import requests

from invest.platform.persistence.files import write_parquet
from invest.modules.data.bars import ADJ_FACTOR_ROOT, _read_partitions, load_daily
from invest.modules.data.securities import get_security, resolve, universe
from invest.platform.calendar import available_at
from invest.platform.persistence.raw import write_http_bytes, write_sdk_frame
from invest.platform.runtime.paths import STD_ROOT, SYSTEM_ROOT

BJ = timezone(timedelta(hours=8))
STD_CORPORATE_ACTIONS_PATH = STD_ROOT / "corporate_actions" / "corporate_actions.parquet"

SOURCE_SINA = "sina"
SOURCE_CNINFO = "cninfo"
SOURCE_EM = "eastmoney"
ENDPOINT_SINA_DIVIDEND = "stock_history_dividend_detail"
ENDPOINT_CNINFO_DIVIDEND = "stock_dividend_cninfo"
ENDPOINT_EM_DIVIDEND = "stock_fhps_em"
PAUSE_SECONDS = 1.2
EM_PAUSE_SECONDS = 6.0
ENDPOINT_SINA_ETF_DIVIDEND = "FdFundService.getJJFHAll"
ENDPOINT_EM_FUND_DIVIDEND = "fund_fh_em"
ETF_IMPLEMENTED_STATUS = "实施（表语义：基金分红记录）"
ETF_PAUSE_SECONDS = 1.0
ETF_HTTP = requests.Session()

DATE_COLUMNS = ["announce_date", "record_date", "ex_date", "pay_date", "listing_date"]
CORPORATE_ACTION_COLUMNS = [
    "security_id", "action_type", "cash_per_share", "ratio_per_share", "rights_price",
    "announce_date", "record_date", "ex_date", "pay_date", "listing_date",
    "available_at", "plan_status", "plan_text", "source", "fetched_at", "raw_ref",
]
RECONCILE_FIELDS = [
    "cash_per_share", "ratio_per_share", "rights_price",
    "announce_date", "record_date", "ex_date", "pay_date", "listing_date",
]
FACTOR_REL_TOLERANCE = 0.0005  # 万分之五


def _to_date(value) -> date | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).date()


def _per_share(per_ten) -> float | None:
    """原文"每 10 股"→ 每股；缺失返回 None。"""
    if per_ten is None or pd.isna(per_ten):
        return None
    return float(per_ten) / 10.0


def _row(security_id: str, action_type: str, *, exchange: str, source: str,
         fetched_at: datetime, raw_ref: str, cash_per_share=None, ratio_per_share=None,
         rights_price=None, announce_date=None, record_date=None, ex_date=None,
         pay_date=None, listing_date=None, plan_status=None, plan_text=None) -> dict:
    announce = _to_date(announce_date)
    return {
        "security_id": security_id,
        "action_type": action_type,
        "cash_per_share": cash_per_share,
        "ratio_per_share": ratio_per_share,
        "rights_price": rights_price,
        "announce_date": announce,
        "record_date": _to_date(record_date),
        "ex_date": _to_date(ex_date),
        "pay_date": _to_date(pay_date),
        "listing_date": _to_date(listing_date),
        "available_at": None if announce is None else available_at(exchange, announce),
        "plan_status": plan_status,
        "plan_text": plan_text,
        "source": source,
        "fetched_at": fetched_at,
        "raw_ref": raw_ref,
    }


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=CORPORATE_ACTION_COLUMNS)


def fetch_sina_actions(security_id: str, exchange: str, code: str,
                       fetched_at: datetime) -> pd.DataFrame:
    """新浪分红表 + 配股表 一 只证券的全部行动；两张表都原样落 raw。"""
    rows: list[dict] = []

    params = {"symbol": code, "indicator": "分红"}
    frame = ak.stock_history_dividend_detail(**params)
    raw_ref = str(write_sdk_frame(SOURCE_SINA, ENDPOINT_SINA_DIVIDEND, params, frame))
    time.sleep(PAUSE_SECONDS)
    if not frame.empty:
        for announce, bonus, transfer, cash, status, ex, record, listing in zip(
            frame["公告日期"], frame["送股"], frame["转增"], frame["派息"], frame["进度"],
            frame["除权除息日"], frame["股权登记日"], frame["红股上市日"],
        ):
            common = dict(exchange=exchange, source=SOURCE_SINA, fetched_at=fetched_at,
                          raw_ref=raw_ref, announce_date=announce, record_date=record,
                          ex_date=ex, listing_date=listing, plan_status=status)
            rows.append(_row(security_id, "CASH_DIVIDEND", cash_per_share=_per_share(cash),
                             **common))
            if _per_share(bonus):
                rows.append(_row(security_id, "BONUS_SHARE",
                                 ratio_per_share=_per_share(bonus), **common))
            if _per_share(transfer):
                rows.append(_row(security_id, "TRANSFER_SHARE",
                                 ratio_per_share=_per_share(transfer), **common))

    params = {"symbol": code, "indicator": "配股"}
    frame = ak.stock_history_dividend_detail(**params)
    raw_ref = str(write_sdk_frame(SOURCE_SINA, ENDPOINT_SINA_DIVIDEND, params, frame))
    time.sleep(PAUSE_SECONDS)
    if not frame.empty:
        for announce, ratio, price, ex, record, listing in zip(
            frame["公告日期"], frame["配股方案"], frame["配股价格"], frame["除权日"],
            frame["股权登记日"], frame["配股上市日"],
        ):
            rows.append(_row(
                security_id, "RIGHTS", exchange=exchange, source=SOURCE_SINA,
                fetched_at=fetched_at, raw_ref=raw_ref, ratio_per_share=_per_share(ratio),
                rights_price=None if pd.isna(price) else float(price),
                announce_date=announce, record_date=record, ex_date=ex, listing_date=listing,
            ))
    return pd.DataFrame(rows, columns=CORPORATE_ACTION_COLUMNS)


def fetch_cninfo_actions(security_id: str, exchange: str, code: str,
                         fetched_at: datetime) -> pd.DataFrame:
    """巨潮历史分红表：有派息日、股份到账日与原文方案文字；无配股。

    该证券没有分红记录时巨潮回空表，AKShare 包装取列报 KeyError——由 ingest 记成来源失败原文。
    """
    frame = ak.stock_dividend_cninfo(symbol=code)
    raw_ref = str(write_sdk_frame(SOURCE_CNINFO, ENDPOINT_CNINFO_DIVIDEND,
                                  {"symbol": code}, frame))
    time.sleep(PAUSE_SECONDS)
    rows: list[dict] = []
    if frame.empty:
        return _empty()
    for announce, bonus, transfer, cash, ex, record, pay, listing, text in zip(
        frame["实施方案公告日期"], frame["送股比例"], frame["转增比例"], frame["派息比例"],
        frame["除权日"], frame["股权登记日"], frame["派息日"], frame["股份到账日"],
        frame["实施方案分红说明"],
    ):
        common = dict(exchange=exchange, source=SOURCE_CNINFO, fetched_at=fetched_at,
                      raw_ref=raw_ref, announce_date=announce, record_date=record,
                      ex_date=ex, pay_date=pay, listing_date=listing,
                      plan_status="实施", plan_text=None if pd.isna(text) else str(text))
        rows.append(_row(security_id, "CASH_DIVIDEND", cash_per_share=_per_share(cash),
                         **common))
        if _per_share(bonus):
            rows.append(_row(security_id, "BONUS_SHARE", ratio_per_share=_per_share(bonus),
                             **common))
        if _per_share(transfer):
            rows.append(_row(security_id, "TRANSFER_SHARE",
                             ratio_per_share=_per_share(transfer), **common))
    return pd.DataFrame(rows, columns=CORPORATE_ACTION_COLUMNS)


def _exchange_of(code: str) -> str:
    """东财全市场表只给代码，按号段定交易所（与 securities.BOARD_BY_PREFIX 同一套号段）。"""
    if code[0] in ("6", "5"):   # 6 沪市股票、5 沪市基金
        return "SSE"
    if code[0] in ("0", "3", "1"):  # 0/3 深市股票、1 深市基金
        return "SZSE"
    return "BSE"


def fetch_em_actions(report_date: date, fetched_at: datetime) -> tuple[pd.DataFrame, list[str]]:
    """东财按报告期一次拉全市场分红送配；代码在主数据里查不到的进未对应清单。

    `最新公告日期` 对应新浪/巨潮的实现公告日（实测招行 2026-07-04 两边一致），作 `announce_date`；
    东财自己的 `预案公告日` 是预案披露日（招行为 2026-03-28），另在 raw 里保留，不入本表。
    """
    report = report_date.strftime("%Y%m%d")
    frame = ak.stock_fhps_em(date=report)
    raw_ref = str(write_sdk_frame(SOURCE_EM, ENDPOINT_EM_DIVIDEND, {"date": report}, frame))
    time.sleep(EM_PAUSE_SECONDS)
    today = fetched_at.astimezone(BJ).date()
    rows: list[dict] = []
    unmapped: list[str] = []
    for code, bonus, transfer, cash, announce, record, ex, status in zip(
        frame["代码"], frame["送转股份-送转比例"], frame["送转股份-转股比例"],
        frame["现金分红-现金分红比例"], frame["最新公告日期"], frame["股权登记日"],
        frame["除权除息日"], frame["方案进度"],
    ):
        code = str(code).zfill(6)
        exchange = _exchange_of(code)
        try:
            security_id = resolve(exchange, code, today)
        except LookupError:
            unmapped.append(f"{exchange}.{code}")
            continue
        common = dict(exchange=exchange, source=SOURCE_EM, fetched_at=fetched_at,
                      raw_ref=raw_ref, announce_date=announce, record_date=record, ex_date=ex,
                      plan_status=status)
        rows.append(_row(security_id, "CASH_DIVIDEND", cash_per_share=_per_share(cash),
                         **common))
        if _per_share(bonus):
            rows.append(_row(security_id, "BONUS_SHARE", ratio_per_share=_per_share(bonus),
                             **common))
        if _per_share(transfer):
            rows.append(_row(security_id, "TRANSFER_SHARE", ratio_per_share=_per_share(transfer),
                             **common))
    return pd.DataFrame(rows, columns=CORPORATE_ACTION_COLUMNS), unmapped


def fetch_sina_etf_actions(security_id: str, exchange: str, code: str,
                           fetched_at: datetime, start: date = date(2015, 1, 1)
                           ) -> pd.DataFrame:
    """新浪基金分红历史：每十份金额除十，ETF 只用场内除息日、场内发放日。

    两张基金历史分红表均为已定分红记录，进度按掌门核定的表语义标记；没有公告日，
    announce_date 与 available_at 留空。JSON 原文（包括空分红、拆分等非本卡字段）全存 raw。
    """
    url = ("https://stock.finance.sina.com.cn/fundInfo/api/openapi.php/"
           + ENDPOINT_SINA_ETF_DIVIDEND)
    params = {"symbol": code}
    requested_at = datetime.now(timezone.utc)
    response = ETF_HTTP.get(url, params=params, timeout=30)
    raw_ref = str(write_http_bytes(SOURCE_SINA, ENDPOINT_SINA_ETF_DIVIDEND, url, params,
                                   response.content, requested_at, response.status_code))
    response.raise_for_status()
    time.sleep(ETF_PAUSE_SECONDS)
    return _sina_etf_from_raw(security_id, exchange, fetched_at, raw_ref, start)


def _sina_etf_from_raw(security_id: str, exchange: str, fetched_at: datetime,
                        raw_ref: str, start: date) -> pd.DataFrame:
    """网络返回与已取得的 raw 共用同一映射；续跑不重取已有证券。"""
    data = json.loads(Path(raw_ref).read_text(encoding="utf-8"))["result"]["data"]
    rows = []
    for item in data["fh"]:
        ex_date = _to_date(item["cqcxr_cn"] or None)
        record_date = _to_date(item["qydjr"] or None)
        if (ex_date or record_date) < start:
            continue
        rows.append(_row(
            security_id, "CASH_DIVIDEND", exchange=exchange, source=SOURCE_SINA,
            fetched_at=fetched_at, raw_ref=raw_ref,
            cash_per_share=_per_share(item["sqhlmsf"]),
            record_date=record_date, ex_date=ex_date,
            pay_date=item["hlffr_cn"] or None, plan_status=ETF_IMPLEMENTED_STATUS,
        ))
    return pd.DataFrame(rows, columns=CORPORATE_ACTION_COLUMNS)


def fetch_em_etf_actions(year: int, fetched_at: datetime, etfs: pd.DataFrame,
                         page_raw_refs: dict[int, str] | None = None
                         ) -> tuple[pd.DataFrame, list[str], list[dict]]:
    """东财年度全市场基金分红对照，逐页请求并间隔至少六秒，原文与原始表均存 raw。

    与 AKShare fund_fh_em 使用同一接口与列映射；直接读 pageinfo 决定页数，避免
    page=-1 内部连续请求。只映射当日在市 ETF，其他基金与 LOF 不入本表。
    """
    url = "https://fund.eastmoney.com/Data/funddataIndex_Interface.aspx"
    mapping = {(row.exchange, row.code): row.security_id
               for row in etfs.itertuples(index=False)}
    scope_codes = set(etfs["code"])
    rows = []
    unmapped = []
    anomalies = []
    page_raw_refs = page_raw_refs or {}
    page, total_pages = 1, 1
    while page <= total_pages:
        params = {"dt": "8", "page": str(page), "rank": "BZDM", "sort": "desc",
                  "gs": "", "ftype": "", "year": str(year)}
        if page in page_raw_refs:
            raw_ref = page_raw_refs[page]
            text = Path(raw_ref).read_text(encoding="utf-8-sig")
        else:
            requested_at = datetime.now(timezone.utc)
            response = ETF_HTTP.get(url, params=params, timeout=30)
            raw_ref = str(write_http_bytes(SOURCE_EM, ENDPOINT_EM_FUND_DIVIDEND, url, params,
                                           response.content, requested_at, response.status_code))
            response.raise_for_status()
            text = response.text
        page_info = ast.literal_eval(text[text.find("=") + 1:text.find(";")])
        if page == 1:
            total_pages = page_info[0]
        if page_info[0] != total_pages:
            anomalies.append({"page": page, "expected_pages": total_pages,
                              "reported_pages": page_info[0], "raw_ref": raw_ref})
        data = ast.literal_eval(text[text.find("[["):text.find(";var jjfh_jjgs")])
        frame = pd.DataFrame(data, columns=["基金代码", "基金简称", "权益登记日", "除息日期",
                                            "分红", "分红发放日", "-"])
        if page not in page_raw_refs:
            write_sdk_frame(SOURCE_EM, ENDPOINT_EM_FUND_DIVIDEND, params, frame)
            time.sleep(EM_PAUSE_SECONDS)
        for code, name, record, ex, cash, pay, extra in frame.itertuples(index=False, name=None):
            code = str(code).zfill(6)
            exchange = _exchange_of(code)
            security_id = mapping.get((exchange, code))
            if security_id is None:
                # 普通开放式基金、LOF 不在范围内；目标 ETF 交易所对不上则列出。
                if code in scope_codes:
                    unmapped.append(f"{exchange}.{code}")
                continue
            rows.append(_row(
                security_id, "CASH_DIVIDEND", exchange=exchange, source=SOURCE_EM,
                fetched_at=fetched_at, raw_ref=raw_ref, cash_per_share=float(cash),
                record_date=record or None, ex_date=ex or None, pay_date=pay or None,
                plan_status=ETF_IMPLEMENTED_STATUS,
            ))
        print(f"东财基金分红 {year} 年第 {page}/{total_pages} 页，累计在市 ETF {len(rows)} 条",
              flush=True)
        page += 1
    return pd.DataFrame(rows, columns=CORPORATE_ACTION_COLUMNS), unmapped, anomalies


def reconcile_etf_comparison(primary: pd.DataFrame, comparison: pd.DataFrame
                             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """新浪场内主源与 raw 东财对照逐字段核对；行动日不匹配的另列，不入有效 std。"""
    keys = ["security_id", "action_type", "ex_date"]
    joined = primary.merge(comparison, on=keys, suffixes=("_sina", "_eastmoney"))
    unmatched = comparison.merge(primary[keys], on=keys, how="left", indicator=True)
    unmatched = unmatched[unmatched["_merge"] == "left_only"].drop(columns="_merge")
    rows = []
    for item in joined.to_dict("records"):
        for field in RECONCILE_FIELDS:
            a = item[field] if field in keys else item[field + "_sina"]
            b = item[field] if field in keys else item[field + "_eastmoney"]
            if pd.isna(a) or pd.isna(b):
                agree = None
            elif field in DATE_COLUMNS:
                agree = _to_date(a) == _to_date(b)
            else:
                agree = abs(a - b) <= 1e-9
            rows.append({"security_id": item["security_id"], "action_type": item["action_type"],
                         "action_date": item["ex_date"], "field": field,
                         "sina": a, "eastmoney": b, "agree": agree})
    columns = ["security_id", "action_type", "action_date", "field", "sina", "eastmoney", "agree"]
    return pd.DataFrame(rows, columns=columns), unmatched.reset_index(drop=True)


def ingest_etf_actions(on_date: date, start: date = date(2015, 1, 1),
                       em_years: tuple[int, ...] = (),
                       sina_raw_refs: dict[str, str] | None = None,
                       em_raw_refs: dict[int, dict[int, str]] | None = None) -> dict:
    """在市 ETF 串行回补：std 只写新浪场内主源，东财年度对照只留 raw 与 scratch。

    来源出错直接报原文停止；已取得的 raw 可由调用者提供，不重取。
    sina_raw_refs 是 security_id → raw 路径；em_raw_refs 是年份 → 页码 → raw 路径。
    """
    fetched_at = datetime.now(timezone.utc)
    etfs = universe(on_date, ("ETF",)).sort_values(["exchange", "code"])
    blocks = []
    sina_raw_refs = sina_raw_refs or {}
    for index, item in enumerate(etfs.itertuples(index=False), 1):
        if item.security_id in sina_raw_refs:
            frame = _sina_etf_from_raw(item.security_id, item.exchange, fetched_at,
                                       sina_raw_refs[item.security_id], start)
        else:
            frame = fetch_sina_etf_actions(item.security_id, item.exchange, item.code,
                                           fetched_at, start)
        blocks.append(frame)
        if index % 25 == 0 or index == len(etfs):
            print(f"新浪 ETF {index}/{len(etfs)} 只，累计 {sum(len(b) for b in blocks)} 条",
                  flush=True)
    actions = pd.concat(blocks, ignore_index=True)
    std_rows = _write_actions(actions)
    print(f"新浪 ETF 主源已入库 {len(actions)} 行，std 累计 {std_rows} 行；东财只作 raw 对照",
          flush=True)
    unmapped = []
    em_status = {}
    comparison_blocks = []
    em_raw_refs = em_raw_refs or {}
    for year in em_years:
        frame, missing, anomalies = fetch_em_etf_actions(
            year, fetched_at, etfs, em_raw_refs.get(year))
        comparison_blocks.append(frame)
        unmapped += missing
        em_status[str(year)] = {"status": "部分" if anomalies else "完整",
                                "rows": len(frame), "page_anomalies": anomalies}
    comparison_rows = sum(len(block) for block in comparison_blocks)
    if comparison_blocks:
        comparison = pd.concat(comparison_blocks, ignore_index=True)
        for column in DATE_COLUMNS:
            comparison[column] = pd.to_datetime(comparison[column])
            actions[column] = pd.to_datetime(actions[column])
        folder = SYSTEM_ROOT / "scratch" / "INV-021"
        folder.mkdir(parents=True, exist_ok=True)
        comparison.to_parquet(folder / "东财ETF对照.parquet", index=False)
        recon, unmatched = reconcile_etf_comparison(
            actions[actions["ex_date"] <= pd.Timestamp(on_date)],
            comparison[comparison["ex_date"] <= pd.Timestamp(on_date)])
        names = etfs[["security_id", "code", "name"]]
        recon.merge(names, on="security_id").to_csv(
            folder / "逐字段对照.csv", index=False, encoding="utf-8-sig")
        recon[recon["agree"] == False].merge(names, on="security_id").to_csv(
            folder / "对照差异.csv", index=False, encoding="utf-8-sig")
        unmatched.merge(names, on="security_id").to_csv(
            folder / "未匹配行动日.csv", index=False, encoding="utf-8-sig")
    return {
        "fetched_at": fetched_at.isoformat(), "on_date": on_date.isoformat(),
        "start": start.isoformat(), "etfs": len(etfs),
        "securities_with_dividends": actions["security_id"].nunique(),
        "rows_written": len(actions), "by_source": actions["source"].value_counts().to_dict(),
        "missing_announce_date": int(actions["announce_date"].isna().sum()),
        "unmapped": unmapped, "eastmoney": em_status,
        "comparison_rows": comparison_rows, "std_rows": std_rows,
    }


def _write_actions(frame: pd.DataFrame) -> int:
    """并入 std：同一 security_id + action_type + 行动日 + source 以新的一次为准。"""
    if STD_CORPORATE_ACTIONS_PATH.exists():
        frame = pd.concat([pd.read_parquet(STD_CORPORATE_ACTIONS_PATH), frame],
                          ignore_index=True)
    frame = frame.copy()
    for column in DATE_COLUMNS:
        frame[column] = pd.to_datetime(frame[column])
    frame["_key_date"] = frame["ex_date"].fillna(frame["announce_date"])
    frame = (
        frame.drop_duplicates(subset=["security_id", "action_type", "_key_date", "source"],
                              keep="last")
        .sort_values(["security_id", "action_type", "_key_date", "source"])
        .drop(columns="_key_date")
        .reset_index(drop=True)
    )
    STD_CORPORATE_ACTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(frame, STD_CORPORATE_ACTIONS_PATH)
    return len(frame)


FETCHERS = {SOURCE_SINA: fetch_sina_actions, SOURCE_CNINFO: fetch_cninfo_actions}
# 巨潮只对股票有历史分红表；ETF 由 ingest_etf_actions 单独接基金分红口径。
STOCK_ONLY_SOURCES = {SOURCE_CNINFO}


def ingest_corporate_actions(security_ids: list[str], sources: tuple[str, ...] = (SOURCE_SINA,)
                             ) -> dict:
    """逐只串行取数 → std；来源失败原文记下不中断，别的标的继续。"""
    fetched_at = datetime.now(timezone.utc)
    today = fetched_at.astimezone(BJ).date()
    securities = {security_id: get_security(security_id, today) for security_id in security_ids}
    stats = {
        source: {"ok": 0, "failed": 0, "rows": 0, "skipped": [], "errors": {}}
        for source in sources
    }
    blocks: list[pd.DataFrame] = []
    for source in sources:
        fetch = FETCHERS[source]
        for security_id in security_ids:
            security = securities[security_id]
            if source in STOCK_ONLY_SOURCES and security["instrument_type"] != "STOCK":
                stats[source]["skipped"].append(security_id)
                continue
            try:
                frame = fetch(security_id, security["exchange"], security["code"], fetched_at)
                stats[source]["ok"] += 1
                stats[source]["rows"] += len(frame)
                blocks.append(frame)
            except Exception as error:  # 来源失败要原文报回，不中断其他标的/来源
                stats[source]["failed"] += 1
                stats[source]["errors"][security_id] = f"{type(error).__name__}: {error}"

    rows_written = sum(len(block) for block in blocks)
    std_rows = _write_actions(pd.concat(blocks, ignore_index=True)) if blocks else None
    return {
        "fetched_at": fetched_at.isoformat(),
        "securities": len(security_ids),
        "sources": stats,
        "rows_written": rows_written,
        "std_rows": std_rows,
    }


def ingest_em_actions(report_dates: tuple[date, ...]) -> dict:
    """东财对照源：按报告期全市场一次拉（每次间隔 ≥6 秒；限流就停）。"""
    fetched_at = datetime.now(timezone.utc)
    blocks: list[pd.DataFrame] = []
    unmapped: list[str] = []
    for report_date in report_dates:
        frame, missing = fetch_em_actions(report_date, fetched_at)
        blocks.append(frame)
        unmapped += missing
    std_rows = _write_actions(pd.concat(blocks, ignore_index=True))
    return {
        "fetched_at": fetched_at.isoformat(),
        "report_dates": [d.isoformat() for d in report_dates],
        "rows_written": sum(len(block) for block in blocks),
        "std_rows": std_rows,
        "unmapped": unmapped,
    }


def _action_dates(frame: pd.DataFrame) -> pd.Series:
    return frame["ex_date"].fillna(frame["announce_date"])


def load_corporate_actions(security_id: str | None = None, start: date | None = None,
                           end: date | None = None, sources: tuple[str, ...] | None = None
                           ) -> pd.DataFrame:
    """读 std 行动表：按证券、来源、行动日（除权日，缺则公告日）在 [start, end] 内过滤。"""
    if not STD_CORPORATE_ACTIONS_PATH.exists():
        raise FileNotFoundError(
            f"{STD_CORPORATE_ACTIONS_PATH} 还不存在，先跑 ingest_corporate_actions")
    frame = pd.read_parquet(STD_CORPORATE_ACTIONS_PATH)
    if security_id is not None:
        frame = frame[frame["security_id"] == security_id]
    if sources is not None:
        frame = frame[frame["source"].isin(sources)]
    days = _action_dates(frame)
    if start is not None:
        frame = frame[days >= pd.Timestamp(start)]
        days = _action_dates(frame)
    if end is not None:
        frame = frame[days <= pd.Timestamp(end)]
    return frame.sort_values(["security_id", "action_type"]).reset_index(drop=True)


def reference_price(pre_close: float, cash_per_share: float | None = None,
                    bonus_ratio: float | None = None, transfer_ratio: float | None = None,
                    rights_ratio: float | None = None,
                    rights_price: float | None = None) -> tuple[float, float]:
    """§3.4 交易所口径：除权（息）参考价与 price_k = 前收 / 参考价。

    参考价 = [(前收 − 每股现金) + 配股价 × 每股配股比例] / (1 + 送转比例 + 配股比例)；
    无偿送转不乘配股价，比例先还原到同一旧股基数（这张表里各源都已是每股口径）。
    """
    cash = cash_per_share or 0.0
    bonus = bonus_ratio or 0.0
    transfer = transfer_ratio or 0.0
    rights = rights_ratio or 0.0
    paid = rights_price * rights if rights else 0.0
    reference = ((pre_close - cash) + paid) / (1 + bonus + transfer + rights)
    return reference, pre_close / reference


_CA_TABLE_CACHE: dict[str, object] = {"mtime": None, "df": None}


def _load_clean_actions_cached() -> pd.DataFrame:
    """缓存全市场去重后的有效分红送转配股表（与 multi_year 保持 100% 同口径优先级：sina > cninfo > eastmoney）。"""
    if not STD_CORPORATE_ACTIONS_PATH.exists():
        return pd.DataFrame(columns=["security_id", "ex_date", "cash", "shares", "paid"])
    mtime = STD_CORPORATE_ACTIONS_PATH.stat().st_mtime
    if _CA_TABLE_CACHE["mtime"] == mtime and _CA_TABLE_CACHE["df"] is not None:
        return _CA_TABLE_CACHE["df"]  # type: ignore[return-value]
    rows = pd.read_parquet(
        STD_CORPORATE_ACTIONS_PATH,
        columns=["security_id", "ex_date", "action_type", "cash_per_share",
                 "ratio_per_share", "rights_price", "plan_status", "source", "available_at"],
    )
    priority = rows["source"].map({"sina": 0, "cninfo": 1, "eastmoney": 2})
    valid = (
        rows["ex_date"].notna()
        & (rows["plan_status"].str.startswith("实施", na=False) | rows["action_type"].eq("RIGHTS"))
        & priority.notna()
    )
    df = (
        rows.loc[valid]
        .assign(priority=priority[valid])
        .sort_values(["priority", "available_at"], kind="stable")
        .drop_duplicates(["security_id", "ex_date", "action_type"])
    )
    kind = df["action_type"]
    ratio = df["ratio_per_share"].fillna(0.0).astype(float)
    df["cash"] = df["cash_per_share"].where(kind.eq("CASH_DIVIDEND"), 0.0).fillna(0.0).astype(float)
    df["shares"] = ratio.where(kind.isin(["BONUS_SHARE", "TRANSFER_SHARE", "RIGHTS"]), 0.0)
    df["paid"] = (ratio * df["rights_price"].fillna(0.0).astype(float)).where(kind.eq("RIGHTS"), 0.0).fillna(0.0)
    df["ex_date"] = pd.to_datetime(df["ex_date"]).dt.normalize()
    clean = df[["security_id", "ex_date", "cash", "shares", "paid"]].reset_index(drop=True)
    _CA_TABLE_CACHE["mtime"] = mtime
    _CA_TABLE_CACHE["df"] = clean
    return clean


def build_stock_total_return_series(security_id: str, raw: pd.Series) -> tuple[pd.Series, int]:
    """按交易所除权（息）参考价公式由 std/corporate_actions 计算 A 股全收益后复权序列。

    覆盖全部 5,600+ 只已落库分红送转的 A 股，彻底消除 std/adj_factor 仅覆 6 只股票导致的分红/送股漏复权缺口。
    返回 `(adjusted_series, action_count)`。
    """
    if raw.empty:
        return raw.copy(), 0
    s = raw.astype(float).dropna().sort_index()
    if len(s) < 2:
        return s.copy(), 0
    idx_ts = pd.to_datetime(s.index).normalize()
    actions = _load_clean_actions_cached()
    mine = actions[
        (actions["security_id"] == security_id)
        & (actions["ex_date"] > idx_ts[0])
        & (actions["ex_date"] <= idx_ts[-1])
    ]
    if mine.empty:
        return s.copy(), 0

    import numpy as np

    grouped = mine.groupby("ex_date", sort=True)[["cash", "shares", "paid"]].sum()
    arr = s.to_numpy(dtype=float, copy=True)
    mult = np.ones(len(arr), dtype=float)
    applied = 0
    for ex_dt, row in grouped.iterrows():
        pos = int(idx_ts.searchsorted(ex_dt))
        if pos <= 0 or pos >= len(arr):
            continue
        pre_close = float(arr[pos - 1])
        cash = float(row["cash"])
        shares = float(row["shares"])
        paid = float(row["paid"])
        if pre_close <= 0:
            continue
        ref_px = ((pre_close - cash) + paid) / (1.0 + shares)
        if ref_px > 0:
            step_k = pre_close / ref_px
            if 0.2 <= step_k <= 10.0:
                mult[pos:] *= step_k
                applied += 1
    adj = pd.Series(arr * mult, index=s.index, name=s.name)
    return adj, applied


def reconcile_sources(security_ids: list[str], start: date, end: date,
                      sources: tuple[str, ...] = (SOURCE_SINA, SOURCE_CNINFO)) -> pd.DataFrame:
    """多源同一行动逐项比对：每股金额、比例、配股价、各日期；不足两个值的记在 missing。"""
    frame = load_corporate_actions(start=start, end=end, sources=sources)
    frame = frame[frame["security_id"].isin(security_ids)].copy()
    frame["_key_date"] = frame["ex_date"].fillna(frame["announce_date"])

    blocks = []
    for (security_id, action_type, key_date), group in frame.groupby(
            ["security_id", "action_type", "_key_date"]):
        by_source = {row.source: row for row in group.itertuples(index=False)}
        if len(by_source) < 2:
            continue
        for field in RECONCILE_FIELDS:
            values = {}
            for source in sources:
                row = by_source.get(source)
                values[source] = None if row is None else getattr(row, field)
            present = [v for v in values.values() if v is not None and not pd.isna(v)]
            missing = [s for s in sources if values[s] is None or pd.isna(values[s])]
            if len(present) < 2:
                agree = None
            elif field in DATE_COLUMNS:
                agree = len(set(present)) == 1
            else:
                agree = max(present) - min(present) <= 1e-9
            blocks.append({
                "security_id": security_id, "action_type": action_type,
                "action_date": key_date, "field": field, **values,
                "missing": ",".join(missing), "agree": agree,
            })
    columns = ["security_id", "action_type", "action_date", "field", *sources,
               "missing", "agree"]
    if not blocks:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(blocks)[columns].sort_values(
        ["security_id", "action_date", "action_type", "field"]).reset_index(drop=True)


def _factor_series(security_ids: list[str], end: date) -> pd.DataFrame:
    frame = _read_partitions(ADJ_FACTOR_ROOT, date(1900, 1, 1), end)
    frame = frame[frame["security_id"].isin(security_ids)].copy()
    frame["trading_date"] = pd.to_datetime(frame["trading_date"]).dt.date
    return frame.sort_values(["security_id", "trading_date"]).reset_index(drop=True)


def _sum_of(frame: pd.DataFrame, action_type: str, column: str) -> float:
    """同一天同类型的多行先加总（同日多笔同类型行动并成一笔）；没有该行返回 0。"""
    rows = frame[frame["action_type"] == action_type][column]
    if rows.empty or rows.isna().all():
        return 0.0
    return float(rows.fillna(0.0).sum())


def reconcile_adj_factor(security_ids: list[str], start: date, end: date,
                         source: str = SOURCE_SINA) -> pd.DataFrame:
    """逐除权日：算出来的 price_k 与新浪后复权因子在除权日前后的比值比（万分之五以内算对上）。

    前收用 std 日线里除权日前一交易日的原价收盘；受邀约行（RIGHTS）用其配股价与配股比例。
    不可比的除权日（std 无前收、该证券没有后复权因子——如 ETF）留一行，agree 为 None，
    note 写原因；这些不算对不上，也不算对上。
    """
    factors = _factor_series(security_ids, end)
    blocks: list[dict] = []
    for security_id in security_ids:
        actions = load_corporate_actions(security_id, start, end, sources=(source,))
        ex_dates = sorted(set(actions["ex_date"].dropna()))
        bars = load_daily(security_id, start - timedelta(days=30), end)
        closes = dict(zip(bars["trading_date"], bars["close"]))
        mine = factors[factors["security_id"] == security_id]

        for ex_date in ex_dates:
            ex_day = _to_date(ex_date)
            same_day = actions[actions["ex_date"] == ex_date]
            cash = _sum_of(same_day, "CASH_DIVIDEND", "cash_per_share")
            bonus = _sum_of(same_day, "BONUS_SHARE", "ratio_per_share")
            transfer = _sum_of(same_day, "TRANSFER_SHARE", "ratio_per_share")
            rights_ratio = _sum_of(same_day, "RIGHTS", "ratio_per_share")
            rights_rows = same_day[same_day["action_type"] == "RIGHTS"]["rights_price"].dropna()
            rights_price = float(rights_rows.iloc[0]) if len(rights_rows) else None

            row = {
                "security_id": security_id, "ex_date": ex_day,
                "cash_per_share": cash, "bonus_ratio": bonus,
                "transfer_ratio": transfer, "rights_ratio": rights_ratio,
                "rights_price": rights_price, "pre_close_date": None, "pre_close": None,
                "ref_price": None, "price_k": None, "factor_prev": None,
                "factor_ex": None, "factor_k": None, "diff": None, "agree": None,
                "note": "",
            }
            prior = [day for day in closes if day < ex_day]
            if not prior:
                row["note"] = "std 无除权日前一交易日的原价收盘"
                blocks.append(row)
                continue
            pre_close_date = max(prior)
            row["pre_close_date"] = pre_close_date
            row["pre_close"] = float(closes[pre_close_date])
            if rights_ratio and (rights_price is None or pd.isna(rights_price)):
                row["note"] = "配股行缺配股价，参考价算不出"
                blocks.append(row)
                continue
            reference, price_k = reference_price(
                row["pre_close"], cash, bonus, transfer, rights_ratio, rights_price)
            row["ref_price"] = reference
            row["price_k"] = price_k

            before = mine[mine["trading_date"] <= pre_close_date]["hfq_factor"]
            at_ex = mine[mine["trading_date"] <= ex_day]["hfq_factor"]
            if before.empty or at_ex.empty:
                row["note"] = "该证券没有后复权因子（新浪 hfq-factor 只有股票有）"
                blocks.append(row)
                continue
            row["factor_prev"] = float(before.iloc[-1])
            row["factor_ex"] = float(at_ex.iloc[-1])
            row["factor_k"] = row["factor_ex"] / row["factor_prev"]
            row["diff"] = price_k / row["factor_k"] - 1.0
            row["agree"] = bool(abs(row["diff"]) <= FACTOR_REL_TOLERANCE)
            blocks.append(row)

    columns = ["security_id", "ex_date", "pre_close_date", "pre_close", "cash_per_share",
               "bonus_ratio", "transfer_ratio", "rights_ratio", "rights_price", "ref_price",
               "price_k", "factor_prev", "factor_ex", "factor_k", "diff", "agree", "note"]
    return pd.DataFrame(blocks, columns=columns)
