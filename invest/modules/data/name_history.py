"""历史名称与风险警示状态：回测和模拟撮合要知道"那一天这只股票叫什么、是不是 ST"。

依据 INV-008 卡（掌门 2026-11-17 改卡后版本），本模块独立于证券主数据 SCD：

- std 表 `数据/std/name_history/name_history.parquet`，一行一个区间：`security_id`、`name`、
  `risk_status`、`valid_from`、`valid_to`（当前区间为空）、`source`、`raw_ref`、`fetched_at`。
  区间左闭右开：`valid_from ≤ 日 < valid_to`，与 `securities` 的 SCD 口径一致。
- 对外三个查询：`name_on(sid, 日)`、`risk_status_on(sid, 日)`（查不到历史返回 None，不当正常股）、
  `observed_from(sid)`（有历史记录覆盖的最早日期）。并进证券主数据、接到模拟撮合，等
  INV-017（sol 在改 securities.py）交回后另做。

来源（按卡的优先级）：
1. 深交所官方"简称变更"表（市场数据 → 股票数据 → 名称变更）：
   `https://www.szse.cn/api/report/ShowReport?SHOWTYPE=xlsx&CATALOGID=SSGSGMXX&TABKEY=tab2`，
   xlsx 字段原文 `变更日期`、`证券代码`、`证券简称`、`变更前简称`、`变更后简称`；
   全量 7505 行 / 3130 只（1994-01-03 起）。变更生效日 = `变更日期`，当日开盘起生效；
   一段 = [变更日期, 下一个变更日期)。最早一段的名称取该只最早一条的 `变更前简称`，
   起始日取主数据的上市日（上市当天就是这个名字）。
2. 上交所**没有**对应的"简称变更"公开数据表：官网"上市公司信息"只有公告正文、没有表，
   已试 `query.sse.com.cn` 的 SOA/commonQuery/sseQuery 常见入口与 `www.sse.com.cn` 的
   风险警示板、简称变更路径，全部 404 或返回 `SOA service is null`。所以上交所只取
   "现行"官方名单核对现状（股票列表 `COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L`，字段原文
   `SEC_NAME_CN` 证券简称、`STATE_CODE_STOCK` 4=正常上市 / 8=风险警示，本次 80 只），
   不产生历史区间——查不到历史的上交所证券按卡"保持现状"，在摘要里只列只数。
3. 新浪"曾用名"是二手源，只作对照（`examples_name_history.py` 里抽样 ≤50 只），不写入本表。

风险警示状态从名称推：简称以 `*ST` 开头 → `*ST`（退市风险警示），`ST` 开头 → `ST`
（其他风险警示），否则 `NORMAL`；取值照 `种子/A股交易规则种子.csv` 的 risk_status 写法
（种子 limit_policy 行写的是 `ST|*ST`）。历史名里还有 S 股标记（`SST华塑`、`S*ST聚友`、
`S ST华新`），S 不算名称的一部分，剥掉前导 S 再判，否则这些戴帽期间会被误判成 NORMAL。
"""
from __future__ import annotations

import io
import time
from datetime import date, datetime, timezone

import pandas as pd
import requests

from invest.modules.data.securities import STD_SECURITIES_PATH
from invest.platform.persistence.raw import write_http_bytes
from invest.platform.runtime.paths import STD_ROOT

STD_NAME_HISTORY_PATH = STD_ROOT / "name_history" / "name_history.parquet"
COLUMNS = ["security_id", "name", "risk_status", "valid_from", "valid_to",
           "source", "raw_ref", "fetched_at"]
DATE_COLUMNS = ["valid_from", "valid_to"]
PAUSE_SECONDS = 1.0
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

# 深交所：名称变更 xlsx，TABKEY tab1=全称变更、tab2=简称变更（本卡只用 tab2）。
SZSE_NAME_CHANGE_URL = "https://www.szse.cn/api/report/ShowReport"
SZSE_NAME_CHANGE_PARAMS = {"SHOWTYPE": "xlsx", "CATALOGID": "SSGSGMXX", "TABKEY": "tab2",
                           "random": "0.1"}
SZSE_NAME_CHANGE_HEADERS = {"Referer": "https://www.szse.cn/www/market/stock/changename/index.html",
                            "User-Agent": USER_AGENT}
SZSE_SOURCE = "SZSE_SSGSGMXX_TAB2"
# 上交所：股票列表（主板 A 股 + 科创板），只用来核对"现在是不是 ST"。
SSE_STOCK_LIST_URL = "https://query.sse.com.cn/sseQuery/commonQuery.do"
SSE_STOCK_TYPES = ("1", "8")           # 1=主板A股，8=科创板
SSE_STOCK_LIST_PARAMS = {
    "REG_PROVINCE": "", "CSRC_CODE": "", "STOCK_CODE": "",
    "sqlId": "COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L", "COMPANY_STATUS": "2,4,5,7,8",
    "type": "inParams", "isPagination": "true", "pageHelp.cacheSize": "1",
    "pageHelp.beginPage": "1", "pageHelp.pageSize": "10000", "pageHelp.pageNo": "1",
    "pageHelp.endPage": "1",
}
SSE_STOCK_LIST_HEADERS = {"Referer": "https://www.sse.com.cn/assortment/stock/list/share/",
                          "User-Agent": USER_AGENT}
SSE_RISK_WARNING_STATE = "8"            # STATE_CODE_STOCK 8=风险警示（4=正常）


def _strip_s_flag(name: str) -> tuple[str, bool]:
    """剥掉 S 股标记（SST华塑、S*ST聚友、S ST华新）里的前导 S；返回名称与是否剥过。"""
    text = str(name).replace(" ", "")
    if text.startswith("S") and text[1:].startswith(("*ST", "ST")):
        return text[1:], True
    return text, False


def _risk_status_from_name(name: str) -> str:
    """按简称前缀判风险警示状态；S 股标记剥掉再判。"""
    text, _ = _strip_s_flag(name)
    if text.startswith("*ST"):
        return "*ST"
    if text.startswith("ST"):
        return "ST"
    return "NORMAL"


def _szse_name_changes() -> tuple[pd.DataFrame, str]:
    """深交所官方简称变更全量（一次 xlsx），原文落 raw 层，返回表和 raw 路径。"""
    requested_at = datetime.now(timezone.utc)
    response = requests.get(SZSE_NAME_CHANGE_URL, params=SZSE_NAME_CHANGE_PARAMS,
                            headers=SZSE_NAME_CHANGE_HEADERS, timeout=60)
    raw_ref = str(write_http_bytes("szse", "name_change", SZSE_NAME_CHANGE_URL,
                                   SZSE_NAME_CHANGE_PARAMS, response.content,
                                   requested_at, response.status_code))
    frame = pd.read_excel(io.BytesIO(response.content), engine="openpyxl",
                          dtype={"证券代码": str})
    frame["code"] = frame["证券代码"].str.strip().str.zfill(6)
    frame["changed"] = pd.to_datetime(frame["变更日期"]).dt.date
    return frame, raw_ref


def _sse_current_list() -> tuple[pd.DataFrame, list[str]]:
    """上交所现行股票名单（主板 A 股 + 科创板），含官方证券简称与风险警示状态。"""
    rows: list[dict] = []
    raw_refs: list[str] = []
    for stock_type in SSE_STOCK_TYPES:
        requested_at = datetime.now(timezone.utc)
        params = {"STOCK_TYPE": stock_type, **SSE_STOCK_LIST_PARAMS}
        response = requests.get(SSE_STOCK_LIST_URL, params=params,
                                headers=SSE_STOCK_LIST_HEADERS, timeout=60)
        raw_refs.append(str(write_http_bytes("sse", "stock_list", SSE_STOCK_LIST_URL,
                                             params, response.content, requested_at,
                                             response.status_code)))
        rows += response.json()["result"]
        time.sleep(PAUSE_SECONDS)
    frame = pd.DataFrame(rows)
    frame["code"] = frame["A_STOCK_CODE"].str.strip()
    return frame, raw_refs


def _security_index() -> dict[tuple[str, str], tuple[str, date | None]]:
    """(exchange, code) → (security_id, 上市日)；上市日取该证券最早一版的 list_date。"""
    std = pd.read_parquet(STD_SECURITIES_PATH)
    std["list_date"] = pd.to_datetime(std["list_date"])
    index: dict[tuple[str, str], tuple[str, date | None]] = {}
    for security_id, group in std.groupby("security_id", sort=True):
        list_dates = group["list_date"].dropna()
        row = group.iloc[0]
        index[(row["exchange"], row["code"])] = (
            security_id, list_dates.min().date() if len(list_dates) else None)
    return index


def _szse_intervals(changes: pd.DataFrame, index: dict, raw_ref: str,
                    fetched_at: datetime) -> tuple[list[dict], dict]:
    """把一只一只的变更记录展开成左闭右开区间；返回行与统计。"""
    rows: list[dict] = []
    unresolved: list[str] = []
    no_list_date = 0
    s_prefixed = 0
    for code, group in changes.sort_values(["code", "changed"]).groupby("code", sort=True):
        hit = index.get(("SZSE", code))
        if hit is None:
            unresolved.append(code)
            continue
        security_id, list_date = hit
        group = group.reset_index(drop=True)
        segments: list[tuple[str, date | None]] = [
            (str(group.loc[0, "变更前简称"]).strip(), list_date)]
        for _, change in group.iterrows():
            segments.append((str(change["变更后简称"]).strip(), change["changed"]))
        if list_date is None:
            # 上市日不知道就摆不下最早那一段；从第一条变更日期起算，单独计数
            no_list_date += 1
            segments = segments[1:]
        cleaned: list[tuple[str, date | None]] = []
        for name, start in segments:
            if cleaned and cleaned[-1][0] == name:
                continue                      # 同名不算一次变更，并回前一段
            cleaned.append((name, start))
        for position, (name, start) in enumerate(cleaned):
            end = cleaned[position + 1][1] if position + 1 < len(cleaned) else None
            risk_status = _risk_status_from_name(name)
            if risk_status != "NORMAL" and _strip_s_flag(name)[1]:
                s_prefixed += 1
            rows.append({
                "security_id": security_id, "name": name, "risk_status": risk_status,
                "valid_from": start, "valid_to": end, "source": SZSE_SOURCE,
                "raw_ref": raw_ref, "fetched_at": fetched_at,
            })
    return rows, {"unresolved_codes": unresolved, "no_list_date": no_list_date,
                  "s_prefixed_risk_segments": s_prefixed}


def _szse_risk_warning_codes(changes: pd.DataFrame) -> list[str]:
    """深交所每只最后一条 `变更后简称` 以 ST/*ST 开头的代码，即现行的风险警示名单。"""
    return sorted(code for code, group in changes.sort_values("changed").groupby("code")
                  if _risk_status_from_name(group.iloc[-1]["变更后简称"]) != "NORMAL")


def current_risk_warning() -> dict[str, list[str]]:
    """两所官方"现在是不是风险警示"名单：上交所股票列表 `STATE_CODE_STOCK`=8；
    深交所简称变更里每只最后一条的 `变更后简称` 以 ST/*ST 开头。"""
    sse_list, _ = _sse_current_list()
    changes, _ = _szse_name_changes()
    return {
        "SSE": sorted(sse_list.loc[sse_list["STATE_CODE_STOCK"] == SSE_RISK_WARNING_STATE,
                                    "code"]),
        "SZSE": _szse_risk_warning_codes(changes),
    }


def refresh_name_history() -> dict:
    """重建 std 名称历史表（官方全量，可复跑），返回摘要。"""
    fetched_at = datetime.now(timezone.utc)
    changes, szse_raw_ref = _szse_name_changes()
    sse_list, sse_raw_refs = _sse_current_list()
    index = _security_index()
    rows, stats = _szse_intervals(changes, index, szse_raw_ref, fetched_at)

    frame = pd.DataFrame(rows, columns=COLUMNS)
    for column in DATE_COLUMNS:
        frame[column] = pd.to_datetime(frame[column])
    frame = frame.sort_values(["security_id", "valid_from"]).reset_index(drop=True)
    STD_NAME_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(STD_NAME_HISTORY_PATH, index=False)

    # 上交所现行名单：只作"现在是不是 ST"的官方核对（不产生历史区间）
    sse_risk = sse_list[sse_list["STATE_CODE_STOCK"] == SSE_RISK_WARNING_STATE]
    exchange_of = {security_id: exchange for (exchange, _), (security_id, _) in index.items()}
    interval_counts = frame["security_id"].map(exchange_of).value_counts()

    std = pd.read_parquet(STD_SECURITIES_PATH)
    master_total = std["security_id"].nunique()
    with_history = frame["security_id"].nunique()
    return {
        "fetched_at": fetched_at.isoformat(),
        "std_rows": len(frame),
        "securities_with_history": with_history,
        "by_exchange": {exchange: int(interval_counts.get(exchange, 0))
                         for exchange in ("SSE", "SZSE", "BSE")},
        "risk_warning_intervals": int((frame["risk_status"] != "NORMAL").sum()),
        "risk_warning_by_status": frame[frame["risk_status"] != "NORMAL"]
                                   ["risk_status"].value_counts().to_dict(),
        "master_securities": master_total,
        "missing_history": master_total - with_history,
        "missing_history_by_exchange": (
            std.drop_duplicates("security_id")
               .loc[lambda df: ~df["security_id"].isin(frame["security_id"]), "exchange"]
               .value_counts().to_dict()),
        "szse_change_rows": len(changes),
        "szse_change_codes": int(changes["code"].nunique()),
        "sse_current_stocks": len(sse_list),
        "sse_current_risk_warning": len(sse_risk),
        "szse_current_risk_warning": len(_szse_risk_warning_codes(changes)),
        "sse_raw_refs": sse_raw_refs,
        **stats,
    }


def load_name_history() -> pd.DataFrame:
    frame = pd.read_parquet(STD_NAME_HISTORY_PATH)
    for column in DATE_COLUMNS:
        frame[column] = pd.to_datetime(frame[column])
    return frame


def _intervals_of(security_id: str) -> pd.DataFrame:
    frame = load_name_history()
    return frame[frame["security_id"] == security_id]


def _row_on(security_id: str, on_date: date) -> pd.Series | None:
    day = pd.Timestamp(on_date)
    rows = _intervals_of(security_id)
    rows = rows[(rows["valid_from"] <= day)
                & (rows["valid_to"].isna() | (rows["valid_to"] > day))]
    return None if rows.empty else rows.iloc[0]


def name_on(security_id: str, on_date: date) -> str | None:
    """on_date 当日的证券简称；这一天没有历史记录返回 None（不是"没有名字"）。"""
    row = _row_on(security_id, on_date)
    return None if row is None else row["name"]


def risk_status_on(security_id: str, on_date: date) -> str | None:
    """on_date 当日的风险警示状态（`*ST`／`ST`／`NORMAL`）；没有历史记录返回 None。"""
    row = _row_on(security_id, on_date)
    return None if row is None else row["risk_status"]


def observed_from(security_id: str) -> date | None:
    """有历史记录覆盖的最早日期；没有历史返回 None。"""
    rows = _intervals_of(security_id)
    if rows.empty:
        return None
    return rows["valid_from"].min().date()
