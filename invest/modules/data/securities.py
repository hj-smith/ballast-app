"""证券主数据与身份映射。

依据《冲突裁决_v0.1》C01、C06 与《本地数据库_设计草案》3.1：
- 稳定键 `security_id`（`SEC` + 8 位流水号）首次见到分配、永不复用；代码不当主键。
- `exchange + code` 是带生效区间的外部标识，存 SQLite `security_identifier`；v0 里同一
  exchange + code 首次出现就分配编号，以后一律复用。
- std `数据/std/securities/securities.parquet` 是 SCD2 版本表：每次刷新属性有变化的就
  收掉旧版（valid_to = 刷新日）、新开一版；没变化不动；从名单里消失的不删。
  任何"某日全市场"的查询都走 `universe(on_date)`，不读当前名单。
- ETF 的上市日（INV-013）：先取上交所 FUND_LIST、深交所基金列表里的"上市日期"；两所都
  没有的（多为已摘牌）用新浪日线第一根 K 线的日期，来源记 FIRST_BAR。上市日同时是首版
  valid_from。首版曾把 valid_from 记成抓取日，是对旧值的就地修正、不新建版本。
- ETF 范围（INV-014）：两所官方基金列表的并集。上交所 FUND_LIST 返回的 fundType 一律
  "00"，subClass 十一类都是 ETF；深交所基金列表的 `基金类别` 原文 "ETF" 是 ETF，
  "LOF"、"不动产基金" 等不是。官方有、主数据没有的 ETF 新建（名称用官方简称、
  valid_from 用官方上市日）；新浪名单仍是一份来源。
- ETF 退市日（INV-014）：官方列表里已没有、且新浪日线末根 K 线早于今天往前第 5 个交易日
  的，判为已退市；退市日记末根 K 线的下一个交易日、来源 LAST_BAR，就地写进当前版本的
  valid_to 与 delist_date（不新建版本）。两个官方列表都没有终止上市日字段。
"""
from __future__ import annotations

import io
import sqlite3
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone

import akshare as ak
import pandas as pd
import requests

from invest.platform.calendar import next_trading_day, trading_days_between
from invest.platform.persistence.raw import write_http_bytes, write_sdk_frame
from invest.platform.runtime.paths import BUSINESS_DB, STD_ROOT

BJ = timezone(timedelta(hours=8))
STD_SECURITIES_PATH = STD_ROOT / "securities" / "securities.parquet"
PAUSE_SECONDS = 1.0
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/88.0.4324.150 Safari/537.36")
# 两所官方 ETF 列表：上交所 FUND_LIST 返回 listingDate（YYYYMMDD），深交所 xlsx 给"上市日期"。
ETF_LIST_SSE_URL = "https://query.sse.com.cn/commonSoaQuery.do"
ETF_LIST_SSE_PARAMS = {
    "isPagination": "true", "pageHelp.pageSize": "10000", "pageHelp.pageNo": "1",
    "pageHelp.beginPage": "1", "pageHelp.cacheSize": "1", "pageHelp.endPage": "1",
    "pagecache": "false", "sqlId": "FUND_LIST", "fundType": "00",
}
ETF_LIST_SSE_HEADERS = {"Referer": "https://www.sse.com.cn/", "User-Agent": USER_AGENT}
ETF_LIST_SZSE_URL = "https://fund.szse.cn/api/report/ShowReport"
ETF_LIST_SZSE_PARAMS = {"SHOWTYPE": "xlsx", "CATALOGID": "1000_lf", "TABKEY": "tab1",
                        "random": "0.1"}
ETF_LIST_SZSE_HEADERS = {"Referer": "https://fund.szse.cn/marketdata/fundslist/index.html",
                         "User-Agent": USER_AGENT}
LIST_DATE_SOURCE = {"SSE": "SSE_FUND_LIST", "SZSE": "SZSE_FUND_LIST"}
# 上交所 FUND_LIST 的 fundType 原文一律 "00"；subClass 是基金子类，本次 949 行的十一类
# （原文 01/02/03/05/06/08/09/31/32/33/37）都是 ETF，名称全含 "ETF"。
SSE_ETF_SUBCLASSES = frozenset({"01", "02", "03", "05", "06", "08", "09", "31", "32", "33", "37"})

STD_COLUMNS = [
    "security_id", "exchange", "code", "name", "board", "instrument_type",
    "list_date", "delist_date", "risk_status", "valid_from", "valid_to",
    "source", "fetched_at",
]
ATTRIBUTES = ["name", "board", "instrument_type", "list_date", "delist_date", "risk_status"]
DATE_COLUMNS = ["list_date", "delist_date", "valid_from", "valid_to"]

# 板块只按交易所 + 代码前缀判；识别不了的不猜，进"未识别"清单。
# B 股（SSE 900、SZSE 200）暂不入库，扩到港股/B 股那一期再收（设计 §9 第 4 期）。
# 注意：首版各证券的 name、risk_status 是首次抓取时的观测值，只从 fetched_at 那天起算可信；
# 从 list_date 到首次抓取之间的历史名称和 ST 状态要另由名称变更历史补（待做卡），回测不得用首版属性过滤历史。
BOARD_BY_PREFIX = {
    "SSE": {"600": "MAIN", "601": "MAIN", "603": "MAIN", "605": "MAIN",
            "688": "STAR", "689": "STAR"},
    "SZSE": {"000": "MAIN", "001": "MAIN", "002": "MAIN", "003": "MAIN",
             "300": "CHINEXT", "301": "CHINEXT", "302": "CHINEXT"},  # 302 为创业板新号段（如 302132）
}

SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS security (
    security_id     TEXT PRIMARY KEY,
    instrument_type TEXT NOT NULL,
    first_seen_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS security_identifier (
    security_id TEXT NOT NULL,
    exchange    TEXT NOT NULL,
    code        TEXT NOT NULL,
    valid_from  TEXT NOT NULL,
    valid_to    TEXT,
    PRIMARY KEY (exchange, code, valid_from)
);
"""


def _connect() -> sqlite3.Connection:
    BUSINESS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(BUSINESS_DB)
    conn.executescript(SQLITE_DDL)
    return conn


def _to_date(value) -> date | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).date()


def _risk_status(name: str) -> str:
    if "退" in name:
        return "DELISTING"
    if "*ST" in name:
        return "STAR_ST"
    if "ST" in name:
        return "ST"
    return "NORMAL"


def _board(exchange: str, code: str, instrument_type: str) -> str | None:
    if instrument_type == "ETF":
        return "ETF"
    if exchange == "BSE":
        return "BSE"
    return BOARD_BY_PREFIX[exchange].get(code[:3])


def _take_stock(
    items: dict, unrecognized: list, exchange: str, df: pd.DataFrame,
    code_col: str, name_col: str, list_col: str, delist_col: str | None, source: str,
) -> None:
    """把一份股票名单并进快照；退市名单只补 list_date / delist_date。"""
    delist_series = df[delist_col] if delist_col else [None] * len(df)
    for code, name, list_date, delist_date in zip(
        df[code_col], df[name_col], df[list_col], delist_series
    ):
        code = str(code).strip()
        board = _board(exchange, code, "STOCK")
        if board is None:
            unrecognized.append(f"{exchange}.{code}({name})")
            continue
        key = (exchange, code)
        if key in items:
            item = items[key]
            if item["list_date"] is None:
                item["list_date"] = _to_date(list_date)
            if item["delist_date"] is None:
                item["delist_date"] = _to_date(delist_date)
            continue
        items[key] = {
            "exchange": exchange,
            "code": code,
            "name": str(name).strip(),
            "board": board,
            "instrument_type": "STOCK",
            "list_date": _to_date(list_date),
            "delist_date": _to_date(delist_date),
            "source": source,
        }


def _take_etf(items: dict, unrecognized: list, df: pd.DataFrame,
              official: dict[tuple[str, str], dict]) -> None:
    """新浪 ETF 列表的代码带 sh / sz 前缀，交易所由前缀定，板块一律 ETF。

    新浪这份名单没有上市日，上市日按 (exchange, code) 从两所官方列表取；取到的就写进
    source 的 `|list_date=` 段，便于回看这一版的上市日是哪里来的。
    """
    for code_text, name in zip(df["代码"], df["名称"]):
        code_text = str(code_text).strip()
        prefix, code = code_text[:2], code_text[2:]
        if prefix not in ("sh", "sz"):
            unrecognized.append(f"?{code_text}({name})")
            continue
        exchange = "SSE" if prefix == "sh" else "SZSE"
        info = official.get((exchange, code))
        list_date = info["list_date"] if info else None
        items[(exchange, code)] = {
            "exchange": exchange,
            "code": code,
            "name": str(name).strip(),
            "board": "ETF",
            "instrument_type": "ETF",
            "list_date": list_date,
            "delist_date": None,
            "source": ("akshare.fund_etf_category_sina"
                       + (f"|list_date={LIST_DATE_SOURCE[exchange]}" if list_date else "")),
        }


def _official_etf_list() -> tuple[dict[tuple[str, str], dict], dict[str, int]]:
    """两所官方基金列表里的 ETF：代码、官方简称、上市日；非 ETF 只计数。

    上交所 FUND_LIST：fundType 原文 "00"，subClass 在 SSE_ETF_SUBCLASSES 里的算 ETF。
    深交所基金列表 xlsx：`基金类别` 原文 "ETF" 算 ETF，其余（"LOF"、"不动产基金"）只计数。
    原文照 raw 落盘。
    """
    etfs: dict[tuple[str, str], dict] = {}
    others: Counter = Counter()

    requested_at = datetime.now(timezone.utc)
    response = requests.get(ETF_LIST_SSE_URL, params=ETF_LIST_SSE_PARAMS,
                            headers=ETF_LIST_SSE_HEADERS, timeout=60)
    write_http_bytes("sse", "fund_list", ETF_LIST_SSE_URL, ETF_LIST_SSE_PARAMS,
                     response.content, requested_at, response.status_code)
    for row in response.json()["result"]:
        if row["subClass"] in SSE_ETF_SUBCLASSES:
            etfs[("SSE", str(row["fundCode"]).strip())] = {
                "name": str(row["secNameFull"]).strip(),
                "list_date": datetime.strptime(row["listingDate"], "%Y%m%d").date(),
            }
        else:
            others[f"SSE subClass={row['subClass']}"] += 1
    time.sleep(PAUSE_SECONDS)

    requested_at = datetime.now(timezone.utc)
    response = requests.get(ETF_LIST_SZSE_URL, params=ETF_LIST_SZSE_PARAMS,
                            headers=ETF_LIST_SZSE_HEADERS, timeout=60)
    write_http_bytes("szse", "fund_list", ETF_LIST_SZSE_URL, ETF_LIST_SZSE_PARAMS,
                     response.content, requested_at, response.status_code)
    frame = pd.read_excel(io.BytesIO(response.content), engine="openpyxl",
                          dtype={"基金代码": str})
    for code, name, kind, list_date in zip(frame["基金代码"], frame["基金简称"],
                                           frame["基金类别"], frame["上市日期"]):
        if kind == "ETF":
            etfs[("SZSE", str(code).strip())] = {
                "name": str(name).strip(), "list_date": _to_date(list_date)}
        else:
            others[str(kind)] += 1
    time.sleep(PAUSE_SECONDS)
    return etfs, dict(others)


def _take_official_etfs(items: dict, etfs: dict) -> int:
    """官方列表里有、主数据里没有的 ETF：新建，名称用官方简称，valid_from 用官方上市日。"""
    added = 0
    for (exchange, code), info in etfs.items():
        if (exchange, code) in items:
            continue
        items[(exchange, code)] = {
            "exchange": exchange,
            "code": code,
            "name": info["name"],
            "board": "ETF",
            "instrument_type": "ETF",
            "list_date": info["list_date"],
            "delist_date": None,
            "source": f"{exchange.lower()}.fund_list|list_date={LIST_DATE_SOURCE[exchange]}",
        }
        added += 1
    return added


def _delist_cutoff(today: date) -> date:
    """今天往前数第 5 个交易日（不含今天）。"""
    days = trading_days_between("SSE", today - timedelta(days=30), today)
    return [d for d in days if d < today][-5]


def _fill_history_dates(items: dict, official: dict, today: date) -> dict:
    """官方列表里没有的 ETF：用新浪日线补上市日；末根 K 线早于往前第 5 个交易日的判为
    已退市，退市日记末根 K 线的下一个交易日、来源 LAST_BAR。返回 {(exchange, code): 退市日}。"""
    cutoff = _delist_cutoff(today)
    delisted: dict[tuple[str, str], date] = {}
    for (exchange, code), item in items.items():
        if item["instrument_type"] != "ETF" or (exchange, code) in official:
            continue
        symbol = ("sh" if exchange == "SSE" else "sz") + code
        frame = ak.fund_etf_hist_sina(symbol=symbol)
        write_sdk_frame("sina", "fund_etf_hist_sina", {"symbol": symbol}, frame)
        time.sleep(PAUSE_SECONDS)
        if frame.empty:
            continue
        if item["list_date"] is None:
            item["list_date"] = _to_date(frame["date"].iloc[0])
            item["source"] += "|list_date=FIRST_BAR"
        last_bar = _to_date(frame["date"].iloc[-1])
        if last_bar < cutoff:
            item["delist_date"] = next_trading_day(exchange, last_bar)
            item["source"] += "|delist=LAST_BAR"
            delisted[(exchange, code)] = item["delist_date"]
    return delisted


def _snapshot(today: date) -> tuple[dict, list[str], dict]:
    """串行取各名单（每次请求间隔 ≥1 秒），每份先落 raw，再按 (exchange, code) 归并。"""
    items: dict[tuple[str, str], dict] = {}
    unrecognized: list[str] = []

    df = ak.stock_info_sh_name_code(symbol="主板A股")
    write_sdk_frame("sse", "stock_info_sh_name_code", {"symbol": "主板A股"}, df)
    _take_stock(items, unrecognized, "SSE", df, "证券代码", "证券简称", "上市日期", None,
                "akshare.stock_info_sh_name_code")
    time.sleep(PAUSE_SECONDS)

    df = ak.stock_info_sh_name_code(symbol="科创板")
    write_sdk_frame("sse", "stock_info_sh_name_code", {"symbol": "科创板"}, df)
    _take_stock(items, unrecognized, "SSE", df, "证券代码", "证券简称", "上市日期", None,
                "akshare.stock_info_sh_name_code")
    time.sleep(PAUSE_SECONDS)

    df = ak.stock_info_sz_name_code(symbol="A股列表")
    write_sdk_frame("szse", "stock_info_sz_name_code", {"symbol": "A股列表"}, df)
    _take_stock(items, unrecognized, "SZSE", df, "A股代码", "A股简称", "A股上市日期", None,
                "akshare.stock_info_sz_name_code")
    time.sleep(PAUSE_SECONDS)

    df = ak.stock_info_bj_name_code()
    write_sdk_frame("bse", "stock_info_bj_name_code", {}, df)
    _take_stock(items, unrecognized, "BSE", df, "证券代码", "证券简称", "上市日期", None,
                "akshare.stock_info_bj_name_code")
    time.sleep(PAUSE_SECONDS)

    df = ak.stock_info_sh_delist()
    write_sdk_frame("sse", "stock_info_sh_delist", {}, df)
    _take_stock(items, unrecognized, "SSE", df, "公司代码", "公司简称", "上市日期", "暂停上市日期",
                "akshare.stock_info_sh_delist")
    time.sleep(PAUSE_SECONDS)

    df = ak.stock_info_sz_delist(symbol="终止上市公司")
    write_sdk_frame("szse", "stock_info_sz_delist", {"symbol": "终止上市公司"}, df)
    _take_stock(items, unrecognized, "SZSE", df, "证券代码", "证券简称", "上市日期", "终止上市日期",
                "akshare.stock_info_sz_delist")
    time.sleep(PAUSE_SECONDS)

    df = ak.fund_etf_category_sina(symbol="ETF基金")
    write_sdk_frame("sina", "fund_etf_category_sina", {"symbol": "ETF基金"}, df)
    official, official_non_etf = _official_etf_list()
    _take_etf(items, unrecognized, df, official)
    added = _take_official_etfs(items, official)
    delisted = _fill_history_dates(items, official, today)

    return items, unrecognized, {
        "sina_etfs": len(df), "official_etf_added": added,
        "official_non_etf": official_non_etf, "delisted": delisted,
    }


def _load_std() -> pd.DataFrame:
    if not STD_SECURITIES_PATH.exists():
        return pd.DataFrame(columns=STD_COLUMNS)
    std = pd.read_parquet(STD_SECURITIES_PATH)
    for column in DATE_COLUMNS:
        std[column] = pd.to_datetime(std[column])
    return std


def _next_security_id(conn: sqlite3.Connection) -> str:
    last = conn.execute("SELECT max(security_id) FROM security").fetchone()[0]
    return f"SEC{(int(last[3:]) if last else 0) + 1:08d}"


def _id_for(conn: sqlite3.Connection, exchange: str, code: str) -> str | None:
    row = conn.execute(
        "SELECT security_id FROM security_identifier WHERE exchange = ? AND code = ?",
        (exchange, code),
    ).fetchone()
    return row[0] if row else None


def _version_changed(old: pd.Series, new: dict) -> bool:
    for field in ATTRIBUTES:
        old_value, new_value = old[field], new[field]
        if field in ("list_date", "delist_date"):
            old_value = _to_date(old_value)
        if old_value != new_value:
            return True
    return False


def _list_date_tag(source: str) -> str:
    """从 source 的 `|list_date=` 段读这一版上市日的来源。"""
    for part in source.split("|"):
        if part.startswith("list_date="):
            return part.partition("=")[2]
    return "NONE"


def refresh_securities() -> dict:
    """刷新证券主数据：分配新编号、更新 SCD2 版本，返回数量摘要。"""
    fetched_at = datetime.now(timezone.utc)
    today = fetched_at.astimezone(BJ).date()
    items, unrecognized, extras = _snapshot(today)
    delisted = extras["delisted"]

    std = _load_std()
    conn = _connect()
    new_ids = 0
    version_changes = 0
    corrected = 0
    delist_written = 0
    new_rows: list[dict] = []

    for (exchange, code), item in items.items():
        version_start = item["list_date"] or today
        security_id = _id_for(conn, exchange, code)
        if security_id is None:
            security_id = _next_security_id(conn)
            conn.execute(
                "INSERT INTO security (security_id, instrument_type, first_seen_at) VALUES (?, ?, ?)",
                (security_id, item["instrument_type"], fetched_at.isoformat()),
            )
            conn.execute(
                "INSERT INTO security_identifier (security_id, exchange, code, valid_from, valid_to)"
                " VALUES (?, ?, ?, ?, NULL)",
                (security_id, exchange, code, version_start.isoformat()),
            )
            new_ids += 1

        version = {
            "security_id": security_id,
            "exchange": exchange,
            "code": code,
            "name": item["name"],
            "board": item["board"],
            "instrument_type": item["instrument_type"],
            "list_date": item["list_date"],
            "delist_date": item["delist_date"],
            "risk_status": _risk_status(item["name"]),
            "valid_from": version_start,
            "valid_to": None,
            "source": item["source"],
            "fetched_at": fetched_at,
        }
        current = std[(std["security_id"] == security_id) & std["valid_to"].isna()]
        if current.empty:
            closed = std[(std["security_id"] == security_id) & std["delist_date"].notna()]
            if not closed.empty:
                # 已按 LAST_BAR 退市：退市日写在旧版 valid_to 里，不再开新版本
                continue
            new_rows.append(version)
        elif (exchange, code) in delisted:
            # 退市日就地写进当前版本 valid_to（不新建版本）；delist_date 同时写，便于按属性查
            delist_date = delisted[(exchange, code)]
            if _to_date(current.iloc[-1]["valid_to"]) != delist_date:
                std.loc[current.index, "valid_to"] = pd.Timestamp(delist_date)
                std.loc[current.index, "delist_date"] = pd.Timestamp(delist_date)
                std.loc[current.index, "source"] = item["source"]
                delist_written += 1
        elif _to_date(current.iloc[-1]["list_date"]) is None and item["list_date"] is not None:
            # 改错：首版把 ETF 的 valid_from 记成了抓取日；这次拿到真实上市日，就地改旧值、
            # 不新建版本（valid_to 不动）。名称、ST 状态“只从首次抓取日起可信”的结论不变。
            std.loc[current.index, "list_date"] = pd.Timestamp(item["list_date"])
            std.loc[current.index, "valid_from"] = pd.Timestamp(item["list_date"])
            std.loc[current.index, "source"] = item["source"]
            conn.execute(
                "UPDATE security_identifier SET valid_from = ? WHERE security_id = ?",
                (item["list_date"].isoformat(), security_id),
            )
            corrected += 1
        elif _version_changed(current.iloc[-1], version):
            std.loc[current.index, "valid_to"] = pd.Timestamp(today)
            version["valid_from"] = today
            new_rows.append(version)
            version_changes += 1

    conn.commit()
    conn.close()

    std = pd.concat([std, pd.DataFrame(new_rows, columns=STD_COLUMNS)], ignore_index=True)
    for column in DATE_COLUMNS:
        std[column] = pd.to_datetime(std[column])
    std = std.sort_values(["security_id", "valid_from"]).reset_index(drop=True)
    STD_SECURITIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    std.to_parquet(STD_SECURITIES_PATH, index=False)

    return {
        "total": len(items),
        "exchanges": dict(Counter(item["exchange"] for item in items.values())),
        "boards": dict(Counter(item["board"] for item in items.values())),
        "instrument_types": dict(Counter(item["instrument_type"] for item in items.values())),
        "list_date_sources": dict(Counter(
            _list_date_tag(item["source"]) for item in items.values()
            if item["instrument_type"] == "ETF")),
        "missing_list_date": sorted(f"{exchange}.{code}" for (exchange, code), item
                                    in items.items() if item["list_date"] is None),
        "sina_etfs": extras["sina_etfs"],
        "official_etf_added": extras["official_etf_added"],
        "official_non_etf": extras["official_non_etf"],
        "delisted_etfs": len(delisted),
        "delist_written": delist_written,
        "new_security_ids": new_ids,
        "version_changes": version_changes,
        "corrected_valid_from": corrected,
        "unrecognized": unrecognized,
        "fetched_at": fetched_at.isoformat(),
    }


def resolve(exchange: str, code: str, on_date: date) -> str:
    """按交易所 + 代码取 security_id，查不到抛 LookupError。

    v0 里 identity 不随日期变（同一 exchange + code 一律复用），on_date 留给以后
    代码变更、更名、跨市场重号那套区间逻辑。
    """
    conn = _connect()
    security_id = _id_for(conn, exchange, code)
    conn.close()
    if security_id is None:
        raise LookupError(f"没有 {exchange}.{code} 的证券身份（{on_date.isoformat()}，v0 身份不随日期变）")
    return security_id


def get_security(security_id: str, on_date: date) -> dict:
    """取 on_date 当日生效的那一版；查不到抛 LookupError。"""
    std = _load_std()
    day = pd.Timestamp(on_date)
    rows = std[
        (std["security_id"] == security_id)
        & (std["valid_from"] <= day)
        & (std["valid_to"].isna() | (std["valid_to"] > day))
    ]
    if rows.empty:
        raise LookupError(f"{security_id} 在 {on_date.isoformat()} 没有生效版本")
    record = rows.iloc[0].to_dict()
    for column in DATE_COLUMNS:
        record[column] = _to_date(record[column])
    return record


def universe(on_date: date, instrument_types: tuple[str, ...] = ("STOCK",)) -> pd.DataFrame:
    """on_date 当日已上市且未退市的证券（当日生效版本）：list_date ≤ on_date 且退市日为空或晚于 on_date。"""
    std = _load_std()
    day = pd.Timestamp(on_date)
    versions = std[
        (std["valid_from"] <= day)
        & (std["valid_to"].isna() | (std["valid_to"] > day))
        & std["instrument_type"].isin(instrument_types)
    ]
    listed = versions["list_date"].isna() | (versions["list_date"] <= day)
    not_delisted = versions["delist_date"].isna() | (versions["delist_date"] > day)
    return versions[listed & not_delisted].reset_index(drop=True)
