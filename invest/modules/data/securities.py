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
  "LOF"、"不动产基金" 分别作为场内 LOF 和公募 REIT 入库。官方名单新增品种使用官方简称、
  valid_from 用官方上市日；新浪名单仍是一份 ETF 来源。
- ETF 规则属性（INV-017）：rule_class 与可空的 limit_20pct 随SCD版本保存，来源另列并
  追加到 source。沪市按官方subClass、回转名单和20%分类；深市按投资类别及官方季度报告
  标题中的基金全称，名称判定标 NAME_RULE。未确认的类别/名单标记留空，不猜。
- ETF 退市日（INV-014）：官方列表里已没有、且新浪日线末根 K 线早于今天往前第 5 个交易日
  的，判为已退市；退市日记末根 K 线的下一个交易日、来源 LAST_BAR，就地写进当前版本的
  valid_to 与 delist_date（不新建版本）。两个官方列表都没有终止上市日字段。
- 风险状态口径（INV-019）：`risk_status` 只取 `*ST` / `ST` / `NORMAL`，照
  `种子/A股交易规则种子.csv` 的 limit_policy 行写（那里写的是 `ST|*ST`）；名称带"退"的
  退市整理期另用布尔列 `delisting_period`，与 `name_history` 一致，不占 risk_status。
  旧数据里的 `STAR_ST`（*ST 股）、`DELISTING`（退市整理期）就地改错，不新建版本。
"""
from __future__ import annotations

import io
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta, timezone

import akshare as ak
import pandas as pd
import requests

from invest.platform.persistence.files import write_parquet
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
SZSE_LISTED_FUND_TYPES = {"LOF": "LOF", "不动产基金": "REIT"}
# 上交所 FUND_LIST 的 fundType 原文一律 "00"；subClass 是基金子类，本次 949 行的十一类
# （原文 01/02/03/05/06/08/09/31/32/33/37）都是 ETF，名称全含 "ETF"。
SSE_ETF_SUBCLASSES = frozenset({"01", "02", "03", "04", "05", "06", "07", "08", "09", "31", "32", "33", "34", "35", "36", "37", "38"})
# 官方 search_fund_2021.js 的 typeConversion 与“20%涨跌幅比例基金”选项。
SSE_RULE_CLASSES = {
    "01": "ETF_DOMESTIC_EQUITY", "03": "ETF_DOMESTIC_EQUITY",
    "09": "ETF_DOMESTIC_EQUITY", "31": "ETF_DOMESTIC_EQUITY",
    "02": "ETF_BOND", "32": "ETF_BOND", "36": "ETF_BOND", "37": "ETF_BOND",
    "05": "ETF_MONEY_TRADED", "07": "ETF_MONEY_TRADED", "06": "ETF_GOLD",
    "38": "ETF_COMMODITY_FUTURES",
}
CROSS_NAME_WORDS = ("跨境", "港股", "恒生", "纳斯达克", "纳指", "标普", "日经", "德国",
                    "法国", "沙特", "巴西", "东南亚", "亚太", "美国", "日本", "海外", "全球", "中韩", "中日", "中美", "中概", "香港")
ETF_CLASS_COLUMNS = ["rule_class", "limit_20pct", "rule_class_source", "limit_20pct_source"]
ETF_LIMIT_START = {"SSE": date(2023, 4, 10), "SZSE": date(2020, 8, 24)}

STD_COLUMNS = [
    "security_id", "exchange", "code", "name", "board", "instrument_type",
    "list_date", "delist_date", "risk_status", "delisting_period", "valid_from", "valid_to",
    "source", "fetched_at", *ETF_CLASS_COLUMNS,
]
ATTRIBUTES = ["name", "board", "instrument_type", "list_date", "delist_date", "risk_status",
              "delisting_period", "rule_class", "limit_20pct"]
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


def _connect(timeout: float = 5) -> sqlite3.Connection:
    BUSINESS_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(BUSINESS_DB, timeout=timeout)
    conn.executescript(SQLITE_DDL)
    return conn


def _to_date(value) -> date | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).date()


def _risk_status(name: str) -> str:
    """按简称前缀判风险警示状态，取值照种子：`*ST` / `ST` / `NORMAL`。

    S 股标记（`SST华塑`、`S*ST聚友`）剥掉再判，与 name_history 同一口径。
    """
    text = "".join(str(name).split())
    if text.startswith("S") and text[1:].startswith(("*ST", "ST")):
        text = text[1:]
    if text.startswith("*ST"):
        return "*ST"
    if text.startswith("ST"):
        return "ST"
    return "NORMAL"


def _delisting_period(name: str) -> bool:
    """退市整理期的简称带"退"（退市银鸽、齐鲁退市）；另用布尔列，不占 risk_status。"""
    return "退" in str(name)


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


def _szse_fund_names(codes: list[str], today: date) -> dict:
    """交易所基金公告的季度报告标题含基金全称；不把简称冒充全称。"""
    urls = (
        "https://www.szse.cn/api/disc/announcement/annList",
        "http://www.szse.cn/api/disc/announcement/annList",
    )
    active_url = urls[0]
    quarter = date(today.year, (today.month - 1) // 3 * 3 + 1, 1)
    previous = quarter - timedelta(days=1)
    previous = date(previous.year, (previous.month - 1) // 3 * 3 + 1, 1)
    names = {}
    for start in (quarter, previous):
        page, pages = 1, 1
        count = 0
        while page <= pages:
            params = {"seDate": [start.isoformat(), today.isoformat()], "stock": codes,
                      "channelCode": ["fundinfoNotice_disc"], "searchKey": ["季度报告"],
                      "pageSize": 50, "pageNum": page}
            requested_at = datetime.now(timezone.utc)
            response = None
            last_err = None
            candidates = (active_url,) + tuple(u for u in urls if u != active_url)
            for cand in candidates:
                try:
                    response = requests.post(cand, json=params, headers=ETF_LIST_SZSE_HEADERS, timeout=60)
                    response.raise_for_status()
                    active_url = cand
                    break
                except (requests.exceptions.RequestException, OSError) as exc:
                    last_err = exc
            if response is None:
                raise last_err
            write_http_bytes("szse", "fund_quarter_names", active_url, params, response.content,
                             requested_at, response.status_code)
            payload = response.json()
            count = payload["announceCount"]
            pages = (count + 49) // 50
            for announcement in payload["data"]:
                title = announcement["title"]
                body = title.partition("：")[2] or title
                full_name = re.split(r"\d{4}年", body, maxsplit=1)[0].strip()
                if "证券投资基金" in full_name:
                    for code in announcement["secCode"]:
                        names.setdefault(code, {"full_name": full_name,
                                                "ann_id": str(announcement["annId"])})
            page += 1
            time.sleep(PAUSE_SECONDS)
        if count:
            break
    return names


def _szse_etf_class(name: str, investment: str, name_source: str = "UNKNOWN") -> dict:
    """官方投资类别先区分债券/货币；股票的跨境例外及其它基金按授权的名称线索。

    “股票基金”是粗分类，含港股通；跨境名称用于细分它，不能被粗分类覆盖。
    未取得深市完整20%名单：只有明确线索赋True，其余境内股票保持未知。
    """
    direct = {"债券基金": "ETF_BOND", "货币市场基金": "ETF_MONEY_TRADED"}
    kind = direct.get(investment)
    source = f"SZSE_INVESTMENT:{investment}+{name_source}"
    if kind is None:
        if investment == "股票基金" and any(word in name for word in ("沪港深", "沪深港")):
            # 混合A/H指数不等于合资格跨境；现有六类未单列该品种，保持未知。
            return {"rule_class": None, "rule_class_source": "UNKNOWN",
                    "limit_20pct": None, "limit_20pct_source": "UNKNOWN"}
        if any(word in name for word in CROSS_NAME_WORDS):
            kind = "ETF_CROSS_BORDER_ELIGIBLE"
            source = f"NAME_RULE:{name_source}:{investment}"
        elif investment == "股票基金":
            kind = "ETF_DOMESTIC_EQUITY"
        elif "黄金" in name or "上海金" in name:
            kind, source = "ETF_GOLD", f"NAME_RULE:{name_source}"
        elif any(word in name for word in ("商品期货", "金属期货", "豆粕", "能源化工")):
            kind, source = "ETF_COMMODITY_FUTURES", f"NAME_RULE:{name_source}"
    limit = None
    limit_source = "UNKNOWN"
    if kind == "ETF_DOMESTIC_EQUITY" and any(word in name for word in ("创业板", "科创")):
        limit, limit_source = True, f"NAME_RULE:{name_source}"
    elif kind is not None and kind != "ETF_DOMESTIC_EQUITY":
        limit, limit_source = False, f"ASSET_CLASS:{source}"
    return {"rule_class": kind, "rule_class_source": source if kind else "UNKNOWN",
            "limit_20pct": limit, "limit_20pct_source": limit_source}


def _szse_listed_funds(frame: pd.DataFrame) -> dict[tuple[str, str], dict]:
    funds = frame[frame["基金类别"].isin(SZSE_LISTED_FUND_TYPES)]
    return {("SZSE", str(code).strip()): {
        "name": str(name).strip(), "list_date": _to_date(list_date),
        "instrument_type": SZSE_LISTED_FUND_TYPES[kind],
    } for code, name, kind, list_date in funds[["基金代码", "基金简称", "基金类别", "上市日期"]]
        .itertuples(index=False, name=None)}


def _official_fund_lists() -> tuple[dict[tuple[str, str], dict], dict[tuple[str, str], dict], dict[str, int]]:
    """读取两所官方 ETF 与深交所 LOF、REIT 名单及其他类别统计。

    上交所 FUND_LIST：fundType 原文 "00"，subClass 在 SSE_ETF_SUBCLASSES 里的算 ETF。
    深交所基金列表 xlsx 按 `基金类别` 原文分类。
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
                "rule_class": SSE_RULE_CLASSES.get(row["subClass"]),
                "rule_class_source": f"SSE_SUBCLASS:{row['subClass']}",
                "limit_20pct": row["subClass"] in ("09", "31"),
                "limit_20pct_source": "SSE_20PCT_LIST:09,31",
                "subclass": row["subClass"],
            }
        else:
            others[f"SSE subClass={row['subClass']}"] += 1
    time.sleep(PAUSE_SECONDS)

    requested_at = datetime.now(timezone.utc)
    params = {**ETF_LIST_SSE_PARAMS, "swingTrade": "是"}
    response = requests.get(ETF_LIST_SSE_URL, params=params,
                            headers=ETF_LIST_SSE_HEADERS, timeout=60)
    write_http_bytes("sse", "fund_swing_trade", ETF_LIST_SSE_URL, params,
                     response.content, requested_at, response.status_code)
    eligible = {str(row["fundCode"]).strip() for row in response.json()["result"]}
    for (exchange, code), info in etfs.items():
        if info["subclass"] in ("04", "08", "33", "34", "35") and code in eligible:
            info.update(rule_class="ETF_CROSS_BORDER_ELIGIBLE",
                        rule_class_source=f"SSE_SUBCLASS:{info['subclass']}+SSE_SWING_TRADE")
        elif info["subclass"] in ("08", "35"):
            info.update(rule_class="ETF_DOMESTIC_EQUITY",
                        rule_class_source=f"SSE_SUBCLASS_{info['subclass']}_NOT_ON_SWING_LIST")
        elif info["rule_class"] is None:
            info["rule_class_source"] = f"UNKNOWN:SSE_SUBCLASS:{info['subclass']}"
    time.sleep(PAUSE_SECONDS)

    requested_at = datetime.now(timezone.utc)
    response = requests.get(ETF_LIST_SZSE_URL, params=ETF_LIST_SZSE_PARAMS,
                            headers=ETF_LIST_SZSE_HEADERS, timeout=60)
    write_http_bytes("szse", "fund_list", ETF_LIST_SZSE_URL, ETF_LIST_SZSE_PARAMS,
                     response.content, requested_at, response.status_code)
    frame = pd.read_excel(io.BytesIO(response.content), engine="openpyxl",
                          dtype={"基金代码": str})
    time.sleep(PAUSE_SECONDS)
    names = _szse_fund_names(frame.loc[frame["基金类别"] == "ETF", "基金代码"].tolist(),
                             datetime.now(BJ).date())
    for code, name, kind, investment, list_date in zip(
        frame["基金代码"], frame["基金简称"], frame["基金类别"], frame["投资类别"], frame["上市日期"]
    ):
        if kind == "ETF":
            info = {"name": str(name).strip(), "list_date": _to_date(list_date)}
            detail = names.get(str(code).strip(), {})
            full_name = detail.get("full_name", "")
            name_source = f"SZSE_ANNOUNCEMENT:{detail['ann_id']}" if detail else "UNKNOWN"
            info.update(_szse_etf_class(full_name, investment, name_source))
            # 新基金尚无季度报告时，明确的跨境简称只提示未知，不能按粗类误记境内股票。
            if not full_name and any(word in str(name) for word in CROSS_NAME_WORDS):
                info.update(rule_class=None, rule_class_source="UNKNOWN",
                            limit_20pct=None, limit_20pct_source="UNKNOWN")
            etfs[("SZSE", str(code).strip())] = info
        else:
            others[str(kind)] += 1
    time.sleep(PAUSE_SECONDS)
    return etfs, _szse_listed_funds(frame), dict(others)


def _take_official_funds(items: dict, funds: dict) -> int:
    """以官方简称与上市日接入尚未收录的场内基金。"""
    added = 0
    for (exchange, code), info in funds.items():
        if (exchange, code) in items:
            continue
        instrument_type = info.get("instrument_type", "ETF")
        items[(exchange, code)] = {
            "exchange": exchange,
            "code": code,
            "name": info["name"],
            "board": instrument_type,
            "instrument_type": instrument_type,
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


def _szse_report_xlsx(catalog_id: str, tab_key: str) -> pd.DataFrame:
    """深交所官方 ShowReport 报表拉取：优先 HTTPS，遇 443 端口断连自动回退官方 HTTP。"""
    params = {"SHOWTYPE": "xlsx", "CATALOGID": catalog_id, "TABKEY": tab_key, "random": "0.123"}
    last_err = None
    for scheme in ("https", "http"):
        url = f"{scheme}://www.szse.cn/api/report/ShowReport"
        try:
            r = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
            r.raise_for_status()
            return pd.read_excel(io.BytesIO(r.content), engine="openpyxl")
        except (requests.exceptions.RequestException, OSError) as exc:
            last_err = exc
    raise last_err


def _fetch_szse_a_list() -> pd.DataFrame:
    try:
        return _call_with_retry(ak.stock_info_sz_name_code, symbol="A股列表", attempts=2)
    except (requests.exceptions.RequestException, OSError):
        df = _szse_report_xlsx("1110", "tab1")
        df["A股代码"] = df["A股代码"].astype(str).str.split(".", expand=True).iloc[:, 0].str.zfill(6).str.replace("000nan", "")
        return df[["板块", "A股代码", "A股简称", "A股上市日期", "A股总股本", "A股流通股本", "所属行业"]]


def _fetch_szse_delist() -> pd.DataFrame:
    try:
        return _call_with_retry(ak.stock_info_sz_delist, symbol="终止上市公司", attempts=2)
    except (requests.exceptions.RequestException, OSError):
        df = _szse_report_xlsx("1793_ssgs", "tab2")
        if df.empty:
            return pd.DataFrame()
        df["证券代码"] = df["证券代码"].astype(str).str.zfill(6)
        df["上市日期"] = pd.to_datetime(df["上市日期"]).dt.date
        df["终止上市日期"] = pd.to_datetime(df["终止上市日期"]).dt.date
        return df


def _call_with_retry(fn, *args, attempts: int = 3, **kwargs):
    """单次交易所/公开接口瞬断重试（指数退避），避免多源串行时单点断连导致整批重来。"""
    last_err = None
    for idx in range(attempts):
        try:
            return fn(*args, **kwargs)
        except (requests.exceptions.RequestException, OSError) as exc:
            last_err = exc
            if idx < attempts - 1:
                time.sleep(2 * (idx + 1))
    raise last_err


def _snapshot(today: date) -> tuple[dict, list[str], dict]:
    """串行取各名单（每次请求间隔 ≥1 秒），每份先落 raw，再按 (exchange, code) 归并。"""
    items: dict[tuple[str, str], dict] = {}
    unrecognized: list[str] = []

    df = _call_with_retry(ak.stock_info_sh_name_code, symbol="主板A股")
    write_sdk_frame("sse", "stock_info_sh_name_code", {"symbol": "主板A股"}, df)
    _take_stock(items, unrecognized, "SSE", df, "证券代码", "证券简称", "上市日期", None,
                "akshare.stock_info_sh_name_code")
    time.sleep(PAUSE_SECONDS)

    df = _call_with_retry(ak.stock_info_sh_name_code, symbol="科创板")
    write_sdk_frame("sse", "stock_info_sh_name_code", {"symbol": "科创板"}, df)
    _take_stock(items, unrecognized, "SSE", df, "证券代码", "证券简称", "上市日期", None,
                "akshare.stock_info_sh_name_code")
    time.sleep(PAUSE_SECONDS)

    df = _fetch_szse_a_list()
    write_sdk_frame("szse", "stock_info_sz_name_code", {"symbol": "A股列表"}, df)
    _take_stock(items, unrecognized, "SZSE", df, "A股代码", "A股简称", "A股上市日期", None,
                "akshare.stock_info_sz_name_code")
    time.sleep(PAUSE_SECONDS)

    df = _call_with_retry(ak.stock_info_bj_name_code)
    write_sdk_frame("bse", "stock_info_bj_name_code", {}, df)
    _take_stock(items, unrecognized, "BSE", df, "证券代码", "证券简称", "上市日期", None,
                "akshare.stock_info_bj_name_code")
    time.sleep(PAUSE_SECONDS)

    df = _call_with_retry(ak.stock_info_sh_delist)
    write_sdk_frame("sse", "stock_info_sh_delist", {}, df)
    _take_stock(items, unrecognized, "SSE", df, "公司代码", "公司简称", "上市日期", "暂停上市日期",
                "akshare.stock_info_sh_delist")
    time.sleep(PAUSE_SECONDS)

    df = _fetch_szse_delist()
    write_sdk_frame("szse", "stock_info_sz_delist", {"symbol": "终止上市公司"}, df)
    _take_stock(items, unrecognized, "SZSE", df, "证券代码", "证券简称", "上市日期", "终止上市日期",
                "akshare.stock_info_sz_delist")
    time.sleep(PAUSE_SECONDS)

    df = _call_with_retry(ak.fund_etf_category_sina, symbol="ETF基金")
    write_sdk_frame("sina", "fund_etf_category_sina", {"symbol": "ETF基金"}, df)
    time.sleep(PAUSE_SECONDS)
    official, listed_funds, official_non_etf = _call_with_retry(_official_fund_lists)
    _take_etf(items, unrecognized, df, official)
    added = _take_official_funds(items, official)
    _take_official_funds(items, listed_funds)
    delisted = _fill_history_dates(items, official, today)

    for key, item in items.items():
        info = official.get(key, {})
        for column in ETF_CLASS_COLUMNS:
            item[column] = info.get(column) if item["instrument_type"] == "ETF" else None
        if item["instrument_type"] == "ETF" and not info:
            item.update(rule_class_source="UNKNOWN", limit_20pct_source="UNKNOWN")
        if item["instrument_type"] == "ETF":
            item["source"] = _classification_source(item["source"], item)

    return items, unrecognized, {
        "sina_etfs": len(df), "official_etf_added": added,
        "official_non_etf": official_non_etf, "delisted": delisted,
    }


def _classification_source(source: str, values: dict) -> str:
    parts = [part for part in source.split("|")
             if not part.startswith(("rule_class=", "limit_20pct="))]
    return "|".join([*parts, f"rule_class={values['rule_class_source']}",
                     f"limit_20pct={values['limit_20pct_source']}"])


def _seed_etf_classes(std: pd.DataFrame, items: dict) -> pd.DataFrame:
    """ETF类别和20%成员属性作为改错写入全部历史版本，日期切换交给规则种子。

    保留原有版本边界、名称和风险状态；同一证券的分类属性及来源统一。
    快照中未出现的证券沿用已保存的最新分类属性。
    """
    records = std.to_dict("records")
    latest = {(row["exchange"], row["code"]): row for row in records}
    for row in records:
        if row["instrument_type"] != "ETF":
            continue
        key = (row["exchange"], row["code"])
        info = items.get(key, latest[key])
        row.update({column: (info[column] or "UNKNOWN") if column.endswith("_source")
                    else info[column] for column in ETF_CLASS_COLUMNS})
        row["source"] = _classification_source(row["source"], row)
    return pd.DataFrame(records, columns=STD_COLUMNS)


def _load_std() -> pd.DataFrame:
    if not STD_SECURITIES_PATH.exists():
        return pd.DataFrame(columns=STD_COLUMNS)
    std = pd.read_parquet(STD_SECURITIES_PATH)
    # INV-019 改错：*ST 记成了 STAR_ST、名称带"退"记成了 DELISTING。旧值就地改成本卡口径，
    # 退市整理期换成布尔列，都不新建版本。
    std["risk_status"] = std["risk_status"].replace({"STAR_ST": "*ST", "DELISTING": "NORMAL"})
    if "delisting_period" not in std:
        std["delisting_period"] = std["name"].map(_delisting_period)
    # 旧主数据没有分类列；保留全部原版本，再由刷新补入已核实的分类。
    for column in ETF_CLASS_COLUMNS:
        if column not in std:
            std[column] = None
        std[column] = std[column].astype(object).where(std[column].notna(), None)
    for column in DATE_COLUMNS:
        std[column] = pd.to_datetime(std[column])
    return std


def _latest_security_id(conn: sqlite3.Connection, std: pd.DataFrame) -> str:
    db_last = conn.execute("SELECT max(security_id) FROM security").fetchone()[0]
    std_last = None if std.empty else std["security_id"].max()
    return max(db_last or "SEC00000000", std_last or "SEC00000000")


def _next_security_id(last: str) -> str:
    return f"SEC{int(last[3:]) + 1:08d}"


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
        elif pd.isna(old_value):
            old_value = None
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
    stored = _store_snapshot(items, fetched_at, extras["delisted"])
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
        "delisted_etfs": len(extras["delisted"]),
        **stored,
        "unrecognized": unrecognized,
        "etf_rule_classes": dict(Counter(
            item["rule_class"] or "UNKNOWN" for item in items.values()
            if item["instrument_type"] == "ETF")),
        "unclassified_etfs": sorted(f"{exchange}.{code}" for (exchange, code), item in items.items()
                                    if item["instrument_type"] == "ETF" and item["rule_class"] is None),
        "fetched_at": fetched_at.isoformat(),
    }


def ingest_szse_listed_funds(workbook: bytes) -> dict:
    """从已保存的交易所原始名单写入场内 LOF 和公募 REIT。"""
    frame = pd.read_excel(io.BytesIO(workbook), engine="openpyxl", dtype={"基金代码": str})
    items = {}
    _take_official_funds(items, _szse_listed_funds(frame))
    for item in items.values():
        item.update(dict.fromkeys(ETF_CLASS_COLUMNS))
    stored = _store_snapshot(items, datetime.now(timezone.utc), {})
    return {**stored, "instrument_types": dict(Counter(item["instrument_type"] for item in items.values()))}


def _store_snapshot(items: dict, fetched_at: datetime, delisted: dict) -> dict:
    today = fetched_at.astimezone(BJ).date()
    conn = _connect()
    conn.execute("BEGIN IMMEDIATE")
    std = _seed_etf_classes(_load_std(), items)
    last_id = _latest_security_id(conn, std)
    new_ids = 0
    version_changes = 0
    corrected = 0
    delist_written = 0
    new_rows: list[dict] = []

    for (exchange, code), item in items.items():
        version_start = item["list_date"] or today
        security_id = _id_for(conn, exchange, code)
        if security_id is None:
            security_id = last_id = _next_security_id(last_id)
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
            "delisting_period": _delisting_period(item["name"]),
            "valid_from": version_start,
            "valid_to": None,
            "source": item["source"],
            "fetched_at": fetched_at,
            **{column: item[column] for column in ETF_CLASS_COLUMNS},
        }
        versions = std[(std["security_id"] == security_id)
                       & (std["exchange"] == exchange) & (std["code"] == code)]
        current = versions[versions["valid_to"].isna()]
        if current.empty:
            closed = versions[versions["delist_date"].notna()]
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
        elif item["instrument_type"] == "ETF":
            # 分类依据补全只更新来源；资产类别/名单标记变化仍走上面的SCD分支。
            for column in ("source", "rule_class_source", "limit_20pct_source"):
                std.loc[current.index, column] = version[column]

    std = pd.concat([std, pd.DataFrame(new_rows, columns=STD_COLUMNS)], ignore_index=True)
    std = _seed_etf_classes(std, items)
    for column in DATE_COLUMNS:
        std[column] = pd.to_datetime(std[column])
    std = std.sort_values(["security_id", "valid_from"]).reset_index(drop=True)
    STD_SECURITIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(std, STD_SECURITIES_PATH)
    conn.commit()
    conn.close()

    return {
        "delist_written": delist_written,
        "new_security_ids": new_ids,
        "version_changes": version_changes,
        "corrected_valid_from": corrected,
    }


def register_custom_security(
    exchange: str, code: str, name: str, board: str, instrument_type: str,
    *, list_date: date | None = None,
) -> dict:
    """登记场外基金或积存金，沿用证券流水号与生效版本。"""
    if (exchange, board, instrument_type) == ("OTC", "OTC_FUND", "OTC_FUND"):
        valid = re.fullmatch(r"[0-9]{6}", code)
    elif (exchange, board, instrument_type) == ("SGE", "GOLD_ACCUM", "GOLD_ACCUM"):
        valid = re.fullmatch(r"AU9999(?:_[^/\\]+)?", code)
    else:
        valid = False
    if not valid:
        raise ValueError(f"场外证券标识无效：{exchange}.{code} / {board} / {instrument_type}")

    now = datetime.now(timezone.utc)
    today = now.astimezone(BJ).date()
    with closing(_connect(timeout=30)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        std = _load_std()
        identity = conn.execute(
            "SELECT security_id, valid_from FROM security_identifier WHERE exchange = ? AND code = ?",
            (exchange, code),
        ).fetchone()
        if identity is None:
            security_id = _next_security_id(_latest_security_id(conn, std))
            start = list_date or today
            conn.execute("INSERT INTO security VALUES (?, ?, ?)",
                         (security_id, instrument_type, now.isoformat()))
            conn.execute("INSERT INTO security_identifier VALUES (?, ?, ?, ?, NULL)",
                         (security_id, exchange, code, start.isoformat()))
        else:
            security_id, valid_from = identity
            start = date.fromisoformat(valid_from)

        security = {"security_id": security_id, "exchange": exchange, "code": code,
                    "name": name, "board": board, "instrument_type": instrument_type}
        versions = std[(std["security_id"] == security_id)
                       & (std["exchange"] == exchange) & (std["code"] == code)]
        current = versions[versions["valid_to"].isna()]
        if not current.empty:
            first = versions["valid_from"].idxmin()
            if list_date is not None and pd.isna(std.at[first, "list_date"]):
                std.loc[versions.index, "list_date"] = pd.Timestamp(list_date)
                std.at[first, "valid_from"] = pd.Timestamp(list_date)
                conn.execute("UPDATE security_identifier SET valid_from = ? WHERE security_id = ?",
                             (list_date.isoformat(), security_id))
                changed = True
            else:
                changed = False
            index = current.index[-1]
            if current.at[index, "name"] == name:
                if changed:
                    write_parquet(std.sort_values(["security_id", "valid_from"]), STD_SECURITIES_PATH)
                return security
            if std.at[index, "valid_from"] == pd.Timestamp(today):
                std.at[index, "name"] = name
                write_parquet(std, STD_SECURITIES_PATH)
                return security
            std.at[index, "valid_to"] = pd.Timestamp(today)
            start = today
            list_date = _to_date(std.at[index, "list_date"])

        row = dict.fromkeys(STD_COLUMNS)
        row.update(security, list_date=list_date, risk_status="NORMAL", delisting_period=False,
                   valid_from=start, source="CUSTOM", fetched_at=now)
        added = pd.DataFrame([row])
        for column in DATE_COLUMNS:
            added[column] = pd.to_datetime(added[column])
        std = pd.concat([std, added], ignore_index=True) if not std.empty else added
        write_parquet(std.sort_values(["security_id", "valid_from"]), STD_SECURITIES_PATH)
    return security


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
