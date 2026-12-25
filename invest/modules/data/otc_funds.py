"""场外开放式基金与 ETF 联接基金数据层。

数据来源：天天基金 / 东方财富公开接口（ak.fund_purchase_em 申购与限额总表 +
FundMNDetailInformation 运作费率与规模 + FundMNInverstPosition 法定目标ETF +
FundMNPeriodIncrease 阶段收益 + pingzhongdata / lsjz 历史净值曲线），
落盘到 `N:\\投资系统\\数据\\std\\otc_funds\\`。
"""
from __future__ import annotations

import json
import logging
import math
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP

import akshare as ak
import pandas as pd
import requests
from bs4 import BeautifulSoup

from invest.platform.runtime.paths import STD_ROOT

logger = logging.getLogger(__name__)

BJ = timezone(timedelta(hours=8))
OTC_ROOT = STD_ROOT / "otc_funds"
CATALOG_PATH = OTC_ROOT / "catalog.json"
HISTORY_PATH = OTC_ROOT / "nav_history.parquet"

UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://fund.eastmoney.com/"}
DETAIL_URL = "https://fundmobapi.eastmoney.com/FundMNewApi/FundMNDetailInformation"
PERIOD_URL = "https://fundmobapi.eastmoney.com/FundMNewApi/FundMNPeriodIncrease"
POS_URL = "https://fundmobapi.eastmoney.com/FundMNewApi/FundMNInverstPosition"
PINGZHONG_URL = "https://fund.eastmoney.com/pingzhongdata/{code}.js"
LSJZ_URL = "https://api.fund.eastmoney.com/f10/lsjz"

CATEGORIES: list[dict[str, str]] = [
    {"id": "CN_EQUITY", "label": "A股宽基与红利", "desc": "沪深300 / 中证500 / 红利低波 / 中证红利联接与增强"},
    {"id": "BOND", "label": "债券与国债", "desc": "3–5年国债 / 政金债 / 信用纯债 / 可转债"},
    {"id": "GOLD_COMM", "label": "黄金与商品", "desc": "黄金 ETF 联接与豆粕 / 有色 / 能化商品期货联接"},
    {"id": "QDII", "label": "全球 QDII", "desc": "纳指100 / 标普500 / 日经225 / 德国DAX / 恒生与恒生科技"},
    {"id": "CASH", "label": "货币现金", "desc": "零申赎费现金管理工具，对应场内货币 ETF"},
]
CATEGORY_MAP = {c["id"]: c["label"] for c in CATEGORIES}

OTC_UNIVERSE: list[dict] = [
    # ---- A股宽基与红利（10 只） ----
    {"code": "110020", "category": "CN_EQUITY", "share_class": "A", "pair_code": "007339",
     "contract_etf": "510310", "contract_etf_name": "沪深300ETF易方达",
     "index_substitute_etf": "510300", "index_substitute_name": "沪深300ETF",
     "role": "A股大盘宽基", "highlight": "沪深300联接 A 类"},
    {"code": "007339", "category": "CN_EQUITY", "share_class": "C", "pair_code": "110020",
     "contract_etf": "510310", "contract_etf_name": "沪深300ETF易方达",
     "index_substitute_etf": "510300", "index_substitute_name": "沪深300ETF",
     "role": "A股大盘宽基", "highlight": "沪深300联接 C 类"},
    {"code": "160119", "category": "CN_EQUITY", "share_class": "A", "pair_code": "004348",
     "contract_etf": "510500", "contract_etf_name": "中证500ETF南方",
     "index_substitute_etf": "510500", "index_substitute_name": "中证500ETF",
     "role": "A股中盘成长", "highlight": "中证500联接 A 类"},
    {"code": "004348", "category": "CN_EQUITY", "share_class": "C", "pair_code": "160119",
     "contract_etf": "510500", "contract_etf_name": "中证500ETF南方",
     "index_substitute_etf": "510500", "index_substitute_name": "中证500ETF",
     "role": "A股中盘成长", "highlight": "中证500联接 C 类"},
    {"code": "007466", "category": "CN_EQUITY", "share_class": "A", "pair_code": "007467",
     "contract_etf": "512890", "contract_etf_name": "红利低波ETF华泰柏瑞",
     "index_substitute_etf": "512890", "index_substitute_name": "红利低波ETF",
     "role": "A股红利低波", "highlight": "中证红利低波联接 A 类"},
    {"code": "007467", "category": "CN_EQUITY", "share_class": "C", "pair_code": "007466",
     "contract_etf": "512890", "contract_etf_name": "红利低波ETF华泰柏瑞",
     "index_substitute_etf": "512890", "index_substitute_name": "红利低波ETF",
     "role": "A股红利低波", "highlight": "中证红利低波联接 C 类"},
    {"code": "009051", "category": "CN_EQUITY", "share_class": "A", "pair_code": "009052",
     "contract_etf": "515180", "contract_etf_name": "红利ETF易方达",
     "index_substitute_etf": "510880", "index_substitute_name": "红利ETF",
     "role": "A股高息红利", "highlight": "中证红利联接 A 类"},
    {"code": "009052", "category": "CN_EQUITY", "share_class": "C", "pair_code": "009051",
     "contract_etf": "515180", "contract_etf_name": "红利ETF易方达",
     "index_substitute_etf": "510880", "index_substitute_name": "红利ETF",
     "role": "A股高息红利", "highlight": "中证红利联接 C 类"},
    {"code": "100032", "category": "CN_EQUITY", "share_class": "A", "pair_code": "008682",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "510880", "index_substitute_name": "红利ETF",
     "role": "A股红利增强", "highlight": "富国中证红利指数增强 A 类，按前端收费展示"},
    {"code": "008682", "category": "CN_EQUITY", "share_class": "C", "pair_code": "100032",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "510880", "index_substitute_name": "红利ETF",
     "role": "A股红利增强", "highlight": "富国中证红利指数增强 C 类"},

    # ---- 债券与国债（6 只，均直接投向现券，非联接基金） ----
    {"code": "001512", "category": "BOND", "share_class": "A", "pair_code": "",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "511010", "index_substitute_name": "五年国债ETF",
     "role": "中久期国债", "highlight": "直投3–5年期国债，同类替代五年国债ETF"},
    {"code": "003376", "category": "BOND", "share_class": "A", "pair_code": "003377",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "511260", "index_substitute_name": "十年国债ETF",
     "role": "长久期政金债", "highlight": "7–10年国开债 A 类"},
    {"code": "003377", "category": "BOND", "share_class": "C", "pair_code": "003376",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "511260", "index_substitute_name": "十年国债ETF",
     "role": "长久期政金债", "highlight": "7–10年国开债 C 类"},
    {"code": "006484", "category": "BOND", "share_class": "A", "pair_code": "",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "511010", "index_substitute_name": "五年国债ETF",
     "role": "短久期政金债", "highlight": "1–3年国开债"},
    {"code": "217022", "category": "BOND", "share_class": "A", "pair_code": "",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "511220", "index_substitute_name": "城投债ETF",
     "role": "中长期信用纯债", "highlight": "产业信用债"},
    {"code": "001045", "category": "BOND", "share_class": "A", "pair_code": "",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "511380", "index_substitute_name": "可转债ETF",
     "role": "可转债股债混合", "highlight": "可转债增强债券 A 类"},

    # ---- 黄金与商品（7 只） ----
    {"code": "000216", "category": "GOLD_COMM", "share_class": "A", "pair_code": "000217",
     "contract_etf": "518880", "contract_etf_name": "黄金ETF华安",
     "index_substitute_etf": "518880", "index_substitute_name": "黄金ETF",
     "role": "黄金避险", "highlight": "华安黄金ETF联接 A 类"},
    {"code": "000217", "category": "GOLD_COMM", "share_class": "C", "pair_code": "000216",
     "contract_etf": "518880", "contract_etf_name": "黄金ETF华安",
     "index_substitute_etf": "518880", "index_substitute_name": "黄金ETF",
     "role": "黄金避险", "highlight": "华安黄金ETF联接 C 类"},
    {"code": "002610", "category": "GOLD_COMM", "share_class": "A", "pair_code": "002611",
     "contract_etf": "159937", "contract_etf_name": "黄金ETF博时",
     "index_substitute_etf": "518880", "index_substitute_name": "黄金ETF",
     "role": "黄金避险", "highlight": "博时黄金联接 A 类备选"},
    {"code": "002611", "category": "GOLD_COMM", "share_class": "C", "pair_code": "002610",
     "contract_etf": "159937", "contract_etf_name": "黄金ETF博时",
     "index_substitute_etf": "518880", "index_substitute_name": "黄金ETF",
     "role": "黄金避险", "highlight": "博时黄金联接 C 类备选"},
    {"code": "160216", "category": "GOLD_COMM", "share_class": "A", "pair_code": "",
     "contract_etf": "", "contract_etf_name": "", "index_substitute_etf": "", "index_substitute_name": "",
     "role": "广义商品", "highlight": "国泰大宗商品 LOF 的场外申购份额"},
    {"code": "007910", "category": "GOLD_COMM", "share_class": "A", "pair_code": "",
     "contract_etf": "159980", "contract_etf_name": "有色ETF大成",
     "index_substitute_etf": "159980", "index_substitute_name": "有色ETF",
     "role": "工业金属商品", "highlight": "直连上期所有色金属期货ETF"},
    {"code": "007937", "category": "GOLD_COMM", "share_class": "A", "pair_code": "",
     "contract_etf": "159985", "contract_etf_name": "豆粕ETF华夏",
     "index_substitute_etf": "159985", "index_substitute_name": "豆粕ETF",
     "role": "农产品抗通胀", "highlight": "直连大商所豆粕期货ETF"},
    {"code": "008827", "category": "GOLD_COMM", "share_class": "A", "pair_code": "",
     "contract_etf": "159981", "contract_etf_name": "能源化工ETF建信",
     "index_substitute_etf": "159981", "index_substitute_name": "能源化工ETF",
     "role": "能源化工商品", "highlight": "直连郑商所能化期货ETF"},

    # ---- 全球 QDII（11 只） ----
    {"code": "000834", "category": "QDII", "share_class": "A", "pair_code": "008971",
     "contract_etf": "159513", "contract_etf_name": "纳斯达克100ETF大成",
     "index_substitute_etf": "513100", "index_substitute_name": "纳指ETF",
     "role": "美国科技出海", "highlight": "大成纳指100联接 A 类"},
    {"code": "008971", "category": "QDII", "share_class": "C", "pair_code": "000834",
     "contract_etf": "159513", "contract_etf_name": "纳斯达克100ETF大成",
     "index_substitute_etf": "513100", "index_substitute_name": "纳指ETF",
     "role": "美国科技出海", "highlight": "大成纳指100联接 C 类"},
    {"code": "270042", "category": "QDII", "share_class": "A", "pair_code": "",
     "contract_etf": "159941", "contract_etf_name": "纳指ETF广发",
     "index_substitute_etf": "513100", "index_substitute_name": "纳指ETF",
     "role": "美国科技出海", "highlight": "广发纳指100联接 A 类"},
    {"code": "050025", "category": "QDII", "share_class": "A", "pair_code": "",
     "contract_etf": "513500", "contract_etf_name": "标普500ETF博时",
     "index_substitute_etf": "513500", "index_substitute_name": "标普500ETF",
     "role": "美国大盘出海", "highlight": "博时标普500联接 A 类"},
    {"code": "017641", "category": "QDII", "share_class": "A", "pair_code": "019305",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "513500", "index_substitute_name": "标普500ETF",
     "role": "美国大盘出海", "highlight": "摩根标普500指数 A 类"},
    {"code": "019305", "category": "QDII", "share_class": "C", "pair_code": "017641",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "513500", "index_substitute_name": "标普500ETF",
     "role": "美国大盘出海", "highlight": "摩根标普500指数 C 类"},
    {"code": "020712", "category": "QDII", "share_class": "A", "pair_code": "",
     "contract_etf": "513880", "contract_etf_name": "日经225ETF华安",
     "index_substitute_etf": "513520", "index_substitute_name": "日经225 ETF",
     "role": "日本核心出海", "highlight": "华安日经225联接 A 类"},
    {"code": "000614", "category": "QDII", "share_class": "A", "pair_code": "",
     "contract_etf": "513030", "contract_etf_name": "德国ETF华安",
     "index_substitute_etf": "513030", "index_substitute_name": "德国DAX ETF",
     "role": "欧洲核心出海", "highlight": "华安德国DAX联接 A 类"},
    {"code": "000071", "category": "QDII", "share_class": "A", "pair_code": "",
     "contract_etf": "159920", "contract_etf_name": "恒生ETF华夏",
     "index_substitute_etf": "159920", "index_substitute_name": "恒生ETF",
     "role": "港股大盘", "highlight": "华夏恒生ETF联接 A 类"},
    {"code": "012348", "category": "QDII", "share_class": "A", "pair_code": "012349",
     "contract_etf": "520920", "contract_etf_name": "天弘恒生科技ETF",
     "index_substitute_etf": "513180", "index_substitute_name": "恒生科技ETF",
     "role": "港股科技", "highlight": "天弘恒生科技联接 A 类"},
    {"code": "012349", "category": "QDII", "share_class": "C", "pair_code": "012348",
     "contract_etf": "520920", "contract_etf_name": "天弘恒生科技ETF",
     "index_substitute_etf": "513180", "index_substitute_name": "恒生科技ETF",
     "role": "港股科技", "highlight": "天弘恒生科技联接 C 类"},

    # ---- 货币现金（2 只） ----
    {"code": "000198", "category": "CASH", "share_class": "货币", "pair_code": "",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "511880", "index_substitute_name": "银华日利ETF",
     "redeem_fee_desc": "按渠道规则确认", "role": "现金锚", "highlight": "天弘余额宝货币"},
    {"code": "000009", "category": "CASH", "share_class": "货币", "pair_code": "",
     "contract_etf": "", "contract_etf_name": "",
     "index_substitute_etf": "511880", "index_substitute_name": "银华日利ETF",
     "redeem_fee_desc": "按渠道规则确认", "role": "现金锚", "highlight": "易方达天天理财货币 A 类"},
]

# 跨资产配置页「场内 ETF / 选股模块 → 精选场外基金」映射表（支持 A 类长持 / C 类短持）
ETF_TO_OTC_MAP: dict[str, dict[str, str]] = {
    "510300": {"A": "110020", "C": "007339"},
    "510310": {"A": "110020", "C": "007339"},
    "510500": {"A": "160119", "C": "004348"},
    "512890": {"A": "007466", "C": "007467"},
    "510880": {"A": "009051", "C": "009052"},
    "515180": {"A": "009051", "C": "009052"},
    "159920": {"A": "000071", "C": "000071"},
    "513100": {"A": "000834", "C": "008971"},
    "513500": {"A": "017641", "C": "019305"},
    "513030": {"A": "000614", "C": "000614"},
    "513520": {"A": "020712", "C": "020712"},
    "518880": {"A": "000216", "C": "000217"},
    "160216": {"A": "160216", "C": "160216"},
    "159985": {"A": "007937", "C": "007937"},
    "159980": {"A": "007910", "C": "007910"},
    "159981": {"A": "008827", "C": "008827"},
    "511010": {"A": "001512", "C": "001512"},
    "511260": {"A": "003376", "C": "003377"},
    "511090": {"A": "003376", "C": "003377"},
    "511220": {"A": "217022", "C": "217022"},
    "511380": {"A": "001045", "C": "001045"},
    "511360": {"A": "006484", "C": "006484"},
    "511880": {"A": "000198", "C": "000198"},
}

# A股股票核心（五项基本面 / 小神经）在场外模式下的双红利组合替代（50% 红利低波 + 50% 中证红利增强）
STOCK_SLEEVE_OTC: dict[str, list[tuple[str, float, str]]] = {
    "A": [
        ("007466", 0.50, "替代股票核心低波红利因子（占股票核心 50%）"),
        ("100032", 0.50, "替代股票核心基本面价值增强因子（占股票核心 50%）"),
    ],
    "C": [
        ("007467", 0.50, "替代股票核心低波红利因子（C类0申购费，占股票核心 50%）"),
        ("008682", 0.50, "替代股票核心基本面价值增强因子（C类0申购费，占股票核心 50%）"),
    ],
}


def _clean_text(val) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s in ("--", "-", "nan", "None", "null") else s


def _parse_pct_str(val: str | float | None) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return None if (isinstance(val, float) and math.isnan(val)) else float(val) / 100.0
    s = str(val).strip().rstrip("%")
    if not s or s in ("--", "-", "nan", "None"):
        return None
    return float(s) / 100.0


def _format_limit(status: str, raw_limit: float | None, is_money: bool) -> tuple[float | None, str]:
    """标准化申购状态与单日限额展示文本（缺失状态绝不伪装开放）。"""
    if status == "未知":
        return None, "未知"
    if status == "暂停申购":
        return 0.0, "暂停申购"
    if raw_limit is None or (isinstance(raw_limit, float) and math.isnan(raw_limit)):
        return None, "不限额" if status == "开放申购" else "未知"
    val = float(raw_limit)
    if val <= 0:
        if status == "开放申购":
            return None, "不限额"
        return None, "限额未知（见渠道公告）"
    if val >= 1e8 and status == "开放申购":
        return None, "不限额"
    if val >= 1e4:
        wan = val / 1e4
        label = f"限 {wan:g} 万元/日"
    else:
        label = f"限 {val:g} 元/日"
    return val, label


def _http_get_text(url: str, session: requests.Session, params: dict | None = None, headers: dict | None = None, timeout: int = 20) -> str:
    """优先 requests；遇东方财富 SSL 断流时用 curl.exe 重取一次。"""
    hdrs = headers or UA
    try:
        r = session.get(url, params=params, headers=hdrs, timeout=timeout)
        r.raise_for_status()
        return r.text
    except requests.exceptions.SSLError:
        full_url = requests.Request("GET", url, params=params).prepare().url
        cmd = ["curl.exe", "--silent", "--show-error", "--max-time", str(timeout)]
        for k, v in hdrs.items():
            cmd.extend(["-H", f"{k}: {v}"])
        cmd.append(full_url)
        res = subprocess.run(cmd, capture_output=True, check=True)
        return res.stdout.decode("utf-8", "replace")


def _fetch_detail(code: str, session: requests.Session) -> dict:
    txt = _http_get_text(
        DETAIL_URL,
        session,
        params={"FCODE": code, "deviceid": "1", "plat": "Iphone", "product": "EFund", "version": "6.5.5"},
        timeout=15,
    )
    return json.loads(txt).get("Datas") or {}


def _fetch_contract_etf(code: str, session: requests.Session) -> tuple[str, str]:
    txt = _http_get_text(
        POS_URL,
        session,
        params={"FCODE": code, "deviceid": "1", "plat": "Iphone", "product": "EFund", "version": "6.3.8"},
        timeout=15,
    )
    datas = json.loads(txt).get("Datas") or {}
    return _clean_text(datas.get("ETFCODE")), _clean_text(datas.get("ETFSHORTNAME"))


def _fetch_period_returns(code: str, session: requests.Session) -> dict[str, float | None]:
    txt = _http_get_text(
        PERIOD_URL,
        session,
        params={"FCODE": code, "deviceid": "1", "plat": "Iphone", "product": "EFund", "version": "6.5.5"},
        timeout=15,
    )
    datas = json.loads(txt).get("Datas") or []
    by_key = {row.get("title"): _parse_pct_str(row.get("syl")) for row in datas}
    return {
        "ret_1m": by_key.get("Y"),
        "ret_3m": by_key.get("3Y"),
        "ret_6m": by_key.get("6Y"),
        "ret_1y": by_key.get("1N"),
        "ret_3y": by_key.get("3N"),
        "ret_ytd": by_key.get("JN"),
    }


def _fetch_history_standard(code: str, session: requests.Session, published_at: str) -> list[dict]:
    """非货币基金：通过 pingzhongdata/{code}.js 一次抓取近 3 年+ 完整历史单位净值与累计净值。"""
    txt = _http_get_text(PINGZHONG_URL.format(code=code), session, timeout=20)
    m_nw = re.search(r"var Data_netWorthTrend\s*=\s*(\[.*?\]);", txt, re.S)
    m_ac = re.search(r"var Data_ACWorthTrend\s*=\s*(\[.*?\]);", txt, re.S)
    nw_list = json.loads(m_nw.group(1)) if m_nw else []
    ac_map: dict[int, float] = {}
    if m_ac:
        for pair in json.loads(m_ac.group(1)):
            if len(pair) >= 2 and pair[1] is not None:
                ac_map[int(pair[0])] = float(pair[1])

    cutoff = datetime.now(BJ).date() - timedelta(days=365 * 4)
    rows: list[dict] = []
    for item in nw_list:
        ts_ms = int(item["x"])
        d = datetime.fromtimestamp(ts_ms / 1000.0, tz=BJ).date()
        if d < cutoff:
            continue
        unit_nav = float(item["y"])
        acc_nav = ac_map.get(ts_ms, unit_nav)
        chg_raw = item.get("equityReturn")
        daily_chg = float(chg_raw) / 100.0 if chg_raw not in (None, "", "--") else None
        rows.append({
            "code": code,
            "nav_date": d.isoformat(),
            "nav_published_at": published_at,
            "unit_nav": unit_nav,
            "acc_nav": acc_nav,
            "daily_chg": daily_chg,
        })
    return rows


def _fetch_history_money(code: str, session: requests.Session, published_at: str, pages: int = 8) -> list[dict]:
    """货币基金：通过 lsjz 抓取近 160 个交易日万份收益（DWJZ）与七日年化%（LJJZ）；lsjz 连不上改用 pingzhongdata。"""
    try:
        return _fetch_history_money_lsjz(code, session, published_at, pages)
    except requests.exceptions.RequestException:
        return _fetch_history_money_pingzhong(code, session, published_at, pages * 20)


def _fetch_history_money_pingzhong(code: str, session: requests.Session, published_at: str, keep: int) -> list[dict]:
    txt = _http_get_text(PINGZHONG_URL.format(code=code), session, timeout=20)
    def series(name):
        m = re.search(rf"{name}\s*=\s*(\[.*?\]);", txt, re.S)
        return {datetime.fromtimestamp(x / 1000, BJ).strftime("%Y-%m-%d"): v for x, v in (json.loads(m.group(1)) if m else [])}
    wanfen, seven = series("Data_millionCopiesIncome"), series("Data_sevenDaysYearIncome")
    return [{
        "code": code, "nav_date": day, "nav_published_at": published_at,
        "unit_nav": float(wanfen[day]),
        "acc_nav": float(seven[day]) if seven.get(day) is not None else None,
        "daily_chg": float(wanfen[day]) / 10000.0,
    } for day in sorted(wanfen)[-keep:] if wanfen[day] is not None]


def _fetch_history_money_lsjz(code: str, session: requests.Session, published_at: str, pages: int) -> list[dict]:
    rows: list[dict] = []
    for page_idx in range(1, pages + 1):
        txt = _http_get_text(
            LSJZ_URL,
            session,
            params={"fundCode": code, "pageIndex": page_idx, "pageSize": 20},
            headers={**UA, "Referer": "https://fundf10.eastmoney.com/"},
            timeout=15,
        )
        items = ((json.loads(txt).get("Data") or {}).get("LSJZList")) or []
        for it in items:
            day = it.get("FSRQ")
            dw = it.get("DWJZ")
            lj = it.get("LJJZ")
            if not day or not dw:
                continue
            rows.append({
                "code": code,
                "nav_date": str(day),
                "nav_published_at": published_at,
                "unit_nav": float(dw),                        # 每万份收益（元）
                "acc_nav": float(lj) if lj not in (None, "", "--") else None,  # 七日年化收益率（%）
                "daily_chg": float(dw) / 10000.0,
            })
        if len(items) < 20:
            break
    rows.sort(key=lambda x: x["nav_date"])
    return rows


def _purchase_terms(row: dict, is_money: bool) -> tuple[str, float | None, str, float | None]:
    status = _clean_text(row.get('申购状态')) or '未知'
    limit, limit_text = _format_limit(status, row.get('日累计限定金额'), is_money)
    raw_fee = _clean_text(row.get('手续费'))
    fee = round(float(raw_fee) / 100.0, 6) if raw_fee else None
    return status, limit, limit_text, fee


def _channel_terms(code: str, row: dict, is_money: bool) -> tuple[str, float | None, str, float | None]:
    status, limit, text, fee = _purchase_terms(row, is_money)
    if status != "开放申购" or row.get("日累计限定金额") != 0:
        return status, limit, text, fee
    try:
        response = requests.get(f"https://fundf10.eastmoney.com/jjfl_{code}.html", headers=UA, timeout=12)
        response.raise_for_status()
        page = BeautifulSoup(response.content, "html.parser")
        details = page.get_text(" ", strip=True)
    except requests.RequestException:
        logger.warning("未取得 %s 的代销资料", code)
        details = ""
    if "尚未开通天天基金代销" in details:
        return "渠道未代销", 0., "天天基金未代销", fee
    if re.search(r"日累计申购限额\s*无限额", details):
        return status, None, "不限额", fee
    return "限额待确认", None, "限额待确认", fee


def _purchase_tiers(page: BeautifulSoup) -> list[dict]:
    heading = page.find("label", string=re.compile(r"^申购费率(?:（前端）)?$"))
    table = heading.find_next("table") if heading else None
    if not table or "天天基金优惠费率" not in table.get_text():
        return []
    tiers = []
    for row in table.select("tbody tr"):
        cells = [cell.get_text(strip=True) for cell in row.select("td")]
        if len(cells) != 2:
            return []
        band, price = cells
        lower = re.match(r"大于等于([\d.]+)万元", band)
        if not lower and not band.startswith("小于"):
            return []
        floor = float(lower[1]) * 10000 if lower else 0
        flat = re.fullmatch(r"每笔([\d.]+)元", price)
        percent = re.search(r"\|\s*([\d.]+)%$", price)
        if not (flat or percent):
            return []
        original = re.match(r"([\d.]+)%", price)
        tiers.append(dict(minimum=floor, fixed=float(flat[1]) if flat else None,
                          standard=round(float(original[1]) / 100, 8) if original else None,
                          rate=round(float(percent[1]) / 100, 8) if percent else None))
    return tiers if tiers and tiers[0]["minimum"] == 0 else []


def _fee_schedule(html: str) -> tuple[list[dict], str]:
    page = BeautifulSoup(html, "html.parser")
    heading = next((tag for tag in page.select("label") if tag.get_text(strip=True) in ("赎回费率", "赎回费率（前端）")), None)
    table = heading.find_next("table") if heading else None
    bands = []
    if table:
        for row in table.select("tbody tr"):
            cells = [cell.get_text(strip=True) for cell in row.select("td")]
            if len(cells) == 2:
                period = cells[0].replace("大于等于", "≥").replace("小于等于", "≤").replace("小于", "<").replace("大于", ">")
                bands.append(f"{period} {cells[1]}")
    return _purchase_tiers(page), " / ".join(bands)


def _fetch_fee_schedule(session, code: str, is_money: bool) -> tuple[list[dict], str]:
    if is_money:
        return [], "按渠道规则确认"
    try:
        response = session.get(f"https://fundf10.eastmoney.com/jjfl_{code}.html", headers=UA, timeout=12)
        response.raise_for_status()
        return _fee_schedule(response.content.decode("utf-8", errors="replace"))
    except requests.RequestException:
        logger.warning("读取 %s 分档费率失败，使用申购表费率", code)
        return [], ""


def _subscription_fee(meta: dict, amount: float) -> tuple[float | None, float | None, str]:
    rate = meta.get("buy_fee")
    tiers = meta.get("buy_fee_tiers") or []
    tier = next((band for band in reversed(tiers) if amount >= band["minimum"]), None)
    if tier:
        if tier["fixed"] is not None:
            return None, tier["fixed"], f"每笔 {tier['fixed']:g} 元"
        rate = tier["rate"]
    if rate is None:
        return None, None if amount else 0., "费率未知"
    ratio = Decimal(str(rate))
    fee = (Decimal(str(amount)) * ratio / (1 + ratio)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    label = f"{rate * 100:g}%" + ("（按起始档估算）" if rate and not tier else "")
    if tier and tier.get("standard"):
        label += f"（原费率 {tier['standard'] * 100:g}% 的 {rate * 10 / tier['standard']:g} 折）"
    return rate, float(fee), label


def _fetch_one_fund(spec: dict, purchase_row: dict) -> tuple[dict, list[dict]]:
    code = spec["code"]
    is_money = spec["category"] == "CASH"
    session = requests.Session()
    published_at = datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")

    # 费率规模、阶段收益、联接 ETF 来自东财手机接口；连不上时留空，由 refresh_otc_funds 用上次目录补
    try:
        detail = _fetch_detail(code, session)
        periods = _fetch_period_returns(code, session)
        live_etf_code, live_etf_name = _fetch_contract_etf(code, session)
    except requests.exceptions.RequestException:
        detail, (live_etf_code, live_etf_name) = {}, ("", "")
        periods = dict.fromkeys(("ret_1m", "ret_3m", "ret_6m", "ret_1y", "ret_3y", "ret_ytd"))
    hist = _fetch_history_money(code, session, published_at) if is_money else _fetch_history_standard(code, session, published_at)

    if not hist:
        raise RuntimeError(f"场外基金 {code} 未采集到历史净值曲线")

    latest = hist[-1]
    nav_date = latest["nav_date"]
    unit_nav = latest["unit_nav"]
    acc_nav = latest["acc_nav"]
    daily_chg = latest["daily_chg"]

    # 如果 purchase_row 有更新的当日净值（例如刚公布而 pingzhongdata 滞后数分钟），补入最新点
    p_nav = purchase_row.get("最新净值/万份收益")
    p_md = str(purchase_row.get("最新净值/万份收益-报告时间") or "").strip()
    if p_nav is not None and not (isinstance(p_nav, float) and math.isnan(p_nav)) and re.match(r"^\d{2}-\d{2}$", p_md):
        yr = datetime.now(BJ).year
        cand_date = f"{yr}-{p_md}"
        if cand_date > datetime.now(BJ).strftime("%Y-%m-%d"):
            cand_date = f"{yr - 1}-{p_md}"
        if cand_date > nav_date:
            p_val = float(p_nav)
            chg_est = (p_val / unit_nav - 1.0) if (not is_money and unit_nav) else (p_val / 10000.0 if is_money else None)
            new_pt = {
                "code": code,
                "nav_date": cand_date,
                "nav_published_at": published_at,
                "unit_nav": p_val,
                "acc_nav": (acc_nav + (p_val - unit_nav)) if (not is_money and acc_nav is not None) else acc_nav,
                "daily_chg": chg_est,
            }
            hist.append(new_pt)
            nav_date = cand_date
            unit_nav = p_val
            acc_nav = new_pt["acc_nav"]
            daily_chg = chg_est

    # 缺失状态与费率绝不默认成开放/0费率，一律标为 "未知" 或 None
    purchase_status, daily_limit, daily_limit_text, buy_fee = _channel_terms(code, purchase_row, is_money)
    tiers, redemption = _fetch_fee_schedule(session, code, is_money)
    redeem_status = _clean_text(purchase_row.get("赎回状态")) or "未知"

    raw_min = purchase_row.get("购买起点")
    min_purchase = float(raw_min) if raw_min is not None and not (isinstance(raw_min, float) and math.isnan(raw_min)) else None

    mgmt_fee = _parse_pct_str(detail.get("MGREXP"))
    custody_fee = _parse_pct_str(detail.get("TRUSTEXP"))
    sales_service_fee = _parse_pct_str(detail.get("SALESEXP"))
    if mgmt_fee is not None and custody_fee is not None:
        annual_hold_fee = round(mgmt_fee + custody_fee + (sales_service_fee or 0.0), 6)
    else:
        annual_hold_fee = None

    raw_scale = detail.get("ENDNAV")
    scale_yi = round(float(raw_scale) / 1e8, 2) if raw_scale not in (None, "", "--") else None

    contract_etf = live_etf_code or spec.get("contract_etf", "")
    contract_etf_name = live_etf_name or spec.get("contract_etf_name", "")
    sub_etf = spec.get("index_substitute_etf", "")
    sub_etf_name = spec.get("index_substitute_name", "")

    name = str(detail.get("SHORTNAME") or purchase_row.get("基金简称") or code).strip()
    record = {
        "code": code,
        "name": name,
        "category": spec["category"],
        "category_label": CATEGORY_MAP[spec["category"]],
        "share_class": spec["share_class"],
        "pair_code": spec["pair_code"],
        "contract_etf": contract_etf,
        "contract_etf_name": contract_etf_name,
        "index_substitute_etf": sub_etf,
        "index_substitute_name": sub_etf_name,
        "etf_code": contract_etf or sub_etf,
        "etf_name": contract_etf_name or sub_etf_name,
        "role": spec["role"],
        "highlight": spec["highlight"],
        "is_money": is_money,
        "fund_type": str(detail.get("FTYPE") or purchase_row.get("基金类型") or "").strip(),
        "company": str(detail.get("JJGS") or "").strip(),
        "index_name": str(detail.get("INDEXNAME") or "").strip(),
        "estab_date": str(detail.get("ESTABDATE") or "").strip(),
        "scale_yi": scale_yi,
        "scale_date": str(detail.get("FEGMRQ") or "").strip(),
        "nav_date": nav_date,
        "nav_published_at": published_at,
        "unit_nav": round(unit_nav, 4),
        "acc_nav": round(acc_nav, 4) if acc_nav is not None else None,
        "daily_chg": round(daily_chg, 6) if daily_chg is not None else None,
        "wanfen_yield": round(unit_nav, 4) if is_money else None,
        "seven_day_yield": round(acc_nav / 100.0, 6) if (is_money and acc_nav is not None) else None,
        **periods,
        "purchase_status": purchase_status,
        "redeem_status": redeem_status,
        "min_purchase": min_purchase,
        "daily_limit": daily_limit,
        "daily_limit_text": daily_limit_text,
        "buy_fee": buy_fee,
        "buy_fee_tiers": tiers,
        "purchase_updated_at": published_at if purchase_row else "",
        "redeem_fee_desc": redemption or "以渠道确认为准",
        "mgmt_fee": round(mgmt_fee, 6) if mgmt_fee is not None else None,
        "custody_fee": round(custody_fee, 6) if custody_fee is not None else None,
        "sales_service_fee": round(sales_service_fee, 6) if sales_service_fee is not None else None,
        "annual_hold_fee": annual_hold_fee,
        "history_rows": len(hist),
        "history_start": hist[0]["nav_date"],
        "history_end": hist[-1]["nav_date"],
        "source": "天天基金/东方财富",
    }
    return record, hist


def refresh_otc_funds(max_workers: int = 4) -> dict:
    """实采全部精选场外开放式基金与 ETF 联接基金，写入 std/otc_funds/catalog.json 与 nav_history.parquet。"""
    OTC_ROOT.mkdir(parents=True, exist_ok=True)
    purchase_df = ak.fund_purchase_em()
    purchase_map = purchase_df.set_index("基金代码").to_dict("index")

    records: list[dict] = []
    all_hist: list[dict] = []
    errors: list[dict] = []

    def worker(spec: dict):
        return spec["code"], _fetch_one_fund(spec, purchase_map.get(spec["code"], {}))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(worker, spec) for spec in OTC_UNIVERSE]
        for spec, fut in zip(OTC_UNIVERSE, futures):
            try:
                _, (rec, hist) = fut.result()
                records.append(rec)
                all_hist.extend(hist)
            except Exception as exc:
                errors.append({"code": spec["code"], "error": f"{type(exc).__name__}: {exc}"})

    # 本轮没取到的字段用上次目录补；整只失败的基金保留上次记录，目录不因一时连不上而变空
    previous = {}
    previous_date = ""
    if CATALOG_PATH.exists():
        prior = load_otc_catalog()
        previous_date = prior.get("purchase_updated_at") or prior.get("updated_at", "")
        previous = {r["code"]: r for r in prior.get("funds", [])}
    for rec in records:
        old = previous.get(rec["code"], {})
        for key, value in old.items():
            if key in {"purchase_status", "purchase_updated_at", "redeem_status", "min_purchase", "daily_limit",
                       "daily_limit_text", "buy_fee", "buy_fee_tiers"}:
                continue
            if rec.get(key) in (None, "") and value not in (None, ""):
                rec[key] = value
    got = {r["code"] for r in records}
    for code, prior_record in previous.items():
        if code not in got:
            prior_record.setdefault("purchase_updated_at", previous_date)
            prior_record["purchase_carried"] = True
            records.append(prior_record)

    order = {spec["code"]: i for i, spec in enumerate(OTC_UNIVERSE)}
    records.sort(key=lambda r: order.get(r["code"], 999))

    now_bj = datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
    as_of = max((r["nav_date"] for r in records), default="")
    catalog = {
        "updated_at": now_bj,
        "as_of": as_of,
        "count": len(records),
        "error_count": len(errors),
        "errors": errors,
        "categories": CATEGORIES,
        "funds": records,
    }
    CATALOG_PATH.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    hist_df = pd.DataFrame(all_hist)
    if HISTORY_PATH.exists():
        hist_df = pd.concat([pd.read_parquet(HISTORY_PATH), hist_df], ignore_index=True)
    hist_df = hist_df.drop_duplicates(["code", "nav_date"], keep="last").sort_values(["code", "nav_date"]).reset_index(drop=True)
    hist_df.to_parquet(HISTORY_PATH, index=False)

    return catalog


HITHINK_QDII_QUOTA_PATH = STD_ROOT / "hithink_fuyao" / "qdii_quota_latest.json"


def load_hithink_qdii_quota_overlay() -> dict:
    """读取同花顺扶摇每日归档的 QDII 场外申购限额快照（离线直读，不联网）。"""
    if not HITHINK_QDII_QUOTA_PATH.is_file():
        return {"as_of": "", "summary": [], "by_code": {}}
    try:
        doc = json.loads(HITHINK_QDII_QUOTA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"as_of": "", "summary": [], "by_code": {}}
    by_code: dict[str, dict] = {}
    for row in doc.get("rows") or []:
        code = str(row.get("thscode") or "").split(".")[0].strip()
        if not code:
            continue
        raw_q = row.get("quota_raw")
        q_val: float | None
        if raw_q in (None, "", "null"):
            q_val = None
        else:
            try:
                q_val = float(raw_q)
            except (TypeError, ValueError):
                q_val = None
        if code not in by_code:
            by_code[code] = {
                "quota_rmb": q_val,
                "fund_name": str(row.get("fund_name") or ""),
                "sub_tab": str(row.get("sub_tab") or ""),
            }
    return {
        "as_of": str(doc.get("as_of") or ""),
        "fetched_at_bj": str(doc.get("fetched_at_bj") or ""),
        "summary": doc.get("summary") or [],
        "by_code": by_code,
    }


def load_otc_catalog() -> dict:
    """读取本地落盘的场外基金目录（首屏离线直读，不联网），并自动叠加同花顺最新 QDII 限额。"""
    if not CATALOG_PATH.exists():
        return {
            "updated_at": "",
            "as_of": "",
            "count": 0,
            "error_count": 0,
            "errors": [],
            "categories": CATEGORIES,
            "funds": [],
        }
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    overlay = load_hithink_qdii_quota_overlay()
    by_code = overlay.get("by_code") or {}
    q_as_of = overlay.get("as_of") or ""
    if by_code and q_as_of:
        catalog["hithink_qdii_quota_as_of"] = q_as_of
        catalog["hithink_qdii_summary"] = overlay.get("summary") or []
        for f in catalog.get("funds") or []:
            code = str(f.get("code") or "").strip()
            hit = by_code.get(code)
            if not hit:
                continue
            q_val = hit["quota_rmb"]
            f["hithink_daily_quota_rmb"] = q_val
            f["hithink_quota_as_of"] = q_as_of
            existing_day = str(f.get("purchase_updated_at") or catalog.get("purchase_updated_at") or "")[:10]
            if not existing_day or q_as_of >= existing_day or f.get("daily_limit") is None:
                if q_val is None:
                    f["purchase_status"] = "开放申购"
                    f["daily_limit"] = None
                    f["daily_limit_text"] = "不限额（同花顺扶摇）"
                elif q_val <= 0:
                    f["purchase_status"] = "暂停申购"
                    f["daily_limit"] = 0.0
                    f["daily_limit_text"] = "暂停申购（同花顺扶摇）"
                else:
                    f["purchase_status"] = "限大额申购"
                    f["daily_limit"] = q_val
                    f["daily_limit_text"] = f"单日限购 {q_val:g} 元（同花顺扶摇）"
                f["purchase_updated_at"] = overlay.get("fetched_at_bj") or q_as_of
    return catalog


def load_otc_fund_map() -> dict[str, dict]:
    return {f["code"]: f for f in load_otc_catalog().get("funds", [])}


def load_otc_history(code: str, days: int = 365 * 3) -> list[dict]:
    """读取单只场外基金的历史净值序列（供折线图展示）。"""
    if not HISTORY_PATH.exists():
        return []
    df = pd.read_parquet(HISTORY_PATH, filters=[("code", "==", code)])
    if df.empty:
        return []
    df = df.sort_values("nav_date")
    if days > 0:
        cutoff = (datetime.now(BJ).date() - timedelta(days=days)).isoformat()
        sub = df[df["nav_date"] >= cutoff]
        if len(sub) >= 10:
            df = sub
    has_pub = "nav_published_at" in df.columns
    return [
        {
            "date": str(r.nav_date),
            "nav_published_at": str(r.nav_published_at) if has_pub and pd.notna(r.nav_published_at) else "",
            "unit_nav": None if pd.isna(r.unit_nav) else round(float(r.unit_nav), 4),
            "acc_nav": None if pd.isna(r.acc_nav) else round(float(r.acc_nav), 4),
            "daily_chg": None if pd.isna(r.daily_chg) else round(float(r.daily_chg), 6),
        }
        for r in df.itertuples(index=False)
    ]


def _allocate_exact_cents(weights: list[float], capital: float) -> list[float]:
    """最大余数法按总资金精确分摊到人民币每一分钱，严格保证 sum == capital（0 留存碎股浪费）。"""
    total_cents = int(round(capital * 100))
    w_sum = sum(weights)
    if w_sum <= 0 or not weights:
        return [0.0 for _ in weights]
    exact = [total_cents * (w / w_sum) for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    remainder = total_cents - sum(floors)
    order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - floors[i]), -weights[i], i))
    for i in order[:remainder]:
        floors[i] += 1
    return [round(c / 100.0, 2) for c in floors]


def allocation_otc_code(row: dict, share_class: str) -> str:
    from invest.modules.allocation.fund_portfolios import EXPOSURES

    feeder = row.get('otc_feeder') or {}
    code = row['code']
    anchor = next((key for key, (_, peers) in EXPOSURES.items() if code in peers), code)
    return (ETF_TO_OTC_MAP.get(code, {}).get(share_class)
            or feeder.get('code' if share_class == 'A' else 'c_code')
            or ETF_TO_OTC_MAP.get(anchor, {}).get(share_class) or '')


def _allocation_purchase_map() -> dict:
    try:
        return ak.fund_purchase_em().set_index('基金代码').to_dict('index')
    except requests.RequestException:
        logger.warning('读取场外申购状态失败', exc_info=True)
        return {}


def _allocation_fund_meta(spec: dict, purchase_row: dict) -> dict:
    from invest.modules.data import ensure_otc_fund, latest_asset_price
    from invest.modules.data.multi_asset_nav import _user_funds, search_otc_fund

    code = spec['code']
    today = datetime.now(BJ).date()
    security = _user_funds().get(code)
    try:
        security = ensure_otc_fund(code)
    except (requests.RequestException, RuntimeError):
        logger.warning('刷新场外基金 %s 净值失败', code, exc_info=True)

    is_money = spec['category'] == 'CASH'
    price, day, _ = latest_asset_price(security, today) if security and not is_money else (None, None, None)
    nav = {}
    if price is None:
        history = load_otc_history(code, days=30)
        if history:
            nav = history[-1]
    matches = [] if security else search_otc_fund(code, limit=1)
    name = security['name'] if security else (matches[0]['name'] if matches else code)
    status, limit, limit_text, fee = _channel_terms(code, purchase_row, is_money)
    tiers, redemption = _fetch_fee_schedule(requests, code, is_money)
    minimum = purchase_row.get("购买起点")
    return {
        **spec,
        'name': name,
        'redeem_fee_desc': redemption or '以渠道确认为准',
        'buy_fee_tiers': tiers,
        'min_purchase': float(minimum) if pd.notna(minimum) else None,
        'category_label': CATEGORY_MAP[spec['category']],
        'purchase_status': status,
        'purchase_updated_at': datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S") if purchase_row else "",
        'daily_limit': limit,
        'daily_limit_text': limit_text,
        'buy_fee': fee,
        'nav_date': day.isoformat() if day else nav.get('date', ''),
        'nav_published_at': nav.get('nav_published_at', ''),
        'unit_nav': float(price) if price is not None else nav.get('unit_nav'),
        'is_money': is_money,
        'seven_day_yield': nav.get('seven_day_yield'),
        'ret_1y': None,
    }


def _allocation_missing_funds(codes: list[str]) -> dict[str, dict]:
    from invest.app import kit

    specs = {spec['code']: spec for spec in OTC_UNIVERSE}
    interval = int(datetime.now(BJ).timestamp() // 1800)

    def load(code):
        return kit.cached_sig(('alloc-otc-meta', code), interval,
                              lambda: _allocation_fund_meta(specs[code], purchases.get(code, {})))

    purchases = kit.cached_sig('alloc-otc-purchases', interval, _allocation_purchase_map)
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(codes, pool.map(load, codes)))


def build_otc_allocation_plan(live_data: dict, share_class: str = "A") -> dict:
    """按资产目标合并同一份额，分别核算策略现金、申购金额和渠道差额。"""
    sc = "C" if str(share_class).upper() == "C" else "A"
    catalog = load_otc_catalog()
    fund_map = {fund['code']: fund for fund in catalog['funds']}
    available_codes = set(fund_map).union(spec["code"] for spec in OTC_UNIVERSE)
    catalog_date = catalog.get("purchase_updated_at") or catalog.get("updated_at", "")
    capital = float(live_data["capital"])
    unmapped = []

    # 聚合同一只场外基金的目标权重与说明
    buckets: dict[str, dict] = {}

    def add_bucket(otc_code: str, weight: float, source_label: str, etf_ref: str, note: str):
        if weight <= 0:
            return
        entry = buckets.get(otc_code)
        if entry is None:
            buckets[otc_code] = {
                "code": otc_code,
                "weight": weight,
                "sources": [source_label],
                "etf_refs": [etf_ref] if etf_ref else [],
                "notes": [note] if note else [],
            }
        else:
            entry["weight"] += weight
            if source_label not in entry["sources"]:
                entry["sources"].append(source_label)
            if etf_ref and etf_ref not in entry["etf_refs"]:
                entry["etf_refs"].append(etf_ref)
            if note and note not in entry["notes"]:
                entry["notes"].append(note)

    for row in live_data["rows"]:
        w = float(row["weight"])
        if w <= 0:
            continue
        if row["is_stock_sleeve"]:
            for otc_code, ratio, desc in STOCK_SLEEVE_OTC[sc]:
                add_bucket(otc_code, w * ratio, row["name"], "512890/510880", desc)
        else:
            etf_code = row["code"]
            otc_code = allocation_otc_code(row, sc)
            if not otc_code or otc_code not in available_codes:
                unmapped.append(dict(code=etf_code, name=row["name"], weight=w))
                continue
            note = ""
            if etf_code in ("511090", "511130", "511260"):
                note = "场外用 7–10 年国开债指数替代，券种和久期与原国债仓不同。"
            add_bucket(otc_code, w, f"{row['name']}({etf_code})", etf_code, note)

    missing = [code for code in buckets if code not in fund_map]
    if missing:
        fund_map.update(_allocation_missing_funds(missing))
    ordered = sorted(buckets.values(), key=lambda x: (-x["weight"], x["code"]))
    weights = [item["weight"] for item in ordered + unmapped]
    if sum(weights) > 1.00000001:
        for item in ordered + unmapped:
            item["weight"] /= sum(weights)
    reserve_weight = max(0., 1. - sum(weights))
    reserved_cash = round(round(capital, 2) * reserve_weight, 2)
    amounts = _allocate_exact_cents(weights, round(capital, 2) - reserved_cash)
    target_amounts = amounts[:len(ordered)]
    for item, amount in zip(unmapped, amounts[len(ordered):]):
        item["target_amount"] = amount
    unmapped_amount = round(sum(item["target_amount"] for item in unmapped), 2)

    rows: list[dict] = []
    limited_count = 0
    paused_count = 0
    unknown_count = 0
    below_minimum_count = 0
    unknown_fee_count = 0
    est_buy_fee_total = 0.0

    for item, target_amt in zip(ordered, target_amounts):
        code = item["code"]
        meta = fund_map[code]

        status = meta.get("purchase_status") or "未知"
        limit_val = meta.get("daily_limit")
        minimum = meta.get("min_purchase") or 0.
        limit_text = meta.get("daily_limit_text") or ""
        sub_etf = meta.get("index_substitute_etf") or meta.get("etf_code") or ""
        sub_etf_name = meta.get("index_substitute_name") or meta.get("etf_name") or ""
        contract_etf = meta.get("contract_etf") or ""
        contract_etf_name = meta.get("contract_etf_name") or ""
        alt_hint = f"合同联接 {contract_etf}" if contract_etf and contract_etf == sub_etf else (
            f"场内参考 {sub_etf}" + (f"（或合同标的 {contract_etf}）" if contract_etf else "")
            if sub_etf else "原场内工具")

        limit_warning = ""
        days_needed: int | None = 1
        if status == "渠道未代销":
            order_amt = 0.
            unallocated_amt = target_amt
            days_needed = None
            limit_warning = f"天天基金未代销，保留 {target_amt:,.2f} 元目标，可在其他渠道核对。"
        elif status == "暂停申购" or limit_val == 0:
            paused_count += 1
            order_amt = 0.0
            unallocated_amt = round(target_amt, 2)
            days_needed = None
            limit_text = "暂停申购" if status == "暂停申购" else "单日限额为零"
            limit_warning = f"{limit_text}，未安排 {unallocated_amt:,.2f} 元。可比较{alt_hint}。"
        elif status == "未知" or (status != "开放申购" and not limit_val) or (limit_val is not None and limit_val < 0):
            unknown_count += 1
            order_amt = 0.0
            unallocated_amt = round(target_amt, 2)
            days_needed = None
            limit_text = "限额待确认"
            limit_warning = f"{limit_text}，保留目标 {unallocated_amt:,.2f} 元。可比较{alt_hint}。"
        elif 0 < target_amt and min(target_amt, limit_val or target_amt) < minimum:
            below_minimum_count += 1
            order_amt = 0.
            unallocated_amt = target_amt
            days_needed = None
            limit_warning = f"单笔未达该渠道起购额 {minimum:,.2f} 元，保留目标 {target_amt:,.2f} 元。"
        elif limit_val is not None and target_amt > limit_val:
            limited_count += 1
            order_amt = round(min(target_amt, float(limit_val)), 2)
            unallocated_amt = round(target_amt - order_amt, 2)
            days_needed = int(math.ceil(target_amt / float(limit_val)))
            limit_text = f"限 {limit_val:g} 元/日"
            limit_warning = f"限额不变时至少需 {days_needed:,} 个开放日。可比较{alt_hint}。"
        else:
            order_amt = round(target_amt, 2)
            unallocated_amt = 0.0
            days_needed = 1

        buy_fee_rate, est_fee, fee_label = _subscription_fee(meta, order_amt)
        if est_fee is not None:
            est_buy_fee_total += est_fee
        else:
            unknown_fee_count += 1
        updated_at = meta.get("purchase_updated_at", catalog_date)
        if meta.get("purchase_carried"):
            limit_warning = f"沿用 {updated_at or '日期未知'} 的申购资料。{limit_warning}"

        rows.append({
            "code": code,
            "name": meta["name"],
            "category": meta["category"],
            "category_label": meta["category_label"],
            "share_class": meta["share_class"],
            "role": meta["role"],
            "contract_etf": contract_etf,
            "contract_etf_name": contract_etf_name,
            "index_substitute_etf": sub_etf,
            "index_substitute_name": sub_etf_name,
            "etf_code": sub_etf or contract_etf,
            "etf_name": sub_etf_name or contract_etf_name,
            "source_label": " + ".join(item["sources"]),
            "weight": item["weight"],
            "target_amount": round(target_amt, 2),
            "order_amount": order_amt,
            "unallocated_amount": unallocated_amt,
            "nav_date": meta["nav_date"],
            "nav_published_at": meta.get("nav_published_at", ""),
            "unit_nav": meta["unit_nav"],
            "is_money": meta["is_money"],
            "seven_day_yield": meta["seven_day_yield"],
            "ret_1y": meta["ret_1y"],
            "purchase_status": status,
            "purchase_updated_at": updated_at,
            "min_purchase": minimum or None,
            "daily_limit": limit_val,
            "daily_limit_text": limit_text,
            "days_needed": days_needed,
            "limit_warning": limit_warning,
            "buy_fee": buy_fee_rate,
            "fee_label": fee_label,
            "est_buy_fee": est_fee,
            "sales_service_fee": meta.get("sales_service_fee"),
            "annual_hold_fee": meta.get("annual_hold_fee"),
            "redeem_fee_desc": meta["redeem_fee_desc"],
            "note": "；".join(item["notes"]),
        })

    total_target = round(sum(r["target_amount"] for r in rows), 2)
    total_order = round(sum(r["order_amount"] for r in rows), 2)
    total_unallocated = round(sum(r["unallocated_amount"] for r in rows), 2)
    notes = ["场外按金额申购。历史曲线、风险、持仓回测和调仓建议均对应原方案。费率取天天基金前端优惠档，其他渠道可能不同。"]
    if sum(weights) > 1.00000001:
        notes.append(f"原目标合计 {sum(weights):.2%}，场外清单按本金等比例换算。")
    if any(row["is_stock_sleeve"] and row["weight"] > 0 for row in live_data["rows"]):
        notes.append("个股部分由红利低波和红利指数增强基金各替代一半。")
    if any(row["code"] in ("511090", "511130", "511260") for row in live_data["rows"]):
        notes.append("十年及三十年国债仓改用 7–10 年国开债指数，券种和久期不同。")

    dates = sorted({row["nav_date"] for row in rows if row["nav_date"]})
    updates = sorted({row["purchase_updated_at"] for row in rows if row["purchase_updated_at"]})
    return {
        "share_class": sc,
        "description": "".join(notes),
        "as_of": dates[-1] if dates else "",
        "nav_range": " 至 ".join(dict.fromkeys(dates[:1] + dates[-1:])) or "暂无净值",
        "updated_at": " 至 ".join(dict.fromkeys(updates[:1] + updates[-1:])) or catalog_date,
        "total_capital": round(capital, 2),
        "total_target_amount": total_target,
        "total_order_amount": total_order,
        "total_unallocated_amount": total_unallocated,
        "reserved_cash": reserved_cash,
        "reserved_weight": reserve_weight,
        "unmapped": unmapped,
        "unmapped_amount": unmapped_amount,
        "cash_residual": round(reserved_cash + total_unallocated + unmapped_amount, 2),
        "fund_count": len(rows),
        "limited_count": limited_count,
        "paused_count": paused_count,
        "unknown_count": unknown_count,
        "below_minimum_count": below_minimum_count,
        "unknown_fee_count": unknown_fee_count,
        "est_buy_fee_total": round(est_buy_fee_total, 2),
        "rows": rows,
    }


if __name__ == "__main__":
    result = refresh_otc_funds()
    print(f"采集完成：共 {result['count']} 只，失败 {result['error_count']} 只，最新净值日 {result['as_of']}（北京时间 {result['updated_at']}）")
    if result["errors"]:
        for err in result["errors"]:
            print("  FAIL:", err)
