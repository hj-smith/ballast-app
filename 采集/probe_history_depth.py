"""免费源历史可回溯深度实测（探针）。

每个探针一个子进程跑（防某个接口卡死拖垮整轮），串行、间隔 >=1 秒；
每次抓取都按 raw 层规范落一份原始返回 + meta（data/raw/<source>/<dt>/...）。

用法：
  python probe_history_depth.py                 # 跑全部
  python probe_history_depth.py --only min_em_1m
  python probe_history_depth.py --list
结果：
  屏幕打印一张表；同时写 数据/probe/probe_<UTC时间>.json 与 .md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from raw_writer import RawSession, save_from_df, utc_now  # noqa: E402

PROBE_OUT = Path(r"G:/Claude/投资系统/数据/probe")

DATE_COLS = ["day", "时间", "日期", "数据日期", "交易日", "公告日期", "变动日期", "date"]

SRC_KEY = {
    "新浪": "sina",
    "东财": "eastmoney",
    "通达信(mootdx)": "tdx",
    "通达信(打补丁)": "tdx",
    "中证指数": "csindex",
    "申万(swsresearch)": "sw",
    "上交所": "sse",
    "深交所": "szse",
    "巨潮资讯": "cninfo",
    "百度股市通": "baidu",
    "腾讯": "tencent",
}


def raw_source(spec: dict) -> str:
    key = SRC_KEY.get(spec["src"], "other")
    fn = spec["api"].split("(")[0].replace("akshare.", "").split(".")[-1].strip()
    return f"{key}.{fn}"


# ---------------------------------------------------------------- 工具
def pick_date_col(df: pd.DataFrame) -> str | None:
    """找日期列：先看名字里带 日/date/时间/day 的，逐个试着转 datetime 取最早最晚。"""
    cands = [c for c in df.columns if any(k in str(c).lower() for k in ("日", "date", "时间", "day"))]
    best = None
    best_n = 0
    for c in cands:
        try:
            s = pd.to_datetime(df[c].astype(str).str.replace(r"\.0$", "", regex=True), errors="coerce")
        except Exception:  # noqa: BLE001
            continue
        n = int(s.notna().sum())
        if n > best_n:
            best_n, best = n, c
    return best


def summarize_df(df: pd.DataFrame, label: str = "") -> dict:
    out = {"rows": len(df), "columns": list(df.columns)[:25], "label": label}
    if df is None or len(df) == 0:
        out["empty"] = True
        return out
    dc = pick_date_col(df)
    out["date_col"] = dc
    if dc is not None:
        s = pd.to_datetime(df[dc].astype(str).str.replace(r"\.0$", "", regex=True), errors="coerce").dropna()
        if len(s):
            out["earliest"] = s.min().strftime("%Y-%m-%d")
            out["latest"] = s.max().strftime("%Y-%m-%d")
            out["distinct_dates"] = int(s.dt.normalize().nunique())
    out["first_row"] = df.head(1).astype(str).to_dict("records")
    return out


def fetch_with_retry(fn, *, retries: int = 2, wait: float = 90.0):
    """东财 push2 限流时等一会儿再试一次；其他错误直接抛。"""
    last = None
    for i in range(retries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            msg = f"{type(e).__name__}: {e}"
            if i < retries and ("限流" in msg or "RateLimit" in msg or "断开了连接" in msg):
                print(f"[probe] 命中限流，等 {wait:.0f}s 后重试（{i + 1}/{retries}）：{msg}", file=sys.stderr)
                time.sleep(wait)
                continue
            raise
    raise last  # pragma: no cover


# ---------------------------------------------------------------- 探针
def _tdx_client():
    """跳 SetupCmd3 补丁（同机另一路已定位：原装 mootdx 卡在 tdxpy 1→2→3 握手的第三步，
    之后服务器对所有 K 线请求只回 2 字节错误码 800）。服务器必须写死，bestip() 在本机返回 None。"""
    import mootdx.quotes as mq
    from tdxpy.hq import TdxHq_API
    from tdxpy.parser.setup_commands import SetupCmd1, SetupCmd2

    class HqNoSetup3(TdxHq_API):
        def setup(self):
            SetupCmd1(self.client).call_api()
            SetupCmd2(self.client).call_api()

    mq.TdxHq_API = HqNoSetup3
    from mootdx.quotes import Quotes

    return Quotes.factory(
        market="std", multithread=False, heartbeat=False, server=("124.70.199.56", 7709)
    )


def p_min_sina_1m():
    import akshare as ak

    return ak.stock_zh_a_minute(symbol="sh600000", period="1", adjust="")


def p_min_sina_5m():
    import akshare as ak

    return ak.stock_zh_a_minute(symbol="sh600000", period="5", adjust="")


def p_min_em_1m():
    import akshare as ak

    return ak.stock_zh_a_hist_min_em(
        symbol="600000",
        start_date="2005-01-01 09:30:00",
        end_date="2026-11-17 15:00:00",
        period="1",
        adjust="",
    )


def p_min_em_5m():
    import akshare as ak

    return ak.stock_zh_a_hist_min_em(
        symbol="600000",
        start_date="2005-01-01 09:30:00",
        end_date="2026-11-17 15:00:00",
        period="5",
        adjust="",
    )


def _tdx_bars(freq: int) -> pd.DataFrame:
    c = _tdx_client()
    frames = []
    start = 0
    while start < 40000:
        df = c.bars(symbol="600000", frequency=freq, start=start, offset=800)
        if df is None or len(df) == 0:
            break
        frames.append(df)
        if len(df) < 800:
            break
        start += 800
        time.sleep(0.2)
    if not frames:
        raise RuntimeError(f"通达信返回 0 根 K 线（frequency={freq}，已打跳 SetupCmd3 补丁）")
    out = pd.concat(frames)
    return out[~out.index.duplicated(keep="first")].sort_index()


def p_min_tdx_1m():
    return _tdx_bars(8)


def p_min_tdx_5m():
    return _tdx_bars(0)


def p_flow_individual_em():
    import akshare as ak

    return ak.stock_fund_flow_individual_hist_em(stock="600000", market="sh")


def p_board_concept_cons_em():
    import akshare as ak

    return ak.stock_board_concept_cons_em(symbol="融资融券")


def p_board_concept_hist_em():
    import akshare as ak

    return ak.stock_board_concept_hist_em(
        symbol="融资融券", period="daily", start_date="20100101", end_date="20261117", adjust=""
    )


def p_board_industry_cons_em():
    import akshare as ak

    return ak.stock_board_industry_cons_em(symbol="小金属")


def p_board_industry_hist_em():
    import akshare as ak

    return ak.stock_board_industry_hist_em(
        symbol="小金属", period="日k", start_date="20100101", end_date="20261117", adjust=""
    )


def p_index_cons_csindex():
    import akshare as ak

    return ak.index_stock_cons_csindex(symbol="000300")


def p_index_cons_weight_csindex():
    import akshare as ak

    return ak.index_stock_cons_weight_csindex(symbol="000300")


def p_index_cons_sina():
    import akshare as ak

    return ak.index_stock_cons_sina(symbol="000300")


def p_etf_spot_em():
    import akshare as ak

    return ak.fund_etf_spot_em()


def p_etf_nav_hist_em():
    import akshare as ak

    return ak.fund_exchange_nav_hist_em(
        fund="510300", start_date="20040101", end_date="20261117"
    )


def p_etf_pcf():
    import akshare as ak

    return ak.fund_etf_pcf(symbol="510300")


def p_margin_sse():
    import akshare as ak

    out = {}
    for d in ["20100331", "20150105", "20200102"]:
        try:
            out[d] = ak.stock_margin_detail_sse(date=d)
        except Exception as e:  # noqa: BLE001
            out[d] = e
        time.sleep(1.2)
    return out


def p_margin_szse():
    import akshare as ak

    out = {}
    for d in ["20110104", "20150105", "20200102"]:
        try:
            out[d] = ak.stock_margin_detail_szse(date=d)
        except Exception as e:  # noqa: BLE001
            out[d] = e
        time.sleep(1.2)
    return out


def p_lhb_em():
    import akshare as ak

    out = {}
    for a, b in [("20100104", "20100131"), ("20150105", "20150130")]:
        try:
            out[f"{a}~{b}"] = ak.stock_lhb_detail_em(start_date=a, end_date=b)
        except Exception as e:  # noqa: BLE001
            out[f"{a}~{b}"] = e
        time.sleep(1.2)
    return out


def p_gdhs_detail_em():
    import akshare as ak

    return ak.stock_zh_a_gdhs_detail_em(symbol="600000")


def p_gdhs_by_date():
    import akshare as ak

    out = {}
    for d in ["20100331", "20120331", "20150630"]:
        try:
            out[d] = ak.stock_zh_a_gdhs(symbol=d)
        except Exception as e:  # noqa: BLE001
            out[d] = e
        time.sleep(1.2)
    return out


def p_news_em():
    import akshare as ak

    return ak.stock_news_em(symbol="600000")


def p_notice_em():
    import akshare as ak

    out = {}
    for d in ["20050104", "20100104", "20150105"]:
        try:
            out[d] = ak.stock_notice_report(symbol="全部", date=d)
        except Exception as e:  # noqa: BLE001
            out[d] = e
        time.sleep(1.2)
    return out


def p_notice_em_early():
    import akshare as ak

    return ak.stock_notice_report(symbol="全部", date="20000104")


def p_ann_cninfo_early():
    import akshare as ak

    return ak.stock_zh_a_disclosure_report_cninfo(
        symbol="600000", market="沪深京", start_date="20000101", end_date="20001231"
    )


def p_index_component_sw():
    import akshare as ak

    return ak.index_component_sw(symbol="801001")


def p_ann_cninfo():
    import akshare as ak

    out = {}
    for a, b in [("20050101", "20051231"), ("20150101", "20150331")]:
        try:
            out[f"{a}~{b}"] = ak.stock_zh_a_disclosure_report_cninfo(
                symbol="600000", market="沪深京", start_date=a, end_date=b
            )
        except Exception as e:  # noqa: BLE001
            out[f"{a}~{b}"] = e
        time.sleep(1.2)
    return out


def p_value_em():
    import akshare as ak

    return ak.stock_value_em(symbol="600000")


def p_valuation_baidu():
    import akshare as ak

    return ak.stock_zh_valuation_baidu(symbol="600000", indicator="市盈率(TTM)", period="全部")


def p_spot_tx():
    import akshare as ak

    return ak.stock_zh_a_spot_tx()


def _sw_code(lst: pd.DataFrame) -> str:
    code = str(lst.iloc[0]["行业代码"])
    return code.split(".")[0]


def p_sw_first_cons():
    import akshare as ak

    lst = ak.index_first_info_sw()
    time.sleep(1.2)
    code = _sw_code(lst)
    return {"一级板块列表": lst, f"一级成分({code})": ak.index_component_sw(symbol=code)}


def p_sw_second_cons():
    import akshare as ak

    lst = ak.index_second_info_sw()
    time.sleep(1.2)
    code = _sw_code(lst)
    return {"二级板块列表": lst, f"二级成分({code})": ak.index_component_sw(symbol=code)}


def p_sw_third_cons():
    import akshare as ak

    lst = ak.index_third_info_sw()
    time.sleep(1.2)
    raw = str(lst.iloc[0]["行业代码"])
    code2 = raw if raw.endswith(".SI") else f"{raw.split('.')[0]}.SI"
    return {"三级板块列表": lst, f"三级成分({code2})": ak.index_third_cons_sw(symbol=code2)}


def p_sw_clf_hist():
    """申万官方 xls：个股行业分类变动历史。akshare 一封失败就丢，这里自己重试 3 次。"""
    import io

    import requests

    url = "https://www.swsresearch.com/swindex/pdf/SwClass2021/StockClassifyUse_stock.xls"
    hdrs = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
    }
    last = None
    for _ in range(3):
        try:
            r = requests.get(url, headers=hdrs, timeout=45, verify=False)
            r.raise_for_status()
            return pd.read_excel(io.BytesIO(r.content), dtype={"股票代码": "str", "行业代码": "str"})
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(5)
    raise last


def p_zygc_em():
    import akshare as ak

    try:
        return ak.stock_zygc_em(symbol="SH600519")
    except Exception as err_ak:  # noqa: BLE001
        # 换成 http 再试一次：区分“接口本身要改”和“https 握手被断”
        import requests

        r = requests.get(
            "http://emweb.securities.eastmoney.com/PC_HSF10/BusinessAnalysis/PageAjax",
            params={"code": "SH600519"},
            timeout=30,
        )
        r.raise_for_status()
        js = r.json()
        df = pd.DataFrame(js["zygcfx"])
        df.attrs["fallback_note"] = f"akshare https 失败（{type(err_ak).__name__}），这里走 http 成功"
        return df


def p_flow_individual_em_direct():
    from em_direct import fetch_fund_flow

    return fetch_fund_flow("600000")


def p_min_em_1m_direct():
    from em_direct import fetch_min_kline

    return fetch_min_kline("600000", period="1")


def p_min_em_5m_direct():
    from em_direct import fetch_min_kline

    return fetch_min_kline("600000", period="5")


def p_min_em_5m_2020():
    """重要：向 2020 年推，看 5 分钟到底能回溯多深。"""
    from em_direct import fetch_min_kline

    return fetch_min_kline("600000", period="5", beg="20200101")


def p_min_em_1m_2025():
    from em_direct import fetch_min_kline

    return fetch_min_kline("600000", period="1", beg="20251101")


# ---------------------------------------------------------------- 探针表
# sleep：抓完这个探针后歇多久（东财 push2 用大值，其他源 1.5s）
PROBES: dict[str, dict] = {
    "min_sina_1m": dict(
        cat="分钟K线", src="新浪", api="akshare.stock_zh_a_minute(period='1')",
        params={"symbol": "sh600000", "period": "1", "adjust": ""}, fetch=p_min_sina_1m, sleep=1.5,
        note="接口无日期参数，只能取服务端保留的最近一段",
    ),
    "min_sina_5m": dict(
        cat="分钟K线", src="新浪", api="akshare.stock_zh_a_minute(period='5')",
        params={"symbol": "sh600000", "period": "5", "adjust": ""}, fetch=p_min_sina_5m, sleep=1.5,
        note="同上",
    ),
    "min_em_1m": dict(
        cat="分钟K线", src="东财", api="akshare.stock_zh_a_hist_min_em(period='1')",
        params={"symbol": "600000", "period": "1", "start_date": "2005-01-01", "end_date": "2026-11-17"},
        fetch=p_min_em_1m, sleep=6.0, note="带 start_date，看实际最早返回",
    ),
    "min_em_5m": dict(
        cat="分钟K线", src="东财", api="akshare.stock_zh_a_hist_min_em(period='5')",
        params={"symbol": "600000", "period": "5", "start_date": "2005-01-01", "end_date": "2026-11-17"},
        fetch=p_min_em_5m, sleep=6.0, note="同上",
    ),
    "min_tdx_1m": dict(
        cat="分钟K线", src="通达信(打补丁)", api="mootdx Quotes.bars(frequency=8)",
        params={"symbol": "600000", "frequency": 8, "batch": 800}, fetch=p_min_tdx_1m, sleep=1.5,
        note="跳 SetupCmd3 + 写死服务器，分批向前翻看能回多少根",
    ),
    "min_tdx_5m": dict(
        cat="分钟K线", src="通达信(打补丁)", api="mootdx Quotes.bars(frequency=0)",
        params={"symbol": "600000", "frequency": 0, "batch": 800}, fetch=p_min_tdx_5m, sleep=1.5,
        note="同上",
    ),
    "flow_individual_em": dict(
        cat="个股资金流", src="东财", api="akshare.stock_fund_flow_individual_hist_em",
        params={"stock": "600000", "market": "sh"}, fetch=p_flow_individual_em, sleep=6.0, note="",
    ),
    "flow_individual_em_direct": dict(
        cat="个股资金流", src="东财", api="push2his fflow/daykline (直连)",
        params={"secid": "1.600000", "lmt": 0}, fetch=p_flow_individual_em_direct, sleep=8.0,
        note="同一接口直连——AKShare 封装在本机稳定抛限流错",
    ),
    "min_em_1m_direct": dict(
        cat="分钟K线", src="东财", api="push2his kline klt=1 (直连)",
        params={"secid": "1.600000", "klt": 1}, fetch=p_min_em_1m_direct, sleep=20.0,
        note="默认 beg=0：看单次能回多少根",
    ),
    "min_em_5m_direct": dict(
        cat="分钟K线", src="东财", api="push2his kline klt=5 (直连)",
        params={"secid": "1.600000", "klt": 5}, fetch=p_min_em_5m_direct, sleep=20.0, note="同上",
    ),
    "min_em_5m_2020": dict(
        cat="分钟K线", src="东财", api="push2his kline klt=5 beg=20200101 (直连)",
        params={"secid": "1.600000", "klt": 5, "beg": "20200101"}, fetch=p_min_em_5m_2020, sleep=20.0,
        note="往 2020 年推，测 5 分钟真实深度",
    ),
    "min_em_1m_2025": dict(
        cat="分钟K线", src="东财", api="push2his kline klt=1 beg=20251101 (直连)",
        params={"secid": "1.600000", "klt": 1, "beg": "20251101"}, fetch=p_min_em_1m_2025, sleep=20.0,
        note="一个整月范围，测 1 分钟能否跨日",
    ),
    "board_concept_cons_em": dict(
        cat="概念板块成分", src="东财", api="akshare.stock_board_concept_cons_em",
        params={"symbol": "融资融券"}, fetch=p_board_concept_cons_em, sleep=6.0,
        note="接口只有 symbol，没有日期参数——只能拿当前成分",
    ),
    "board_concept_hist_em": dict(
        cat="概念板块成分", src="东财", api="akshare.stock_board_concept_hist_em",
        params={"symbol": "融资融券", "start_date": "20100101"}, fetch=p_board_concept_hist_em, sleep=6.0,
        note="这是板块指数行情，不是成分历史",
    ),
    "board_industry_cons_em": dict(
        cat="行业板块成分", src="东财", api="akshare.stock_board_industry_cons_em",
        params={"symbol": "小金属"}, fetch=p_board_industry_cons_em, sleep=6.0,
        note="同上，无日期参数",
    ),
    "board_industry_hist_em": dict(
        cat="行业板块成分", src="东财", api="akshare.stock_board_industry_hist_em",
        params={"symbol": "小金属", "start_date": "20100101"}, fetch=p_board_industry_hist_em, sleep=6.0,
        note="板块指数行情",
    ),
    "index_cons_csindex": dict(
        cat="指数成分股", src="中证指数", api="akshare.index_stock_cons_csindex",
        params={"symbol": "000300"}, fetch=p_index_cons_csindex, sleep=1.5, note="无日期参数",
    ),
    "index_cons_weight_csindex": dict(
        cat="指数成分股", src="中证指数", api="akshare.index_stock_cons_weight_csindex",
        params={"symbol": "000300"}, fetch=p_index_cons_weight_csindex, sleep=1.5,
        note="带权重的 xls，看回传的『日期』列是哪天",
    ),
    "index_cons_sina": dict(
        cat="指数成分股", src="新浪", api="akshare.index_stock_cons_sina",
        params={"symbol": "000300"}, fetch=p_index_cons_sina, sleep=1.5, note="无日期参数",
    ),
    "index_component_sw": dict(
        cat="申万行业成分", src="申万(swsresearch)", api="akshare.index_component_sw",
        params={"symbol": "801001"}, fetch=p_index_component_sw, sleep=1.5,
        note="申万一级成分，看是否带日期维度",
    ),
    "etf_spot_em": dict(
        cat="ETF 折溢价/IOPV", src="东财", api="akshare.fund_etf_spot_em",
        params={}, fetch=p_etf_spot_em, sleep=6.0, note="实时快照，含 IOPV 与折价率",
    ),
    "etf_nav_hist_em": dict(
        cat="ETF 折溢价/IOPV", src="东财", api="akshare.fund_exchange_nav_hist_em",
        params={"fund": "510300", "start_date": "20040101"}, fetch=p_etf_nav_hist_em, sleep=6.0,
        note="净值历史；有它 + 收盘价就能事后重算折溢价",
    ),
    "etf_pcf": dict(
        cat="ETF 折溢价/IOPV", src="东财", api="akshare.fund_etf_pcf",
        params={"symbol": "510300"}, fetch=p_etf_pcf, sleep=6.0, note="申赎清单，看是否只有当日",
    ),
    "margin_sse": dict(
        cat="融资融券明细", src="上交所", api="akshare.stock_margin_detail_sse",
        params={"date": ["20100331", "20150105", "20200102"]}, fetch=p_margin_sse, sleep=1.5,
        note="按日接口，逐日可补；测最早哪天有数据",
    ),
    "margin_szse": dict(
        cat="融资融券明细", src="深交所", api="akshare.stock_margin_detail_szse",
        params={"date": ["20110104", "20150105", "20200102"]}, fetch=p_margin_szse, sleep=1.5,
        note="同上",
    ),
    "lhb_em": dict(
        cat="龙虎榜", src="东财", api="akshare.stock_lhb_detail_em",
        params={"range": ["20100104~20100131", "20150105~20150130"]}, fetch=p_lhb_em, sleep=6.0,
        note="按日期区间，逐日可补；测最早能取到哪年",
    ),
    "gdhs_detail_em": dict(
        cat="股东户数", src="东财", api="akshare.stock_zh_a_gdhs_detail_em",
        params={"symbol": "600000"}, fetch=p_gdhs_detail_em, sleep=6.0, note="单股全部历史",
    ),
    "gdhs_by_date": dict(
        cat="股东户数", src="东财", api="akshare.stock_zh_a_gdhs",
        params={"symbol": ["20100331", "20150630"]}, fetch=p_gdhs_by_date, sleep=6.0,
        note="按报告期取全市场",
    ),
    "news_em": dict(
        cat="个股新闻", src="东财", api="akshare.stock_news_em",
        params={"symbol": "600000"}, fetch=p_news_em, sleep=6.0, note="无日期参数",
    ),
    "notice_em": dict(
        cat="公告", src="东财", api="akshare.stock_notice_report",
        params={"symbol": "全部", "date": ["20050104", "20100104", "20150105"]}, fetch=p_notice_em, sleep=6.0,
        note="按日接口",
    ),
    "notice_em_early": dict(
        cat="公告", src="东财", api="akshare.stock_notice_report",
        params={"symbol": "全部", "date": "20000104"}, fetch=p_notice_em_early, sleep=6.0,
        note="往 2000 年再推一步，看东财公告最早到哪",
    ),
    "ann_cninfo_early": dict(
        cat="公告", src="巨潮资讯", api="akshare.stock_zh_a_disclosure_report_cninfo",
        params={"symbol": "600000", "range": "20000101~20001231"}, fetch=p_ann_cninfo_early, sleep=3.0,
        note="往 2000 年再推一步",
    ),
    "ann_cninfo": dict(
        cat="公告", src="巨潮资讯", api="akshare.stock_zh_a_disclosure_report_cninfo",
        params={"symbol": "600000", "range": ["20050101~20051231", "20150101~20150331"]},
        fetch=p_ann_cninfo, sleep=3.0, note="按日期区间",
    ),
    "value_em": dict(
        cat="历史估值(PE/PB/换手)", src="东财", api="akshare.stock_value_em",
        params={"symbol": "600000"}, fetch=p_value_em, sleep=6.0, note="个股估值历史",
    ),
    "valuation_baidu": dict(
        cat="历史估值(PE/PB/换手)", src="百度股市通", api="akshare.stock_zh_valuation_baidu",
        params={"symbol": "600000", "indicator": "市盈率(TTM)", "period": "全部"},
        fetch=p_valuation_baidu, sleep=3.0, note="另一独立源",
    ),
    "spot_tx": dict(
        cat="实时快照 PE/PB/换手", src="腾讯", api="akshare.stock_zh_a_spot_tx",
        params={}, fetch=p_spot_tx, sleep=2.0, note="快照，无日期参数",
    ),
    "sw_first_cons": dict(
        cat="申万行业成分", src="申万(swsresearch)", api="akshare.index_component_sw(一级)",
        params={"level": "一级"}, fetch=p_sw_first_cons, sleep=2.0,
        note="一级板块清单 + 第一条板块的成分",
    ),
    "sw_second_cons": dict(
        cat="申万行业成分", src="申万(swsresearch)", api="akshare.index_component_sw(二级)",
        params={"level": "二级"}, fetch=p_sw_second_cons, sleep=2.0, note="同上",
    ),
    "sw_third_cons": dict(
        cat="申万行业成分", src="申万(swsresearch)", api="akshare.index_third_cons_sw(三级)",
        params={"level": "三级"}, fetch=p_sw_third_cons, sleep=2.0, note="同上",
    ),
    "sw_clf_hist": dict(
        cat="申万行业成分", src="申万(swsresearch)", api="akshare.stock_industry_clf_hist_sw",
        params={}, fetch=p_sw_clf_hist, sleep=2.0,
        note="行业分类变更历史——如果有就能够重建历史成分",
    ),
    "zygc_em": dict(
        cat="个股主营构成", src="东财", api="akshare.stock_zygc_em",
        params={"symbol": "SH600519"}, fetch=p_zygc_em, sleep=6.0,
        note="看返回多少期，最早到哪个报告期",
    ),
}


# ---------------------------------------------------------------- 执行
def run_one(pid: str) -> dict:
    spec = PROBES[pid]
    cap = RawSession()
    df = None
    df_to_save = None
    summary: dict = {}
    status = "ok"
    error = None
    try:
        with cap:
            df = fetch_with_retry(spec["fetch"])
        if isinstance(df, dict):
            parts = []
            for k, v in df.items():
                if isinstance(v, Exception):
                    parts.append(f"{k}: FAIL {type(v).__name__}: {v}")
                elif isinstance(v, pd.DataFrame):
                    s = summarize_df(v)
                    parts.append(
                        f"{k}: rows={s.get('rows')} "
                        f"earliest={s.get('earliest')} latest={s.get('latest')}"
                        + (" (空)" if s.get("empty") else "")
                    )
                else:
                    parts.append(f"{k}: {v!r}")
            summary = {"rows": None, "multi": parts}
            df_to_save = next(
                (v for v in df.values() if isinstance(v, pd.DataFrame)), pd.DataFrame()
            )
        else:
            summary = summarize_df(df)
            df_to_save = df
        recs = cap.save(
            source=raw_source(spec),
            params={"api": spec["api"], **spec["params"]},
            row_count=summary.get("rows"),
            status="ok",
            parser="probe/v0",
            df=df_to_save,
        )
    except Exception as e:  # noqa: BLE001
        status = "fail"
        error = f"{type(e).__name__}: {e}"
        tb = traceback.format_exc()
        cap.requested_at = cap.requested_at or utc_now()
        recs = cap.save(
            source=raw_source(spec),
            params={"api": spec["api"], **spec["params"]},
            row_count=0,
            status="error",
            error=error,
            parser="probe/v0",
            df=pd.DataFrame({"_traceback": [tb]}) if not cap.responses else None,
        )

    return {
        "id": pid,
        "cat": spec["cat"],
        "src": spec["src"],
        "api": spec["api"],
        "params": spec["params"],
        "note": spec["note"],
        "status": status,
        "error": error,
        "summary": summary,
        "raw": [r["path"] for r in recs],
        "raw_meta": [r["meta"] for r in recs],
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--timeout", type=int, default=240, help="单个探针子进程超时秒数")
    ap.add_argument("--skip", default="", help="逗号分隔的探针 id，跳过")
    args = ap.parse_args()

    if args.list:
        for pid, s in PROBES.items():
            print(pid, "|", s["cat"], "|", s["src"], "|", s["api"])
        return 0

    if args.only and "," not in args.only:
        res = run_one(args.only)
        print("RESULT " + json.dumps(res, ensure_ascii=False, default=str))
        return 0 if res["status"] == "ok" else 1

    skip = {s for s in args.skip.split(",") if s}
    targets = [p for p in args.only.split(",") if p] if args.only else list(PROBES)
    missing = [p for p in targets if p not in PROBES]
    if missing:
        print(f"未知探针：{missing}")
        return 2
    results = []
    for i, pid in enumerate(targets, 1):
        if pid in skip:
            print(f"[{i}/{len(targets)}] {pid} 跳过", flush=True)
            continue
        spec = PROBES[pid]
        print(f"[{i}/{len(targets)}] {pid} ({spec['cat']} / {spec['src']}) ...", flush=True)
        t0 = time.time()
        try:
            cp = subprocess.run(
                [sys.executable, __file__, "--only", pid],
                capture_output=True,
                timeout=spec.get("timeout", args.timeout),
                encoding="utf-8",
                errors="replace",
            )
            line = next(
                (ln for ln in (cp.stdout or "").splitlines() if ln.startswith("RESULT ")), None
            )
            if line is None:
                results.append(
                    {
                        "id": pid,
                        "cat": spec["cat"],
                        "src": spec["src"],
                        "api": spec["api"],
                        "params": spec["params"],
                        "note": spec["note"],
                        "status": "fail",
                        "error": f"子进程无 RESULT 输出；exit={cp.returncode}；stderr尾：{(cp.stderr or '')[-400:]}",
                        "summary": {},
                        "raw": [],
                    }
                )
            else:
                results.append(json.loads(line[len("RESULT "):]))
        except subprocess.TimeoutExpired:
            results.append(
                {
                    "id": pid,
                    "cat": spec["cat"],
                    "src": spec["src"],
                    "api": spec["api"],
                    "params": spec["params"],
                    "note": spec["note"],
                    "status": "fail",
                    "error": f"超时 {args.timeout}s 未返回",
                    "summary": {},
                    "raw": [],
                }
            )
        r = results[-1]
        print(
            f"    -> {r['status']}  {r['summary'].get('earliest')} ~ {r['summary'].get('latest')}"
            f"  rows={r['summary'].get('rows')}  {time.time() - t0:.1f}s"
            + (f"  ERR={r['error'][:120]}" if r["status"] != "ok" else ""),
            flush=True,
        )
        time.sleep(spec.get("sleep", 2.0))

    # 写结果
    PROBE_OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (PROBE_OUT / f"probe_{stamp}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    md = ["| 探针 | 数据类 | 源 | 接口 | 最早 | 最新 | 行数 | 状态 | raw 文件 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        s = r["summary"]
        md.append(
            f"| {r['id']} | {r['cat']} | {r['src']} | {r['api']} | {s.get('earliest','')} | "
            f"{s.get('latest','')} | {s.get('rows','')} | {r['status']} | "
            f"{(r['raw'][0].split('raw/')[-1] if r['raw'] else '')} |"
        )
    (PROBE_OUT / f"probe_{stamp}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + "\n".join(md))
    print(f"\n结果已写 {PROBE_OUT / f'probe_{stamp}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
