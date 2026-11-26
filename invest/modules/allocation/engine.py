"""跨资产配置实时引擎：基于本地标准日线计算 11 年实证通过的五大跨资产与核卫配置方案今日目标权重。"""
from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from invest.app.kit import cached
from invest.platform.runtime import paths

MASTER_STATS_PATH = Path(r"N:\投资系统\scratch\research_11y\out\master_synthesis.json")
CA2_STATS_PATH = Path(r"N:\投资系统\scratch\research_11y\out\cross_asset_v2_results.json")
R2_STATS_PATH = Path(r"N:\投资系统\scratch\research_11y\out\round2_results.json")

GLOBAL_ETFS = [
    ("510880", "红利ETF", "A股红利", "CN_EQ"),
    ("510300", "沪深300ETF", "A股大盘", "CN_EQ"),
    ("159920", "恒生ETF", "港股大盘", "CN_EQ"),
    ("513100", "纳指ETF", "美国科技", "GL_EQ"),
    ("513500", "标普500ETF", "美国大盘", "GL_EQ"),
    ("513030", "德国DAX ETF", "欧洲核心", "GL_EQ"),
    ("513520", "日经225 ETF", "日本核心", "GL_EQ"),
    ("518880", "黄金ETF", "黄金避险", "GOLD"),
    ("159985", "豆粕ETF", "农产品", "COMM"),
    ("159980", "有色ETF", "工业金属", "COMM"),
    ("159981", "能源化工ETF", "能源化工", "COMM"),
    ("511010", "五年国债ETF", "利率债", "BOND"),
    ("511260", "十年国债ETF", "长久期债", "BOND"),
    ("511220", "城投债ETF", "信用债", "BOND"),
    ("511380", "可转债ETF", "股债混合", "CB"),
    ("511880", "银华日利ETF", "现金锚", "CASH"),
]

SCHEMES = {
    "core_balanced": {
        "name": "核卫平衡配置（45% 选股铁五核 + 20% 黄金 + 15% 美股 + 20% 国债）",
        "short": "核卫平衡",
        "style": "核心推荐 · 攻守兼备",
        "desc": "以 11 年全周期验证通过的 A 股基本面铁五核选股引擎作为进攻核心，配比黄金、纳指标普与国债形成四维正交保护，每月再平衡一次，零复杂择时。",
        "metrics_11y": {"cagr": 0.1000, "sharpe": 0.96, "calmar": 0.99, "max_dd": -0.1006, "win_years": "10/12",
                        "roll_3y": 1.000, "is_cagr": 0.0901, "oos_cagr": 0.1094, "oos_dd": -0.094},
    },
    "quadrant_permanent": {
        "name": "纯 ETF 四象限永久组合（25% 红利 + 25% 黄金 + 25% 美股 + 25% 国债）",
        "short": "四象限永久组合",
        "style": "极简零参数 · 免挑个股",
        "desc": "完全使用场内高流动性 ETF，无需个股研究，覆盖繁荣、滞胀、通缩与汇率四象限，月度等权再平衡吃尽资产间再平衡红利。",
        "metrics_11y": {"cagr": 0.0935, "sharpe": 0.87, "calmar": 0.86, "max_dd": -0.1084, "win_years": "9/12",
                        "roll_3y": 1.000, "is_cagr": 0.0849, "oos_cagr": 0.1014, "oos_dd": -0.091},
    },
    "global_rp_trend": {
        "name": "全球 16 资产风险平价 + 温和趋势防崩",
        "short": "全球16资产风险平价",
        "style": "极致平滑 · 11/12年正收益",
        "desc": "覆盖 A 股、港股、美欧日权益、黄金、豆粕有色能化商品、国债信用债与可转债六大簇，先按大类逆波风险平价（债上限 35%），跌破 120 日均线权益温和减仓至 55% 转配债金。",
        "metrics_11y": {"cagr": 0.0740, "sharpe": 1.02, "calmar": 0.74, "max_dd": -0.1006, "win_years": "11/12",
                        "roll_3y": 1.000, "is_cagr": 0.0832, "oos_cagr": 0.0650, "oos_dd": -0.081},
    },
    "core_defensive_rp": {
        "name": "核卫稳健风险平价（铁五核 + 黄金 + 国债 + 美欧逆波配权）",
        "short": "核卫稳健风险平价",
        "style": "极低回撤 · OOS回撤仅5.4%",
        "desc": "将 A 股铁五核选股引擎与黄金、国债、纳指、德国 DAX 按 60 日波动率倒数动态平衡风险预算，单类上限 40%，适合低回撤稳健资金。",
        "metrics_11y": {"cagr": 0.0730, "sharpe": 0.98, "calmar": 0.67, "max_dd": -0.1097, "win_years": "10/12",
                        "roll_3y": 1.000, "is_cagr": 0.0651, "oos_cagr": 0.0807, "oos_dd": -0.054},
    },
    "core_aggressive": {
        "name": "核卫进取配置（55% 选股铁五核 + 20% 黄金 + 15% 美股 + 10% 国债）",
        "short": "核卫进取",
        "style": "高弹性 · 11年年化10.64%",
        "desc": "提高 A 股基本面铁五核选股核心权重至 55%，同时保留 45% 黄金、美股与国债作为跨周期安全垫。",
        "metrics_11y": {"cagr": 0.1064, "sharpe": 0.91, "calmar": 0.83, "max_dd": -0.1289, "win_years": "10/12",
                        "roll_3y": 1.000, "is_cagr": 0.0944, "oos_cagr": 0.1179, "oos_dd": -0.105},
    },
}


def _load_recent_etfs() -> dict:
    """从本地标准库读取 16 只跨资产 ETF 最近 160 个交易日走势，实时算收盘价、60 日波动与 120 日趋势状态。"""
    sec = pd.read_parquet(paths.STD_ROOT / "securities" / "securities.parquet")
    sec = sec.sort_values("valid_from").drop_duplicates("security_id", keep="last")
    codes = [c for c, _, _, _ in GLOBAL_ETFS]
    sub = sec[sec["code"].isin(codes) & sec["instrument_type"].eq("ETF")].set_index("code").reindex(codes)
    sid_to_code = dict(zip(sub["security_id"], sub.index))

    files = sorted(str(p) for p in (paths.STD_ROOT / "daily_bars").glob("year=*/*.parquet"))[-2:]
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            """SELECT security_id, trading_date, close, amount
               FROM read_parquet(?)
               WHERE security_id IN (SELECT UNNEST(?))
               ORDER BY trading_date""",
            [files, list(sid_to_code.keys())],
        ).df()

    df["code"] = df["security_id"].map(sid_to_code)
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    piv = df.pivot_table(index="trading_date", columns="code", values="close", aggfunc="last").sort_index().ffill()
    latest_day = str(piv.index[-1].date()) if len(piv) else ""

    snap = {}
    for code, name, role, grp in GLOBAL_ETFS:
        if code not in piv.columns:
            continue
        s = piv[code].dropna()
        if len(s) < 20:
            continue
        close = float(s.iloc[-1])
        ret20 = float(s.iloc[-1] / s.iloc[-21] - 1.0) if len(s) > 20 else 0.0
        ret60 = float(s.iloc[-1] / s.iloc[-61] - 1.0) if len(s) > 60 else 0.0
        vol60 = float(s.pct_change().tail(60).std())
        ann_vol = vol60 * np.sqrt(252)
        ma120 = float(s.tail(120).mean()) if len(s) >= 120 else float(s.mean())
        above_ma120 = close >= ma120
        snap[code] = {
            "code": code, "name": name, "role": role, "group": grp,
            "close": close, "ret20": ret20, "ret60": ret60,
            "vol60": vol60, "ann_vol": ann_vol, "ma120": ma120,
            "above_ma120": above_ma120,
        }
    return {"as_of": latest_day, "etfs": snap}


def compute_live_allocation(scheme_id: str, capital: float = 1_000_000.0) -> dict:
    """计算指定方案今日各资产实时目标权重与参考买入金额/手数。"""
    if scheme_id not in SCHEMES:
        scheme_id = "core_balanced"
    market = cached("alloc-etf-snap", 300, _load_recent_etfs)
    etfs = market["etfs"]
    rows = []

    def add_etf(code: str, weight: float, note: str = ""):
        info = etfs.get(code)
        if not info or weight <= 0:
            return
        amt = capital * weight
        shares = int((amt / info["close"]) // 100) * 100 if info["close"] > 0 else 0
        rows.append({
            "code": code, "name": info["name"], "role": info["role"], "group": info["group"],
            "weight": weight, "amount": amt, "close": info["close"], "shares": shares,
            "ann_vol": info["ann_vol"], "ret60": info["ret60"],
            "trend": "站上120日线" if info["above_ma120"] else "低于120日线",
            "note": note, "is_stock_sleeve": False,
        })

    def add_stock_sleeve(weight: float, note: str):
        rows.append({
            "code": "铁五核选股", "name": "A股基本面铁五核引擎", "role": "进攻核心", "group": "STOCK_ALPHA",
            "weight": weight, "amount": capital * weight, "close": None, "shares": None,
            "ann_vol": 0.145, "ret60": None, "trend": "前往实证选股页扫描",
            "note": note, "is_stock_sleeve": True,
        })

    if scheme_id == "core_balanced":
        add_stock_sleeve(0.45, "中大盘低波(25%)+低换手现金流红利(25%)+持续红利(15%)+毛利质量低应计(20%)+F分价值(15%)")
        add_etf("518880", 0.20, "滞胀与信用避险锚")
        add_etf("513100", 0.10, "全球科技出海")
        add_etf("513500", 0.05, "美国大盘出海")
        add_etf("511260" if "511260" in etfs else "511010", 0.10, "长久期国债防守")
        add_etf("511010", 0.10, "中久期国债防守")
    elif scheme_id == "quadrant_permanent":
        add_etf("510880", 0.25, "A股高息价值象限")
        add_etf("518880", 0.25, "黄金避险象限")
        add_etf("513100", 0.125, "美国科技象限")
        add_etf("513500", 0.125, "美国大盘象限")
        add_etf("511010", 0.25, "国债利率防守象限")
    elif scheme_id == "core_aggressive":
        add_stock_sleeve(0.55, "A股基本面铁五核选股引擎")
        add_etf("518880", 0.20, "黄金避险锚")
        add_etf("513100", 0.10, "美国科技出海")
        add_etf("513500", 0.05, "美国大盘出海")
        add_etf("511010", 0.10, "国债安全垫")
    elif scheme_id == "core_defensive_rp":
        # 实时逆波风险平价（铁五核估算年化波动 14.5% 对应日波 0.0091）
        items = [
            ("STOCK", 0.0091),
            ("518880", max(etfs["518880"]["vol60"], 0.0018)),
            ("511010", max(etfs["511010"]["vol60"], 0.0018)),
            ("513100", max(etfs["513100"]["vol60"], 0.0018)),
            ("513030", max(etfs["513030"]["vol60"], 0.0018)),
        ]
        inv = np.array([1.0 / v for _, v in items])
        w = inv / inv.sum()
        w = np.minimum(w, 0.40)
        w = w / w.sum()
        add_stock_sleeve(float(w[0]), "按60日波动倒数动态核定风险预算")
        add_etf("518880", float(w[1]), "逆波风险平价")
        add_etf("511010", float(w[2]), "逆波风险平价（上限40%）")
        add_etf("513100", float(w[3]), "逆波风险平价")
        add_etf("513030", float(w[4]), "逆波风险平价")
    elif scheme_id == "global_rp_trend":
        grp_order = ("CN_EQ", "GL_EQ", "GOLD", "COMM", "BOND", "CB")
        grp_vols, grp_members = {}, {}
        for grp in grp_order:
            members = [c for c, info in etfs.items() if info["group"] == grp]
            if not members:
                continue
            inv = np.array([1.0 / max(etfs[c]["vol60"], 0.0018) for c in members])
            inv = inv / inv.sum()
            grp_vols[grp] = max(float(sum(w_i * etfs[c]["vol60"] for c, w_i in zip(members, inv))), 0.0022)
            grp_members[grp] = list(zip(members, inv))
        g_inv = {g: 1.0 / v for g, v in grp_vols.items()}
        s_inv = sum(g_inv.values())
        g_w = {g: v / s_inv for g, v in g_inv.items()}
        if g_w.get("BOND", 0.0) > 0.35:
            ex = g_w["BOND"] - 0.35
            g_w["BOND"] = 0.35
            rest = [g for g in g_w if g != "BOND"]
            s_r = sum(g_w[g] for g in rest)
            for g in rest:
                g_w[g] += ex * (g_w[g] / s_r)
        raw_w = {}
        safe_extra = 0.0
        for g, gw in g_w.items():
            for c, w_i in grp_members[g]:
                bw = gw * float(w_i)
                if g in ("BOND", "GOLD"):
                    raw_w[c] = raw_w.get(c, 0.0) + bw
                else:
                    mult = 1.0 if etfs[c]["above_ma120"] else 0.55
                    raw_w[c] = raw_w.get(c, 0.0) + bw * mult
                    safe_extra += bw * (1.0 - mult)
        bonds = [c for c, _ in grp_members.get("BOND", [])]
        golds = [c for c, _ in grp_members.get("GOLD", [])]
        for c in bonds:
            raw_w[c] = raw_w.get(c, 0.0) + safe_extra * 0.70 / len(bonds)
        for c in golds:
            raw_w[c] = raw_w.get(c, 0.0) + safe_extra * 0.30 / len(golds)
        tot = sum(raw_w.values()) or 1.0
        for c, wt in sorted(raw_w.items(), key=lambda kv: -kv[1]):
            tag = "趋势正常" if etfs[c]["above_ma120"] else "破120日线温和减仓"
            if etfs[c]["group"] in ("BOND", "GOLD"):
                tag = "避险与再平衡底座"
            add_etf(c, wt / tot, tag)

    rows.sort(key=lambda r: -r["weight"])
    return {
        "scheme_id": scheme_id,
        "scheme": SCHEMES[scheme_id],
        "as_of": market["as_of"],
        "capital": capital,
        "rows": rows,
        "all_schemes": SCHEMES,
        "etf_count": len(etfs),
    }
