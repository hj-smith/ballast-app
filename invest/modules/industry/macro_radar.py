"""宏观利率、跨资产强弱热力、全市场宽度与 31 申万一级行业全景计算引擎。

全部数据来自本机 std 数据与申万一级行业映射，零造假、零 NaN：
- 利率曲线：`std/treasury_yield`（中债全期限国债收益率曲线 3M–30Y + 东财 2Y）
- 国内期货：`std/other_assets/futures_main.parquet`（21 个主力连续合约）
- 全球跨资产 ETF：`std/daily_bars` 中的 16 只跨资产代表 ETF
- A 股全市场与 31 申万行业：`std/daily_bars` + `std/financials` + `std/corporate_actions` + `sw_industry_map.csv`

缓存策略：进程内存（kit.cached）+ 当日磁盘 JSON 缓存（`数据/calc/industry_macro_cache/`），
首次冷算约 1.5–2.5 秒，当日后续请求与服务重启均在毫秒级响应。
"""
from __future__ import annotations

import json
import math
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from invest.app import kit
from invest.platform.runtime import paths

BJ = timezone(timedelta(hours=8))
CACHE_DIR = paths.CALC_ROOT / "industry_macro_cache"
CACHE_VER = "v3"
SW_MAP_PATH = Path(__file__).resolve().parents[1] / "screening" / "sw_industry_map.csv"
FUTURES_PATH = paths.STD_ROOT / "other_assets" / "futures_main.parquet"

CURVE_TENORS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "30Y"]

# 国内 21 期货主连分组（严格按宏观跨资产分析口径）
FUTURES_GROUP_MAP = {
    "AU0": ("贵金属", "黄金"),
    "AG0": ("贵金属", "白银"),
    "CU0": ("工业金属", "铜·经济博士"),
    "AL0": ("工业金属", "电解铝"),
    "ZN0": ("工业金属", "精炼锌"),
    "RB0": ("工业金属", "螺纹钢·基建"),
    "I0": ("工业金属", "铁矿石·黑色"),
    "JM0": ("工业金属", "焦煤·黑色"),
    "SC0": ("能化", "原油"),
    "FU0": ("能化", "燃油"),
    "TA0": ("能化", "PTA·化纤"),
    "MA0": ("能化", "甲醇"),
    "RU0": ("能化", "天然橡胶"),
    "M0": ("农产品", "豆粕·蛋白"),
    "Y0": ("农产品", "豆油·油脂"),
    "C0": ("农产品", "玉米·粮食"),
    "SR0": ("农产品", "白糖·软商品"),
    "T0": ("国债股指", "十年国债期货"),
    "TF0": ("国债股指", "五年国债期货"),
    "IF0": ("国债股指", "沪深300股指"),
    "IC0": ("国债股指", "中证500股指"),
}

# 16 只全球/场内跨资产代表 ETF（按实际资产属性精准分组）
GLOBAL_ETFS = [
    ("513100", "纳指ETF", "美国科技", "海外股指/QDII"),
    ("513500", "标普500ETF", "美国大盘", "海外股指/QDII"),
    ("513030", "德国DAX ETF", "欧洲核心", "海外股指/QDII"),
    ("513520", "日经225 ETF", "日本核心", "海外股指/QDII"),
    ("159920", "恒生ETF", "港股大盘", "海外股指/QDII"),
    ("510300", "沪深300ETF", "A股核心", "A股与红利"),
    ("510880", "红利ETF", "A股红利", "A股与红利"),
    ("511260", "十年国债ETF", "长久期利率债", "国内债券与货币"),
    ("511010", "五年国债ETF", "中久期利率债", "国内债券与货币"),
    ("511220", "城投债ETF", "信用债", "国内债券与货币"),
    ("511380", "可转债ETF", "股债混合", "国内债券与货币"),
    ("511880", "银华日利ETF", "货币现金锚", "国内债券与货币"),
    ("518880", "黄金ETF", "黄金避险", "商品ETF"),
    ("159980", "有色ETF", "有色商品", "商品ETF"),
    ("159981", "能源化工ETF", "能化商品", "商品ETF"),
    ("159985", "豆粕ETF", "农产品商品", "商品ETF"),
]

ASSET_GROUP_ORDER = [
    "贵金属", "工业金属", "能化", "农产品", "国债股指",
    "海外股指/QDII", "A股与红利", "国内债券与货币", "商品ETF",
]

# 31 个申万一级行业风格归属
SW_STYLE_MAP = {
    "电子": "科技成长",
    "计算机": "科技成长",
    "通信": "科技成长",
    "传媒": "科技成长",
    "电力设备": "高端制造",
    "机械设备": "高端制造",
    "汽车": "高端制造",
    "国防军工": "高端制造",
    "医药生物": "医药消费",
    "食品饮料": "医药消费",
    "家用电器": "医药消费",
    "农林牧渔": "医药消费",
    "商贸零售": "医药消费",
    "社会服务": "医药消费",
    "美容护理": "医药消费",
    "纺织服饰": "医药消费",
    "轻工制造": "医药消费",
    "有色金属": "周期资源",
    "煤炭": "周期资源",
    "石油石化": "周期资源",
    "基础化工": "周期资源",
    "钢铁": "周期资源",
    "建筑材料": "周期资源",
    "建筑装饰": "周期资源",
    "银行": "金融地产",
    "非银金融": "金融地产",
    "房地产": "金融地产",
    "公用事业": "公用红利",
    "交通运输": "公用红利",
    "环保": "公用红利",
    "综合": "周期资源",
}

SW_STYLE_ORDER = ["科技成长", "高端制造", "周期资源", "医药消费", "金融地产", "公用红利"]


def clean_json_data(obj):
    """递归清洗 NaN/Inf/numpy/date 类型，保证 JSON 严格合法无 NaN。"""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, dict):
        return {str(k): clean_json_data(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json_data(v) for v in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def _parquets(table: str, start_year: int | None = None, end_year: int | None = None) -> list[str]:
    files = sorted((paths.STD_ROOT / table).glob("year=*/*.parquet"))
    out = []
    for p in files:
        yr = int(p.parent.name.split("=")[1])
        if start_year is not None and yr < start_year:
            continue
        if end_year is not None and yr > end_year:
            continue
        out.append(str(p))
    return out


def _latest_stamp() -> str:
    """获取本地行情、利率与沪深300指数的最新数据日期戳（用作当日缓存键）。"""
    def probe() -> str:
        bar_files = _parquets("daily_bars")
        bar_day = str(pd.read_parquet(bar_files[-1], columns=["trading_date"])["trading_date"].max())
        rate_files = _parquets("treasury_yield")
        rate_day = str(pd.read_parquet(rate_files[-1], columns=["trading_date"])["trading_date"].max())
        idx_files = _parquets("index_daily")
        idx_df = pd.read_parquet(idx_files[-1], columns=["code", "trading_date"])
        idx_300 = idx_df[idx_df["code"] == "000300"]
        idx_day = str(idx_300["trading_date"].max()) if not idx_300.empty else bar_day
        return f"{bar_day[:10]}_{rate_day[:10]}_{idx_day[:10]}"
    return kit.cached("macro_radar:stamp", 180, probe)


def _disk_cached(name: str, builder):
    """内存 + 磁盘当日双层缓存：内存 600 秒，磁盘按最新交易日自动失效。"""
    stamp = _latest_stamp()
    mem_key = f"macro_radar:{CACHE_VER}:{name}:{stamp}"

    def load_or_build():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = CACHE_DIR / f"{name}_{CACHE_VER}_{stamp}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        data = clean_json_data(builder())
        cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data

    return kit.cached(mem_key, 600, load_or_build)


# =====================================================================
# 1. 中债国债收益率曲线与期限利差
# =====================================================================
def _build_rates() -> dict:
    files = _parquets("treasury_yield", start_year=2015)
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            """SELECT trading_date, source, tenor, value::DOUBLE AS value
               FROM read_parquet(?)
               WHERE source IN ('chinabond', 'eastmoney') AND value IS NOT NULL""",
            [files],
        ).df()

    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    cb = df[df["source"] == "chinabond"].pivot_table(
        index="trading_date", columns="tenor", values="value", aggfunc="last"
    ).sort_index()
    em = df[df["source"] == "eastmoney"].pivot_table(
        index="trading_date", columns="tenor", values="value", aggfunc="last"
    ).sort_index()

    # 合成完整期限矩阵：中债为主，2Y 优先用东财实测、最新缺口用中债 1Y 与 3Y 线性插值
    mat = cb.reindex(columns=[t for t in CURVE_TENORS if t != "2Y"]).copy()
    y2_em = em["2Y"].reindex(mat.index) if "2Y" in em.columns else pd.Series(np.nan, index=mat.index)
    y2_interp = 0.5 * (mat["1Y"] + mat["3Y"])
    mat["2Y"] = y2_em.combine_first(y2_interp)
    mat = mat.reindex(columns=CURVE_TENORS).dropna(subset=["10Y", "1Y", "2Y"])

    latest_ts = mat.index[-1]
    latest_row = mat.iloc[-1]
    y2_is_direct = pd.notna(y2_em.loc[latest_ts])
    y2_basis = "东财2Y实测" if y2_is_direct else "中债1Y/3Y线性插值"

    y10_series = mat["10Y"].dropna()
    spread_series = (mat["10Y"] - mat["2Y"]).dropna()
    spread_10_1 = float((latest_row["10Y"] - latest_row["1Y"]) * 10000.0)

    y10_now = float(latest_row["10Y"])
    y2_now = float(latest_row["2Y"])
    y30_now = float(latest_row["30Y"]) if pd.notna(latest_row["30Y"]) else None
    y1_now = float(latest_row["1Y"])
    spread_now = float(y10_now - y2_now)
    spread_bp = spread_now * 10000.0

    y10_rank = float((y10_series <= y10_now).mean())
    spread_rank = float((spread_series <= spread_now).mean())

    def _ago_row(days_back: int):
        target = latest_ts - pd.Timedelta(days=days_back)
        sub = mat[mat.index <= target]
        return (sub.index[-1], sub.iloc[-1]) if len(sub) else (mat.index[0], mat.iloc[0])

    ts_1y, row_1y = _ago_row(365)
    ts_3y, row_3y = _ago_row(365 * 3)

    y10_20d_bp = float((y10_now - float(mat["10Y"].iloc[-21])) * 10000.0) if len(mat) > 20 else 0.0
    y10_60d_bp = float((y10_now - float(mat["10Y"].iloc[-61])) * 10000.0) if len(mat) > 60 else 0.0
    y10_1y_bp = float((y10_now - float(row_1y["10Y"])) * 10000.0)
    spread_60d_bp = float((spread_now - float(spread_series.iloc[-61])) * 10000.0) if len(spread_series) > 60 else 0.0

    # 期限结构周期位置判读
    if spread_bp < 0:
        cycle_label = "倒挂警戒 · 紧缩末期"
        cycle_desc = "长短端利率倒挂，政策利率显著偏紧或衰退定价深化"
    elif y10_60d_bp <= 0 and spread_60d_bp >= 0:
        cycle_label = "牛陡 · 宽松托底"
        cycle_desc = "短端下行快于长端，宽货币托底与信用修复蓄势期"
    elif y10_60d_bp > 0 and spread_60d_bp >= 0:
        cycle_label = "熊陡 · 复苏再通胀"
        cycle_desc = "长端上行快于短端，名义增长与通胀预期边际抬升"
    elif y10_60d_bp <= 0 and spread_60d_bp < 0:
        cycle_label = "牛平 · 避险久期占优"
        cycle_desc = "长端下行快于短端，偏弱增长定价下长久期利率债占优"
    else:
        cycle_label = "熊平 · 紧缩防过热"
        cycle_desc = "短端上行快于长端，流动性边际收紧、防御优先"

    def _curve_pts(row: pd.Series) -> list[float | None]:
        return [round(float(row[t]) * 100.0, 4) if pd.notna(row[t]) else None for t in CURVE_TENORS]

    # 月度历史（用于切换查看 10Y/2Y 与期限利差历史走势）
    monthly = mat[["10Y", "2Y", "30Y"]].resample("ME").last().dropna(subset=["10Y", "2Y"])
    history_monthly = [
        {
            "date": ts.strftime("%Y-%m"),
            "y10": round(float(r["10Y"]) * 100.0, 3),
            "y2": round(float(r["2Y"]) * 100.0, 3),
            "y30": round(float(r["30Y"]) * 100.0, 3) if pd.notna(r["30Y"]) else None,
            "spread_bp": round(float((r["10Y"] - r["2Y"]) * 10000.0), 1),
        }
        for ts, r in monthly.iterrows()
    ]

    return {
        "as_of": str(latest_ts.date()),
        "y10": y10_now,
        "y10_pct": round(y10_now * 100.0, 3),
        "y10_rank": y10_rank,
        "y10_chg_20d_bp": round(y10_20d_bp, 1),
        "y10_chg_60d_bp": round(y10_60d_bp, 1),
        "y10_chg_1y_bp": round(y10_1y_bp, 1),
        "y30_pct": round(y30_now * 100.0, 3) if y30_now is not None else None,
        "y1_pct": round(y1_now * 100.0, 3),
        "y2_pct": round(y2_now * 100.0, 3),
        "y2_basis": y2_basis,
        "spread_10_2_bp": round(spread_bp, 1),
        "spread_10_1_bp": round(spread_10_1, 1),
        "spread_rank": spread_rank,
        "spread_chg_60d_bp": round(spread_60d_bp, 1),
        "cycle_label": cycle_label,
        "cycle_desc": cycle_desc,
        "tenors": CURVE_TENORS,
        "curves": {
            "current": {"date": str(latest_ts.date()), "values": _curve_pts(latest_row)},
            "ago_1y": {"date": str(ts_1y.date()), "values": _curve_pts(row_1y)},
            "ago_3y": {"date": str(ts_3y.date()), "values": _curve_pts(row_3y)},
        },
        "history_monthly": history_monthly,
    }


# =====================================================================
# 2. 国内 21 期货主连 + 全球 16 大类资产多周期强弱热力表
# =====================================================================
def _asset_metrics(close: pd.Series) -> dict:
    s = close.dropna()
    last = float(s.iloc[-1])

    def ret(n: int) -> float | None:
        if len(s) <= n:
            return None
        prev = float(s.iloc[-1 - n])
        return float(last / prev - 1.0) if prev > 0 else None

    vol20 = float(s.pct_change().tail(20).std() * math.sqrt(252.0)) if len(s) >= 21 else None
    ma20 = float(s.tail(20).mean()) if len(s) >= 20 else last
    ma20_pos = float(last / ma20 - 1.0) if ma20 > 0 else None
    return {
        "close": round(last, 4),
        "r5": ret(5),
        "r20": ret(20),
        "r60": ret(60),
        "r1y": ret(250) if len(s) > 250 else ret(len(s) - 1),
        "vol20": vol20,
        "ma20_pos": ma20_pos,
    }


def _build_cross_assets() -> dict:
    rows: list[dict] = []

    # A. 21 国内期货主连
    fm = pd.read_parquet(FUTURES_PATH, columns=["symbol", "name", "category", "trading_date", "close"])
    fm["trading_date"] = pd.to_datetime(fm["trading_date"]).dt.normalize()
    fm = fm.sort_values(["symbol", "trading_date"])
    futures_as_of = str(fm["trading_date"].max().date())

    for sym, (grp, role) in FUTURES_GROUP_MAP.items():
        part = fm[fm["symbol"] == sym]
        if part.empty:
            continue
        m = _asset_metrics(part["close"])
        rows.append({
            "symbol": sym,
            "name": str(part["name"].iloc[-1]),
            "group": grp,
            "sub_role": role,
            "asset_type": "期货主连",
            "as_of": str(part["trading_date"].iloc[-1].date()),
            "href": None,
            **m,
        })

    # B. 16 全球跨资产 ETF（取近 2 年复权/原始日线）
    sec = pd.read_parquet(paths.STD_ROOT / "securities" / "securities.parquet")
    sec = sec[sec["valid_to"].isna()].sort_values("valid_from").drop_duplicates("security_id", keep="last")
    etf_codes = [c for c, _, _, _ in GLOBAL_ETFS]
    sub_sec = sec[sec["code"].isin(etf_codes) & (sec["instrument_type"] == "ETF")].drop_duplicates("code", keep="last")
    sid_to_code = dict(zip(sub_sec["security_id"], sub_sec["code"]))

    bar_files = _parquets("daily_bars")[-2:]
    with closing(duckdb.connect(config={"threads": 4})) as db:
        etf_df = db.execute(
            """SELECT security_id, trading_date, close::DOUBLE AS close
               FROM read_parquet(?)
               WHERE security_id IN (SELECT UNNEST(?)) AND close > 0
               ORDER BY trading_date""",
            [bar_files, list(sid_to_code.keys())],
        ).df()

    etf_df["code"] = etf_df["security_id"].map(sid_to_code)
    etf_df["trading_date"] = pd.to_datetime(etf_df["trading_date"]).dt.normalize()
    etf_as_of = str(etf_df["trading_date"].max().date()) if len(etf_df) else futures_as_of

    # 对 16 只 ETF 施加现金分红/拆分除权复权（保持 1 年涨幅准确）
    ca = pd.read_parquet(paths.STD_ROOT / "corporate_actions" / "corporate_actions.parquet")
    ca_etf = ca[ca["security_id"].isin(sid_to_code.keys()) & ca["ex_date"].notna()].copy()
    ca_etf["ex_date"] = pd.to_datetime(ca_etf["ex_date"]).dt.normalize()
    ca_etf["code"] = ca_etf["security_id"].map(sid_to_code)
    start_etf_dt = etf_df["trading_date"].min()
    ca_etf = ca_etf[ca_etf["ex_date"] >= start_etf_dt]

    for code, name, role, grp in GLOBAL_ETFS:
        part = etf_df[etf_df["code"] == code].drop_duplicates("trading_date", keep="last").sort_values("trading_date")
        if len(part) < 20:
            continue
        closes = part["close"].to_numpy(dtype=np.float64)
        dts = pd.DatetimeIndex(part["trading_date"])
        # 复权计算：分红/拆分累乘
        ev = ca_etf[ca_etf["code"] == code]
        if not ev.empty:
            jumps = np.ones(len(closes), dtype=np.float64)
            for ex_dt, grp_ev in ev.groupby("ex_date"):
                pos = int(dts.searchsorted(ex_dt))
                if 0 < pos < len(closes):
                    pre = closes[pos - 1]
                    cash = float(grp_ev.loc[grp_ev["action_type"] == "CASH_DIVIDEND", "cash_per_share"].fillna(0).sum())
                    sh = float(grp_ev.loc[grp_ev["action_type"].isin(["BONUS_SHARE", "TRANSFER_SHARE"]), "ratio_per_share"].fillna(0).sum())
                    ref = (pre - cash) / (1.0 + sh)
                    if pre > 0 and ref > 0:
                        jumps[pos] *= pre / ref
            adj_closes = closes * np.cumprod(jumps)
            adj_series = pd.Series(adj_closes, index=dts)
        else:
            adj_series = pd.Series(closes, index=dts)

        m = _asset_metrics(adj_series)
        # 最新价展示真实收盘价，涨跌幅与波动率按复权序列
        m["close"] = round(float(closes[-1]), 4)
        rows.append({
            "symbol": code,
            "name": name,
            "group": grp,
            "sub_role": role,
            "asset_type": "跨资产ETF",
            "as_of": str(dts[-1].date()),
            "href": f"/stock/{code}",
            **m,
        })

    # 按分组顺序 + 组内 20D 涨跌幅降序
    group_rank = {g: i for i, g in enumerate(ASSET_GROUP_ORDER)}
    rows.sort(key=lambda r: (group_rank.get(r["group"], 99), -(r["r20"] if r["r20"] is not None else -9.0)))

    group_summary = []
    for g in ASSET_GROUP_ORDER:
        sub = [r for r in rows if r["group"] == g]
        if not sub:
            continue
        r20s = [r["r20"] for r in sub if r["r20"] is not None]
        r60s = [r["r60"] for r in sub if r["r60"] is not None]
        best = max(sub, key=lambda r: r["r20"] if r["r20"] is not None else -9.0)
        group_summary.append({
            "group": g,
            "count": len(sub),
            "avg_r20": float(np.mean(r20s)) if r20s else None,
            "avg_r60": float(np.mean(r60s)) if r60s else None,
            "leader_name": best["name"],
            "leader_r20": best["r20"],
        })

    return {
        "as_of": max(futures_as_of, etf_as_of),
        "futures_count": sum(1 for r in rows if r["asset_type"] == "期货主连"),
        "etf_count": sum(1 for r in rows if r["asset_type"] == "跨资产ETF"),
        "groups": ASSET_GROUP_ORDER,
        "group_summary": group_summary,
        "items": rows,
    }


# =====================================================================
# 3. 全市场 A 股面板（共用底座：市场宽度 + 31 申万一级行业矩阵 + 个股实时估值）
# =====================================================================
def _compute_full_market_bundle() -> dict:
    """一次 DuckDB + NumPy 向量化扫描，同时算出：
    1) 全市场宽度（MA20 / MA60 比例与近 30 日走势）
    2) 31 个申万一级行业全景矩阵（含 5D/20D/60D/1Y 涨跌、拥挤度分位、PE/PB/ROE/股息率、MA20 宽度、龙头股）
    3) 全市场个股最新估值与 60D 涨跌字典（供产业链图谱直接查询，免二次扫描）
    """
    std = paths.STD_ROOT
    cal = pd.DatetimeIndex(pd.read_parquet(std / "calendar/exchange=CN")["trading_date"]).sort_values()
    bar_files = _parquets("daily_bars")[-2:]
    end_raw = pd.read_parquet(bar_files[-1], columns=["trading_date"])["trading_date"].max()
    end = pd.Timestamp(end_raw).normalize()
    days = cal[cal <= end][-260:]
    start = days[0]

    # 证券主数据（活跃 A 股）
    sec = pd.read_parquet(std / "securities/securities.parquet")
    sec = sec[sec["valid_to"].isna() & (sec["instrument_type"] == "STOCK")].sort_values("valid_from")
    sec = sec[~sec["delisting_period"].fillna(False).astype(bool)]
    sec = sec.drop_duplicates("security_id", keep="last")
    ids = pd.Index(sorted(sec["security_id"].unique()), name="security_id")
    meta = sec.set_index("security_id").reindex(ids)

    # 申万一级行业映射
    sw_df = pd.read_csv(SW_MAP_PATH, dtype=str)
    sw_map = dict(zip(sw_df["证券代码"].str.strip(), sw_df["industry"].str.strip()))

    # DuckDB 一次读取近 260 日日线 + 近 4 年核心财报（PIT 版本优先）
    fin_files = _parquets("financials", start_year=end.year - 3, end_year=end.year)
    fin_items = (
        "net_income_parent", "revenue", "cost_of_goods_sold", "operating_income",
        "equity_parent", "share_capital_amount", "eps_basic",
    )
    cutoff = end.tz_localize(BJ) + pd.Timedelta(hours=15)
    with closing(duckdb.connect(config={"threads": 4})) as db:
        bars = db.execute(
            """SELECT security_id, trading_date, close::DOUBLE AS close, amount::DOUBLE AS amount
               FROM read_parquet(?)
               WHERE trading_date BETWEEN ? AND ? AND close > 0""",
            [bar_files, start.date(), end.date()],
        ).df()
        fin_rows = db.execute(
            f"""SELECT security_id, report_date, std_item, value::DOUBLE AS val
                FROM read_parquet(?)
                WHERE report_date BETWEEN ? AND ?
                  AND available_at IS NOT NULL AND available_at <= ?
                  AND (pit_evidence = 'CURRENT_TABLE' OR version_seen_at <= ?)
                  AND scope = '合并' AND value IS NOT NULL
                  AND std_item IN {fin_items}
                QUALIFY row_number() OVER (
                    PARTITION BY security_id, report_date, std_item
                    ORDER BY available_at DESC, version_seen_at DESC,
                             CASE WHEN source = 'sina' THEN 0 ELSE 1 END
                ) = 1""",
            [fin_files, (end - pd.DateOffset(years=4)).date(), end.date(), cutoff, cutoff],
        ).df()

    # 构建 (T, N) 日线矩阵
    bars["trading_date"] = pd.to_datetime(bars["trading_date"]).dt.normalize()
    rr = days.get_indexer(bars["trading_date"])
    cc = ids.get_indexer(bars["security_id"])
    use = (rr >= 0) & (cc >= 0)
    rr, cc = rr[use], cc[use]
    shape = (len(days), len(ids))

    raw = np.full(shape, np.nan, dtype=np.float64)
    amt = np.zeros(shape, dtype=np.float64)
    raw[rr, cc] = bars.loc[use, "close"].to_numpy(dtype=np.float64)
    amt[rr, cc] = np.nan_to_num(bars.loc[use, "amount"].to_numpy(dtype=np.float64), nan=0.0)

    # 复权因子与近 12 个月现金分红（直接基于 corporate_actions）
    ca = pd.read_parquet(std / "corporate_actions/corporate_actions.parquet")
    prio = ca["source"].map({"sina": 0, "cninfo": 1, "eastmoney": 2})
    ca_valid = (
        ca["ex_date"].notna()
        & ca["ex_date"].between(end - pd.DateOffset(years=2), end)
        & (ca["available_at"].isna() | ca["available_at"].le(cutoff))
        & (ca["plan_status"].str.startswith("实施", na=False) | ca["action_type"].eq("RIGHTS"))
        & prio.notna()
        & ca["security_id"].isin(ids)
    )
    actions = (
        ca.loc[ca_valid]
        .assign(priority=prio[ca_valid])
        .sort_values(["priority", "available_at"], kind="stable")
        .drop_duplicates(["security_id", "ex_date", "action_type"])
    )
    kind = actions["action_type"]
    ratio = actions["ratio_per_share"].fillna(0.0)
    actions = actions.assign(
        cash=actions["cash_per_share"].where(kind.eq("CASH_DIVIDEND"), 0.0).fillna(0.0),
        shares=ratio.where(kind.isin(["BONUS_SHARE", "TRANSFER_SHARE", "RIGHTS"]), 0.0),
        paid=(ratio * actions["rights_price"]).where(kind.eq("RIGHTS"), 0.0).fillna(0.0),
    )

    # 向量化复权价矩阵
    ffilled = pd.DataFrame(raw).ffill()
    previous = ffilled.shift(1).to_numpy(dtype=np.float64)
    ev_win = actions[actions["ex_date"] >= start]
    grouped_ev = ev_win.groupby(["ex_date", "security_id"])[["cash", "shares", "paid"]].sum().reset_index()
    jumps = np.ones(shape, dtype=np.float64)
    if not grouped_ev.empty:
        ar = days.searchsorted(pd.to_datetime(grouped_ev["ex_date"]).dt.normalize())
        ac = ids.get_indexer(grouped_ev["security_id"])
        in_rng = (ar > 0) & (ar < len(days)) & (ac >= 0)
        ar, ac = ar[in_rng], ac[in_rng]
        ge = grouped_ev.loc[in_rng]
        pre = previous[ar, ac]
        ref = (pre - ge["cash"].to_numpy() + ge["paid"].to_numpy()) / (1.0 + ge["shares"].to_numpy())
        good = np.isfinite(pre) & (pre > 0) & (ref > 0)
        jumps[ar[good], ac[good]] = pre[good] / ref[good]

    adj = ffilled.to_numpy(dtype=np.float64) * np.cumprod(jumps, axis=0)
    adj_df = pd.DataFrame(adj)
    ma20 = adj_df.rolling(20, min_periods=15).mean().to_numpy(dtype=np.float64)
    ma60 = adj_df.rolling(60, min_periods=45).mean().to_numpy(dtype=np.float64)

    # 12M 现金股息率（按当前股本调整送转后）
    by_ev = actions.groupby(["security_id", "ex_date"], sort=True)[["cash", "shares"]].sum()
    if not by_ev.empty:
        after = (1.0 + by_ev["shares"]).groupby(level=0).transform(lambda s: s.iloc[::-1].cumprod().iloc[::-1])
        adj_cash = by_ev["cash"] / after
        ex_idx = adj_cash.index.get_level_values("ex_date")
        cash_12m = adj_cash[ex_idx > end - pd.DateOffset(years=1)].groupby(level=0).sum().reindex(ids, fill_value=0.0).to_numpy()
    else:
        cash_12m = np.zeros(len(ids), dtype=np.float64)

    # TTM 财务矩阵（与 alpha_rules.py 同口径）
    fin_rows["report_date"] = pd.to_datetime(fin_rows["report_date"]).dt.normalize()
    wide = fin_rows.pivot(index=["security_id", "report_date"], columns="std_item", values="val")
    wide = wide.reindex(columns=list(fin_items))
    last_fin = wide.groupby(level=0).tail(1).copy()
    fin_sec = last_fin.index.get_level_values(0)
    fin_rep = last_fin.index.get_level_values(1)
    prior_idx = pd.MultiIndex.from_arrays([fin_sec, fin_rep - pd.DateOffset(years=1)])
    annual_idx = pd.MultiIndex.from_arrays([fin_sec, pd.to_datetime((fin_rep.year - 1).astype(str) + "-12-31")])
    flows = ["net_income_parent", "revenue", "cost_of_goods_sold", "operating_income", "eps_basic"]
    ttm = last_fin[flows].to_numpy() + wide[flows].reindex(annual_idx).to_numpy() - wide[flows].reindex(prior_idx).to_numpy()
    last_fin[flows] = np.where((np.asarray(fin_rep.month) == 12)[:, None], last_fin[flows].to_numpy(), ttm)
    share_cap = last_fin["share_capital_amount"].to_numpy(dtype=np.float64)
    eps_ttm = last_fin["eps_basic"].to_numpy(dtype=np.float64)
    ni_arr = last_fin["net_income_parent"].to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        implied_shares = np.abs(ni_arr / eps_ttm)
        par_ratio = implied_shares / share_cap
        use_implied = (
            np.isfinite(par_ratio)
            & (np.abs(ni_arr) > 5e7)
            & (np.abs(eps_ttm) >= 0.20)
            & ((par_ratio > 1.8) | (par_ratio < 0.5))
        )
        shares_est = np.where(use_implied, implied_shares, share_cap)
    fin_table = pd.DataFrame({
        "ni_ttm": ni_arr,
        "rev_ttm": last_fin["revenue"].to_numpy(),
        "cogs_ttm": last_fin["cost_of_goods_sold"].to_numpy(),
        "op_ttm": last_fin["operating_income"].to_numpy(),
        "eq_parent": last_fin["equity_parent"].to_numpy(),
        "shares": shares_est,
        "report_date": fin_rep.strftime("%Y-%m-%d").to_numpy(),
    }, index=fin_sec).reindex(ids)

    # ---------------- A. 全市场宽度 ----------------
    seen_today = np.isfinite(raw[-1]) & (raw[-1] > 0)
    prev_day = ffilled.iloc[-2].to_numpy(dtype=np.float64)
    chg_today = np.where(seen_today & np.isfinite(prev_day) & (prev_day > 0), raw[-1] / prev_day - 1.0, np.nan)

    # 涨跌停统计（主板 10%、创科 20%、北交 30%）
    board_arr = meta["board"].fillna("MAIN").to_numpy()
    lim_ratio = np.select(
        [np.isin(board_arr, ["STAR", "CHINEXT"]), board_arr == "BSE"],
        [0.20, 0.30],
        default=0.10,
    )
    lim_up_px = np.floor(prev_day * (1.0 + lim_ratio) * 100.0 + 0.5) / 100.0
    lim_dn_px = np.floor(prev_day * (1.0 - lim_ratio) * 100.0 + 0.5) / 100.0
    limit_up = int(np.sum(seen_today & np.isfinite(lim_up_px) & (raw[-1] >= lim_up_px - 1e-6)))
    limit_down = int(np.sum(seen_today & np.isfinite(lim_dn_px) & (raw[-1] <= lim_dn_px + 1e-6)))

    breadth_series = []
    tail_n = min(30, len(days))
    for k in range(len(days) - tail_n, len(days)):
        valid20 = np.isfinite(raw[k]) & np.isfinite(ma20[k])
        valid60 = np.isfinite(raw[k]) & np.isfinite(ma60[k])
        p20 = float(np.mean(adj[k, valid20] >= ma20[k, valid20])) if np.any(valid20) else None
        p60 = float(np.mean(adj[k, valid60] >= ma60[k, valid60])) if np.any(valid60) else None
        breadth_series.append({
            "date": str(days[k].date()),
            "above_ma20": round(p20, 4) if p20 is not None else None,
            "above_ma60": round(p60, 4) if p60 is not None else None,
            "amount_bn": round(float(amt[k].sum()) / 1e8, 1),
        })

    valid20_now = seen_today & np.isfinite(ma20[-1])
    valid60_now = seen_today & np.isfinite(ma60[-1])
    above_ma20_cnt = int(np.sum(adj[-1, valid20_now] >= ma20[-1, valid20_now]))
    above_ma60_cnt = int(np.sum(adj[-1, valid60_now] >= ma60[-1, valid60_now]))
    above_ma20_pct = above_ma20_cnt / max(int(np.sum(valid20_now)), 1)
    above_ma60_pct = above_ma60_cnt / max(int(np.sum(valid60_now)), 1)

    if above_ma20_pct >= 0.70 and above_ma60_pct >= 0.60:
        b_regime, b_tone = "全面多头", "hot"
        b_desc = "多数个股站稳中短期均线，情绪活跃但需防范短线过热分化"
    elif above_ma20_pct >= 0.55 and above_ma60_pct >= 0.45:
        b_regime, b_tone = "结构强势", "up"
        b_desc = "多头宽度健康，顺势聚焦高景气与低拥挤主线"
    elif above_ma20_pct >= 0.40:
        b_regime, b_tone = "震荡分化", "mid"
        b_desc = "市场呈箱体轮动格局，精选基本面与估值匹配方向"
    elif above_ma20_pct >= 0.20:
        b_regime, b_tone = "偏弱磨底", "cool"
        b_desc = "短期赚钱效应偏弱，宜控制弹性仓位并强化红利/国债底仓"
    else:
        b_regime, b_tone = "超卖冰点", "cold"
        b_desc = "全市场宽度进入冰点区间，关注左侧赔率与情绪修复信号"

    breadth = {
        "as_of": str(end.date()),
        "stock_count": int(np.sum(seen_today)),
        "above_ma20_pct": round(above_ma20_pct, 4),
        "above_ma60_pct": round(above_ma60_pct, 4),
        "above_ma20_count": above_ma20_cnt,
        "above_ma60_count": above_ma60_cnt,
        "up": int(np.sum(chg_today > 0)),
        "down": int(np.sum(chg_today < 0)),
        "flat": int(np.sum(chg_today == 0)),
        "limit_up": limit_up,
        "limit_down": limit_down,
        "total_amount_bn": round(float(amt[-1].sum()) / 1e8, 1),
        "regime": b_regime,
        "regime_tone": b_tone,
        "regime_desc": b_desc,
        "series": breadth_series,
    }

    # ---------------- B. 个股实时指标向量 ----------------
    last_raw = ffilled.iloc[-1].to_numpy(dtype=np.float64)
    last_adj = adj[-1]

    def _ret_vec(lag: int) -> np.ndarray:
        idx = max(0, len(days) - 1 - lag)
        base = adj[idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = last_adj / base - 1.0
        return np.where(np.isfinite(base) & (base > 0) & np.isfinite(last_adj) & (last_adj > 0), r, np.nan)

    r5_v = _ret_vec(5)
    r20_v = _ret_vec(20)
    r60_v = _ret_vec(60)
    r1y_v = _ret_vec(min(250, len(days) - 1))

    from invest.modules.screening.alpha_rules import _tencent_shares
    tq_shares = _tencent_shares(end.date())
    tq_arr = meta["code"].astype(str).map(tq_shares).to_numpy(dtype=np.float64)
    fin_shares_v = fin_table["shares"].to_numpy(dtype=np.float64)
    shares_v = np.where(np.isfinite(tq_arr) & (tq_arr > 0), tq_arr, fin_shares_v)
    ni_v = fin_table["ni_ttm"].to_numpy(dtype=np.float64)
    eq_v = fin_table["eq_parent"].to_numpy(dtype=np.float64)
    rev_v = fin_table["rev_ttm"].to_numpy(dtype=np.float64)
    cogs_v = fin_table["cogs_ttm"].to_numpy(dtype=np.float64)

    mkt_cap = np.where((shares_v > 0) & (last_raw > 0), last_raw * shares_v, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        pe_v = np.where((mkt_cap > 0) & (ni_v > 0), mkt_cap / ni_v, np.nan)
        pb_v = np.where((mkt_cap > 0) & (eq_v > 0), mkt_cap / eq_v, np.nan)
        roe_v = np.where((eq_v > 0) & np.isfinite(ni_v), ni_v / eq_v, np.nan)
        gm_v = np.where((rev_v > 0) & np.isfinite(cogs_v), (rev_v - cogs_v) / rev_v, np.nan)
        div_v = np.where((last_raw > 0) & np.isfinite(cash_12m), cash_12m / last_raw, np.nan)

    above_ma20_v = np.where(np.isfinite(ma20[-1]) & np.isfinite(last_adj), (last_adj >= ma20[-1]).astype(float), np.nan)

    # ---------------- C. 31 个申万一级行业全景矩阵 ----------------
    codes_arr = meta["code"].astype(str).to_numpy()
    names_arr = meta["name"].astype(str).to_numpy()
    ind_arr = np.array([sw_map.get(c, "") for c in codes_arr], dtype=object)
    total_daily_amt = amt.sum(axis=1)
    total_daily_amt_safe = np.where(total_daily_amt > 0, total_daily_amt, np.nan)

    def _cap_weighted_ret(ret_vec: np.ndarray, mask: np.ndarray) -> float | None:
        sub_r = ret_vec[mask]
        sub_w = mkt_cap[mask]
        ok = np.isfinite(sub_r) & np.isfinite(sub_w) & (sub_w > 0) & (sub_r > -0.95) & (sub_r < 10.0)
        if np.any(ok):
            return float(np.sum(sub_r[ok] * sub_w[ok]) / np.sum(sub_w[ok]))
        ok2 = np.isfinite(sub_r) & (sub_r > -0.95) & (sub_r < 10.0)
        return float(np.median(sub_r[ok2])) if np.any(ok2) else None

    def _filtered_median(vec: np.ndarray, mask: np.ndarray, lo: float, hi: float) -> float | None:
        vals = vec[mask]
        vals = vals[np.isfinite(vals) & (vals > lo) & (vals < hi)]
        return float(np.median(vals)) if len(vals) else None

    sw_rows = []
    all_industries = sorted({x for x in sw_map.values() if x})
    for ind in all_industries:
        mask = (ind_arr == ind) & np.isfinite(last_raw)
        idx_list = np.where(mask)[0]
        if len(idx_list) == 0:
            continue

        # 成交额占比与近 1 年历史拥挤度分位
        ind_daily_amt = amt[:, idx_list].sum(axis=1)
        share_series = ind_daily_amt / total_daily_amt_safe
        valid_shares = share_series[np.isfinite(share_series) & (share_series > 0)]
        cur_share = float(share_series[-1]) if np.isfinite(share_series[-1]) else 0.0
        crowding_pct = float((valid_shares <= cur_share).mean()) if len(valid_shares) else 0.5
        # 5 日平均成交占比（过滤单日脉冲噪音，作为参考）
        share_5d = float(np.nanmean(share_series[-5:])) if len(share_series) >= 5 else cur_share

        # 行业股息率中位数（全部有价格成分股，含未分红 0%；若全行业中位数为 0，仍如实反映）
        div_vals = div_v[mask]
        div_vals = div_vals[np.isfinite(div_vals) & (div_vals >= 0) & (div_vals < 0.30)]
        div_med = float(np.median(div_vals)) if len(div_vals) else 0.0

        ma20_vals = above_ma20_v[mask]
        ma20_vals = ma20_vals[np.isfinite(ma20_vals)]
        ind_ma20 = float(np.mean(ma20_vals)) if len(ma20_vals) else None

        # 行业龙头（按最新总市值前 6）
        order = idx_list[np.argsort(-np.nan_to_num(mkt_cap[idx_list], nan=-1.0))][:6]
        leaders = []
        for j in order:
            leaders.append({
                "code": codes_arr[j],
                "name": names_arr[j],
                "close": round(float(last_raw[j]), 2),
                "mkt_cap_bn": round(float(mkt_cap[j]) / 1e8, 1) if np.isfinite(mkt_cap[j]) else None,
                "r5": float(r5_v[j]) if np.isfinite(r5_v[j]) else None,
                "r20": float(r20_v[j]) if np.isfinite(r20_v[j]) else None,
                "r60": float(r60_v[j]) if np.isfinite(r60_v[j]) else None,
                "pe": round(float(pe_v[j]), 1) if np.isfinite(pe_v[j]) and 0 < pe_v[j] < 500 else None,
                "pb": round(float(pb_v[j]), 2) if np.isfinite(pb_v[j]) and 0 < pb_v[j] < 80 else None,
                "roe": float(roe_v[j]) if np.isfinite(roe_v[j]) and -1.0 < roe_v[j] < 1.0 else None,
                "div_yield": float(div_v[j]) if np.isfinite(div_v[j]) and 0 <= div_v[j] < 0.30 else None,
            })

        sw_rows.append({
            "industry": ind,
            "style": SW_STYLE_MAP.get(ind, "周期资源"),
            "count": int(len(idx_list)),
            "r5": _cap_weighted_ret(r5_v, mask),
            "r20": _cap_weighted_ret(r20_v, mask),
            "r60": _cap_weighted_ret(r60_v, mask),
            "r1y": _cap_weighted_ret(r1y_v, mask),
            "amount_bn": round(float(ind_daily_amt[-1]) / 1e8, 1),
            "amount_share": cur_share,
            "amount_share_5d": share_5d,
            "crowding_pct": crowding_pct,
            "pe_median": _filtered_median(pe_v, mask, 0.0, 300.0),
            "pb_median": _filtered_median(pb_v, mask, 0.0, 50.0),
            "roe_median": _filtered_median(roe_v, mask, -1.0, 1.0),
            "div_yield_median": div_med,
            "above_ma20_pct": ind_ma20,
            "leaders": leaders,
        })

    sw_rows.sort(key=lambda r: -(r["r20"] if r["r20"] is not None else -9.0))

    # 全市场个股实时指标字典（供页签 3 产业链卡位公司直接读取，零额外 IO）
    stock_metrics = {}
    for j in range(len(ids)):
        if not np.isfinite(last_raw[j]):
            continue
        stock_metrics[codes_arr[j]] = {
            "name": names_arr[j],
            "industry": ind_arr[j] or None,
            "close": round(float(last_raw[j]), 2),
            "mkt_cap_bn": round(float(mkt_cap[j]) / 1e8, 1) if np.isfinite(mkt_cap[j]) else None,
            "r20": float(r20_v[j]) if np.isfinite(r20_v[j]) else None,
            "r60": float(r60_v[j]) if np.isfinite(r60_v[j]) else None,
            "pe": round(float(pe_v[j]), 1) if np.isfinite(pe_v[j]) and 0 < pe_v[j] < 500 else None,
            "pb": round(float(pb_v[j]), 2) if np.isfinite(pb_v[j]) and 0 < pb_v[j] < 80 else None,
            "roe": float(roe_v[j]) if np.isfinite(roe_v[j]) and -1.0 < roe_v[j] < 1.0 else None,
            "gross_margin": float(gm_v[j]) if np.isfinite(gm_v[j]) and -0.5 < gm_v[j] < 1.0 else None,
            "div_yield": float(div_v[j]) if np.isfinite(div_v[j]) and 0 <= div_v[j] < 0.30 else None,
            "report_date": fin_table["report_date"].iloc[j] if pd.notna(fin_table["report_date"].iloc[j]) else None,
        }

    return {
        "as_of": str(end.date()),
        "breadth": breadth,
        "sw_matrix": {
            "as_of": str(end.date()),
            "industry_count": len(sw_rows),
            "stock_covered": int(sum(r["count"] for r in sw_rows)),
            "styles": SW_STYLE_ORDER,
            "industries": sw_rows,
        },
        "stock_metrics": stock_metrics,
    }


def _market_bundle() -> dict:
    return _disk_cached("market_bundle", _compute_full_market_bundle)


# =====================================================================
# 对外主入口（API 与页面共用）
# =====================================================================
def macro_overview() -> dict:
    """页签 1 与 GET /api/industry/macro 完整数据：4 大宏观 KPI + 中债曲线 + 37 大类跨资产强弱热力表。"""
    def build() -> dict:
        from invest.modules.industry import analytics
        rates = _build_rates()
        cross = _build_cross_assets()
        bundle = _market_bundle()
        erp_raw = analytics.erp_panel(10)
        latest_erp = erp_raw.get("latest")
        if latest_erp:
            rk = latest_erp.get("rank_all") or 0.5
            if rk >= 0.80:
                erp_regime, erp_tone = "极具性价比", "cheap"
            elif rk >= 0.60:
                erp_regime, erp_tone = "偏便宜 · 权益占优", "cheap"
            elif rk >= 0.40:
                erp_regime, erp_tone = "中性均衡", "fair"
            elif rk >= 0.20:
                erp_regime, erp_tone = "偏贵 · 注意防守", "dear"
            else:
                erp_regime, erp_tone = "高估警戒", "dear"
            latest_erp = {**latest_erp, "regime": erp_regime, "tone": erp_tone}
        erp = {
            "latest": latest_erp,
            "series": erp_raw.get("series", []),
            "damodaran": erp_raw.get("damodaran", {}),
        }
        return {
            "as_of": bundle["as_of"],
            "rates_as_of": rates["as_of"],
            "rates": rates,
            "erp": erp,
            "breadth": bundle["breadth"],
            "cross_assets": cross,
        }

    return _disk_cached("macro_overview", build)


def sw_industry_matrix() -> dict:
    """页签 2 与 GET /api/industry/sw-matrix 完整数据：31 个申万一级行业全景矩阵。"""
    return _market_bundle()["sw_matrix"]


def stock_metrics_map() -> dict:
    """个股实时指标字典（供页签 3 产业链卡位公司查询收盘价、60D涨跌、ROE、毛利率、PE/PB）。"""
    return _market_bundle()["stock_metrics"]
