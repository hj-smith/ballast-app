"""行业与宏观计算（IND-1）：ERP、全市场热力图、情绪温度计、题材轮动、产业链价值量与利润池。

所有数字都从本机 std 数据算，可复算：
- 行情：`数据/std/daily_bars`（不复权收盘 + 成交额）、`数据/std/securities`
- 指数与估值：`data/std/index_daily`（沪深300/中证500/中证1000/创业板指，带 pe_ttm）
- 利率：`data/std/treasury_yield`（中债 10 年）；ERP 对照 Damodaran 中国表
- 财报：`data/std/financials`（利润表 revenue / cost_of_goods_sold / operating_income / net_income_parent）

口径（调研 D §1.2、§1.7）：
- 价值量占比用 `ind_edge.cost_share` 自终端（depth=0，100 元）向上递推；缺成本占比的环节记缺口，
  返回 None，不填 0、不拿收入规模冒充价值量。
- 环节利润池按 `ind_company` 的映射汇总真实财报；一家公司只挂一个主环节，避免重复计入。
- 卡脖子分 C = 100×(0.30S + 0.25G + 0.20D + 0.15R + 0.10X)，权重未校准，页面必须显示这句。
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from invest.modules.data.bars import DAILY_ROOT
from invest.modules.industry import store
from invest.platform.runtime.paths import STD_ROOT

BJ = timezone(timedelta(hours=8))
INDEX_ROOT = STD_ROOT / "index_daily"
RATES_ROOT = STD_ROOT / "treasury_yield"
FIN_ROOT = STD_ROOT / "financials"

CHOKE_WEIGHTS = {"S": 0.30, "G": 0.25, "D": 0.20, "R": 0.15, "X": 0.10}
DIM_NAMES = {"S": "供给集中度", "G": "国产化缺口", "D": "替代难度", "R": "需求刚性", "X": "地缘暴露"}
ST_RATE_CUTOFF = date(2026, 7, 6)   # 主板风险警示股 5% → 10%（种子/A股交易规则种子.csv 已核）

_VERSION = {"n": 0}


def bump() -> None:
    """用户改了题材/产业链/指标之后让本进程内的缓存立刻失效（不重启工作台）。"""
    _VERSION["n"] += 1


def _cached(key: str, seconds: float, fn, versioned: bool = True):
    """versioned=True 的缓存会随 bump() 失效（用户改了台账）；市场行情类缓存不随改台账重算，
    避免每改一个题材就把 60 万行全市场快照重新算一遍、在内存里堆多份。"""
    from invest.app import kit
    prefix = f"industry:{_VERSION['n']}" if versioned else "industry"
    return kit.cached(f"{prefix}:{key}", seconds, fn)


def gather(*fns):
    """几个互不依赖的重计算并行跑（首屏冷启动从 3 秒降到 1 秒级）；每个线程自己开 sqlite 连接。"""
    from concurrent.futures import ThreadPoolExecutor
    if len(fns) <= 1:
        return [fn() for fn in fns]
    with ThreadPoolExecutor(max_workers=min(2, len(fns))) as pool:
        futures = [pool.submit(fn) for fn in fns]
        return [future.result() for future in futures]


def _read_index(codes: list[str] | None = None, start: date | None = None,
                end: date | None = None) -> pd.DataFrame:
    start = start or date(2015, 1, 1)
    end = end or datetime.now(BJ).date()
    frames = []
    for year in range(start.year, end.year + 1):
        path = INDEX_ROOT / f"year={year}" / "part-000.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame(columns=["trading_date", "code", "close", "pe_ttm"])
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[(frame.trading_date >= start) & (frame.trading_date <= end)]
    if codes:
        frame = frame[frame.code.isin(codes)]
    return frame.sort_values(["code", "trading_date"]).reset_index(drop=True)


def _read_rates(tenor: str = "10Y") -> pd.DataFrame:
    frames = []
    for year in range(2015, datetime.now(BJ).year + 1):
        path = RATES_ROOT / f"year={year}" / "part-000.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame(columns=["trading_date", "value"])
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[(frame.source == "chinabond") & (frame.tenor == tenor)]
    return frame[["trading_date", "value"]].sort_values("trading_date").reset_index(drop=True)


def _read_bars(years: list[int]) -> pd.DataFrame:
    frames = []
    for year in years:
        path = DAILY_ROOT / f"year={year}" / "part-000.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame(columns=["security_id", "trading_date", "close", "amount"])
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- 市场快照（全市场，缓存 10 分钟）
def market_frame(days: int = 90) -> pd.DataFrame:
    """最近 days 个交易日的全市场日线（含板块、名称、涨跌幅、前收、涨跌停标记、连板高度）。

    这是「全市场一次扫描」的唯一入口：热力图、情绪温度计、题材轮动都从这一份缓存算，
    重计算走 kit.cached(600)，避免每次刷新扫全市场日线。
    """
    def build():
        clock = datetime.now(BJ)
        # 90 个交易日≈4.5 个月：下半年只读当年分区就够，上半年带上一年
        years = [clock.year - 1, clock.year] if clock.month < 7 else [clock.year]
        frame = _read_bars(years)
        if frame.empty:
            return frame
        dates = np.sort(frame.trading_date.unique())[-days:]
        frame = frame[frame.trading_date.isin(dates)].sort_values(["security_id", "trading_date"])
        frame["prev_close"] = frame.groupby("security_id")["close"].shift(1)
        frame["chg"] = frame["close"] / frame["prev_close"] - 1
        from invest.modules.data.securities import _load_std
        std = _load_std()
        current = std[std["valid_to"].isna()].sort_values("valid_from").drop_duplicates(
            "security_id", keep="last")
        table = current[["security_id", "code", "name", "board", "instrument_type",
                         "risk_status", "delisting_period"]]
        frame = frame.merge(table, on="security_id", how="left")
        frame["board"] = frame["board"].fillna("UNKNOWN")
        # pyarrow 字符串列逐个迭代奇慢（set/isin 会退化成 Python 循环），一次性转成 object
        for column in ("code", "name", "board", "instrument_type", "risk_status"):
            frame[column] = frame[column].astype(object)
        # 涨跌停与连板高度只算一次，情绪温度计和题材轮动共用
        frame = _with_limits(frame)
        flag = frame["limit_up"].astype(int)
        cum = flag.groupby(frame["security_id"]).cumsum()
        last_flat = cum.where(flag == 0).groupby(frame["security_id"]).ffill().fillna(0)
        frame["streak"] = (cum - last_flat).astype(int)
        return frame.reset_index(drop=True)
    return _cached(f"market_frame:{days}", 600, build, versioned=False)


def _ratio_column(frame: pd.DataFrame, column: str = "trading_date") -> np.ndarray:
    """日涨跌幅比例：主板 10%（风险警示 2026-07-06 起 10%、之前 5%）、创业/科创 20%、北交 30%。"""
    board = frame["board"].to_numpy()
    risk = frame["risk_status"].fillna("").to_numpy()
    # 窗口内全部落在 2026-07-06 之后时直接跳过 ST 旧比例（省一次 60 万次日期比较）
    stamp = frame[column]
    if stamp.min() >= ST_RATE_CUTOFF:
        st_old = np.zeros(len(frame), dtype=bool)
    else:
        st_old = stamp.map(lambda day: day < ST_RATE_CUTOFF).to_numpy(dtype=bool)
    ratio = np.select(
        [np.isin(board, ["STAR", "CHINEXT"]), board == "BSE",
         np.isin(risk, ["ST", "*ST"]) & st_old],
        [0.20, 0.30, 0.05], default=0.10)
    return ratio


def _round_tick(values: np.ndarray) -> np.ndarray:
    """A 股涨跌停价按价格最小变动单位四舍五入（0.01 元，四舍五入）。"""
    return np.floor(values * 100 + 0.5) / 100


def _with_limits(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[frame["prev_close"].notna() & (frame["prev_close"] > 0)].copy()
    ratio = _ratio_column(frame)
    frame["limit_up_price"] = _round_tick(frame["prev_close"] * (1 + ratio))
    frame["limit_down_price"] = _round_tick(frame["prev_close"] * (1 - ratio))
    frame["limit_up"] = frame["close"] >= frame["limit_up_price"] - 1e-6
    frame["limit_down"] = frame["close"] <= frame["limit_down_price"] + 1e-6
    return frame


# ---------------------------------------------------------------- 06-01 股权风险溢价
def erp_panel(years: int = 10) -> dict:
    def build():
        end = datetime.now(BJ).date()
        start = date(end.year - years, end.month, 1)
        idx = _read_index(["000300"], start, end)
        if idx.empty:
            return {"latest": None, "series": [], "gaps": ["本机 index_daily 没有沪深300 数据"]}
        idx = idx.dropna(subset=["pe_ttm"])
        idx = idx[idx["pe_ttm"] > 0].copy()
        idx["ey"] = 1.0 / idx["pe_ttm"]
        idx["trading_date"] = pd.to_datetime(idx["trading_date"])
        rates = _read_rates("10Y")
        rates["trading_date"] = pd.to_datetime(rates["trading_date"])
        rates["value"] = rates["value"].map(lambda v: float(v))
        merged = pd.merge_asof(idx.sort_values("trading_date"), rates.rename(columns={"value": "rf"}),
                               on="trading_date", direction="backward", tolerance=pd.Timedelta(days=10))
        merged = merged.dropna(subset=["rf"]).copy()
        merged["spread"] = merged["ey"] - merged["rf"]
        # 月抽样，控制页面 JSON 体积（走势形状不变）
        merged["_m"] = pd.to_datetime(merged["trading_date"]).dt.to_period("M")
        chart = merged.groupby("_m").last().reset_index()
        latest = merged.iloc[-1]
        tail = merged[merged["trading_date"] >= pd.Timestamp(date(latest.trading_date.year - 3, latest.trading_date.month, 1))]
        def rank(series, value):
            series = series.dropna()
            return float((series <= value).mean()) if len(series) else None
        return {
            "latest": {
                "date": latest.trading_date.date(), "close": float(latest["close"]), "pe": float(latest["pe_ttm"]),
                "ey": float(latest["ey"]), "rf": float(latest["rf"]), "spread": float(latest["spread"]),
                "rf_date": rates["trading_date"].max().date(),
                "rank_all": rank(merged["spread"], latest["spread"]),
                "rank_3y": rank(tail["spread"], latest["spread"]),
                "years": years,
            },
            "series": [{"date": str(month), "ey": float(row.ey), "rf": float(row.rf),
                        "spread": float(row.spread), "close": float(row.close)}
                       for month, row in zip(chart["_m"], chart.itertuples())],
            "damodaran": _damodaran(),
            "gaps": [],
        }
    return _cached("erp", 600, build, versioned=False)


def _damodaran() -> dict:
    """Damodaran 中国总股权风险溢价（美元口径，单列，不与人民币 10 年债相加解释）。"""
    try:
        from invest.modules.data.erp import equity_risk_premium
        row = equity_risk_premium(datetime.now(BJ))
        return {"value": float(row["value"]) if row.get("value") is not None else None,
                "data_date": row.get("data_date"), "rating": row.get("rating")}
    except Exception as exc:      # 缺表就把原文错误交给页面，不猜数
        return {"value": None, "data_date": None, "rating": None,
                "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------- 06-02 全市场热力图
def market_heatmap(per_board: int = 400) -> dict:
    def build():
        frame = market_frame()
        if frame.empty:
            return {"date": None, "groups": [], "gaps": ["本机没有日线数据"]}
        latest = frame["trading_date"].max()
        today = frame[(frame["trading_date"] == latest) & (frame["instrument_type"] == "STOCK")]
        today = today[~today["delisting_period"].fillna(False).astype(bool)]
        total_amount = float(today["amount"].sum())
        labels = {"MAIN": "主板", "CHINEXT": "创业板", "STAR": "科创板", "BSE": "北交所"}
        groups, covered = [], 0.0
        for board in ["MAIN", "CHINEXT", "STAR", "BSE"]:
            part = today[today["board"] == board].nlargest(per_board, "amount")
            if part.empty:
                continue
            covered += float(part["amount"].sum())
            children = []
            for row in part.itertuples():
                chg = None if pd.isna(row.chg) else float(row.chg)
                children.append({"name": row.name, "code": row.code, "value": round(float(row.amount) / 1e8, 3),
                                 "chg": chg, "itemStyle": {"color": _heat_color(chg)}})
            groups.append({"name": labels.get(board, board), "value": round(float(part["amount"].sum()) / 1e8, 2),
                           "children": children})
        up = int((today["chg"] > 0).sum())
        down = int((today["chg"] < 0).sum())
        return {"date": str(latest), "groups": groups, "amount": total_amount / 1e8,
                "up": up, "down": down, "count": int(len(today)),
                "coverage": covered / total_amount if total_amount else None,
                "per_board": per_board,
                "gaps": [] if len(today) else ["最新交易日没有股票日线"]}
    return _cached("heatmap", 600, build, versioned=False)


def _heat_color(chg: float | None) -> str:
    """涨红跌绿：0 附近取纸色，±10% 到最深；颜色由涨跌幅线性插值。"""
    base = np.array([236, 230, 219], dtype=float)
    if chg is None or not np.isfinite(chg):
        return "#d9d4c8"
    target = np.array([191, 61, 45], dtype=float) if chg >= 0 else np.array([38, 122, 78], dtype=float)
    # 开方压缩：±3% 这类日常涨跌也能看出颜色差异，±10% 封顶
    t = min(1.0, math.sqrt(abs(float(chg)) / 0.10))
    rgb = base + (target - base) * (0.12 + 0.88 * t)
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


# ---------------------------------------------------------------- 06-06 情绪温度计
def market_sentiment(trading_days: int = 30, history_days: int = 90) -> dict:
    def build():
        frame = market_frame(history_days)
        if frame.empty:
            return {"latest": None, "series": [], "gaps": ["本机没有日线数据"]}
        frame = frame[frame["instrument_type"] == "STOCK"]
        frame = frame[~frame["delisting_period"].fillna(False).astype(bool)]
        dates = np.sort(frame["trading_date"].unique())[-trading_days:]
        recent = frame[frame["trading_date"].isin(dates)]

        rows = []
        for day in dates:
            part = recent[recent["trading_date"] == day]
            rows.append({
                "date": str(day),
                "up": int((part["chg"] > 0).sum()),
                "down": int((part["chg"] < 0).sum()),
                "flat": int((part["chg"] == 0).sum()),
                "limit_up": int(part["limit_up"].sum()),
                "limit_down": int(part["limit_down"].sum()),
                "height": int(part["streak"].max()) if len(part) else 0,
                "amount": float(part["amount"].sum()) / 1e8,
                "median_chg": float(part["chg"].median()) if len(part) else None,
                "count": int(len(part)),
            })
        table = pd.DataFrame(rows)
        table["breadth"] = table["up"] / (table["up"] + table["down"]).replace(0, np.nan)
        table["limit_net"] = (table["limit_up"] - table["limit_down"]) / table["count"].replace(0, np.nan)
        table["breadth_rank"] = table["breadth"].rank(pct=True)
        table["limit_rank"] = table["limit_net"].rank(pct=True)
        table["amount_rank"] = table["amount"].rank(pct=True)
        table["height_norm"] = table["height"].clip(upper=10) / 10
        table["score"] = 100 * (0.30 * table["breadth_rank"] + 0.25 * table["limit_rank"]
                                + 0.20 * table["height_norm"] + 0.25 * table["amount_rank"])
        latest = table.iloc[-1].to_dict()
        latest["date"] = str(latest["date"])
        latest["label"] = _temperature_label(latest["score"])
        for key in ("breadth", "limit_net", "median_chg", "breadth_rank", "limit_rank",
                    "amount_rank", "score"):
            latest[key] = None if pd.isna(latest[key]) else float(latest[key])
        series = []
        for row in table.itertuples():
            series.append({"date": str(row.date), "up": row.up, "down": row.down,
                           "limit_up": int(row.limit_up), "limit_down": int(row.limit_down),
                           "height": int(row.height), "amount": round(row.amount, 2),
                           "score": None if pd.isna(row.score) else round(float(row.score), 1),
                           "breadth": None if pd.isna(row.breadth) else round(float(row.breadth), 4)})
        return {"latest": latest, "series": series, "trading_days": trading_days,
                "gaps": [] if len(table) else ["最近没有可用的股票日线"]}
    return _cached("sentiment", 600, build, versioned=False)


def _temperature_label(score: float | None) -> str:
    if score is None:
        return "缺数"
    if score < 20:
        return "冰点"
    if score < 40:
        return "偏冷"
    if score < 60:
        return "中性"
    if score < 80:
        return "偏热"
    return "过热"


# ---------------------------------------------------------------- 06-03 题材轮动
STAGE_RULES = ("主升：5 日涨幅>3% 且 20 日>8% 且当日>0；分歧：20 日>5% 且当日<0 且 5 日>0；"
               "退潮：5 日<0 且 20 日<3%，或当日<-2%；启动：5 日>1% 且 20 日≤2% 且 5 日内有涨停")


def theme_rotation() -> dict:
    def build():
        frame = market_frame()
        themes = store.themes()
        if frame.empty or not themes:
            return {"date": None, "themes": [], "gaps": ["没有题材池或没有日线"]}
        latest = frame["trading_date"].max()
        market_amount = float(frame[frame["trading_date"] == latest]["amount"].sum())
        theme_of = {code: theme["theme_id"] for theme in themes for code in theme["members"]}
        present = set(frame["code"])
        part = frame[frame["code"].isin({code for code in theme_of if code in present})].copy()
        part["theme_id"] = part["code"].map(theme_of)
        grouped = part.groupby(["theme_id", "trading_date"]).agg(
            chg=("chg", "mean"), amount=("amount", "sum"), limit_up=("limit_up", "sum"))
        grouped["nav"] = grouped.groupby(level=0)["chg"].transform(
            lambda values: (1 + values.fillna(0)).cumprod())
        output = []
        for theme in themes:
            members = [code for code in theme["members"] if code in present]
            if not members or theme["theme_id"] not in grouped.index.get_level_values(0):
                output.append({"theme_id": theme["theme_id"], "name": theme["name"],
                               "note": theme["note"], "stage": "无成分", "r1": None, "r5": None,
                               "r20": None, "limit_up": 0, "limit_up_5": 0,
                               "amount_share": None, "members": len(members)})
                continue
            daily = grouped.xs(theme["theme_id"], level=0)
            def ret(days, daily=daily):
                if len(daily) <= days:
                    return None
                return float(daily["nav"].iloc[-1] / daily["nav"].iloc[-1 - days] - 1)
            today = daily.iloc[-1]
            output.append({
                "theme_id": theme["theme_id"], "name": theme["name"], "note": theme["note"],
                "members": len(members), "r1": ret(1), "r5": ret(5), "r20": ret(20),
                "limit_up": int(today["limit_up"]), "limit_up_5": int(daily["limit_up"].iloc[-5:].sum()),
                "amount_share": float(today["amount"] / market_amount) if market_amount else None,
                "stage": _stage(ret(1), ret(5), ret(20), int(daily["limit_up"].iloc[-5:].sum())),
            })
        output.sort(key=lambda x: (x["r5"] is None, -(x["r5"] or 0)))
        return {"date": str(latest), "themes": output, "rules": STAGE_RULES, "gaps": []}
    return _cached("themes", 300, build)


def _stage(r1, r5, r20, limit_up_5: int) -> str:
    if r1 is None or r5 is None or r20 is None:
        return "数据不足"
    if r5 > 0.03 and r20 > 0.08 and r1 > 0:
        return "主升"
    if r20 > 0.05 and r1 < 0 and r5 > 0:
        return "分歧"
    if (r5 < 0 and r20 < 0.03) or r1 < -0.02:
        return "退潮"
    if r5 > 0.01 and r20 <= 0.02 and limit_up_5 >= 1:
        return "启动"
    return "中性"


# ---------------------------------------------------------------- 06-04 产业链价值量、利润池、卡脖子
def _income_latest(codes: list[str]) -> dict:
    """每家公司最新利润表（revenue / 营业成本 / 营业利润 / 归母净利），返回 {code: {...}}。"""
    import pyarrow.parquet as pq
    from invest.app import kit
    table = kit.securities().set_index("code")
    ids = {code: table.at[code, "security_id"] for code in codes if code in table.index}
    if not ids:
        return {}
    years = [datetime.now(BJ).year - 2, datetime.now(BJ).year - 1, datetime.now(BJ).year]
    frames = []
    for year in years:
        path = FIN_ROOT / f"year={year}" / "financials.parquet"
        if path.exists():
            frames.append(pq.read_table(path, filters=[("security_id", "in", list(ids.values()))]).to_pandas())
    if not frames:
        return {}
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[(frame.statement == "income")
                  & frame.std_item.isin(["revenue", "cost_of_goods_sold", "operating_income", "net_income_parent"])]
    frame = frame[frame.value.notna()].copy()
    frame["value"] = frame.value.map(lambda v: float(v))
    ids_by_code = {sid: code for code, sid in ids.items()}
    output = {}
    for sid, part in frame.groupby("security_id"):
        period = part.report_date.max()
        pivot = part[part.report_date == period].pivot_table(index="report_date", columns="std_item",
                                                             values="value", aggfunc="last")
        if pivot.empty:
            continue
        row = pivot.iloc[0].to_dict()
        output[ids_by_code[sid]] = {"report_date": period, "revenue": row.get("revenue"),
                                    "cogs": row.get("cost_of_goods_sold"),
                                    "operating_income": row.get("operating_income"),
                                    "net_income": row.get("net_income_parent")}
    return output


def _node_scores() -> dict:
    """环节卡脖子分与六维分量；缺任何一维就不出分（记缺口）。"""
    table: dict[str, dict] = {}
    for row in store.scores():
        table.setdefault(row["node_id"], {})[row["dim"]] = row
    output = {}
    for node_id, dims in table.items():
        parts, missing = {}, []
        for dim, weight in CHOKE_WEIGHTS.items():
            item = dims.get(dim)
            parts[dim] = {"value": item["value"] if item else None, "weight": weight,
                          "name": DIM_NAMES[dim], "source": item["source"] if item else None,
                          "basis": item["basis"] if item else None,
                          "conf": item["conf"] if item else None}
            if item is None or item["value"] is None:
                missing.append(DIM_NAMES[dim])
        total = None
        if not missing:
            total = 100 * sum(parts[dim]["value"] * weight for dim, weight in CHOKE_WEIGHTS.items())
        output[node_id] = {"value": total, "parts": parts, "missing": missing}
    return output


def chain_view(industry_id: str) -> dict:
    def build():
        nodes = store.nodes(industry_id)
        if not nodes:
            return {"nodes": [], "gaps": ["没有这个行业"], "industry": store.industry(industry_id)}
        edges = store.edges(industry_id)
        companies = store.companies(industry_id=industry_id)
        score_table = _node_scores()
        node_map = {row["node_id"]: row for row in nodes}

        # 1) 价值量递推：终端 depth=0 记 100，沿 cost_share 向上递推；缺成本占比的边跳过
        values: dict[str, float] = {row["node_id"]: 100.0 for row in nodes if row["depth"] == 0}
        gaps_edge = []
        for depth in sorted({row["depth"] for row in nodes}):
            for edge in edges:
                dst = node_map.get(edge["dst"])
                if dst is None or dst["depth"] != depth:
                    continue
                if edge["cost_share"] is None:
                    gaps_edge.append(f"{node_map.get(edge['src'], {}).get('name', edge['src'])}→"
                                     f"{node_map.get(edge['dst'], {}).get('name', edge['dst'])}")
                    continue
                if edge["dst"] in values:
                    values[edge["src"]] = values.get(edge["src"], 0.0) + values[edge["dst"]] * edge["cost_share"]

        # 2) 利润池与实时行情估值：公司按主环节汇总真实财报 + 挂接本地实时收盘价/60D涨跌/ROE/PE/PB
        income = _income_latest([row["code"] for row in companies])
        from invest.modules.industry import macro_radar
        live_map = macro_radar.stock_metrics_map()
        periods = [item["report_date"] for item in income.values()]
        period = max(set(periods), key=periods.count) if periods else None
        by_node: dict[str, list[dict]] = {}
        for row in companies:
            item = income.get(row["code"])
            live = live_map.get(row["code"], {})
            funding = dict(row)
            funding["name"] = live.get("name") or row["code"]
            funding["close"] = live.get("close")
            funding["r20"] = live.get("r20")
            funding["r60"] = live.get("r60")
            funding["pe"] = live.get("pe")
            funding["pb"] = live.get("pb")
            funding["roe"] = live.get("roe")
            funding["div_yield"] = live.get("div_yield")
            funding["mkt_cap_bn"] = live.get("mkt_cap_bn")
            funding["report_date"] = item["report_date"] if item else None
            funding["revenue"] = item["revenue"] if item and item["report_date"] == period else None
            funding["cogs"] = item["cogs"] if item and item["report_date"] == period else None
            funding["operating_income"] = item["operating_income"] if item and item["report_date"] == period else None
            funding["net_income"] = item["net_income"] if item and item["report_date"] == period else None
            if item and item["revenue"] and item["cogs"] is not None:
                funding["gross_profit"] = item["revenue"] - item["cogs"]
                funding["gross_margin"] = funding["gross_profit"] / item["revenue"]
            else:
                funding["gross_profit"] = None
                funding["gross_margin"] = live.get("gross_margin")
            by_node.setdefault(row["node_id"], []).append(funding)

        total_op = sum(sum((c["operating_income"] or 0) for c in rows) for rows in by_node.values())
        result_nodes = []
        for row in nodes:
            funding = by_node.get(row["node_id"], [])
            revenue = sum((c["revenue"] or 0) for c in funding if c["revenue"])
            gross = sum((c["gross_profit"] or 0) for c in funding if c["gross_profit"] is not None)
            operating = sum((c["operating_income"] or 0) for c in funding if c["operating_income"] is not None)
            has_money = any(c["revenue"] for c in funding)
            score = score_table.get(row["node_id"], {"value": None, "parts": {}, "missing": []})
            # 节点内个股按总市值排序，方便直接看龙头
            funding.sort(key=lambda c: -(c["mkt_cap_bn"] or -1.0))
            roes = [c["roe"] for c in funding if c.get("roe") is not None]
            r60s = [c["r60"] for c in funding if c.get("r60") is not None]
            result_nodes.append({
                **row,
                "value_share": values.get(row["node_id"]),
                "revenue": revenue if has_money else None,
                "gross_profit": gross if has_money else None,
                "operating_income": operating if has_money else None,
                "gross_margin": (gross / revenue) if has_money and revenue else None,
                "operating_margin": (operating / revenue) if has_money and revenue else None,
                "profit_share": (operating / total_op) if has_money and total_op else None,
                "median_roe": float(np.median(roes)) if roes else None,
                "avg_r60": float(np.mean(r60s)) if r60s else None,
                "choke": score["value"], "choke_parts": score["parts"], "choke_missing": score["missing"],
                "companies": funding,
            })
        result_nodes.sort(key=lambda item: (-item["depth"], -(item["choke"] or -1)))
        # 自动识别利润分配重心与最高卡脖子环节
        by_profit = [n for n in result_nodes if n.get("profit_share") is not None]
        by_margin = [n for n in result_nodes if n.get("gross_margin") is not None]
        by_choke = [n for n in result_nodes if n.get("choke") is not None]
        profit_leader = max(by_profit, key=lambda n: n["profit_share"])["name"] if by_profit else None
        margin_leader = max(by_margin, key=lambda n: n["gross_margin"])["name"] if by_margin else None
        choke_leaders = [n["name"] for n in sorted(by_choke, key=lambda n: -n["choke"])[:2]]
        return {"industry": store.industry(industry_id), "nodes": result_nodes, "edges": edges,
                "period": period, "weights": CHOKE_WEIGHTS, "dim_names": DIM_NAMES,
                "edge_gaps": sorted(set(gaps_edge)), "gaps": [],
                "profit_leader": profit_leader, "margin_leader": margin_leader,
                "choke_leaders": choke_leaders,
                "value_available": any(item["value_share"] is not None
                                         for item in result_nodes if item["depth"] > 0)}
    return _cached(f"chain:{industry_id}", 600, build)


def chain_matrix(industry_id: str) -> dict:
    """2×2 散点：横轴卡脖子分 C，纵轴环节毛利率（财报实算），气泡=环节营业收入。
    价值量占比单独列出（成本占比未录时为缺口）；不拿收入规模冒充价值量。"""
    view = chain_view(industry_id)
    points = []
    for row in view["nodes"]:
        if row["choke"] is None or row["gross_margin"] is None:
            continue
        points.append({"name": row["name"], "x": round(float(row["choke"]), 1),
                       "y": round(float(row["gross_margin"]) * 100, 2),
                       "revenue": round((row["revenue"] or 0) / 1e8, 2),
                       "value_share": None if row["value_share"] is None else round(row["value_share"], 2),
                       "tier": row["tier"]})
    margins = [p["y"] for p in points]
    return {"points": points, "period": view["period"],
            "margin_line": float(np.median(margins)) if margins else None,
            "value_available": view["value_available"], "edge_gaps": view["edge_gaps"]}


# ---------------------------------------------------------------- 03-06 供应链上下游透视
def splc(code: str) -> dict | None:
    """按个股查所在环节的上游供应商环节、下游客户环节与关联公司；附前五大客户/供应商录入记录。"""
    from invest.app import kit
    sec = kit.find_security(code)
    if sec is None:
        return None
    mine = [row for row in store.companies() if row["code"] == sec["code"]]
    links = store.links(sec["code"])
    reverse = [row for row in store.links() if row["counterparty_code"] == sec["code"]]
    if not mine:
        return {"security": sec, "nodes": [], "upstream": [], "downstream": [], "links": links,
                "reverse": reverse, "companies": {}, "gaps": ["这只证券还没有挂在任何产业链环节上"]}
    node_table = {row["node_id"]: row for row in store.nodes()}
    company_table: dict[str, list[dict]] = {}
    for row in store.companies():
        company_table.setdefault(row["node_id"], []).append(row)
    edges = store.edges()
    nodes, upstream, downstream = [], {}, {}
    for item in mine:
        node = node_table.get(item["node_id"])
        if node is None:
            continue
        nodes.append({**item, "node": node})
        for edge in edges:
            if edge["dst"] == item["node_id"]:
                upstream.setdefault(edge["src"], []).append(edge)
            if edge["src"] == item["node_id"]:
                downstream.setdefault(edge["dst"], []).append(edge)
    def collect(bucket):
        output = []
        for node_id, items in bucket.items():
            node = node_table.get(node_id)
            if node is None:
                continue
            output.append({"node": node, "edges": items,
                           "companies": company_table.get(node_id, [])})
        output.sort(key=lambda item: item["node"]["depth"])
        return output
    return {"security": sec, "nodes": nodes, "upstream": collect(upstream),
            "downstream": collect(downstream), "links": links, "reverse": reverse,
            "gaps": []}


# ---------------------------------------------------------------- 06-05 景气指标（预置示范值，全部可复算）
def ensure_prosperity_seed() -> list[dict]:
    metrics = store.prosperity()
    if metrics:
        return metrics
    view = chain_view("photoresist")
    if not view["nodes"]:
        return []
    resist = [row for row in view["nodes"] if row["node_id"] in ("pr-arf", "pr-krf", "pr-i")]
    revenue = sum((row["revenue"] or 0) for row in resist)
    gross = sum((row["gross_profit"] or 0) for row in resist)
    operating = sum((row["operating_income"] or 0) for row in resist)
    period = view["period"]
    source = "本地财报 financials 聚合（可复算：Σ公司 revenue/cost_of_goods_sold/operating_income）"
    if revenue:
        store.add_prosperity("环节毛利率（光刻胶加权）", "光刻胶", "季报累计", "%", str(period),
                             round(100 * gross / revenue, 2), source, "ArF/KrF/i线三个环节的A股公司合计")
        store.add_prosperity("环节营业利润率（光刻胶加权）", "光刻胶", "季报累计", "%", str(period),
                             round(100 * operating / revenue, 2), source, "比毛利率更能看出议价权")
    inventory = _inventory_days("photoresist")
    if inventory:
        store.add_prosperity("环节存货周转天数", "光刻胶", "季报累计", "天", str(period),
                             round(inventory["days"], 1), inventory["source"],
                             "涨价周期里存货天数下降=真紧；缺存货科目的公司不计入")
    return store.prosperity()


def _inventory_days(industry_id: str) -> dict | None:
    import pyarrow.parquet as pq
    from invest.app import kit
    codes = [row["code"] for row in store.companies(industry_id=industry_id)]
    table = kit.securities().set_index("code")
    ids = {table.at[code, "security_id"]: code for code in codes if code in table.index}
    if not ids:
        return None
    years = [datetime.now(BJ).year - 2, datetime.now(BJ).year - 1, datetime.now(BJ).year]
    frames = []
    for year in years:
        path = FIN_ROOT / f"year={year}" / "financials.parquet"
        if path.exists():
            frames.append(pq.read_table(path, filters=[("security_id", "in", list(ids))]).to_pandas())
    if not frames:
        return None
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[frame.value.notna()].copy()
    frame["value"] = frame.value.map(lambda v: float(v))
    total_inventory = total_cogs = 0.0
    period = None
    for sid in ids:
        part = frame[frame.security_id == sid]
        income = part[(part.statement == "income") & (part.std_item == "cost_of_goods_sold")]
        if income.empty:
            continue
        period = income.report_date.max()
        cogs = income[income.report_date == period].value.sum()
        balance = part[(part.statement == "balance") & (part.std_item == "inventory")
                       & (part.report_date == period)]
        if balance.empty or not cogs:
            continue
        total_inventory += balance.value.sum()
        total_cogs += cogs
    if total_cogs <= 0 or total_inventory <= 0:
        return None
    span = (period - date(period.year, 1, 1)).days + 1 if period else 273
    return {"days": total_inventory / total_cogs * span,
            "source": f"本地财报 financials 聚合（Σ存货 ÷ Σ营业成本 × 期间天数 {span}，期间 {period}）"}
