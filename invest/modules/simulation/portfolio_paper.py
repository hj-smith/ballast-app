"""OPS-1 全量前向模拟交易引擎：覆盖 9 套跨资产配置 + 7 条实证单规则 + 五项基本面合成 + 三小神经网络影子盘。

独立表族 `port_paper_*` 存于 `业务.sqlite`（与旧短线 `strategy_*` 表族完全解耦）：
- port_paper_account : 模拟账户定义与最新资金/推进状态
- port_paper_position: 当前持仓明细（按收盘价逐日重估）
- port_paper_order   : 挂单队列（盘后生成，次一交易日开盘撮合）
- port_paper_fill    : 历史成交与真实交易费用明细
- port_paper_nav     : 逐日净值曲线（含单位净值）

真实 A 股撮合规则：
- 整手约束：主板/创业板/ETF 按 100 股（份）整手，科创板 688 开头 200 股起（超出 200 股按 1 股递增）；
- 撮合顺序：开盘价撮合，先卖后买；停牌/无成交、一字/开盘涨停不买、一字/开盘跌停不卖并保留顺延与阻塞原因；
- 交易费用：股票买 0.03%（佣金+过户费）、卖 0.08%（0.05% 印花税 + 0.03% 佣金）；ETF 买卖各 0.02%（免印花税）；
- 调仓触发：到达周期交易日数（如 10/15/20/60 交易日）或偏离带策略任一大类偏离目标权重 ≥ band_threshold（如 ±5%）。
"""
from __future__ import annotations

from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Callable

import duckdb
import pandas as pd

from invest.modules.allocation import engine as alloc_engine
from invest.modules.data.index_bars import load_index_daily
from invest.modules.screening import alpha_rules
from invest.platform.calendar.trading_calendar import (
    is_trading_day,
    next_trading_day,
    trading_days_between,
)
from invest.platform.runtime import paths

BJ = timezone(timedelta(hours=8))
ADAPTIVE_ML_SNAPSHOT_PATH = Path(alpha_rules.__file__).resolve().parent / "adaptive_ml_snapshot.json"

DEFAULT_OPENING_CASH = 1_000_000.0
STOCK_BUY_FEE_RATE = 0.0003      # 0.03% 佣金 + 过户费
STOCK_SELL_FEE_RATE = 0.0008     # 0.05% 印花税 + 0.03% 佣金
ETF_FEE_RATE = 0.0002            # 0.02% 佣金，免印花税

FIVE_CORE_RULE_IDS = (
    "lowvol_cash_large@1",
    "lowturn_fcf_dividend@1",
    "dividend_lowvol_hold@1",
    "gross_quality_accrual@1",
    "fscore_deep_value@1",
)

# 全部 18 套未淘汰策略的默认 100 万前向模拟盘定义
DEFAULT_PORTFOLIOS: tuple[dict, ...] = (
    # 第一组：跨资产与自适应配置模拟盘（9 个）
    {
        "account_id": "PORT:core_band_rebal",
        "name": "核卫固定权重+5%偏离带（实盘主锚）",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "core_band_rebal",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 0,
        "band_threshold": 0.05,
    },
    {
        "account_id": "PORT:hmm_regime_adaptive",
        "name": "三态高斯混合宏观择态（GMM 辅助）",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "hmm_regime_adaptive",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:hrp_graph_12y",
        "name": "45%债封顶层次风险平价（防守型）",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "hrp_graph_12y",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:dual_core_nn_balanced",
        "name": "静活双核核卫平衡（影子观察）",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "dual_core_nn_balanced",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:core_balanced",
        "name": "核卫平衡配置（季度再平衡）",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "core_balanced",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 60,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:quadrant_permanent",
        "name": "纯ETF四象限永久组合",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "quadrant_permanent",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 60,
        "band_threshold": 0.05,
    },
    {
        "account_id": "PORT:global_rp_trend",
        "name": "全球16资产风险平价+趋势",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "global_rp_trend",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:core_defensive_rp",
        "name": "核卫稳健风险平价",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "core_defensive_rp",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:core_aggressive",
        "name": "核卫进取配置",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "core_aggressive",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    # 第二组：实证选股单规则模拟盘（7 个）
    {
        "account_id": "PORT:rule:lowvol_cash_large@1",
        "name": "中大盘低波现金流",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "lowvol_cash_large@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 10,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:lowturn_fcf_dividend@1",
        "name": "低换手现金流红利",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "lowturn_fcf_dividend@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 15,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:dividend_lowvol_hold@1",
        "name": "持续红利低波·低换手",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "dividend_lowvol_hold@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 15,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:lowvol_cash_sectorcap@1",
        "name": "行业分散低波现金流",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "lowvol_cash_sectorcap@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 10,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:gross_quality_accrual@1",
        "name": "毛利质量与低应计",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "gross_quality_accrual@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:fscore_deep_value@1",
        "name": "财务健康F分深度价值",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "fscore_deep_value@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:rule:dividend_lowvol_smooth@1",
        "name": "纯现金红利低波·平滑风控",
        "category": "实证选股",
        "strategy_kind": "alpha_rule",
        "strategy_ref": "dividend_lowvol_smooth@1",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 10,
        "band_threshold": None,
    },
    # 第三组：核心合成与小神经网络影子盘（2 个）
    {
        "account_id": "PORT:five_core_equity",
        "name": "五项基本面等权纯股组合",
        "category": "合成与影子盘",
        "strategy_kind": "five_core",
        "strategy_ref": "five_core_equity",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 15,
        "band_threshold": None,
    },
    {
        "account_id": "PORT:nn_shadow_12m",
        "name": "三小神经网络12个月影子盘",
        "category": "合成与影子盘",
        "strategy_kind": "nn_shadow",
        "strategy_ref": "nn4_all",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
        "band_threshold": None,
    },
)

DEFAULT_ORDER_INDEX = {item["account_id"]: idx for idx, item in enumerate(DEFAULT_PORTFOLIOS)}

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS port_paper_account (
        account_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        category TEXT NOT NULL,
        strategy_kind TEXT NOT NULL,
        strategy_ref TEXT NOT NULL,
        opening_cash REAL NOT NULL,
        cash REAL NOT NULL,
        rebalance_days INTEGER NOT NULL,
        band_threshold REAL,
        status TEXT NOT NULL,
        start_day TEXT NOT NULL,
        current_day TEXT,
        last_rebal_day TEXT,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS port_paper_position (
        account_id TEXT NOT NULL,
        code TEXT NOT NULL,
        name TEXT NOT NULL,
        instrument_type TEXT NOT NULL,
        qty INTEGER NOT NULL,
        avg_cost REAL NOT NULL,
        last_price REAL NOT NULL,
        market_value REAL NOT NULL,
        updated_day TEXT NOT NULL,
        PRIMARY KEY (account_id, code)
    )""",
    """CREATE TABLE IF NOT EXISTS port_paper_order (
        order_id TEXT PRIMARY KEY,
        account_id TEXT NOT NULL,
        signal_day TEXT NOT NULL,
        exec_day TEXT NOT NULL,
        code TEXT NOT NULL,
        name TEXT NOT NULL,
        side TEXT NOT NULL,
        qty INTEGER NOT NULL,
        status TEXT NOT NULL,
        reason TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS port_paper_fill (
        fill_id TEXT PRIMARY KEY,
        account_id TEXT NOT NULL,
        trading_date TEXT NOT NULL,
        code TEXT NOT NULL,
        name TEXT NOT NULL,
        side TEXT NOT NULL,
        qty INTEGER NOT NULL,
        price REAL NOT NULL,
        fee REAL NOT NULL,
        reason TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS port_paper_nav (
        account_id TEXT NOT NULL,
        trading_date TEXT NOT NULL,
        nav REAL NOT NULL,
        cash REAL NOT NULL,
        market_value REAL NOT NULL,
        unit_nav REAL NOT NULL,
        PRIMARY KEY (account_id, trading_date)
    )""",
)

_SEC_META_CACHE: dict[str, dict] | None = None


def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(paths.BUSINESS_DB if db_path is None else db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    with conn:
        for sql in SCHEMA:
            conn.execute(sql)


def _now_iso() -> str:
    return datetime.now(BJ).isoformat(timespec="seconds")


def latest_bar_date() -> date:
    files = sorted((paths.STD_ROOT / "daily_bars").glob("year=*/*.parquet"))
    last = pd.read_parquet(files[-1], columns=["trading_date"])["trading_date"].max()
    return last if isinstance(last, date) else pd.Timestamp(last).date()


def _security_meta_by_code() -> dict[str, dict]:
    """按 6 位证券代码映射当前主数据（security_id, name, instrument_type, board, limit_20pct, risk_status）。"""
    global _SEC_META_CACHE
    if _SEC_META_CACHE is not None:
        return _SEC_META_CACHE
    sec = pd.read_parquet(paths.STD_ROOT / "securities" / "securities.parquet")
    cur = sec[sec["valid_to"].isna()].sort_values("valid_from").drop_duplicates("security_id", keep="last")
    cur = cur[cur["instrument_type"].isin(["STOCK", "ETF"])]
    mapping: dict[str, dict] = {}
    for row in cur.itertuples(index=False):
        mapping[str(row.code)] = {
            "security_id": str(row.security_id),
            "code": str(row.code),
            "name": str(row.name).strip(),
            "instrument_type": str(row.instrument_type),
            "board": str(row.board or ""),
            "limit_20pct": bool(row.limit_20pct) if pd.notna(row.limit_20pct) else False,
            "risk_status": str(row.risk_status or "NORMAL"),
        }
    _SEC_META_CACHE = mapping
    return mapping


def _instrument_type_of(code: str) -> str:
    meta = _security_meta_by_code().get(code)
    if meta:
        return meta["instrument_type"]
    return "ETF" if code.startswith(("51", "15", "56", "58", "50")) else "STOCK"


def _asset_bucket(code: str, instrument_type: str) -> str:
    """大类归桶：用于 ±5% 偏离带再平衡判定。"""
    if instrument_type == "STOCK":
        return "STOCK"
    if code == "518880":
        return "GOLD"
    if code in ("513100", "513500"):
        return "US_EQ"
    if code in ("511010", "511260", "511220"):
        return "BOND"
    if code == "510880":
        return "CN_DIV"
    return code


def calc_buy_lots(code: str, instrument_type: str, price: float, target_amount: float) -> int:
    """A 股整手买入股数：科创板 688 开头 200 股起（1 股递增），其余股票与 ETF 100 股（份）整手。"""
    if price <= 0 or target_amount <= 0:
        return 0
    if instrument_type == "STOCK" and code.startswith("688"):
        raw = int(target_amount // price)
        return raw if raw >= 200 else 0
    return int((target_amount / price) // 100) * 100


def calc_sell_diff_lots(code: str, instrument_type: str, held_qty: int, target_qty: int) -> int:
    """调仓减持数量：清仓直接全卖；部分减持按整手（科创板若减后余量 < 200 则直接清仓或只保留 ≥ 200）。"""
    diff = held_qty - target_qty
    if diff <= 0:
        return 0
    if target_qty <= 0:
        return held_qty
    if instrument_type == "STOCK" and code.startswith("688"):
        if held_qty - diff < 200:
            return held_qty if target_qty < 100 else max(0, held_qty - 200)
        return diff
    sell_qty = (diff // 100) * 100
    if sell_qty >= held_qty:
        return held_qty
    return sell_qty


def calc_fee(instrument_type: str, side: str, amount: float) -> float:
    """真实交易费：股票买 0.03%、卖 0.08%（含 0.05% 印花税）；ETF 买卖各 0.02% 免印花税。"""
    if amount <= 0:
        return 0.0
    if instrument_type == "ETF":
        rate = ETF_FEE_RATE
    else:
        rate = STOCK_BUY_FEE_RATE if side == "BUY" else STOCK_SELL_FEE_RATE
    return round(amount * rate, 2)


def _limit_ratio(code: str, instrument_type: str, meta: dict | None) -> float:
    if instrument_type == "ETF":
        if meta and meta.get("limit_20pct"):
            return 0.20
        return 0.10
    if meta and meta.get("risk_status", "NORMAL") != "NORMAL":
        return 0.05
    if code.startswith(("688", "300", "301")) or (meta and meta.get("board") in ("STAR", "CHINEXT")):
        return 0.20
    if meta and meta.get("board") == "BSE":
        return 0.30
    return 0.10


def load_bars_for_day(codes: list[str] | set[str], day: date) -> dict[str, dict]:
    """读取 `day` 当日开高低收成交量与前一交易日收盘价（用于一字涨跌停判定）。"""
    code_list = sorted({str(c) for c in codes if c})
    if not code_list:
        return {}
    meta_map = _security_meta_by_code()
    sid_to_code = {meta_map[c]["security_id"]: c for c in code_list if c in meta_map}
    if not sid_to_code:
        return {}

    prev_days = trading_days_between("SSE", day - timedelta(days=20), day - timedelta(days=1))
    prev_day = prev_days[-1] if prev_days else (day - timedelta(days=1))
    years = sorted({prev_day.year, day.year})
    files = [
        str(paths.STD_ROOT / "daily_bars" / f"year={y}" / "part-000.parquet")
        for y in years
        if (paths.STD_ROOT / "daily_bars" / f"year={y}" / "part-000.parquet").exists()
    ]
    if not files:
        return {}

    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            """SELECT security_id, trading_date, open, high, low, close, volume, amount
               FROM read_parquet(?)
               WHERE security_id IN (SELECT UNNEST(?))
                 AND trading_date BETWEEN ? AND ?
               ORDER BY trading_date""",
            [files, list(sid_to_code.keys()), prev_day, day],
        ).df()

    if df.empty:
        return {}

    df["code"] = df["security_id"].map(sid_to_code)
    df["d"] = pd.to_datetime(df["trading_date"]).dt.date
    result: dict[str, dict] = {}
    for code, grp in df.groupby("code"):
        meta = meta_map[code]
        prev_rows = grp[grp["d"] < day]
        prev_close = float(prev_rows.iloc[-1]["close"]) if not prev_rows.empty else None
        today_rows = grp[grp["d"] == day]
        if today_rows.empty:
            result[code] = {
                "code": code,
                "name": meta["name"],
                "instrument_type": meta["instrument_type"],
                "board": meta["board"],
                "limit_20pct": meta["limit_20pct"],
                "risk_status": meta["risk_status"],
                "prev_close": prev_close,
                "open": None,
                "high": None,
                "low": None,
                "close": None,
                "volume": 0.0,
                "amount": 0.0,
            }
        else:
            row = today_rows.iloc[-1]
            result[code] = {
                "code": code,
                "name": meta["name"],
                "instrument_type": meta["instrument_type"],
                "board": meta["board"],
                "limit_20pct": meta["limit_20pct"],
                "risk_status": meta["risk_status"],
                "prev_close": prev_close,
                "open": float(row["open"]) if pd.notna(row["open"]) else None,
                "high": float(row["high"]) if pd.notna(row["high"]) else None,
                "low": float(row["low"]) if pd.notna(row["low"]) else None,
                "close": float(row["close"]) if pd.notna(row["close"]) else None,
                "volume": float(row["volume"]) if pd.notna(row["volume"]) else 0.0,
                "amount": float(row["amount"]) if pd.notna(row["amount"]) else 0.0,
            }
    return result


def compute_target_basket(
    strategy_kind: str,
    strategy_ref: str,
    capital: float,
    day: date,
    held_codes: set[str] | None = None,
) -> dict:
    """计算策略在 `day` 收盘的目标持仓篮子（整手股数、目标权重与大类权重）。"""
    held_codes = set(held_codes or ())
    items: list[dict] = []
    class_weights: dict[str, float] = {}
    buffer_codes: set[str] = set()

    if strategy_kind == "allocation":
        data = alloc_engine.compute_live_allocation(strategy_ref, capital=capital)
        for row in data["etf_rows"]:
            code = str(row["code"])
            qty = int(row["shares"])
            weight = float(row["weight"])
            bucket = _asset_bucket(code, "ETF")
            class_weights[bucket] = class_weights.get(bucket, 0.0) + weight
            items.append({
                "code": code,
                "name": str(row["name"]).strip(),
                "instrument_type": "ETF",
                "weight": weight,
                "close": float(row["close"]),
                "qty": qty,
                "note": f"目标权重 {weight * 100:.1f}%",
            })
        stock_w_total = float(data["stock_weight"])
        if stock_w_total > 0:
            class_weights["STOCK"] = class_weights.get("STOCK", 0.0) + stock_w_total
        for pick in data["stock_picks"]:
            code = str(pick["code"])
            weight = float(pick["total_weight"])
            items.append({
                "code": code,
                "name": str(pick["name"]).strip(),
                "instrument_type": "STOCK",
                "weight": weight,
                "close": float(pick["close"]),
                "qty": int(pick["shares"]),
                "note": f"穿透权重 {weight * 100:.2f}%（{'+'.join(pick['sources'])}）",
            })

    elif strategy_kind == "alpha_rule":
        res = alpha_rules.scan_rule(strategy_ref, day)
        top = res["top"]
        buf = res["buffer"]
        target_weight = float(res["target_weight"])
        capacity = int(res["params"]["top_k"])
        by_code: dict[str, dict] = {}
        for row in top + buf:
            by_code[str(row["code"])] = row
        buffer_codes = set(by_code.keys())

        if target_weight <= 0 or not top:
            chosen_codes: list[str] = []
        elif held_codes:
            # 缓冲区保留机制：已持仓且仍在 Top + 缓冲区内的股票优先保留，其余空位由 Top 递补
            kept = [c for c in by_code if c in held_codes][:capacity]
            for row in top:
                c = str(row["code"])
                if c not in kept and len(kept) < capacity:
                    kept.append(c)
            chosen_codes = kept
        else:
            chosen_codes = [str(row["code"]) for row in top[:capacity]]

        if chosen_codes:
            per_w = target_weight / len(chosen_codes)
            class_weights["STOCK"] = target_weight
            for code in chosen_codes:
                row = by_code[code]
                close = float(row["close"])
                qty = calc_buy_lots(code, "STOCK", close, capital * per_w)
                in_top = any(str(t["code"]) == code for t in top)
                items.append({
                    "code": code,
                    "name": str(row["name"]).strip(),
                    "instrument_type": "STOCK",
                    "weight": per_w,
                    "close": close,
                    "qty": qty,
                    "note": f"{'Top入选' if in_top else '缓冲区保留'} · 排名#{int(row['rank'])} · 目标权重 {per_w * 100:.1f}%",
                })

    elif strategy_kind == "five_core":
        merged: dict[str, dict] = {}
        per_rule_w = 1.0 / len(FIVE_CORE_RULE_IDS)
        for rid in FIVE_CORE_RULE_IDS:
            res = alpha_rules.scan_rule(rid, day)
            label = alpha_rules.ALPHA_RULES[rid]["short"]
            top = res["top"]
            if not top:
                continue
            each_w = per_rule_w / len(top)
            for row in top:
                code = str(row["code"])
                entry = merged.get(code)
                if entry is None:
                    merged[code] = {
                        "code": code,
                        "name": str(row["name"]).strip(),
                        "close": float(row["close"]),
                        "weight": each_w,
                        "sources": [label],
                    }
                else:
                    entry["weight"] += each_w
                    if label not in entry["sources"]:
                        entry["sources"].append(label)
        total_w = sum(x["weight"] for x in merged.values()) or 1.0
        class_weights["STOCK"] = 1.0
        for entry in sorted(merged.values(), key=lambda x: (-x["weight"], x["code"])):
            w = entry["weight"] / total_w
            qty = calc_buy_lots(entry["code"], "STOCK", entry["close"], capital * w)
            items.append({
                "code": entry["code"],
                "name": entry["name"],
                "instrument_type": "STOCK",
                "weight": w,
                "close": entry["close"],
                "qty": qty,
                "note": f"五项等权合成 {w * 100:.2f}%（{'+'.join(entry['sources'])}）",
            })

    elif strategy_kind == "nn_shadow":
        snap = json.loads(ADAPTIVE_ML_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        picks = snap["latest_picks"][strategy_ref]
        codes = [str(p["code"]) for p in picks]
        bars = load_bars_for_day(codes, day)
        per_w = 1.0 / len(picks) if picks else 0.0
        class_weights["STOCK"] = 1.0 if picks else 0.0
        for p in picks:
            code = str(p["code"])
            bar = bars.get(code)
            close = float(bar["close"]) if (bar and bar["close"]) else float(p["latest_close"])
            qty = calc_buy_lots(code, "STOCK", close, capital * per_w)
            items.append({
                "code": code,
                "name": str(p["name"]).strip(),
                "instrument_type": "STOCK",
                "weight": per_w,
                "close": close,
                "qty": qty,
                "note": f"三小神经 Top#{int(p['rank'])} · 等权 {per_w * 100:.1f}%",
            })
    else:
        raise ValueError(f"未知策略类型: {strategy_kind}")

    return {
        "items": items,
        "buffer_codes": buffer_codes,
        "class_weights": class_weights,
    }


def _queue_initial_orders(
    conn: sqlite3.Connection,
    account_id: str,
    strategy_kind: str,
    strategy_ref: str,
    opening_cash: float,
    start_day: date,
    target_provider: Callable | None = None,
) -> int:
    basket = (
        target_provider(strategy_kind, strategy_ref, opening_cash, start_day, set())
        if target_provider
        else compute_target_basket(strategy_kind, strategy_ref, opening_cash, start_day, set())
    )
    exec_day = next_trading_day("SSE", start_day).isoformat()
    signal_day = start_day.isoformat()
    now_iso = _now_iso()
    created = 0
    for item in basket["items"]:
        if item["qty"] <= 0:
            continue
        order_id = f"{account_id}:{signal_day}:BUY:{item['code']}"
        conn.execute(
            """INSERT OR IGNORE INTO port_paper_order
               (order_id, account_id, signal_day, exec_day, code, name, side, qty, status, reason, created_at)
               VALUES (?, ?, ?, ?, ?, ?, 'BUY', ?, 'PENDING', ?, ?)""",
            (
                order_id,
                account_id,
                signal_day,
                exec_day,
                item["code"],
                item["name"],
                int(item["qty"]),
                f"建仓委托 · {item['note']}",
                now_iso,
            ),
        )
        created += 1
    return created


def create_portfolio(
    account_id: str,
    name: str,
    category: str,
    strategy_kind: str,
    strategy_ref: str,
    opening_cash: float = DEFAULT_OPENING_CASH,
    rebalance_days: int = 20,
    band_threshold: float | None = None,
    start_day: date | None = None,
    db_path: Path | str | None = None,
    target_provider: Callable | None = None,
) -> dict:
    """幂等创建单个组合模拟账户，并在 `start_day` 写入起始净值与次一交易日开盘整手建仓委托。"""
    day = start_day or latest_bar_date()
    day_str = day.isoformat()
    now_iso = _now_iso()
    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        existing = conn.execute(
            "SELECT account_id FROM port_paper_account WHERE account_id = ?",
            (account_id,),
        ).fetchone()
        if existing:
            pending_cnt = conn.execute(
                "SELECT COUNT(*) FROM port_paper_order WHERE account_id = ? AND status = 'PENDING'",
                (account_id,),
            ).fetchone()[0]
            return {"account_id": account_id, "created": False, "orders_queued": pending_cnt}

        with conn:
            conn.execute(
                """INSERT INTO port_paper_account
                   (account_id, name, category, strategy_kind, strategy_ref, opening_cash, cash,
                    rebalance_days, band_threshold, status, start_day, current_day, last_rebal_day, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?)""",
                (
                    account_id,
                    name,
                    category,
                    strategy_kind,
                    strategy_ref,
                    float(opening_cash),
                    float(opening_cash),
                    int(rebalance_days),
                    None if band_threshold is None else float(band_threshold),
                    day_str,
                    day_str,
                    day_str,
                    now_iso,
                ),
            )
            conn.execute(
                """INSERT OR IGNORE INTO port_paper_nav
                   (account_id, trading_date, nav, cash, market_value, unit_nav)
                   VALUES (?, ?, ?, ?, 0.0, 1.0)""",
                (account_id, day_str, float(opening_cash), float(opening_cash)),
            )
            orders_queued = _queue_initial_orders(
                conn,
                account_id,
                strategy_kind,
                strategy_ref,
                float(opening_cash),
                day,
                target_provider=target_provider,
            )
    return {"account_id": account_id, "created": True, "orders_queued": orders_queued}


def ensure_default_portfolios(
    start_day: date | None = None,
    db_path: Path | str | None = None,
) -> list[dict]:
    """幂等建齐全部 18 套未淘汰策略 100 万前向模拟账户，并排好次日开盘建仓委托。"""
    day = start_day or latest_bar_date()
    results = []
    for spec in DEFAULT_PORTFOLIOS:
        res = create_portfolio(
            account_id=spec["account_id"],
            name=spec["name"],
            category=spec["category"],
            strategy_kind=spec["strategy_kind"],
            strategy_ref=spec["strategy_ref"],
            opening_cash=spec["opening_cash"],
            rebalance_days=spec["rebalance_days"],
            band_threshold=spec["band_threshold"],
            start_day=day,
            db_path=db_path,
        )
        results.append(res)
    return results


def create_custom_portfolio(
    strategy_kind: str,
    strategy_ref: str,
    opening_cash: float = DEFAULT_OPENING_CASH,
    name: str = "",
    rebalance_days: int | None = None,
    band_threshold: float | None = None,
    start_day: date | None = None,
    db_path: Path | str | None = None,
) -> dict:
    """工作台一键新建任意策略自定义模拟盘（支持全部 9 实证规则 + 9 跨资产方案 + 五项合成 + 小神经影子盘）。"""
    day = start_day or latest_bar_date()
    capital = max(50_000.0, float(opening_cash or DEFAULT_OPENING_CASH))

    if strategy_kind == "allocation":
        scheme = alloc_engine.SCHEMES[strategy_ref]
        auto_name = scheme["short"]
        category = "跨资产配置"
        default_rebal = 0 if strategy_ref == "core_band_rebal" else 20
        default_band = 0.05 if strategy_ref in ("core_band_rebal", "quadrant_permanent") else None
    elif strategy_kind == "alpha_rule":
        rule = alpha_rules.ALPHA_RULES[strategy_ref]
        auto_name = rule["name"]
        category = "实证选股"
        default_rebal = int(rule["defaults"].get("hold", 15))
        default_band = None
    elif strategy_kind == "five_core":
        auto_name = "五项基本面等权纯股组合"
        category = "合成与影子盘"
        default_rebal = 15
        default_band = None
    elif strategy_kind == "nn_shadow":
        auto_name = "三小神经网络12个月影子盘"
        category = "合成与影子盘"
        default_rebal = 20
        default_band = None
    else:
        raise ValueError(f"不支持的策略类型: {strategy_kind}")

    stamp = datetime.now(BJ).strftime("%m%d%H%M%S")
    account_id = f"PORT:custom:{strategy_ref}:{stamp}"
    final_name = (name or "").strip() or f"{auto_name}（自定义 {int(capital // 10000)}万）"
    return create_portfolio(
        account_id=account_id,
        name=final_name,
        category=category,
        strategy_kind=strategy_kind,
        strategy_ref=strategy_ref,
        opening_cash=capital,
        rebalance_days=default_rebal if rebalance_days is None else int(rebalance_days),
        band_threshold=default_band if band_threshold is None else band_threshold,
        start_day=day,
        db_path=db_path,
    )


def toggle_portfolio(account_id: str, db_path: Path | str | None = None) -> str:
    """一键暂停或恢复模拟账户。"""
    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        row = conn.execute(
            "SELECT status FROM port_paper_account WHERE account_id = ?",
            (account_id,),
        ).fetchone()
        if not row:
            raise KeyError(f"未找到模拟账户: {account_id}")
        new_status = "PAUSED" if row["status"] == "RUNNING" else "RUNNING"
        with conn:
            conn.execute(
                "UPDATE port_paper_account SET status = ? WHERE account_id = ?",
                (new_status, account_id),
            )
    return new_status


def _check_limit_blocked(side: str, bar: dict) -> str | None:
    """检查停牌、开盘一字涨停不买、开盘一字跌停不卖。"""
    if bar is None or bar.get("open") is None or bar.get("volume", 0) <= 0:
        return "停牌/无行情"
    prev_close = bar.get("prev_close")
    open_px = float(bar["open"])
    if prev_close is None or prev_close <= 0:
        return None
    inst_type = bar.get("instrument_type") or _instrument_type_of(bar["code"])
    lim = _limit_ratio(bar["code"], inst_type, bar)
    digits = 3 if inst_type == "ETF" else 2
    eps = 0.0005 if inst_type == "ETF" else 0.005
    upper = round(prev_close * (1.0 + lim), digits)
    lower = round(prev_close * (1.0 - lim), digits)
    if side == "BUY" and open_px >= upper - eps:
        return f"开盘涨停({open_px:.{digits}f}≥{upper:.{digits}f})无法买入"
    if side == "SELL" and open_px <= lower + eps:
        return f"开盘跌停({open_px:.{digits}f}≤{lower:.{digits}f})无法卖出"
    return None


def _should_rebalance(
    account: sqlite3.Row,
    positions: dict[str, dict],
    nav: float,
    day: date,
    target_class_weights: dict[str, float] | None,
) -> tuple[bool, str]:
    rebal_days = int(account["rebalance_days"] or 0)
    band = account["band_threshold"]
    last_rebal = date.fromisoformat(account["last_rebal_day"] or account["start_day"])

    if rebal_days > 0 and day > last_rebal:
        elapsed = len(trading_days_between("SSE", last_rebal, day)) - 1
        if elapsed >= rebal_days:
            return True, f"到达 {rebal_days} 交易日再平衡周期"

    if band is not None and float(band) > 0 and nav > 0 and target_class_weights:
        actual_buckets: dict[str, float] = {}
        for code, pos in positions.items():
            bucket = _asset_bucket(code, pos["instrument_type"])
            actual_buckets[bucket] = actual_buckets.get(bucket, 0.0) + pos["market_value"] / nav
        all_buckets = set(actual_buckets) | set(target_class_weights)
        worst_bucket = ""
        worst_drift = 0.0
        for b in all_buckets:
            drift = abs(actual_buckets.get(b, 0.0) - target_class_weights.get(b, 0.0))
            if drift > worst_drift:
                worst_drift = drift
                worst_bucket = b
        if worst_drift >= float(band):
            return True, f"偏离带触发（{worst_bucket} 偏离 {worst_drift * 100:.2f}% ≥ ±{float(band) * 100:.0f}%）"

    return False, ""


def step_portfolio(
    account_id: str,
    day: date,
    db_path: Path | str | None = None,
    bars_provider: Callable[[list[str], date], dict[str, dict]] | None = None,
    target_provider: Callable | None = None,
) -> dict:
    """推进单个组合模拟账户在交易日 `day` 的完整撮合、收盘估值与再平衡挂单闭环。"""
    day_str = day.isoformat()
    if not is_trading_day("SSE", day):
        return {"account_id": account_id, "trading_date": day_str, "status": "NON_TRADING_DAY"}

    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        acct = conn.execute(
            "SELECT * FROM port_paper_account WHERE account_id = ?",
            (account_id,),
        ).fetchone()
        if not acct:
            raise KeyError(f"未找到模拟账户: {account_id}")
        if acct["status"] != "RUNNING":
            return {"account_id": account_id, "trading_date": day_str, "status": "PAUSED"}
        if day_str < acct["start_day"]:
            return {"account_id": account_id, "trading_date": day_str, "status": "BEFORE_START"}

        already = conn.execute(
            "SELECT nav FROM port_paper_nav WHERE account_id = ? AND trading_date = ?",
            (account_id, day_str),
        ).fetchone()
        if already:
            return {
                "account_id": account_id,
                "trading_date": day_str,
                "status": "ALREADY_STEPPED",
                "nav": float(already["nav"]),
            }

        pending_rows = conn.execute(
            """SELECT * FROM port_paper_order
               WHERE account_id = ? AND status = 'PENDING' AND exec_day <= ?
               ORDER BY CASE side WHEN 'SELL' THEN 0 ELSE 1 END, order_id""",
            (account_id, day_str),
        ).fetchall()

        pos_rows = conn.execute(
            "SELECT * FROM port_paper_position WHERE account_id = ?",
            (account_id,),
        ).fetchall()
        positions: dict[str, dict] = {
            r["code"]: {
                "code": r["code"],
                "name": r["name"],
                "instrument_type": r["instrument_type"],
                "qty": int(r["qty"]),
                "avg_cost": float(r["avg_cost"]),
                "last_price": float(r["last_price"]),
                "market_value": float(r["market_value"]),
                "updated_day": r["updated_day"],
            }
            for r in pos_rows
            if int(r["qty"]) > 0
        }

        needed_codes = sorted({r["code"] for r in pending_rows} | set(positions.keys()))
        bars = bars_provider(needed_codes, day) if bars_provider else load_bars_for_day(needed_codes, day)
        next_day_str = next_trading_day("SSE", day).isoformat()

        cash = float(acct["cash"])
        filled_buys = 0
        filled_sells = 0
        blocked_count = 0
        total_fees = 0.0

        with conn:
            # ① 撮合当日可执行委托（已按先卖后买排序）
            for order in pending_rows:
                code = order["code"]
                side = order["side"]
                req_qty = int(order["qty"])
                bar = bars.get(code)
                block_reason = _check_limit_blocked(side, bar)
                if block_reason:
                    blocked_count += 1
                    conn.execute(
                        "UPDATE port_paper_order SET exec_day = ?, reason = ? WHERE order_id = ?",
                        (next_day_str, f"{day_str} {block_reason}，顺延次日", order["order_id"]),
                    )
                    continue

                open_px = float(bar["open"])
                inst_type = bar.get("instrument_type") or _instrument_type_of(code)
                sec_name = bar.get("name") or order["name"]

                if side == "SELL":
                    pos = positions.get(code)
                    if not pos or pos["qty"] <= 0:
                        conn.execute(
                            "UPDATE port_paper_order SET status = 'CANCELLED', reason = ? WHERE order_id = ?",
                            (f"{day_str} 无可卖持仓", order["order_id"]),
                        )
                        continue
                    exec_qty = min(req_qty, pos["qty"])
                    gross = exec_qty * open_px
                    fee = calc_fee(inst_type, "SELL", gross)
                    cash = round(cash + gross - fee, 2)
                    total_fees += fee
                    remain = pos["qty"] - exec_qty
                    if remain <= 0:
                        positions.pop(code, None)
                    else:
                        pos["qty"] = remain
                        pos["last_price"] = open_px
                        pos["market_value"] = round(remain * open_px, 2)
                        pos["updated_day"] = day_str
                    conn.execute(
                        """INSERT OR REPLACE INTO port_paper_fill
                           (fill_id, account_id, trading_date, code, name, side, qty, price, fee, reason)
                           VALUES (?, ?, ?, ?, ?, 'SELL', ?, ?, ?, ?)""",
                        (
                            f"FILL:{order['order_id']}:{day_str}",
                            account_id,
                            day_str,
                            code,
                            sec_name,
                            exec_qty,
                            open_px,
                            fee,
                            order["reason"],
                        ),
                    )
                    conn.execute(
                        "UPDATE port_paper_order SET status = 'FILLED' WHERE order_id = ?",
                        (order["order_id"],),
                    )
                    filled_sells += 1
                else:
                    fee_rate = ETF_FEE_RATE if inst_type == "ETF" else STOCK_BUY_FEE_RATE
                    need_cash = req_qty * open_px * (1.0 + fee_rate)
                    if need_cash <= cash + 1e-6:
                        exec_qty = req_qty
                    else:
                        max_gross = cash / (1.0 + fee_rate)
                        exec_qty = calc_buy_lots(code, inst_type, open_px, max_gross)
                    if exec_qty <= 0:
                        conn.execute(
                            "UPDATE port_paper_order SET status = 'CANCELLED', reason = ? WHERE order_id = ?",
                            (f"{day_str} 可用现金不足1手", order["order_id"]),
                        )
                        continue
                    gross = exec_qty * open_px
                    fee = calc_fee(inst_type, "BUY", gross)
                    if gross + fee > cash + 1e-6:
                        # 费用四舍五入极偶发差几分钱时减一手确保现金非负
                        step = 1 if (inst_type == "STOCK" and code.startswith("688")) else 100
                        exec_qty = max(0, exec_qty - step)
                        if inst_type == "STOCK" and code.startswith("688") and exec_qty < 200:
                            exec_qty = 0
                        if exec_qty <= 0:
                            conn.execute(
                                "UPDATE port_paper_order SET status = 'CANCELLED', reason = ? WHERE order_id = ?",
                                (f"{day_str} 可用现金不足1手(含费)", order["order_id"]),
                            )
                            continue
                        gross = exec_qty * open_px
                        fee = calc_fee(inst_type, "BUY", gross)

                    cash = round(cash - gross - fee, 2)
                    total_fees += fee
                    pos = positions.get(code)
                    if pos:
                        new_qty = pos["qty"] + exec_qty
                        total_cost = pos["qty"] * pos["avg_cost"] + gross + fee
                        pos["qty"] = new_qty
                        pos["avg_cost"] = round(total_cost / new_qty, 4)
                        pos["last_price"] = open_px
                        pos["market_value"] = round(new_qty * open_px, 2)
                        pos["updated_day"] = day_str
                    else:
                        positions[code] = {
                            "code": code,
                            "name": sec_name,
                            "instrument_type": inst_type,
                            "qty": exec_qty,
                            "avg_cost": round((gross + fee) / exec_qty, 4),
                            "last_price": open_px,
                            "market_value": round(exec_qty * open_px, 2),
                            "updated_day": day_str,
                        }
                    conn.execute(
                        """INSERT OR REPLACE INTO port_paper_fill
                           (fill_id, account_id, trading_date, code, name, side, qty, price, fee, reason)
                           VALUES (?, ?, ?, ?, ?, 'BUY', ?, ?, ?, ?)""",
                        (
                            f"FILL:{order['order_id']}:{day_str}",
                            account_id,
                            day_str,
                            code,
                            sec_name,
                            exec_qty,
                            open_px,
                            fee,
                            order["reason"],
                        ),
                    )
                    conn.execute(
                        "UPDATE port_paper_order SET status = 'FILLED' WHERE order_id = ?",
                        (order["order_id"],),
                    )
                    filled_buys += 1

            # ② 收盘价重估全部持仓并写净值
            conn.execute("DELETE FROM port_paper_position WHERE account_id = ?", (account_id,))
            total_mv = 0.0
            for code, pos in sorted(positions.items()):
                bar = bars.get(code)
                close_px = float(bar["close"]) if (bar and bar.get("close")) else pos["last_price"]
                pos["last_price"] = close_px
                pos["market_value"] = round(pos["qty"] * close_px, 2)
                pos["updated_day"] = day_str
                total_mv += pos["market_value"]
                conn.execute(
                    """INSERT INTO port_paper_position
                       (account_id, code, name, instrument_type, qty, avg_cost, last_price, market_value, updated_day)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        account_id,
                        pos["code"],
                        pos["name"],
                        pos["instrument_type"],
                        pos["qty"],
                        pos["avg_cost"],
                        pos["last_price"],
                        pos["market_value"],
                        pos["updated_day"],
                    ),
                )

            total_mv = round(total_mv, 2)
            nav = round(cash + total_mv, 2)
            unit_nav = round(nav / float(acct["opening_cash"]), 6)
            conn.execute(
                """INSERT OR REPLACE INTO port_paper_nav
                   (account_id, trading_date, nav, cash, market_value, unit_nav)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (account_id, day_str, nav, cash, total_mv, unit_nav),
            )
            conn.execute(
                "UPDATE port_paper_account SET cash = ?, current_day = ? WHERE account_id = ?",
                (cash, day_str, account_id),
            )

            # ③ 检查周期或偏离带再平衡，自动生成次一交易日差额委托（先卖超配/跌出缓冲区，再买低配/新入选）
            still_pending = conn.execute(
                "SELECT COUNT(*) FROM port_paper_order WHERE account_id = ? AND status = 'PENDING'",
                (account_id,),
            ).fetchone()[0]
            rebal_orders = 0
            rebal_reason = ""
            if still_pending == 0:
                need_band_check = acct["band_threshold"] is not None and float(acct["band_threshold"]) > 0
                pre_basket = None
                if need_band_check:
                    pre_basket = (
                        target_provider(acct["strategy_kind"], acct["strategy_ref"], nav, day, set(positions.keys()))
                        if target_provider
                        else compute_target_basket(
                            acct["strategy_kind"], acct["strategy_ref"], nav, day, set(positions.keys())
                        )
                    )
                trigger, rebal_reason = _should_rebalance(
                    acct,
                    positions,
                    nav,
                    day,
                    pre_basket["class_weights"] if pre_basket else None,
                )
                if trigger:
                    basket = pre_basket or (
                        target_provider(acct["strategy_kind"], acct["strategy_ref"], nav, day, set(positions.keys()))
                        if target_provider
                        else compute_target_basket(
                            acct["strategy_kind"], acct["strategy_ref"], nav, day, set(positions.keys())
                        )
                    )
                    target_map = {item["code"]: item for item in basket["items"] if item["qty"] > 0}
                    now_iso = _now_iso()
                    # 先生成卖出单（剔除/跌出缓冲区或超配减仓）
                    for code, pos in sorted(positions.items()):
                        tgt = target_map.get(code)
                        tgt_qty = tgt["qty"] if tgt else 0
                        sell_qty = calc_sell_diff_lots(code, pos["instrument_type"], pos["qty"], tgt_qty)
                        if sell_qty > 0:
                            why = f"{rebal_reason} · {'清仓(跌出目标/缓冲区)' if tgt_qty == 0 else '超配减仓'}"
                            conn.execute(
                                """INSERT OR IGNORE INTO port_paper_order
                                   (order_id, account_id, signal_day, exec_day, code, name, side, qty, status, reason, created_at)
                                   VALUES (?, ?, ?, ?, ?, ?, 'SELL', ?, 'PENDING', ?, ?)""",
                                (
                                    f"{account_id}:{day_str}:SELL:{code}",
                                    account_id,
                                    day_str,
                                    next_day_str,
                                    code,
                                    pos["name"],
                                    sell_qty,
                                    why,
                                    now_iso,
                                ),
                            )
                            rebal_orders += 1
                    # 再生成买入单（低配加仓或新入选建仓）
                    for code, tgt in sorted(target_map.items()):
                        held_qty = positions[code]["qty"] if code in positions else 0
                        diff = tgt["qty"] - held_qty
                        if diff <= 0:
                            continue
                        if tgt["instrument_type"] == "STOCK" and code.startswith("688"):
                            buy_qty = diff if diff >= 200 else 0
                        else:
                            buy_qty = (diff // 100) * 100
                        if buy_qty > 0:
                            why = f"{rebal_reason} · {'新入选建仓' if held_qty == 0 else '低配补仓'}"
                            conn.execute(
                                """INSERT OR IGNORE INTO port_paper_order
                                   (order_id, account_id, signal_day, exec_day, code, name, side, qty, status, reason, created_at)
                                   VALUES (?, ?, ?, ?, ?, ?, 'BUY', ?, 'PENDING', ?, ?)""",
                                (
                                    f"{account_id}:{day_str}:BUY:{code}",
                                    account_id,
                                    day_str,
                                    next_day_str,
                                    code,
                                    tgt["name"],
                                    buy_qty,
                                    why,
                                    now_iso,
                                ),
                            )
                            rebal_orders += 1
                    conn.execute(
                        "UPDATE port_paper_account SET last_rebal_day = ? WHERE account_id = ?",
                        (day_str, account_id),
                    )

        return {
            "account_id": account_id,
            "trading_date": day_str,
            "status": "OK",
            "filled_buys": filled_buys,
            "filled_sells": filled_sells,
            "blocked": blocked_count,
            "fees": round(total_fees, 2),
            "nav": nav,
            "cash": cash,
            "market_value": total_mv,
            "unit_nav": unit_nav,
            "rebal_orders": rebal_orders,
            "rebal_reason": rebal_reason,
        }


def step_all_portfolios(day: date | None = None, db_path: Path | str | None = None) -> list[dict]:
    """每日盘后统一推进全部运行中的组合模拟盘（同时确保默认 18 个账户均已建齐）。"""
    target_day = day or latest_bar_date()
    if not is_trading_day("SSE", target_day):
        return []
    ensure_default_portfolios(start_day=target_day, db_path=db_path)
    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        ids = [
            r["account_id"]
            for r in conn.execute(
                "SELECT account_id FROM port_paper_account WHERE status = 'RUNNING' ORDER BY rowid"
            ).fetchall()
        ]
    return [step_portfolio(aid, target_day, db_path=db_path) for aid in ids]


def list_portfolios(db_path: Path | str | None = None) -> list[dict]:
    """列出全部组合模拟账户及其最新净值、累计收益、持仓数、待执行委托数与成交数。"""
    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        accts = conn.execute("SELECT * FROM port_paper_account ORDER BY rowid").fetchall()
        pos_counts = dict(
            conn.execute(
                "SELECT account_id, COUNT(*) FROM port_paper_position WHERE qty > 0 GROUP BY account_id"
            ).fetchall()
        )
        pending_counts = dict(
            conn.execute(
                "SELECT account_id, COUNT(*) FROM port_paper_order WHERE status = 'PENDING' GROUP BY account_id"
            ).fetchall()
        )
        fill_counts = dict(
            conn.execute(
                "SELECT account_id, COUNT(*) FROM port_paper_fill GROUP BY account_id"
            ).fetchall()
        )
        latest_navs: dict[str, dict] = {}
        for row in conn.execute(
            """SELECT n.account_id, n.trading_date, n.nav, n.cash, n.market_value, n.unit_nav
               FROM port_paper_nav n
               JOIN (SELECT account_id, MAX(trading_date) AS mx FROM port_paper_nav GROUP BY account_id) m
                 ON n.account_id = m.account_id AND n.trading_date = m.mx"""
        ).fetchall():
            latest_navs[row["account_id"]] = dict(row)

    items = []
    for a in accts:
        aid = a["account_id"]
        opening = float(a["opening_cash"])
        nav_row = latest_navs.get(aid)
        ending_nav = float(nav_row["nav"]) if nav_row else float(a["cash"])
        mv = float(nav_row["market_value"]) if nav_row else 0.0
        cash = float(nav_row["cash"]) if nav_row else float(a["cash"])
        total_return = (ending_nav / opening - 1.0) if opening > 0 else 0.0
        is_default = aid in DEFAULT_ORDER_INDEX
        items.append({
            "account_id": aid,
            "name": a["name"],
            "category": a["category"],
            "strategy_kind": a["strategy_kind"],
            "strategy_ref": a["strategy_ref"],
            "opening_cash": opening,
            "cash": cash,
            "market_value": mv,
            "ending_nav": ending_nav,
            "unit_nav": float(nav_row["unit_nav"]) if nav_row else 1.0,
            "total_return": total_return,
            "position_ratio": (mv / ending_nav) if ending_nav > 0 else 0.0,
            "rebalance_days": int(a["rebalance_days"]),
            "band_threshold": a["band_threshold"],
            "status": a["status"],
            "start_day": a["start_day"],
            "current_day": a["current_day"],
            "last_rebal_day": a["last_rebal_day"],
            "created_at": a["created_at"],
            "position_count": int(pos_counts.get(aid, 0)),
            "pending_count": int(pending_counts.get(aid, 0)),
            "fill_count": int(fill_counts.get(aid, 0)),
            "is_default": is_default,
            "sort_key": (0, DEFAULT_ORDER_INDEX[aid]) if is_default else (1, a["created_at"]),
        })
    items.sort(key=lambda x: x["sort_key"])
    return items


def portfolio_detail(account_id: str, db_path: Path | str | None = None) -> dict | None:
    """读取单个组合模拟盘完整详情：账户、净值序列（含沪深300对照）、持仓、明日挂单、历史成交。"""
    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        acct = conn.execute(
            "SELECT * FROM port_paper_account WHERE account_id = ?",
            (account_id,),
        ).fetchone()
        if not acct:
            return None
        positions = [
            dict(r)
            for r in conn.execute(
                """SELECT * FROM port_paper_position
                   WHERE account_id = ? AND qty > 0
                   ORDER BY market_value DESC, code""",
                (account_id,),
            ).fetchall()
        ]
        pending_orders = [
            dict(r)
            for r in conn.execute(
                """SELECT * FROM port_paper_order
                   WHERE account_id = ? AND status = 'PENDING'
                   ORDER BY CASE side WHEN 'SELL' THEN 0 ELSE 1 END, exec_day, code""",
                (account_id,),
            ).fetchall()
        ]
        recent_fills = [
            dict(r)
            for r in conn.execute(
                """SELECT * FROM port_paper_fill
                   WHERE account_id = ?
                   ORDER BY trading_date DESC, rowid DESC
                   LIMIT 30""",
                (account_id,),
            ).fetchall()
        ]
        nav_rows = [
            dict(r)
            for r in conn.execute(
                """SELECT * FROM port_paper_nav
                   WHERE account_id = ?
                   ORDER BY trading_date""",
                (account_id,),
            ).fetchall()
        ]

    opening = float(acct["opening_cash"])
    last_nav = nav_rows[-1] if nav_rows else None
    ending_nav = float(last_nav["nav"]) if last_nav else float(acct["cash"])
    cash = float(last_nav["cash"]) if last_nav else float(acct["cash"])
    mv = float(last_nav["market_value"]) if last_nav else 0.0
    total_return = (ending_nav / opening - 1.0) if opening > 0 else 0.0

    # 为净值曲线补充同期沪深 300 基准归一化净值
    bench_map: dict[str, float] = {}
    if nav_rows:
        d0 = date.fromisoformat(nav_rows[0]["trading_date"])
        d1 = date.fromisoformat(nav_rows[-1]["trading_date"])
        idx = load_index_daily("000300", d0, d1)
        if not idx.empty:
            base = float(idx.iloc[0]["close"])
            if base > 0:
                bench_map = {
                    row["trading_date"].isoformat(): float(row["close"]) / base
                    for _, row in idx.iterrows()
                }

    nav_series = [
        {
            "date": r["trading_date"],
            "nav": float(r["nav"]),
            "cash": float(r["cash"]),
            "market_value": float(r["market_value"]),
            "normalized_nav": float(r["unit_nav"]),
            "benchmark_normalized": bench_map.get(r["trading_date"]),
        }
        for r in nav_rows
    ]

    for p in positions:
        cost_total = float(p["avg_cost"]) * int(p["qty"])
        mv_i = float(p["market_value"])
        pnl = mv_i - cost_total
        p["unrealized_pnl"] = round(pnl, 2)
        p["unrealized_pct"] = (pnl / cost_total) if cost_total > 0 else 0.0
        p["weight"] = (mv_i / ending_nav) if ending_nav > 0 else 0.0

    for o in pending_orders:
        o["instrument_type"] = _instrument_type_of(o["code"])

    buy_pending = sum(1 for o in pending_orders if o["side"] == "BUY")
    sell_pending = sum(1 for o in pending_orders if o["side"] == "SELL")

    return {
        "account": dict(acct),
        "ending_nav": ending_nav,
        "cash": cash,
        "market_value": mv,
        "total_return": total_return,
        "position_ratio": (mv / ending_nav) if ending_nav > 0 else 0.0,
        "holdings": positions,
        "pending_orders": pending_orders,
        "buy_pending_count": buy_pending,
        "sell_pending_count": sell_pending,
        "recent_fills": recent_fills,
        "nav_series": nav_series,
    }
