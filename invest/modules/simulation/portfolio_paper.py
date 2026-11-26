"""OPS-1 全量前向模拟交易引擎：覆盖 9 套跨资产配置 + 7 条实证单规则 + 五项基本面合成 + 三小神经网络影子盘。

独立表族 `port_paper_*` 存于 `业务.sqlite`（与旧短线 `strategy_*` 表族完全解耦）：
- port_paper_account : 模拟账户定义与最新资金/推进状态
- port_paper_position: 当前持仓明细（按收盘价逐日重估）
- port_paper_order   : 挂单队列（盘后生成，次一交易日开盘撮合）
- port_paper_fill    : 历史成交与真实交易费用明细
- port_paper_nav     : 逐日净值曲线（含单位净值）

真实 A 股撮合规则：
- 整手约束：主板/创业板/ETF 按 100 股（份）整手，科创板 688 开头 200 股起（超出 200 股按 1 股递增）；
- 撮合顺序：开盘价撮合，先卖后买；停牌/无成交、一字/开盘涨停不买、一字/开盘跌停不卖，只顺延被阻塞的那只证券并写明原因；
- 成交状态：足额 FILLED；资金或持仓不足只成交一部分记 PARTIAL（`filled_qty` 为已成股数，余量原因写进 reason），不再标成 FILLED；
- 交易费用：股票买 0.03%（佣金+过户费）、卖 0.08%（0.05% 印花税 + 0.03% 佣金）；ETF 买卖各 0.02%（免印花税）；
- 除权除息：除权日按前一日收盘持仓，现金红利当日入账、送转股入份额（成本不变），当日涨跌停参考价用除权后前收盘；
- 调仓触发：到达周期交易日数（如 10/15/20/60 交易日）或偏离带策略任一大类偏离目标权重 ≥ band_threshold（如 ±5%）；
- 日结口径：目标交易日全市场日线未落盘（股票/ETF 行数 < 1000）返回 NO_MARKET_DATA，不撮合、不写净值；
  已收盘但漏跑的交易日按日历顺序逐日补算，每个信号日只用该日及之前的数据（历史重放不读未来）。
"""
from __future__ import annotations

from contextlib import closing, contextmanager
import copy
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import threading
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
STOCK_BUY_FEE_RATE = 0.0003      # 0.03% 佣金 + 过户费（免五按比例口径，与 11 年回测及实盘指令单一致）
STOCK_SELL_FEE_RATE = 0.0008     # 0.05% 印花税 + 0.03% 佣金（免五按比例口径）
ETF_FEE_RATE = 0.0002            # 0.02% 佣金，免印花税（免五按比例口径）
MIN_COMMISSION = 5.0             # 传统券商单笔最低佣金 5 元对照口径（用于量化差异）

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
        "rebalance_days": 20,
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
        "name": "核卫平衡配置（月度再平衡）",
        "category": "跨资产配置",
        "strategy_kind": "allocation",
        "strategy_ref": "core_balanced",
        "opening_cash": DEFAULT_OPENING_CASH,
        "rebalance_days": 20,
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
        created_at TEXT NOT NULL,
        filled_qty INTEGER NOT NULL DEFAULT 0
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
    """CREATE TABLE IF NOT EXISTS port_paper_corp_action (
        account_id TEXT NOT NULL,
        code TEXT NOT NULL,
        ex_date TEXT NOT NULL,
        qty_before INTEGER NOT NULL,
        cash_per_share REAL NOT NULL,
        share_ratio REAL NOT NULL,
        cash_amount REAL NOT NULL,
        shares_added INTEGER NOT NULL,
        PRIMARY KEY (account_id, code, ex_date)
    )""",
)

_SEC_META_CACHE: dict[str, dict] | None = None

MIN_MARKET_ROWS = 1000   # 一个交易日的全市场日线至少这么多行，才算已落盘可结算
_READY_DAYS: set[date] = set()


def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(paths.BUSINESS_DB if db_path is None else db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    with conn:
        for sql in SCHEMA:
            conn.execute(sql)
        order_cols = {r[1] for r in conn.execute("PRAGMA table_info(port_paper_order)")}
        if "filled_qty" not in order_cols:   # 旧库补列：已有挂单默认 0 已成
            conn.execute("ALTER TABLE port_paper_order ADD COLUMN filled_qty INTEGER NOT NULL DEFAULT 0")


def _now_iso() -> str:
    return datetime.now(BJ).isoformat(timespec="seconds")


def market_day_rows(day: date) -> int:
    """本地全市场日线在 `day` 当天的行数（腾讯快照只落了零星几行时不算数）。"""
    path = paths.STD_ROOT / "daily_bars" / f"year={day.year}" / "part-000.parquet"
    if not path.exists():
        return 0
    with closing(duckdb.connect()) as db:
        return int(db.execute("SELECT COUNT(*) FROM read_parquet(?) WHERE trading_date = ?",
                              [str(path), day]).fetchone()[0])


def market_day_ready(day: date) -> bool:
    if day in _READY_DAYS:
        return True
    ready = market_day_rows(day) >= MIN_MARKET_ROWS
    if ready:
        _READY_DAYS.add(day)
    return ready


def latest_bar_date() -> date:
    """最近一个全市场日线已真正到账的交易日（行数 ≥ MIN_MARKET_ROWS）。"""
    for file in reversed(sorted((paths.STD_ROOT / "daily_bars").glob("year=*/*.parquet"))):
        with closing(duckdb.connect()) as db:
            last = db.execute(
                """SELECT MAX(trading_date) FROM
                   (SELECT trading_date FROM read_parquet(?) GROUP BY trading_date HAVING COUNT(*) >= ?)""",
                [str(file), MIN_MARKET_ROWS],
            ).fetchone()[0]
        if last is not None:
            return last if isinstance(last, date) else pd.Timestamp(last).date()
    raise RuntimeError(f"没有任何一天的全市场日线行数达到 {MIN_MARKET_ROWS}")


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
    """真实交易费（免五按比例口径）：股票买 0.03%、卖 0.08%（含 0.05% 印花税）；ETF 买卖各 0.02% 免印花税。

    注：与传统 A 股“单笔佣金不足 5 元按 5 元收”的最低佣金口径不同（差额可用 `calc_fee_min5_diff` 校验），
    模拟盘与 11 年回测及 `rebalance_diff` 均采用免五按比例口径。
    """
    if amount <= 0:
        return 0.0
    if instrument_type == "ETF":
        rate = ETF_FEE_RATE
    else:
        rate = STOCK_BUY_FEE_RATE if side == "BUY" else STOCK_SELL_FEE_RATE
    return round(amount * rate, 2)


def calc_fee_min5_diff(instrument_type: str, side: str, amount: float) -> float:
    """单笔成交若改按 A 股传统“佣金最低 5 元”口径，比免五按比例口径多出的佣金（元）。"""
    if amount <= 0:
        return 0.0
    if instrument_type == "ETF":
        comm = round(amount * ETF_FEE_RATE, 2)
    else:
        comm = round(amount * STOCK_BUY_FEE_RATE, 2)
    return round(max(0.0, MIN_COMMISSION - comm), 2)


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

    # 前收盘取最近一个有收盘价的交易日（停牌复牌日也能拿到停牌前的价格），回看一年
    lookback = day - timedelta(days=400)
    years = list(range(lookback.year, day.year + 1))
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
            [files, list(sid_to_code.keys()), lookback, day],
        ).df()

    if df.empty:
        return {}

    df["code"] = df["security_id"].map(sid_to_code)
    df["d"] = pd.to_datetime(df["trading_date"]).dt.date
    result: dict[str, dict] = {}
    for code, grp in df.groupby("code"):
        meta = meta_map[code]
        prev_rows = grp[(grp["d"] < day) & grp["close"].notna()]
        prev_close = float(prev_rows.iloc[-1]["close"]) if not prev_rows.empty else None
        prev_close_date = prev_rows.iloc[-1]["d"].isoformat() if not prev_rows.empty else None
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
                "prev_close_date": prev_close_date,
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
                "prev_close_date": prev_close_date,
                "open": float(row["open"]) if pd.notna(row["open"]) else None,
                "high": float(row["high"]) if pd.notna(row["high"]) else None,
                "low": float(row["low"]) if pd.notna(row["low"]) else None,
                "close": float(row["close"]) if pd.notna(row["close"]) else None,
                "volume": float(row["volume"]) if pd.notna(row["volume"]) else 0.0,
                "amount": float(row["amount"]) if pd.notna(row["amount"]) else 0.0,
            }
    return result


_ACTION_PRIORITY = {"sina": 0, "cninfo": 1, "eastmoney": 2}


def load_corporate_actions_for_day(codes: list[str] | set[str], day: date) -> dict[str, dict]:
    """`day` 当天除权除息的证券：{code: {cash_per_share, share_ratio}}（均为每股口径）。

    取已实施的现金红利、送股、转增；多个来源同一事件按 新浪 > 巨潮 > 东财 去重。
    配股要持有人另行出资，模拟盘不自动认购，不在这里处理。
    """
    meta_map = _security_meta_by_code()
    sid_to_code = {meta_map[c]["security_id"]: c for c in {str(c) for c in codes} if c in meta_map}
    if not sid_to_code:
        return {}
    with closing(duckdb.connect()) as db:
        df = db.execute(
            """SELECT security_id, action_type, cash_per_share, ratio_per_share, source
               FROM read_parquet(?)
               WHERE CAST(ex_date AS DATE) = ?
                 AND action_type IN ('CASH_DIVIDEND', 'BONUS_SHARE', 'TRANSFER_SHARE')
                 AND plan_status LIKE '实施%'
                 AND security_id IN (SELECT UNNEST(?))""",
            [str(paths.STD_ROOT / "corporate_actions" / "corporate_actions.parquet"), day, list(sid_to_code)],
        ).df()
    if df.empty:
        return {}
    df["priority"] = df["source"].map(_ACTION_PRIORITY).fillna(9)
    df = df.sort_values("priority", kind="stable").drop_duplicates(["security_id", "action_type"])
    out: dict[str, dict] = {}
    for row in df.itertuples(index=False):
        entry = out.setdefault(sid_to_code[row.security_id], {"cash_per_share": 0.0, "share_ratio": 0.0})
        if row.action_type == "CASH_DIVIDEND":
            entry["cash_per_share"] += float(row.cash_per_share) if pd.notna(row.cash_per_share) else 0.0
        else:
            entry["share_ratio"] += float(row.ratio_per_share) if pd.notna(row.ratio_per_share) else 0.0
    return {code: {key: round(value, 6) for key, value in ev.items()}
            for code, ev in out.items() if ev["cash_per_share"] > 0 or ev["share_ratio"] > 0}


def _ex_reference_close(bar: dict, event: dict) -> float:
    """除权除息参考价 = (前收盘 − 每股现金红利) ÷ (1 + 每股送转比例)，按交易所报价精度取整。"""
    digits = 3 if (bar.get("instrument_type") or _instrument_type_of(bar["code"])) == "ETF" else 2
    return round((bar["prev_close"] - event["cash_per_share"]) / (1.0 + event["share_ratio"]), digits)


_ASOF_LOCK = threading.RLock()
_ASOF_CACHE: dict = {}


def _asof_memo(key, build):
    """同一信号日 18 个账户共用一份点时快照；缓存很小，满了清空。"""
    if key not in _ASOF_CACHE:
        if len(_ASOF_CACHE) > 12:
            _ASOF_CACHE.clear()
        _ASOF_CACHE[key] = build()
    return _ASOF_CACHE[key]


def _etf_market_asof(day: date) -> dict:
    """`alloc_engine._load_recent_etfs` 的点时版：只用 `trading_date <= day` 的 ETF 日线。

    引擎自己的版本只读最新数据，历史重放会读到未来；引擎支持 as_of 后这里可整段删除。
    """
    sec = pd.read_parquet(paths.STD_ROOT / "securities" / "securities.parquet")
    sec = sec.sort_values("valid_from").drop_duplicates("security_id", keep="last")
    codes = [c for c, _, _, _ in alloc_engine.GLOBAL_ETFS]
    sub = sec[sec["code"].isin(codes) & sec["instrument_type"].eq("ETF")].set_index("code").reindex(codes)
    sid_to_code = dict(zip(sub["security_id"], sub.index))
    files = sorted(
        str(p) for p in (paths.STD_ROOT / "daily_bars").glob("year=*/*.parquet")
        if int(p.parent.name[5:]) <= day.year
    )[-3:]
    with closing(duckdb.connect(config={"threads": 4})) as db:
        df = db.execute(
            """SELECT security_id, trading_date, close, amount
               FROM read_parquet(?)
               WHERE security_id IN (SELECT UNNEST(?)) AND trading_date <= ?
               ORDER BY trading_date""",
            [files, list(sid_to_code.keys()), day],
        ).df()
    df["code"] = df["security_id"].map(sid_to_code)
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    piv = df.pivot_table(index="trading_date", columns="code", values="close", aggfunc="last").sort_index().ffill()
    latest_day = str(piv.index[-1].date())

    snap = {}
    for code, name, role, grp in alloc_engine.GLOBAL_ETFS:
        if code not in piv.columns:
            continue
        s = piv[code].dropna()
        if len(s) < 20:
            continue
        close = float(s.iloc[-1])
        ret20 = float(s.iloc[-1] / s.iloc[-21] - 1.0) if len(s) > 20 else 0.0
        ret60 = float(s.iloc[-1] / s.iloc[-61] - 1.0) if len(s) > 60 else 0.0
        vol60 = float(s.pct_change().tail(60).std())
        ma120 = float(s.tail(120).mean()) if len(s) >= 120 else float(s.mean())
        snap[code] = {
            "code": code, "name": name, "role": role, "group": grp,
            "close": close, "ret20": ret20, "ret60": ret60,
            "vol60": vol60, "ann_vol": vol60 * (252 ** 0.5), "ma120": ma120,
            "above_ma120": close >= ma120,
        }
    return {
        "as_of": latest_day,
        "etfs": snap,
        "hmm_regime": alloc_engine._compute_hmm_regime(piv, latest_day),
        "hrp_live": alloc_engine._compute_hrp_live(piv, snap, latest_day),
        "risk_gauge": alloc_engine._compute_risk_gauge(piv, latest_day),
    }


def adaptive_snapshot_asof(day: date) -> dict:
    """神经网络影子篮子的点时快照。

    快照里只有最近一次调仓篮子：调仓日晚于 `day` 就是未来信息，直接报错；
    调仓日不晚于 `day` 则沿用该篮子（`snapshot_meta` 写明沿用的调仓日），
    篮子里的 `latest_close` 换成 `day` 当日收盘，不带入快照制作日之后的价格。
    """
    snap = json.loads(ADAPTIVE_ML_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    rebal = date.fromisoformat(str(snap["as_of_rebal"]))
    if rebal > day:
        raise ValueError(f"神经篮子快照调仓日 {rebal} 晚于信号日 {day}，历史重放不得使用未来篮子")
    snap = copy.deepcopy(snap)
    close_day = date.fromisoformat(str(snap["as_of_close"]))
    if close_day != day:
        picks = [p for plist in snap["latest_picks"].values() for p in plist]
        bars = load_bars_for_day([str(p["code"]) for p in picks], day)
        for p in picks:
            bar = bars.get(str(p["code"]))
            px = bar["close"] if bar and bar.get("close") else (bar or {}).get("prev_close")
            if not px:
                raise ValueError(f"神经篮子 {p['code']} 在信号日 {day} 没有收盘价，无法点时估价")
            p["latest_close"] = float(px)
    snap["snapshot_meta"] = {
        "signal_day": day.isoformat(),
        "basket_rebalance_day": rebal.isoformat(),
        "carried": rebal != day,
        "snapshot_close_day": close_day.isoformat(),
    }
    return snap


@contextmanager
def _allocation_asof(day: date):
    """让 `alloc_engine.compute_live_allocation` 在 `day` 当天点时计算（只读 ≤ day 的数据）。

    引擎的 ETF 快照、五项篮子、神经篮子都读“最新”；这里在持锁期间换成点时版，退出即还原。
    """
    market = _asof_memo(("etf", day), lambda: _etf_market_asof(day))
    with _ASOF_LOCK:
        saved = (alloc_engine.cached, alloc_engine.scan_rule, alloc_engine._load_adaptive_snapshot)
        alloc_engine.cached = lambda key, ttl, fn: market if key == "alloc-etf-snap" else fn()
        alloc_engine.scan_rule = lambda rule_id, d=None: alpha_rules.scan_rule(rule_id, day)
        alloc_engine._load_adaptive_snapshot = lambda: _asof_memo(("nn", day), lambda: adaptive_snapshot_asof(day))
        try:
            yield
        finally:
            alloc_engine.cached, alloc_engine.scan_rule, alloc_engine._load_adaptive_snapshot = saved


def compute_target_basket(
    strategy_kind: str,
    strategy_ref: str,
    capital: float,
    day: date,
    held_codes: set[str] | None = None,
) -> dict:
    """计算策略在信号日 `day` 收盘的目标持仓篮子（整手股数、目标权重与大类权重）。

    `day` 就是信号日：只读 ≤ day 的数据，改动 day 之后的数据，目标逐项不变。
    返回里的 `signal_day` 与 `snapshot`（神经篮子沿用的调仓日、快照制作日）可用来对账。
    """
    held_codes = set(held_codes or ())
    items: list[dict] = []
    class_weights: dict[str, float] = {}
    buffer_codes: set[str] = set()
    snapshot_meta: dict = {}

    if strategy_kind == "allocation":
        with _allocation_asof(day):
            data = alloc_engine.compute_live_allocation(strategy_ref, capital=capital)
        if data["has_nn_sleeve"]:
            snapshot_meta = _asof_memo(("nn", day), lambda: adaptive_snapshot_asof(day))["snapshot_meta"]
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
        snap = _asof_memo(("nn", day), lambda: adaptive_snapshot_asof(day))
        snapshot_meta = snap["snapshot_meta"]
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
        "signal_day": day.isoformat(),
        "snapshot": snapshot_meta,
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
                f"建仓委托 · {item['note']}{_snapshot_note(basket)}",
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
    target_provider: Callable | None = None,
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
            target_provider=target_provider,
        )
        results.append(res)
    # 对齐既有默认账户的命名与轮动周期配置（不动资金、净值、持仓与挂单）
    with closing(_connect(db_path)) as conn:
        with conn:
            for spec in DEFAULT_PORTFOLIOS:
                conn.execute(
                    """UPDATE port_paper_account
                       SET name = ?, rebalance_days = ?, band_threshold = ?
                       WHERE account_id = ?
                         AND (name != ? OR rebalance_days != ? OR COALESCE(band_threshold, -1.0) != ?)""",
                    (
                        spec["name"],
                        int(spec["rebalance_days"]),
                        spec["band_threshold"],
                        spec["account_id"],
                        spec["name"],
                        int(spec["rebalance_days"]),
                        -1.0 if spec["band_threshold"] is None else float(spec["band_threshold"]),
                    ),
                )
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
        default_rebal = 20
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
    """检查停牌、无参考价、开盘一字涨停不买、开盘一字跌停不卖。

    `bar["prev_close"]` 应已是除权除息后的参考价；复牌首日取停牌前最后收盘价，
    连参考价都没有（新上市首日或行情缺失）就不撮合，等有参考价再成交。
    """
    if bar is None or bar.get("open") is None or bar.get("volume", 0) <= 0:
        return "停牌/无行情"
    prev_close = bar.get("prev_close")
    open_px = float(bar["open"])
    if prev_close is None or prev_close <= 0:
        return "无前收盘参考价（新上市首日或行情缺失），无法判定涨跌停"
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
) -> tuple[bool, str, str]:
    """判定是否触发再平衡，返回 `(是否触发, 模式 'full'|'stock_only'|'', 原因)`。

    - 偏离带模式：按**可投资持仓市值合计**（剔除整手取整残留现金）计算各大类内部相对权重，
      防止因 100 万整手取整留下约 6.76% 现金余款导致每日高频误触发再平衡；
    - 兼有偏离带与定期周期（如 `core_band_rebal`）时：未破偏离带但到达定期周期，
      只对股票仓内部按实证规则轮动（`stock_only`），ETF 大类仓位保持不动。
    """
    rebal_days = int(account["rebalance_days"] or 0)
    if account["account_id"] == "PORT:core_band_rebal" and rebal_days == 0:
        rebal_days = 20
    band = account["band_threshold"]
    last_rebal = date.fromisoformat(account["last_rebal_day"] or account["start_day"])
    total_mv = sum(pos["market_value"] for pos in positions.values())

    if band is not None and float(band) > 0 and nav > 0 and target_class_weights:
        denom = total_mv if total_mv > 0 else nav
        actual_buckets: dict[str, float] = {}
        for code, pos in positions.items():
            bucket = _asset_bucket(code, pos["instrument_type"])
            actual_buckets[bucket] = actual_buckets.get(bucket, 0.0) + pos["market_value"] / denom
        all_buckets = set(actual_buckets) | set(target_class_weights)
        worst_bucket = ""
        worst_drift = 0.0
        for b in all_buckets:
            drift = abs(actual_buckets.get(b, 0.0) - target_class_weights.get(b, 0.0))
            if drift > worst_drift:
                worst_drift = drift
                worst_bucket = b
        if worst_drift >= float(band):
            return True, "full", (
                f"偏离带触发（{worst_bucket} 占持仓 {actual_buckets.get(worst_bucket, 0.0) * 100:.2f}% "
                f"vs 目标 {target_class_weights.get(worst_bucket, 0.0) * 100:.2f}%，"
                f"偏离 {worst_drift * 100:.2f}% ≥ ±{float(band) * 100:.0f}%）"
            )

    if rebal_days > 0 and day > last_rebal:
        elapsed = len(trading_days_between("SSE", last_rebal, day)) - 1
        if elapsed >= rebal_days:
            if band is not None and float(band) > 0 and target_class_weights and "STOCK" in target_class_weights:
                return True, "stock_only", f"股票仓到达 {rebal_days} 交易日轮动周期（大类未破偏离带，ETF 保持不动）"
            return True, "full", f"到达 {rebal_days} 交易日再平衡周期"

    return False, "", ""


def _snapshot_note(basket: dict) -> str:
    snap = basket.get("snapshot") or {}
    if not snap:
        return ""
    return f" · {'沿用' if snap['carried'] else '当期'}{snap['basket_rebalance_day']}调仓篮子（信号日 {snap['signal_day']}）"


def _affordable_buy_qty(code: str, inst_type: str, price: float, req_qty: int, cash: float) -> int:
    """现金能买到的股数（不超过委托数，含手续费，按整手取整）。"""
    fee_rate = ETF_FEE_RATE if inst_type == "ETF" else STOCK_BUY_FEE_RATE
    if req_qty * price * (1.0 + fee_rate) <= cash + 1e-6:
        qty = req_qty
    else:
        qty = min(req_qty, calc_buy_lots(code, inst_type, price, cash / (1.0 + fee_rate)))
    star = inst_type == "STOCK" and code.startswith("688")
    while qty > 0 and qty * price + calc_fee(inst_type, "BUY", qty * price) > cash + 1e-6:
        qty -= 1 if star else 100   # 费用四舍五入差几分钱时少买一手，保证现金非负
        if star and qty < 200:
            qty = 0
    return max(qty, 0)


def _advance_one_day(
    conn: sqlite3.Connection,
    account_id: str,
    day: date,
    bars_provider: Callable[[list[str], date], dict[str, dict]] | None,
    target_provider: Callable | None,
    actions_provider: Callable[[list[str], date], dict[str, dict]] | None,
) -> dict:
    """推进账户一个已确认行情到账的交易日：除权除息 → 撮合 → 收盘估值写净值 → 触发再平衡挂单。"""
    day_str = day.isoformat()
    acct = conn.execute("SELECT * FROM port_paper_account WHERE account_id = ?", (account_id,)).fetchone()
    pending_rows = conn.execute(
        """SELECT * FROM port_paper_order
           WHERE account_id = ? AND status = 'PENDING' AND exec_day <= ?
           ORDER BY CASE side WHEN 'SELL' THEN 0 ELSE 1 END, order_id""",
        (account_id, day_str),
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
        for r in conn.execute("SELECT * FROM port_paper_position WHERE account_id = ?", (account_id,)).fetchall()
        if int(r["qty"]) > 0
    }

    needed_codes = sorted({r["code"] for r in pending_rows} | set(positions.keys()))
    bars = bars_provider(needed_codes, day) if bars_provider else load_bars_for_day(needed_codes, day)
    bars = {code: dict(bar) for code, bar in bars.items()}   # 复权改价只作用于本次撮合，不污染调用方的行情
    events = (actions_provider or load_corporate_actions_for_day)(needed_codes, day) if needed_codes else {}
    for code, event in events.items():   # 涨跌停与参考价按除权除息后的前收盘校验
        bar = bars.get(code)
        if bar and bar.get("prev_close"):
            bar["prev_close_raw"] = bar["prev_close"]
            bar["prev_close"] = _ex_reference_close(bar, event)
    next_day_str = next_trading_day("SSE", day).isoformat()

    cash = float(acct["cash"])
    filled_buys = filled_sells = blocked_count = partial_count = cancelled_count = 0
    total_fees = fees_min5_diff = dividend_cash = 0.0
    shares_added_total = 0

    def defer(order, why: str) -> None:
        conn.execute(
            "UPDATE port_paper_order SET exec_day = ?, reason = ? WHERE order_id = ?",
            (next_day_str, f"{day_str} {why}，顺延次日", order["order_id"]),
        )

    def settle(order, exec_qty: int, why: str) -> str:
        req_qty = int(order["qty"])
        status = "FILLED" if exec_qty >= req_qty else "PARTIAL"
        reason = order["reason"] if status == "FILLED" else (
            f"{order['reason']} | {day_str} 部分成交 {exec_qty}/{req_qty}，余 {req_qty - exec_qty} 未成：{why}")
        conn.execute(
            "UPDATE port_paper_order SET status = ?, filled_qty = ?, reason = ? WHERE order_id = ?",
            (status, exec_qty, reason, order["order_id"]),
        )
        return status

    with conn:
        # ⓪ 除权日按前一日收盘持仓：现金红利入现金，送转股入份额（总成本不变，均价摊薄）
        for code, event in sorted(events.items()):
            pos = positions.get(code)
            if not pos:
                continue
            qty0 = pos["qty"]
            cash_amount = round(qty0 * event["cash_per_share"], 2)
            added = int(qty0 * event["share_ratio"] + 1e-9)
            cash = round(cash + cash_amount, 2)
            if added:
                pos["avg_cost"] = round(qty0 * pos["avg_cost"] / (qty0 + added), 4)
                pos["qty"] = qty0 + added
            dividend_cash += cash_amount
            shares_added_total += added
            conn.execute(
                """INSERT INTO port_paper_corp_action
                   (account_id, code, ex_date, qty_before, cash_per_share, share_ratio, cash_amount, shares_added)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (account_id, code, day_str, qty0, event["cash_per_share"], event["share_ratio"], cash_amount, added),
            )

        # ① 撮合当日可执行委托（先卖后买）；只顺延被阻塞的那只证券，其余照常成交
        blocked_sells: list[str] = []
        for order in pending_rows:
            code = order["code"]
            side = order["side"]
            req_qty = int(order["qty"])
            bar = bars.get(code)
            block_reason = _check_limit_blocked(side, bar)
            if block_reason:
                blocked_count += 1
                if side == "SELL":
                    blocked_sells.append(code)
                defer(order, f"{block_reason}")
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
                    cancelled_count += 1
                    continue
                exec_qty = min(req_qty, pos["qty"])
                gross = exec_qty * open_px
                fee = calc_fee(inst_type, "SELL", gross)
                cash = round(cash + gross - fee, 2)
                total_fees += fee
                fees_min5_diff += calc_fee_min5_diff(inst_type, "SELL", gross)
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
                    (f"FILL:{order['order_id']}:{day_str}", account_id, day_str, code, sec_name,
                     exec_qty, open_px, fee, order["reason"]),
                )
                if settle(order, exec_qty, "持仓不足") == "PARTIAL":
                    partial_count += 1
                filled_sells += 1
            else:
                exec_qty = _affordable_buy_qty(code, inst_type, open_px, req_qty, cash)
                if exec_qty < req_qty and blocked_sells:
                    blocked_count += 1
                    defer(order, f"卖出款待回笼（{','.join(blocked_sells)} 被阻塞，现金仅够 {exec_qty}/{req_qty}）")
                    continue
                if exec_qty <= 0:
                    conn.execute(
                        "UPDATE port_paper_order SET status = 'CANCELLED', reason = ? WHERE order_id = ?",
                        (f"{day_str} 可用现金不足1手", order["order_id"]),
                    )
                    cancelled_count += 1
                    continue
                gross = exec_qty * open_px
                fee = calc_fee(inst_type, "BUY", gross)
                cash = round(cash - gross - fee, 2)
                total_fees += fee
                fees_min5_diff += calc_fee_min5_diff(inst_type, "BUY", gross)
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
                    (f"FILL:{order['order_id']}:{day_str}", account_id, day_str, code, sec_name,
                     exec_qty, open_px, fee, order["reason"]),
                )
                if settle(order, exec_qty, "可用现金不足") == "PARTIAL":
                    partial_count += 1
                filled_buys += 1

        # ② 收盘价重估全部持仓并写净值（当日停牌用最后已知价；除权日停牌用除权参考价）
        conn.execute("DELETE FROM port_paper_position WHERE account_id = ?", (account_id,))
        total_mv = 0.0
        for code, pos in sorted(positions.items()):
            bar = bars.get(code)
            if bar and bar.get("close"):
                close_px = float(bar["close"])
            elif code in events and bar and bar.get("prev_close"):
                close_px = float(bar["prev_close"])
            else:
                close_px = pos["last_price"]
            pos["last_price"] = close_px
            pos["market_value"] = round(pos["qty"] * close_px, 2)
            pos["updated_day"] = day_str
            total_mv += pos["market_value"]
            conn.execute(
                """INSERT INTO port_paper_position
                   (account_id, code, name, instrument_type, qty, avg_cost, last_price, market_value, updated_day)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (account_id, pos["code"], pos["name"], pos["instrument_type"], pos["qty"],
                 pos["avg_cost"], pos["last_price"], pos["market_value"], pos["updated_day"]),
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

        # ③ 周期或偏离带触发再平衡：生成次一交易日差额委托（先卖超配/跌出缓冲区，再买低配/新入选）。
        # 仍有被阻塞挂单的证券不再重复下单，其余证券照常调仓。
        blocked_codes = {
            r[0] for r in conn.execute(
                "SELECT code FROM port_paper_order WHERE account_id = ? AND status = 'PENDING'", (account_id,))
        }
        rebal_orders = 0
        rebal_reason = ""
        snapshot_meta: dict = {}

        def basket_for(cap: float = nav):
            provider = target_provider or compute_target_basket
            return provider(acct["strategy_kind"], acct["strategy_ref"], cap, day, set(positions.keys()))

        need_band_check = acct["band_threshold"] is not None and float(acct["band_threshold"]) > 0
        pre_basket = basket_for() if need_band_check else None
        trigger, rebal_mode, rebal_reason = _should_rebalance(
            acct, positions, nav, day, pre_basket["class_weights"] if pre_basket else None)
        if trigger:
            basket = pre_basket or basket_for()
            if rebal_mode == "stock_only":
                stock_mv = sum(p["market_value"] for p in positions.values() if p["instrument_type"] == "STOCK")
                stock_target_w = (basket["class_weights"].get("STOCK") or 0.0)
                if stock_mv > 0 and stock_target_w > 0:
                    # 仅按当前股票仓实有市值（不改变大类配置比例）重算股票仓内部整手目标
                    basket = basket_for(stock_mv / stock_target_w)
            snapshot_meta = basket.get("snapshot") or {}
            note = _snapshot_note(basket)
            target_map = {
                item["code"]: item for item in basket["items"]
                if item["qty"] > 0 and (rebal_mode != "stock_only" or item["instrument_type"] == "STOCK")
            }
            now_iso = _now_iso()
            for code, pos in sorted(positions.items()):
                if code in blocked_codes:
                    continue
                if rebal_mode == "stock_only" and pos["instrument_type"] != "STOCK":
                    continue
                tgt = target_map.get(code)
                tgt_qty = tgt["qty"] if tgt else 0
                sell_qty = calc_sell_diff_lots(code, pos["instrument_type"], pos["qty"], tgt_qty)
                if sell_qty > 0:
                    why = f"{rebal_reason} · {'清仓(跌出目标/缓冲区)' if tgt_qty == 0 else '超配减仓'}{note}"
                    conn.execute(
                        """INSERT OR IGNORE INTO port_paper_order
                           (order_id, account_id, signal_day, exec_day, code, name, side, qty, status, reason, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, 'SELL', ?, 'PENDING', ?, ?)""",
                        (f"{account_id}:{day_str}:SELL:{code}", account_id, day_str, next_day_str,
                         code, pos["name"], sell_qty, why, now_iso),
                    )
                    rebal_orders += 1
            for code, tgt in sorted(target_map.items()):
                if code in blocked_codes:
                    continue
                held_qty = positions[code]["qty"] if code in positions else 0
                diff = tgt["qty"] - held_qty
                if diff <= 0:
                    continue
                if tgt["instrument_type"] == "STOCK" and code.startswith("688"):
                    buy_qty = diff if diff >= 200 else 0
                else:
                    buy_qty = (diff // 100) * 100
                if buy_qty > 0:
                    why = f"{rebal_reason} · {'新入选建仓' if held_qty == 0 else '低配补仓'}{note}"
                    conn.execute(
                        """INSERT OR IGNORE INTO port_paper_order
                           (order_id, account_id, signal_day, exec_day, code, name, side, qty, status, reason, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, 'BUY', ?, 'PENDING', ?, ?)""",
                        (f"{account_id}:{day_str}:BUY:{code}", account_id, day_str, next_day_str,
                         code, tgt["name"], buy_qty, why, now_iso),
                    )
                    rebal_orders += 1
            conn.execute(
                "UPDATE port_paper_account SET last_rebal_day = ? WHERE account_id = ?", (day_str, account_id))

    return {
        "account_id": account_id,
        "trading_date": day_str,
        "status": "OK",
        "filled_buys": filled_buys,
        "filled_sells": filled_sells,
        "partial": partial_count,
        "cancelled": cancelled_count,
        "blocked": blocked_count,
        "dividend_cash": round(dividend_cash, 2),
        "shares_added": shares_added_total,
        "fees": round(total_fees, 2),
        "fees_min5_diff": round(fees_min5_diff, 2),
        "nav": nav,
        "cash": cash,
        "market_value": total_mv,
        "unit_nav": unit_nav,
        "rebal_orders": rebal_orders,
        "rebal_reason": rebal_reason,
        "signal_day": day_str,
        "snapshot": snapshot_meta,
    }


def step_portfolio(
    account_id: str,
    day: date,
    db_path: Path | str | None = None,
    bars_provider: Callable[[list[str], date], dict[str, dict]] | None = None,
    target_provider: Callable | None = None,
    ready_provider: Callable[[date], bool] | None = None,
    actions_provider: Callable[[list[str], date], dict[str, dict]] | None = None,
) -> dict:
    """推进单个组合模拟账户到交易日 `day`。

    账户 `current_day` 之后到 `day` 之间所有已收盘的交易日按日历顺序逐日补算（每天各用当天的行情和信号）；
    任何一天全市场日线没到账就停在那天，返回 NO_MARKET_DATA，不撮合、不写净值、不顺延委托。
    """
    day_str = day.isoformat()
    if not is_trading_day("SSE", day):
        return {"account_id": account_id, "trading_date": day_str, "status": "NON_TRADING_DAY"}

    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        acct = conn.execute("SELECT * FROM port_paper_account WHERE account_id = ?", (account_id,)).fetchone()
        if not acct:
            raise KeyError(f"未找到模拟账户: {account_id}")
        if acct["status"] != "RUNNING":
            return {"account_id": account_id, "trading_date": day_str, "status": "PAUSED"}
        if day_str < acct["start_day"]:
            return {"account_id": account_id, "trading_date": day_str, "status": "BEFORE_START"}

        current = date.fromisoformat(acct["current_day"] or acct["start_day"])
        if day <= current:
            already = conn.execute(
                "SELECT nav FROM port_paper_nav WHERE account_id = ? AND trading_date = ?", (account_id, day_str),
            ).fetchone()
            if already:
                return {"account_id": account_id, "trading_date": day_str, "status": "ALREADY_STEPPED",
                        "nav": float(already["nav"])}
            return {"account_id": account_id, "trading_date": day_str, "status": "BEFORE_CURRENT_DAY",
                    "current_day": current.isoformat()}

        ready = ready_provider or market_day_ready
        results: list[dict] = []
        for d in trading_days_between("SSE", current + timedelta(days=1), day):
            if not ready(d):
                return {
                    "account_id": account_id,
                    "trading_date": d.isoformat(),
                    "requested_day": day_str,
                    "status": "NO_MARKET_DATA",
                    "stepped_days": [r["trading_date"] for r in results],
                    "message": f"{d.isoformat()} 全市场日线未落盘（不足 {MIN_MARKET_ROWS} 行）："
                               "未撮合、未写净值，委托仍停在原执行日",
                }
            results.append(_advance_one_day(conn, account_id, d, bars_provider, target_provider, actions_provider))

    last = results[-1]
    totals = {key: sum(r[key] for r in results)
              for key in ("filled_buys", "filled_sells", "partial", "cancelled", "blocked", "shares_added", "rebal_orders")}
    return {**last, **totals,
            "fees": round(sum(r["fees"] for r in results), 2),
            "fees_min5_diff": round(sum(r["fees_min5_diff"] for r in results), 2),
            "dividend_cash": round(sum(r["dividend_cash"] for r in results), 2),
            "stepped_days": [r["trading_date"] for r in results]}


def step_all_portfolios(
    day: date | None = None,
    db_path: Path | str | None = None,
    bars_provider: Callable[[list[str], date], dict[str, dict]] | None = None,
    target_provider: Callable | None = None,
    ready_provider: Callable[[date], bool] | None = None,
    actions_provider: Callable[[list[str], date], dict[str, dict]] | None = None,
) -> list[dict]:
    """每日盘后统一推进全部运行中的组合模拟盘；目标日行情到账才补建默认 18 个账户。"""
    target_day = day or latest_bar_date()
    if not is_trading_day("SSE", target_day):
        return []
    if (ready_provider or market_day_ready)(target_day):
        ensure_default_portfolios(start_day=target_day, db_path=db_path, target_provider=target_provider)
    with closing(_connect(db_path)) as conn:
        init_schema(conn)
        ids = [
            r["account_id"]
            for r in conn.execute(
                "SELECT account_id FROM port_paper_account WHERE status = 'RUNNING' ORDER BY rowid"
            ).fetchall()
        ]
    return [
        step_portfolio(aid, target_day, db_path=db_path, bars_provider=bars_provider,
                       target_provider=target_provider, ready_provider=ready_provider,
                       actions_provider=actions_provider)
        for aid in ids
    ]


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
        partial_orders = [
            dict(r)
            for r in conn.execute(
                """SELECT * FROM port_paper_order
                   WHERE account_id = ? AND status = 'PARTIAL'
                   ORDER BY exec_day DESC, order_id LIMIT 20""",
                (account_id,),
            ).fetchall()
        ]
        corp_actions = [
            dict(r)
            for r in conn.execute(
                """SELECT * FROM port_paper_corp_action
                   WHERE account_id = ? ORDER BY ex_date DESC, code LIMIT 20""",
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
        "partial_orders": partial_orders,
        "corp_actions": corp_actions,
        "nav_series": nav_series,
    }
