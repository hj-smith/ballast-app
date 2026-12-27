"""实盘差额调仓指令单引擎：多真实账户分户闭合、可卖与停牌门禁、A 股整手与双费率口径、定投不卖与风控预警。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_DOWN
import json
import math
import re
import sqlite3
import threading
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

from invest.app.kit import cached, cached_sig, db_sig, file_sig
from invest.modules.allocation import engine as alloc_engine
from invest.modules.allocation import stock_concise
from invest.modules.allocation.lots import domestic_qty, sell_qty as domestic_sell_qty
from invest.modules.data import classify_asset_sleeve, latest_asset_price
from invest.modules.data.etf_premium import CROSS_BORDER_ETFS, etf_quote, is_cross_border_etf, last_closed_session
from invest.modules.imports.staging import qty_of
from invest.modules.screening import alpha_rules
from invest.platform.calendar.trading_calendar import next_trading_day
from invest.platform.runtime import paths

_ALLOC_WARM_LOCK = threading.Lock()
BJ = timezone(timedelta(hours=8))

# A 股真实交易费率（免五比例 vs 传统单笔最低 5 元佣金）
STOCK_BUY_COMMISSION_RATE = 0.0003   # 股票买入：0.03%（佣金 + 过户费）
STOCK_STAMP_DUTY_RATE = 0.0005       # 股票卖出：0.05%（印花税，仅卖出收取）
STOCK_SELL_TOTAL_RATE = 0.0008       # 股票卖出合计：0.08%
ETF_FEE_RATE = 0.0002                # 场内 ETF 买卖双向：0.02%（免印花税）
CB_FEE_RATE = 0.0001                 # 场内可转债买卖双向：0.01%（免印花税，10 张/手）
MIN_COMMISSION = 5.0                 # 传统券商单笔最低佣金 5 元
LOW_LIQUIDITY_AMT20 = 50_000_000.0   # 20 日均成交额低于 5,000 万元提示低流动性
CROSS_BORDER_PREMIUM_ALERT = 0.02    # 跨境 ETF 实时溢价率 > 2% 标红提醒
CROSS_BORDER_PREMIUM_BLOCK = 0.05    # 跨境 ETF 实时溢价率 > 5% 熔断暂停追高买入

LOW_LOT_OTC_HINTS = {
    "BOND": "场外债券基金（如 001512 易方达中债3-5年国债联接）",
    "GOLD": "场外黄金联接（如 000216 华安黄金ETF联接A）",
    "US_EQ": "场外美股联接（如 000834 / 017641）",
    "STOCK": "场外红利增强/联接基金（/allocation?mode=otc）",
}

FIVE_CORE_RULE_IDS = (
    "lowvol_cash_large@1",
    "lowturn_fcf_dividend@1",
    "dividend_lowvol_hold@1",
    "gross_quality_accrual@1",
    "fscore_deep_value@1",
)

ALPHA_RULE_ORDER = (
    "allsec_int30@1",
    "lowturn_fcf_dividend@1",
    "gross_quality_accrual@1",
    "fscore_deep_value@1",
    "lowvol_cash_large@1",
    "lowvol_cash_sectorcap@1",
    "dividend_lowvol_smooth@1",
    "dividend_lowvol_hold@1",
    "pv_lowvol_steady@1",
    "vcp_breadth_breakout@1",
)

DEFAULT_STRATEGY = f"alloc:{alloc_engine.DEFAULT_SCHEME}"
DEFAULT_ROTATE_STOCKS = True
DEFAULT_TRANCHES = 1
DEFAULT_KEEP_CAP = 0.0
DEFAULT_MAX_STOCKS = 0
DEFAULT_MANUAL_HOLDINGS = "518880 10000\n600036 2000"
DEFAULT_MANUAL_CASH = 100_000.0
DEFAULT_MIN_TRADE_PCT = 0.0
DEFAULT_CB_SLEEVE_MODE = "off"
CB_SLEEVE_MODES = {
    "off": "不启用（保持原方案）",
    "temp_adaptive": "温度自适应（低估配 10%～25%，高估自动 0%）",
    "fixed_15": "稳健固定 15%（压回撤，始终配置双低可转债）",
}
INTRADAY_CLOCK_GUIDE = {
    "title": "实盘日内挂单省滑点时钟",
    "basis": "A股 T+1 实证",
    "buy_tip": "常规买单可在 09:35 附近低吸；若早盘高开超 2% 或前 30 分钟冲高回落留长上影，改等午后均价附近再买。",
    "sell_tip": "卖单尽量避开 09:35 开盘砸盘，改在 09:50 / 11:15 / 14:30 分三段挂出。",
}

BOARD_LABELS = {
    "MAIN": "主板",
    "CHINEXT": "创业板",
    "STAR": "科创板",
    "BSE": "北交所",
    "ETF": "场内ETF",
    "CB": "可转债",
    "OTC_FUND": "场外基金",
    "GOLD_ACCUM": "积存金",
}

CLASS_LABELS = {
    "STOCK": "A股权益",
    "GOLD": "黄金",
    "US_EQ": "美股",
    "BOND": "国债/纯债",
    "CB": "可转债",
    "CASH": "现金",
    "OTHER": "其他资产",
}

FRACTIONAL_TYPES = ("OTC_FUND", "GOLD_ACCUM")
HOLDING_UNITS = {"STOCK": "股", "ETF": "份", "CB": "张", "OTC_FUND": "份", "GOLD_ACCUM": "克"}
Qty = int | Decimal

SECURITIES_PATH = paths.STD_ROOT / "securities" / "securities.parquet"


@dataclass(frozen=True)
class FeeDetail:
    commission: float
    stamp_duty: float
    total: float
    min5_total: float
    min5_diff: float


def _connect_ro(db_file: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{db_file.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def is_star_stock(code: str, instrument_type: str) -> bool:
    """科创板个股（688 开头）判定：单笔买入须 ≥ 200 股，超出按 1 股递增。"""
    return instrument_type == "STOCK" and str(code).startswith(("688", "689"))


def asset_class_of(code: str, meta: dict) -> str:
    return meta.get("sleeve") or classify_asset_sleeve({"code": code, **meta})


def position_value(qty: Qty, price: float | Decimal) -> float:
    if isinstance(qty, Decimal):
        return float(qty * Decimal(str(price)))
    return float(qty * price)


def _fractional_qty(kind: str, qty: Decimal) -> Decimal:
    step = Decimal("0.0001") if kind == "GOLD_ACCUM" else Decimal("0.01")
    return qty.quantize(step, rounding=ROUND_DOWN)


def _lot_params(code: str, instrument_type: str) -> tuple[int, int]:
    """返回场内交易最小起点与步长：(min_lot, step_unit)。"""
    if instrument_type == "CB":
        return 10, 10
    if is_star_stock(code, instrument_type):
        return 200, 1
    return 100, 100


def _min_lot_amount(code: str, kind: str, price: float) -> float:
    if kind == "OTC_FUND":
        return 0.01
    if kind == "GOLD_ACCUM":
        return max(0.01, price * 0.0001)
    min_lot, _ = _lot_params(code, kind)
    return price * min_lot


def calc_fee_detail(instrument_type: str, side: str, amount: float, *, short_fee: float = 0.0) -> FeeDetail:
    """精确计算交易费用（免五比例与传统单笔最低 5 元佣金双口径）。"""
    if amount <= 0:
        return FeeDetail(0.0, 0.0, 0.0, 0.0, 0.0)
    if instrument_type in FRACTIONAL_TYPES:
        return FeeDetail(short_fee, 0.0, short_fee, short_fee, 0.0)
    if instrument_type == "CB":
        comm = round(amount * CB_FEE_RATE, 2)
        stamp = 0.0
        total = comm
    elif instrument_type == "ETF":
        comm = round(amount * ETF_FEE_RATE, 2)
        stamp = 0.0
        total = comm
    elif side == "BUY":
        comm = round(amount * STOCK_BUY_COMMISSION_RATE, 2)
        stamp = 0.0
        total = comm
    else:
        total = round(amount * STOCK_SELL_TOTAL_RATE, 2)
        stamp = round(amount * STOCK_STAMP_DUTY_RATE, 2)
        comm = round(max(0.0, total - stamp), 2)
    min5_diff = round(max(0.0, MIN_COMMISSION - comm), 2)
    min5_total = round(total + min5_diff, 2)
    return FeeDetail(
        commission=comm,
        stamp_duty=stamp,
        total=total,
        min5_total=min5_total,
        min5_diff=min5_diff,
    )


def calc_target_qty(code: str, instrument_type: str, price: float, target_amount: float) -> Qty:
    """从目标市值换算参考持仓数量。"""
    if price <= 0 or target_amount <= 0:
        return 0
    if instrument_type in FRACTIONAL_TYPES:
        qty = Decimal(str(target_amount)) / Decimal(str(price))
        return _fractional_qty(instrument_type, qty)
    return domestic_qty(code, instrument_type, price, target_amount)


def calc_sell_qty(code: str, instrument_type: str, sellable_qty: Qty, target_qty: Qty) -> Qty:
    """计算合法卖出股数：严格受限于当日可卖股数 `sellable_qty`；清仓允许全卖（含零股）。"""
    if sellable_qty <= 0 or sellable_qty <= target_qty:
        return 0
    if target_qty <= 0:
        return sellable_qty
    diff = sellable_qty - target_qty
    if instrument_type in FRACTIONAL_TYPES:
        return _fractional_qty(instrument_type, Decimal(diff))
    return domestic_sell_qty(code, instrument_type, sellable_qty, target_qty)


def calc_buy_qty_for_cash(
    code: str,
    instrument_type: str,
    price: float,
    desired_qty: Qty,
    available_cash: float,
) -> Qty:
    """在可用现金约束下求最大可买合法数量。"""
    if price <= 0 or desired_qty <= 0 or available_cash <= 0:
        return 0
    if instrument_type in FRACTIONAL_TYPES:
        px = Decimal(str(price))
        budget = Decimal(str(available_cash))
        if instrument_type == "OTC_FUND":
            estimated_amount = round(Decimal(desired_qty) * px, 12)
            amount = min(estimated_amount, budget).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
            return amount / px
        return _fractional_qty(instrument_type, min(Decimal(desired_qty), budget / px))
    min_lot, unit = _lot_params(code, instrument_type)
    if desired_qty < min_lot:
        return 0

    rate = CB_FEE_RATE if instrument_type == "CB" else (ETF_FEE_RATE if instrument_type == "ETF" else STOCK_BUY_COMMISSION_RATE)
    max_by_cash = int(available_cash // (price * (1.0 + rate)))
    qty = min(desired_qty, (max_by_cash // unit) * unit)

    while qty + unit <= desired_qty:
        nxt = qty + unit
        amt = round(nxt * price, 2)
        cost = round(amt + calc_fee_detail(instrument_type, "BUY", amt).total, 2)
        if cost <= available_cash + 1e-9:
            qty = nxt
        else:
            break

    while qty >= min_lot:
        amt = round(qty * price, 2)
        cost = round(amt + calc_fee_detail(instrument_type, "BUY", amt).total, 2)
        if cost <= available_cash + 1e-9:
            return qty
        qty -= unit
    return 0


def _limit_ratio(code: str, instrument_type: str, meta: dict | None) -> float:
    if instrument_type == "ETF":
        return 0.20 if (meta and meta.get("limit_20pct")) else 0.10
    if meta and meta.get("risk_status", "NORMAL") != "NORMAL":
        return 0.05
    if code.startswith(("688", "689", "300", "301")) or (meta and meta.get("board") in ("STAR", "CHINEXT")):
        return 0.20
    if meta and meta.get("board") == "BSE":
        return 0.30
    return 0.10


NON_BROKERAGE_HINTS = ("京东金融", "支付宝", "蚂蚁", "天天基金", "雪球", "蛋卷", "微信", "理财通", "银行")
CB_BASIC_PATH = paths.STD_ROOT / "convertible_bonds" / "cb_basic.parquet"
CB_REDEEM_PATH = paths.STD_ROOT / "convertible_bonds" / "jsl_redeem_snapshot.parquet"


def _is_brokerage_account(account_id: str, holdings: list[dict] | None = None) -> bool:
    """判断账户是否具备场内证券（股票/ETF/可转债）交易能力，排除纯场外代销平台。"""
    label = str(account_id or "")
    if any(hint in label for hint in NON_BROKERAGE_HINTS):
        return False
    if holdings:
        if any(h.get("instrument_type") in ("STOCK", "ETF", "CB") for h in holdings):
            return True
    return True


def _load_security_maps() -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    """导入新登记的场外产品或可转债后，随证券主表与可转债主表更新只读索引。"""
    sig = (file_sig(SECURITIES_PATH), file_sig(CB_BASIC_PATH) if CB_BASIC_PATH.is_file() else None)
    return cached_sig("rb-securities-v2", sig, _read_security_maps)


def _read_security_maps() -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    sec = pd.read_parquet(SECURITIES_PATH)
    cur = sec[sec["valid_to"].isna()].sort_values("valid_from").drop_duplicates("security_id", keep="last")
    commodity = cur["instrument_type"].eq("LOF") & cur["code"].eq("160216")
    cur.loc[commodity, "instrument_type"] = "ETF"
    cur = cur[cur["instrument_type"].isin(("STOCK", "ETF", "CB", *FRACTIONAL_TYPES))]
    listed_codes = set(cur.loc[cur["instrument_type"].isin(("STOCK", "ETF", "CB")), "code"])

    by_code: dict[str, dict] = {}
    by_sid: dict[str, dict] = {}
    by_name: dict[str, dict] = {}
    for row in cur.itertuples(index=False):
        code = str(row.code).strip()
        name = str(row.name).strip()
        inst = str(row.instrument_type).strip()
        if inst in FRACTIONAL_TYPES or inst == "CB":
            board = inst
        else:
            board = "ETF" if inst == "ETF" else str(row.board or "MAIN").strip()
        info = {
            "security_id": str(row.security_id),
            "code": code,
            "position_key": f"{row.exchange}:{code}" if inst in FRACTIONAL_TYPES and code in listed_codes else code,
            "exchange": row.exchange,
            "name": name,
            "instrument_type": inst,
            "rule_class": row.rule_class if pd.notna(row.rule_class) else None,
            "board": board,
            "board_label": "场内LOF" if code == "160216" and inst == "ETF" else BOARD_LABELS.get(board, board),
            "limit_20pct": bool(row.limit_20pct) if pd.notna(row.limit_20pct) else False,
            "risk_status": str(row.risk_status or "NORMAL"),
        }
        by_code[info["position_key"]] = info
        by_sid[info["security_id"]] = info
        by_name[name] = info

    # 补充全量存续单券可转债索引，确保未入过库的转债也能识别、估值和强赎排雷
    if CB_BASIC_PATH.is_file():
        cb_df = pd.read_parquet(CB_BASIC_PATH, columns=["bond_code", "bond_name", "exchange", "is_delisted"])
        cb_df = cb_df[cb_df["is_delisted"].eq(False)]
        for row in cb_df.itertuples(index=False):
            code = str(row.bond_code).strip()
            name = str(row.bond_name).strip()
            if not code or (code in by_code and by_code[code]["instrument_type"] in ("STOCK", "ETF", "CB")):
                continue
            ex_raw = str(row.exchange or "").strip().upper()
            exch = "SSE" if ex_raw in ("SH", "SSE") or code.startswith(("11", "13")) else "SZSE"
            info = {
                "security_id": f"CB:{code}",
                "code": code,
                "position_key": code,
                "exchange": exch,
                "name": name,
                "instrument_type": "CB",
                "rule_class": "CB",
                "board": "CB",
                "board_label": "可转债",
                "sleeve": "CB",
                "limit_20pct": True,
                "risk_status": "NORMAL",
            }
            by_code[code] = info
            by_name.setdefault(name, info)

    return by_code, by_sid, by_name


def _fetch_etf_nav_map(
    codes: list[str],
    db_path: Path | str | None = None,
    as_of: str | None = None,
) -> dict[str, dict]:
    """只读查询 `etf_nav` 分别获取各 ETF 最新官宣单位净值（unit_nav）与最新交易所参考净值（iopv）。"""
    etf_codes = sorted({c for c in codes if c})
    if not etf_codes:
        return {}
    db_file = Path(paths.BUSINESS_DB if db_path is None else db_path)
    if not db_file.exists():
        return {}
    with closing(_connect_ro(db_file)) as conn:
        has_tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='etf_nav'").fetchone()
        if not has_tbl:
            return {}
        cols = {r[1] for r in conn.execute("PRAGMA table_info(etf_nav)").fetchall()}
        has_iopv = "iopv" in cols
        ph = ",".join("?" for _ in etf_codes)
        as_of_clause = " AND as_of <= ?" if as_of else ""
        params = [*etf_codes, as_of] if as_of else etf_codes
        nav_rows = conn.execute(
            f"""SELECT code, as_of, unit_nav
                FROM etf_nav
                WHERE code IN ({ph}) AND unit_nav IS NOT NULL AND unit_nav > 0{as_of_clause}
                ORDER BY code, as_of DESC""",
            params,
        ).fetchall()
        iopv_rows = (
            conn.execute(
                f"""SELECT code, as_of, iopv
                    FROM etf_nav
                    WHERE code IN ({ph}) AND iopv IS NOT NULL AND iopv > 0{as_of_clause}
                    ORDER BY code, as_of DESC""",
                params,
            ).fetchall()
            if has_iopv
            else []
        )
    out: dict[str, dict] = {}
    for r in nav_rows:
        code = str(r["code"])
        if code not in out:
            out[code] = {
                "nav_date": str(r["as_of"]),
                "unit_nav": float(r["unit_nav"]),
                "iopv": None,
                "iopv_date": "",
            }
    for r in iopv_rows:
        code = str(r["code"])
        entry = out.setdefault(code, {"nav_date": "", "unit_nav": None, "iopv": None, "iopv_date": ""})
        if entry["iopv"] is None:
            entry["iopv"] = float(r["iopv"])
            entry["iopv_date"] = str(r["as_of"])
    return out


def fetch_market_snapshots(
    codes: list[str] | set[str],
    db_path: Path | str | None = None,
    as_of: date | str | None = None,
) -> tuple[dict[str, dict], str]:
    """批量读取每只证券的真实最新收盘价、逐券最新行情日、20 日均额、停牌状态、涨跌停风险与 ETF 溢价。

    传入 `as_of` 时严格按 `trading_date <= as_of` 与 `etf_nav.as_of <= as_of` 截取历史快照，
    供港股通/混合模拟盘跨日补跑按目标交易日取数，避免被次日新行情覆写而触发 `SignalUnavailable`。
    """
    code_list = sorted({str(c).strip() for c in codes if c})
    if not code_list:
        return {}, ""

    if as_of is not None:
        as_of_date = as_of if isinstance(as_of, date) else date.fromisoformat(str(as_of)[:10])
        valuation_day = as_of_date
        session = as_of_date.isoformat()
        as_of_iso: str | None = session
    else:
        as_of_date = None
        valuation_day = datetime.now(BJ).date()
        session = last_closed_session()
        as_of_iso = None

    def _query() -> tuple[dict[str, dict], str]:
        by_code, _, _ = _load_security_maps()
        special = {c: by_code[c] for c in code_list
                   if c in by_code and by_code[c]["instrument_type"] in (*FRACTIONAL_TYPES, "CB")}
        sid_to_code = {by_code[c]["security_id"]: c for c in code_list if c in by_code and c not in special}
        files = sorted(str(p) for p in (paths.STD_ROOT / "daily_bars").glob("year=*/*.parquet"))[-2:]
        if not files:
            return {}, ""

        with closing(duckdb.connect(config={"threads": 4})) as db:
            if as_of_date is not None:
                market_latest_raw = db.execute(
                    "SELECT MAX(trading_date) FROM read_parquet(?) WHERE trading_date <= ?",
                    [files, as_of_date],
                ).fetchone()[0]
            else:
                market_latest_raw = db.execute(
                    "SELECT MAX(trading_date) FROM read_parquet(?)", [files[-1:]]
                ).fetchone()[0]
            market_latest_day = str(pd.Timestamp(market_latest_raw).date()) if market_latest_raw else ""

            if sid_to_code:
                if as_of_date is not None:
                    df = db.execute(
                        """SELECT security_id, trading_date, close, volume, amount
                           FROM read_parquet(?)
                           WHERE security_id IN (SELECT UNNEST(?))
                             AND trading_date <= ?
                             AND close IS NOT NULL AND close > 0
                           ORDER BY security_id, trading_date""",
                        [files, list(sid_to_code.keys()), as_of_date],
                    ).df()
                else:
                    df = db.execute(
                        """SELECT security_id, trading_date, close, volume, amount
                           FROM read_parquet(?)
                           WHERE security_id IN (SELECT UNNEST(?))
                             AND close IS NOT NULL AND close > 0
                           ORDER BY security_id, trading_date""",
                        [files, list(sid_to_code.keys())],
                    ).df()
            else:
                df = pd.DataFrame()

        if "160216" in sid_to_code.values():
            commodity = alloc_engine.fund_portfolios.commodity_prices()
            if as_of_iso is not None:
                commodity = commodity[commodity["trading_date"].astype(str).str[:10] <= as_of_iso]
            commodity = commodity.tail(25).copy()
            if not commodity.empty:
                commodity["security_id"] = by_code["160216"]["security_id"]
                df = pd.concat([df.loc[df.security_id.ne(commodity["security_id"].iloc[-1])], commodity[df.columns]],
                               ignore_index=True)
        etf_codes = [c for c in code_list if (by_code.get(c, {}).get("instrument_type") == "ETF")]
        nav_map = _fetch_etf_nav_map(etf_codes, db_path=db_path, as_of=as_of_iso)

        snaps: dict[str, dict] = {}
        if not df.empty:
            df["code"] = df["security_id"].map(sid_to_code)
            for code, grp in df.groupby("code"):
                meta = by_code[code]
                last = grp.iloc[-1]
                bar_date = str(pd.Timestamp(last["trading_date"]).date())
                close = float(last["close"])
                vol = float(last["volume"]) if pd.notna(last["volume"]) else 0.0
                amt = float(last["amount"]) if pd.notna(last["amount"]) else 0.0
                prev_close = float(grp.iloc[-2]["close"]) if len(grp) >= 2 else None
                recent20 = grp.tail(20)
                amt20 = float(recent20["amount"].dropna().mean()) if not recent20["amount"].dropna().empty else 0.0

                is_suspended = bool(
                    (market_latest_day and bar_date < market_latest_day) or vol <= 0 or close <= 0
                )

                near_limit_up = False
                near_limit_down = False
                if prev_close and prev_close > 0 and not is_suspended:
                    lim = _limit_ratio(code, meta["instrument_type"], meta)
                    digits = 3 if meta["instrument_type"] == "ETF" else 2
                    upper = round(prev_close * (1.0 + lim), digits)
                    lower = round(prev_close * (1.0 - lim), digits)
                    near_limit_up = close >= upper * 0.995
                    near_limit_down = close <= lower * 1.005

                close_by_date = {
                    str(pd.Timestamp(r_dt).date()): float(r_cl)
                    for r_dt, r_cl, r_vol in zip(grp["trading_date"].tail(25), grp["close"].tail(25), grp["volume"].tail(25))
                    if pd.notna(r_cl) and float(r_cl) > 0 and r_vol > 0
                }
                nav_info = nav_map.get(code)
                nav_date = nav_info["nav_date"] if nav_info else None
                unit_nav = nav_info["unit_nav"] if nav_info else None
                iopv = nav_info.get("iopv") if nav_info else None
                iopv_date = nav_info.get("iopv_date") if nav_info else None
                snaps[code] = etf_quote({
                    "code": code,
                    "close": close,
                    "price_date": bar_date,
                    "close_by_date": close_by_date,
                    "prev_close": prev_close,
                    "volume": vol,
                    "amount": amt,
                    "amt20": amt20,
                    "is_suspended": is_suspended,
                    "is_missing_price": False,
                    "near_limit_up": near_limit_up,
                    "near_limit_down": near_limit_down,
                    "low_liquidity": (0 < amt20 < LOW_LIQUIDITY_AMT20),
                    "iopv": iopv,
                    "iopv_date": iopv_date,
                    "nav_date": nav_date,
                    "unit_nav": unit_nav,
                    "is_cross_border": meta["instrument_type"] == "ETF" and is_cross_border_etf(code, meta),
                }, session)
        for code, security in special.items():
            price, price_day, note = latest_asset_price(security, valuation_day)
            snaps[code] = {"close": price, "price_date": price_day.isoformat() if price_day else "",
                           "is_missing_price": price is None, "price_note": note}
        return snaps, market_latest_day

    db_file = Path(paths.BUSINESS_DB if db_path is None else db_path).resolve()
    db_key = str(db_file)
    bars_dir = paths.STD_ROOT / "daily_bars"
    bars_sig = tuple(file_sig(p) for p in sorted(bars_dir.glob("*.parquet"))[-2:]) if bars_dir.is_dir() else ()
    lof_sig = file_sig(paths.STD_ROOT / "other_assets" / "commodity_lofs.parquet")
    snaps, market_day = cached_sig(
        ("rb-mkt-snaps-v5", tuple(code_list), db_key, valuation_day, session, as_of_iso),
        (db_sig(db_file), file_sig(SECURITIES_PATH), bars_sig, lof_sig),
        _query,
    )
    out = {}
    for k, v in snaps.items():
        copied = dict(v)
        if isinstance(copied.get("close_by_date"), dict):
            copied["close_by_date"] = dict(copied["close_by_date"])
        out[k] = copied
    return out, market_day


def list_strategy_catalog() -> dict:
    """返回全部 19 套可选目标策略目录（9 套跨资产 + 1 套五项等权纯股 + 9 条实证单规则）。"""
    alloc_items = []
    for sid, meta in alloc_engine.portfolio_schemes().items():
        alloc_items.append({
            "key": f"alloc:{sid}",
            "kind": "alloc",
            "ref": sid,
            "name": meta["short"],
            "full_name": meta["name"],
            "category": meta["category"],
            "style": meta["style"],
            "desc": meta.get("desc") or "",
            "raw_note": meta.get("raw_note") or "",
            "forward_expect": meta["forward_expect"],
        })

    canonical_cats = list(alloc_engine.fund_portfolios.SCHEME_CATEGORY_ORDER)
    canonical_set = set(canonical_cats)
    for item in alloc_items:
        if item["category"] not in canonical_set:
            item["category"] = "经典底盘与历史研究"

    cat_rank = {c: i for i, c in enumerate(canonical_cats)}
    alloc_items.sort(key=lambda it: (
        cat_rank.get(it["category"], 99),
        0 if it["ref"] == alloc_engine.DEFAULT_SCHEME else 1,
        it["name"],
    ))
    alloc_groups: list[tuple[str, list[dict]]] = []
    for cat in canonical_cats:
        grp_items = [it for it in alloc_items if it["category"] == cat]
        if grp_items:
            alloc_groups.append((cat, grp_items))
    five_core_item = {
        "key": "five_core:equal",
        "kind": "five_core",
        "ref": "equal",
        "name": "五项基本面等权纯股组合",
        "full_name": "五项基本面等权纯股组合（100% 股票 · 五条实证规则各 20% 合并去重）",
        "category": "纯股合成",
        "style": "五规则等权 · 全股进攻底座",
        "desc": "将中大盘低波、低换手现金红利、持续红利低波、毛利质量低应计与 F 分深度价值五条 11 年全周期正收益规则按等权穿透合并，作为跨资产配置中的 A 股纯股进攻底座。",
        "raw_note": "",
        "forward_expect": "高弹性纯股组合，适合搭配外部现金/债金或定投建仓",
    }

    rule_items = []
    for rid in ALPHA_RULE_ORDER:
        r = alpha_rules.ALPHA_RULES[rid]
        rule_items.append({
            "key": f"rule:{rid}",
            "kind": "rule",
            "ref": rid,
            "name": r["name"],
            "full_name": f"{r['name']}（{r['source']} · {r['evidence']}）",
            "category": "实证选股",
            "style": f"Top {r['defaults']['top_k']} · 持有 {r['defaults']['hold']} 日",
            "desc": r.get("desc") or r.get("logic") or r.get("evidence") or "",
            "raw_note": r.get("evidence") or "",
            "forward_expect": r["risk"],
        })

    by_key = {item["key"]: item for item in [*alloc_items, five_core_item, *rule_items]}
    return {
        "alloc_items": alloc_items,
        "alloc_groups": alloc_groups,
        "five_core_item": five_core_item,
        "rule_items": rule_items,
        "by_key": by_key,
    }


def _ledger_accounts(conn: sqlite3.Connection, tables: set[str]) -> list[sqlite3.Row]:
    profile = "LEFT JOIN account_profile p USING (account_id)" if "account_profile" in tables else ""
    profile_name = "COALESCE(NULLIF(p.name, ''), a.account_id)" if profile else "a.account_id"
    active = "WHERE p.deleted_at IS NULL" if profile else ""
    return conn.execute(f"""SELECT a.*, {profile_name} AS name,
        (a.account_type = 'REAL' OR (a.account_type = 'PAPER' AND a.account_id NOT LIKE 'SIM:%'
        AND a.account_id NOT LIKE 'PORT:%')) AS is_user_account
        FROM ledger_account a {profile} {active} ORDER BY a.account_id""").fetchall()


def _user_account_label(row) -> str:
    kind = "自建模拟" if row["account_type"] == "PAPER" else "实盘"
    name = row["name"]
    identity = row["account_id"]
    return f"{kind} · {name}" if name == identity else f"{kind} · {name}〔{identity}〕"


def list_account_sources(db_path: Path | str | None = None) -> dict:
    """列出用户账户、策略模拟盘与组合模拟盘。"""
    db_file = Path(paths.BUSINESS_DB if db_path is None else db_path)
    real_accounts: list[dict] = []
    sim_accounts: list[dict] = []

    if not db_file.exists():
        return {"real_accounts": real_accounts, "sim_accounts": sim_accounts}

    with closing(_connect_ro(db_file)) as conn:
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

        if "ledger_account" in tables:
            lot_counts: dict[str, int] = {}
            if "ledger_position_lot" in tables:
                for row in conn.execute(
                    """SELECT account_id, COUNT(DISTINCT security_id) AS cnt
                       FROM ledger_position_lot WHERE CAST(qty_remaining AS NUMERIC) > 0 GROUP BY account_id"""
                ).fetchall():
                    lot_counts[str(row["account_id"])] = int(row["cnt"])

            strat_names: dict[str, str] = {}
            if "strategy_account" in tables:
                for row in conn.execute("SELECT account_id, name FROM strategy_account").fetchall():
                    strat_names[str(row["account_id"])] = str(row["name"])

            for row in _ledger_accounts(conn, tables):
                aid = str(row["account_id"])
                cash_val = float(row["cash"])
                pos_cnt = lot_counts.get(aid, 0)
                if row["is_user_account"]:
                    real_accounts.append({
                        "source_id": f"ledger:{aid}",
                        "account_id": aid,
                        "account_type": row["account_type"],
                        "name": row["name"],
                        "label": f"{_user_account_label(row)}（持仓 {pos_cnt} 只 · 现金 {cash_val:,.0f} 元）",
                        "cash": cash_val,
                        "position_count": pos_cnt,
                        "as_of": str(row["as_of"] or ""),
                    })
                else:
                    disp = strat_names.get(aid, aid)
                    sim_accounts.append({
                        "source_id": f"ledger:{aid}",
                        "account_id": aid,
                        "group": "规则模拟盘（含实盘演练持仓）",
                        "label": f"{disp}（持仓 {pos_cnt} 只 · 现金 {cash_val:,.0f} 元）",
                        "cash": cash_val,
                        "position_count": pos_cnt,
                        "as_of": str(row["as_of"] or ""),
                    })

        if "port_paper_account" in tables:
            pos_counts: dict[str, int] = {}
            if "port_paper_position" in tables:
                for row in conn.execute(
                    "SELECT account_id, COUNT(*) AS cnt FROM port_paper_position WHERE qty > 0 GROUP BY account_id"
                ).fetchall():
                    pos_counts[str(row["account_id"])] = int(row["cnt"])

            canonical_order = list(alloc_engine.fund_portfolios.SCHEME_CATEGORY_ORDER)
            cat_rank = {c: i for i, c in enumerate(canonical_order)}
            port_rows = []
            for row in conn.execute(
                """SELECT account_id, name, category, strategy_ref, cash, current_day, start_day, band_threshold
                   FROM port_paper_account ORDER BY rowid"""
            ).fetchall():
                aid = str(row["account_id"])
                pos_cnt = pos_counts.get(aid, 0)
                cash_val = float(row["cash"])
                sref = str(row["strategy_ref"] or "")
                canon_cat = (
                    alloc_engine.fund_portfolios.scheme_category(sref)
                    if sref in alloc_engine.fund_portfolios.CATALOG
                    else (row["category"] if row["category"] in cat_rank else "经典底盘与历史研究")
                )
                port_rows.append((cat_rank.get(canon_cat, 99), {
                    "source_id": f"port:{aid}",
                    "account_id": aid,
                    "group": canon_cat,
                    "label": f"{row['name']}（持仓 {pos_cnt} 只 · 现金 {cash_val:,.0f} 元）",
                    "cash": cash_val,
                    "position_count": pos_cnt,
                    "as_of": str(row["current_day"] or row["start_day"] or ""),
                    "band_threshold": float(row["band_threshold"]) if row["band_threshold"] is not None else None,
                }))
            port_rows.sort(key=lambda x: x[0])
            sim_accounts.extend(item for _, item in port_rows)

    canonical_order = list(alloc_engine.fund_portfolios.SCHEME_CATEGORY_ORDER) + ["规则模拟盘（含实盘演练持仓）"]
    grouped_sim: dict[str, list[dict]] = {}
    for item in sim_accounts:
        grouped_sim.setdefault(item["group"], []).append(item)
    sim_groups: list[tuple[str, list[dict]]] = []
    for gname in canonical_order:
        if gname in grouped_sim:
            sim_groups.append((gname, grouped_sim.pop(gname)))
    for gname, items in grouped_sim.items():
        sim_groups.append((gname, items))

    return {
        "real_accounts": real_accounts,
        "sim_accounts": sim_accounts,
        "sim_groups": sim_groups,
    }


def _ledger_holdings(conn, account_id, name, by_sid, exec_day):
    holdings, sellable, reasons, lots_by_code = {}, {}, {}, {}
    unmatched = []
    for lot in conn.execute(
        """SELECT security_id, acquired_trading_date, sellable_from, qty_remaining
           FROM ledger_position_lot WHERE account_id = ? AND CAST(qty_remaining AS NUMERIC) > 0""",
        (account_id,),
    ):
        sid = lot["security_id"]
        qty = qty_of(lot["qty_remaining"])
        info = by_sid.get(sid)
        if info is None:
            unmatched.append({
                "account_id": name, "code": sid, "name": sid, "instrument_type": "UNKNOWN",
                "board_label": "未匹配", "held_qty": qty, "sellable_qty": 0, "restricted_qty": qty,
                "price": None, "price_date": "", "market_value": None, "status": "主数据未匹配",
                "reason": f"证券标识 {sid} 未在标准证券主表中找到当前有效代码，暂不可执行交易",
            })
            continue

        code = info["position_key"]
        if info["instrument_type"] not in FRACTIONAL_TYPES:
            qty = int(qty)
        holdings[code] = holdings.get(code, 0) + qty
        sfrom = lot["sellable_from"]
        lots_by_code.setdefault(code, []).append({
            "qty": qty, "acquired_date": lot["acquired_trading_date"], "sellable_from": sfrom,
        })
        if sfrom and (not exec_day or sfrom <= exec_day):
            sellable[code] = sellable.get(code, 0) + qty
        else:
            sellable.setdefault(code, 0)
            reasons[code] = f"锁定至 {sfrom}" if sfrom else "可卖起始日未知"
    return {"holdings": holdings, "sellable_holdings": sellable, "restricted_reasons": reasons,
            "unmatched_items": unmatched, "lots_by_code": lots_by_code}


def load_account_holdings_by_account(
    source_mode: str,
    source_id: str = "",
    exec_day: str = "",
    db_path: Path | str | None = None,
) -> dict:
    """分户读取现金、持仓数量、执行日可卖数量及账本批次。"""
    db_file = Path(paths.BUSINESS_DB if db_path is None else db_path)
    _, by_sid, _ = _load_security_maps()
    accounts_out: list[dict] = []
    warnings: list[str] = []

    if not db_file.exists():
        return {"accounts": [], "label": "业务库尚未创建", "warnings": ["未找到业务数据库"]}

    with closing(_connect_ro(db_file)) as conn:
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

        if source_mode == "real":
            if "ledger_account" not in tables:
                return {"accounts": [], "label": "真实账户", "warnings": ["业务库暂无账本表"]}
            rows = [a for a in _ledger_accounts(conn, tables) if a["is_user_account"]]
            if source_id and source_id not in ("ALL", "ALL_REAL"):
                aid = source_id.removeprefix("ledger:")
                rows = [a for a in rows if a["account_id"] == aid]
                label = _user_account_label(rows[0]) if rows else aid
            else:
                rows = [a for a in rows if a["account_type"] == "REAL"]
                label = f"全部实盘账户（共 {len(rows)} 个）"

            if not rows:
                warnings.append("未找到所选用户账户，请选择其他账户或使用手工快录。")
            for acct in rows:
                display = _user_account_label(acct)
                details = (_ledger_holdings(conn, acct["account_id"], display, by_sid, exec_day)
                           if "ledger_position_lot" in tables else {"holdings": {}})
                accounts_out.append({"account_id": display, "cash": round(float(acct["cash"]), 2), **details})

        elif source_mode == "sim":
            if source_id.startswith("port:"):
                aid = source_id.removeprefix("port:")
                acct = conn.execute(
                    "SELECT name, cash, band_threshold FROM port_paper_account WHERE account_id = ?",
                    (aid,),
                ).fetchone()
                if acct is None:
                    raise ValueError(f"未找到组合模拟账户: {aid}")
                holdings = {}
                for r in conn.execute(
                    "SELECT code, qty FROM port_paper_position WHERE account_id = ? AND qty > 0",
                    (aid,),
                ).fetchall():
                    c = str(r["code"]).strip()
                    holdings[c] = holdings.get(c, 0) + int(r["qty"])
                label = f"组合模拟盘 · {acct['name']}"
                accounts_out.append({
                    "account_id": str(acct["name"]),
                    "cash": round(float(acct["cash"]), 2),
                    "holdings": holdings,
                    "sellable_holdings": dict(holdings),
                    "restricted_reasons": {},
                    "unmatched_items": [],
                    "is_band_sim": acct["band_threshold"] is not None,
                })
            else:
                aid = source_id.removeprefix("ledger:")
                acct = conn.execute(
                    "SELECT account_id, cash FROM ledger_account WHERE account_id = ?",
                    (aid,),
                ).fetchone()
                if acct is None:
                    raise ValueError(f"未找到模拟账户: {aid}")
                srow = (
                    conn.execute("SELECT name FROM strategy_account WHERE account_id = ?", (aid,)).fetchone()
                    if "strategy_account" in tables
                    else None
                )
                disp = str(srow["name"]) if srow else aid
                details = (_ledger_holdings(conn, aid, disp, by_sid, exec_day)
                           if "ledger_position_lot" in tables else {"holdings": {}})
                label = f"模拟账户演练 · {disp}"
                accounts_out.append({"account_id": disp, "cash": round(float(acct["cash"]), 2), **details})
        else:
            raise ValueError(f"不支持的账户来源模式: {source_mode}")

    return {"accounts": accounts_out, "label": label, "warnings": warnings}


def load_account_holdings(
    source_mode: str,
    source_id: str = "",
    db_path: Path | str | None = None,
) -> dict:
    """兼容旧单口调用：返回汇总口径 `holdings` / `cash` 及 `accounts` 明细。"""
    pack = load_account_holdings_by_account(source_mode, source_id, db_path=db_path)
    merged: dict[str, Qty] = {}
    cash = 0.0
    for a in pack["accounts"]:
        cash = round(cash + a["cash"], 2)
        for c, q in a["holdings"].items():
            merged[c] = merged.get(c, 0) + q
    return {
        "holdings": merged,
        "cash": cash,
        "label": pack["label"],
        "warnings": pack["warnings"],
        "accounts": pack["accounts"],
    }


def parse_manual_holdings(text: str) -> tuple[dict[str, Qty], list[str]]:
    """解析用户粘贴的证券代码或简称及数量。"""
    by_code, _, by_name = _load_security_maps()
    holdings: dict[str, Qty] = {}
    warnings: list[str] = []

    for line_no, raw_line in enumerate((text or "").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        parts = [p for p in re.split(r"[\s,，;；\t]+", line) if p]
        if len(parts) < 2:
            warnings.append(f"第 {line_no} 行格式不完整（需要“代码 数量”）：{line}")
            continue

        raw_key = parts[0].strip()
        clean_code = re.sub(r"^(sh|sz|bj|SH|SZ|BJ)\.?|\.?(SH|SZ|BJ)$", "", raw_key)
        info = by_code.get(clean_code) or by_name.get(raw_key)
        if info is None and len(parts) >= 3:
            info = by_name.get(parts[1].strip())
        if info is None:
            warnings.append(f"第 {line_no} 行未在本地证券库找到“{raw_key}”，已忽略。")
            continue
        fractional = info["instrument_type"] in FRACTIONAL_TYPES
        token = parts[-1].removesuffix(HOLDING_UNITS[info["instrument_type"]])
        pattern = r"\d+(?:\.\d+)?" if fractional else r"\d+"
        if not re.fullmatch(pattern, token):
            warnings.append(f"第 {line_no} 行数量格式有误：{line}")
            continue
        qty = Decimal(token) if fractional else int(token)
        if qty > 0:
            key = info["position_key"]
            holdings[key] = holdings.get(key, 0) + qty

    return holdings, warnings


def build_target_weights(
    strategy_key: str,
    capital: float,
    held_codes: set[str] | None = None,
    concise: str = "",
) -> dict:
    """只读调用现有跨资产配置与实证选股引擎，输出标准化目标权重字典与标的参考价。"""
    catalog = list_strategy_catalog()
    if strategy_key not in catalog["by_key"]:
        strategy_key = DEFAULT_STRATEGY
    meta = catalog["by_key"][strategy_key]
    kind, ref = meta["kind"], meta["ref"]
    if concise and (concise not in stock_concise.CONCISE_MODES or kind != "alloc" or ref == "nn4_all"):
        raise alloc_engine.SignalUnavailable("这套方案没有所选个股清单，请使用原方案。")
    held_set = set(held_codes or ())

    targets: dict[str, dict] = {}
    as_of = ""
    strategy_note = ""
    is_band_scheme = False
    band_pct = None

    if kind == "alloc":
        from invest.modules.simulation.portfolio_paper import ALLOCATION_POLICIES

        if ref == "hk_connect_v2_lowbeta":
            raise alloc_engine.SignalUnavailable("港股通仅提供配置估算，当前调仓单尚未支持港股手数、汇兑及费用")
        with _ALLOC_WARM_LOCK:
            if ref == "nn4_all":
                data = alloc_engine.nn4_preview(capital)
            elif ref in alloc_engine.fund_portfolios.CATALOG:
                data = alloc_engine.compute_live_allocation(ref, capital=capital, held_codes=held_set)
            else:
                data = alloc_engine.compute_live_allocation(ref, capital=max(capital, 10_000.0))
            if concise:
                if not data.get("stock_weight") and ref not in stock_concise.ETF_TO_STOCK_TOGGLE_SCHEMES:
                    raise alloc_engine.SignalUnavailable("当前方案没有可切换的股票目标，请使用原方案。")
                data = stock_concise.apply_concise_mode_to_allocation(data, concise)
        as_of = str(data.get("as_of") or "")
        stock_as_of = str(data["execution_summary"].get("stock_as_of") or "")
        if stock_as_of > as_of:
            as_of = stock_as_of
        band_pct = ALLOCATION_POLICIES.get(ref, {}).get("band_threshold")
        is_band_scheme = band_pct is not None
        if is_band_scheme:
            strategy_note = f"本方案按在投资产和本次新增资金检查大类权重差，达到 {band_pct * 100:g} 个百分点时触发。"
        elif ref == "nn4_all":
            strategy_note = data["note"]
        elif ref in alloc_engine.fund_portfolios.CATALOG:
            strategy_note = data["gate_note"]
            alternatives = ["、".join(option["code"] for option in item["choices"][1:])
                            for item in data["fund_choices"]]
            backups = [f"{item['exposure']}可替代 {codes}" for item, codes in zip(data["fund_choices"], alternatives) if codes]
            if backups:
                strategy_note += "。同类备选按持仓、可核溢价和成交额排列。" + "；".join(backups)
        elif ref == "dual_core_nn_balanced":
            strategy_note = "影子盘观察方案（含三小神经网络 22.5%），实盘请优先使用核卫固定权重+5%偏离带。"
        else:
            strategy_note = data["scheme"]["style"]

        if concise:
            strategy_note = f"沿用配置页的{stock_concise.CONCISE_MODES[concise]}，按账户资产重算。{strategy_note}"
        for r in data["etf_rows"]:
            code = str(r["code"])
            targets[code] = {
                "code": code,
                "name": str(r["name"]).strip(),
                "instrument_type": "ETF",
                "board": "ETF",
                "board_label": "场内LOF" if code == "160216" else "场内ETF",
                "weight": float(r["weight"]),
                "close": r.get("close"),
                "price_date": r.get("price_date"),
                "pending_quote": bool((r.get("pending_quote") and not r.get("premium_blocked")) or not r.get("close")),
                "quote_reason": r.get("note"),
                "source": r["role"],
                "sleeve": {"COMM": "OTHER", "GL_EQ": "US_EQ"}.get(r["group"]) if ref in alloc_engine.fund_portfolios.CATALOG and r["group"] in ("COMM", "GL_EQ")
                          else r["group"] if r["group"] in ("GOLD", "BOND", "CB", "CASH") else None,
            }
        by_code, _, _ = _load_security_maps()
        for selection_rank, p in enumerate(data["stock_picks"]):
            code = str(p["code"])
            sec_info = by_code.get(code)
            board = sec_info["board"] if sec_info else ("STAR" if is_star_stock(code, "STOCK") else "MAIN")
            targets[code] = {
                "code": code,
                "name": str(p["name"]).strip(),
                "instrument_type": "STOCK",
                "board": board,
                "board_label": BOARD_LABELS.get(board, board),
                "weight": float(p["total_weight"]),
                "selection_rank": selection_rank if concise.startswith("top") else 0,
                "close": p.get("close"),
                "price_date": p.get("price_date"),
                "pending_quote": bool(p.get("pending_quote") or not p.get("close")),
                "quote_reason": p.get("note"),
                "source": " + ".join(p["sources"]),
                "reason": str(p.get("reason") or p.get("note") or ""),
            }

    elif kind == "five_core":
        merged: dict[str, dict] = {}
        per_rule_w = 1.0 / len(FIVE_CORE_RULE_IDS)
        by_code, _, _ = _load_security_maps()
        for rid in FIVE_CORE_RULE_IDS:
            res = alpha_rules.scan_rule(rid)
            day = str(res.get("day") or "")
            if day > as_of:
                as_of = day
            label = alpha_rules.ALPHA_RULES[rid]["short"]
            top = res.get("top") or []
            if not top:
                continue
            each_w = per_rule_w / len(top)
            for row in top:
                code = str(row["code"])
                entry = merged.get(code)
                if entry is None:
                    sec_info = by_code.get(code)
                    board = sec_info["board"] if sec_info else ("STAR" if is_star_stock(code, "STOCK") else "MAIN")
                    merged[code] = {
                        "code": code,
                        "name": str(row["name"]).strip(),
                        "instrument_type": "STOCK",
                        "board": board,
                        "board_label": BOARD_LABELS.get(board, board),
                        "weight": each_w,
                        "close": float(row["close"]),
                        "sources": [label],
                    }
                else:
                    entry["weight"] += each_w
                    if label not in entry["sources"]:
                        entry["sources"].append(label)
        total_w = sum(x["weight"] for x in merged.values()) or 1.0
        for code, entry in merged.items():
            targets[code] = {
                "code": code,
                "name": entry["name"],
                "instrument_type": "STOCK",
                "board": entry["board"],
                "board_label": entry["board_label"],
                "weight": entry["weight"] / total_w,
                "close": entry["close"],
                "source": " + ".join(entry["sources"]),
            }
        strategy_note = "五项实证基本面规则各占 20% 合并去重，100% 股票组合。"

    elif kind == "rule":
        res = alpha_rules.scan_rule(ref)
        as_of = str(res.get("day") or "")
        top = res.get("top") or []
        buf = res.get("buffer") or []
        target_weight = float(res.get("target_weight") or 0.0)
        capacity = int(res["params"]["top_k"])
        by_code_meta, _, _ = _load_security_maps()

        by_code_rows: dict[str, dict] = {}
        top_codes: set[str] = set()
        for row in top:
            c = str(row["code"])
            by_code_rows[c] = row
            top_codes.add(c)
        for row in buf:
            c = str(row["code"])
            if c not in by_code_rows:
                by_code_rows[c] = row

        if target_weight <= 0 or not top:
            chosen: list[str] = []
        elif held_set:
            kept = [c for c in by_code_rows if c in held_set][:capacity]
            for row in top:
                c = str(row["code"])
                if c not in kept and len(kept) < capacity:
                    kept.append(c)
            chosen = kept
        else:
            chosen = [str(row["code"]) for row in top[:capacity]]

        if chosen:
            per_w = target_weight / len(chosen)
            for code in chosen:
                row = by_code_rows[code]
                sec_info = by_code_meta.get(code)
                board = sec_info["board"] if sec_info else ("STAR" if is_star_stock(code, "STOCK") else "MAIN")
                tag = "Top入选" if code in top_codes else "缓冲区保留"
                targets[code] = {
                    "code": code,
                    "name": str(row["name"]).strip(),
                    "instrument_type": "STOCK",
                    "board": board,
                    "board_label": BOARD_LABELS.get(board, board),
                    "weight": per_w,
                    "close": float(row["close"]),
                    "source": f"{tag} · 排名#{int(row['rank'])}",
                }
        strategy_note = res.get("message") or (
            f"目标股票仓位 {target_weight * 100:.1f}%（Top {capacity}，已启用缓冲区保留降低换手）"
        )
    else:
        raise ValueError(f"未知策略类型: {kind}")

    return {
        "strategy_key": strategy_key,
        "strategy_meta": meta,
        "as_of": as_of,
        "targets": targets,
        "target_invested_weight": sum(t["weight"] for t in targets.values()),
        "strategy_note": strategy_note,
        "is_band_scheme": is_band_scheme,
        "band_pct": band_pct,
    }


def _consolidate_stock_sleeve(
    target_items: dict[str, dict],
    prices: dict[str, float],
    clean_holdings: dict[str, int],
    target_capital: float,
) -> tuple[dict[str, dict], list[dict]]:
    """资金规模较小时，将股票池中不足 1 手的零碎目标按权重优先浓缩至每只均可买满 1 手的前 N 只并重新归一。"""
    stock_codes = [
        c for c, t in target_items.items()
        if t["instrument_type"] == "STOCK" and float(t["weight"]) > 0 and prices.get(c, 0.0) > 0
    ]
    if len(stock_codes) < 2 or target_capital <= 0:
        return dict(target_items), []

    def min_lot_cost(c: str) -> float:
        px = prices[c]
        lot = 200 if is_star_stock(c, "STOCK") else 100
        return px * lot * (1.0 + STOCK_BUY_COMMISSION_RATE)

    total_stock_w = sum(float(target_items[c]["weight"]) for c in stock_codes)
    active = list(stock_codes)
    dropped: list[dict] = []

    while len(active) > 1:
        active_raw_sum = sum(float(target_items[c]["weight"]) for c in active)
        unaffordable = []
        for c in active:
            eff_w = total_stock_w * float(target_items[c]["weight"]) / active_raw_sum
            if target_capital * eff_w < min_lot_cost(c):
                unaffordable.append(c)
        if not unaffordable:
            break
        victim = min(
            unaffordable,
            key=lambda c: (
                float(target_items[c]["weight"]),
                1 if clean_holdings.get(c, 0) > 0 else 0,
                -min_lot_cost(c),
                c,
            ),
        )
        active.remove(victim)
        t_v = target_items[victim]
        px_v = prices[victim]
        min_need = px_v * (200 if is_star_stock(victim, "STOCK") else 100)
        dropped.append({
            "code": victim,
            "name": t_v["name"],
            "board_label": t_v.get("board_label") or ("科创板" if is_star_stock(victim, "STOCK") else "主板"),
            "target_weight": float(t_v["weight"]),
            "price": px_v,
            "price_date": t_v.get("price_date", ""),
            "min_lot_amount": round(min_need, 2),
            "reason": (
                f"小资金自动浓缩：原目标金额 {target_capital * float(t_v['weight']):,.0f} 元不足 1 手"
                f"（约需 {min_need:,.0f} 元），权重已等比归并至同组高权重股票以保持股票大类占比"
            ),
        })

    if not dropped:
        return dict(target_items), []

    active_set = set(active)
    active_raw_sum = sum(float(target_items[c]["weight"]) for c in active) or 1.0
    effective: dict[str, dict] = {}
    for c, t in target_items.items():
        if t["instrument_type"] == "STOCK" and float(t["weight"]) > 0 and prices.get(c, 0.0) > 0:
            if c not in active_set:
                continue
            eff_w = total_stock_w * float(t["weight"]) / active_raw_sum
            effective[c] = {**t, "weight": eff_w, "orig_weight": float(t["weight"])}
        else:
            effective[c] = dict(t)
    return effective, dropped


def allocate_sleeve_budgets(
    portfolios: list[list[dict]],
    capitals: list[float],
    target_weights: dict,
    account_ids: list[str] | None = None,
) -> list[dict]:
    """先用全组合现仓抵扣大类目标，再按各账户剩余资金分配净缺口；单券可转债仅分配给券商账户。"""
    capital = sum(capitals)
    weights = dict(target_weights)
    total = sum(weights.values())
    if total > 1.0:
        weights = {sleeve: weight / total for sleeve, weight in weights.items()}
    weights["CASH"] = weights.get("CASH", 0.0) + max(0.0, 1.0 - total)
    sleeves = dict.fromkeys([*weights, *(row["sleeve"] for rows in portfolios for row in rows)])
    budgets = [dict.fromkeys(sleeves, 0.0) for _ in portfolios]
    gaps = {}
    for sleeve in sleeves:
        gap = weights.get(sleeve, 0.0) * capital
        # 同一大类只在全组合超配时减仓，并优先保留场外持仓。
        for fractional in (True, False):
            values = [sum(row["market_value"] for row in rows if row["sleeve"] == sleeve
                          and (row["instrument_type"] in FRACTIONAL_TYPES) == fractional)
                      for rows in portfolios]
            total = sum(values)
            if total > 0:
                keep = min(gap, total)
                for budget, value in zip(budgets, values):
                    budget[sleeve] += keep * value / total
                gap -= keep
        gaps[sleeve] = gap
    spare = [max(0.0, amount - sum(budget.values())) for amount, budget in zip(capitals, budgets)]

    # 平台品种隔离：单券可转债净缺口优先只分派给具备场内权限的券商账户，绝不派给京东金融/支付宝等纯场外平台
    broker_flags = [
        _is_brokerage_account(account_ids[idx] if account_ids and idx < len(account_ids) else "", portfolios[idx])
        for idx in range(len(portfolios))
    ]
    if gaps.get("CB", 0.0) > 0 and any(broker_flags):
        cb_gap = gaps["CB"]
        broker_spare = sum(room for room, ok in zip(spare, broker_flags) if ok)
        if broker_spare > 0:
            assigned_cb = min(cb_gap, broker_spare)
            for idx, (budget, room, ok) in enumerate(zip(budgets, spare, broker_flags)):
                if ok and room > 0:
                    take = assigned_cb * room / broker_spare
                    budget["CB"] += take
                    spare[idx] = max(0.0, room - take)
        gaps["CB"] = 0.0

    total_gap = sum(gaps.values())
    if total_gap:
        for budget, room in zip(budgets, spare):
            for sleeve, gap in gaps.items():
                budget[sleeve] += room * gap / total_gap
    return budgets


def fetch_fund_realtime_limits(codes: list[str] | set[str]) -> dict[str, dict]:
    """查询场外基金申购、赎回状态、单日限购额度与最新净值，缓存 30 分钟。"""
    clean = sorted({str(c).strip() for c in codes if str(c).strip().isdigit() and len(str(c).strip()) == 6})
    if not clean:
        return {}

    def _fetch_one(code: str) -> tuple[str, dict | None]:
        url = (
            "https://fundmobapi.eastmoney.com/FundMNewApi/FundMNNBasicInformation"
            f"?deviceid=1&plat=Android&product=EFund&version=6.5.5&FCODE={code}"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            info = payload.get("Datas") or {}
            if not info:
                return code, None
            sgzt = str(info.get("SGZT") or "").strip()
            shzt = str(info.get("SHZT") or "").strip()
            raw_max = info.get("MAXSG")
            try:
                max_buy = float(raw_max) if raw_max not in (None, "", "--") else None
            except (TypeError, ValueError):
                max_buy = None
            if any(k in sgzt for k in ("暂停", "封闭", "停止")):
                max_buy = 0.0
            raw_nav = info.get("DWJZ")
            try:
                unit_nav = float(raw_nav) if raw_nav not in (None, "", "--") else None
            except (TypeError, ValueError):
                unit_nav = None
            return code, {
                "code": code,
                "name": str(info.get("SHORTNAME") or ""),
                "sgzt": sgzt,
                "shzt": shzt,
                "max_buy": max_buy,
                "unit_nav": unit_nav,
                "nav_date": str(info.get("FSRQ") or ""),
                "rate": str(info.get("RATE") or ""),
            }
        except Exception:
            return code, None

    def _query():
        out: dict[str, dict] = {}
        with ThreadPoolExecutor(max_workers=min(6, len(clean))) as pool:
            for code, item in pool.map(_fetch_one, clean):
                if item:
                    out[code] = item
        return out

    return cached(("rb-fund-limits-v1", tuple(clean)), 1800, _query)


def _is_hybrid_or_cb_bond_fund(meta: dict) -> bool:
    """识别含股票/可转债风险的二级债基或转债基，避免大额防守国债预算被误塞入含权债基。"""
    if meta.get("instrument_type") != "OTC_FUND":
        return False
    nm = str(meta.get("name") or "")
    if any(k in nm for k in ("国债", "国开", "利率", "政金", "纯债", "短债")):
        return False
    return any(k in nm for k in ("回报", "转债", "增强", "双债", "稳健", "二级", "恒乐", "收益"))


def _targets_by_sleeve(targets, tradable, held_values, sellable, prices, classes, get_meta, capital, allocate, budgets,
                       rotate_stocks: bool = False, fund_limits: dict[str, dict] | None = None,
                       warn_list: list[str] | None = None,
                       keep_cap: float = 0.0, max_stocks: int = 0):
    """以大类净差额控制配置方案的买卖，同类现仓先抵扣目标金额；支持场外限购/暂停申购拦截、跨境 ETF 高溢价熔断、核心基保留上限与非银行精选五核代表股。"""
    if budgets is None:
        budgets = {}
        for code, target in targets.items():
            sleeve = classes[code]
            budgets[sleeve] = budgets.get(sleeve, 0.0) + target["weight"] * capital
        budgets["CASH"] = budgets.get("CASH", 0.0) + max(0.0, capital - sum(budgets.values()))
    positions: dict[str, list[str]] = {}
    candidates: dict[str, list[str]] = {}
    for code, value in held_values.items():
        if value and (allocate or get_meta(code)["instrument_type"] in FRACTIONAL_TYPES):
            positions.setdefault(classes[code], []).append(code)
    for code, target in tradable.items():
        if target["weight"] > 0:
            candidates.setdefault(classes[code], []).append(code)

    limits = fund_limits or {}
    blocked_cash_total = 0.0
    pending = {}
    for code, target in targets.items():
        if target.get("pending_quote"):
            sleeve = classes[code]
            pending[sleeve] = pending.get(sleeve, 0.) + target["weight"] * capital

    effective = {} if allocate else dict(tradable)
    for sleeve in dict.fromkeys([*budgets, *positions]):
        held = positions.get(sleeve, [])
        target_codes = candidates.get(sleeve, [])
        value = sum(held_values[c] for c in held)
        budget = budgets.get(sleeve, 0.0)
        if sleeve in pending:
            held_pending = sum(held_values[code] for code in held if targets.get(code, {}).get("pending_quote"))
            reserved = min(budget, pending[sleeve])
            blocked_cash_total += max(0., reserved - held_pending)
            budget = max(0., budget - max(reserved, held_pending))
            held = [code for code in held if not targets.get(code, {}).get("pending_quote")]
            value -= held_pending
        if rotate_stocks and sleeve == "STOCK" and target_codes:
            # 穿透换股（支持核心基保留上限 keep_cap 与精选非银行代表股 max_stocks）
            kept_code: str | None = None
            kept_amt = 0.0
            if keep_cap > 0:
                otc_held = [c for c in held if c not in target_codes and get_meta(c)["instrument_type"] == "OTC_FUND"]
                if otc_held:
                    kept_code = max(otc_held, key=lambda c: held_values.get(c, 0.0))
                    # 保留上限不超过原持仓，也不超过大类总预算与用户指定比例
                    kept_amt = min(held_values[kept_code], budget, round(capital * float(keep_cap), 2))
            for code in held:
                if code == kept_code and kept_amt > 0:
                    effective[code] = {**get_meta(code), "weight": max(0.0, kept_amt / capital), "sleeve_target": False}
                elif code not in target_codes:
                    effective[code] = {**get_meta(code), "weight": 0.0, "sleeve_target": False}

            stock_rem_budget = max(0.0, budget - kept_amt)
            chosen_targets = list(target_codes)
            if kept_code and kept_amt > 0:
                # 保留重仓金融/银行的核心基时，自动剔除银行股实现行业互补
                non_bank = [c for c in chosen_targets if "银行" not in str(get_meta(c).get("name") or "")]
                if non_bank:
                    chosen_targets = non_bank
            if max_stocks > 0 and stock_rem_budget > 0 and chosen_targets:
                ranked = sorted(
                    chosen_targets,
                    key=lambda code: (-float(tradable[code]["weight"]), tradable[code].get("selection_rank", 0),
                                      -int(held_values.get(code, 0.0) > 0), code),
                )
                chosen_targets = ranked[:int(max_stocks)]
                if len(chosen_targets) < len(ranked) and warn_list is not None:
                    warn_list.append(f"按所设只数上限，从可交易的 {len(ranked)} 只股票中取前 {len(chosen_targets)} 只。精选清单同权时沿用清单顺序。")

            weight_sum = sum(tradable[c]["weight"] for c in chosen_targets)
            if stock_rem_budget > 0 and weight_sum > 0:
                for code in chosen_targets:
                    amt = stock_rem_budget * tradable[code]["weight"] / weight_sum
                    effective[code] = {**get_meta(code), **tradable[code], "weight": max(0.0, amt / capital),
                                       "sleeve_target": False}
            if kept_code and kept_amt > 0 and warn_list is not None:
                warn_list.append(
                    f"[核心基保留上限] 已按约定将 {kept_code}（{get_meta(kept_code).get('name', kept_code)}）目标保留上限设为 "
                    f"{kept_amt / capital * 100:.1f}%（约 {kept_amt / 10000:.2f} 万），仅减仓超出部分；新增个股已自动避开银行股并精选 {len(chosen_targets) if stock_rem_budget > 0 else 0} 只代表股互补。"
                )
            continue
        if (not rotate_stocks) and allocate and sleeve == "STOCK" and target_codes and held and warn_list is not None:
            otc_a = [c for c in held if c not in target_codes and get_meta(c)["instrument_type"] == "OTC_FUND"]
            if otc_a:
                sample_a = "、".join(f"{c}({get_meta(c).get('name', c)})" for c in otc_a[:2])
                warn_list.append(
                    f"[口径说明] 当前未开启「穿透换股」，A 股大类将继续由您现有基金（如 {sample_a}）承接，其收益与页面规则篮子回测曲线并非同一篮子；若需按方案规则换股执行，请勾选「穿透换股」。"
                )
        if sleeve == "CB":
            force_exits = [c for c in held if targets.get(c, {}).get("force_sell")]
            if force_exits:
                for fc in force_exits:
                    effective[fc] = {**get_meta(fc), "weight": 0.0, "sleeve_target": False}
                held = [c for c in held if c not in force_exits]
                value = sum(held_values[c] for c in held)
        if sleeve == "CASH":
            # 货币基金先抵扣现金目标；超过现金目标的部分才赎回。
            explicit = sum(targets[c]["weight"] * capital for c in targets if classes[c] == sleeve)
            budget = min(budget, max(value, explicit))
        delta = budget - value
        values = {c: held_values[c] for c in held}
        if delta < 0:
            excess = -delta
            for code in sorted(held, key=lambda c: (
                get_meta(c)["instrument_type"] in FRACTIONAL_TYPES, c in targets, -held_values[c], c,
            )):
                sale = min(excess, round(position_value(sellable[code], prices[code]), 2))
                values[code] -= sale
                excess -= sale
        elif delta > 0:
            reusable_all = [c for c in held if c in prices and get_meta(c)["instrument_type"] in FRACTIONAL_TYPES]
            rem_delta = delta
            blocked_otc_notes: list[str] = []

            # 门禁 1：场外基金申购状态与单日限购核验（债券大类不把大额防守资金塞入含股/转债二级债基）
            if allocate and reusable_all and sleeve != "CASH":
                for code in sorted(reusable_all, key=lambda c: -held_values.get(c, 0.0)):
                    if rem_delta <= 1e-2:
                        break
                    meta_c = get_meta(code)
                    itype = meta_c["instrument_type"]
                    if sleeve == "BOND" and _is_hybrid_or_cb_bond_fund(meta_c) and rem_delta >= 20_000.0 and target_codes:
                        blocked_otc_notes.append(
                            f"既有 {code}（{meta_c.get('name', code)}）为含股/转债混合债基，保留原仓不追买，大额防守资金改配纯国债 ETF"
                        )
                        continue
                    if sleeve == "US_EQ" and itype == "OTC_FUND" and target_codes:
                        nm = str(meta_c.get("name") or "")
                        is_pure_us_index = any(k in nm for k in ("纳斯达克", "纳指", "标普500", "标普 500"))
                        if not is_pure_us_index:
                            blocked_otc_notes.append(
                                f"既有 {code}（{nm or code}）为主动型全球/新兴市场 QDII，保留原仓不追买，新增海外仓位改配低费率美股指数标的"
                            )
                            continue
                    if itype == "GOLD_ACCUM":
                        values[code] += rem_delta
                        rem_delta = 0.0
                        break
                    lim = limits.get(code)
                    if lim is None:
                        values[code] += rem_delta
                        rem_delta = 0.0
                        break
                    sgzt = lim.get("sgzt") or ""
                    max_buy = lim.get("max_buy")
                    if max_buy is not None and max_buy <= 0:
                        blocked_otc_notes.append(f"场外 {code}（{get_meta(code).get('name', code)}）当前「{sgzt or '暂停申购'}」")
                        continue
                    if max_buy is not None and max_buy < rem_delta:
                        if max_buy >= 500.0:
                            values[code] += max_buy
                            rem_delta -= max_buy
                            blocked_otc_notes.append(
                                f"场外 {code} 单日限购 {max_buy:,.0f} 元（{sgzt or '限大额'}），超出部分需改道或分日买"
                            )
                        else:
                            blocked_otc_notes.append(
                                f"场外 {code} 单日限购仅 {max_buy:,.0f} 元（{sgzt or '限大额'}），已跳过大额买单"
                            )
                        continue
                    values[code] += rem_delta
                    rem_delta = 0.0
                    break

            if rem_delta > 1e-2:
                unavailable = [code for code in targets if classes[code] == sleeve and code not in tradable
                               and get_meta(code)["instrument_type"] == "ETF"
                               and is_cross_border_etf(code, dict(get_meta(code), sleeve=sleeve))]
                if target_codes:
                    shares = {code: tradable[code]["weight"] for code in target_codes}
                    if allocate and (unavailable or any(is_cross_border_etf(code, get_meta(code)) for code in target_codes)):
                        shares.update({code: targets[code]["weight"] for code in unavailable})
                        weight = sum(shares.values())
                        shares = {code: max(0., budget * part / weight - held_values.get(code, 0.))
                                  for code, part in shares.items()}
                    weight = sum(shares.values())
                    if unavailable and weight:
                        blocked_cash_total += rem_delta * sum(shares[code] for code in unavailable) / weight
                    for code in target_codes:
                        base = values.get(code, 0.0) if allocate else 0.0
                        values[code] = base + (rem_delta * shares[code] / weight if weight else 0.)
                    if warn_list is not None and blocked_otc_notes:
                        cls_lbl = CLASS_LABELS.get(sleeve, sleeve)
                        reasons = "；".join(blocked_otc_notes)
                        warn_list.append(f"[{cls_lbl}] {reasons}。其余标的按清单所示。")
                elif rem_delta > 1e-2:
                    blocked_cash_total += rem_delta
                    if warn_list is not None:
                        cls_lbl = CLASS_LABELS.get(sleeve, sleeve)
                        reasons = "；".join(blocked_otc_notes) or "同大类暂无可买通道"
                        warn_list.append(f"[{cls_lbl}] {reasons}。暂缓补仓约 {rem_delta:,.0f} 元。")
        for code in target_codes:
            if not allocate and code not in values:
                values[code] = 0.0
        for code, amount in values.items():
            effective[code] = {**get_meta(code), **tradable.get(code, {}), "weight": max(0.0, amount / capital),
                               "sleeve_target": allocate or code in held}
    return effective, blocked_cash_total


def _desired_buy_qty(code: str, kind: str, price: float, amount: float) -> Qty:
    if kind == "OTC_FUND":
        return Decimal(str(max(0.0, amount))) / Decimal(str(price))
    return calc_target_qty(code, kind, price, amount)


def _otc_short_fee(lots: list[dict], qty: Qty, price: float, exec_day: str) -> float:
    short_qty = 0
    cutoff = (date.fromisoformat(exec_day) - timedelta(days=7)).isoformat()
    for lot in sorted(lots, key=lambda row: row["acquired_date"] or ""):
        if not lot["sellable_from"] or lot["sellable_from"] > exec_day:
            continue
        used = min(qty, lot["qty"])
        if cutoff < (lot["acquired_date"] or "") <= exec_day:
            short_qty += used
        qty -= used
        if qty <= 0:
            break
    return round(position_value(short_qty, price) * 0.015, 2)


def _build_class_compare_and_band(
    *,
    clean_holdings: dict[str, Qty],
    final_qty: dict[str, Qty],
    target_items: dict[str, dict],
    prices: dict[str, float],
    classes: dict[str, str],
    cur_cash: float,
    add_cash: float,
    ending_cash: float,
    current_market_value: float,
    post_deposit_assets: float,
    ending_total_assets: float,
    is_band_scheme: bool,
    band_pct: float | None,
    cash_policy: str,
) -> tuple[list[dict], dict | None]:
    """构建大类前后对照与与主锚模拟盘一致的偏离带判断（区分整手残留现金 vs 主动追加现金）。"""
    before_cls: dict[str, float] = {}
    after_cls: dict[str, float] = {}
    target_cls: dict[str, float] = {}
    for code, qty in clean_holdings.items():
        if qty > 0 and prices.get(code, 0.0) > 0:
            cls = classes[code]
            before_cls[cls] = before_cls.get(cls, 0.0) + round(position_value(qty, prices[code]), 2)
    for code, qty in final_qty.items():
        if qty > 0 and prices.get(code, 0.0) > 0:
            cls = classes[code]
            after_cls[cls] = after_cls.get(cls, 0.0) + round(position_value(qty, prices[code]), 2)
    for code, t in target_items.items():
        cls = classes[code]
        target_cls[cls] = target_cls.get(cls, 0.0) + float(t["weight"])

    before_cls["CASH"] = before_cls.get("CASH", 0.0) + cur_cash
    after_cls["CASH"] = after_cls.get("CASH", 0.0) + ending_cash
    target_cls["CASH"] = target_cls.get("CASH", 0.0) + max(0.0, 1.0 - sum(target_cls.values()))

    class_order = CLASS_LABELS
    current_assets = current_market_value + cur_cash
    class_compare = []
    # 偏离带判定的分母：有在投资产时只计「在投资产 + 本次主动新增现金」，不把既有整手残留现金算成资产低配
    band_denom = (
        (current_market_value + add_cash)
        if current_market_value > 0
        else post_deposit_assets
    )
    max_invested_drift = 0.0
    breached_invested = []

    for cls in class_order:
        bw_total = before_cls.get(cls, 0.0) / current_assets if current_assets > 0 else 0.0
        aw = after_cls.get(cls, 0.0) / ending_total_assets if ending_total_assets > 0 else 0.0
        tw = target_cls.get(cls, 0.0)
        if bw_total == 0 and aw == 0 and tw == 0:
            continue

        if cls != "CASH" and band_denom > 0:
            inv_w = before_cls.get(cls, 0.0) / band_denom
            inv_drift = inv_w - tw
            if abs(inv_drift) > max_invested_drift:
                max_invested_drift = abs(inv_drift)
            if band_pct and abs(inv_drift) >= band_pct:
                breached_invested.append(f"{CLASS_LABELS[cls]}({inv_drift * 100:+.1f}%)")
        else:
            inv_drift = bw_total - tw

        class_compare.append({
            "key": cls,
            "label": CLASS_LABELS[cls],
            "before_weight": bw_total,
            "before_invested_weight": (before_cls.get(cls, 0.0) / band_denom) if (cls != "CASH" and band_denom > 0) else bw_total,
            "target_weight": tw,
            "after_weight": aw,
            "before_amount": round(before_cls.get(cls, 0.0), 2),
            "after_amount": round(after_cls.get(cls, 0.0), 2),
            "before_drift": bw_total - tw,
            "invested_drift": inv_drift,
            "after_drift": aw - tw,
        })

    band_status = None
    if is_band_scheme and band_pct:
        if breached_invested:
            summary_text = (
                f"在投资产已触发 ±{band_pct * 100:.0f}% 偏离带（超界大类：{'、'.join(breached_invested)}），"
                f"建议明日开盘按下方指令单执行再平衡。"
            )
        elif cash_policy == "residual_keep":
            summary_text = (
                f"在投资产各大类最大偏离 {max_invested_drift * 100:.1f}%（未触及 ±{band_pct * 100:.0f}% 偏离带，与模拟盘口径一致）；"
                f"现有现金 {cur_cash:,.2f} 元按「整手残留备用金」保留，当前无需触发调仓。"
            )
        else:
            cash_note = (
                f"；当前另有可用现金 {cur_cash:,.2f} 元，按「现有现金一并投入」策略将补买以消化闲置资金"
                if cur_cash > 0
                else ""
            )
            summary_text = (
                f"在投资产各大类最大偏离 {max_invested_drift * 100:.1f}%（未触及 ±{band_pct * 100:.0f}% 偏离带，与模拟盘口径一致）"
                f"{cash_note}。"
            )

        band_status = {
            "band_pct": band_pct,
            "max_drift": max_invested_drift,
            "triggered": bool(breached_invested),
            "breached": breached_invested,
            "cash_policy": cash_policy,
            "summary": summary_text,
        }

    return class_compare, band_status


def _attach_risk_flags(order: dict, snap: dict | None, side: str) -> list[str]:
    """为单笔指令附上停牌/涨跌停/低流动性/跨境溢价标记，并返回风险警示文案。"""
    risk_notes: list[str] = []
    tags: list[str] = []
    order["price_date"] = snap.get("price_date", order.get("price_date", "")) if snap else order.get("price_date", "")
    order["amt20"] = snap.get("amt20") if snap else None
    order["premium"] = snap.get("premium") if snap else None
    order["nav_date"] = snap.get("nav_date") if snap else None
    order["is_cross_border"] = order["code"] in CROSS_BORDER_ETFS or bool(snap and snap.get("is_cross_border"))
    order["pending_quote"] = side == "BUY" and order["is_cross_border"] and (
        not snap or not snap.get("current_price")
        or (order["premium"] is not None and order["premium"] > CROSS_BORDER_PREMIUM_BLOCK)
    )
    order["historical_premium"] = snap.get("historical_premium") if snap else None
    order["premium_basis"] = snap.get("premium_basis") if snap else None
    if order["is_cross_border"] and order["premium"] is None and not order["pending_quote"]:
        note = f"市价日 {order['price_date']}，净值日 {order['nav_date'] or '暂无'}，当日溢价未知，无法判断是否超过 5%"
        if order["historical_premium"] is not None:
            note += f"（历史溢价 {order['historical_premium']:+.2%}）"
        tags.append(note)
        risk_notes.append(f"{order['code']} {note}。按市价计算参考份额。")
    if order["pending_quote"]:
        note = "折溢价待核，仅预览" if order["premium"] is None else "超过 5% 溢价上限，仅预览"
        if order["historical_premium"] is not None:
            note += f"（{order['nav_date']} 历史同日 {order['historical_premium']:+.2%}）"
        tags.append(note)
        risk_notes.append(f"{order['code']} {note}。执行前请核对成交时的价格和参考净值。")
    order["low_liquidity"] = False
    order["premium_alert"] = False
    order["limit_alert"] = False

    if snap:
        if side == "BUY" and snap.get("near_limit_up"):
            order["limit_alert"] = True
            tags.append("近涨停风险")
            risk_notes.append(f"{order['code']}({order['name']}) 收盘接近涨停，明日开盘可能买不进")
        if side == "SELL" and snap.get("near_limit_down"):
            order["limit_alert"] = True
            tags.append("近跌停风险")
            risk_notes.append(f"{order['code']}({order['name']}) 收盘接近跌停，明日开盘可能卖不出")
        amt20 = snap.get("amt20")
        if amt20 is not None and 0 < amt20 < LOW_LIQUIDITY_AMT20:
            order["low_liquidity"] = True
            tags.append(f"低流动性(20日均额{amt20 / 1e4:,.0f}万)")
            risk_notes.append(f"{order['code']}({order['name']}) 近20日均成交额 {amt20 / 1e4:,.0f} 万元（< 5,000 万），注意冲击成本")
        prem = snap.get("premium")
        if order["is_cross_border"] and prem is not None and prem >= CROSS_BORDER_PREMIUM_ALERT:
            order["premium_alert"] = True
            tags.append(f"跨境高溢价+{prem * 100:.2f}%")
            risk_notes.append(
                f"{order['code']}({order['name']}) 同日收盘溢价 {prem * 100:+.2f}%（净值日 {snap.get('nav_date') or '未知'}），请核对交易时的折溢价"
            )

    order["risk_tags"] = tags
    return risk_notes


def _account_sales(order, holders, exec_day):
    code = order["position_key"]
    kind = order["instrument_type"]
    price = order["price"]
    remaining = order["trade_qty"]
    for account, held, available, lots in sorted(holders, key=lambda item: -item[2]):
        if remaining <= 0:
            break
        quantity = min(remaining, available)
        if quantity < available:
            quantity = min(quantity, calc_sell_qty(code, kind, available, available - quantity))
        if quantity <= 0:
            continue
        remaining -= quantity
        gross = round(position_value(quantity, price), 2)
        short_fee = _otc_short_fee(lots, quantity, price, exec_day) if kind == "OTC_FUND" else 0.0
        fee = calc_fee_detail(kind, "SELL", gross, short_fee=short_fee)
        minimum = order.get("min5", False)
        charged = fee.min5_total if minimum else fee.total
        commission = round(charged - fee.stamp_duty, 2) if minimum else fee.commission
        tags = list(order["risk_tags"])
        if kind == "OTC_FUND":
            tags.append(f"7天内赎回费预计 {short_fee:,.2f} 元" if short_fee else "请核对各笔持有天数与赎回费")
        yield dict(order, account_id=account, held_qty=held, sellable_qty=available, target_qty=held-quantity,
                   trade_qty=quantity, after_qty=held-quantity, trade_amount=gross, commission=commission,
                   stamp_duty=fee.stamp_duty, fee=charged, fee_min5=fee.min5_total,
                   fee_min5_diff=round(fee.min5_total-charged, 2), cash_impact=round(gross-charged, 2), risk_tags=tags)


def _sale_for_net(code, kind, price, maximum, required, holders, exec_day, *, min5=False):
    if required <= 0:
        return 0
    if kind in FRACTIONAL_TYPES:
        step = Decimal("0.0001" if kind == "GOLD_ACCUM" else "0.01")
    else:
        _, step = _lot_params(code, kind)
    low, high = 1, math.ceil(maximum / step)
    while low < high:
        middle = (low + high) // 2
        order = dict(position_key=code, instrument_type=kind, price=price, trade_qty=middle * step, risk_tags=[], min5=min5)
        net = sum(part["cash_impact"] for part in _account_sales(order, holders, exec_day))
        if round(net, 2) >= required:
            high = middle
        else:
            low = middle + 1
    return min(maximum, low * step)


def _net_sale_additions(shortfall, choices, exec_day, *, allow_excess=True):
    remaining = dict(enumerate(choices))
    partial, best = {}, None
    while shortfall > 0 and remaining:
        under = None
        for index, (holder, base, current) in remaining.items():
            code, kind = base["position_key"], base["instrument_type"]
            proceeds = current["cash_impact"] if current else 0.
            required = round(proceeds + shortfall, 2)
            quantity = _sale_for_net(code, kind, base["price"], holder[2], required, [holder], exec_day,
                                     min5=base.get("min5", False))
            sale = next(_account_sales(dict(base, trade_qty=quantity), [holder], exec_day), None)
            if not sale:
                continue
            excess = round(sale["cash_impact"] - required, 2)
            if excess >= 0:
                if best is None or excess < best[0]:
                    best = excess, {**partial, index: sale}
                if not excess:
                    return best[1]
                if kind in FRACTIONAL_TYPES:
                    step = Decimal("0.0001" if kind == "GOLD_ACCUM" else "0.01")
                else:
                    step = 1
                quantity = sale["trade_qty"] - step
                sale = next(_account_sales(dict(base, trade_qty=quantity), [holder], exec_day), None)
            if sale:
                gain = round(sale["cash_impact"] - proceeds, 2)
                if gain > 0 and (under is None or gain > under[0]):
                    under = gain, index, sale
        if under is None:
            break
        gain, index, sale = under
        partial[index] = sale
        del remaining[index]
        shortfall = round(shortfall - gain, 2)
    return best[1] if best and allow_excess else partial


def _complete_cash_reserve(shortfall, orders, plan_rows, holders_by_code, exec_day, final_qty, blocked, quotes):
    existing = {(item["position_key"], item["account_id"]): item for item in orders}
    choices = []
    for code, holders in holders_by_code.items():
        row = plan_rows[code]
        if code in blocked or row["price"] <= 0:
            continue
        meta = row["meta"]
        kind = meta["instrument_type"]
        for holder in holders:
            account, _, sellable, _ = holder
            current = existing.get((code, account))
            if sellable <= (current["trade_qty"] if current else 0):
                continue
            base = current or dict(position_key=code, code=meta.get("code", code), name=meta["name"],
                                   instrument_type=kind, price=row["price"], board_label=meta.get("board_label", kind),
                                   price_date=quotes.get(code, {}).get("price_date"), current_weight=row["cur_w"],
                                   target_weight=row["tgt_w"], source=row["source"], risk_tags=[])
            choices.append((holder, base, current))
    for index, sale in _net_sale_additions(shortfall, choices, exec_day).items():
        _, base, current = choices[index]
        code = base["position_key"]
        final_qty[code] -= sale["trade_qty"] - (current["trade_qty"] if current else 0)
        sale["reason"] = "补足预留现金，按可卖数量、整手和费用重算"
        if current:
            current.update(sale)
        else:
            _attach_risk_flags(sale, quotes.get(code), "SELL")
            orders.append(sale)


def compute_rebalance_plan(
    *,
    holdings: dict[str, Qty],
    current_cash: float,
    target_items: dict[str, dict],
    extra_cash: float = 0.0,
    incremental_only: bool = False,
    min_trade_pct: float = DEFAULT_MIN_TRADE_PCT,
    cash_policy: str = "invest_all",
    sellable_holdings: dict[str, Qty] | None = None,
    restricted_reasons: dict[str, str] | None = None,
    unmatched_items: list[dict] | None = None,
    lots_by_code: dict[str, list[dict]] | None = None,
    sale_accounts: dict[str, list[tuple[str, Qty, Qty, list[dict]]]] | None = None,
    sleeve_budgets: dict[str, float] | None = None,
    price_map: dict[str, float | None] | None = None,
    market_snapshots: dict[str, dict] | None = None,
    meta_map: dict[str, dict] | None = None,
    strategy_meta: dict | None = None,
    strategy_key: str = DEFAULT_STRATEGY,
    strategy_note: str = "",
    as_of: str = "",
    source_label: str = "",
    account_id: str = "",
    is_band_scheme: bool = False,
    band_pct: float | None = None,
    warnings: list[str] | None = None,
    rotate_stocks: bool = False,
    keep_cap: float = 0.0,
    max_stocks: int = 0,
) -> dict:
    """单户纯数学差额调仓引擎：严格限制可卖量与停牌不可交易、支持残留现金策略、双费率口径与全套实盘警告。"""
    warn_list = list(warnings or [])
    cur_cash = round(float(current_cash), 2)
    add_cash = round(max(0.0, float(extra_cash)), 2)
    min_pct = max(0.0, float(min_trade_pct))
    policy = cash_policy if cash_policy in ("invest_all", "residual_keep") else "invest_all"
    acct_tag = account_id or source_label or "当前账户"

    if cur_cash < 0:
        warn_list.append(
            f"[{acct_tag}] 现金余额为负（{cur_cash:,.2f} 元），将优先用新增转入或卖出回笼填补欠款，填平前不生成买单。"
        )

    clean_holdings = {str(c).strip(): qty_of(q) for c, q in holdings.items() if qty_of(q) > 0}
    all_codes = sorted(set(clean_holdings.keys()) | set(target_items.keys()))

    # 合并逐券行情快照与参考价
    snaps: dict[str, dict] = {k: dict(v) for k, v in (market_snapshots or {}).items()}
    prices: dict[str, float] = {}
    price_dates: dict[str, str] = {}

    for code, t in target_items.items():
        if t.get("close") and float(t["close"]) > 0:
            prices[code] = float(t["close"])
        if t.get("price_date"):
            price_dates[code] = str(t["price_date"])

    if price_map is not None:
        for code, px in price_map.items():
            if px is None or float(px) <= 0:
                prices.pop(code, None)
                snaps.setdefault(code, {})["is_missing_price"] = True
            else:
                prices[code] = float(px)

    for code, sp in snaps.items():
        if sp.get("close") and float(sp["close"]) > 0 and code not in (price_map or {}):
            prices[code] = float(sp["close"])
        if sp.get("price_date"):
            price_dates[code] = str(sp["price_date"])

    need_fetch = [c for c in all_codes if c not in snaps and c not in (price_map or {})]
    if need_fetch:
        fetched_snaps, mkt_day = fetch_market_snapshots(need_fetch)
        for c, sp in fetched_snaps.items():
            snaps[c] = sp
            if sp.get("close") and sp["close"] > 0 and c not in prices:
                prices[c] = float(sp["close"])
            if sp.get("price_date"):
                price_dates[c] = str(sp["price_date"])
        if mkt_day and mkt_day > as_of:
            as_of = mkt_day

    sec_by_code = meta_map if meta_map is not None else _load_security_maps()[0]

    def get_meta(code: str) -> dict:
        if code in target_items:
            t = target_items[code]
            inst = t["instrument_type"]
            board = t.get("board") or ("ETF" if inst == "ETF" else ("STAR" if is_star_stock(code, inst) else "MAIN"))
            return {
                **sec_by_code.get(code, {}),
                **t,
                "code": code,
                "board": board,
                "board_label": t.get("board_label") or BOARD_LABELS.get(board, board),
            }
        info = sec_by_code.get(code)
        if info:
            return info
        inst = "ETF" if code.startswith(("51", "15", "56", "58", "50")) else "STOCK"
        board = "ETF" if inst == "ETF" else ("STAR" if is_star_stock(code, inst) else "MAIN")
        return {
            "code": code,
            "name": code,
            "instrument_type": inst,
            "board": board,
            "board_label": BOARD_LABELS.get(board, board),
        }

    classes = {code: asset_class_of(code, get_meta(code)) for code in all_codes}

    # 识别缺价 / 停牌 / 受限不可卖数量
    unexecutable_items: list[dict] = [dict(x) for x in (unmatched_items or ())]
    suspended_codes: set[str] = set()
    missing_price_codes: set[str] = set()
    sellable_map: dict[str, Qty] = {}
    held_values: dict[str, float] = {}
    unvalued_count = len(unexecutable_items)

    for code in all_codes:
        sp = snaps.get(code, {})
        px = prices.get(code, 0.0)
        is_missing = bool(sp.get("is_missing_price")) or px <= 0
        is_susp = bool(sp.get("is_suspended") or target_items.get(code, {}).get("pending_quote"))
        if is_missing:
            missing_price_codes.add(code)
        if is_susp:
            suspended_codes.add(code)

    for code, qty in clean_holdings.items():
        meta = get_meta(code)
        px = prices.get(code, 0.0)
        pdate = price_dates.get(code, "")
        note = snaps.get(code, {}).get("price_note")
        if note:
            warn_list.append(f"[{acct_tag}] {code}({meta['name']})：{note}")
        if code in missing_price_codes:
            held_values[code] = 0.0
            sellable_map[code] = 0
            unvalued_count += 1
            unexecutable_items.append({
                "account_id": acct_tag,
                "code": code,
                "name": meta["name"],
                "instrument_type": meta["instrument_type"],
                "board_label": meta["board_label"],
                "held_qty": qty,
                "sellable_qty": 0,
                "restricted_qty": qty,
                "price": None,
                "price_date": pdate,
                "market_value": None,
                "status": "缺参考价",
                "reason": "缺少有效收盘价、净值或克价，暂不计入市值与交易指令",
            })
            warn_list.append(f"[{acct_tag}] 持仓 {code}({meta['name']}) 缺少有效估值价格，已单列为待核价。")
            continue

        held_values[code] = round(position_value(qty, px), 2)
        if code in suspended_codes:
            sellable_map[code] = 0
            pending = target_items.get(code, {}).get("pending_quote")
            reason = (target_items[code].get("quote_reason") or "目标报价待核，当前价格仅作估值") if pending else (
                f"最后交易日 {pdate or '未知'}（当日停牌无成交），参考价估值但不可买卖"
            )
            unexecutable_items.append({
                "account_id": acct_tag,
                "code": code,
                "name": meta["name"],
                "instrument_type": meta["instrument_type"],
                "board_label": meta["board_label"],
                "held_qty": qty,
                "sellable_qty": 0,
                "restricted_qty": qty,
                "price": px,
                "price_date": pdate,
                "market_value": held_values[code],
                "status": "目标待核" if pending else (f"停牌({pdate})" if pdate else "停牌"),
                "reason": reason,
            })
            warn_list.append(f"[{acct_tag}] 持仓 {code}({meta['name']}) {reason}，暂不生成委托。")
            continue

        # 正常交易日：计算可卖与受限股数
        s_qty = qty if sellable_holdings is None else min(qty, max(0, qty_of(sellable_holdings.get(code, 0))))
        sellable_map[code] = s_qty
        r_qty = qty - s_qty
        if r_qty > 0:
            why = (restricted_reasons or {}).get(code) or "受限持仓（T+1 或锁定未到期），明日开盘不可卖出"
            unexecutable_items.append({
                "account_id": acct_tag,
                "code": code,
                "name": meta["name"],
                "instrument_type": meta["instrument_type"],
                "board_label": meta["board_label"],
                "held_qty": qty,
                "sellable_qty": s_qty,
                "restricted_qty": r_qty,
                "price": px,
                "price_date": pdate,
                "market_value": round(position_value(r_qty, px), 2),
                "status": "受限不可卖",
                "reason": why,
            })
            unit = HOLDING_UNITS[meta["instrument_type"]]
            warn_list.append(f"[{acct_tag}] {code}({meta['name']}) 有 {r_qty:,} {unit}处于受限状态（{why}），已排除卖出清单。")

    current_holdings = [
        {**get_meta(code), "account_id": acct_tag, "code": get_meta(code).get("code", code),
         "sleeve": classes[code], "qty": qty, "price": prices.get(code) if code not in missing_price_codes else None,
         "price_date": price_dates.get(code, ""), "market_value": held_values[code] if code not in missing_price_codes else None,
         "sellable_qty": sellable_map[code], "is_suspended": code in suspended_codes,
         "lots": (lots_by_code or {}).get(code, [])}
        for code, qty in clean_holdings.items()
    ] + [
        {**row, "sleeve": "OTHER", "qty": row["held_qty"]}
        for row in unmatched_items or ()
    ]

    current_market_value = round(sum(held_values.values()), 2)
    current_total_assets = round(current_market_value + cur_cash, 2)
    post_deposit_assets = round(current_total_assets + add_cash, 2)

    # 目标资产池内若存在停牌/缺价标的，禁止买入并如实说明
    tradable_targets: dict[str, dict] = {}
    for code, t in target_items.items():
        if code in missing_price_codes or code in suspended_codes:
            if code not in clean_holdings:
                unexecutable_items.append({
                    "account_id": acct_tag,
                    "code": code,
                    "name": t["name"],
                    "instrument_type": t["instrument_type"],
                    "board_label": t.get("board_label") or BOARD_LABELS.get(t.get("board", "MAIN"), "股票"),
                    "held_qty": 0,
                    "sellable_qty": 0,
                    "restricted_qty": 0,
                    "price": prices.get(code),
                    "price_date": price_dates.get(code, ""),
                    "market_value": 0.0,
                    "status": "目标待核" if t.get("pending_quote") else "目标停牌/缺价",
                    "reason": (t.get("quote_reason") if t.get("pending_quote") else "") or "目标停牌或缺少收盘价，跳过买入",
                })
                warn_list.append(f"[{acct_tag}] 目标标的 {code}({t['name']}) 停牌或缺价，已跳过买入。")
            continue
        tradable_targets[code] = t

    target_assets = [
        {**t, "code": code, "sleeve": classes[code], "price": prices.get(code), "is_suspended": code not in tradable_targets}
        for code, t in target_items.items()
    ]
    portfolio_inputs = {"current_holdings": current_holdings, "target_assets": target_assets}

    ref_day_candidates = [d for d in price_dates.values() if d]
    ref_day_str = max(ref_day_candidates) if ref_day_candidates else (as_of or datetime.now(BJ).date().isoformat())
    ref_day = date.fromisoformat(as_of) if as_of else date.fromisoformat(ref_day_str)
    exec_day = next_trading_day("SSE", ref_day).isoformat()

    if post_deposit_assets <= 0:
        end_cash_zero = round(cur_cash + add_cash, 2)
        return {
            "as_of": as_of or ref_day.isoformat(),
            "exec_day": exec_day,
            "source_label": source_label,
            "account_id": acct_tag,
            "cash_policy": policy,
            "strategy_key": strategy_key,
            "strategy_meta": strategy_meta or {},
            "strategy_note": strategy_note,
            "incremental_only": incremental_only,
            "min_trade_pct": min_pct,
            "warnings": [*warn_list, f"[{acct_tag}] 当前净资产（持仓市值 + 现金 + 新增资金）不大于 0，无法生成买入调仓指令。"],
            **portfolio_inputs,
            "sell_orders": [],
            "buy_orders": [],
            "hold_items": [],
            "unexecutable_items": unexecutable_items,
            "skipped_targets": [],
            "class_compare": [],
            "band_status": None,
            "lot_band_alerts": [],
            "small_capital_alert": False,
            "price_dates_mixed": len(set(ref_day_candidates)) > 1,
            "price_date_min": min(ref_day_candidates) if ref_day_candidates else "",
            "price_date_max": max(ref_day_candidates) if ref_day_candidates else "",
            "summary": {
                "current_market_value": current_market_value,
                "current_cash": cur_cash,
                "current_total_assets": current_total_assets,
                "extra_cash": add_cash,
                "post_deposit_assets": post_deposit_assets,
                "sell_count": 0,
                "sell_gross": 0.0,
                "sell_commission": 0.0,
                "sell_stamp_duty": 0.0,
                "sell_fee": 0.0,
                "sell_fee_min5": 0.0,
                "sell_net_proceeds": 0.0,
                "available_cash_for_buy": end_cash_zero,
                "buy_count": 0,
                "buy_gross": 0.0,
                "buy_fee": 0.0,
                "buy_fee_min5": 0.0,
                "buy_total_cost": 0.0,
                "hold_count": 0,
                "hold_value": 0.0,
                "unexecutable_count": len(unexecutable_items),
                "unvalued_count": unvalued_count,
                "total_commission": 0.0,
                "total_stamp_duty": 0.0,
                "total_fees": 0.0,
                "total_fees_min5": 0.0,
                "total_fees_min5_diff": 0.0,
                "ending_market_value": current_market_value,
                "ending_cash": end_cash_zero,
                "ending_total_assets": post_deposit_assets,
                "turnover_one_way": 0.0,
                "cash_conserved": True,
                "accounting_diff": 0.0,
            },
        }

    # 目标资本基数：residual_keep 且当前有持仓且现金>=0 时，保留既有整手现金不动
    target_capital = (
        round(current_market_value + add_cash, 2)
        if (policy == "residual_keep" and current_market_value > 0 and cur_cash >= 0)
        else post_deposit_assets
    )

    eff_targets, consolidated_skipped = _consolidate_stock_sleeve(
        tradable_targets, prices, clean_holdings, target_capital
    )
    if consolidated_skipped:
        kept_stock_cnt = sum(1 for t in eff_targets.values() if t["instrument_type"] == "STOCK")
        consolidation_msg = (
            f"当前资金规模下股票池原 {kept_stock_cnt + len(consolidated_skipped)} 只中有 {len(consolidated_skipped)} 只目标不足 1 手，"
            f"已自动浓缩至高权重可买前 {kept_stock_cnt} 只并重新归一，保持股票大类配置比例不漂移。"
        )
        strategy_note = f"{strategy_note} {consolidation_msg}".strip()
        warn_list.append(consolidation_msg)

    sell_orders: list[dict] = []
    buy_orders: list[dict] = []
    hold_items: list[dict] = []
    skipped_targets: list[dict] = list(consolidated_skipped)

    allocate_by_sleeve = strategy_key.startswith("alloc:") and (
        bool(clean_holdings) or sleeve_budgets is not None or (rotate_stocks and max_stocks > 0)
        or any(code in CROSS_BORDER_ETFS for code in eff_targets)
    )
    use_sleeves = allocate_by_sleeve or any(get_meta(c)["instrument_type"] in FRACTIONAL_TYPES for c in clean_holdings)
    blocked_cash_total = 0.0
    limit_query_codes = {code for code in set(clean_holdings) | set(eff_targets)
                         if use_sleeves and get_meta(code)["instrument_type"] == "OTC_FUND"}
    fund_limits = fetch_fund_realtime_limits(limit_query_codes) if limit_query_codes else {}
    if use_sleeves:
        eff_targets, blocked_cash_total = _targets_by_sleeve(
            target_items, eff_targets, held_values, sellable_map, prices,
            classes, get_meta, target_capital, allocate_by_sleeve, sleeve_budgets,
            rotate_stocks=rotate_stocks, fund_limits=fund_limits, warn_list=warn_list,
            keep_cap=keep_cap, max_stocks=max_stocks,
        )

    final_qty: dict[str, Qty] = dict(clean_holdings)
    handled_as_trade: set[str] = set()
    if not use_sleeves:
        blocked_cash_total = sum(
            max(0., target["weight"] * target_capital - held_values.get(code, 0.))
            for code, target in target_items.items()
            if code not in tradable_targets and target["instrument_type"] == "ETF"
            and is_cross_border_etf(code, dict(target, sleeve=classes[code]))
        )
    cash_weights = target_items if use_sleeves or blocked_cash_total else eff_targets
    cash_target = max(0.0, 1.0 - sum(t["weight"] for t in cash_weights.values()))
    if use_sleeves:
        cash_target += sum(t["weight"] for c, t in target_items.items() if classes[c] == "CASH")
        if sleeve_budgets is not None:
            cash_target = sleeve_budgets.get("CASH", 0.0) / target_capital
        cash_target -= sum(t["weight"] for c, t in eff_targets.items() if classes[c] == "CASH")
    reserve_ratio = float((strategy_meta or {}).get("reserve_ratio", 0.0) or 0.0)
    total_cash_reserve_ratio = max(
        reserve_ratio,
        float((strategy_meta or {}).get("total_cash_reserve_ratio", 0.0) or 0.0),
    )
    cash_floor = round(max(0.0, cash_target, total_cash_reserve_ratio) * target_capital, 2)
    reserved_cash = cur_cash if (policy == "residual_keep" and current_market_value > 0 and cur_cash > 0) else 0.0
    quote_previews = []
    blocked_codes = set()
    session = last_closed_session()
    for asset in target_assets:
        code = asset["code"]
        meta = get_meta(code)
        if meta["instrument_type"] != "ETF" or not is_cross_border_etf(code, {**snaps.get(code, {}), **meta, **asset}):
            continue
        asset["is_cross_border"] = True
        snap = dict(snaps.get(code, {}), code=code, is_cross_border=True)
        if (round(prices.get(code) or 0., 4) != round(snap.get("close") or 0., 4)
                or price_dates.get(code) != snap.get("price_date") or (as_of and as_of < session)):
            snap.update(close=prices.get(code), price_date=None)
        quote = snaps[code] = etf_quote(snap, session)
        premium = quote["premium"]
        asset["quote_ready"] = quote["current_price"] and (premium is None or premium <= CROSS_BORDER_PREMIUM_BLOCK)
        asset["nav_date"] = quote["nav_date"]
        asset["premium"] = premium
        asset["price_date"] = quote.get("price_date")
        if asset["quote_ready"]:
            continue
        blocked_codes.add(code)
        if code not in eff_targets:
            continue
        target = eff_targets[code]
        held_value = held_values.get(code, 0.)
        gap = round(target_capital * target["weight"] - held_value, 2)
        if gap <= 0:
            continue
        reason = "缺少当日有效市价" if premium is None else f"同日收盘溢价 {premium:+.2%}，超过原方案 5% 上限"
        if quote["historical_premium"] is not None:
            reason += f"（{quote['nav_date']} 历史同日 {quote['historical_premium']:+.2%}）"
        reference_qty = int(Decimal(str(gap)) // (Decimal(str(prices[code])) * 100)) * 100 if quote["current_price"] else 0
        if reference_qty:
            reason += f"。按全部差额、未扣费，以 {prices[code]:.3f} 元估算 {reference_qty:,} 份，约 {prices[code] * reference_qty:,.2f} 元"
        quote_previews.append(dict(account_id=acct_tag, code=code, name=meta["name"], target_gap=gap,
                                   reference_qty=reference_qty, price=prices.get(code), price_date=quote.get("price_date"),
                                   pending_quote=True, reason=reason, nav_date=quote["nav_date"],
                                   historical_premium=quote["historical_premium"], premium=premium))
        warn_list.append(f"[{acct_tag}] {code} {reason}。目标缺口 {gap:,.2f} 元暂不买入，不转配其他基金。")
        blocked_cash_total += gap
        eff_targets[code] = {**target, "weight": held_value / target_capital, "sleeve_target": True}

    # ------------------------------------------------------------
    # 模式 B：仅增量买入不卖出（定投无税再平衡模式）
    # ------------------------------------------------------------
    if incremental_only:
        available_cash = round(cur_cash + add_cash, 2)
        usable_cash = max(0.0, round(available_cash - reserved_cash, 2))
        deploy_budget = max(0.0, round(usable_cash - cash_floor - blocked_cash_total, 2))
        deficits: list[dict] = []

        for code, t in eff_targets.items():
            if code in blocked_codes or code in suspended_codes or code in missing_price_codes:
                continue
            px = prices.get(code, 0.0)
            if px <= 0:
                continue
            meta = get_meta(code)
            held = clean_holdings.get(code, 0)
            cur_val = held_values.get(code, 0.0)
            cur_w = cur_val / target_capital if target_capital > 0 else 0.0
            tgt_w = float(t["weight"])
            tgt_amt = target_capital * tgt_w
            deficit = max(0.0, tgt_amt - cur_val)
            if deficit > 0:
                deficits.append({
                    "code": code,
                    "meta": meta,
                    "held": held,
                    "cur_val": cur_val,
                    "cur_w": cur_w,
                    "tgt_w": tgt_w,
                    "tgt_amt": tgt_amt,
                    "tgt_qty": calc_target_qty(code, meta["instrument_type"], px, tgt_amt),
                    "price": px,
                    "deficit": deficit,
                    "source": t.get("source", ""),
                })

        total_deficit = sum(d["deficit"] for d in deficits)
        deficits.sort(key=lambda d: (-d["deficit"], d["code"]))

        bought_by_code: dict[str, int] = {}
        if total_deficit > 0 and deploy_budget > 0:
            scale = min(1.0, deploy_budget / total_deficit)
            for d in deficits:
                alloc_amt = d["deficit"] * scale
                desired = _desired_buy_qty(d["code"], d["meta"]["instrument_type"], d["price"], alloc_amt)
                buy_qty = calc_buy_qty_for_cash(
                    d["code"], d["meta"]["instrument_type"], d["price"], desired, deploy_budget
                )
                if buy_qty > 0:
                    amt = round(position_value(buy_qty, d["price"]), 2)
                    fee = calc_fee_detail(d["meta"]["instrument_type"], "BUY", amt)
                    cost = round(amt + fee.total, 2)
                    deploy_budget = round(deploy_budget - cost, 2)
                    bought_by_code[d["code"]] = buy_qty

            for d in deficits:
                code = d["code"]
                inst = d["meta"]["instrument_type"]
                px = d["price"]
                already = bought_by_code.get(code, 0)
                rem_deficit = d["deficit"] - position_value(already, px)
                if rem_deficit <= 0 or deploy_budget <= 0:
                    continue
                if inst in FRACTIONAL_TYPES:
                    desired = _desired_buy_qty(code, inst, px, rem_deficit)
                    add_q = calc_buy_qty_for_cash(code, inst, px, desired, deploy_budget)
                    deploy_budget = round(deploy_budget - round(position_value(add_q, px), 2), 2)
                    if add_q:
                        bought_by_code[code] = already + add_q
                    continue
                min_lot, unit = _lot_params(code, inst)
                extra_cap = int(rem_deficit // px)
                if already == 0:
                    if extra_cap < min_lot:
                        continue
                    extra_desired = (extra_cap // unit) * unit
                    add_q = calc_buy_qty_for_cash(code, inst, px, extra_desired, deploy_budget)
                else:
                    extra_desired = (extra_cap // unit) * unit
                    if extra_desired < unit:
                        continue
                    add_q = 0
                    trial = extra_desired
                    while trial >= unit:
                        new_total_amt = round((already + trial) * px, 2)
                        old_total_amt = round(already * px, 2)
                        new_cost = round(new_total_amt + calc_fee_detail(inst, "BUY", new_total_amt).total, 2)
                        old_cost = round(old_total_amt + calc_fee_detail(inst, "BUY", old_total_amt).total, 2)
                        delta_cost = round(new_cost - old_cost, 2)
                        if delta_cost <= deploy_budget + 1e-9:
                            add_q = trial
                            deploy_budget = round(deploy_budget - delta_cost, 2)
                            break
                        trial -= unit
                    if add_q > 0:
                        bought_by_code[code] = already + add_q
                    continue

                if add_q > 0:
                    amt = round(add_q * px, 2)
                    fee = calc_fee_detail(inst, "BUY", amt)
                    cost = round(amt + fee.total, 2)
                    deploy_budget = round(deploy_budget - cost, 2)
                    bought_by_code[code] = add_q

        deficit_map = {d["code"]: d for d in deficits}
        for code, d in deficit_map.items():
            buy_qty = bought_by_code.get(code, 0)
            if buy_qty > 0:
                amt = round(position_value(buy_qty, d["price"]), 2)
                fee = calc_fee_detail(d["meta"]["instrument_type"], "BUY", amt)
                cost = round(amt + fee.total, 2)
                final_qty[code] = d["held"] + buy_qty
                handled_as_trade.add(code)
                reason = (
                    f"定投增量新建（缺口 {d['deficit']:,.0f} 元 · 目标 {d['tgt_w'] * 100:.2f}%）"
                    if d["held"] == 0
                    else f"定投低配补仓（现 {d['cur_w'] * 100:.1f}% → 目标 {d['tgt_w'] * 100:.1f}%）"
                )
                order_obj = {
                    "account_id": acct_tag,
                    "code": d["meta"].get("code", code),
                    "position_key": code,
                    "name": d["meta"]["name"],
                    "instrument_type": d["meta"]["instrument_type"],
                    "board_label": d["meta"]["board_label"],
                    "held_qty": d["held"],
                    "target_qty": d["tgt_qty"],
                    "trade_qty": buy_qty,
                    "after_qty": d["held"] + buy_qty,
                    "price": d["price"],
                    "price_date": price_dates.get(code, ""),
                    "trade_amount": amt,
                    "commission": fee.commission,
                    "stamp_duty": 0.0,
                    "fee": fee.total,
                    "fee_min5": fee.min5_total,
                    "fee_min5_diff": fee.min5_diff,
                    "cash_impact": cost,
                    "current_weight": d["cur_w"],
                    "target_weight": d["tgt_w"],
                    "reason": reason,
                    "source": d["source"],
                }
                warn_list.extend(_attach_risk_flags(order_obj, snaps.get(code), "BUY"))
                buy_orders.append(order_obj)
            elif d["held"] == 0:
                min_need = _min_lot_amount(code, d["meta"]["instrument_type"], d["price"])
                skipped_targets.append({
                    "code": code,
                    "name": d["meta"]["name"],
                    "board_label": d["meta"]["board_label"],
                    "target_weight": d["tgt_w"],
                    "price": d["price"],
                    "price_date": price_dates.get(code, ""),
                    "min_lot_amount": round(min_need, 2),
                    "reason": f"本次增量资金分摊不足 1 手（约需 {min_need:,.0f} 元）或余款已分配完",
                })

        for code, qty in clean_holdings.items():
            if code in handled_as_trade or code in suspended_codes or code in missing_price_codes:
                continue
            meta = get_meta(code)
            px = prices.get(code, 0.0)
            cur_val = held_values.get(code, 0.0)
            cur_w = cur_val / target_capital if target_capital > 0 else 0.0
            t = eff_targets.get(code)
            tgt_w = float(t["weight"]) if t else 0.0
            if t and t.get("sleeve_target"):
                reason = f"计入{CLASS_LABELS[classes[code]]}大类，现仓抵扣同类目标"
            elif tgt_w <= 0:
                reason = "定投不卖模式：策略外持仓暂保留，免缴印花税"
            elif cur_w >= tgt_w:
                reason = "定投不卖模式：当前已超配，暂不加仓靠新资金自然稀释"
            else:
                reason = "定投不卖模式：可分配现金不足 1 手，暂保持现仓"
            hold_items.append({
                "account_id": acct_tag,
                "code": meta.get("code", code),
                "name": meta["name"],
                "instrument_type": meta["instrument_type"],
                "board_label": meta["board_label"],
                "held_qty": qty,
                "target_qty": calc_target_qty(code, meta["instrument_type"], px, target_capital * tgt_w) if px > 0 else 0,
                "price": px,
                "price_date": price_dates.get(code, ""),
                "market_value": cur_val,
                "current_weight": cur_w,
                "target_weight": tgt_w,
                "weight_diff": cur_w - tgt_w,
                "reason": reason,
            })

    # ------------------------------------------------------------
    # 模式 A：标准先卖后买再平衡
    # ------------------------------------------------------------
    else:
        eff_all_codes = sorted(set(clean_holdings.keys()) | set(eff_targets.keys()))
        plan_rows: dict[str, dict] = {}
        for code in eff_all_codes:
            meta = get_meta(code)
            px = prices.get(code, 0.0)
            held = clean_holdings.get(code, 0)
            s_qty = sellable_map.get(code, held)
            cur_val = held_values.get(code, 0.0)
            cur_w = cur_val / target_capital if target_capital > 0 else 0.0
            t = eff_targets.get(code)
            tgt_w = float(t["weight"]) if t else 0.0
            tgt_amt = target_capital * tgt_w
            tgt_qty = calc_target_qty(code, meta["instrument_type"], px, tgt_amt) if (px > 0 and tgt_w > 0) else 0
            if t and t.get("sleeve_target") and abs(tgt_amt - cur_val) < 0.005:
                tgt_qty = held
            plan_rows[code] = {
                "code": code,
                "meta": meta,
                "price": px,
                "held": held,
                "sellable": s_qty,
                "cur_val": cur_val,
                "cur_w": cur_w,
                "tgt_w": tgt_w,
                "tgt_amt": tgt_amt,
                "tgt_qty": tgt_qty,
                "source": t.get("source", "") if t else "",
            }

        sale_budget = None
        if blocked_cash_total > 0:
            required = cash_floor + blocked_cash_total + reserved_cash - cur_cash - add_cash
            for code, row in plan_rows.items():
                if code in blocked_codes or code in suspended_codes or code in missing_price_codes:
                    continue
                if row["held"] and abs(row["cur_w"] - row["tgt_w"]) < min_pct:
                    continue
                kind = row["meta"]["instrument_type"]
                qty = _desired_buy_qty(code, kind, row["price"], row["tgt_amt"] - row["cur_val"])
                if qty > 0:
                    amount = position_value(qty, row["price"])
                    required += amount + calc_fee_detail(kind, "BUY", amount).total
            sale_budget = max(0., round(required, 2))

        # 第一步：先卖（严守可卖股数、跳过停牌与缺价）
        sold_codes: set[str] = set()
        sell_priority = sorted(plan_rows, key=lambda code: plan_rows[code]["tgt_w"] > 0) if sale_budget is not None else plan_rows
        for code in sell_priority:
            row = plan_rows[code]
            if row["held"] <= 0 or row["price"] <= 0:
                continue
            if code in suspended_codes or code in missing_price_codes:
                continue
            if row["sellable"] <= 0 or row["held"] <= row["tgt_qty"]:
                continue
            if row["tgt_w"] > 0 and abs(row["cur_w"] - row["tgt_w"]) < min_pct:
                continue

            # 若有部分受限股，目标卖后余仓不低于受限部分，最多卖掉全部可卖份额
            inst = row["meta"]["instrument_type"]
            t = eff_targets.get(code, {})
            if t.get("sleeve_target") and row["tgt_amt"] > 0:
                max_reduce = calc_target_qty(code, inst, row["price"], row["cur_val"] - row["tgt_amt"])
            else:
                max_reduce = row["held"] - row["tgt_qty"]
            sell_qty = calc_sell_qty(code, inst, row["sellable"], max(0, row["sellable"] - max_reduce))
            if row["tgt_w"] <= 0:
                sell_qty = row["sellable"]
            if sale_budget is not None and row["tgt_w"] > 0:
                holders = sale_accounts[code] if sale_accounts is not None else [
                    (acct_tag, row["held"], row["sellable"], (lots_by_code or {}).get(code, []))
                ]
                cap = _sale_for_net(code, inst, row["price"], sell_qty, sale_budget, holders, exec_day)
                sell_qty = min(sell_qty, calc_sell_qty(code, inst, row["sellable"], max(0, row["sellable"] - cap)))
            if sell_qty <= 0 or sell_qty > row["sellable"]:
                continue

            gross = round(position_value(sell_qty, row["price"]), 2)
            short_fee = (_otc_short_fee((lots_by_code or {}).get(code, []), sell_qty, row["price"], exec_day)
                         if inst == "OTC_FUND" and sale_accounts is None else 0.0)
            fee = calc_fee_detail(inst, "SELL", gross, short_fee=short_fee)
            net_proceeds = round(gross - fee.total, 2)
            final_qty[code] = row["held"] - sell_qty
            handled_as_trade.add(code)
            sold_codes.add(code)

            if t.get("sleeve_target"):
                reason = f"{CLASS_LABELS[classes[code]]}大类超配，按大类净差额减仓"
            elif row["tgt_w"] <= 0:
                reason = (
                    f"策略已剔除，卖出全部可卖数量（另有 {row['held'] - sell_qty:,} 受限锁定）"
                    if sell_qty < row["held"]
                    else "策略已剔除，清仓回笼现金"
                )
            elif final_qty[code] == 0:
                reason = f"目标不足 1 手或大幅超配，清仓释放资金（目标 {row['tgt_w'] * 100:.2f}%）"
            else:
                reason = (
                    f"超配减仓（现 {row['cur_w'] * 100:.1f}% → 目标 {row['tgt_w'] * 100:.1f}%，"
                    f"偏离 {(row['cur_w'] - row['tgt_w']) * 100:+.1f}%）"
                )
            order_obj = {
                "account_id": acct_tag,
                "code": row["meta"].get("code", code),
                "position_key": code,
                "name": row["meta"]["name"],
                "instrument_type": row["meta"]["instrument_type"],
                "board_label": row["meta"]["board_label"],
                "held_qty": row["held"],
                "sellable_qty": row["sellable"],
                "target_qty": row["tgt_qty"],
                "trade_qty": sell_qty,
                "after_qty": row["held"] - sell_qty,
                "price": row["price"],
                "price_date": price_dates.get(code, ""),
                "trade_amount": gross,
                "commission": fee.commission,
                "stamp_duty": fee.stamp_duty,
                "fee": fee.total,
                "fee_min5": fee.min5_total,
                "fee_min5_diff": fee.min5_diff,
                "cash_impact": net_proceeds,
                "current_weight": row["cur_w"],
                "target_weight": row["tgt_w"],
                "reason": reason,
                "source": row["source"],
            }
            warn_list.extend(_attach_risk_flags(order_obj, snaps.get(code), "SELL"))
            if sale_accounts is not None:
                parts = list(_account_sales(order_obj, sale_accounts[code], exec_day))
                executed = sum(part["trade_qty"] for part in parts)
                final_qty[code] = row["held"] - executed
                if executed != sell_qty:
                    warn_list.append(f"{code} 分户可卖数量和整手限制使本次少卖 {sell_qty-executed}，已按实际可卖量计算买入预算。")
                sell_orders.extend(parts)
                if sale_budget is not None:
                    sale_budget = round(sale_budget - sum(part["cash_impact"] for part in parts), 2)
                continue
            if inst == "OTC_FUND":
                order_obj["risk_tags"].append(f"7天内赎回费预计 {short_fee:,.2f} 元" if short_fee
                                              else "持有不足7天赎回费较高，请核对各笔持有天数")
            sell_orders.append(order_obj)
            if sale_budget is not None:
                sale_budget = round(sale_budget - net_proceeds, 2)

        if total_cash_reserve_ratio:
            needed = round(target_capital * total_cash_reserve_ratio - cur_cash - add_cash - sum(item["cash_impact"] for item in sell_orders), 2)
            if needed > 0:
                holders = sale_accounts if sale_accounts is not None else {
                    code: [(acct_tag, qty, sellable_map[code], (lots_by_code or {}).get(code, []))]
                    for code, qty in clean_holdings.items()}
                _complete_cash_reserve(needed, sell_orders, plan_rows, holders, exec_day, final_qty,
                                       blocked_codes | suspended_codes | missing_price_codes, snaps)
                sold_codes.update(item["position_key"] for item in sell_orders)
                handled_as_trade.update(sold_codes)
        # 卖出净回笼 + 现有现金 + 新增转入 = 本户买单绝对现金上限
        total_sell_net = round(sum(o["cash_impact"] for o in sell_orders), 2)
        available_cash = round(cur_cash + add_cash + total_sell_net, 2)
        remaining_cash = max(0.0, round(available_cash - reserved_cash, 2))

        # 第二步·第 1 轮：按向下取整的目标整手数优先满足大缺口标的
        buy_candidates = []
        for code, row in plan_rows.items():
            if row["tgt_w"] <= 0 or row["price"] <= 0 or code in sold_codes:
                continue
            if code in blocked_codes or code in suspended_codes or code in missing_price_codes:
                continue
            if row["held"] > 0 and abs(row["cur_w"] - row["tgt_w"]) < min_pct:
                continue
            gap_amt = max(0.0, row["tgt_amt"] - row["cur_val"])
            inst = row["meta"]["instrument_type"]
            if eff_targets[code].get("sleeve_target"):
                desired_buy = _desired_buy_qty(code, inst, row["price"], gap_amt)
            else:
                raw_buy = row["tgt_qty"] - row["held"]
                if raw_buy <= 0:
                    continue
                _, step_u = _lot_params(code, inst)
                desired_buy = (raw_buy // step_u) * step_u
            buy_candidates.append((gap_amt, desired_buy, row))

        buy_qty_map: dict[str, int] = {}
        pass2_topped: set[str] = set()
        pass1_desired_map: dict[str, int] = {}

        buy_candidates.sort(key=lambda item: (-item[0], item[2]["code"]))
        effective_cash_floor = round(cash_floor + blocked_cash_total, 2)
        for gap_amt, desired_buy, row in buy_candidates:
            code = row["code"]
            inst = row["meta"]["instrument_type"]
            px = row["price"]
            pass1_desired_map[code] = desired_buy
            buy_cash = max(0.0, round(remaining_cash - effective_cash_floor, 2)) if (use_sleeves or total_cash_reserve_ratio or blocked_cash_total > 0) else remaining_cash
            buy_qty = calc_buy_qty_for_cash(code, inst, px, desired_buy, buy_cash)
            if buy_qty > 0:
                amt = round(position_value(buy_qty, px), 2)
                fee = calc_fee_detail(inst, "BUY", amt)
                cost = round(amt + fee.total, 2)
                remaining_cash = round(remaining_cash - cost, 2)
                buy_qty_map[code] = buy_qty
                final_qty[code] = row["held"] + buy_qty

        # 第二步·第 2 轮：余款逐手补齐（优先最低配大类与标的，严守不透支现金）
        target_cls_val: dict[str, float] = {}
        for c, t in eff_targets.items():
            cls = classes[c]
            target_cls_val[cls] = target_cls_val.get(cls, 0.0) + float(t["weight"]) * target_capital

        sweep_codes = [
            c for c, row in plan_rows.items()
            if row["tgt_w"] > 0 and row["price"] > 0 and c not in sold_codes
            and row["meta"]["instrument_type"] not in FRACTIONAL_TYPES
            and (not use_sleeves or row["tgt_amt"] > row["cur_val"])
            and c not in blocked_codes and c not in suspended_codes and c not in missing_price_codes
        ]
        while not blocked_cash_total and remaining_cash > cash_floor + 1.0 and sweep_codes:
            sweepable = round(remaining_cash - cash_floor, 2)
            cur_cls_val: dict[str, float] = {}
            for c, q in final_qty.items():
                if q > 0 and prices.get(c, 0.0) > 0:
                    cls = classes[c]
                    cur_cls_val[cls] = cur_cls_val.get(cls, 0.0) + position_value(q, prices[c])

            best_pick = None
            best_score = None
            high_idle_cash = sweepable > 0.018 * target_capital

            for c in sweep_codes:
                row = plan_rows[c]
                inst = row["meta"]["instrument_type"]
                px = row["price"]
                already_buy = buy_qty_map.get(c, 0)
                min_l, step_u = _lot_params(c, inst)
                step_qty = step_u if already_buy > 0 else min_l

                new_amt = round((already_buy + step_qty) * px, 2)
                old_amt = round(already_buy * px, 2)
                new_cost = round(new_amt + calc_fee_detail(inst, "BUY", new_amt).total, 2)
                old_cost = round(old_amt + calc_fee_detail(inst, "BUY", old_amt).total, 2)
                delta_cost = round(new_cost - old_cost, 2)
                if delta_cost > sweepable + 1e-9 or delta_cost > remaining_cash + 1e-9:
                    continue

                cls = classes[c]
                cls_gap = target_cls_val.get(cls, 0.0) - cur_cls_val.get(cls, 0.0)
                asset_gap = row["tgt_amt"] - position_value(final_qty.get(c, 0), px)
                step_val = step_qty * px

                reduces_cls_err = cls_gap > 0 and (step_val < 2.0 * cls_gap)
                safe_underweight_fill = (
                    high_idle_cash and cls_gap > 0 and (step_val - cls_gap) <= 0.035 * target_capital
                )
                if not (reduces_cls_err or safe_underweight_fill):
                    continue
                if asset_gap <= .005 or (c in CROSS_BORDER_ETFS and asset_gap * 2 <= step_val):
                    continue

                score = (
                    1 if reduces_cls_err else 0,
                    round(cls_gap / target_capital, 6),
                    round(asset_gap / target_capital, 6),
                    row["tgt_w"],
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_pick = (c, step_qty, delta_cost)

            if best_pick is None:
                break
            c, step_qty, delta_cost = best_pick
            buy_qty_map[c] = buy_qty_map.get(c, 0) + step_qty
            final_qty[c] = plan_rows[c]["held"] + buy_qty_map[c]
            remaining_cash = round(remaining_cash - delta_cost, 2)
            pass2_topped.add(c)

        for code, row in plan_rows.items():
            if row["tgt_w"] <= 0 or row["price"] <= 0 or code in sold_codes:
                continue
            if code in suspended_codes or code in missing_price_codes:
                continue
            inst = row["meta"]["instrument_type"]
            px = row["price"]
            buy_qty = buy_qty_map.get(code, 0)
            if buy_qty > 0:
                amt = round(position_value(buy_qty, px), 2)
                fee = calc_fee_detail(inst, "BUY", amt)
                cost = round(amt + fee.total, 2)
                handled_as_trade.add(code)

                desired_p1 = pass1_desired_map.get(code, 0)
                if code in pass2_topped:
                    extra_tip = "（含余款整手补齐）"
                elif desired_p1 > 0 and buy_qty < desired_p1:
                    extra_tip = "（按余款顺延整手）"
                else:
                    extra_tip = ""
                if eff_targets[code].get("sleeve_target"):
                    reason = f"{CLASS_LABELS[classes[code]]}大类低配，按大类净差额补仓{extra_tip}"
                elif row["held"] == 0:
                    reason = f"新建目标仓位（目标 {row['tgt_w'] * 100:.2f}%）{extra_tip}"
                else:
                    reason = f"低配补仓（现 {row['cur_w'] * 100:.1f}% → 目标 {row['tgt_w'] * 100:.1f}%）{extra_tip}"
                order_obj = {
                    "account_id": acct_tag,
                    "code": row["meta"].get("code", code),
                    "position_key": code,
                    "name": row["meta"]["name"],
                    "instrument_type": inst,
                    "board_label": row["meta"]["board_label"],
                    "held_qty": row["held"],
                    "target_qty": row["tgt_qty"],
                    "trade_qty": buy_qty,
                    "after_qty": row["held"] + buy_qty,
                    "price": px,
                    "price_date": price_dates.get(code, ""),
                    "trade_amount": amt,
                    "commission": fee.commission,
                    "stamp_duty": 0.0,
                    "fee": fee.total,
                    "fee_min5": fee.min5_total,
                    "fee_min5_diff": fee.min5_diff,
                    "cash_impact": cost,
                    "current_weight": row["cur_w"],
                    "target_weight": row["tgt_w"],
                    "reason": reason,
                    "source": row["source"],
                }
                warn_list.extend(_attach_risk_flags(order_obj, snaps.get(code), "BUY"))
                buy_orders.append(order_obj)
            elif row["held"] == 0:
                min_lot_amount = _min_lot_amount(code, inst, px)
                skipped_reason = f"可分配金额不足最低下单金额 {min_lot_amount:,.2f} 元"
                skipped_targets.append({
                    "code": code,
                    "name": row["meta"]["name"],
                    "board_label": row["meta"]["board_label"],
                    "target_weight": row["tgt_w"],
                    "price": px,
                    "price_date": price_dates.get(code, ""),
                    "min_lot_amount": round(min_lot_amount, 2),
                    "reason": skipped_reason,
                })

        for code, qty in clean_holdings.items():
            if code in handled_as_trade or code in suspended_codes or code in missing_price_codes:
                continue
            row = plan_rows[code]
            diff_w = row["cur_w"] - row["tgt_w"]
            if eff_targets.get(code, {}).get("sleeve_target"):
                reason = f"计入{CLASS_LABELS[classes[code]]}大类，现仓抵扣同类目标"
            elif row["tgt_w"] > 0 and abs(diff_w) < min_pct:
                reason = f"偏差 {diff_w * 100:+.2f}% 在 ±{min_pct * 100:.1f}% 容忍带内，无需折腾"
            elif row["sellable"] == 0 and row["tgt_w"] <= 0:
                reason = "持有全部处于受限不可卖状态，保留待解锁"
            elif row["tgt_qty"] == row["held"]:
                reason = "当前整手股数已与目标完全对齐"
            else:
                reason = "差额不足 1 手或余款不足，保持现仓省手续费"
            hold_items.append({
                "account_id": acct_tag,
                "code": row["meta"].get("code", code),
                "name": row["meta"]["name"],
                "instrument_type": row["meta"]["instrument_type"],
                "board_label": row["meta"]["board_label"],
                "held_qty": qty,
                "target_qty": row["tgt_qty"],
                "price": row["price"],
                "price_date": price_dates.get(code, ""),
                "market_value": row["cur_val"],
                "current_weight": row["cur_w"],
                "target_weight": row["tgt_w"],
                "weight_diff": diff_w,
                "reason": reason,
            })

    sell_orders.sort(key=lambda x: (-x["trade_amount"], x["code"]))
    buy_orders.sort(key=lambda x: (-x["trade_amount"], x["code"]))
    hold_items.sort(key=lambda x: (-x["market_value"], x["code"]))
    skipped_targets.sort(key=lambda x: (-x["target_weight"], x["code"]))

    sell_gross = round(sum(o["trade_amount"] for o in sell_orders), 2)
    sell_commission = round(sum(o["commission"] for o in sell_orders), 2)
    sell_stamp_duty = round(sum(o["stamp_duty"] for o in sell_orders), 2)
    sell_fee = round(sum(o["fee"] for o in sell_orders), 2)
    sell_fee_min5 = round(sum(o["fee_min5"] for o in sell_orders), 2)
    sell_net_proceeds = round(sum(o["cash_impact"] for o in sell_orders), 2)

    available_cash_for_buy = round(cur_cash + add_cash + sell_net_proceeds, 2)

    buy_gross = round(sum(o["trade_amount"] for o in buy_orders), 2)
    buy_fee = round(sum(o["fee"] for o in buy_orders), 2)
    buy_fee_min5 = round(sum(o["fee_min5"] for o in buy_orders), 2)
    buy_total_cost = round(sum(o["cash_impact"] for o in buy_orders), 2)

    ending_cash = round(available_cash_for_buy - buy_total_cost, 2)
    ending_market_value = round(
        sum(round(position_value(q, prices[c]), 2) for c, q in final_qty.items()
            if q > 0 and prices.get(c, 0.0) > 0 and c not in missing_price_codes),
        2,
    )
    total_commission = round(sell_commission + buy_fee, 2)
    total_stamp_duty = sell_stamp_duty
    total_fees = round(sell_fee + buy_fee, 2)
    total_fees_min5 = round(sell_fee_min5 + buy_fee_min5, 2)
    total_fees_min5_diff = round(total_fees_min5 - total_fees, 2)
    ending_total_assets = round(ending_market_value + ending_cash, 2)
    accounting_diff = round((ending_total_assets + total_fees) - post_deposit_assets, 2)
    turnover_one_way = max(sell_gross, buy_gross) / post_deposit_assets if post_deposit_assets > 0 else 0.0
    hold_value = round(sum(h["market_value"] for h in hold_items), 2)
    no_overdraft = (ending_cash >= -1e-6) if available_cash_for_buy >= 0 else (buy_total_cost == 0.0)

    class_compare, band_status = _build_class_compare_and_band(
        clean_holdings=clean_holdings,
        final_qty=final_qty,
        target_items=target_items,
        prices=prices,
        classes=classes,
        cur_cash=cur_cash,
        add_cash=add_cash,
        ending_cash=ending_cash,
        current_market_value=current_market_value,
        post_deposit_assets=post_deposit_assets,
        ending_total_assets=ending_total_assets,
        is_band_scheme=is_band_scheme,
        band_pct=band_pct,
        cash_policy=policy,
    )

    # 明镜 P1-8：实盘边界警告（极小资金拦截 + 单手门槛破带报警）
    small_capital_alert = False
    lot_band_alerts: list[dict] = []

    if post_deposit_assets > 0 and (
        post_deposit_assets < 10_000.0
        or (
            len(target_items) >= 3
            and post_deposit_assets < 30_000.0
            and sum(o["trade_amount"] for o in buy_orders) + ending_market_value < 0.70 * post_deposit_assets
        )
    ):
        small_capital_alert = True
        warn_list.append(
            f"资金过小（{post_deposit_assets:,.2f} 元）不适用场内整手方案（100 股/份整手门槛易导致买偏或买不起 1 手），"
            f"建议改用场外按金额申购模式（/allocation?mode=otc）。"
        )

    check_band = band_pct if is_band_scheme else None
    if check_band and not small_capital_alert and policy == "invest_all" and not incremental_only:
        for cc in class_compare:
            if cc["key"] == "CASH":
                continue
            if abs(cc["after_drift"]) >= check_band:
                # 寻找该大类下最小一手金额，判断是否为单手门槛引起
                cls_targets = [
                    (c, prices.get(c, 0.0)) for c, t in target_items.items()
                    if classes[c] == cc["key"] and prices.get(c, 0.0) > 0
                ]
                min_lot_amt = min(
                    (px * (200 if is_star_stock(c, "STOCK") else 100) for c, px in cls_targets),
                    default=0.0,
                )
                if not cls_targets or (use_sleeves and any(
                    classes[c] == cc["key"] and get_meta(c)["instrument_type"] in FRACTIONAL_TYPES
                    for c in clean_holdings
                )):
                    continue
                hint = LOW_LOT_OTC_HINTS.get(cc["key"], "场外同类指数基金")
                msg = (
                    f"单手门槛破带警告：调仓后【{cc['label']}】预计占比 {cc['after_weight'] * 100:.1f}%"
                    f"（目标 {cc['target_weight'] * 100:.1f}%，偏离 {cc['after_drift'] * 100:+.1f}pp 仍超出 ±{check_band * 100:.0f}% 偏离带），"
                    f"因单手门槛约 {min_lot_amt:,.0f} 元难以精确凑整；建议改配{hint}按金额补齐或手动增减手数。"
                )
                lot_band_alerts.append({"class": cc["label"], "message": msg})
                warn_list.append(msg)

    # 去重保持顺序
    dedup_warnings = list(dict.fromkeys(warn_list))
    unique_dates = sorted(set(ref_day_candidates))

    return {
        "as_of": as_of or ref_day.isoformat(),
        "exec_day": exec_day,
        "source_label": source_label,
        "account_id": acct_tag,
        "cash_policy": policy,
        "strategy_key": strategy_key,
        "strategy_meta": strategy_meta or {},
        "strategy_note": strategy_note,
        "incremental_only": incremental_only,
        "min_trade_pct": min_pct,
        "warnings": dedup_warnings,
        **portfolio_inputs,
        "sell_orders": sell_orders,
        "buy_orders": buy_orders,
        "quote_previews": quote_previews,
        "hold_items": hold_items,
        "unexecutable_items": unexecutable_items,
        "skipped_targets": skipped_targets,
        "class_compare": class_compare,
        "band_status": band_status,
        "lot_band_alerts": lot_band_alerts,
        "small_capital_alert": small_capital_alert,
        "price_dates_mixed": len(unique_dates) > 1,
        "price_date_min": unique_dates[0] if unique_dates else "",
        "price_date_max": unique_dates[-1] if unique_dates else "",
        "summary": {
            "current_market_value": current_market_value,
            "current_cash": cur_cash,
            "current_total_assets": current_total_assets,
            "extra_cash": add_cash,
            "post_deposit_assets": post_deposit_assets,
            "sell_count": len(sell_orders),
            "sell_gross": sell_gross,
            "sell_commission": sell_commission,
            "sell_stamp_duty": sell_stamp_duty,
            "sell_fee": sell_fee,
            "sell_fee_min5": sell_fee_min5,
            "sell_net_proceeds": sell_net_proceeds,
            "available_cash_for_buy": available_cash_for_buy,
            "buy_count": len(buy_orders),
            "buy_gross": buy_gross,
            "buy_fee": buy_fee,
            "buy_fee_min5": buy_fee_min5,
            "buy_total_cost": buy_total_cost,
            "hold_count": len(hold_items),
            "hold_value": hold_value,
            "unexecutable_count": len(unexecutable_items),
            "unvalued_count": unvalued_count,
            "total_commission": total_commission,
            "total_stamp_duty": total_stamp_duty,
            "total_fees": total_fees,
            "total_fees_min5": total_fees_min5,
            "total_fees_min5_diff": total_fees_min5_diff,
            "ending_market_value": ending_market_value,
            "ending_cash": ending_cash,
            "ending_total_assets": ending_total_assets,
            "turnover_one_way": turnover_one_way,
            "cash_conserved": no_overdraft and abs(accounting_diff) <= 0.05,
            "accounting_diff": accounting_diff,
        },
    }


def compute_multi_account_rebalance_plan(
    *,
    accounts: list[dict],
    separate_accounts: bool = False,
    target_items: dict[str, dict],
    extra_cash: float = 0.0,
    incremental_only: bool = False,
    min_trade_pct: float = DEFAULT_MIN_TRADE_PCT,
    cash_policy: str = "invest_all",
    price_map: dict[str, float | None] | None = None,
    market_snapshots: dict[str, dict] | None = None,
    meta_map: dict[str, dict] | None = None,
    strategy_meta: dict | None = None,
    strategy_key: str = DEFAULT_STRATEGY,
    strategy_note: str = "",
    as_of: str = "",
    source_label: str = "",
    is_band_scheme: bool = False,
    band_pct: float | None = None,
    warnings: list[str] | None = None,
    rotate_stocks: bool = False,
    keep_cap: float = 0.0,
    max_stocks: int = 0,
) -> dict:
    """多真实账户分户闭合引擎：先逐户独立跑闭环（绝不跨户花钱/卖股），再在顶部汇总总账；rotate_stocks=True 时跨户统筹生成单一不重复的五核换股单。"""
    if not accounts:
        return compute_rebalance_plan(
            holdings={},
            current_cash=0.0,
            target_items=target_items,
            extra_cash=extra_cash,
            incremental_only=incremental_only,
            min_trade_pct=min_trade_pct,
            cash_policy=cash_policy,
            price_map=price_map,
            market_snapshots=market_snapshots,
            meta_map=meta_map,
            strategy_meta=strategy_meta,
            strategy_key=strategy_key,
            strategy_note=strategy_note,
            as_of=as_of,
            source_label=source_label,
            is_band_scheme=is_band_scheme,
            band_pct=band_pct,
            warnings=warnings,
        )

    if len(accounts) == 1:
        a = accounts[0]
        plan = compute_rebalance_plan(
            holdings=a["holdings"],
            current_cash=a["cash"],
            target_items=target_items,
            extra_cash=a.get("extra_cash", extra_cash),
            incremental_only=incremental_only,
            min_trade_pct=min_trade_pct,
            cash_policy=cash_policy,
            sellable_holdings=a.get("sellable_holdings"),
            restricted_reasons=a.get("restricted_reasons"),
            unmatched_items=a.get("unmatched_items"),
            lots_by_code=a.get("lots_by_code"),
            price_map=price_map,
            market_snapshots=market_snapshots,
            meta_map=meta_map,
            strategy_meta=strategy_meta,
            strategy_key=strategy_key,
            strategy_note=strategy_note,
            as_of=as_of,
            source_label=source_label,
            account_id=a["account_id"],
            is_band_scheme=is_band_scheme,
            band_pct=band_pct,
            warnings=warnings,
            rotate_stocks=rotate_stocks,
            keep_cap=keep_cap,
            max_stocks=max_stocks,
        )
        plan["account_plans"] = [{"account_id": a["account_id"], **plan["summary"]}]
        return plan

    explicit_adds = [a.get("extra_cash") for a in accounts]
    has_explicit_adds = any(v is not None for v in explicit_adds)
    if not separate_accounts and (rotate_stocks or not has_explicit_adds):
        # 多账户跨户统筹（用户拍板：账户间资金可划转）：合并持仓与现金算出零重复的目标买单，卖单按实际持仓账户逐户拆分
        merged_h: dict[str, Qty] = {}
        merged_s: dict[str, Qty] = {}
        merged_lots: dict[str, list[dict]] = {}
        merged_unmatched: list[dict] = []
        acct_held_by_code: dict[str, list[tuple[str, Qty, Qty, list[dict]]]] = {}
        total_cash = 0.0
        for a in accounts:
            total_cash += float(a["cash"])
            merged_unmatched.extend(a.get("unmatched_items") or [])
            s_map = a.get("sellable_holdings")
            for c, q in a["holdings"].items():
                qv = qty_of(q)
                if qv > 0:
                    merged_h[c] = merged_h.get(c, 0) + qv
                    sq = qv if s_map is None else min(qv, max(0, qty_of(s_map.get(c, 0))))
                    merged_s[c] = merged_s.get(c, 0) + sq
                    acct_held_by_code.setdefault(c, []).append((a["account_id"], qv, sq, (a.get("lots_by_code") or {}).get(c, [])))
            for c, ls in (a.get("lots_by_code") or {}).items():
                merged_lots.setdefault(c, []).extend(ls)
        mode_tip = (
            " 已启用「穿透换股 · 跨户统筹」：换出非目标主动基金与非目标个股，按跨户统筹资金配入目标精锐个股与 ETF（卖单自动拆回实际持仓账户）。"
            if rotate_stocks
            else " 已启用「大类对齐 · 跨户统筹」：合并多账户计算净缺口与无重复买单，卖单自动拆回实际持仓账户（账户间资金可划转）。"
        )
        plan = compute_rebalance_plan(
            holdings=merged_h,
            current_cash=round(total_cash, 2),
            target_items=target_items,
            extra_cash=extra_cash,
            incremental_only=incremental_only,
            min_trade_pct=min_trade_pct,
            cash_policy=cash_policy,
            sellable_holdings=merged_s,
            unmatched_items=merged_unmatched,
            lots_by_code=merged_lots,
            sale_accounts=acct_held_by_code,
            price_map=price_map,
            market_snapshots=market_snapshots,
            meta_map=meta_map,
            strategy_meta=strategy_meta,
            strategy_key=strategy_key,
            strategy_note=f"{strategy_note}{mode_tip}".strip(),
            as_of=as_of,
            source_label=source_label,
            account_id="跨户统筹",
            is_band_scheme=is_band_scheme,
            band_pct=band_pct,
            warnings=warnings,
            rotate_stocks=rotate_stocks,
            keep_cap=keep_cap,
            max_stocks=max_stocks,
        )
        plan["pooled_accounts"] = True
        plan["account_plans"] = [{"account_id": "跨户统筹", **plan["summary"]}]
        return plan

    # 多账户合并视图：把本次新增资金归入指定户（默认净资产最低/首个有正现金需求户）且仅此一户使用
    add_total = round(max(0.0, float(extra_cash)), 2)
    explicit_adds = [a.get("extra_cash") for a in accounts]
    has_explicit_adds = any(v is not None for v in explicit_adds)
    per_acct_extra = [round(max(0.0, float(v or 0.0)), 2) for v in explicit_adds] if has_explicit_adds else [0.0] * len(accounts)
    if not has_explicit_adds and add_total > 0:
        # 归入当前现金最多的户（或首户），并在提示中写明，防止重复分配
        target_idx = max(range(len(accounts)), key=lambda i: (accounts[i]["cash"], -i))
        per_acct_extra[target_idx] = add_total

    all_codes = sorted({c for a in accounts for c in a["holdings"]} | set(target_items.keys()))
    snaps = dict(market_snapshots or {})
    if not snaps and price_map is None:
        snaps, mkt_day = fetch_market_snapshots(all_codes)
        if mkt_day and mkt_day > as_of:
            as_of = mkt_day

    sec_by_code = meta_map if meta_map is not None else _load_security_maps()[0]
    prices = {c: sp["close"] for c, sp in snaps.items() if sp.get("close") and not sp.get("is_missing_price")}
    for c, t in target_items.items():
        if c not in prices and t.get("close") and not snaps.get(c, {}).get("is_missing_price"):
            prices[c] = float(t["close"])
    for c, px in (price_map or {}).items():
        if px and float(px) > 0:
            prices[c] = float(px)
        else:
            prices.pop(c, None)

    classes = {
        c: asset_class_of(c, {**sec_by_code.get(c, {"instrument_type": "ETF" if c.startswith(("51", "15", "56", "58", "50")) else "STOCK"}),
                              **target_items.get(c, {})})
        for c in all_codes
    }
    local_budgets = [None] * len(accounts)
    if strategy_key.startswith("alloc:") and any(
        sec_by_code.get(c, {}).get("instrument_type") in FRACTIONAL_TYPES for a in accounts for c in a["holdings"]
    ):
        portfolio_rows = [[
            {"sleeve": classes[c], "instrument_type": sec_by_code.get(c, {}).get("instrument_type"),
             "market_value": round(position_value(q, prices[c]), 2)}
            for c, q in a["holdings"].items() if c in prices and q > 0
        ] for a in accounts]
        capitals = []
        for account, rows, added in zip(accounts, portfolio_rows, per_acct_extra):
            invested = sum(row["market_value"] for row in rows)
            cash = account["cash"]
            capitals.append(max(0.0, invested + added + (0.0 if cash_policy == "residual_keep" and invested and cash > 0 else cash)))
        target_weights = {}
        for c, t in target_items.items():
            sleeve = classes[c]
            target_weights[sleeve] = target_weights.get(sleeve, 0.0) + t["weight"]
        local_budgets = allocate_sleeve_budgets(
            portfolio_rows, capitals, target_weights, account_ids=[a["account_id"] for a in accounts]
        )

    sub_plans = []
    for idx, a in enumerate(accounts):
        acct_targets = target_items
        if not _is_brokerage_account(a["account_id"]):
            acct_targets = {
                c: t for c, t in target_items.items()
                if t.get("instrument_type") != "CB" or t.get("force_sell") or c in a["holdings"]
            }
        sp = compute_rebalance_plan(
            holdings=a["holdings"],
            current_cash=a["cash"],
            target_items=acct_targets,
            extra_cash=per_acct_extra[idx],
            incremental_only=incremental_only,
            min_trade_pct=min_trade_pct,
            cash_policy=cash_policy,
            sellable_holdings=a.get("sellable_holdings"),
            restricted_reasons=a.get("restricted_reasons"),
            unmatched_items=a.get("unmatched_items"),
            lots_by_code=a.get("lots_by_code"),
            sleeve_budgets=local_budgets[idx],
            price_map=price_map,
            market_snapshots=snaps,
            meta_map=meta_map,
            strategy_meta=strategy_meta,
            strategy_key=strategy_key,
            strategy_note=strategy_note,
            as_of=as_of,
            source_label=a["account_id"],
            account_id=a["account_id"],
            rotate_stocks=rotate_stocks,
            keep_cap=keep_cap,
            max_stocks=max_stocks,
            is_band_scheme=is_band_scheme,
            band_pct=band_pct,
            warnings=[],
        )
        sub_plans.append(sp)

    merged_sells = sorted(
        [o for sp in sub_plans for o in sp["sell_orders"]],
        key=lambda x: (-x["trade_amount"], x["account_id"], x["code"]),
    )
    merged_buys = sorted(
        [o for sp in sub_plans for o in sp["buy_orders"]],
        key=lambda x: (-x["trade_amount"], x["account_id"], x["code"]),
    )
    merged_holds = sorted(
        [h for sp in sub_plans for h in sp["hold_items"]],
        key=lambda x: (-x["market_value"], x["account_id"], x["code"]),
    )
    merged_unexec = [u for sp in sub_plans for u in sp["unexecutable_items"]]
    merged_skipped = [sk for sp in sub_plans for sk in sp["skipped_targets"]]

    merged_warnings = list(warnings or [])
    if not has_explicit_adds and add_total > 0:
        merged_warnings.append(
            f"多账户模式下本次额外转入 {add_total:,.2f} 元已全额归入【{accounts[target_idx]['account_id']}】，绝不跨券商混用。"
        )
    for sp in sub_plans:
        merged_warnings.extend(sp["warnings"])
    merged_warnings = list(dict.fromkeys(merged_warnings))

    sum_fields = (
        "current_market_value", "current_cash", "current_total_assets", "extra_cash",
        "post_deposit_assets", "sell_count", "sell_gross", "sell_commission", "sell_stamp_duty",
        "sell_fee", "sell_fee_min5", "sell_net_proceeds", "available_cash_for_buy",
        "buy_count", "buy_gross", "buy_fee", "buy_fee_min5", "buy_total_cost",
        "hold_count", "hold_value", "unexecutable_count", "unvalued_count",
        "total_commission", "total_stamp_duty", "total_fees", "total_fees_min5",
        "total_fees_min5_diff", "ending_market_value", "ending_cash", "ending_total_assets",
        "accounting_diff",
    )
    agg_summary = {}
    for k in sum_fields:
        vals = [sp["summary"][k] for sp in sub_plans]
        agg_summary[k] = sum(vals) if isinstance(vals[0], int) else round(sum(vals), 2)
    agg_summary["turnover_one_way"] = (
        max(agg_summary["sell_gross"], agg_summary["buy_gross"]) / agg_summary["post_deposit_assets"]
        if agg_summary["post_deposit_assets"] > 0
        else 0.0
    )
    agg_summary["cash_conserved"] = all(sp["summary"]["cash_conserved"] for sp in sub_plans)

    # 汇总大类前后对照，交易与现金仍在原账户内核算。
    total_before_h: dict[str, Qty] = {}
    total_final_h: dict[str, Qty] = {}
    for a in accounts:
        for c, q in a["holdings"].items():
            total_before_h[c] = total_before_h.get(c, 0) + q
            total_final_h[c] = total_final_h.get(c, 0) + q
    for o in merged_sells:
        key = o.get("position_key", o["code"])
        total_final_h[key] = total_final_h.get(key, 0) - o["trade_qty"]
    for o in merged_buys:
        key = o.get("position_key", o["code"])
        total_final_h[key] = total_final_h.get(key, 0) + o["trade_qty"]

    class_compare, band_status = _build_class_compare_and_band(
        clean_holdings=total_before_h,
        final_qty=total_final_h,
        target_items=target_items,
        prices=prices,
        classes=classes,
        cur_cash=agg_summary["current_cash"],
        add_cash=agg_summary["extra_cash"],
        ending_cash=agg_summary["ending_cash"],
        current_market_value=agg_summary["current_market_value"],
        post_deposit_assets=agg_summary["post_deposit_assets"],
        ending_total_assets=agg_summary["ending_total_assets"],
        is_band_scheme=is_band_scheme,
        band_pct=band_pct,
        cash_policy=cash_policy,
    )

    pmins = [sp["price_date_min"] for sp in sub_plans if sp["price_date_min"]]
    pmaxs = [sp["price_date_max"] for sp in sub_plans if sp["price_date_max"]]
    pmin = min(pmins) if pmins else ""
    pmax = max(pmaxs) if pmaxs else ""

    return {
        "as_of": sub_plans[0]["as_of"],
        "exec_day": sub_plans[0]["exec_day"],
        "source_label": source_label,
        "account_id": source_label,
        "cash_policy": cash_policy,
        "strategy_key": strategy_key,
        "strategy_meta": strategy_meta or {},
        "strategy_note": strategy_note,
        "incremental_only": incremental_only,
        "min_trade_pct": max(0.0, float(min_trade_pct)),
        "warnings": merged_warnings,
        "current_holdings": [{**row, "account_index": index}
                             for index, sp in enumerate(sub_plans) for row in sp["current_holdings"]],
        "target_assets": max(sub_plans, key=lambda sp: len(sp["target_assets"]))["target_assets"],
        "sell_orders": merged_sells,
        "buy_orders": merged_buys,
        "quote_previews": [item for sub in sub_plans for item in sub.get("quote_previews", [])],
        "hold_items": merged_holds,
        "unexecutable_items": merged_unexec,
        "skipped_targets": merged_skipped,
        "class_compare": class_compare,
        "band_status": band_status,
        "lot_band_alerts": [x for sp in sub_plans for x in sp["lot_band_alerts"]],
        "small_capital_alert": any(sp["small_capital_alert"] for sp in sub_plans),
        "price_dates_mixed": bool(pmin and pmax and pmin != pmax),
        "price_date_min": pmin,
        "price_date_max": pmax,
        "account_plans": [{"account_id": sp["account_id"], **sp["summary"]} for sp in sub_plans],
        "summary": agg_summary,
    }


def _scale_order_qty(code: str, instrument_type: str, full_qty: Qty, scale: float, *, side: str) -> Qty:
    """按比例缩放单笔委托数量：场内按整手向下取整，场外基金保留 2 位小数，积存金保留 4 位小数。"""
    if scale >= 0.9999:
        return full_qty
    if scale <= 0:
        return Decimal("0") if instrument_type in FRACTIONAL_TYPES else 0
    if instrument_type in FRACTIONAL_TYPES:
        raw = Decimal(str(full_qty)) * Decimal(str(scale))
        return _fractional_qty(instrument_type, raw)
    raw_int = int(math.floor(float(full_qty) * scale))
    min_lot, unit = _lot_params(code, instrument_type)
    if side == "BUY":
        scaled = (raw_int // unit) * unit
        return scaled if scaled >= min_lot else 0
    return (raw_int // unit) * unit


def settlement_summary(plan: dict) -> dict:
    summary = plan["summary"]
    before_sales = round(summary["current_cash"] + summary["extra_cash"], 2)
    pending = round(sum(order["trade_amount"] - order["fee"] for order in plan["sell_orders"]
                        if order["instrument_type"] == "OTC_FUND"), 2)
    gold = round(sum(order["trade_amount"] - order["fee"] for order in plan["sell_orders"]
                     if order["instrument_type"] == "GOLD_ACCUM"), 2)
    before_redemption = round(before_sales + summary["sell_net_proceeds"] - pending - gold, 2)
    return {
        "cash_before_sales": before_sales,
        "otc_net_expected": pending,
        "gold_net_expected": gold,
        "cash_before_redemption": before_redemption,
        "redemption_gap": round(max(0.0, summary["buy_total_cost"] + plan.get("reserve_amount", 0.) - before_redemption), 2),
    }


def _eligible_buy_accounts(order: dict, accounts: list[dict]) -> list[str]:
    """按资产类型筛选真实可买账户：积存金仅派发积存金/理财平台，场内股/ETF/转债仅派发证券户，场外基金优先代销/原持仓户。"""
    itype = str(order.get("instrument_type") or "STOCK").upper()
    code = str(order.get("code") or "")
    all_ids = [a["account_id"] for a in accounts]
    if not all_ids:
        return []
    if itype == "GOLD_ACCUM":
        holders = [a["account_id"] for a in accounts if code in (a.get("holdings") or {})]
        if holders:
            return holders
        non_broker = [a["account_id"] for a in accounts if not _is_brokerage_account(a["account_id"])]
        return non_broker or all_ids
    if itype in ("STOCK", "ETF", "CB"):
        brokers = [a["account_id"] for a in accounts if _is_brokerage_account(a["account_id"])]
        return brokers or all_ids
    if itype == "OTC_FUND":
        holders = [a["account_id"] for a in accounts if code in (a.get("holdings") or {})]
        non_broker = [a["account_id"] for a in accounts if not _is_brokerage_account(a["account_id"])]
        ordered = []
        for aid in holders + non_broker + all_ids:
            if aid not in ordered:
                ordered.append(aid)
        return ordered
    return all_ids


def mark_buy_funding(plan: dict, accounts: list[dict]) -> None:
    settlement = settlement_summary(plan)
    available = {item["account_id"]: round(float(item["cash"]), 2) for item in accounts}
    opening = available.copy()
    protected = plan.get("reserve_amount", 0.)
    spendable = round(sum(opening.values()) - protected, 2)
    pending = 0
    for order in plan["buy_orders"]:
        account = order["account_id"]
        cost = round(order["trade_amount"] + order["fee"], 2)
        if plan.get("pooled_accounts"):
            elig = _eligible_buy_accounts(order, accounts)
            account = max(elig, key=lambda aid: available.get(aid, -1e18)) if elig else max(available, key=available.get)
            order["account_id"] = account
        funded = cost <= available.get(account, 0) and (not protected or cost <= spendable)
        if order.get("pending_quote"):
            order.update(cash_covered=funded, funding_status="待核价，份额仅预览", pending_funding=True)
            pending += 1
            continue
        if not funded:
            if plan.get("auto_margin_borrow", 0.0) > 0 and _is_brokerage_account(account):
                status = "两融融资额度覆盖（请于券商信用户执行融资买入）"
                funded = True
            else:
                status = (
                    f"请划转资金至「{account}」或待卖出到账后买入"
                    if plan.get("pooled_accounts")
                    else "待确认到账后重算"
                )
        else:
            status = "账面现款覆盖，请核对交易权限"
            order["account_id"] = account
            available[account] = round(available[account] - cost, 2)
            spendable = round(spendable - cost, 2)
        order["cash_covered"] = funded
        if order.get("is_cross_border") and order.get("premium") is None:
            status += "。按市价估算，溢价未知"
        order["funding_status"] = status
        order["pending_funding"] = not funded
        pending += int(order["pending_funding"])
    settlement["pending_buy_count"] = pending
    if plan.get("sell_orders") and any(row.get("is_cross_border") and row.get("premium") is None
                                      for row in plan["buy_orders"]):
        plan.setdefault("warnings", []).append("卖出金额按完整调仓方案估算，含为跨境基金筹集的资金。若不买入该基金，请同步调整卖出金额。")
    settlement["pending_quote_count"] = len(plan.get("quote_previews", [])) + sum(bool(order.get("pending_quote")) for order in plan["buy_orders"])
    settlement["account_cash"] = [
        {"account_id": name, "opening_cash": amount, "allocated_cash": round(amount-available[name], 2),
         "remaining_cash": available[name]}
        for name, amount in opening.items()
    ]
    plan["settlement"] = settlement


def apply_tranche_pacing(plan: dict, tranches: int, *, accounts: list[dict] | None = None) -> dict:
    """分批过渡调仓控制：将全量调仓拆为分 N 批执行的「本期指令」，资金严格闭环且避免碎单与一次性择时冲击。"""
    n = max(1, min(12, int(tranches or 1)))
    full_sells = list(plan.get("sell_orders") or [])
    full_buys = list(plan.get("buy_orders") or [])
    if n <= 1 or plan.get("incremental_only") or (not full_sells and not full_buys):
        out = dict(plan)
        out["tranche_info"] = None
        return out

    summary = dict(plan.get("summary") or {})
    cur_cash = float(summary.get("current_cash") or 0.0)
    extra_cash = float(summary.get("extra_cash") or 0.0)
    cur_mv = float(summary.get("current_market_value") or 0.0)
    post_assets = float(summary.get("post_deposit_assets") or (cur_mv + cur_cash + extra_cash))

    full_sell_gross = round(sum(float(o.get("trade_amount") or 0.0) for o in full_sells), 2)
    full_buy_gross = round(sum(float(o.get("trade_amount") or 0.0) for o in full_buys), 2)

    lots = {(account["account_id"], code): items for account in accounts or []
            for code, items in account.get("lots_by_code", {}).items()}

    def _rebuild_order(orig: dict, new_qty: Qty, side: str, note_prefix: str) -> dict:
        px = float(orig.get("price") or 0.0)
        itype = str(orig.get("instrument_type") or "STOCK")
        amt = round(position_value(new_qty, px), 2)
        short_fee = 0.0
        if itype == "OTC_FUND" and side == "SELL":
            key = (orig["account_id"], orig.get("position_key", orig["code"]))
            if key in lots:
                short_fee = _otc_short_fee(lots[key], new_qty, px, plan["exec_day"])
            else:
                short_fee = round(orig["fee"] * float(new_qty / orig["trade_qty"]), 2)
        fd = calc_fee_detail(itype, side, amt, short_fee=short_fee)
        rec = dict(orig)
        rec["trade_qty"] = new_qty
        rec["trade_amount"] = amt
        rec["commission"] = fd.commission
        rec["stamp_duty"] = fd.stamp_duty
        rec["fee"] = fd.total
        rec["fee_min5"] = fd.min5_total
        rec["fee_min5_diff"] = fd.min5_diff
        rec["cash_impact"] = round(amt - fd.total if side == "SELL" else amt + fd.total, 2)
        if "held_qty" in orig:
            rec["after_qty"] = orig["held_qty"] + (new_qty if side == "BUY" else -new_qty)
        base_reason = str(orig.get("reason") or orig.get("source") or "").strip()
        rec["reason"] = f"{note_prefix} · {base_reason}" if base_reason else note_prefix
        return rec

    def _order_class(o: dict) -> str:
        return classify_asset_sleeve({
            "code": str(o.get("code") or ""),
            "name": str(o.get("name") or ""),
            "instrument_type": str(o.get("instrument_type") or ""),
        })

    # 1) 生成本批卖单：小尾仓分批清理（每批最多清 4 笔且不超本批预算 30%），大仓按剩余预算等比减仓
    batch_sells: list[dict] = []
    if full_sells and full_sell_gross > 0:
        sell_budget = full_sell_gross / n
        small_thresh = max(15_000.0, sell_budget * 0.12)
        small_sells = sorted(
            [o for o in full_sells if float(o.get("trade_amount") or 0.0) <= small_thresh],
            key=lambda x: float(x.get("trade_amount") or 0.0),
        )
        large_sells = [o for o in full_sells if float(o.get("trade_amount") or 0.0) > small_thresh]
        small_cap = sell_budget * 0.30 if large_sells else sell_budget
        max_small_cnt = max(2, math.ceil(len(small_sells) / n)) if large_sells else len(small_sells)
        used_small = 0.0
        for o in small_sells:
            amt = float(o.get("trade_amount") or 0.0)
            if amt <= 0:
                continue
            if (len(batch_sells) < max_small_cnt and used_small + amt <= small_cap) or (not batch_sells and amt <= sell_budget):
                batch_sells.append(_rebuild_order(o, o["trade_qty"], "SELL", f"分{n}批·先清零散小仓"))
                used_small += amt

        rem_sell_budget = max(0.0, sell_budget - used_small)
        large_total = sum(float(o.get("trade_amount") or 0.0) for o in large_sells)
        if large_sells and rem_sell_budget > 0 and large_total > 0:
            scale = min(1.0, rem_sell_budget / large_total)
            pct_label = max(1, int(round(scale * 100)))
            for o in large_sells:
                itype = str(o.get("instrument_type") or "STOCK")
                nq = _scale_order_qty(str(o["code"]), itype, o["trade_qty"], scale, side="SELL")
                if qty_of(nq) > 0:
                    batch_sells.append(_rebuild_order(o, nq, "SELL", f"分{n}批·本批减约{pct_label}%"))

        batch_sells.sort(key=lambda x: (-float(x.get("trade_amount") or 0.0), str(x.get("account_id") or ""), str(x.get("code") or "")))

    sell_gross = round(sum(float(o["trade_amount"]) for o in batch_sells), 2)
    sell_comm = round(sum(float(o["commission"]) for o in batch_sells), 2)
    sell_stamp = round(sum(float(o["stamp_duty"]) for o in batch_sells), 2)
    sell_fee = round(sum(float(o["fee"]) for o in batch_sells), 2)
    sell_fee_min5 = round(sum(float(o["fee_min5"]) for o in batch_sells), 2)
    sell_net = round(sell_gross - sell_fee, 2)
    avail_cash = round(cur_cash + extra_cash + sell_net, 2)

    # 2) 生成本批买单：非 A 股大类（债/金/美股）等比稳步补齐；A 股多股组合采用梯队整笔建仓（杜绝碎股）
    # 若全量因场外限购或高溢价熔断预留了待配现金，本批按 1/n 同步预留，不把被熔断资金挤去买其他大类
    batch_buys: list[dict] = []
    full_buy_cap = round(full_buy_gross / n + float(summary.get("buy_fee") or 0.0) / n + 10.0, 2)
    rem_cash = max(0.0, min(avail_cash - plan.get("reserve_amount", 0.), full_buy_cap))
    if full_buys and rem_cash > 10.0 and full_buy_gross > 0:
        non_stock_buys = [o for o in full_buys if _order_class(o) != "STOCK"]
        stock_buys = [o for o in full_buys if _order_class(o) == "STOCK"]

        non_stock_full = sum(float(o.get("trade_amount") or 0.0) for o in non_stock_buys)
        stock_full = sum(float(o.get("trade_amount") or 0.0) for o in stock_buys)
        non_stock_budget = rem_cash * (non_stock_full / full_buy_gross) if non_stock_full > 0 else 0.0

        # 非 A 股大类按比例分批补仓
        if non_stock_buys and non_stock_budget > 10.0:
            scale_ns = min(1.0, (non_stock_budget * 0.999) / non_stock_full)
            for o in non_stock_buys:
                itype = str(o.get("instrument_type") or "STOCK")
                px = float(o.get("price") or 0.0)
                if px <= 0:
                    continue
                nq = _scale_order_qty(str(o["code"]), itype, o["trade_qty"], scale_ns, side="BUY")
                if qty_of(nq) <= 0:
                    continue
                cand = _rebuild_order(o, nq, "BUY", f"分{n}批·稳步补仓")
                cost = round(float(cand["trade_amount"]) + float(cand["fee"]), 2)
                if cost <= rem_cash + 1e-6:
                    batch_buys.append(cand)
                    rem_cash = round(rem_cash - cost, 2)

        # A 股权益买单：多只个股按梯队逐只买足，避免拆成碎股
        if stock_buys and rem_cash > 100.0:
            if len(stock_buys) > n:
                for o in stock_buys:
                    itype = str(o.get("instrument_type") or "STOCK")
                    px = float(o.get("price") or 0.0)
                    if px <= 0 or rem_cash < _min_lot_amount(str(o["code"]), itype, px):
                        continue
                    full_amt = float(o.get("trade_amount") or 0.0)
                    cand_full = _rebuild_order(o, o["trade_qty"], "BUY", f"分{n}批·第1梯队买足")
                    cost_full = round(float(cand_full["trade_amount"]) + float(cand_full["fee"]), 2)
                    if cost_full <= rem_cash + 1e-6:
                        batch_buys.append(cand_full)
                        rem_cash = round(rem_cash - cost_full, 2)
                    elif rem_cash >= full_amt * 0.50:
                        scale_last = (rem_cash * 0.998) / full_amt
                        nq = _scale_order_qty(str(o["code"]), itype, o["trade_qty"], scale_last, side="BUY")
                        if qty_of(nq) > 0:
                            cand_part = _rebuild_order(o, nq, "BUY", f"分{n}批·本批尾单")
                            cost_part = round(float(cand_part["trade_amount"]) + float(cand_part["fee"]), 2)
                            if cost_part <= rem_cash + 1e-6:
                                batch_buys.append(cand_part)
                                rem_cash = round(rem_cash - cost_part, 2)
                        break
            else:
                scale_st = min(1.0, (rem_cash * 0.998) / stock_full) if stock_full > 0 else 0.0
                for o in stock_buys:
                    itype = str(o.get("instrument_type") or "STOCK")
                    nq = _scale_order_qty(str(o["code"]), itype, o["trade_qty"], scale_st, side="BUY")
                    if qty_of(nq) <= 0:
                        continue
                    cand = _rebuild_order(o, nq, "BUY", f"分{n}批·稳步补仓")
                    cost = round(float(cand["trade_amount"]) + float(cand["fee"]), 2)
                    if cost <= rem_cash + 1e-6:
                        batch_buys.append(cand)
                        rem_cash = round(rem_cash - cost, 2)

        batch_buys.sort(key=lambda x: (-float(x.get("trade_amount") or 0.0), str(x.get("code") or "")))

    buy_gross = round(sum(float(o["trade_amount"]) for o in batch_buys), 2)
    buy_fee = round(sum(float(o["fee"]) for o in batch_buys), 2)
    buy_fee_min5 = round(sum(float(o["fee_min5"]) for o in batch_buys), 2)
    buy_total_cost = round(buy_gross + buy_fee, 2)

    total_comm = round(sell_comm + buy_fee, 2)
    total_fees = round(sell_fee + buy_fee, 2)
    total_fees_min5 = round(sell_fee_min5 + buy_fee_min5, 2)
    ending_cash = round(avail_cash - buy_total_cost, 2)
    ending_mv = round(cur_mv - sell_gross + buy_gross, 2)
    ending_total = round(ending_mv + ending_cash, 2)
    accounting_diff = round((ending_total + total_fees) - post_assets, 2)
    turnover_one_way = max(sell_gross, buy_gross) / post_assets if post_assets > 0 else 0.0

    # 3) 按本批实际买卖净额重算大类预计占比
    delta_by_cls: dict[str, float] = {}
    for o in batch_sells:
        cls = _order_class(o)
        delta_by_cls[cls] = delta_by_cls.get(cls, 0.0) - float(o["trade_amount"])
    for o in batch_buys:
        cls = _order_class(o)
        delta_by_cls[cls] = delta_by_cls.get(cls, 0.0) + float(o["trade_amount"])

    new_cc = []
    for cc in (plan.get("class_compare") or []):
        row = dict(cc)
        k = row["key"]
        if k == "CASH":
            after_amt = ending_cash
        else:
            after_amt = round(max(0.0, float(row.get("before_amount") or 0.0) + delta_by_cls.get(k, 0.0)), 2)
        after_w = after_amt / ending_total if ending_total > 0 else 0.0
        row["after_amount"] = after_amt
        row["after_weight"] = after_w
        row["after_drift"] = after_w - float(row.get("target_weight") or 0.0)
        new_cc.append(row)

    new_summary = dict(summary)
    new_summary.update({
        "current_cash": cur_cash,
        "extra_cash": extra_cash,
        "sell_count": len(batch_sells),
        "sell_gross": sell_gross,
        "sell_commission": sell_comm,
        "sell_stamp_duty": sell_stamp,
        "sell_fee": sell_fee,
        "sell_fee_min5": sell_fee_min5,
        "sell_net_proceeds": sell_net,
        "available_cash_for_buy": avail_cash,
        "buy_count": len(batch_buys),
        "buy_gross": buy_gross,
        "buy_fee": buy_fee,
        "buy_fee_min5": buy_fee_min5,
        "buy_total_cost": buy_total_cost,
        "total_commission": total_comm,
        "total_stamp_duty": sell_stamp,
        "total_fees": total_fees,
        "total_fees_min5": total_fees_min5,
        "total_fees_min5_diff": round(total_fees_min5 - total_fees, 2),
        "ending_market_value": ending_mv,
        "ending_cash": ending_cash,
        "ending_total_assets": ending_total,
        "accounting_diff": accounting_diff,
        "turnover_one_way": turnover_one_way,
        "cash_conserved": (ending_cash >= -1e-6) and abs(accounting_diff) <= 0.05,
    })

    pace_hint = (
        f"当前按「分 {n} 批过渡」仅生成第 1 批指令（单次换手 {turnover_one_way * 100:.1f}%）："
        f"本批卖 {len(batch_sells)} 笔（约 {sell_gross / 10000:.2f} 万，全量 {full_sell_gross / 10000:.2f} 万）、"
        f"买 {len(batch_buys)} 笔（约 {buy_gross / 10000:.2f} 万）。"
        "请按实际成交和到账情况同步持仓，再重算剩余差额。"
    )

    out = dict(plan)
    out["sell_orders"] = batch_sells
    out["buy_orders"] = batch_buys
    out["class_compare"] = new_cc
    out["summary"] = new_summary
    out["settlement"] = settlement_summary(out)
    out["tranche_info"] = {
        "tranches": n,
        "full_sell_count": len(full_sells),
        "full_buy_count": len(full_buys),
        "full_sell_gross": full_sell_gross,
        "full_buy_gross": full_buy_gross,
        "batch_sell_count": len(batch_sells),
        "batch_buy_count": len(batch_buys),
        "batch_sell_gross": sell_gross,
        "batch_buy_gross": buy_gross,
        "turnover_pct": round(turnover_one_way * 100, 1),
        "pace_hint": pace_hint,
    }
    return out


def _load_cb_redeem_alerts(cb_doc: dict | None = None) -> dict[str, str]:
    """合并每日可转债扫描与集思录强赎快照，返回 {bond_code: 强赎/临期红灯原因}。"""
    alerts: dict[str, str] = {}
    if cb_doc:
        live = cb_doc.get("live_scan") or cb_doc
        for row in live.get("redeem_red_alerts") or []:
            code = str(row.get("bond_code") or "").strip()
            status = str(row.get("jsl_redeem_status") or "")
            level = str(row.get("alert_level") or "").upper()
            if code and (level == "RED_IMMEDIATE" or "已公告强赎" in status):
                alerts[code] = str(row.get("alert_reason") or status or "已公告强赎/临近最后交易日")
    if CB_REDEEM_PATH.is_file():
        try:
            df = pd.read_parquet(CB_REDEEM_PATH, columns=["代码", "强赎状态", "最后交易日"])
            today_d = datetime.now(BJ).date()
            for row in df.itertuples(index=False):
                code = str(row[0] or "").strip()
                status = str(row[1] or "")
                last_td = row[2]
                near_end = False
                if last_td is not None and pd.notna(last_td):
                    try:
                        ltd = pd.Timestamp(last_td).date()
                        near_end = (ltd - today_d).days <= 5
                    except Exception:
                        near_end = False
                if code and ("已公告强赎" in status or near_end):
                    alerts.setdefault(code, f"{status or '临近最后交易日'}（最后交易日 {last_td}）" if last_td else (status or "已公告强赎"))
        except Exception:
            pass
    return alerts


def load_cb_sleeve_signal(cb_json_path: Path | str | None = None) -> dict | None:
    """读取每日自动更新的单券可转债市场温度与严选排雷后的双低候选列表。"""
    path = Path(cb_json_path) if cb_json_path is not None else (paths.DATA_ROOT / "模型" / "phase2_b1_cb_strategy.json")
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    live = doc.get("live_scan") or doc
    temp = live.get("market_temperature") or {}
    dl = temp.get("median_double_low")
    if dl is None:
        return None
    dl = float(dl)
    if dl < 118.0:
        adaptive_weight, tone, action = 0.25, "ok", "极度低估黄金坑，建议划拨 25% 资金建可转债独立仓"
    elif dl < 126.0:
        adaptive_weight, tone, action = 0.18, "ok", "明显便宜区，建议划拨 18% 资金建可转债独立仓"
    elif dl < 135.0:
        adaptive_weight, tone, action = 0.10, "warn", "温和低估区（<135 建仓带），建议划拨 10% 资金建可转债独立仓"
    elif dl < 142.0:
        adaptive_weight, tone, action = 0.0, "muted", "中性防抖缓冲带（135～142）：空仓暂不新建（0%），已持仓可继续持有不急卖"
    else:
        adaptive_weight, tone, action = 0.0, "muted", "当前高估拥挤（≥142），暂配 0%，资金全部留给核心组合"

    as_of_day = str(temp.get("as_of_day") or live.get("as_of_day") or "")
    redeem_alerts = _load_cb_redeem_alerts(doc)
    blocked_codes: set[str] = set(redeem_alerts.keys())
    for row in live.get("credit_veto_excluded") or []:
        if row.get("bond_code"):
            blocked_codes.add(str(row["bond_code"]).strip())

    candidates: list[dict] = []
    seen_codes: set[str] = set()
    filtered_counts = {"redeem_or_credit": 0, "short_maturity": 0, "deep_discount_credit": 0, "pure_equity_like": 0, "illiquid": 0}
    for idx, row in enumerate(live.get("double_low_top30") or [], 1):
        code = str(row.get("bond_code") or "").strip()
        px = float(row.get("close") or 0.0)
        amt5 = float(row.get("avg_amount_5d_wan") or 0.0)
        if not code or code in seen_codes or px <= 0:
            continue
        if code in blocked_codes:
            filtered_counts["redeem_or_credit"] += 1
            continue
        if amt5 > 0 and amt5 < 500.0:
            filtered_counts["illiquid"] += 1
            continue
        rem_y = row.get("remain_years")
        if rem_y is not None and float(rem_y) < 1.0:
            filtered_counts["short_maturity"] += 1
            continue
        pb_prem = row.get("pure_bond_premium_pct")
        if px < 92.0 or (pb_prem is not None and float(pb_prem) < -10.0):
            filtered_counts["deep_discount_credit"] += 1
            continue
        conv_prem = row.get("convert_premium_pct")
        if conv_prem is not None and float(conv_prem) < 3.0 and px > 118.0:
            filtered_counts["pure_equity_like"] += 1
            continue
        seen_codes.add(code)
        candidates.append({
            "code": code,
            "name": str(row.get("bond_name") or code).strip(),
            "close": px,
            "price_date": as_of_day,
            "double_low": float(row.get("double_low") or 0.0),
            "convert_premium_pct": float(conv_prem or 0.0),
            "pure_bond_premium_pct": float(pb_prem) if pb_prem is not None else None,
            "rating": str(row.get("rating") or ""),
            "remain_years": float(rem_y) if rem_y is not None else 0.0,
            "avg_amount_5d_wan": amt5,
            "rank": int(row.get("rank") or idx),
        })

    return {
        "as_of_day": as_of_day,
        "median_double_low": round(dl, 1),
        "median_price": temp.get("median_price"),
        "double_low_hist_pctile": temp.get("double_low_hist_pctile"),
        "regime_label": str(temp.get("regime_label") or ""),
        "adaptive_weight": adaptive_weight,
        "weight_pct": int(round(adaptive_weight * 100)),
        "tone": tone,
        "action": action,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "redeem_alerts": redeem_alerts,
        "filtered_counts": filtered_counts,
    }


def apply_cb_sleeve_to_targets(
    target_pack: dict,
    cb_sleeve_mode: str = DEFAULT_CB_SLEEVE_MODE,
    *,
    capital: float,
    cb_signal: dict | None = None,
    has_existing_cb: bool = False,
) -> tuple[dict, dict | None]:
    """将可转债非对称独立仓接入目标权重：温度防抖、逐只 10 张实际成本浓缩（≥5 只）、高估提醒与显式报错。"""
    mode = str(cb_sleeve_mode or DEFAULT_CB_SLEEVE_MODE).strip().lower()
    if mode not in CB_SLEEVE_MODES:
        mode = DEFAULT_CB_SLEEVE_MODE
    sig = cb_signal if cb_signal is not None else load_cb_sleeve_signal()
    if sig is None:
        if mode == "off":
            return target_pack, None
        err_info = {
            "mode": mode,
            "mode_label": CB_SLEEVE_MODES[mode],
            "as_of_day": "",
            "median_double_low": None,
            "median_price": None,
            "regime_label": "信号缺失",
            "adaptive_weight": 0.0,
            "weight_pct": 0,
            "applied_weight": 0.0,
            "applied_pct": 0,
            "tone": "warn",
            "action": "可转债每日温度与排雷信号文件缺失或损坏，暂无法生成转债独立仓指令",
            "candidate_count": 0,
            "selected_count": 0,
            "note": "⚠️ 未读到今日可转债温度与排雷信号（phase2_b1_cb_strategy.json 缺失或异常），本次未能启用可转债独立仓，请先检查盘后数据更新。",
            "warning": "可转债信号缺失，本次未能生成转债独立仓配置。",
        }
        return target_pack, err_info

    dl = float(sig["median_double_low"])
    if mode == "temp_adaptive":
        # 迟滞防抖带：空仓需 <135 才新建 10%；已持仓可容忍至 <142 继续持有 10%，≥142 才清仓
        if dl < 118.0:
            applied_weight = 0.25
        elif dl < 126.0:
            applied_weight = 0.18
        elif dl < 135.0 or (has_existing_cb and dl < 142.0):
            applied_weight = 0.10
        else:
            applied_weight = 0.0
    elif mode == "fixed_15":
        applied_weight = 0.15
    else:
        applied_weight = 0.0

    warning_msg = ""
    if mode == "fixed_15" and dl >= 138.0:
        pctile = sig.get("double_low_hist_pctile")
        pct_txt = f"（历史分位 {pctile * 100:.1f}%）" if pctile is not None else ""
        est_sell = round(float(capital) * 0.15 / 10000.0, 1)
        warning_msg = (
            f"高估区提醒：当前可转债双低中位 {dl:.1f}{pct_txt}处于高估拥挤区，强选「固定 15%」约需腾出 {est_sell:.1f} 万元核心持仓建仓；"
            f"9 年历史实测固定 15% 比温度自适应长期年化约低 1.3 个百分点（回撤仅浅约 1.3 个百分点），高估期更建议使用「温度自适应（当前 0%）」。"
        )

    info = {
        "mode": mode,
        "mode_label": CB_SLEEVE_MODES[mode],
        "as_of_day": sig["as_of_day"],
        "median_double_low": sig["median_double_low"],
        "median_price": sig["median_price"],
        "regime_label": sig["regime_label"],
        "adaptive_weight": sig["adaptive_weight"],
        "weight_pct": sig["weight_pct"],
        "applied_weight": applied_weight,
        "applied_pct": int(round(applied_weight * 100)),
        "tone": sig["tone"],
        "action": sig["action"],
        "candidate_count": sig["candidate_count"],
        "selected_count": 0,
        "note": "",
        "warning": warning_msg,
    }

    if applied_weight <= 0:
        if mode == "temp_adaptive":
            if dl < 142.0:
                info["note"] = f"已开启温度自适应，当前双低中位 {dl:.1f} 处于 135～142 防抖缓冲带，空仓不追买（配 0%），资金全部留给核心组合。"
            else:
                info["note"] = f"已开启温度自适应，当前双低中位 {dl:.1f} 处于高估区（≥142），本次自动配 0%，资金全部留给核心组合。"
        return target_pack, info

    candidates = sig.get("candidates") or []
    cb_budget = max(0.0, float(capital) * applied_weight)
    min_diversify = 5
    if len(candidates) < min_diversify:
        info["applied_weight"] = 0.0
        info["applied_pct"] = 0
        info["note"] = f"今日通过信用、强赎与临期严选的可转债仅剩 {len(candidates)} 只（不足最低分散要求 {min_diversify} 只），为防集中踩雷本次暂配 0%。"
        return target_pack, info

    # 逐只按「10 张 + 手续费」实际成本浓缩：优先分散 15 只，最低分散 5 只，绝不单押 1 只
    chosen: list[dict] = []
    max_n = min(15, len(candidates))
    for n in range(max_n, min_diversify - 1, -1):
        pool = candidates[:n]
        per_budget = cb_budget / n
        if all(per_budget >= c["close"] * 10.0 * (1.0 + CB_FEE_RATE) for c in pool):
            chosen = pool
            break

    if not chosen:
        need_min = max(c["close"] * 10.0 * (1.0 + CB_FEE_RATE) for c in candidates[:min_diversify]) * min_diversify
        info["applied_weight"] = 0.0
        info["applied_pct"] = 0
        info["note"] = (
            f"当前可转债独立仓预算约 {cb_budget:,.0f} 元，不足分散买满 {min_diversify} 只各 1 手（约需 {need_min:,.0f} 元），"
            f"为避免单券信用集中风险，本次暂不拆出可转债独立仓。"
        )
        return target_pack, info

    per_weight = applied_weight / len(chosen)

    core_scale = 1.0 - applied_weight
    new_targets: dict[str, dict] = {
        code: {**asset, "weight": float(asset["weight"]) * core_scale}
        for code, asset in target_pack["targets"].items()
    }
    for bond in chosen:
        code = bond["code"]
        new_targets[code] = {
            "code": code,
            "name": bond["name"],
            "instrument_type": "CB",
            "board": "CB",
            "board_label": "可转债",
            "sleeve": "CB",
            "weight": per_weight,
            "close": bond["close"],
            "price_date": bond["price_date"],
            "pending_quote": False,
            "source": f"双低转债#{bond['rank']}（双低{bond['double_low']:.1f}·{bond['rating'] or 'AA-以上'}·剩{bond['remain_years']:.1f}年）",
        }

    info["selected_count"] = len(chosen)
    info["note"] = (
        f"已按「{CB_SLEEVE_MODES[mode]}」划拨 {info['applied_pct']}% 独立仓，原核心组合等比缩至 {100 - info['applied_pct']}%，"
        f"分散配置 {len(chosen)} 只通过信用、强赎、临期与纯股性严选的双低可转债（10 张/手，免印花税）。"
    )
    as_of = max(str(target_pack.get("as_of") or ""), sig["as_of_day"])
    updated_pack = {
        **target_pack,
        "as_of": as_of,
        "targets": new_targets,
        "target_invested_weight": sum(float(t["weight"]) for t in new_targets.values()),
        "strategy_note": f"{target_pack.get('strategy_note') or ''} {info['note']}".strip(),
    }
    return updated_pack, info


def generate_rebalance_plan(
    *,
    source_mode: str = "auto",
    source_id: str = "",
    separate_accounts: bool = False,
    manual_holdings: str = "",
    manual_cash: float = DEFAULT_MANUAL_CASH,
    strategy_key: str = DEFAULT_STRATEGY,
    extra_cash: float = 0.0,
    incremental_only: bool = False,
    min_trade_pct: float = DEFAULT_MIN_TRADE_PCT,
    cash_policy: str = "auto",
    db_path: Path | str | None = None,
    rotate_stocks: bool = DEFAULT_ROTATE_STOCKS,
    tranches: int = DEFAULT_TRANCHES,
    keep_cap: float = DEFAULT_KEEP_CAP,
    max_stocks: int = DEFAULT_MAX_STOCKS,
    concise: str = "",
    reserve_ratio: float = 0.0,
    cb_sleeve_mode: str = DEFAULT_CB_SLEEVE_MODE,
    cb_signal: dict | None = None,
) -> dict:
    """端到端入口：解析分户持仓来源 → 拉取目标策略权重与逐券行情 → 生成完整《明日开盘调仓指令单》。"""
    if not 0 <= reserve_ratio <= 1:
        raise ValueError("预留比例应在 0% 到 100% 之间")
    sources = list_account_sources(db_path=db_path)
    real_accounts = sources["real_accounts"]
    sim_accounts = sources["sim_accounts"]

    resolved_mode = source_mode
    resolved_id = source_id
    used_demo_fallback = False

    if resolved_mode == "auto":
        if real_accounts:
            resolved_mode = "real"
            resolved_id = "ALL"
        else:
            resolved_mode = "manual"
    elif resolved_mode == "real" and not real_accounts:
        resolved_mode = "manual"
    elif resolved_mode == "sim" and not resolved_id and sim_accounts:
        with_pos = next((s for s in sim_accounts if s["position_count"] > 0), sim_accounts[0])
        resolved_id = with_pos["source_id"]

    # 先取得基础行情日以计算 exec_day，从而精确核定 T+1 可卖股数
    _, mkt_day = fetch_market_snapshots(["518880"])
    ref_day = date.fromisoformat(mkt_day) if mkt_day else datetime.now(BJ).date()
    exec_day_str = next_trading_day("SSE", ref_day).isoformat()

    if resolved_mode in ("real", "sim"):
        loaded = load_account_holdings_by_account(
            resolved_mode, resolved_id, exec_day=exec_day_str, db_path=db_path
        )
        accounts_list = loaded["accounts"]
        source_label = loaded["label"]
        warnings = list(loaded["warnings"])
    else:
        holdings, warnings = parse_manual_holdings(manual_holdings)
        cur_cash = round(float(manual_cash or 0.0), 2)
        source_label = "手工快录持仓（示例预填，可直接修改）" if used_demo_fallback else "手工快录持仓"
        accounts_list = [{
            "account_id": "手工快录账户",
            "cash": cur_cash,
            "holdings": holdings,
            "sellable_holdings": None,
            "restricted_reasons": {},
            "unmatched_items": [],
        }]

    # 决定现金策略：若未显式指定（auto），带偏离带的模拟盘默认沿用整手残留现金策略，其余默认全额投入
    if cash_policy not in ("invest_all", "residual_keep"):
        is_band_sim = any(a.get("is_band_sim") for a in accounts_list)
        resolved_cash_policy = "residual_keep" if is_band_sim else "invest_all"
    else:
        resolved_cash_policy = cash_policy

    all_held_codes = sorted({c for a in accounts_list for c in a["holdings"]})
    held_snaps, mkt_day = fetch_market_snapshots(all_held_codes, db_path=db_path)
    est_mv = sum(
        position_value(q, held_snaps[c]["close"])
        for a in accounts_list
        for c, q in a["holdings"].items()
        if c in held_snaps and held_snaps[c].get("close")
    )
    est_cash = sum(a["cash"] for a in accounts_list)
    estimated = est_mv + est_cash + max(0.0, float(extra_cash or 0.0))
    est_capital = max(10_000.0, estimated * (1. - reserve_ratio))

    target_pack = build_target_weights(
        strategy_key=strategy_key,
        capital=est_capital,
        held_codes=set(all_held_codes),
        concise=concise,
    )
    sec_by_code = _load_security_maps()[0]
    has_existing_cb = any(sec_by_code.get(c, {}).get("instrument_type") == "CB" for c in all_held_codes)
    resolved_cb_mode = str(cb_sleeve_mode or DEFAULT_CB_SLEEVE_MODE).strip().lower()
    if resolved_cb_mode not in CB_SLEEVE_MODES:
        resolved_cb_mode = DEFAULT_CB_SLEEVE_MODE
    eff_cb_signal = cb_signal if cb_signal is not None else load_cb_sleeve_signal()
    target_pack, cb_sleeve_info = apply_cb_sleeve_to_targets(
        target_pack,
        resolved_cb_mode,
        capital=est_capital,
        cb_signal=eff_cb_signal,
        has_existing_cb=has_existing_cb,
    )
    # 若用户已有单券可转债触发强赎红灯，无论当前转债开关是否开启，强制标为清仓卖出防强制低价赎回
    redeem_alerts = (eff_cb_signal.get("redeem_alerts") if eff_cb_signal else None) or _load_cb_redeem_alerts()
    for code in all_held_codes:
        meta_c = sec_by_code.get(code, {})
        if meta_c.get("instrument_type") == "CB" and code in redeem_alerts:
            why_r = redeem_alerts[code]
            target_pack["targets"][code] = {
                **meta_c,
                "code": code,
                "name": meta_c.get("name", code),
                "instrument_type": "CB",
                "board": "CB",
                "board_label": "可转债",
                "sleeve": "CB",
                "weight": 0.0,
                "force_sell": True,
                "source": f"强赎强制清仓（{why_r}）",
            }
            warnings.append(f"⚠️ 持仓可转债 {code}（{meta_c.get('name', code)}）已触发强赎预警：{why_r}，已强制列入卖出清单，请及时卖出或转股！")

    # 若用户持有含转债场外基金且开启了非零转债独立仓，提示核对已有转债风险敞口
    if cb_sleeve_info and cb_sleeve_info.get("applied_weight", 0.0) > 0:
        otc_cb_held = [
            f"{c}({sec_by_code[c].get('name', c)})"
            for c in all_held_codes
            if c in sec_by_code and sec_by_code[c].get("instrument_type") == "OTC_FUND"
            and any(k in str(sec_by_code[c].get("name") or "") for k in ("转债", "可转债"))
        ]
        if otc_cb_held:
            warnings.append(f"转债敞口提示：您已持有场外转债基金 {'、'.join(otc_cb_held)}，请先核对其实际转债仓位后再决定是否叠加单券可转债。")
        if accounts_list and not any(_is_brokerage_account(a["account_id"]) for a in accounts_list):
            warnings.append("平台权限提示：当前所选平台不支持场内单券可转债交易，请切换至同花顺等证券账户执行转债买单。")

    boost_ref = strategy_key.removeprefix("alloc:")
    apex_spec_pre = alloc_engine.fund_portfolios.APEX_CTA_SPECS.get(boost_ref)
    vanguard_spec_pre = alloc_engine.fund_portfolios.VANGUARD_BOOST_SPECS.get(boost_ref)
    auto_margin_borrow = 0.0
    effective_extra_cash = float(extra_cash or 0.0)
    if vanguard_spec_pre and vanguard_spec_pre.get("mode") != "futures_basis" and abs(effective_extra_cash) < 1e-6:
        own_eq_pre = max(0.0, float(est_mv + est_cash))
        vb_pre = alloc_engine.fund_portfolios.vanguard_boost_status(boost_ref, capital=own_eq_pre)
        if vb_pre and float(vb_pre.get("borrow_amount") or 0.0) > 100.0:
            auto_margin_borrow = round(float(vb_pre["borrow_amount"]), 2)
            effective_extra_cash = auto_margin_borrow
    elif apex_spec_pre and float(apex_spec_pre.get("spot_lev") or 1.0) > 1.01 and float(apex_spec_pre.get("annual_borrow_rate") or 0.0) > 0 and abs(effective_extra_cash) < 1e-6:
        own_eq_pre = max(0.0, float(est_mv + est_cash)) * (1.0 - reserve_ratio)
        auto_margin_borrow = round(own_eq_pre * float(apex_spec_pre["spot_pct"]) * (float(apex_spec_pre["spot_lev"]) - 1.0), 2)
        effective_extra_cash = auto_margin_borrow

    vb_fut_ready_pre = False
    if vanguard_spec_pre and vanguard_spec_pre.get("mode") == "futures_basis":
        own_eq_fut = max(0.0, float(est_mv + est_cash + max(0.0, float(extra_cash or 0.0))))
        vb_fut_pre = alloc_engine.fund_portfolios.vanguard_boost_status(boost_ref, capital=own_eq_fut)
        vb_fut_ready_pre = bool(vb_fut_pre and vb_fut_pre.get("futures_ready"))
    spot_alloc_ratio = (
        float(apex_spec_pre["spot_pct"])
        if apex_spec_pre
        else (0.90 if vb_fut_ready_pre else 1.0)
    )
    if apex_spec_pre and auto_margin_borrow > 0:
        # 含两融增压的全天候方案：target_capital 已包含 auto_margin_borrow，期货现金按自有资金占比扣留
        own_tot_pre = max(1.0, float(est_mv + est_cash))
        futures_ratio_eff = round((1.0 - reserve_ratio) * float(apex_spec_pre["cash_carve_pct"]) * own_tot_pre / (own_tot_pre + auto_margin_borrow), 8)
        effective_spot_scale = max(0.0, 1.0 - reserve_ratio - futures_ratio_eff)
        total_cash_reserve_ratio = round(max(0.0, 1.0 - effective_spot_scale), 8)
    else:
        effective_spot_scale = max(0.0, (1.0 - reserve_ratio) * spot_alloc_ratio)
        total_cash_reserve_ratio = round(max(0.0, 1.0 - effective_spot_scale), 8)
    if effective_spot_scale < 0.999999:
        targets = {code: dict(asset, weight=asset["weight"] * effective_spot_scale)
                   for code, asset in target_pack["targets"].items()}
        target_pack = dict(
            target_pack,
            targets=targets,
            strategy_meta=dict(
                target_pack["strategy_meta"],
                reserve_ratio=reserve_ratio,
                total_cash_reserve_ratio=total_cash_reserve_ratio,
                futures_cash_carve_pct=round((1.0 - spot_alloc_ratio) * 100.0, 1),
            ),
        )

    if strategy_key == "alloc:nn4_all" or strategy_key.removeprefix("alloc:") in alloc_engine.fund_portfolios.CATALOG:
        warnings.append(target_pack["strategy_note"])
    elif cb_sleeve_info and cb_sleeve_info.get("note"):
        warnings.append(cb_sleeve_info["note"])
    if cb_sleeve_info and cb_sleeve_info.get("warning"):
        warnings.append(cb_sleeve_info["warning"])
    all_codes = sorted(set(all_held_codes) | set(target_pack["targets"].keys()))
    all_snaps, mkt_day_all = fetch_market_snapshots(all_codes, db_path=db_path)
    for code, asset in target_pack["targets"].items():
        if asset.get("instrument_type") == "CB" and code not in all_snaps and asset.get("close"):
            all_snaps[code] = {
                "code": code,
                "close": float(asset["close"]),
                "price_date": str(asset.get("price_date") or ""),
                "is_suspended": False,
                "is_missing_price": False,
            }
    as_of = max(mkt_day_all, target_pack["as_of"]) if (mkt_day_all or target_pack["as_of"]) else ""

    plan = compute_multi_account_rebalance_plan(
        accounts=accounts_list,
        separate_accounts=separate_accounts,
        target_items=target_pack["targets"],
        extra_cash=effective_extra_cash,
        incremental_only=incremental_only,
        min_trade_pct=min_trade_pct,
        cash_policy=resolved_cash_policy,
        market_snapshots=all_snaps,
        strategy_meta=target_pack["strategy_meta"],
        strategy_key=target_pack["strategy_key"],
        strategy_note=target_pack["strategy_note"],
        as_of=as_of,
        source_label=source_label,
        is_band_scheme=target_pack["is_band_scheme"],
        band_pct=target_pack["band_pct"],
        warnings=warnings,
        rotate_stocks=rotate_stocks,
        keep_cap=keep_cap,
        max_stocks=max_stocks,
    )
    plan["reserve_ratio"] = reserve_ratio
    plan["reserve_amount"] = round(max(0., plan["summary"]["post_deposit_assets"]) * reserve_ratio, 2)
    tranches = 1 if incremental_only else max(1, min(12, int(tranches)))
    if tranches > 1:
        plan = apply_tranche_pacing(plan, tranches, accounts=accounts_list)
    else:
        plan["tranche_info"] = None
    plan["resolved_source_mode"] = resolved_mode
    blocked_us_gap = round(sum(float(item.get("target_gap") or 0.0) for item in (plan.get("quote_previews") or [])), 2)
    us_parking_guide = None
    if blocked_us_gap >= 10_000.0:
        us_parking_guide = {
            "blocked_amount": blocked_us_gap,
            "title": "高溢价美股预算泊车指引",
            "summary": (
                f"当前有约 {blocked_us_gap:,.0f} 元美股预算因场内溢价超过 5% 被门禁暂缓买入："
                "本批调仓已将该笔预算严格留作现金（绝不挪去超配 A 股），建议先放入场内货币基金（511880 银华日利 / 511990 华宝添益）"
                "或国债逆回购赚取现金收益，等场内溢价回落至 5% 以内再买入（既有主动型 QDII 保持原仓不追买）。"
            ),
        }
        plan["warnings"].append(us_parking_guide["summary"])
    plan.update(rotate_stocks=rotate_stocks, tranches=tranches, concise=concise,
                keep_cap=keep_cap if rotate_stocks else 0.0, max_stocks=max_stocks if rotate_stocks else 0,
                cb_sleeve_mode=resolved_cb_mode, cb_sleeve=cb_sleeve_info,
                intraday_clock=dict(INTRADAY_CLOCK_GUIDE), us_parking_guide=us_parking_guide,
                vanguard_boost=None, apex_cta_plan=None, auto_margin_borrow=auto_margin_borrow)
    boost_ref = strategy_key.removeprefix("alloc:")
    if boost_ref in alloc_engine.fund_portfolios.VANGUARD_BOOST_SPECS:
        own_eq = max(0.0, float(est_mv + est_cash + max(0.0, float(extra_cash or 0.0))))
        vb = alloc_engine.fund_portfolios.vanguard_boost_status(boost_ref, capital=own_eq)
        if vb:
            plan["vanguard_boost"] = vb
            plan["warnings"].append(f"{vb['label']}（{vb['regime_label']}）：{vb['action_note']}")
    elif boost_ref in alloc_engine.fund_portfolios.APEX_CTA_SPECS:
        own_eq = max(0.0, float(est_mv + est_cash + max(0.0, float(extra_cash or 0.0))))
        # 先扣用户现金留存，再将剩余可投资本金按 87%/13% 拆分现货与期货实划现金，杜绝两笔现金争用同一笔钱
        investable_eq = round(max(0.0, own_eq * (1.0 - reserve_ratio)), 2)
        ap = alloc_engine.fund_portfolios.apex_cta_execution_plan(boost_ref, capital=investable_eq)
        if ap:
            plan["apex_cta_plan"] = ap
            plan["warnings"].append(f"{ap['label']}：{ap['threshold_note']}")
    mark_buy_funding(plan, accounts_list)
    futures_cash_need = round(
        float((plan.get("apex_cta_plan") or {}).get("futures_cash") or 0.0)
        + float((plan.get("vanguard_boost") or {}).get("futures_cash") or 0.0),
        2,
    )
    plan["futures_cash_reserve"] = futures_cash_need
    plan["total_cash_reserve"] = round(plan["reserve_amount"] + futures_cash_need, 2)
    if plan["total_cash_reserve"] > 0:
        summary = plan["summary"]
        plan["reserve_shortfall"] = round(max(0., plan["total_cash_reserve"] - summary["ending_cash"]), 2)
        if plan["reserve_shortfall"]:
            plan["warnings"].append(
                f"按本批成交与费用估算，距离合计应留现金（用户预留 {plan['reserve_amount']:,.2f} + 期货实划 {futures_cash_need:,.2f} = {plan['total_cash_reserve']:,.2f} 元）"
                f"还差 {plan['reserve_shortfall']:,.2f} 元。请核对可卖量、到账日和整手限制。"
            )
    else:
        plan["reserve_shortfall"] = 0.0
    plan["resolved_source_id"] = resolved_id
    plan["manual_holdings_text"] = manual_holdings
    plan["manual_cash"] = accounts_list[0]["cash"] if (resolved_mode == "manual" and accounts_list) else float(manual_cash or 0.0)
    plan["used_demo_fallback"] = used_demo_fallback
    plan["account_sources"] = sources
    plan["strategy_catalog"] = list_strategy_catalog()
    return plan
