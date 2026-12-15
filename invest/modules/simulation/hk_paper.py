"""港股通与 A+H 混合原生独立模拟盘引擎（严守港股制度：自定义每手股数、两地交易日历、港币结算汇率、0.1%双边印花税与20%/28%红利税）。

完全独立于 A 股 `port_paper_*` 七表与 `rebalance_diff`（绝不混入 A 股 100 股手数或 A 股撮合账本），
在 `业务.sqlite` 中维护独立 `hk_paper_*` 表，支持：
  - `HK_PORT:hk_connect_v2_lowbeta`（港股通 2.0 双桶低 Beta · 100 万人民币起投前向跟踪）
  - `HK_PORT:fund_bg_pub12_iv20_ah30`（进攻门控 · AH折价换H · A+H 混合 100 万人民币起投前向跟踪）
  - 逐日按两地共同有效收盘价与官方上交所 `sgt_fx` 汇率估值；
  - 港股严格按真实 `lot_size`（200/400/500/1000/2000 股等）整手下单，实扣双边 0.10% 印花税 + 0.0085% 征费 + 万三佣金（最低 3 港元）+ 12bp 滑点，除净日实扣 H 股 20% / 红筹 28% 红利税；
  - A 股个股与场内 ETF 按各自整手规则（A 股 100 股 / 科创板起购 200 股，ETF 100 份）与对应人民币费率撮合，统一人民币计价。
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from invest.platform.calendar import is_trading_day, next_trading_day, trading_days_between
from invest.platform.runtime.paths import BUSINESS_DB, DATA_ROOT, STD_ROOT

BJ = timezone(timedelta(hours=8))
HK_ROOT = STD_ROOT / "hk_connect"
HK_V2_SNAPSHOT = DATA_ROOT / "回测" / "hk_v2_lowbeta_live_snapshot.json"

HK_STAMP_RATE = 0.0010       # 双边政府印花税 0.10%
HK_LEVIES_RATE = 0.000085    # SFC 0.0027% + AFRC 0.00015% + HKEX 0.00565%
HK_COMM_RATE = 0.0003        # 佣金万三
HK_COMM_MIN_HKD = 3.0        # 最低 3 港元
HK_SLIPPAGE_RATE = 0.0012    # 单边 12bp 滑点

CN_STOCK_BUY_FEE = 0.0003    # A 股买入佣金+过户 0.03%
CN_STOCK_SELL_FEE = 0.0008   # A 股卖出印花税 0.05% + 佣金过户 0.03%
CN_STOCK_SLIPPAGE = 0.0005   # A 股单边 5bp 滑点
CN_ETF_FEE = 0.0002          # 场内 ETF 双边 0.02%（免印花税）
CN_ETF_SLIPPAGE = 0.0003     # 场内 ETF 单边 3bp 滑点
CN_FEE_MIN_CNY = 5.0         # A 股/ETF 最低佣金 5 元

DEFAULT_HK_ACCOUNT = {
    "account_id": "HK_PORT:hk_connect_v2_lowbeta",
    "name": "港股通 2.0 双桶低 Beta（原生港股模拟）",
    "category": "港股通原生 · 观察",
    "strategy_ref": "hk_connect_v2_lowbeta",
    "opening_cash": 1_000_000.0,
    "rebalance_days": 63,
}

HYBRID_AH30_ACCOUNT = {
    "account_id": "HK_PORT:fund_bg_pub12_iv20_ah30",
    "name": "进攻门控 · AH折价换H（A+H混合模拟）",
    "category": "港股通原生 · 观察",
    "strategy_ref": "fund_bg_pub12_iv20_ah30",
    "opening_cash": 1_000_000.0,
    "rebalance_days": 0,  # 月频：跟随每月新发布的 AH 折价换 H 目标表
}


def _now_iso() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%dT%H:%M:%S+08:00")


def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path or BUSINESS_DB), timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_hk_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS hk_paper_account (
            account_id     TEXT PRIMARY KEY,
            name           TEXT NOT NULL,
            category       TEXT NOT NULL,
            strategy_ref   TEXT NOT NULL,
            opening_cash   REAL NOT NULL,
            cash_cny       REAL NOT NULL,
            rebalance_days INTEGER NOT NULL DEFAULT 63,
            status         TEXT NOT NULL DEFAULT 'RUNNING',
            start_day      TEXT NOT NULL,
            current_day    TEXT NOT NULL,
            last_rebal_day TEXT,
            created_at     TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS hk_paper_position (
            account_id  TEXT NOT NULL,
            code        TEXT NOT NULL,
            name        TEXT NOT NULL,
            qty         INTEGER NOT NULL,
            lot_size    INTEGER NOT NULL,
            avg_cost_cny REAL NOT NULL,
            div_tax_rate REAL NOT NULL DEFAULT 0.20,
            market      TEXT NOT NULL DEFAULT 'HK',
            PRIMARY KEY (account_id, code)
        );
        CREATE TABLE IF NOT EXISTS hk_paper_order (
            order_id   TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            signal_day TEXT NOT NULL,
            exec_day   TEXT NOT NULL,
            code       TEXT NOT NULL,
            name       TEXT NOT NULL,
            side       TEXT NOT NULL,
            qty        INTEGER NOT NULL,
            lot_size   INTEGER NOT NULL,
            status     TEXT NOT NULL,
            reason     TEXT,
            created_at TEXT NOT NULL,
            market     TEXT NOT NULL DEFAULT 'HK'
        );
        CREATE TABLE IF NOT EXISTS hk_paper_fill (
            fill_id     INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id    TEXT NOT NULL,
            account_id  TEXT NOT NULL,
            trading_date TEXT NOT NULL,
            code        TEXT NOT NULL,
            name        TEXT NOT NULL,
            side        TEXT NOT NULL,
            qty         INTEGER NOT NULL,
            price_hkd   REAL NOT NULL,
            fx_rate     REAL NOT NULL,
            amount_cny  REAL NOT NULL,
            fee_cny     REAL NOT NULL,
            created_at  TEXT NOT NULL,
            market      TEXT NOT NULL DEFAULT 'HK'
        );
        CREATE TABLE IF NOT EXISTS hk_paper_nav (
            account_id      TEXT NOT NULL,
            trading_date    TEXT NOT NULL,
            nav_cny         REAL NOT NULL,
            cash_cny        REAL NOT NULL,
            market_value_cny REAL NOT NULL,
            unit_nav        REAL NOT NULL,
            fx_mid          REAL NOT NULL,
            dividend_net_cny REAL NOT NULL DEFAULT 0.0,
            PRIMARY KEY (account_id, trading_date)
        );
        """
    )
    for tbl in ("hk_paper_position", "hk_paper_order", "hk_paper_fill"):
        cols = {row[1] for row in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
        if "market" not in cols:
            conn.execute(f"ALTER TABLE {tbl} ADD COLUMN market TEXT NOT NULL DEFAULT 'HK'")


def _parse_dps_hkd(plan: str, mid_fx: float = 0.90) -> float:
    if not isinstance(plan, str) or not plan or "不派" in plan or "无" in plan:
        return 0.0
    m = re.search(r"(?:港币|港元|HK\$|HKD)\s*([0-9]+(?:\.[0-9]+)?)", plan, re.I)
    if m:
        return float(m.group(1))
    m2 = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:港仙)", plan)
    if m2:
        return float(m2.group(1)) / 100.0
    m3 = re.search(r"(?:人民币|RMB|CNY)\s*([0-9]+(?:\.[0-9]+)?)", plan, re.I)
    if m3:
        return float(m3.group(1)) / max(mid_fx, 0.5)
    m4 = re.search(r"(?:美元|US\$|USD)\s*([0-9]+(?:\.[0-9]+)?)", plan, re.I)
    if m4:
        return float(m4.group(1)) * 7.80
    return 0.0


def _load_hk_market(root: Path = HK_ROOT) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = pd.read_parquet(root / "hk_daily_raw.parquet")
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    fx = pd.read_parquet(root / "sgt_fx.parquet")
    fx["trading_date"] = pd.to_datetime(fx["trading_date"]).dt.normalize()
    fx = fx.sort_values("trading_date").drop_duplicates("trading_date", keep="last").set_index("trading_date")
    meta = pd.read_parquet(root / "hk_meta.parquet").set_index("code")
    div_path = root / "hk_dividends.parquet"
    divs = pd.read_parquet(div_path) if div_path.exists() else pd.DataFrame(columns=["code", "除净日", "分红方案"])
    if len(divs):
        divs["ex_dt"] = pd.to_datetime(divs["除净日"], errors="coerce").dt.normalize()
    return raw, fx, meta, divs


def _hk_fee_cny(gross_hkd: float, fx_rate: float) -> float:
    comm_hkd = max(gross_hkd * HK_COMM_RATE, HK_COMM_MIN_HKD)
    fee_hkd = gross_hkd * (HK_STAMP_RATE + HK_LEVIES_RATE) + comm_hkd
    return round(fee_hkd * fx_rate, 2)


def _cn_fee_cny(gross_cny: float, market: str, side: str) -> float:
    if market == "CN_ETF":
        return round(max(gross_cny * CN_ETF_FEE, CN_FEE_MIN_CNY), 2)
    rate = CN_STOCK_SELL_FEE if side == "SELL" else CN_STOCK_BUY_FEE
    return round(max(gross_cny * rate, CN_FEE_MIN_CNY), 2)


def _cn_slippage(market: str) -> float:
    return CN_ETF_SLIPPAGE if market == "CN_ETF" else CN_STOCK_SLIPPAGE


def _cn_lot_rules(code: str, market: str) -> tuple[int, int]:
    """返回 A 股/ETF 的 (最低起购量, 递增步长)：科创板 200 起购、1 股递增，其余 100 股/份整手。"""
    if market == "CN_STOCK" and str(code).startswith(("688", "689")):
        return 200, 1
    return 100, 100


def _cn_lot_size(code: str, market: str) -> int:
    return _cn_lot_rules(code, market)[0]


def _default_cn_bars(codes: list[str] | set[str], day: date) -> dict[str, dict]:
    from invest.modules.simulation import portfolio_paper as pp

    return pp.load_bars_for_day(list(codes), day)


def _default_cn_actions(codes: list[str] | set[str], day: date) -> dict[str, dict]:
    from invest.modules.simulation import portfolio_paper as pp

    return pp.load_corporate_actions_for_day(list(codes), day)


def _default_ah30_plan(day: date, budget_cny: float, held_codes: set[str] | None = None) -> dict:
    from invest.modules.allocation import fund_portfolios as fp
    from invest.modules.portfolio.rebalance_diff import fetch_market_snapshots

    plan = fp.target(fp.R132_AH30, day.isoformat(), budget_cny)
    funds_selected: dict[str, tuple[float, str]] = {}
    pending_funds: set[str] = set()
    universe = [code for key in plan["funds"] for code in fp.EXPOSURES[key][1]]
    quotes, _ = fetch_market_snapshots(universe)
    choices = fp.choose_funds(plan["funds"], quotes, day.isoformat(), held_codes or set())
    for item in choices:
        if item["choices"][0]["ready"]:
            funds_selected[item["code"]] = (float(item["weight"]), f"{item['exposure']}（{item['reason']}）")
        else:
            pending_funds.add(str(item["code"]))
            for peer in fp.EXPOSURES.get(item.get("exposure_key", ""), ("", ()))[1]:
                pending_funds.add(str(peer))
    return {
        "date": plan["date"],
        "carried": bool(plan["carried"]),
        "equity": float(plan["equity"]),
        "funds": funds_selected,
        "pending_funds": sorted(pending_funds),
        "stocks": {str(k): float(v) for k, v in plan["stocks"].items()},
        "ah_swaps": dict(plan.get("ah_swaps") or {}),
    }


def _target_ah30_orders(
    budget_cny: float,
    day: date,
    raw: pd.DataFrame,
    fx: pd.DataFrame,
    meta: pd.DataFrame,
    plan_provider=None,
    cn_bars_provider=None,
    held_codes: set[str] | None = None,
) -> tuple[list[dict], str, set[str]]:
    plan = (plan_provider or _default_ah30_plan)(day, budget_cny, held_codes)
    if not plan:
        return [], "", set()
    ts = pd.Timestamp(day)
    fx_avail = fx.loc[:ts]
    if fx_avail.empty:
        return [], str(plan.get("date") or ""), set()
    buy_fx = float(fx_avail["buy_fx"].iloc[-1])
    hk_bars = raw[raw["date"] <= ts].sort_values("date").groupby("code").last()

    ah_swaps = plan.get("ah_swaps") or {}
    funds_map = plan.get("funds") or {}
    stocks_map = plan.get("stocks") or {}
    missing_codes: set[str] = set(plan.get("pending_funds") or ())
    cn_codes = set(funds_map.keys()) | {c for c in stocks_map if c not in ah_swaps}
    cn_bars = (cn_bars_provider or _default_cn_bars)(cn_codes, day) if cn_codes else {}

    orders: list[dict] = []
    # 1. 场内 ETF 仓位（人民币 100 份整手）
    for code, item in funds_map.items():
        weight, note = item if isinstance(item, tuple) else (float(item), "ETF")
        bar = cn_bars.get(code) or {}
        px = bar.get("close") or bar.get("prev_close")
        if px is None or not math.isfinite(float(px)) or float(px) <= 0:
            missing_codes.add(str(code))
            continue
        lot_sz = 100
        lot_cny = float(px) * lot_sz * (1.0 + CN_ETF_FEE + CN_ETF_SLIPPAGE)
        lots = int((budget_cny * float(weight)) // lot_cny) if lot_cny > 0 else 0
        if lots <= 0:
            continue
        orders.append({
            "code": str(code),
            "name": str(bar.get("name") or code),
            "qty": lots * lot_sz,
            "lot_size": lot_sz,
            "div_tax_rate": 0.0,
            "market": "CN_ETF",
            "reason": f"A+H混合ETF · {note}",
        })

    # 2. 股票仓位（未换持保留 A 股，命中 AH 溢价 ≥30% 换持港股通 H 股）
    eq_w = float(plan.get("equity") or 0.0)
    for a_code, w_rel in stocks_map.items():
        target_cny = budget_cny * eq_w * float(w_rel)
        if target_cny <= 0:
            continue
        if a_code in ah_swaps:
            sw = ah_swaps[a_code]
            hk_code = str(sw["hk_code"]).zfill(5)
            if hk_code not in hk_bars.index:
                missing_codes.add(hk_code)
                continue
            close_hkd = float(hk_bars.at[hk_code, "close"])
            if not math.isfinite(close_hkd) or close_hkd <= 0:
                missing_codes.add(hk_code)
                continue
            lot_sz = int(sw.get("lot_size") or (meta.at[hk_code, "lot_size"] if (hk_code in meta.index and pd.notna(meta.at[hk_code, "lot_size"])) else 100))
            tax_r = float(sw.get("div_tax", meta.at[hk_code, "div_tax_rate"] if (hk_code in meta.index and pd.notna(meta.at[hk_code, "div_tax_rate"])) else 0.20))
            lot_cny = close_hkd * buy_fx * lot_sz * (1.0 + HK_STAMP_RATE + HK_LEVIES_RATE + HK_COMM_RATE + HK_SLIPPAGE_RATE)
            lots = int(target_cny // lot_cny) if lot_cny > 0 else 0
            if lots <= 0:
                continue
            prem_pct = float(sw.get("prem", 0.0)) * 100.0
            orders.append({
                "code": hk_code,
                "name": str(sw.get("hk_name") or hk_code),
                "qty": lots * lot_sz,
                "lot_size": lot_sz,
                "div_tax_rate": tax_r,
                "market": "HK",
                "reason": f"AH溢价+{prem_pct:.1f}%换持H股（原A股{a_code}）· 每手{lot_sz}股 · 红利税{int(round(tax_r * 100))}%",
            })
        else:
            bar = cn_bars.get(a_code) or {}
            px = bar.get("close") or bar.get("prev_close")
            if px is None or not math.isfinite(float(px)) or float(px) <= 0:
                missing_codes.add(str(a_code))
                continue
            min_qty, step_qty = _cn_lot_rules(a_code, "CN_STOCK")
            unit_cny = float(px) * (1.0 + CN_STOCK_BUY_FEE + CN_STOCK_SLIPPAGE)
            raw_qty = int(target_cny // unit_cny) if unit_cny > 0 else 0
            qty = (raw_qty // step_qty) * step_qty if raw_qty >= min_qty else 0
            if qty <= 0:
                continue
            orders.append({
                "code": str(a_code),
                "name": str(bar.get("name") or a_code),
                "qty": qty,
                "lot_size": step_qty,
                "div_tax_rate": 0.0,
                "market": "CN_STOCK",
                "reason": f"A+H混合A股 · 未触发AH换持",
            })
    return orders, str(plan.get("date") or ""), missing_codes


def _target_hk_orders(
    budget_cny: float,
    day: date,
    raw: pd.DataFrame,
    fx: pd.DataFrame,
    meta: pd.DataFrame,
    snapshot_path: Path = HK_V2_SNAPSHOT,
) -> list[dict]:
    doc = json.loads(snapshot_path.read_text(encoding="utf-8"))
    top15 = doc.get("top15") or []
    if not top15:
        return []
    ts = pd.Timestamp(day)
    fx_avail = fx.loc[:ts]
    if fx_avail.empty:
        return []
    buy_fx = float(fx_avail["buy_fx"].iloc[-1])
    day_bars = raw[raw["date"] <= ts].sort_values("date").groupby("code").last()
    w_each = 1.0 / len(top15)
    target_each_cny = budget_cny * w_each
    orders = []
    for it in top15:
        code = str(it["code"]).zfill(5)
        if code not in day_bars.index:
            continue
        close_hkd = float(day_bars.at[code, "close"])
        if not math.isfinite(close_hkd) or close_hkd <= 0:
            continue
        lot_sz = int(meta.at[code, "lot_size"]) if (code in meta.index and pd.notna(meta.at[code, "lot_size"]) and float(meta.at[code, "lot_size"]) > 0) else 100
        tax_r = float(meta.at[code, "div_tax_rate"]) if (code in meta.index and pd.notna(meta.at[code, "div_tax_rate"])) else 0.20
        lot_cny = close_hkd * buy_fx * lot_sz * (1.0 + HK_STAMP_RATE + HK_LEVIES_RATE + HK_COMM_RATE + HK_SLIPPAGE_RATE)
        lots = int(target_each_cny // lot_cny) if lot_cny > 0 else 0
        if lots <= 0:
            continue
        orders.append({
            "code": code,
            "name": str(it.get("name") or code),
            "qty": lots * lot_sz,
            "lot_size": lot_sz,
            "div_tax_rate": tax_r,
            "reason": f"港股通2.0 {it.get('bucket', '')} · 每手{lot_sz}股 · 红利税{int(round(tax_r*100))}%",
        })
    return orders


def ensure_hk_paper_account(
    start_day: date | None = None,
    db_path: Path | str | None = None,
    root: Path = HK_ROOT,
    snapshot_path: Path = HK_V2_SNAPSHOT,
) -> dict:
    """幂等创建独立港股通 2.0 百万人民币原生模拟盘，并在起始日挂出次日开盘整手建仓委托。"""
    spec = DEFAULT_HK_ACCOUNT
    raw, fx, meta, _ = _load_hk_market(root)
    day = start_day or min(pd.to_datetime(raw["date"]).max().date(), fx.index.max().date())
    day_str = day.isoformat()
    exec_day = next_trading_day("SSE", day).isoformat()
    now_iso = _now_iso()
    mid_fx = float(fx.loc[:pd.Timestamp(day), "mid_fx"].iloc[-1])

    with closing(_connect(db_path)) as conn:
        init_hk_schema(conn)
        existing = conn.execute("SELECT account_id FROM hk_paper_account WHERE account_id = ?", (spec["account_id"],)).fetchone()
        if existing:
            pend = conn.execute("SELECT COUNT(*) FROM hk_paper_order WHERE account_id=? AND status='PENDING'", (spec["account_id"],)).fetchone()[0]
            return {"account_id": spec["account_id"], "created": False, "orders_queued": int(pend)}

        orders = _target_hk_orders(spec["opening_cash"], day, raw, fx, meta, snapshot_path)
        with conn:
            conn.execute(
                """INSERT INTO hk_paper_account
                   (account_id, name, category, strategy_ref, opening_cash, cash_cny, rebalance_days,
                    status, start_day, current_day, last_rebal_day, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?)""",
                (spec["account_id"], spec["name"], spec["category"], spec["strategy_ref"],
                 spec["opening_cash"], spec["opening_cash"], spec["rebalance_days"],
                 day_str, day_str, day_str, now_iso),
            )
            conn.execute(
                """INSERT OR IGNORE INTO hk_paper_nav
                   (account_id, trading_date, nav_cny, cash_cny, market_value_cny, unit_nav, fx_mid, dividend_net_cny)
                   VALUES (?, ?, ?, ?, 0.0, 1.0, ?, 0.0)""",
                (spec["account_id"], day_str, spec["opening_cash"], spec["opening_cash"], mid_fx),
            )
            for od in orders:
                oid = f"{spec['account_id']}:{day_str}:BUY:{od['code']}"
                conn.execute(
                    """INSERT OR IGNORE INTO hk_paper_order
                       (order_id, account_id, signal_day, exec_day, code, name, side, qty, lot_size, status, reason, created_at, market)
                       VALUES (?, ?, ?, ?, ?, ?, 'BUY', ?, ?, 'PENDING', ?, ?, 'HK')""",
                    (oid, spec["account_id"], day_str, exec_day, od["code"], od["name"],
                     od["qty"], od["lot_size"], od["reason"], now_iso),
                )
        return {"account_id": spec["account_id"], "created": True, "start_day": day_str, "exec_day": exec_day, "orders_queued": len(orders)}


def ensure_ah30_paper_account(
    start_day: date | None = None,
    db_path: Path | str | None = None,
    root: Path = HK_ROOT,
    plan_provider=None,
    cn_bars_provider=None,
) -> dict:
    """幂等创建独立 A+H 混合原生模拟盘（进攻门控 · AH折价换H），按目标挂出次日开盘委托。"""
    spec = HYBRID_AH30_ACCOUNT
    raw, fx, meta, _ = _load_hk_market(root)
    day = start_day or min(pd.to_datetime(raw["date"]).max().date(), fx.index.max().date())
    day_str = day.isoformat()
    exec_day = next_trading_day("SSE", day).isoformat()
    now_iso = _now_iso()
    mid_fx = float(fx.loc[:pd.Timestamp(day), "mid_fx"].iloc[-1])

    with closing(_connect(db_path)) as conn:
        init_hk_schema(conn)
        existing = conn.execute("SELECT account_id FROM hk_paper_account WHERE account_id = ?", (spec["account_id"],)).fetchone()
        if existing:
            pend = conn.execute("SELECT COUNT(*) FROM hk_paper_order WHERE account_id=? AND status='PENDING'", (spec["account_id"],)).fetchone()[0]
            return {"account_id": spec["account_id"], "created": False, "orders_queued": int(pend)}

        orders, plan_date, _ = _target_ah30_orders(
            spec["opening_cash"], day, raw, fx, meta,
            plan_provider=plan_provider, cn_bars_provider=cn_bars_provider,
        )
        rebal_mark = plan_date or day_str
        with conn:
            conn.execute(
                """INSERT INTO hk_paper_account
                   (account_id, name, category, strategy_ref, opening_cash, cash_cny, rebalance_days,
                    status, start_day, current_day, last_rebal_day, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?)""",
                (spec["account_id"], spec["name"], spec["category"], spec["strategy_ref"],
                 spec["opening_cash"], spec["opening_cash"], spec["rebalance_days"],
                 day_str, day_str, rebal_mark, now_iso),
            )
            conn.execute(
                """INSERT OR IGNORE INTO hk_paper_nav
                   (account_id, trading_date, nav_cny, cash_cny, market_value_cny, unit_nav, fx_mid, dividend_net_cny)
                   VALUES (?, ?, ?, ?, 0.0, 1.0, ?, 0.0)""",
                (spec["account_id"], day_str, spec["opening_cash"], spec["opening_cash"], mid_fx),
            )
            for od in orders:
                oid = f"{spec['account_id']}:{day_str}:BUY:{od['code']}"
                conn.execute(
                    """INSERT OR IGNORE INTO hk_paper_order
                       (order_id, account_id, signal_day, exec_day, code, name, side, qty, lot_size, status, reason, created_at, market)
                       VALUES (?, ?, ?, ?, ?, ?, 'BUY', ?, ?, 'PENDING', ?, ?, ?)""",
                    (oid, spec["account_id"], day_str, exec_day, od["code"], od["name"],
                     od["qty"], od["lot_size"], od["reason"], now_iso, od["market"]),
                )
        return {
            "account_id": spec["account_id"],
            "created": True,
            "start_day": day_str,
            "exec_day": exec_day,
            "plan_date": rebal_mark,
            "orders_queued": len(orders),
            "hk_orders": sum(1 for o in orders if o["market"] == "HK"),
            "cn_stock_orders": sum(1 for o in orders if o["market"] == "CN_STOCK"),
            "cn_etf_orders": sum(1 for o in orders if o["market"] == "CN_ETF"),
        }


def ensure_all_hk_paper_accounts(
    start_day: date | None = None,
    db_path: Path | str | None = None,
    root: Path = HK_ROOT,
    snapshot_path: Path = HK_V2_SNAPSHOT,
) -> list[dict]:
    """幂等确保全部原生港股与 A+H 混合观察模拟盘均已建户。"""
    return [
        ensure_hk_paper_account(start_day=start_day, db_path=db_path, root=root, snapshot_path=snapshot_path),
        ensure_ah30_paper_account(start_day=start_day, db_path=db_path, root=root),
    ]


def step_hk_portfolios(
    day: date,
    db_path: Path | str | None = None,
    root: Path = HK_ROOT,
    snapshot_path: Path = HK_V2_SNAPSHOT,
    plan_provider=None,
    cn_bars_provider=None,
    cn_actions_provider=None,
) -> list[dict]:
    """推进全部港股通与 A+H 混合原生模拟账户至交易日 `day`（双市场日历 + 各市场手数/税费 + 官方汇率 + 除净日扣税）。"""
    if not is_trading_day("SSE", day):
        return []
    raw, fx, meta, divs = _load_hk_market(root)
    hk_dates = set(pd.to_datetime(raw["date"]).dt.date.unique())
    fx_dates = set(fx.index.date)
    results = []

    with closing(_connect(db_path)) as conn:
        init_hk_schema(conn)
        accts = conn.execute("SELECT * FROM hk_paper_account WHERE status='RUNNING'").fetchall()
        for acct in accts:
            aid = acct["account_id"]
            is_hybrid = acct["strategy_ref"] == HYBRID_AH30_ACCOUNT["strategy_ref"]
            cur = date.fromisoformat(acct["current_day"])
            if day <= cur:
                results.append({"account_id": aid, "status": "ALREADY_STEPPED", "current_day": cur.isoformat()})
                continue
            stepped = []
            for d in trading_days_between("SSE", cur + timedelta(days=1), day):
                if d not in hk_dates or d not in fx_dates:
                    continue  # 任一市场休市或行情未落盘，顺延至下一个两地共同交易日
                ts = pd.Timestamp(d)
                d_str = d.isoformat()
                day_df = raw[raw["date"] == ts].set_index("code")
                buy_fx = float(fx.at[ts, "buy_fx"])
                sell_fx = float(fx.at[ts, "sell_fx"])
                mid_fx = float(fx.at[ts, "mid_fx"])
                now_iso = _now_iso()

                with conn:
                    cash_cny = float(conn.execute("SELECT cash_cny FROM hk_paper_account WHERE account_id=?", (aid,)).fetchone()[0])
                    pos_rows = {r["code"]: dict(r) for r in conn.execute("SELECT * FROM hk_paper_position WHERE account_id=? AND qty>0", (aid,))}
                    pending = conn.execute(
                        "SELECT * FROM hk_paper_order WHERE account_id=? AND status='PENDING' AND exec_day<=? ORDER BY CASE WHEN side='SELL' THEN 0 ELSE 1 END, code",
                        (aid, d_str),
                    ).fetchall()

                    cn_needed = {
                        c for c, p in pos_rows.items() if (p.get("market") or "HK") != "HK"
                    } | {
                        od["code"] for od in pending if (od["market"] or "HK") != "HK"
                    }
                    cn_bars = (cn_bars_provider or _default_cn_bars)(cn_needed, d) if cn_needed else {}
                    cn_pos_codes = [c for c, p in pos_rows.items() if (p.get("market") or "HK") != "HK"]
                    cn_actions = (cn_actions_provider or _default_cn_actions)(cn_pos_codes, d) if cn_pos_codes else {}

                    # 1. 除净/除权除息入账（港股实扣 20%/28% 红利税，A 股/ETF 按公司行动入账）
                    div_net_cny = 0.0
                    hk_pos_codes = [c for c, p in pos_rows.items() if (p.get("market") or "HK") == "HK"]
                    if len(divs) and hk_pos_codes:
                        day_divs = divs[(divs["ex_dt"] == ts) & (divs["code"].isin(hk_pos_codes))]
                        for dr in day_divs.itertuples():
                            dps = _parse_dps_hkd(str(getattr(dr, "分红方案", "")), mid_fx)
                            if dps > 0:
                                p = pos_rows[dr.code]
                                div_net_cny += round(p["qty"] * dps * (1.0 - p["div_tax_rate"]) * mid_fx, 2)
                    for code, ev in cn_actions.items():
                        p = pos_rows.get(code)
                        if not p:
                            continue
                        cash_ps = float(ev.get("cash_per_share") or 0.0)
                        if cash_ps > 0:
                            div_net_cny += round(p["qty"] * cash_ps, 2)
                        split_r = float(ev.get("split_ratio") or 0.0)
                        share_r = float(ev.get("share_ratio") or 0.0)
                        if split_r > 0 and abs(split_r - 1.0) > 1e-9:
                            new_qty = int(math.floor(p["qty"] * split_r))
                            if new_qty > 0:
                                p["avg_cost_cny"] = p["avg_cost_cny"] * p["qty"] / new_qty
                                p["qty"] = new_qty
                                conn.execute("UPDATE hk_paper_position SET qty=?, avg_cost_cny=? WHERE account_id=? AND code=?", (new_qty, p["avg_cost_cny"], aid, code))
                        elif share_r > 0:
                            new_qty = int(math.floor(p["qty"] * (1.0 + share_r)))
                            if new_qty > 0:
                                p["avg_cost_cny"] = p["avg_cost_cny"] * p["qty"] / new_qty
                                p["qty"] = new_qty
                                conn.execute("UPDATE hk_paper_position SET qty=?, avg_cost_cny=? WHERE account_id=? AND code=?", (new_qty, p["avg_cost_cny"], aid, code))
                    cash_cny = round(cash_cny + div_net_cny, 2)

                    # 2. 撮合到期委托（先卖后买，按各自市场开盘价、滑点、税费与手数撮合）
                    for od in pending:
                        code = od["code"]
                        mkt = od["market"] or "HK"
                        if mkt == "HK":
                            if code not in day_df.index:
                                continue
                            open_px = float(day_df.at[code, "open"])
                            if not math.isfinite(open_px) or open_px <= 0:
                                continue
                            if od["side"] == "SELL":
                                p = pos_rows.get(code)
                                qty = min(int(od["qty"]), int(p["qty"])) if p else 0
                                if qty <= 0:
                                    conn.execute("UPDATE hk_paper_order SET status='CANCELLED' WHERE order_id=?", (od["order_id"],))
                                    continue
                                fill_hkd = open_px * (1.0 - HK_SLIPPAGE_RATE)
                                gross_hkd = fill_hkd * qty
                                fee_cny = _hk_fee_cny(gross_hkd, sell_fx)
                                net_cny = round(gross_hkd * sell_fx - fee_cny, 2)
                                cash_cny = round(cash_cny + net_cny, 2)
                                p["qty"] -= qty
                                if p["qty"] <= 0:
                                    conn.execute("DELETE FROM hk_paper_position WHERE account_id=? AND code=?", (aid, code))
                                    pos_rows.pop(code, None)
                                else:
                                    conn.execute("UPDATE hk_paper_position SET qty=? WHERE account_id=? AND code=?", (p["qty"], aid, code))
                                conn.execute(
                                    """INSERT INTO hk_paper_fill (order_id, account_id, trading_date, code, name, side, qty, price_hkd, fx_rate, amount_cny, fee_cny, created_at, market)
                                       VALUES (?, ?, ?, ?, ?, 'SELL', ?, ?, ?, ?, ?, ?, 'HK')""",
                                    (od["order_id"], aid, d_str, code, od["name"], qty, fill_hkd, sell_fx, round(gross_hkd * sell_fx, 2), fee_cny, now_iso),
                                )
                                conn.execute("UPDATE hk_paper_order SET status='FILLED' WHERE order_id=?", (od["order_id"],))
                            else:
                                lot_sz = int(od["lot_size"])
                                fill_hkd = open_px * (1.0 + HK_SLIPPAGE_RATE)
                                max_lots = int(od["qty"]) // lot_sz
                                qty = 0
                                while max_lots > 0:
                                    q_try = max_lots * lot_sz
                                    gross_hkd = fill_hkd * q_try
                                    fee_cny = _hk_fee_cny(gross_hkd, buy_fx)
                                    total_cny = round(gross_hkd * buy_fx + fee_cny, 2)
                                    if total_cny <= cash_cny + 1e-6:
                                        qty = q_try
                                        break
                                    max_lots -= 1
                                if qty <= 0:
                                    conn.execute("UPDATE hk_paper_order SET status='CANCELLED' WHERE order_id=?", (od["order_id"],))
                                    continue
                                gross_hkd = fill_hkd * qty
                                fee_cny = _hk_fee_cny(gross_hkd, buy_fx)
                                total_cny = round(gross_hkd * buy_fx + fee_cny, 2)
                                cash_cny = round(cash_cny - total_cny, 2)
                                tax_r = float(meta.at[code, "div_tax_rate"]) if (code in meta.index and pd.notna(meta.at[code, "div_tax_rate"])) else 0.20
                                prev = pos_rows.get(code)
                                if prev:
                                    new_qty = prev["qty"] + qty
                                    new_cost = (prev["qty"] * prev["avg_cost_cny"] + total_cny) / new_qty
                                    prev["qty"], prev["avg_cost_cny"] = new_qty, new_cost
                                    conn.execute("UPDATE hk_paper_position SET qty=?, avg_cost_cny=? WHERE account_id=? AND code=?", (new_qty, new_cost, aid, code))
                                else:
                                    pos_rows[code] = {"account_id": aid, "code": code, "name": od["name"], "qty": qty, "lot_size": lot_sz, "avg_cost_cny": total_cny / qty, "div_tax_rate": tax_r, "market": "HK"}
                                    conn.execute(
                                        """INSERT INTO hk_paper_position (account_id, code, name, qty, lot_size, avg_cost_cny, div_tax_rate, market)
                                           VALUES (?, ?, ?, ?, ?, ?, ?, 'HK')""",
                                        (aid, code, od["name"], qty, lot_sz, total_cny / qty, tax_r),
                                    )
                                conn.execute(
                                    """INSERT INTO hk_paper_fill (order_id, account_id, trading_date, code, name, side, qty, price_hkd, fx_rate, amount_cny, fee_cny, created_at, market)
                                       VALUES (?, ?, ?, ?, ?, 'BUY', ?, ?, ?, ?, ?, ?, 'HK')""",
                                    (od["order_id"], aid, d_str, code, od["name"], qty, fill_hkd, buy_fx, round(gross_hkd * buy_fx, 2), fee_cny, now_iso),
                                )
                                conn.execute("UPDATE hk_paper_order SET status='FILLED' WHERE order_id=?", (od["order_id"],))
                        else:
                            bar = cn_bars.get(code) or {}
                            open_cny = bar.get("open")
                            if open_cny is None or not math.isfinite(float(open_cny)) or float(open_cny) <= 0:
                                continue
                            open_cny = float(open_cny)
                            slip = _cn_slippage(mkt)
                            if od["side"] == "SELL":
                                p = pos_rows.get(code)
                                qty = min(int(od["qty"]), int(p["qty"])) if p else 0
                                if qty <= 0:
                                    conn.execute("UPDATE hk_paper_order SET status='CANCELLED' WHERE order_id=?", (od["order_id"],))
                                    continue
                                fill_cny = open_cny * (1.0 - slip)
                                gross_cny = fill_cny * qty
                                fee_cny = _cn_fee_cny(gross_cny, mkt, "SELL")
                                net_cny = round(gross_cny - fee_cny, 2)
                                cash_cny = round(cash_cny + net_cny, 2)
                                p["qty"] -= qty
                                if p["qty"] <= 0:
                                    conn.execute("DELETE FROM hk_paper_position WHERE account_id=? AND code=?", (aid, code))
                                    pos_rows.pop(code, None)
                                else:
                                    conn.execute("UPDATE hk_paper_position SET qty=? WHERE account_id=? AND code=?", (p["qty"], aid, code))
                                conn.execute(
                                    """INSERT INTO hk_paper_fill (order_id, account_id, trading_date, code, name, side, qty, price_hkd, fx_rate, amount_cny, fee_cny, created_at, market)
                                       VALUES (?, ?, ?, ?, ?, 'SELL', ?, ?, 1.0, ?, ?, ?, ?)""",
                                    (od["order_id"], aid, d_str, code, od["name"], qty, fill_cny, round(gross_cny, 2), fee_cny, now_iso, mkt),
                                )
                                conn.execute("UPDATE hk_paper_order SET status='FILLED' WHERE order_id=?", (od["order_id"],))
                            else:
                                lot_sz = int(od["lot_size"])
                                fill_cny = open_cny * (1.0 + slip)
                                max_lots = int(od["qty"]) // lot_sz
                                qty = 0
                                while max_lots > 0:
                                    q_try = max_lots * lot_sz
                                    gross_cny = fill_cny * q_try
                                    fee_cny = _cn_fee_cny(gross_cny, mkt, "BUY")
                                    total_cny = round(gross_cny + fee_cny, 2)
                                    if total_cny <= cash_cny + 1e-6:
                                        qty = q_try
                                        break
                                    max_lots -= 1
                                if qty <= 0:
                                    conn.execute("UPDATE hk_paper_order SET status='CANCELLED' WHERE order_id=?", (od["order_id"],))
                                    continue
                                gross_cny = fill_cny * qty
                                fee_cny = _cn_fee_cny(gross_cny, mkt, "BUY")
                                total_cny = round(gross_cny + fee_cny, 2)
                                cash_cny = round(cash_cny - total_cny, 2)
                                prev = pos_rows.get(code)
                                if prev:
                                    new_qty = prev["qty"] + qty
                                    new_cost = (prev["qty"] * prev["avg_cost_cny"] + total_cny) / new_qty
                                    prev["qty"], prev["avg_cost_cny"] = new_qty, new_cost
                                    conn.execute("UPDATE hk_paper_position SET qty=?, avg_cost_cny=? WHERE account_id=? AND code=?", (new_qty, new_cost, aid, code))
                                else:
                                    pos_rows[code] = {"account_id": aid, "code": code, "name": od["name"], "qty": qty, "lot_size": lot_sz, "avg_cost_cny": total_cny / qty, "div_tax_rate": 0.0, "market": mkt}
                                    conn.execute(
                                        """INSERT INTO hk_paper_position (account_id, code, name, qty, lot_size, avg_cost_cny, div_tax_rate, market)
                                           VALUES (?, ?, ?, ?, ?, ?, 0.0, ?)""",
                                        (aid, code, od["name"], qty, lot_sz, total_cny / qty, mkt),
                                    )
                                conn.execute(
                                    """INSERT INTO hk_paper_fill (order_id, account_id, trading_date, code, name, side, qty, price_hkd, fx_rate, amount_cny, fee_cny, created_at, market)
                                       VALUES (?, ?, ?, ?, ?, 'BUY', ?, ?, 1.0, ?, ?, ?, ?)""",
                                    (od["order_id"], aid, d_str, code, od["name"], qty, fill_cny, round(gross_cny, 2), fee_cny, now_iso, mkt),
                                )
                                conn.execute("UPDATE hk_paper_order SET status='FILLED' WHERE order_id=?", (od["order_id"],))

                    # 3. 收盘统一折算人民币估值并写净值
                    mv_cny = 0.0
                    for code, p in pos_rows.items():
                        mkt = p.get("market") or "HK"
                        if mkt == "HK":
                            close_hkd = float(day_df.at[code, "close"]) if code in day_df.index else (p["avg_cost_cny"] / mid_fx)
                            mv_cny += p["qty"] * close_hkd * mid_fx
                        else:
                            bar = cn_bars.get(code) or {}
                            px = bar.get("close") or bar.get("prev_close") or p["avg_cost_cny"]
                            mv_cny += p["qty"] * float(px)
                    mv_cny = round(mv_cny, 2)
                    nav_cny = round(cash_cny + mv_cny, 2)
                    unit_nav = nav_cny / float(acct["opening_cash"])
                    conn.execute("UPDATE hk_paper_account SET cash_cny=?, current_day=? WHERE account_id=?", (cash_cny, d_str, aid))
                    conn.execute(
                        """INSERT OR REPLACE INTO hk_paper_nav
                           (account_id, trading_date, nav_cny, cash_cny, market_value_cny, unit_nav, fx_mid, dividend_net_cny)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (aid, d_str, nav_cny, cash_cny, mv_cny, unit_nav, mid_fx, div_net_cny),
                    )

                    # 4. A+H 混合账户月度新目标触发差额换仓委托
                    if is_hybrid:
                        last_rebal = conn.execute("SELECT last_rebal_day FROM hk_paper_account WHERE account_id=?", (aid,)).fetchone()[0] or ""
                        pend_now = conn.execute("SELECT COUNT(*) FROM hk_paper_order WHERE account_id=? AND status='PENDING'", (aid,)).fetchone()[0]
                        if pend_now == 0:
                            plan_orders, plan_date, missing_codes = _target_ah30_orders(
                                nav_cny, d, raw, fx, meta,
                                plan_provider=plan_provider,
                                cn_bars_provider=cn_bars_provider,
                                held_codes=set(pos_rows.keys()),
                            )
                            if plan_date and plan_date > last_rebal and plan_orders:
                                exec_next = next_trading_day("SSE", d).isoformat()
                                tgt_map = {o["code"]: o for o in plan_orders}
                                for code, p in list(pos_rows.items()):
                                    # 缺价或溢价暂未就绪的目标标的严禁误判清仓（修 N18）
                                    if code in missing_codes:
                                        continue
                                    tgt_qty = tgt_map[code]["qty"] if code in tgt_map else 0
                                    if p["qty"] > tgt_qty:
                                        sell_qty = p["qty"] - tgt_qty
                                        oid = f"{aid}:{d_str}:SELL:{code}"
                                        conn.execute(
                                            """INSERT OR IGNORE INTO hk_paper_order
                                               (order_id, account_id, signal_day, exec_day, code, name, side, qty, lot_size, status, reason, created_at, market)
                                               VALUES (?, ?, ?, ?, ?, ?, 'SELL', ?, ?, 'PENDING', ?, ?, ?)""",
                                            (oid, aid, d_str, exec_next, code, p["name"], sell_qty, p["lot_size"],
                                             f"月度AH换仓卖出（目标期 {plan_date}）", now_iso, p.get("market") or "HK"),
                                        )
                                for code, od in tgt_map.items():
                                    cur_qty = pos_rows[code]["qty"] if code in pos_rows else 0
                                    diff = od["qty"] - cur_qty
                                    if diff >= od["lot_size"]:
                                        buy_qty = (diff // od["lot_size"]) * od["lot_size"]
                                        oid = f"{aid}:{d_str}:BUY:{code}"
                                        conn.execute(
                                            """INSERT OR IGNORE INTO hk_paper_order
                                               (order_id, account_id, signal_day, exec_day, code, name, side, qty, lot_size, status, reason, created_at, market)
                                               VALUES (?, ?, ?, ?, ?, ?, 'BUY', ?, ?, 'PENDING', ?, ?, ?)""",
                                            (oid, aid, d_str, exec_next, code, od["name"], buy_qty, od["lot_size"],
                                             od["reason"], now_iso, od["market"]),
                                        )
                                if not missing_codes:
                                    conn.execute("UPDATE hk_paper_account SET last_rebal_day=? WHERE account_id=?", (plan_date, aid))
                    stepped.append(d_str)
            results.append({"account_id": aid, "status": "OK", "stepped_days": stepped})
    return results


def list_hk_portfolios(db_path: Path | str | None = None) -> list[dict]:
    with closing(_connect(db_path)) as conn:
        init_hk_schema(conn)
        rows = conn.execute("SELECT * FROM hk_paper_account ORDER BY account_id").fetchall()
        out = []
        for r in rows:
            aid = r["account_id"]
            navs = conn.execute("SELECT * FROM hk_paper_nav WHERE account_id=? ORDER BY trading_date", (aid,)).fetchall()
            latest = dict(navs[-1]) if navs else None
            pos_cnt = conn.execute("SELECT COUNT(*) FROM hk_paper_position WHERE account_id=? AND qty>0", (aid,)).fetchone()[0]
            hk_pos_cnt = conn.execute("SELECT COUNT(*) FROM hk_paper_position WHERE account_id=? AND qty>0 AND market='HK'", (aid,)).fetchone()[0]
            pend_cnt = conn.execute("SELECT COUNT(*) FROM hk_paper_order WHERE account_id=? AND status='PENDING'", (aid,)).fetchone()[0]
            unit_nav = float(latest["unit_nav"]) if latest else 1.0
            peak = 0.0
            max_dd = 0.0
            for nr in navs:
                u = float(nr["unit_nav"])
                if u > peak:
                    peak = u
                if peak > 0:
                    dd = u / peak - 1.0
                    if dd < max_dd:
                        max_dd = dd
            nav_val = float(latest["nav_cny"]) if latest else float(r["opening_cash"])
            mv_val = float(latest["market_value_cny"]) if latest else 0.0
            is_hybrid = r["strategy_ref"] == HYBRID_AH30_ACCOUNT["strategy_ref"]
            rebal_label = (
                "A+H混合原生账本 · 月频调仓（A股/ETF人民币 + 换持H股港股通实扣税费与真实每手）"
                if is_hybrid
                else "港股通原生账本 · 季频调仓（实扣双边0.1%印花税+20%/28%红利税+真实每手）"
            )
            out.append({
                "account_id": aid,
                "name": r["name"],
                "category": r["category"],
                "strategy_ref": r["strategy_ref"],
                "opening_cash": float(r["opening_cash"]),
                "nav": nav_val,
                "cash": float(r["cash_cny"]),
                "unit_nav": unit_nav,
                "return_pct": (unit_nav - 1.0) * 100.0,
                "max_drawdown": max_dd if len(navs) >= 2 else None,
                "position_ratio": (mv_val / nav_val) if nav_val > 0 else 0.0,
                "start_day": r["start_day"],
                "current_day": r["current_day"],
                "status": r["status"],
                "positions_count": int(pos_cnt),
                "hk_positions_count": int(hk_pos_cnt),
                "pending_count": int(pend_cnt),
                "rebal_label": rebal_label,
            })
        return out
