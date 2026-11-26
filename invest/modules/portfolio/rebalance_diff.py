"""实盘差额调仓指令单引擎：双源持仓读取、全策略目标穿透、A 股整手与费用精确差额、定投不卖模式与资金守恒核对。"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import re
import sqlite3
import threading
from pathlib import Path
from typing import Callable

import duckdb
import pandas as pd

from invest.app.kit import cached
from invest.modules.allocation import engine as alloc_engine
from invest.modules.screening import alpha_rules
from invest.platform.calendar.trading_calendar import next_trading_day
from invest.platform.runtime import paths

_ALLOC_WARM_LOCK = threading.Lock()

BJ = timezone(timedelta(hours=8))

# A 股真实交易费率（与全站模拟撮合口径完全一致）
STOCK_BUY_COMMISSION_RATE = 0.0003   # 股票买入：0.03%（佣金 + 过户费）
STOCK_SELL_COMMISSION_RATE = 0.0003  # 股票卖出：0.03%（佣金 + 过户费）
STOCK_STAMP_DUTY_RATE = 0.0005       # 股票卖出：0.05%（印花税，仅卖出收取）
STOCK_SELL_TOTAL_RATE = 0.0008       # 股票卖出合计：0.08%
ETF_FEE_RATE = 0.0002                # 场内 ETF 买卖双向：0.02%（免印花税）

FIVE_CORE_RULE_IDS = (
    "lowvol_cash_large@1",
    "lowturn_fcf_dividend@1",
    "dividend_lowvol_hold@1",
    "gross_quality_accrual@1",
    "fscore_deep_value@1",
)

ALPHA_RULE_ORDER = (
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

DEFAULT_STRATEGY = "alloc:core_band_rebal"
DEFAULT_MANUAL_HOLDINGS = "518880 10000\n600036 2000"
DEFAULT_MANUAL_CASH = 100_000.0
DEFAULT_MIN_TRADE_PCT = 0.005  # 0.5% 权重偏差以内保留不动，避免折腾小零头

BOARD_LABELS = {
    "MAIN": "主板",
    "CHINEXT": "创业板",
    "STAR": "科创板",
    "BSE": "北交所",
    "ETF": "场内ETF",
}

CLASS_LABELS = {
    "STOCK": "A股个股",
    "GOLD": "黄金ETF",
    "US_EQ": "美股ETF",
    "BOND": "国债/债券ETF",
    "OTHER_ETF": "其他场内ETF",
    "CASH": "可用现金",
}

_SEC_BY_CODE_CACHE: dict[str, dict] | None = None
_SEC_BY_SID_CACHE: dict[str, dict] | None = None
_SEC_BY_NAME_CACHE: dict[str, dict] | None = None


@dataclass(frozen=True)
class FeeDetail:
    commission: float
    stamp_duty: float
    total: float


def is_star_stock(code: str, instrument_type: str) -> bool:
    """科创板个股（688 开头）判定：单笔买入须 ≥ 200 股，超出按 1 股递增。"""
    return instrument_type == "STOCK" and str(code).startswith("688")


def asset_class_of(code: str, instrument_type: str) -> str:
    if instrument_type == "STOCK":
        return "STOCK"
    if code == "518880":
        return "GOLD"
    if code in ("513100", "513500"):
        return "US_EQ"
    if code in ("511010", "511260", "511220"):
        return "BOND"
    return "OTHER_ETF"


def calc_fee_detail(instrument_type: str, side: str, amount: float) -> FeeDetail:
    """精确计算交易费用明细：股票买 0.03%、卖 0.08%（含 0.05% 印花税）；ETF 买卖各 0.02% 免印花税。"""
    if amount <= 0:
        return FeeDetail(0.0, 0.0, 0.0)
    if instrument_type == "ETF":
        total = round(amount * ETF_FEE_RATE, 2)
        return FeeDetail(commission=total, stamp_duty=0.0, total=total)
    if side == "BUY":
        total = round(amount * STOCK_BUY_COMMISSION_RATE, 2)
        return FeeDetail(commission=total, stamp_duty=0.0, total=total)
    total = round(amount * STOCK_SELL_TOTAL_RATE, 2)
    stamp = round(amount * STOCK_STAMP_DUTY_RATE, 2)
    commission = round(max(0.0, total - stamp), 2)
    return FeeDetail(commission=commission, stamp_duty=stamp, total=total)


def calc_target_qty(code: str, instrument_type: str, price: float, target_amount: float) -> int:
    """按 A 股整手规则计算目标持仓股数。"""
    if price <= 0 or target_amount <= 0:
        return 0
    if is_star_stock(code, instrument_type):
        raw = int(target_amount // price)
        return raw if raw >= 200 else 0
    return int((target_amount / price) // 100) * 100


def calc_sell_qty(code: str, instrument_type: str, held_qty: int, target_qty: int) -> int:
    """计算合法卖出股数：清仓允许全卖（含零股）；部分减持遵守整手与科创板 200 股规则。"""
    if held_qty <= 0 or held_qty <= target_qty:
        return 0
    if target_qty <= 0:
        return held_qty
    diff = held_qty - target_qty
    if is_star_stock(code, instrument_type):
        if diff < 200:
            return 0
        rem = held_qty - diff
        if rem < 200:
            if target_qty < 100:
                return held_qty
            return held_qty - 200 if (held_qty - 200) >= 200 else 0
        return diff
    sell = (diff // 100) * 100
    if sell <= 0:
        return 0
    return held_qty if sell >= held_qty else sell


def calc_buy_qty_for_cash(
    code: str,
    instrument_type: str,
    price: float,
    desired_qty: int,
    available_cash: float,
) -> int:
    """在可用现金约束下求最大可买合法整手股数，严格保证 buy_amount + buy_fee <= available_cash。"""
    if price <= 0 or desired_qty <= 0 or available_cash <= 0:
        return 0
    star = is_star_stock(code, instrument_type)
    unit = 1 if star else 100
    min_lot = 200 if star else 100
    if desired_qty < min_lot:
        return 0

    rate = ETF_FEE_RATE if instrument_type == "ETF" else STOCK_BUY_COMMISSION_RATE
    max_by_cash = int(available_cash // (price * (1.0 + rate)))
    qty = min(desired_qty, (max_by_cash // unit) * unit)

    # 先向上试探 1 步（防止浮点除误差漏掉恰好够买的 1 手）
    while qty + unit <= desired_qty:
        nxt = qty + unit
        amt = round(nxt * price, 2)
        cost = round(amt + calc_fee_detail(instrument_type, "BUY", amt).total, 2)
        if cost <= available_cash + 1e-9:
            qty = nxt
        else:
            break

    # 再向下严格扣减到不超支（精确到分）
    while qty >= min_lot:
        amt = round(qty * price, 2)
        cost = round(amt + calc_fee_detail(instrument_type, "BUY", amt).total, 2)
        if cost <= available_cash + 1e-9:
            return qty
        qty -= unit
    return 0


def _load_security_maps() -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    """从标准证券主表构建按代码、security_id、名称索引的只读映射。"""
    global _SEC_BY_CODE_CACHE, _SEC_BY_SID_CACHE, _SEC_BY_NAME_CACHE
    if _SEC_BY_CODE_CACHE is not None and _SEC_BY_SID_CACHE is not None and _SEC_BY_NAME_CACHE is not None:
        return _SEC_BY_CODE_CACHE, _SEC_BY_SID_CACHE, _SEC_BY_NAME_CACHE

    sec = pd.read_parquet(paths.STD_ROOT / "securities" / "securities.parquet")
    cur = sec[sec["valid_to"].isna()].sort_values("valid_from").drop_duplicates("security_id", keep="last")
    cur = cur[cur["instrument_type"].isin(["STOCK", "ETF"])]

    by_code: dict[str, dict] = {}
    by_sid: dict[str, dict] = {}
    by_name: dict[str, dict] = {}
    for row in cur.itertuples(index=False):
        code = str(row.code).strip()
        name = str(row.name).strip()
        inst = str(row.instrument_type).strip()
        board = "ETF" if inst == "ETF" else str(row.board or "MAIN").strip()
        info = {
            "security_id": str(row.security_id),
            "code": code,
            "name": name,
            "instrument_type": inst,
            "board": board,
            "board_label": BOARD_LABELS.get(board, board),
        }
        by_code[code] = info
        by_sid[info["security_id"]] = info
        by_name[name] = info

    _SEC_BY_CODE_CACHE = by_code
    _SEC_BY_SID_CACHE = by_sid
    _SEC_BY_NAME_CACHE = by_name
    return by_code, by_sid, by_name


def fetch_latest_prices(codes: list[str] | set[str]) -> tuple[dict[str, float], str]:
    """批量从本地标准日线（近 2 年分区）读取证券最新收盘价及行情日期（带 60 秒内存缓存）。"""
    code_list = sorted({str(c).strip() for c in codes if c})
    if not code_list:
        return {}, ""

    def _query() -> tuple[dict[str, float], str]:
        by_code, _, _ = _load_security_maps()
        sid_to_code = {by_code[c]["security_id"]: c for c in code_list if c in by_code}
        if not sid_to_code:
            return {}, ""

        files = sorted(str(p) for p in (paths.STD_ROOT / "daily_bars").glob("year=*/*.parquet"))[-2:]
        if not files:
            return {}, ""

        with closing(duckdb.connect(config={"threads": 4})) as db:
            df = db.execute(
                """SELECT security_id, trading_date, close
                   FROM read_parquet(?)
                   WHERE security_id IN (SELECT UNNEST(?))
                     AND close IS NOT NULL AND close > 0
                   QUALIFY row_number() OVER (PARTITION BY security_id ORDER BY trading_date DESC) = 1""",
                [files, list(sid_to_code.keys())],
            ).df()

        prices: dict[str, float] = {}
        latest_day = ""
        for row in df.itertuples(index=False):
            code = sid_to_code[str(row.security_id)]
            prices[code] = float(row.close)
            day_str = str(pd.Timestamp(row.trading_date).date())
            if day_str > latest_day:
                latest_day = day_str
        return prices, latest_day

    prices, latest_day = cached(("rb-latest-px", tuple(code_list)), 60, _query)
    return dict(prices), latest_day


def warmup_default_cache() -> None:
    """预热证券主表、默认主锚（core_band_rebal）与示例持仓价格缓存，避免首次打开页面冷启动卡顿。"""
    with _ALLOC_WARM_LOCK:
        _load_security_maps()
        alloc_engine.compute_live_allocation("core_band_rebal", capital=1_000_000.0)
        fetch_latest_prices(["518880", "600036"])


def list_strategy_catalog() -> dict:
    """返回全部 19 套可选目标策略目录（9 套跨资产 + 1 套五项等权纯股 + 9 条实证单规则）。"""
    alloc_items = []
    for sid, meta in alloc_engine.SCHEMES.items():
        alloc_items.append({
            "key": f"alloc:{sid}",
            "kind": "alloc",
            "ref": sid,
            "name": meta["short"],
            "full_name": meta["name"],
            "category": meta["category"],
            "style": meta["style"],
            "forward_expect": meta["forward_expect"],
        })

    five_core_item = {
        "key": "five_core:equal",
        "kind": "five_core",
        "ref": "equal",
        "name": "五项基本面等权纯股组合",
        "full_name": "五项基本面等权纯股组合（100% 股票 · 五条实证规则各 20% 合并去重）",
        "category": "纯股合成",
        "style": "五规则等权 · 全股进攻底座",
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
            "forward_expect": r["risk"],
        })

    by_key = {item["key"]: item for item in [*alloc_items, five_core_item, *rule_items]}
    return {
        "alloc_items": alloc_items,
        "five_core_item": five_core_item,
        "rule_items": rule_items,
        "by_key": by_key,
    }


def list_account_sources(db_path: Path | str | None = None) -> dict:
    """读取 `业务.sqlite` 中全部真实账户与模拟账户清单，供页面双源切换。"""
    db_file = Path(paths.BUSINESS_DB if db_path is None else db_path)
    real_accounts: list[dict] = []
    sim_accounts: list[dict] = []

    if not db_file.exists():
        return {"real_accounts": real_accounts, "sim_accounts": sim_accounts}

    with closing(sqlite3.connect(db_file)) as conn:
        conn.row_factory = sqlite3.Row
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

        if "ledger_account" in tables:
            lot_counts: dict[str, int] = {}
            if "ledger_position_lot" in tables:
                for row in conn.execute(
                    """SELECT account_id, COUNT(DISTINCT security_id) AS cnt
                       FROM ledger_position_lot WHERE qty_remaining > 0 GROUP BY account_id"""
                ).fetchall():
                    lot_counts[str(row["account_id"])] = int(row["cnt"])

            strat_names: dict[str, str] = {}
            if "strategy_account" in tables:
                for row in conn.execute("SELECT account_id, name FROM strategy_account").fetchall():
                    strat_names[str(row["account_id"])] = str(row["name"])

            for row in conn.execute(
                "SELECT account_id, account_type, cash, as_of FROM ledger_account ORDER BY account_id"
            ).fetchall():
                aid = str(row["account_id"])
                if "虚构" in aid or "示例" in aid:
                    continue
                kind = str(row["account_type"])
                cash_val = float(row["cash"])
                pos_cnt = lot_counts.get(aid, 0)
                if kind == "REAL" and not aid.startswith("SIM:"):
                    real_accounts.append({
                        "source_id": f"ledger:{aid}",
                        "account_id": aid,
                        "label": f"{aid}（持仓 {pos_cnt} 只 · 现金 {cash_val:,.0f} 元）",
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

            for row in conn.execute(
                """SELECT account_id, name, category, cash, current_day, start_day
                   FROM port_paper_account ORDER BY rowid"""
            ).fetchall():
                aid = str(row["account_id"])
                pos_cnt = pos_counts.get(aid, 0)
                cash_val = float(row["cash"])
                sim_accounts.append({
                    "source_id": f"port:{aid}",
                    "account_id": aid,
                    "group": f"组合模拟盘 · {row['category']}",
                    "label": f"{row['name']}（持仓 {pos_cnt} 只 · 现金 {cash_val:,.0f} 元）",
                    "cash": cash_val,
                    "position_count": pos_cnt,
                    "as_of": str(row["current_day"] or row["start_day"] or ""),
                })

    return {
        "real_accounts": real_accounts,
        "sim_accounts": sim_accounts,
    }


def load_account_holdings(
    source_mode: str,
    source_id: str = "",
    db_path: Path | str | None = None,
) -> dict:
    """从 `业务.sqlite` 读取真实账户（支持合并全部真实账户）或指定模拟账户的持仓与可用现金。"""
    db_file = Path(paths.BUSINESS_DB if db_path is None else db_path)
    _, by_sid, _ = _load_security_maps()
    by_code, _, _ = _load_security_maps()

    holdings: dict[str, int] = {}
    cash = 0.0
    label = ""
    warnings: list[str] = []

    if not db_file.exists():
        return {"holdings": {}, "cash": 0.0, "label": "业务库尚未创建", "warnings": ["未找到业务数据库"]}

    with closing(sqlite3.connect(db_file)) as conn:
        conn.row_factory = sqlite3.Row
        if source_mode == "real":
            if source_id and source_id != "ALL":
                aid = source_id.removeprefix("ledger:")
                target_aids = [aid]
                label = f"真实账户 · {aid}"
            else:
                rows = conn.execute(
                    """SELECT account_id FROM ledger_account
                       WHERE account_type = 'REAL' AND account_id NOT LIKE 'SIM:%'
                       ORDER BY account_id"""
                ).fetchall()
                target_aids = [
                    str(r["account_id"]) for r in rows
                    if "虚构" not in str(r["account_id"]) and "示例" not in str(r["account_id"])
                ]
                label = f"全部真实账户合并（共 {len(target_aids)} 个）"

            if not target_aids:
                warnings.append("业务库中尚未导入真实账户，请先导入持仓或改用手工快录/模拟账户演练。")
            else:
                ph = ",".join("?" for _ in target_aids)
                for row in conn.execute(
                    f"SELECT cash FROM ledger_account WHERE account_id IN ({ph})",
                    target_aids,
                ).fetchall():
                    cash += float(row["cash"])
                for row in conn.execute(
                    f"""SELECT security_id, SUM(qty_remaining) AS qty
                        FROM ledger_position_lot
                        WHERE account_id IN ({ph}) AND qty_remaining > 0
                        GROUP BY security_id""",
                    target_aids,
                ).fetchall():
                    info = by_sid.get(str(row["security_id"]))
                    if info is None:
                        warnings.append(f"持仓证券 {row['security_id']} 未在标准证券主表中匹配到当前代码，已跳过。")
                        continue
                    holdings[info["code"]] = holdings.get(info["code"], 0) + int(row["qty"])

        elif source_mode == "sim":
            if source_id.startswith("port:"):
                aid = source_id.removeprefix("port:")
                acct = conn.execute(
                    "SELECT name, cash FROM port_paper_account WHERE account_id = ?",
                    (aid,),
                ).fetchone()
                if acct is None:
                    raise ValueError(f"未找到组合模拟账户: {aid}")
                cash = float(acct["cash"])
                label = f"组合模拟盘 · {acct['name']}"
                for row in conn.execute(
                    "SELECT code, qty FROM port_paper_position WHERE account_id = ? AND qty > 0",
                    (aid,),
                ).fetchall():
                    code = str(row["code"]).strip()
                    holdings[code] = holdings.get(code, 0) + int(row["qty"])
            else:
                aid = source_id.removeprefix("ledger:")
                acct = conn.execute(
                    "SELECT account_id, cash FROM ledger_account WHERE account_id = ?",
                    (aid,),
                ).fetchone()
                if acct is None:
                    raise ValueError(f"未找到模拟账户: {aid}")
                cash = float(acct["cash"])
                srow = conn.execute(
                    "SELECT name FROM strategy_account WHERE account_id = ?",
                    (aid,),
                ).fetchone()
                disp = str(srow["name"]) if srow else aid
                label = f"模拟账户演练 · {disp}"
                for row in conn.execute(
                    """SELECT security_id, SUM(qty_remaining) AS qty
                       FROM ledger_position_lot
                       WHERE account_id = ? AND qty_remaining > 0
                       GROUP BY security_id""",
                    (aid,),
                ).fetchall():
                    info = by_sid.get(str(row["security_id"]))
                    if info is None:
                        continue
                    code = info["code"]
                    if code in by_code:
                        holdings[code] = holdings.get(code, 0) + int(row["qty"])
        else:
            raise ValueError(f"不支持的账户来源模式: {source_mode}")

    return {
        "holdings": holdings,
        "cash": round(cash, 2),
        "label": label,
        "warnings": warnings,
    }


def parse_manual_holdings(text: str) -> tuple[dict[str, int], list[str]]:
    """解析用户快速粘贴的持仓文本，支持“代码 股数”“sh600036, 2000”“518880 黄金ETF 10000”“招商银行 2000”。"""
    by_code, _, by_name = _load_security_maps()
    holdings: dict[str, int] = {}
    warnings: list[str] = []

    for line_no, raw_line in enumerate((text or "").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        parts = [p for p in re.split(r"[\s,，;；\t]+", line) if p]
        if len(parts) < 2:
            warnings.append(f"第 {line_no} 行格式不完整（需要“代码 股数”）：{line}")
            continue

        # 最后一列（或首个纯整数列）为股数，首列为代码或名称
        qty_token = parts[-1].replace("股", "").replace("份", "")
        if not re.fullmatch(r"\d+", qty_token):
            warnings.append(f"第 {line_no} 行股数须为正整数：{line}")
            continue
        qty = int(qty_token)
        if qty <= 0:
            continue

        raw_key = parts[0].strip()
        clean_code = re.sub(r"^(sh|sz|bj|SH|SZ|BJ)\.?|\.?(SH|SZ|BJ)$", "", raw_key)
        info = by_code.get(clean_code) or by_name.get(raw_key)
        if info is None and len(parts) >= 3:
            info = by_name.get(parts[1].strip())
        if info is None:
            warnings.append(f"第 {line_no} 行未在本地证券库找到“{raw_key}”，已忽略。")
            continue
        holdings[info["code"]] = holdings.get(info["code"], 0) + qty

    return holdings, warnings


def build_target_weights(
    strategy_key: str,
    capital: float,
    held_codes: set[str] | None = None,
) -> dict:
    """只读调用现有跨资产配置与实证选股引擎，输出标准化目标权重字典与标的参考价。"""
    catalog = list_strategy_catalog()
    if strategy_key not in catalog["by_key"]:
        strategy_key = DEFAULT_STRATEGY
    meta = catalog["by_key"][strategy_key]
    kind, ref = meta["kind"], meta["ref"]
    held_set = set(held_codes or ())

    targets: dict[str, dict] = {}
    as_of = ""
    strategy_note = ""
    is_band_scheme = False
    band_pct = None

    if kind == "alloc":
        with _ALLOC_WARM_LOCK:
            data = alloc_engine.compute_live_allocation(ref, capital=max(capital, 10_000.0))
        as_of = str(data.get("as_of") or "")
        stock_as_of = str(data["execution_summary"].get("stock_as_of") or "")
        if stock_as_of > as_of:
            as_of = stock_as_of
        if ref == "core_band_rebal":
            is_band_scheme = True
            band_pct = 0.05
            strategy_note = "主锚方案自带 ±5% 大类偏离带纪律：上方同时给出大类偏离检查与精确整手指令。"
        elif ref == "dual_core_nn_balanced":
            strategy_note = "影子盘观察方案（含三小神经网络 22.5%），实盘请优先使用核卫固定权重+5%偏离带。"
        else:
            strategy_note = data["scheme"]["style"]

        for r in data["etf_rows"]:
            code = str(r["code"])
            targets[code] = {
                "code": code,
                "name": str(r["name"]).strip(),
                "instrument_type": "ETF",
                "board": "ETF",
                "board_label": "场内ETF",
                "weight": float(r["weight"]),
                "close": float(r["close"]),
                "source": r["role"],
            }
        for p in data["stock_picks"]:
            code = str(p["code"])
            by_code, _, _ = _load_security_maps()
            sec_info = by_code.get(code)
            board = sec_info["board"] if sec_info else ("STAR" if code.startswith("688") else "MAIN")
            targets[code] = {
                "code": code,
                "name": str(p["name"]).strip(),
                "instrument_type": "STOCK",
                "board": board,
                "board_label": BOARD_LABELS.get(board, board),
                "weight": float(p["total_weight"]),
                "close": float(p["close"]),
                "source": " + ".join(p["sources"]),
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
                    board = sec_info["board"] if sec_info else ("STAR" if code.startswith("688") else "MAIN")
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
            # 缓冲区保留机制：已持有且仍在 Top+缓冲区内的股票优先保留，减少无谓换手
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
                board = sec_info["board"] if sec_info else ("STAR" if code.startswith("688") else "MAIN")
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
    post_deposit_assets: float,
) -> tuple[dict[str, dict], list[dict]]:
    """资金规模较小时，将股票池中不足 1 手的零碎目标按权重优先浓缩至每只均可买满 1 手的前 N 只并重新归一，保持股票大类总权重不漂移。"""
    stock_codes = [
        c for c, t in target_items.items()
        if t["instrument_type"] == "STOCK" and float(t["weight"]) > 0 and prices.get(c, 0.0) > 0
    ]
    if len(stock_codes) < 2 or post_deposit_assets <= 0:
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
            if post_deposit_assets * eff_w < min_lot_cost(c):
                unaffordable.append(c)
        if not unaffordable:
            break
        # 优先剔除权重最低、未持有、单手门槛最高的标的，保留核心重叠高权重与已持有标的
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
            "min_lot_amount": round(min_need, 2),
            "reason": (
                f"小资金自动浓缩：原目标金额 {post_deposit_assets * float(t_v['weight']):,.0f} 元不足 1 手"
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


def compute_rebalance_plan(
    *,
    holdings: dict[str, int],
    current_cash: float,
    target_items: dict[str, dict],
    extra_cash: float = 0.0,
    incremental_only: bool = False,
    min_trade_pct: float = DEFAULT_MIN_TRADE_PCT,
    price_map: dict[str, float] | None = None,
    meta_map: dict[str, dict] | None = None,
    strategy_meta: dict | None = None,
    strategy_key: str = DEFAULT_STRATEGY,
    strategy_note: str = "",
    as_of: str = "",
    source_label: str = "",
    is_band_scheme: bool = False,
    band_pct: float | None = None,
    warnings: list[str] | None = None,
) -> dict:
    """核心纯数学差额调仓引擎（可完全脱离 DB 独立单测）：先卖后买 / 定投不卖、小资金浓缩、余款逐手补齐与严格资金守恒。"""
    warn_list = list(warnings or [])
    cur_cash = round(float(current_cash), 2)
    add_cash = round(max(0.0, float(extra_cash)), 2)
    min_pct = max(0.0, float(min_trade_pct))
    if cur_cash < 0:
        warn_list.append(
            f"当前账户现金余额为负（{cur_cash:,.2f} 元），将优先用新增转入或卖出回笼现金填补欠款，填平前不生成买单。"
        )

    # 汇总当前持仓基础信息与参考价
    clean_holdings = {str(c).strip(): int(q) for c, q in holdings.items() if int(q) > 0}
    all_codes = sorted(set(clean_holdings.keys()) | set(target_items.keys()))

    # 价格与元数据解析：优先使用传入 price_map / target_items，不足再查本地主数据与最新收盘价
    prices: dict[str, float] = {}
    for code, t in target_items.items():
        if t.get("close") and float(t["close"]) > 0:
            prices[code] = float(t["close"])
    if price_map:
        for code, px in price_map.items():
            if px and float(px) > 0:
                prices[code] = float(px)

    missing_px_codes = [c for c in clean_holdings if c not in prices]
    if missing_px_codes:
        fetched_px, fetched_day = fetch_latest_prices(missing_px_codes)
        prices.update(fetched_px)
        if fetched_day and fetched_day > as_of:
            as_of = fetched_day

    sec_by_code = meta_map if meta_map is not None else _load_security_maps()[0]

    def get_meta(code: str) -> dict:
        if code in target_items:
            t = target_items[code]
            inst = t["instrument_type"]
            board = t.get("board") or ("ETF" if inst == "ETF" else ("STAR" if code.startswith("688") else "MAIN"))
            return {
                "code": code,
                "name": t["name"],
                "instrument_type": inst,
                "board": board,
                "board_label": t.get("board_label") or BOARD_LABELS.get(board, board),
            }
        info = sec_by_code.get(code)
        if info:
            return info
        inst = "ETF" if code.startswith(("51", "15", "56", "58", "50")) else "STOCK"
        board = "ETF" if inst == "ETF" else ("STAR" if code.startswith("688") else "MAIN")
        return {
            "code": code,
            "name": code,
            "instrument_type": inst,
            "board": board,
            "board_label": BOARD_LABELS.get(board, board),
        }

    # 当前持仓市值计算
    held_values: dict[str, float] = {}
    for code, qty in clean_holdings.items():
        px = prices.get(code)
        if not px or px <= 0:
            warn_list.append(f"持仓 {code} 缺少最新收盘价，暂按 0 估值并跳过差额计算。")
            held_values[code] = 0.0
        else:
            held_values[code] = round(qty * px, 2)

    current_market_value = round(sum(held_values.values()), 2)
    current_total_assets = round(current_market_value + cur_cash, 2)
    post_deposit_assets = round(current_total_assets + add_cash, 2)

    # 下一个交易日（明日开盘执行参考日）
    ref_day = date.fromisoformat(as_of) if as_of else datetime.now(BJ).date()
    exec_day = next_trading_day("SSE", ref_day).isoformat()

    if post_deposit_assets <= 0:
        end_cash_zero = round(cur_cash + add_cash, 2)
        return {
            "as_of": as_of or ref_day.isoformat(),
            "exec_day": exec_day,
            "source_label": source_label,
            "strategy_key": strategy_key,
            "strategy_meta": strategy_meta or {},
            "strategy_note": strategy_note,
            "incremental_only": incremental_only,
            "min_trade_pct": min_pct,
            "warnings": [*warn_list, "当前净资产（持仓市值 + 现金 + 新增资金）不大于 0，无法生成买入调仓指令。"],
            "sell_orders": [],
            "buy_orders": [],
            "hold_items": [],
            "skipped_targets": [],
            "class_compare": [],
            "band_status": None,
            "summary": {
                "current_market_value": current_market_value,
                "current_cash": cur_cash,
                "current_total_assets": current_total_assets,
                "extra_cash": add_cash,
                "post_deposit_assets": post_deposit_assets,
                "sell_count": 0,
                "sell_gross": 0.0,
                "sell_fee": 0.0,
                "sell_commission": 0.0,
                "sell_stamp_duty": 0.0,
                "sell_net_proceeds": 0.0,
                "available_cash_for_buy": end_cash_zero,
                "buy_count": 0,
                "buy_gross": 0.0,
                "buy_fee": 0.0,
                "buy_total_cost": 0.0,
                "hold_count": 0,
                "hold_value": 0.0,
                "total_commission": 0.0,
                "total_stamp_duty": 0.0,
                "total_fees": 0.0,
                "ending_market_value": current_market_value,
                "ending_cash": end_cash_zero,
                "ending_total_assets": post_deposit_assets,
                "turnover_one_way": 0.0,
                "cash_conserved": True,
                "accounting_diff": 0.0,
            },
        }

    # 小资金自动浓缩股票池（大资金时原样保留全部目标，不产生任何剔除）
    eff_targets, consolidated_skipped = _consolidate_stock_sleeve(
        target_items, prices, clean_holdings, post_deposit_assets
    )
    if consolidated_skipped:
        kept_stock_cnt = sum(1 for t in eff_targets.values() if t["instrument_type"] == "STOCK")
        consolidation_msg = (
            f"当前资金规模下股票池原 {kept_stock_cnt + len(consolidated_skipped)} 只中有 {len(consolidated_skipped)} 只目标不足 1 手，"
            f"已自动浓缩至高权重可买前 {kept_stock_cnt} 只并重新归一，保持股票大类配置比例不漂移。"
        )
        strategy_note = f"{strategy_note} {consolidation_msg}".strip()

    sell_orders: list[dict] = []
    buy_orders: list[dict] = []
    hold_items: list[dict] = []
    skipped_targets: list[dict] = list(consolidated_skipped)

    # 跟踪调仓后的最终股数，用于资金守恒与大类配置前后对比
    final_qty: dict[str, int] = dict(clean_holdings)
    handled_as_trade: set[str] = set()
    total_target_w = sum(float(t["weight"]) for t in eff_targets.values())
    cash_floor = round(max(0.0, (1.0 - total_target_w) * post_deposit_assets), 2)

    # ------------------------------------------------------------
    # 模式 B：仅增量买入不卖出（定投无税再平衡模式）
    # ------------------------------------------------------------
    if incremental_only:
        available_cash = round(cur_cash + add_cash, 2)
        remaining_cash = max(0.0, available_cash)
        deploy_budget = max(0.0, round(remaining_cash - cash_floor, 2))
        deficits: list[dict] = []

        for code, t in eff_targets.items():
            px = prices.get(code, 0.0)
            if px <= 0:
                continue
            meta = get_meta(code)
            held = clean_holdings.get(code, 0)
            cur_val = held_values.get(code, 0.0)
            cur_w = cur_val / post_deposit_assets
            tgt_w = float(t["weight"])
            tgt_amt = post_deposit_assets * tgt_w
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

        # 第一轮：按缺口比例把新增与现有可用现金分配给低配标的
        bought_by_code: dict[str, int] = {}
        if total_deficit > 0 and deploy_budget > 0:
            scale = min(1.0, deploy_budget / total_deficit)
            for d in deficits:
                alloc_amt = d["deficit"] * scale
                desired = calc_target_qty(d["code"], d["meta"]["instrument_type"], d["price"], alloc_amt)
                buy_qty = calc_buy_qty_for_cash(
                    d["code"], d["meta"]["instrument_type"], d["price"], desired, deploy_budget
                )
                if buy_qty > 0:
                    amt = round(buy_qty * d["price"], 2)
                    fee = calc_fee_detail(d["meta"]["instrument_type"], "BUY", amt)
                    cost = round(amt + fee.total, 2)
                    remaining_cash = round(remaining_cash - cost, 2)
                    deploy_budget = round(deploy_budget - cost, 2)
                    bought_by_code[d["code"]] = buy_qty

            # 第二轮：余款贪心补齐最大仍低配且买得起 1 手的目标（不超过其缺口上限）
            for d in deficits:
                code = d["code"]
                inst = d["meta"]["instrument_type"]
                px = d["price"]
                already = bought_by_code.get(code, 0)
                rem_deficit = d["deficit"] - already * px
                if rem_deficit <= 0 or deploy_budget <= 0:
                    continue
                unit = 1 if is_star_stock(code, inst) else 100
                min_lot = 200 if is_star_stock(code, inst) else 100
                extra_cap = int(rem_deficit // px)
                if already == 0:
                    if extra_cap < min_lot:
                        continue
                    extra_desired = extra_cap if is_star_stock(code, inst) else (extra_cap // 100) * 100
                    add_q = calc_buy_qty_for_cash(code, inst, px, extra_desired, deploy_budget)
                else:
                    extra_desired = extra_cap if is_star_stock(code, inst) else (extra_cap // 100) * 100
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
                            remaining_cash = round(remaining_cash - delta_cost, 2)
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
                    remaining_cash = round(remaining_cash - cost, 2)
                    deploy_budget = round(deploy_budget - cost, 2)
                    bought_by_code[code] = add_q

        # 组装买单与跳过清单
        deficit_map = {d["code"]: d for d in deficits}
        for code, d in deficit_map.items():
            buy_qty = bought_by_code.get(code, 0)
            if buy_qty > 0:
                amt = round(buy_qty * d["price"], 2)
                fee = calc_fee_detail(d["meta"]["instrument_type"], "BUY", amt)
                cost = round(amt + fee.total, 2)
                final_qty[code] = d["held"] + buy_qty
                handled_as_trade.add(code)
                reason = (
                    f"定投增量新建（缺口 {d['deficit']:,.0f} 元 · 目标 {d['tgt_w'] * 100:.2f}%）"
                    if d["held"] == 0
                    else f"定投低配补仓（现 {d['cur_w'] * 100:.1f}% → 目标 {d['tgt_w'] * 100:.1f}%）"
                )
                buy_orders.append({
                    "code": code,
                    "name": d["meta"]["name"],
                    "instrument_type": d["meta"]["instrument_type"],
                    "board_label": d["meta"]["board_label"],
                    "held_qty": d["held"],
                    "target_qty": d["tgt_qty"],
                    "trade_qty": buy_qty,
                    "after_qty": d["held"] + buy_qty,
                    "price": d["price"],
                    "trade_amount": amt,
                    "commission": fee.commission,
                    "stamp_duty": 0.0,
                    "fee": fee.total,
                    "cash_impact": cost,
                    "current_weight": d["cur_w"],
                    "target_weight": d["tgt_w"],
                    "reason": reason,
                    "source": d["source"],
                })
            elif d["held"] == 0:
                min_need = d["price"] * (200 if is_star_stock(code, d["meta"]["instrument_type"]) else 100)
                skipped_targets.append({
                    "code": code,
                    "name": d["meta"]["name"],
                    "board_label": d["meta"]["board_label"],
                    "target_weight": d["tgt_w"],
                    "price": d["price"],
                    "min_lot_amount": round(min_need, 2),
                    "reason": f"本次增量资金分摊不足 1 手（约需 {min_need:,.0f} 元）或余款已分配完",
                })

        # 所有未发生交易的现有持仓全部进入「保留不动清单」
        for code, qty in clean_holdings.items():
            if code in handled_as_trade:
                continue
            meta = get_meta(code)
            px = prices.get(code, 0.0)
            cur_val = held_values.get(code, 0.0)
            cur_w = cur_val / post_deposit_assets
            t = eff_targets.get(code)
            tgt_w = float(t["weight"]) if t else 0.0
            if tgt_w <= 0:
                reason = "定投不卖模式：策略外持仓暂保留，免缴印花税"
            elif cur_w >= tgt_w:
                reason = "定投不卖模式：当前已超配，暂不加仓靠新资金自然稀释"
            else:
                reason = "定投不卖模式：可分配现金不足 1 手，暂保持现仓"
            hold_items.append({
                "code": code,
                "name": meta["name"],
                "instrument_type": meta["instrument_type"],
                "board_label": meta["board_label"],
                "held_qty": qty,
                "target_qty": calc_target_qty(code, meta["instrument_type"], px, post_deposit_assets * tgt_w) if px > 0 else 0,
                "price": px,
                "market_value": cur_val,
                "current_weight": cur_w,
                "target_weight": tgt_w,
                "weight_diff": cur_w - tgt_w,
                "reason": reason,
            })

    # ------------------------------------------------------------
    # 模式 A：标准先卖后买再平衡（含第二轮余款逐手补齐）
    # ------------------------------------------------------------
    else:
        eff_all_codes = sorted(set(clean_holdings.keys()) | set(eff_targets.keys()))
        plan_rows: dict[str, dict] = {}
        for code in eff_all_codes:
            meta = get_meta(code)
            px = prices.get(code, 0.0)
            held = clean_holdings.get(code, 0)
            cur_val = held_values.get(code, 0.0)
            cur_w = cur_val / post_deposit_assets
            t = eff_targets.get(code)
            tgt_w = float(t["weight"]) if t else 0.0
            tgt_amt = post_deposit_assets * tgt_w
            tgt_qty = calc_target_qty(code, meta["instrument_type"], px, tgt_amt) if (px > 0 and tgt_w > 0) else 0
            plan_rows[code] = {
                "code": code,
                "meta": meta,
                "price": px,
                "held": held,
                "cur_val": cur_val,
                "cur_w": cur_w,
                "tgt_w": tgt_w,
                "tgt_amt": tgt_amt,
                "tgt_qty": tgt_qty,
                "source": t.get("source", "") if t else "",
            }

        # 第一步：先卖（策略已剔除清仓 + 超配减仓）
        sold_codes: set[str] = set()
        for code, row in plan_rows.items():
            if row["held"] <= 0 or row["price"] <= 0:
                continue
            if row["held"] <= row["tgt_qty"]:
                continue
            if row["tgt_w"] > 0 and abs(row["cur_w"] - row["tgt_w"]) < min_pct:
                continue

            sell_qty = calc_sell_qty(code, row["meta"]["instrument_type"], row["held"], row["tgt_qty"])
            if sell_qty <= 0:
                continue

            gross = round(sell_qty * row["price"], 2)
            fee = calc_fee_detail(row["meta"]["instrument_type"], "SELL", gross)
            net_proceeds = round(gross - fee.total, 2)
            final_qty[code] = row["held"] - sell_qty
            handled_as_trade.add(code)
            sold_codes.add(code)

            if row["tgt_w"] <= 0:
                reason = "策略已剔除，清仓回笼现金"
            elif final_qty[code] == 0:
                reason = f"目标不足 1 手或大幅超配，清仓释放资金（目标 {row['tgt_w'] * 100:.2f}%）"
            else:
                reason = (
                    f"超配减仓（现 {row['cur_w'] * 100:.1f}% → 目标 {row['tgt_w'] * 100:.1f}%，"
                    f"偏离 {(row['cur_w'] - row['tgt_w']) * 100:+.1f}%）"
                )
            sell_orders.append({
                "code": code,
                "name": row["meta"]["name"],
                "instrument_type": row["meta"]["instrument_type"],
                "board_label": row["meta"]["board_label"],
                "held_qty": row["held"],
                "target_qty": row["tgt_qty"],
                "trade_qty": sell_qty,
                "after_qty": row["held"] - sell_qty,
                "price": row["price"],
                "trade_amount": gross,
                "commission": fee.commission,
                "stamp_duty": fee.stamp_duty,
                "fee": fee.total,
                "cash_impact": net_proceeds,
                "current_weight": row["cur_w"],
                "target_weight": row["tgt_w"],
                "reason": reason,
                "source": row["source"],
            })

        # 卖出净回笼 + 现有现金 + 新增转入 = 第二步买单绝对现金上限（负现金未填平前不买）
        total_sell_net = round(sum(o["cash_impact"] for o in sell_orders), 2)
        available_cash = round(cur_cash + add_cash + total_sell_net, 2)
        remaining_cash = max(0.0, available_cash)

        # 第二步·第 1 轮：按向下取整的目标整手数优先满足大缺口标的
        buy_candidates = []
        for code, row in plan_rows.items():
            if row["tgt_w"] <= 0 or row["price"] <= 0 or code in sold_codes:
                continue
            if row["held"] > 0 and abs(row["cur_w"] - row["tgt_w"]) < min_pct:
                continue
            if row["tgt_qty"] <= row["held"]:
                continue
            raw_buy = row["tgt_qty"] - row["held"]
            inst = row["meta"]["instrument_type"]
            if is_star_stock(code, inst):
                desired_buy = raw_buy if raw_buy >= 200 else 0
            else:
                desired_buy = (raw_buy // 100) * 100
            gap_amt = max(0.0, row["tgt_amt"] - row["cur_val"])
            buy_candidates.append((gap_amt, desired_buy, row))

        buy_qty_map: dict[str, int] = {}
        pass2_topped: set[str] = set()
        pass1_desired_map: dict[str, int] = {}

        buy_candidates.sort(key=lambda item: (-item[0], item[2]["code"]))
        for gap_amt, desired_buy, row in buy_candidates:
            code = row["code"]
            inst = row["meta"]["instrument_type"]
            px = row["price"]
            pass1_desired_map[code] = desired_buy
            buy_qty = calc_buy_qty_for_cash(code, inst, px, desired_buy, remaining_cash)
            if buy_qty > 0:
                amt = round(buy_qty * px, 2)
                fee = calc_fee_detail(inst, "BUY", amt)
                cost = round(amt + fee.total, 2)
                remaining_cash = round(remaining_cash - cost, 2)
                buy_qty_map[code] = buy_qty
                final_qty[code] = row["held"] + buy_qty

        # 第二步·第 2 轮：余款逐手补齐（优先最低配大类与标的，可突破向下取整但不透支现金、不侵占策略留存现金底线）
        target_cls_val: dict[str, float] = {}
        for c, t in eff_targets.items():
            cls = asset_class_of(c, t["instrument_type"])
            target_cls_val[cls] = target_cls_val.get(cls, 0.0) + float(t["weight"]) * post_deposit_assets

        sweep_codes = [
            c for c, row in plan_rows.items()
            if row["tgt_w"] > 0 and row["price"] > 0 and c not in sold_codes
        ]
        while remaining_cash > cash_floor + 1.0 and sweep_codes:
            sweepable = round(remaining_cash - cash_floor, 2)
            cur_cls_val: dict[str, float] = {}
            for c, q in final_qty.items():
                if q > 0 and prices.get(c, 0.0) > 0:
                    cls = asset_class_of(c, get_meta(c)["instrument_type"])
                    cur_cls_val[cls] = cur_cls_val.get(cls, 0.0) + q * prices[c]

            best_pick = None
            best_score = None
            high_idle_cash = sweepable > 0.018 * post_deposit_assets

            for c in sweep_codes:
                row = plan_rows[c]
                inst = row["meta"]["instrument_type"]
                px = row["price"]
                already_buy = buy_qty_map.get(c, 0)
                if already_buy > 0:
                    step_qty = 1 if is_star_stock(c, inst) else 100
                else:
                    step_qty = 200 if is_star_stock(c, inst) else 100

                # 精确计算合并下单后的净增现金成本（含佣金）
                new_amt = round((already_buy + step_qty) * px, 2)
                old_amt = round(already_buy * px, 2)
                new_cost = round(new_amt + calc_fee_detail(inst, "BUY", new_amt).total, 2)
                old_cost = round(old_amt + calc_fee_detail(inst, "BUY", old_amt).total, 2)
                delta_cost = round(new_cost - old_cost, 2)
                if delta_cost > sweepable + 1e-9 or delta_cost > remaining_cash + 1e-9:
                    continue

                cls = asset_class_of(c, inst)
                cls_gap = target_cls_val.get(cls, 0.0) - cur_cls_val.get(cls, 0.0)
                asset_gap = row["tgt_amt"] - final_qty.get(c, 0) * px
                step_val = step_qty * px

                # 仅对仍低配的大类补仓：优先严格缩小大类绝对偏离，高余款时允许在 ±3.5% 安全带内顺延补齐
                reduces_cls_err = cls_gap > 0 and (step_val < 2.0 * cls_gap)
                safe_underweight_fill = (
                    high_idle_cash and cls_gap > 0 and (step_val - cls_gap) <= 0.035 * post_deposit_assets
                )
                if not (reduces_cls_err or safe_underweight_fill):
                    continue

                # 若单只标的本身已超配过多（超目标 1 手以上），不继续单只堆仓
                if asset_gap < -step_val:
                    continue

                # 优先大类低配比例最大；同大类内优先单只资金缺口比例最大
                score = (
                    1 if reduces_cls_err else 0,
                    round(cls_gap / post_deposit_assets, 6),
                    round(asset_gap / post_deposit_assets, 6),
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

        # 组装最终买单与跳过清单
        for code, row in plan_rows.items():
            if row["tgt_w"] <= 0 or row["price"] <= 0 or code in sold_codes:
                continue
            inst = row["meta"]["instrument_type"]
            px = row["price"]
            buy_qty = buy_qty_map.get(code, 0)
            if buy_qty > 0:
                amt = round(buy_qty * px, 2)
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
                if row["held"] == 0:
                    reason = f"新建目标仓位（目标 {row['tgt_w'] * 100:.2f}%）{extra_tip}"
                else:
                    reason = (
                        f"低配补仓（现 {row['cur_w'] * 100:.1f}% → 目标 {row['tgt_w'] * 100:.1f}%）{extra_tip}"
                    )
                buy_orders.append({
                    "code": code,
                    "name": row["meta"]["name"],
                    "instrument_type": inst,
                    "board_label": row["meta"]["board_label"],
                    "held_qty": row["held"],
                    "target_qty": row["tgt_qty"],
                    "trade_qty": buy_qty,
                    "after_qty": row["held"] + buy_qty,
                    "price": px,
                    "trade_amount": amt,
                    "commission": fee.commission,
                    "stamp_duty": 0.0,
                    "fee": fee.total,
                    "cash_impact": cost,
                    "current_weight": row["cur_w"],
                    "target_weight": row["tgt_w"],
                    "reason": reason,
                    "source": row["source"],
                })
            elif row["held"] == 0:
                min_need = px * (200 if is_star_stock(code, inst) else 100)
                skipped_targets.append({
                    "code": code,
                    "name": row["meta"]["name"],
                    "board_label": row["meta"]["board_label"],
                    "target_weight": row["tgt_w"],
                    "price": px,
                    "min_lot_amount": round(min_need, 2),
                    "reason": (
                        f"目标金额 {row['tgt_amt']:,.0f} 元不足 1 手（"
                        f"{'科创板 200 股起' if is_star_stock(code, inst) else '100 股整手'}约需 {min_need:,.0f} 元）"
                        if row["tgt_qty"] == 0
                        else f"留存现金 {remaining_cash:,.0f} 元不足买 1 手（约需 {min_need:,.0f} 元）"
                    ),
                })

        # 第三步：保留不动清单（现有持仓中未触发买卖的标的）
        for code, qty in clean_holdings.items():
            if code in handled_as_trade:
                continue
            row = plan_rows[code]
            diff_w = row["cur_w"] - row["tgt_w"]
            if row["tgt_w"] > 0 and abs(diff_w) < min_pct:
                reason = f"偏差 {diff_w * 100:+.2f}% 在 ±{min_pct * 100:.1f}% 容忍带内，无需折腾"
            elif row["tgt_qty"] == row["held"]:
                reason = "当前整手股数已与目标完全对齐"
            else:
                reason = "差额不足 1 手或余款不足，保持现仓省手续费"
            hold_items.append({
                "code": code,
                "name": row["meta"]["name"],
                "instrument_type": row["meta"]["instrument_type"],
                "board_label": row["meta"]["board_label"],
                "held_qty": qty,
                "target_qty": row["tgt_qty"],
                "price": row["price"],
                "market_value": row["cur_val"],
                "current_weight": row["cur_w"],
                "target_weight": row["tgt_w"],
                "weight_diff": diff_w,
                "reason": reason,
            })

    # 严格按指令要求排序：卖单按卖出金额降序、买单按买入金额降序、保留不动按当前市值降序
    sell_orders.sort(key=lambda x: (-x["trade_amount"], x["code"]))
    buy_orders.sort(key=lambda x: (-x["trade_amount"], x["code"]))
    hold_items.sort(key=lambda x: (-x["market_value"], x["code"]))
    skipped_targets.sort(key=lambda x: (-x["target_weight"], x["code"]))

    # 汇总与资金守恒严密核对
    sell_gross = round(sum(o["trade_amount"] for o in sell_orders), 2)
    sell_commission = round(sum(o["commission"] for o in sell_orders), 2)
    sell_stamp_duty = round(sum(o["stamp_duty"] for o in sell_orders), 2)
    sell_fee = round(sum(o["fee"] for o in sell_orders), 2)
    sell_net_proceeds = round(sum(o["cash_impact"] for o in sell_orders), 2)

    available_cash_for_buy = round(cur_cash + add_cash + sell_net_proceeds, 2)

    buy_gross = round(sum(o["trade_amount"] for o in buy_orders), 2)
    buy_fee = round(sum(o["fee"] for o in buy_orders), 2)
    buy_total_cost = round(sum(o["cash_impact"] for o in buy_orders), 2)

    ending_cash = round(available_cash_for_buy - buy_total_cost, 2)
    ending_market_value = round(
        sum(q * prices[c] for c, q in final_qty.items() if q > 0 and prices.get(c, 0.0) > 0),
        2,
    )
    total_commission = round(sell_commission + buy_fee, 2)
    total_stamp_duty = sell_stamp_duty
    total_fees = round(sell_fee + buy_fee, 2)
    ending_total_assets = round(ending_market_value + ending_cash, 2)
    accounting_diff = round((ending_total_assets + total_fees) - post_deposit_assets, 2)
    turnover_one_way = max(sell_gross, buy_gross) / post_deposit_assets if post_deposit_assets > 0 else 0.0
    hold_value = round(sum(h["market_value"] for h in hold_items), 2)
    no_overdraft = (ending_cash >= -1e-6) if available_cash_for_buy >= 0 else (buy_total_cost == 0.0)

    # 大类资产配置前后对照（+ 核卫 ±5% 偏离带状态检查）
    before_cls: dict[str, float] = {}
    after_cls: dict[str, float] = {}
    target_cls: dict[str, float] = {}
    for code, qty in clean_holdings.items():
        if qty > 0 and prices.get(code, 0.0) > 0:
            cls = asset_class_of(code, get_meta(code)["instrument_type"])
            before_cls[cls] = before_cls.get(cls, 0.0) + qty * prices[code]
    for code, qty in final_qty.items():
        if qty > 0 and prices.get(code, 0.0) > 0:
            cls = asset_class_of(code, get_meta(code)["instrument_type"])
            after_cls[cls] = after_cls.get(cls, 0.0) + qty * prices[code]
    for code, t in target_items.items():
        cls = asset_class_of(code, t["instrument_type"])
        target_cls[cls] = target_cls.get(cls, 0.0) + float(t["weight"])

    before_cls["CASH"] = cur_cash + add_cash
    after_cls["CASH"] = ending_cash
    target_cls["CASH"] = max(0.0, 1.0 - sum(target_cls.values()))

    class_order = ("STOCK", "GOLD", "US_EQ", "BOND", "OTHER_ETF", "CASH")
    class_compare = []
    max_drift = 0.0
    breached_classes = []
    for cls in class_order:
        bw = before_cls.get(cls, 0.0) / post_deposit_assets
        aw = after_cls.get(cls, 0.0) / ending_total_assets if ending_total_assets > 0 else 0.0
        tw = target_cls.get(cls, 0.0)
        if bw == 0 and aw == 0 and tw == 0:
            continue
        drift = bw - tw
        if cls != "CASH":
            if abs(drift) > max_drift:
                max_drift = abs(drift)
            if band_pct and abs(drift) >= band_pct:
                breached_classes.append(f"{CLASS_LABELS[cls]}({drift * 100:+.1f}%)")
        class_compare.append({
            "key": cls,
            "label": CLASS_LABELS[cls],
            "before_weight": bw,
            "target_weight": tw,
            "after_weight": aw,
            "before_amount": round(before_cls.get(cls, 0.0), 2),
            "after_amount": round(after_cls.get(cls, 0.0), 2),
            "before_drift": drift,
            "after_drift": aw - tw,
        })

    band_status = None
    if is_band_scheme and band_pct:
        band_status = {
            "band_pct": band_pct,
            "max_drift": max_drift,
            "triggered": bool(breached_classes),
            "breached": breached_classes,
            "summary": (
                f"已触发 ±{band_pct * 100:.0f}% 偏离带（超界大类：{'、'.join(breached_classes)}），建议明日开盘按下方指令单执行再平衡。"
                if breached_classes
                else f"当前各大类最大偏离 {max_drift * 100:.1f}%（未触及 ±{band_pct * 100:.0f}% 偏离带），若追求极致省费可暂缓调仓；如需立即对齐请参考下方指令。"
            ),
        }

    return {
        "as_of": as_of or ref_day.isoformat(),
        "exec_day": exec_day,
        "source_label": source_label,
        "strategy_key": strategy_key,
        "strategy_meta": strategy_meta or {},
        "strategy_note": strategy_note,
        "incremental_only": incremental_only,
        "min_trade_pct": min_pct,
        "warnings": warn_list,
        "sell_orders": sell_orders,
        "buy_orders": buy_orders,
        "hold_items": hold_items,
        "skipped_targets": skipped_targets,
        "class_compare": class_compare,
        "band_status": band_status,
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
            "sell_net_proceeds": sell_net_proceeds,
            "available_cash_for_buy": available_cash_for_buy,
            "buy_count": len(buy_orders),
            "buy_gross": buy_gross,
            "buy_fee": buy_fee,
            "buy_total_cost": buy_total_cost,
            "hold_count": len(hold_items),
            "hold_value": hold_value,
            "total_commission": total_commission,
            "total_stamp_duty": total_stamp_duty,
            "total_fees": total_fees,
            "ending_market_value": ending_market_value,
            "ending_cash": ending_cash,
            "ending_total_assets": ending_total_assets,
            "turnover_one_way": turnover_one_way,
            "cash_conserved": no_overdraft and abs(accounting_diff) <= 0.05,
            "accounting_diff": accounting_diff,
        },
    }


def generate_rebalance_plan(
    *,
    source_mode: str = "auto",
    source_id: str = "",
    manual_holdings: str = "",
    manual_cash: float = DEFAULT_MANUAL_CASH,
    strategy_key: str = DEFAULT_STRATEGY,
    extra_cash: float = 0.0,
    incremental_only: bool = False,
    min_trade_pct: float = DEFAULT_MIN_TRADE_PCT,
    db_path: Path | str | None = None,
) -> dict:
    """端到端入口：解析持仓来源 → 拉取目标策略权重 → 生成完整《明日开盘调仓指令单》。"""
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
            if not manual_holdings.strip():
                manual_holdings = DEFAULT_MANUAL_HOLDINGS
                manual_cash = DEFAULT_MANUAL_CASH
                used_demo_fallback = True
    elif resolved_mode == "real" and not real_accounts:
        resolved_mode = "manual"
        if not manual_holdings.strip():
            manual_holdings = DEFAULT_MANUAL_HOLDINGS
            manual_cash = DEFAULT_MANUAL_CASH
            used_demo_fallback = True
    elif resolved_mode == "sim" and not resolved_id and sim_accounts:
        with_pos = next((s for s in sim_accounts if s["position_count"] > 0), sim_accounts[0])
        resolved_id = with_pos["source_id"]

    if resolved_mode in ("real", "sim"):
        loaded = load_account_holdings(resolved_mode, resolved_id, db_path=db_path)
        holdings = loaded["holdings"]
        cur_cash = loaded["cash"]
        source_label = loaded["label"]
        warnings = list(loaded["warnings"])
    else:
        holdings, warnings = parse_manual_holdings(manual_holdings)
        cur_cash = round(float(manual_cash or 0.0), 2)
        source_label = "手工快录持仓（示例预填，可直接修改）" if used_demo_fallback else "手工快录持仓"

    # 先估当前资产，用于目标策略穿透（确保金额尺度一致）
    cur_prices, cur_px_day = fetch_latest_prices(list(holdings.keys()))
    est_mv = sum(qty * cur_prices.get(code, 0.0) for code, qty in holdings.items())
    est_capital = max(10_000.0, est_mv + cur_cash + max(0.0, float(extra_cash or 0.0)))

    target_pack = build_target_weights(
        strategy_key=strategy_key,
        capital=est_capital,
        held_codes=set(holdings.keys()),
    )
    as_of = max(cur_px_day, target_pack["as_of"]) if cur_px_day or target_pack["as_of"] else ""

    plan = compute_rebalance_plan(
        holdings=holdings,
        current_cash=cur_cash,
        target_items=target_pack["targets"],
        extra_cash=extra_cash,
        incremental_only=incremental_only,
        min_trade_pct=min_trade_pct,
        price_map=cur_prices,
        strategy_meta=target_pack["strategy_meta"],
        strategy_key=target_pack["strategy_key"],
        strategy_note=target_pack["strategy_note"],
        as_of=as_of,
        source_label=source_label,
        is_band_scheme=target_pack["is_band_scheme"],
        band_pct=target_pack["band_pct"],
        warnings=warnings,
    )
    plan["resolved_source_mode"] = resolved_mode
    plan["resolved_source_id"] = resolved_id
    plan["manual_holdings_text"] = manual_holdings
    plan["manual_cash"] = cur_cash if resolved_mode == "manual" else float(manual_cash or 0.0)
    plan["used_demo_fallback"] = used_demo_fallback
    plan["account_sources"] = sources
    plan["strategy_catalog"] = list_strategy_catalog()
    return plan
