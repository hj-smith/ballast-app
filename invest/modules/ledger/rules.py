"""读取有出处的种子规则，按成交交易日选择有效区间。"""
import csv
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path


_MULTI_ASSET_RESALE = {"OTC_FUND": 1, "GOLD_ACCUM": 0}


@dataclass
class BrokerProfile:
    commission_rate: Decimal = Decimal("0.00025")
    min_commission: Decimal = Decimal("5")
    rounding: Decimal = Decimal("0.01")
    included_components: tuple[str, ...] = ("HANDLING", "REGULATORY")


@dataclass
class FeeRule:
    rule_id: str
    fee_type: str
    rate: Decimal
    assessment_basis: str
    source_ref: str
    confidence: str
    effective_from: date
    effective_to: date | None
    included_components: str


def _instrument_matches(scope: str, instrument_type: str) -> bool:
    """品种由调用者明确给定；ETF通用费率涵盖其明确子类。"""
    scopes = scope.split("|")
    if instrument_type in scopes:
        return True
    if instrument_type.startswith("ETF_") and "ETF" in scopes:
        return True
    ordinary_etfs = {
        "ETF_DOMESTIC_EQUITY", "ETF_CROSS_BORDER_ELIGIBLE",
        "ETF_CROSS_BORDER_513650", "ETF_GOLD", "ETF_COMMODITY_FUTURES",
        "ETF_20PCT_LIST",
    }
    return "ETF_NON_BOND_NON_MONEY" in scopes and instrument_type in ordinary_etfs


def _active(row: dict, exchange: str, instrument_type: str, trading_date: date) -> bool:
    return (
        exchange in row["exchange"].split("|")
        and _instrument_matches(row["instrument_type"], instrument_type)
        and date.fromisoformat(row["effective_from"]) <= trading_date
        and (not row["effective_to"] or trading_date < date.fromisoformat(row["effective_to"]))
    )


@dataclass
class RuleBook:
    rows: list[dict[str, str]]

    def fee_rules(self, exchange, instrument_type, side, trading_date) -> list[FeeRule]:
        if instrument_type in _MULTI_ASSET_RESALE:
            return []
        rows = [row for row in self.rows
                if row["table_type"] == "fee_schedule"
                and _active(row, exchange, instrument_type, trading_date)
                and row["side"] in (side, "BOTH")]
        if not rows:
            raise LookupError(f"无适用费用规则：exchange={exchange}, instrument_type={instrument_type}, side={side}, trading_date={trading_date}")
        return [FeeRule(
            row["record_id"], row["fee_type"], Decimal(row["rate"]),
            row["assessment_basis"], row["source_ref"], row["confidence"],
            date.fromisoformat(row["effective_from"]),
            date.fromisoformat(row["effective_to"]) if row["effective_to"] else None,
            row["included_components"],
        ) for row in rows]

    def resale_delay(self, exchange, board, instrument_type, trading_date) -> int:
        if instrument_type in _MULTI_ASSET_RESALE:
            return _MULTI_ASSET_RESALE[instrument_type]
        rows = [row for row in self.rows
                if row["table_type"] == "trading_rule" and row["rule_component"] == "RESALE"
                and _active(row, exchange, instrument_type, trading_date)
                and (row["board"] == "依证券当日板块" or board in row["board"].split("|"))]
        if not rows:
            raise LookupError(f"无适用再卖出规则：exchange={exchange}, board={board}, instrument_type={instrument_type}, trading_date={trading_date}")
        row, = rows
        return int(row["resale_delay_trading_days"])


    def limit_band(self, exchange, board, instrument_type, risk_status, trading_date,
                   listing_session=None, limit_20pct=False, delisting_day=None) -> dict:
        """名单标记只影响限幅；省略参数沿用旧接口，明确未知不冒充10%。

        `delisting_day` 是该日处于退市整理期的第几个交易日（1 = 首个交易日），
        None = 不在整理期；RULE-2 按它取整理期首日豁免与整理期后续档位。
        """
        if instrument_type.startswith("ETF"):
            if limit_20pct is None:
                return {"status": "UNKNOWN", "rule_id": None, "up_ratio": None,
                        "down_ratio": None, "source_ref": None}
            if limit_20pct:
                instrument_type = "ETF_20PCT_LIST"
        rule_board = "FUND" if instrument_type.startswith("ETF") else board
        rows = [row for row in self.rows
                if row["table_type"] == "limit_policy"
                and _active(row, exchange, instrument_type, trading_date)
                and rule_board in row["board"].split("|")]
        ipo = [row for row in rows if row["policy_kind"] == "IPO_EXCEPTION"
               and listing_session is not None and 1 <= listing_session <= 5]
        if ipo:
            row, = ipo
            return {"status": "UNLIMITED", "rule_id": row["record_id"],
                    "up_ratio": None, "down_ratio": None, "source_ref": row["source_ref"]}
        legacy = [row for row in rows if row["policy_kind"] == "IPO_DECLARATION_BAND"
                  and listing_session == 1]
        if legacy:
            return {"status": "UNKNOWN", "rule_id": legacy[0]["record_id"],
                    "up_ratio": None, "down_ratio": None,
                    "source_ref": legacy[0]["source_ref"]}
        if delisting_day is not None:
            period = [row for row in rows
                      if (row["policy_kind"] == "DELISTING_FIRST_DAY" and delisting_day == 1)
                      or (row["policy_kind"] == "DELISTING_PERIOD" and delisting_day > 1)]
            if period:
                row, = period
                if row["policy_kind"] == "DELISTING_FIRST_DAY":
                    return {"status": "UNLIMITED", "rule_id": row["record_id"],
                            "up_ratio": None, "down_ratio": None,
                            "source_ref": row["source_ref"]}
                return {"status": "LIMITED", "rule_id": row["record_id"],
                        "up_ratio": Decimal(row["up_ratio"]),
                        "down_ratio": Decimal(row["down_ratio"]),
                        "source_ref": row["source_ref"]}
        daily = [row for row in rows if row["policy_kind"] == "DAILY_LIMIT"
                 and (not row["risk_status"] or risk_status in row["risk_status"].split("|"))]
        # ETF 当日明确名单优先于通用 ETF 档位。
        exact = [row for row in daily if instrument_type in row["instrument_type"].split("|")]
        daily = exact if instrument_type == "ETF_20PCT_LIST" else (exact or daily)
        if not daily:
            return {"status": "UNKNOWN", "rule_id": None, "up_ratio": None,
                    "down_ratio": None, "source_ref": None}
        row, = daily
        return {"status": "LIMITED", "rule_id": row["record_id"],
                "up_ratio": Decimal(row["up_ratio"]), "down_ratio": Decimal(row["down_ratio"]),
                "source_ref": row["source_ref"]}

    def quantity_rule(self, exchange, board, instrument_type, trading_date) -> dict | None:
        """申报量、步长、tick 原样取种子，空字段保持未知。"""
        rule_board = "FUND" if instrument_type.startswith("ETF") else board
        if board == "CHINEXT" and trading_date < date(2020, 8, 24):
            rule_board = "CHINEXT_PRE"
        rows = [row for row in self.rows
                if row["table_type"] == "trading_rule" and row["rule_component"] == "QUANTITY"
                and _active(row, exchange, instrument_type, trading_date)
                and rule_board in row["board"].split("|")]
        if not rows:
            return None
        row, = rows
        result = {key: int(row[key]) if row[key] else None for key in
                  ("buy_min_qty", "buy_step_qty", "sell_min_qty", "sell_step_qty", "max_order_qty")}
        return {**result, "price_tick": Decimal(row["price_tick"]),
                "odd_lot_policy": row["odd_lot_policy"], "rule_id": row["record_id"],
                "source_ref": row["source_ref"]}

    def rule_instrument_type(self, security_id, exchange, code, instrument_type,
                             trading_date, *, security=None):
        """当日证券专属种子优先，其次主数据ETF类别；其它品种保持原值。"""
        rows = [row for row in self.rows
                if row["security_id"] and row["security_id"] in (security_id, f"{exchange}:{code}")
                and exchange in row["exchange"].split("|")
                and date.fromisoformat(row["effective_from"]) <= trading_date
                and (not row["effective_to"] or trading_date < date.fromisoformat(row["effective_to"]))]
        if rows:
            return rows[0]["instrument_type"]
        if instrument_type == "ETF":
            if security is None:
                from invest.modules.data import universe
                frame = universe(trading_date, ("ETF",))
                found = frame[frame["security_id"] == security_id]
                security = found.iloc[0].to_dict() if not found.empty else {}
            return security.get("rule_class") or instrument_type
        return instrument_type


def load_seed(path: str | Path) -> RuleBook:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return RuleBook([row for row in csv.DictReader(handle) if row["confidence"] in ("高", "中")])
