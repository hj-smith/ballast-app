"""读取有出处的种子规则，按成交交易日选择有效区间。"""
import csv
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path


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
        rows = [row for row in self.rows
                if row["table_type"] == "trading_rule" and row["rule_component"] == "RESALE"
                and _active(row, exchange, instrument_type, trading_date)
                and (row["board"] == "依证券当日板块" or board in row["board"].split("|"))]
        if not rows:
            raise LookupError(f"无适用再卖出规则：exchange={exchange}, board={board}, instrument_type={instrument_type}, trading_date={trading_date}")
        row, = rows
        return int(row["resale_delay_trading_days"])


def load_seed(path: str | Path) -> RuleBook:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return RuleBook([row for row in csv.DictReader(handle) if row["confidence"] in ("高", "中")])
