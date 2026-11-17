"""估值算子的统一结果；比例为小数，缺失与不适用分开。"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

Status = Literal[
    "SOLVED", "NO_SOLUTION", "OUT_OF_RANGE", "POLICY_NOT_APPLICABLE",
    "MISSING_INPUT", "NOT_APPLICABLE",
]


@dataclass
class OperatorResult:
    value: Decimal | None
    unit: str
    status: Status = "SOLVED"
    rule_id: str | None = None
    intermediates: dict[str, Any] = field(default_factory=dict)
    assumptions: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, Any] = field(default_factory=dict)
    formula: str = ""
    input_refs: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
