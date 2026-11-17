"""筛选（选股）模块公开接口：共同算子、共同过滤、规则定义与扫描运行。

用法：
    from invest.modules.screening import scan, scan_range, RULE_IDS
    run_id = scan(["trend_breakout@1"], date(2026, 11, 16))
"""
from . import features, filters, rules
from .features import (
    FEATURE_COLUMNS,
    FEATURE_UNITS,
    FeatureParams,
    LimitTable,
    build_features,
    ex_date_factors,
    fmt_value,
    load_actions,
    load_bars,
    snapshot,
)
from .filters import FilterParams, check, name_index, status_on
from .rules import (
    RULES,
    Condition,
    Rule,
    evaluate,
    get,
    reasons_at,
)
from .scan import (
    DEFAULT_RULE_IDS,
    connect,
    load_candidates,
    load_errors,
    load_run,
    register_rules,
    rule_defs,
    scan,
    scan_range,
)

RULE_IDS = DEFAULT_RULE_IDS

__all__ = [
    "FEATURE_COLUMNS",
    "FEATURE_UNITS",
    "RULE_IDS",
    "RULES",
    "Condition",
    "DEFAULT_RULE_IDS",
    "FeatureParams",
    "FilterParams",
    "LimitTable",
    "Rule",
    "build_features",
    "check",
    "connect",
    "evaluate",
    "ex_date_factors",
    "features",
    "filters",
    "fmt_value",
    "get",
    "load_actions",
    "load_bars",
    "load_candidates",
    "load_errors",
    "load_run",
    "name_index",
    "reasons_at",
    "register_rules",
    "rule_defs",
    "rules",
    "scan",
    "scan_range",
    "snapshot",
    "status_on",
]
