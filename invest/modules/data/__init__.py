"""data 模块公开接口：证券主数据与身份映射、日线入库与体检。"""
from .bars import (
    ADJ_FACTOR_ROOT,
    CHECK_ROOT,
    DAILY_ROOT,
    health_check,
    ingest_daily,
    load_daily,
)
from .corporate_actions import (
    CORPORATE_ACTION_COLUMNS,
    STD_CORPORATE_ACTIONS_PATH,
    fetch_cninfo_actions,
    fetch_em_actions,
    fetch_sina_actions,
    ingest_corporate_actions,
    ingest_em_actions,
    load_corporate_actions,
    reconcile_adj_factor,
    reconcile_sources,
    reference_price,
)
from .securities import (
    STD_SECURITIES_PATH,
    get_security,
    refresh_securities,
    register_custom_security,
    resolve,
    universe,
)

__all__ = [
    "ADJ_FACTOR_ROOT",
    "CHECK_ROOT",
    "DAILY_ROOT",
    "STD_SECURITIES_PATH",
    "get_security",
    "health_check",
    "ingest_daily",
    "load_daily",
    "refresh_securities",
    "resolve",
    "universe",
    "CORPORATE_ACTION_COLUMNS",
    "STD_CORPORATE_ACTIONS_PATH",
    "fetch_cninfo_actions",
    "fetch_em_actions",
    "fetch_sina_actions",
    "ingest_corporate_actions",
    "ingest_em_actions",
    "load_corporate_actions",
    "reconcile_adj_factor",
    "reconcile_sources",
    "reference_price",
]

from .aliases import lookup_by_name, rebuild_source_aliases, remember_alias

__all__ += ["lookup_by_name", "rebuild_source_aliases", "remember_alias"]

from .name_history import (
    STD_NAME_HISTORY_PATH,
    current_risk_warning,
    load_name_history,
    name_on,
    observed_from,
    refresh_name_history,
    risk_status_on,
)

__all__ += [
    "STD_NAME_HISTORY_PATH",
    "current_risk_warning",
    "load_name_history",
    "name_on",
    "observed_from",
    "refresh_name_history",
    "risk_status_on",
]

from .history_backfill import (
    backfill_history,
    history_sample,
    history_universe,
    latest_history_day,
    reconcile_history,
)

__all__ += [
    "backfill_history", "history_sample", "history_universe",
    "latest_history_day", "reconcile_history",
]

from .financials import (
    FIELD_MAPPING_PATH, FINANCIALS_ROOT, field_mapping, financial_asset_classes,
    financial_sample, fetch_sina_financials, fetch_em_financials, ingest_financials,
    load_financials, normalize_financials, probe_revision_fields, statement_asof, ttm,
)

__all__ += [
    "FIELD_MAPPING_PATH", "FINANCIALS_ROOT", "field_mapping", "financial_asset_classes",
    "financial_sample", "fetch_sina_financials", "fetch_em_financials", "ingest_financials",
    "load_financials", "normalize_financials", "probe_revision_fields", "statement_asof", "ttm",
]

from .multi_asset_nav import (
    classify_asset_sleeve,
    ensure_convertible_bond,
    ensure_gold_accum,
    ensure_otc_fund,
    latest_asset_price,
    load_asset_price_series,
    lookup_convertible_bond,
    refresh_all_fund_catalog,
    refresh_held_multi_assets,
    search_otc_fund,
    set_asset_sleeve_override,
)

__all__ += [
    "classify_asset_sleeve", "ensure_convertible_bond", "ensure_gold_accum", "ensure_otc_fund",
    "latest_asset_price", "load_asset_price_series", "lookup_convertible_bond", "refresh_all_fund_catalog",
    "refresh_held_multi_assets", "register_custom_security", "search_otc_fund",
    "set_asset_sleeve_override",
]
