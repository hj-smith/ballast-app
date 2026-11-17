"""VAL-1 公开接口：纯函数，不取数、不连接数据库。"""
from .domain import DEFAULT_ERP, DEFAULT_G, ERP_SENSITIVITY, G_SENSITIVITY, check_domain
from .models import (
    bank_equity_bridge, cost_of_equity, epv, equity_bridge, ev_ebitda, fcff_dcf, gordon,
    growth_dcf, justified_pb, multistage_ddm, multistage_ri, pe,
    residual_income, reverse_dcf, ri, sensitivity,
)
from .result import OperatorResult, Status
from .routing import ASSET_CLASSES, ROUTING, Route, route

__all__ = [
    "OperatorResult", "Status", "DEFAULT_G", "G_SENSITIVITY", "DEFAULT_ERP", "ERP_SENSITIVITY",
    "check_domain", "cost_of_equity", "gordon", "multistage_ddm", "ri", "multistage_ri", "residual_income",
    "justified_pb", "pe", "ev_ebitda", "fcff_dcf", "equity_bridge", "growth_dcf",
    "reverse_dcf", "epv", "bank_equity_bridge", "sensitivity",
    "Route", "ROUTING", "ASSET_CLASSES", "route",
]

from .inputs import DEFAULT_PARAMS, beta, industry_beta, discount_inputs

__all__ += ["DEFAULT_PARAMS", "beta", "industry_beta", "discount_inputs"]

from .models import wacc, implied_roe_from_pb, coupled_growth_dcf, reverse_coupled_dcf
from .company import DEFAULT_PARAMS as COMPANY_DEFAULT_PARAMS, asset_class, value_company, value_many, valuation_summary
from .store import load_latest_valuation

__all__ += ["wacc", "implied_roe_from_pb", "coupled_growth_dcf", "reverse_coupled_dcf",
            "asset_class", "value_company", "value_many", "valuation_summary", "load_latest_valuation",
            "COMPANY_DEFAULT_PARAMS"]
