"""正向估值、反解与敏感性共同使用的数学域和情景政策。"""
from decimal import Decimal

from .result import OperatorResult

DEFAULT_G = Decimal("0.03")
G_SENSITIVITY = (Decimal("0.02"), Decimal("0.03"), Decimal("0.04"))
DEFAULT_ERP = Decimal("0.055")
ERP_SENSITIVITY = (Decimal("0.045"), Decimal("0.055"), Decimal("0.065"))


def check_domain(
    r: Decimal | None, g: Decimal | None = DEFAULT_G, *,
    government_bond: Decimal | None = None,
    min_spread: Decimal = Decimal("0.015"),
    spread_fraction: Decimal = Decimal("0.25"),
    bond_margin: Decimal = Decimal("0.03"),
) -> OperatorResult:
    """r 为该方法自身的 CoE 或 WACC；未给国债时不执行国债情景检查。"""
    result = OperatorResult(
        None, "RATIO", rule_id="R6",
        formula="r>g；1+r>0；r−g≥max(利差下限,比例×r)；g≤国债+政策余量",
        input_refs={"r": r, "g": g, "government_bond": government_bond},
        assumptions={"min_spread": min_spread, "spread_fraction": spread_fraction,
                     "bond_margin": bond_margin},
        sources={"policy": "设计说明 v0.4 §5.4 C19/B3"},
    )
    if r is None or g is None:
        result.status, result.reason = "MISSING_INPUT", "缺少折现率或永续增长率"
        return result
    spread = r - g
    floor = max(min_spread, spread_fraction * r)
    result.intermediates = {"spread": spread, "spread_floor": floor,
                            "discount_factor": 1 + r,
                            "bond_policy_checked": government_bond is not None}
    if r <= g or 1 + r <= 0:
        result.status, result.reason = "NO_SOLUTION", "永续数学域不成立或折现因子无效"
    elif spread < floor:
        result.status, result.reason = "POLICY_NOT_APPLICABLE", "利差低于情景政策下限"
    elif government_bond is not None and g > government_bond + bond_margin:
        result.status, result.reason = "POLICY_NOT_APPLICABLE", "永续增长超过国债情景政策上限"
    else:
        result.value, result.reason = spread, "数学域与已提供的政策检查通过"
    return result
