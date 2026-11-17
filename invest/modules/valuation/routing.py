"""资产×方法的设计路由数据；普通金融口径限制不扩张为专项 FCFE 禁令。"""
from dataclasses import dataclass

from .result import OperatorResult


@dataclass(frozen=True)
class Route:
    role: str
    rule_id: str | None
    reason: str

    @property
    def allowed(self) -> bool:
        return self.role != "禁用"


# 次序：普通工商、银行、承保保险、周期、ETF。
ASSET_CLASSES = ("GENERIC", "BANK", "INSURER", "CYCLICAL", "ETF")
ROUTING: dict[tuple[str, str], Route] = {}


def _row(methods: tuple[str, ...], entries: tuple[tuple[str, str | None, str], ...]):
    for method in methods:
        for asset_class, entry in zip(ASSET_CLASSES, entries):
            ROUTING[asset_class, method] = Route(*entry)


FUND = ("禁用", "R8", "基金不套企业三表估值法，应使用穿透与组合指标")
FIN_CASH = ("禁用", "R1", "金融经营负债与融资结构不可按工商口径拆分；专项金融 FCFE 尚未支持")
FIN_SALES = ("禁用", "R2", "金融收入及资本约束与工商 P/S、PEG 口径不匹配")
CYCLE_PE = ("禁用", "R3", "周期单年盈利会反向误导；应另用中周期正常化口径")
FIN_QUALITY = ("禁用", "R4", "原 F/M/神奇公式不适用于金融企业，需专项口径")
FIN_ROIC = ("禁用", "R5", "金融经营负债与投入资本无法按工商口径分离")

_row(("FCFF_DCF", "REVERSE_DCF"), (
    ("适用", None, "工商经营现金流法，反解按研究场景使用"), FIN_CASH, FIN_CASH,
    ("辅证", None, "须先正常化中周期现金流"), FUND))
_row(("EPV",), (
    ("适用", None, "零增长参考"), FIN_CASH, FIN_CASH,
    ("适用", None, "中周期利润主锚，正常化窗口按业务周期调整"), FUND))
_row(("GORDON", "DDM", "MULTISTAGE_DDM"), (
    ("辅证", None, "高股息企业交叉验证"),
    ("适用", None, "银行主锚；终期派息是情景，须核对权益桥"),
    ("辅证", None, "按保险类型与分红稳定性选择"),
    ("辅证", None, "周期分红需正常化"), FUND))
_row(("JUSTIFIED_PB", "RI", "MULTISTAGE_RI"), (
    ("辅证", None, "权益盈利交叉验证"), ("适用", None, "银行权益主锚"),
    ("适用", None, "承保保险权益主锚"), ("辅证", None, "周期底部权益辅证"), FUND))
_row(("PE", "SINGLE_YEAR_PE"), (
    ("适用", None, "仅作比率，盈利口径需匹配"), ("辅证", None, "金融 PE 辅证"),
    ("辅证", None, "金融 PE 辅证"), CYCLE_PE, FUND))
_row(("EV_EBITDA",), (
    ("适用", None, "经营价值与 EBITDA 口径匹配"), FIN_CASH, FIN_CASH,
    ("适用", None, "周期经营价值主锚，使用正常化 EBITDA"), FUND))
_row(("P_FCF",), (
    ("辅证", None, "现金流口径匹配时适用"), FIN_CASH, FIN_CASH,
    ("辅证", None, "条件适用，先正常化"), FUND))
_row(("P_S",), (
    ("辅证", None, "条件适用"), FIN_SALES, FIN_SALES,
    ("禁用", None, "周期 P/S 原稿口径禁用，未建立利润率正常化解释"), FUND))
_row(("PEG",), (
    ("辅证", None, "条件适用"), FIN_SALES, FIN_SALES, CYCLE_PE, FUND))
_row(("DUPONT",), (
    ("适用", None, "工商杜邦分解"), ("辅证", None, "需金融口径"),
    ("辅证", None, "需金融口径"), ("辅证", None, "条件适用"), FUND))
_row(("PIOTROSKI_F", "BENEISH_M", "MAGIC_FORMULA"), (
    ("适用", None, "同行可比口径"), FIN_QUALITY, FIN_QUALITY,
    ("辅证", None, "条件适用"), FUND))
_row(("ROIC", "ROCE"), (
    ("适用", None, "工商投入资本口径"), FIN_ROIC, FIN_ROIC,
    ("辅证", None, "周期正常化后适用"), FUND))

# 专项方法独立登记，不将 ETF、银行、保险互相默认映射。
for method, owner, reason in (
    ("BANK_METRICS", "BANK", "净息差、不良、拨备及监管资本专项"),
    ("INSURANCE_METRICS", "INSURER", "内含价值 EV、新业务价值 NBV、综合成本率"),
    ("RESOURCE_METRICS", "CYCLICAL", "储量与寿命专项"),
    ("LOOK_THROUGH", "ETF", "穿透调和估值及覆盖率"),
    ("OVERLAP", "ETF", "重叠、主动份额与集中度"),
    ("TRACKING", "ETF", "跟踪差异与跟踪误差"),
):
    for asset_class in ASSET_CLASSES:
        ROUTING[asset_class, method] = (
            Route("适用", None, reason) if asset_class == owner
            else Route("禁用", None, "该专项不适用于此资产类型")
        )


def route(asset_class: str, method: str) -> OperatorResult:
    """输入使用上述大写稳定标识；未知类别或方法明确返回不适用。"""
    entry = ROUTING.get((asset_class, method))
    if entry is None:
        entry = Route("禁用", "R8" if asset_class == "ETF" else None,
                      "该资产或方法尚无已支持路由，不套默认企业法")
    return OperatorResult(
        None, "APPLICABILITY", "SOLVED" if entry.allowed else "NOT_APPLICABLE",
        entry.rule_id, intermediates={"allowed": entry.allowed, "role": entry.role},
        reason=entry.reason, input_refs={"asset_class": asset_class, "method": method},
        sources={"routing": "设计说明 v0.4 §5.4 C18，按关口1修正；独立编码设计表"},
    )
