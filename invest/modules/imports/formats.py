"""持仓、成交表格的列名、编码与单位注册表。"""
from dataclasses import dataclass


COMMON = {
    "code": ("code", "证券代码", "股票代码", "基金代码", "代码"),
    "name": ("name", "证券名称", "股票名称", "证券简称", "基金名称", "基金简称", "产品名称", "名称"),
    "qty": ("qty", "quantity", "持仓数量", "股票余额", "证券数量", "实际数量", "当前持仓", "持股数量", "成交数量", "数量", "成交股数",
            "持有份额", "持仓份额", "份额", "克数", "持有克数", "重量(克)", "重量（克）", "持有重量(克)", "持有重量（克）"),
    "cost_price": ("cost_price", "成本价", "成本价格", "成本均价", "参考成本价", "摊薄成本价", "持仓成本价", "成本净值"),
    "sellable_qty": ("sellable_qty", "可用数量", "可卖数量", "可用股份", "可用余额", "可卖余额", "可用份额"),
    "market_value": ("market_value", "持有金额", "持有金额(元)", "持有金额（元）", "资产", "金额", "市值", "持仓市值"),
    "unrealized_pnl": ("unrealized_pnl", "持有收益", "持有收益(元)", "持有收益（元）", "持仓收益", "浮动盈亏", "累计收益"),
    "cost_amount": ("cost_amount", "持仓成本", "成本", "持有成本"),
    "statement_as_of": ("statement_as_of", "快照日期", "截至日期"),
    "trading_date": ("trading_date", "成交日期", "发生日期", "日期"),
    "executed_at": ("executed_at", "成交时间"),
    "side": ("side", "买卖标志", "买卖方向", "交易方向", "业务名称", "操作"),
    "price": ("price", "成交价格", "成交均价", "成交价", "价格", "均价"),
    "source_fill_id": ("source_fill_id", "成交编号", "成交序号", "流水号"),
    "order_id": ("order_id", "委托编号", "合同编号"),
    "fee_total": ("fee_total", "费用合计", "总费用"),
    "commission": ("commission", "佣金", "手续费"),
    "stamp": ("stamp", "印花税"),
    "transfer": ("transfer", "过户费"),
    "handling": ("handling", "经手费"),
    "other_fee": ("other_fee", "其他费用"),
    "quantity_unit": ("quantity_unit", "数量单位"),
}


@dataclass(frozen=True)
class FormatSpec:
    format_id: str
    aliases: dict[str, tuple[str, ...]]
    hints: tuple[str, ...]
    encodings: tuple[str, ...] = ("utf-8-sig", "gb18030")
    quantity_unit: str = "股/份"
    money_unit: str = "元"


def _spec(identity, hints, **aliases):
    return FormatSpec(identity, {**COMMON, **aliases}, hints)


FORMATS = {
    "generic": _spec("generic", ()),
    "huatai": _spec("huatai", ("买卖标志", "成交均价"),
                    price=("成交均价", *COMMON["price"])),
    "citic": _spec("citic", ("发生日期", "业务名称"),
                   trading_date=("发生日期", *COMMON["trading_date"])),
    "cmb": _spec("cmb", ("交易方向", "成交股数"),
                 qty=("成交股数", *COMMON["qty"])),
}


def identify_format(headers):
    scores = {key: len(set(spec.hints) & set(headers)) for key, spec in FORMATS.items()}
    return max(scores, key=scores.get)
