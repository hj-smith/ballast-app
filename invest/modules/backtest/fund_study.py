from hashlib import sha256
from io import BytesIO

import pandas as pd

from invest.platform.runtime.paths import DATA_ROOT


SUMMARY = DATA_ROOT / "回测" / "round60_summary.parquet"
VERIFIED = "8f1e857a9af9b86caec5b98be9a1d1f679aaaa6c8efc84854d77132d4781411e"
METHODS = {
    "reference": "原双轨重建",
    "relay": "三类分调",
    "full": "完整风险预算",
    "core": "只调 A 股",
    "diagonal": "简化风险预算",
    "static": "固定低股",
    "merged": "增强双轨重建",
}
CASES = {
    "normal": ("原始仓位", "沿用各方案的风险设置。三类分调分别管理 A 股、美股与黄金。完整风险预算还纳入商品和债券。"),
    "cashcommodity": ("商品留现金", "商品预算保留现金，原信号仍含商品。未配置商品的方案保持原样。"),
    "same_risk": ("目标波动 6%", "按既往波动降低仓位后重新下单，只减仓、不加杠杆。实际波动仍有差异。"),
    "double": ("双倍冲击", "模拟交易冲击加倍，其他费用沿用原规则。"),
    "defer": ("卖款延后", "基金卖款延后四个交易日。股票只在信号后第二个交易日买，随后到账的资金不会补买。"),
    "recent": ("2023 年重启", "从三十年国债基金纳入组合的月份空仓重启，历史较短。"),
}


def load():
    try:
        content = SUMMARY.read_bytes()
    except FileNotFoundError:
        return None
    if sha256(content).hexdigest() != VERIFIED:
        return None
    frame = pd.read_parquet(BytesIO(content)).set_index("book")
    groups = []
    for capital in (1000000, 3000000):
        for case, (label, note) in CASES.items():
            rows = []
            for method, name in METHODS.items():
                row = frame.loc[f"{capital}_{case}_{method}"]
                rows.append({
                    "name": name,
                    "annual": f"{row.cagr:.2%}",
                    "drawdown": f"{row.drawdown:.2%}",
                    "worst_year": f"{row.worst12:.2%}",
                    "below_peak": f"{row.longest} 日",
                    "quarter": f"{row.recent3:.2%}",
                    "year": f"{row.recent12:.2%}",
                    "vol": f"{row.vol:.2%}",
                })
            groups.append({
                "capital": f"{capital // 10000} 万",
                "case": label,
                "note": note,
                "period": f"{row.start.date()} 至 {row.end.date()}",
                "rows": rows,
            })
    return {
        "groups": groups,
        "basis": "独立扣费模拟，最早从 2015 年 6 月起，不含 2008 年。原双轨按两侧各半重建，原 19 年曲线最大回撤约 38.6%。下方时间滑块不改变本表。",
        "risk": "最差一年按滚动十二个月计算。未回前高为连续低于此前最高净值的最长交易日数。简化预算不估计资产间相关性。股票按整手、基金按日均价模拟，含跨境基金折溢价，未核实全期竞价容量。354 项比较经多重校正后均未达到 5% 显著水平。",
    }
