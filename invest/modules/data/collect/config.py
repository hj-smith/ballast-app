"""每日采集参数；分钟线全量，新闻、PCF 和概念板块按配置轮转。"""
from dataclasses import dataclass, field


@dataclass
class CollectConfig:
    interval_seconds: float = 1.0
    eastmoney_interval_seconds: float = 6.0
    timeout_seconds: float = 30.0
    minute_periods: tuple[int, ...] = (1, 5)
    minute_bars: int = 800
    tdx_batch_size: int = 100
    quote_batch_size: int = 50
    # qt 原文 + 六只与通达信同日日线对账：科创板为股，其余下列类型为手。
    quote_volume_multipliers: dict[str, int] = field(default_factory=lambda: {
        "GP-A": 100, "GP-A-CYB": 100, "GP-A-KCB": 1, "GP": 100, "ETF": 100,
    })
    rotation_groups: int = 20
    corporate_actions_priority_holdings: bool = True
    corporate_actions_rotation_groups: int = 40   # 非持仓股约 2 个月轮一遍；持仓股每天取
    # 概念板块按交易日轮转批次；分页仍逐请求限速，为收盘后两小时窗口分配范围。
    concept_batch_size: int = 50
    sw_third_source: str = "official"
    sw_third_compare_codes: tuple[str, ...] = ("850131", "850143", "850144")
    priority_etf_count: int = 50
    priority_etf_pattern: str = (
        "300|500|1000|2000|A50|A500|上证50|科创50|创业板|红利|恒生|恒指|"
        "港股|标普|纳指|纳斯达克|日经|德国|法国|日本|沙特|东南亚"
    )
    # 创业板指由国证官网发布；其余七个官方文件目前由中证官网承载。
    indexes: tuple[str, ...] = (
        "000300", "000905", "000852", "000016", "000688", "399006", "000922", "000015",
    )
    # 按发布机构分路；sse（上证系列）的官方成分文件当前由中证官网承载。
    index_providers: dict[str, str] = field(default_factory=lambda: {
        "000300": "csindex", "000905": "csindex", "000852": "csindex",
        "000016": "sse", "000688": "sse", "399006": "cnindex",
        "000922": "csindex", "000015": "sse",
    })
    jobs: tuple[str, ...] = (
        "calendar", "securities", "snapshot", "other_assets",
        "etf_nav", "otc_funds", "corporate_actions", "index_cons",
        "sw_cons", "minute", "pcf", "fund_flow", "concept_cons",
        "industry_cons", "news",
    )
