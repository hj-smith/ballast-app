"""行业与产业链（IND-1）：产业链台账、价值量递推、利润池、卡脖子打分、ETF/可转债台账。

模块划分：
- `store`：SQLite 表与预置数据（光刻胶示范链、题材池、ETF 重仓/净值、费率与指数映射）。
- `analytics`：行业与宏观计算（ERP、全市场热力图、情绪温度计、题材轮动、产业链）。
- `etf`：ETF 与可转债计算（估值温度、持仓重叠、份额申赎、折溢价、跟踪误差、双低）。

页面插件：`invest/app/pages/industry.py`（/industry）、`invest/app/pages/etf.py`（/etf）。
"""
from invest.modules.industry import analytics, etf, store

__all__ = ["store", "analytics", "etf"]
