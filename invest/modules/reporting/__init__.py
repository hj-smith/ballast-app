"""复盘与风险报告模块（JRN-1）。

- `store`：自建辅助表（BUSINESS_DB）与台账读写、成交配对统计、持仓期间诊断。
- `calendar_radar`：事件聚合、负面公告雷达、证伪条件核查、账户红线监控。
- `exporter`：干净 CSV / Excel 与离线单文件 HTML 研报。

本包的模块直接按名导入（`from invest.modules.reporting import store`），__init__ 不做导入，
免得一个模块出错拖住同目录的其他模块。
"""
