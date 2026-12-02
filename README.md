# Ballast（压舱石）

个人 A 股投资与跨资产量化投研工作台（本地离线优先），涵盖两条核心主线：

- **线 1 · 持仓研究与跨资产配置**：真实持仓导入（交割单 / 表格 / 本机离线 OCR 截图）、持仓体检、分行业估值路由、核卫平衡配置与一键调仓指令单。
- **线 2 · 实证选股与模拟交易**：11 年无幸存者偏差多年度回测、17 条实证与经典选股规则、A 股交易规则模拟账户、盘后自动采集与研究调度。

## 运行环境

- Python 3.12（`uv` 虚拟环境位于本仓库根目录 `.venv/`）
- 本地工作台：`http://127.0.0.1:8870/`
  - 启动：`.venv\Scripts\python.exe -X utf8 -B run_workbench.py`（或使用守护脚本 `run_workbench_supervised.py`）
  - 健康检查：`GET http://127.0.0.1:8870/api/health`
- 每日盘后作业：`run_daily_collect.py`、`run_daily_research.py`

## 隐私与数据边界

- 所有个人持仓、真实交易账本、行情 Parquet 与模型设置均保存在仓库外的本地数据目录（`../数据/`），严禁提交至 Git 仓库。
- `examples_data/` 仅包含完全虚构的演示与验收样例数据。
- 公开展示页独立维护于 `https://github.com/hj-smith/ballast`（`https://hj-smith.github.io/ballast/`）。
