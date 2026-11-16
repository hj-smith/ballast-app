"""系统用到的根路径。别处不写死路径，一律从这里取。"""
import sys
from pathlib import Path

SYSTEM_ROOT = Path(__file__).resolve().parents[3]          # G:\Claude\投资系统\系统
PROJECT_ROOT = SYSTEM_ROOT.parent                           # G:\Claude\投资系统
DATA_ROOT = PROJECT_ROOT / "数据"
RAW_ROOT = DATA_ROOT / "raw"
STD_ROOT = DATA_ROOT / "std"
CALC_ROOT = DATA_ROOT / "calc"
CATALOG_DB = DATA_ROOT / "catalog.duckdb"
BUSINESS_DB = DATA_ROOT / "业务.sqlite"          # 证券主数据、别名等共用资料
# 账本与导入（ledger_、imports_ 表）：验收例子（examples_*.py）写的编造账户进单独的示例库，
# 不混进用户的真实账本；行情、主数据、别名仍共用。
ACCOUNTS_DB = DATA_ROOT / "示例业务.sqlite" if Path(sys.argv[0]).name.startswith("examples_") else BUSINESS_DB
SEED_ROOT = SYSTEM_ROOT / "种子"
