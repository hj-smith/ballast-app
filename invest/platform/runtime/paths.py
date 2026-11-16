"""系统用到的根路径。别处不写死路径，一律从这里取。"""
from pathlib import Path

SYSTEM_ROOT = Path(__file__).resolve().parents[3]          # G:\Claude\投资系统\系统
PROJECT_ROOT = SYSTEM_ROOT.parent                           # G:\Claude\投资系统
DATA_ROOT = PROJECT_ROOT / "数据"
RAW_ROOT = DATA_ROOT / "raw"
STD_ROOT = DATA_ROOT / "std"
CALC_ROOT = DATA_ROOT / "calc"
CATALOG_DB = DATA_ROOT / "catalog.duckdb"
BUSINESS_DB = DATA_ROOT / "业务.sqlite"
SEED_ROOT = SYSTEM_ROOT / "种子"
