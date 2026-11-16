"""全市场每日采集公开入口。"""
from .config import CollectConfig
from .runner import run_daily

__all__ = ["CollectConfig", "run_daily"]
