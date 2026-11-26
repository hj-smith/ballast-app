"""每日采集器 v0 —— 只采「过期就补不回来」的数据，只落 raw 层。

依据：`研读/数据可回补性实测.md`。可回补的（日线、公告、龙虎榜、融资融券、股东户数历史、
历史估值）一律不在这里采——那些随时能回补，别浪费 IP 配额。

规矩（照《本地数据库_设计草案》§2.1 与 派活单）：
- raw 层只追加：data/raw/<source>/<dt=YYYY-MM-DD>/<utc_ts>_<sha8>.<ext> + .meta.json
- 网络串行，全局间隔 >= 1 秒（东财更保守），不开多进程
- 每次运行写一份运行记录：开始/结束、每类成功/失败数、原文报错；失败不静默
- 同一任务连续失败 2 次即中止该任务剩余子项，并在运行记录里写明 aborted

用法：
  python collect_daily.py --dry-run          # 只列表，不联网
  python collect_daily.py --only minute,fund_flow
  python collect_daily.py                    # 按 config.json 采全部
退出码：0 全部成功；1 有失败（cron 只看退出码，别静默）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from raw_writer import RawSession  # noqa: E402

CONFIG_PATH = HERE / "config.json"
BJ = timezone(timedelta(hours=8))

DEFAULT_CONFIG = {
    "raw_base": r"G:/Claude/投资系统/数据/raw",
    "runlog_dir": r"G:/Claude/投资系统/数据/runlog",
    "std_root": r"N:/投资系统/数据/std",
    "interval_sec": 1.5,
    "em_interval_sec": 3.0,
    "timeout_sec": 60,
    "hs300_index": "000300",
    "extra_indexes": ["000905", "000016"],
    "index_daily_codes": ["000300", "000905", "000852", "000016", "399006"],
    "etfs": ["510300", "510500"],
    "symbol_limit": 20,
    "minute_periods": ["1", "5"],
    "sw_levels": ["一级", "二级", "三级"],
    "sw_board_limit": 6,
    "concept_limit": 10,
    "industry_limit": 8,
    "tasks": {
        "index_cons": True,
        "index_daily": True,
        "other_assets": True,
        "concept_cons": True,
        "industry_cons": True,
        "sw_level_info": True,
        "sw_cons": True,
        "etf_spot": True,
        "spot_tx": True,
        "minute": True,
        "fund_flow": True,
        "news": True,
    },
}


def load_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if CONFIG_PATH.exists():
        file_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        file_tasks = file_cfg.pop("tasks", None)
        cfg.update(file_cfg)
        if isinstance(file_tasks, dict):
            cfg["tasks"].update(file_tasks)
    return cfg


# --------------------------------------------------------------- 运行记录
@dataclass
class TaskStat:
    task: str
    ok: int = 0
    failed: int = 0
    total_planned: int = 0
    aborted: bool = False
    abort_reason: str | None = None
    seconds: float = 0.0
    errors: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Item:
    key: str
    func: Callable[[], object]
    params: dict
    source: str
    parser: str = "raw/v0"
    sleep: float | None = None


def _bj_now() -> datetime:
    return datetime.now(BJ)


# --------------------------------------------------------------- 各任务的子项
def task_index_cons(cfg: dict) -> Iterator[Item]:
    import akshare as ak

    for idx in [cfg["hs300_index"], *cfg.get("extra_indexes", [])]:
        yield Item(
            key=f"index_cons:{idx}",
            func=lambda i=idx: ak.index_stock_cons_csindex(symbol=i),
            params={"symbol": idx},
            source="csindex.index_stock_cons_csindex",
        )
    hs = cfg["hs300_index"]
    yield Item(
        key=f"index_cons_weight:{hs}",
        func=lambda: ak.index_stock_cons_weight_csindex(symbol=hs),
        params={"symbol": hs},
        source="csindex.index_stock_cons_weight_csindex",
    )


def task_concept_cons(cfg: dict) -> Iterator[Item]:
    """概念板块：板块清单 + 每个板块的当前成分（东财只有当前，过期补不回来）。"""
    import akshare as ak

    names = ak.stock_board_concept_name_em()
    yield Item("concept_name", lambda: names, {}, "eastmoney.stock_board_concept_name_em")
    limit = cfg.get("concept_limit") or len(names)
    picked = names.head(limit)["板块名称"].tolist()
    for nm in picked:
        yield Item(
            key=f"concept_cons:{nm}",
            func=lambda n=nm: ak.stock_board_concept_cons_em(symbol=n),
            params={"symbol": nm},
            source="eastmoney.stock_board_concept_cons_em",
            sleep=cfg["em_interval_sec"],
        )


def task_industry_cons(cfg: dict) -> Iterator[Item]:
    import akshare as ak

    names = ak.stock_board_industry_name_em()
    yield Item("industry_name", lambda: names, {}, "eastmoney.stock_board_industry_name_em")
    limit = cfg.get("industry_limit") or len(names)
    col = "板块名称" if "板块名称" in names.columns else names.columns[0]
    for nm in names.head(limit)[col].tolist():
        yield Item(
            key=f"industry_cons:{nm}",
            func=lambda n=nm: ak.stock_board_industry_cons_em(symbol=n),
            params={"symbol": nm},
            source="eastmoney.stock_board_industry_cons_em",
            sleep=cfg["em_interval_sec"],
        )


def task_sw_level_info(cfg: dict) -> Iterator[Item]:
    """申万一级/二级/三级 板块清单（含成分个数/PE/PB）。成分本身在 sw_cons 任务里。"""
    import akshare as ak

    fns = {
        "一级": (ak.index_first_info_sw, "sw.index_first_info_sw"),
        "二级": (ak.index_second_info_sw, "sw.index_second_info_sw"),
        "三级": (ak.index_third_info_sw, "sw.index_third_info_sw"),
    }
    for lv in cfg["sw_levels"]:
        fn, src = fns[lv]
        yield Item(f"sw_info:{lv}", fn, {"level": lv}, src)


def task_sw_cons(cfg: dict) -> Iterator[Item]:
    """申万各板块的当前成分。注意：index_component_sw 要 6 位代码，index_third_cons_sw 要 .SI。"""
    import akshare as ak

    limit = cfg.get("sw_board_limit") or 0
    for lv in cfg["sw_levels"]:
        info_fn = {"一级": ak.index_first_info_sw, "二级": ak.index_second_info_sw, "三级": ak.index_third_info_sw}[lv]
        info = info_fn()
        codes = [str(c) for c in info["行业代码"].tolist()]
        if limit:
            codes = codes[:limit]
        for code in codes:
            if lv == "三级":
                code_si = code if code.endswith(".SI") else f"{code.split('.')[0]}.SI"
                yield Item(
                    key=f"sw_cons:{lv}:{code_si}",
                    func=lambda c=code_si: ak.index_third_cons_sw(symbol=c),
                    params={"level": lv, "symbol": code_si},
                    source="sw.index_third_cons_sw",
                )
            else:
                c6 = code.split(".")[0]
                yield Item(
                    key=f"sw_cons:{lv}:{c6}",
                    func=lambda c=c6: ak.index_component_sw(symbol=c),
                    params={"level": lv, "symbol": c6},
                    source="sw.index_component_sw",
                )


def task_etf_spot(cfg: dict) -> Iterator[Item]:
    """ETF 实时 IOPV/折溢价快照——历史上没有任何接口能给回这一天的 IOPV。"""
    import akshare as ak

    yield Item("etf_spot", ak.fund_etf_spot_em, {}, "eastmoney.fund_etf_spot_em")


def task_spot_tx(cfg: dict) -> Iterator[Item]:
    """腾讯全市场快照：PE/PB/换手/流通市值/量比，只有当日。"""
    import akshare as ak

    yield Item("spot_tx", ak.stock_zh_a_spot_tx, {}, "tencent.stock_zh_a_spot_tx")


def _symbols(cfg: dict) -> list[str]:
    import akshare as ak

    df = ak.index_stock_cons_csindex(symbol=cfg["hs300_index"])
    col = "成分券代码" if "成分券代码" in df.columns else df.columns[0]
    syms = [str(s).zfill(6) for s in df[col].tolist()]
    lim = cfg.get("symbol_limit") or 0
    return syms[:lim] if lim else syms


def task_minute(cfg: dict) -> Iterator[Item]:
    """1 分钟 / 5 分钟 K 线。实测：新浪只留 1970 根（1m≈8 天、5m≈47 天），
    东财 kline 每单次 1m=当日 240 根、5m=31 个交易日。过期就永久没了。"""
    from em_direct import fetch_min_kline

    syms = [*_symbols(cfg), *cfg.get("etfs", [])]
    for p in cfg["minute_periods"]:
        for s in syms:
            yield Item(
                key=f"min:{s}:{p}",
                func=lambda sy=s, pp=p: fetch_min_kline(sy, period=pp),
                params={"code": s, "period": p, "api": "push2his kline/trends2"},
                source="eastmoney.min_kline",
                sleep=cfg["em_interval_sec"],
            )


def task_fund_flow(cfg: dict) -> Iterator[Item]:
    """个股资金流（东财）：lmt=0 一次回约半年，更早的不给。"""
    from em_direct import fetch_fund_flow

    for s in _symbols(cfg):
        yield Item(
            key=f"fund_flow:{s}",
            func=lambda sy=s: fetch_fund_flow(sy),
            params={"code": s, "api": "push2his fflow/daykline"},
            source="eastmoney.fund_flow_individual",
            sleep=cfg["em_interval_sec"],
        )


def task_news(cfg: dict) -> Iterator[Item]:
    """个股新闻（东财）：只返回最近 10 条，不留就永久丢了。"""
    import akshare as ak

    for s in _symbols(cfg):
        yield Item(
            key=f"news:{s}",
            func=lambda sy=s: ak.stock_news_em(symbol=sy),
            params={"symbol": s},
            source="eastmoney.stock_news_em",
            sleep=cfg["em_interval_sec"],
        )


# --------------------------------------------------------------- 指数日线（含免费兜底源）
INDEX_DAILY_COLUMNS = [
    "trading_date", "code", "open", "high", "low", "close", "volume", "amount",
    "pe_ttm", "volume_unit", "amount_unit", "source", "available_at", "raw_ref",
]

OTHER_LOFS = [
    ("161226", 0, "国投白银LOF", "贵金属"),
    ("501018", 1, "南方原油LOF", "能源原油"),
    ("160723", 0, "嘉实原油LOF", "能源原油"),
    ("160216", 0, "国泰大宗商品LOF", "综合商品"),
    ("162411", 0, "华宝油气LOF", "美股油气"),
    ("161129", 0, "易方达原油LOF", "能源原油"),
    ("164701", 0, "汇添富黄金贵金属LOF", "贵金属"),
    ("164824", 0, "工银印度基金LOF", "新兴市场印度"),
    ("160717", 0, "嘉实恒生港股通新经济LOF", "港股"),
]

FALLBACK_REITS = [
    ("508000", 1, "华安张江REIT"), ("508001", 1, "浙商沪杭甬REIT"), ("508006", 1, "富国首创水务REIT"),
    ("508008", 1, "国金中国铁建REIT"), ("508018", 1, "华夏中国交建REIT"), ("508027", 1, "东吴苏园产业REIT"),
    ("508056", 1, "中金普洛斯REIT"), ("508058", 1, "中金厦门安居REIT"), ("508066", 1, "华泰江苏交控REIT"),
    ("508068", 1, "华夏北京保障房REIT"), ("508088", 1, "中信建投国家电投新能源REIT"), ("508099", 1, "建信中关村REIT"),
    ("180101", 0, "博时蛇口产园REIT"), ("180201", 0, "平安广州广河REIT"), ("180202", 0, "华夏越秀高速REIT"),
    ("180301", 0, "红土盐田港REIT"), ("180401", 0, "鹏华深圳能源REIT"), ("180501", 0, "红土深圳安居REIT"),
    ("180801", 0, "中航首钢绿能REIT"),
]

FUTURES_MAIN_CONTRACTS = [
    ("AU0", "沪金主连", "贵金属"), ("AG0", "沪银主连", "贵金属"),
    ("CU0", "沪铜主连", "有色金属"), ("AL0", "沪铝主连", "有色金属"), ("ZN0", "沪锌主连", "有色金属"),
    ("SC0", "原油主连", "能源"), ("FU0", "燃油主连", "能源"),
    ("TA0", "PTA主连", "化工"), ("MA0", "甲醇主连", "化工"),
    ("RU0", "橡胶主连", "工业品"),
    ("RB0", "螺纹钢主连", "黑色"), ("I0", "铁矿石主连", "黑色"), ("JM0", "焦煤主连", "黑色"),
    ("M0", "豆粕主连", "农产品"), ("Y0", "豆油主连", "农产品"), ("C0", "玉米主连", "农产品"), ("SR0", "白糖主连", "农产品"),
    ("T0", "十年国债期货", "利率债"), ("TF0", "五年国债期货", "利率债"),
    ("IF0", "沪深300股指期货", "股指"), ("IC0", "中证500股指期货", "股指"),
]


def _atomic_write_parquet(df: pd.DataFrame, path: Path, schema=None) -> None:
    import os
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if schema is not None:
        table = pa.Table.from_pandas(df, schema=schema, preserve_index=False, safe=False)
    else:
        table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def _cn_trading_days(std_root: Path) -> list:
    cal_path = std_root / "calendar" / "exchange=CN" / "calendar.parquet"
    cal = pd.read_parquet(cal_path, columns=["trading_date"])
    return sorted(cal["trading_date"].tolist())


def _session_close_utc(d) -> datetime:
    return datetime(d.year, d.month, d.day, 15, 0, tzinfo=BJ).astimezone(timezone.utc)


def _fetch_index_primary(code: str, start_day, end_day) -> tuple[pd.DataFrame, str]:
    """官方主源：399 开头走国证 cnindex，其余走中证 csindex。"""
    import requests

    if code.startswith("399"):
        r = requests.get(
            "https://hq.cnindex.com.cn/market/market/getIndexDailyDataWithDataFormat",
            params={
                "indexCode": code,
                "startDate": start_day.isoformat(),
                "endDate": end_day.isoformat(),
                "frequency": "day",
            },
            timeout=30,
        )
        r.raise_for_status()
        payload = (r.json() or {}).get("data") or {}
        rows = payload.get("data") or []
        if not rows:
            return pd.DataFrame(), "cnindex"
        tbl = pd.DataFrame(rows, columns=payload["item"]).rename(columns={"timestamp": "trading_date"})
        tbl["trading_date"] = pd.to_datetime(tbl["trading_date"]).dt.date
        tbl["pe_ttm"] = pd.NA
        tbl["volume_unit"] = "SOURCE_UNIT_PENDING"
        tbl["amount_unit"] = "SOURCE_UNIT_PENDING"
        return tbl, "cnindex"

    r = requests.get(
        "https://www.csindex.com.cn/csindex-home/perf/index-perf",
        params={
            "indexCode": code,
            "startDate": start_day.strftime("%Y%m%d"),
            "endDate": end_day.strftime("%Y%m%d"),
        },
        timeout=30,
    )
    r.raise_for_status()
    rows = (r.json() or {}).get("data") or []
    if not rows:
        return pd.DataFrame(), "csindex"
    tbl = pd.DataFrame(rows).rename(columns={
        "tradeDate": "trading_date",
        "peg": "pe_ttm",
        "tradingVol": "volume",
        "tradingValue": "amount",
    })
    tbl["trading_date"] = pd.to_datetime(tbl["trading_date"]).dt.date
    tbl["volume_unit"] = "SOURCE_UNIT_PENDING"
    tbl["amount_unit"] = "SOURCE_UNIT_PENDING"
    return tbl, "csindex"


def _fetch_index_fallback_em(code: str, start_day, end_day) -> pd.DataFrame:
    """东财 push2his 指数日线兜底（盘后即刻可取，不依赖中证/国证晚间批处理）。"""
    from em_direct import fetch_index_daily

    df = fetch_index_daily(code, beg=start_day.strftime("%Y%m%d"), end=end_day.strftime("%Y%m%d"))
    if df.empty:
        return pd.DataFrame()
    out = pd.DataFrame({
        "trading_date": pd.to_datetime(df["bar_time"]).dt.date,
        "open": pd.to_numeric(df["open"], errors="coerce"),
        "high": pd.to_numeric(df["high"], errors="coerce"),
        "low": pd.to_numeric(df["low"], errors="coerce"),
        "close": pd.to_numeric(df["close"], errors="coerce"),
        # 东财 volume 为手、amount 为元；换算为与 csindex/cnindex 一致的股与亿元
        "volume": pd.to_numeric(df["volume"], errors="coerce") * 100.0,
        "amount": pd.to_numeric(df["amount"], errors="coerce") / 1e8,
        "pe_ttm": float("nan"),
        "volume_unit": "shares",
        "amount_unit": "1e8_cny",
        "source": "eastmoney",
    })
    return out


def _fetch_index_fallback_sina(code: str, datalen: int = 60) -> pd.DataFrame:
    """新浪指数日 K 兜底。"""
    import requests

    sym = ("sz" if code.startswith("399") else "sh") + code
    r = requests.get(
        "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData",
        params={"symbol": sym, "scale": 240, "ma": "no", "datalen": datalen},
        timeout=30,
    )
    r.raise_for_status()
    rows = r.json() or []
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return pd.DataFrame({
        "trading_date": pd.to_datetime(df["day"]).dt.date,
        "open": pd.to_numeric(df["open"], errors="coerce"),
        "high": pd.to_numeric(df["high"], errors="coerce"),
        "low": pd.to_numeric(df["low"], errors="coerce"),
        "close": pd.to_numeric(df["close"], errors="coerce"),
        "volume": pd.to_numeric(df["volume"], errors="coerce"),
        "amount": float("nan"),
        "pe_ttm": float("nan"),
        "volume_unit": "shares",
        "amount_unit": "SOURCE_UNIT_PENDING",
        "source": "sina",
    })


def update_index_daily(
    std_root: Path,
    codes: list[str],
    end_day=None,
    clean_non_trading: bool = True,
) -> pd.DataFrame:
    """补齐核心宽基指数日线至最新交易日：官方源优先，缺失/空数组自动切东财/新浪兜底。"""
    import pyarrow as pa

    cal_days = _cn_trading_days(std_root)
    cal_set = set(cal_days)
    now_bj = _bj_now()
    if end_day is None:
        cutoff = now_bj.date() if (now_bj.hour, now_bj.minute) >= (15, 5) else (now_bj.date() - timedelta(days=1))
        valid = [d for d in cal_days if d <= cutoff]
        end_day = valid[-1]
    idx_root = std_root / "index_daily"
    idx_schema = pa.schema([
        ("trading_date", pa.date32()),
        ("code", pa.large_string()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
        ("amount", pa.float64()),
        ("pe_ttm", pa.float64()),
        ("volume_unit", pa.large_string()),
        ("amount_unit", pa.large_string()),
        ("source", pa.large_string()),
        ("available_at", pa.timestamp("us", tz="UTC")),
        ("raw_ref", pa.large_string()),
    ])

    summary_rows = []
    # 只检查最近两年（及按需跨年）的缺口
    for code in codes:
        yr_path = idx_root / f"year={end_day.year}" / "part-000.parquet"
        existing_all = pd.read_parquet(yr_path) if yr_path.exists() else pd.DataFrame(columns=INDEX_DAILY_COLUMNS)
        removed_non_trading = 0
        if clean_non_trading and not existing_all.empty:
            mask_bad = (existing_all["code"] == code) & (~existing_all["trading_date"].isin(cal_set))
            removed_non_trading = int(mask_bad.sum())
            if removed_non_trading:
                existing_all = existing_all.loc[~mask_bad].copy()
                _atomic_write_parquet(
                    existing_all.sort_values(["code", "trading_date"]).reset_index(drop=True),
                    yr_path,
                    schema=idx_schema,
                )

        existing_code = existing_all[existing_all["code"] == code]
        existing_dates = set(existing_code["trading_date"])
        year_start = max(cal_days[0], datetime(end_day.year, 1, 1).date())
        expected = [d for d in cal_days if year_start <= d <= end_day]
        missing = sorted(set(expected) - existing_dates)

        added_frames = []
        sources_used = []
        if missing:
            gap_start, gap_end = missing[0], missing[-1]
            remaining = set(missing)
            # 1) 官方主源（csindex / cnindex）
            try:
                pri_df, pri_src = _fetch_index_primary(code, gap_start, gap_end)
                if not pri_df.empty:
                    pri_df = pri_df[pri_df["trading_date"].isin(remaining)].copy()
                    if not pri_df.empty:
                        pri_df["source"] = pri_src
                        pri_df["raw_ref"] = f"collect_daily:{pri_src}:{code}:{gap_start}_{gap_end}"
                        added_frames.append(pri_df)
                        sources_used.append(f"{pri_src}({len(pri_df)})")
                        remaining -= set(pri_df["trading_date"])
            except Exception as exc:
                sources_used.append(f"primary_err:{type(exc).__name__}")

            # 2) 东财 push2his 兜底
            if remaining:
                try:
                    em_df = _fetch_index_fallback_em(code, min(remaining), max(remaining))
                    if not em_df.empty:
                        em_df = em_df[em_df["trading_date"].isin(remaining)].copy()
                        if not em_df.empty:
                            em_df["raw_ref"] = f"collect_daily:eastmoney:{code}:{min(remaining)}_{max(remaining)}"
                            added_frames.append(em_df)
                            sources_used.append(f"eastmoney({len(em_df)})")
                            remaining -= set(em_df["trading_date"])
                except Exception as exc:
                    sources_used.append(f"em_err:{type(exc).__name__}")

            # 3) 新浪 K 线兜底
            if remaining:
                try:
                    sn_df = _fetch_index_fallback_sina(code, datalen=max(60, len(expected)))
                    if not sn_df.empty:
                        sn_df = sn_df[sn_df["trading_date"].isin(remaining)].copy()
                        if not sn_df.empty:
                            sn_df["raw_ref"] = f"collect_daily:sina:{code}:{min(remaining)}_{max(remaining)}"
                            added_frames.append(sn_df)
                            sources_used.append(f"sina({len(sn_df)})")
                            remaining -= set(sn_df["trading_date"])
                except Exception as exc:
                    sources_used.append(f"sina_err:{type(exc).__name__}")

            if added_frames:
                new_df = pd.concat(added_frames, ignore_index=True)
                new_df["code"] = code
                new_df["available_at"] = new_df["trading_date"].map(_session_close_utc)
                for field in ("open", "high", "low", "close", "volume", "amount", "pe_ttm"):
                    new_df[field] = pd.to_numeric(new_df[field], errors="coerce")
                new_df = new_df[INDEX_DAILY_COLUMNS]
                merged = pd.concat([existing_all, new_df], ignore_index=True) if not existing_all.empty else new_df
                merged = merged.drop_duplicates(["code", "trading_date"], keep="last")
                merged = merged.sort_values(["code", "trading_date"]).reset_index(drop=True)
                _atomic_write_parquet(merged, yr_path, schema=idx_schema)
                existing_all = merged

            if remaining:
                raise RuntimeError(
                    f"指数 {code} 补齐后仍缺失 {len(remaining)} 个交易日: "
                    f"{sorted(str(d) for d in remaining)[:5]} (尝试源: {sources_used})"
                )

        final_code = existing_all[existing_all["code"] == code]
        summary_rows.append({
            "code": code,
            "missing_before": len(missing),
            "added": sum(len(f) for f in added_frames),
            "removed_non_trading": removed_non_trading,
            "max_date": str(final_code["trading_date"].max()) if not final_code.empty else None,
            "sources": ",".join(sources_used) if sources_used else "up_to_date",
        })
    return pd.DataFrame(summary_rows)


def task_index_daily(cfg: dict) -> Iterator[Item]:
    """核心宽基指数日线增量补齐（官方主源 + 东财/新浪兜底），直接落 std/index_daily。"""
    std_root = Path(cfg.get("std_root", r"N:/投资系统/数据/std"))
    codes = list(cfg.get("index_daily_codes", ["000300", "000905", "000852", "000016", "399006"]))
    yield Item(
        key=f"index_daily:{','.join(codes)}",
        func=lambda: update_index_daily(std_root, codes),
        params={"codes": codes, "std_root": str(std_root)},
        source="std.index_daily",
        sleep=0.5,
    )


# --------------------------------------------------------------- 跨资产日更（REITs / 商品LOF / 国内期货主连）
def _fetch_tdx_bars_since(q, mkt: int, code: str, min_day) -> pd.DataFrame:
    parts = []
    offset = 0
    while True:
        part = pd.DataFrame(q.get_security_bars(9, mkt, code, offset, 800))
        if part.empty:
            break
        parts.append(part)
        earliest = pd.to_datetime(part["datetime"]).min().date()
        if earliest <= min_day or len(part) < 800:
            break
        offset += 800
        time.sleep(0.05)
    if not parts:
        return pd.DataFrame()
    raw = pd.concat(parts, ignore_index=True)
    raw["trading_date"] = pd.to_datetime(raw["datetime"]).dt.date
    raw = raw[raw["trading_date"] >= min_day].drop_duplicates("trading_date").sort_values("trading_date")
    return pd.DataFrame({
        "code": code,
        "trading_date": raw["trading_date"],
        "open": raw["open"].astype(float),
        "high": raw["high"].astype(float),
        "low": raw["low"].astype(float),
        "close": raw["close"].astype(float),
        "volume": (raw["vol"].astype(float) * 100).astype("int64"),
        "amount": raw["amount"].astype(float),
        "source": "tdx",
        "fetched_at": datetime.now(timezone.utc),
    })


def update_other_assets(std_root: Path, end_day=None) -> pd.DataFrame:
    """每日增量更新 std/other_assets（REITs / 商品与跨境 LOF / 21 个国内期货主连 + manifest.json）。"""
    import akshare as ak
    import pyarrow as pa
    from datetime import date

    sys_root = HERE.parent
    if str(sys_root) not in sys.path:
        sys.path.insert(0, str(sys_root))
    from invest.platform.marketdata import tdx  # noqa: E402

    out_root = std_root / "other_assets"
    out_root.mkdir(parents=True, exist_ok=True)
    now_bj = _bj_now()
    today_bj = end_day or (now_bj.date() if (now_bj.hour, now_bj.minute) >= (15, 5) else (now_bj.date() - timedelta(days=1)))
    summary_rows = []
    manifest = {}
    manifest_path = out_root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    lof_schema = pa.schema([
        ("code", pa.large_string()), ("trading_date", pa.date32()),
        ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()),
        ("volume", pa.int64()), ("amount", pa.float64()),
        ("source", pa.large_string()), ("fetched_at", pa.timestamp("us", tz="UTC")),
        ("name", pa.large_string()), ("category", pa.large_string()),
    ])
    reit_schema = pa.schema([
        ("code", pa.large_string()), ("trading_date", pa.date32()),
        ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()),
        ("volume", pa.int64()), ("amount", pa.float64()),
        ("source", pa.large_string()), ("fetched_at", pa.timestamp("us", tz="UTC")),
        ("name", pa.large_string()),
    ])
    fut_schema = pa.schema([
        ("symbol", pa.large_string()), ("name", pa.large_string()), ("category", pa.large_string()),
        ("trading_date", pa.date32()),
        ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()),
        ("volume", pa.int64()), ("open_interest", pa.int64()),
    ])

    # 1) REITs 与商品/跨境 LOF（通达信增量）
    lof_path = out_root / "commodity_lofs.parquet"
    reit_path = out_root / "reits.parquet"
    old_lof = pd.read_parquet(lof_path) if lof_path.exists() else pd.DataFrame()
    old_reit = pd.read_parquet(reit_path) if reit_path.exists() else pd.DataFrame()

    reit_map = {c: (mkt, nm) for c, mkt, nm in FALLBACK_REITS}
    if not old_reit.empty:
        for r in old_reit[["code", "name"]].drop_duplicates().itertuples(index=False):
            c = str(r.code).zfill(6)
            reit_map.setdefault(c, (1 if c.startswith("508") else 0, str(r.name)))
    try:
        rdf = ak.reits_realtime_em()
        for r in rdf.itertuples():
            c = str(getattr(r, "代码", "")).zfill(6)
            n = str(getattr(r, "名称", ""))
            if c.startswith("508"):
                reit_map[c] = (1, n)
            elif c.startswith("180"):
                reit_map[c] = (0, n)
    except Exception:
        pass

    q = tdx.open_client()
    new_lofs, new_reits = [], []
    try:
        lof_last = old_lof.groupby("code")["trading_date"].max().to_dict() if not old_lof.empty else {}
        for code, mkt, name, cat in OTHER_LOFS:
            last_d = lof_last.get(code)
            min_d = (last_d - timedelta(days=5)) if last_d else date(2012, 1, 1)
            df = _fetch_tdx_bars_since(q, mkt, code, min_d)
            if not df.empty:
                df = df[df["trading_date"] <= today_bj].copy()
                df["name"] = name
                df["category"] = cat
                new_lofs.append(df)

        reit_last = old_reit.groupby("code")["trading_date"].max().to_dict() if not old_reit.empty else {}
        for code, (mkt, name) in sorted(reit_map.items()):
            last_d = reit_last.get(code)
            min_d = (last_d - timedelta(days=5)) if last_d else date(2021, 1, 1)
            df = _fetch_tdx_bars_since(q, mkt, code, min_d)
            if not df.empty:
                df = df[df["trading_date"] <= today_bj].copy()
                df["name"] = name
                new_reits.append(df)
    finally:
        q.disconnect()

    if new_lofs:
        merged_lof = pd.concat([old_lof, *new_lofs], ignore_index=True) if not old_lof.empty else pd.concat(new_lofs, ignore_index=True)
        merged_lof = merged_lof.drop_duplicates(["code", "trading_date"], keep="last").sort_values(["code", "trading_date"]).reset_index(drop=True)
        _atomic_write_parquet(merged_lof, lof_path, schema=lof_schema)
        manifest["commodity_lofs"] = {
            "assets": int(merged_lof["code"].nunique()),
            "rows": len(merged_lof),
            "min": str(merged_lof["trading_date"].min()),
            "max": str(merged_lof["trading_date"].max()),
        }
        summary_rows.append({"dataset": "commodity_lofs", **manifest["commodity_lofs"], "added": len(merged_lof) - len(old_lof)})

    if new_reits:
        merged_reit = pd.concat([old_reit, *new_reits], ignore_index=True) if not old_reit.empty else pd.concat(new_reits, ignore_index=True)
        merged_reit = merged_reit.drop_duplicates(["code", "trading_date"], keep="last").sort_values(["code", "trading_date"]).reset_index(drop=True)
        _atomic_write_parquet(merged_reit, reit_path, schema=reit_schema)
        manifest["reits"] = {
            "assets": int(merged_reit["code"].nunique()),
            "rows": len(merged_reit),
            "min": str(merged_reit["trading_date"].min()),
            "max": str(merged_reit["trading_date"].max()),
        }
        summary_rows.append({"dataset": "reits", **manifest["reits"], "added": len(merged_reit) - len(old_reit)})

    # 2) 国内 21 个期货主连（新浪增量）
    fut_path = out_root / "futures_main.parquet"
    old_fut = pd.read_parquet(fut_path) if fut_path.exists() else pd.DataFrame()
    fut_last = old_fut.groupby("symbol")["trading_date"].max().to_dict() if not old_fut.empty else {}
    new_futs = []
    end_str = today_bj.strftime("%Y%m%d")
    for sym, name, cat in FUTURES_MAIN_CONTRACTS:
        last_d = fut_last.get(sym)
        start_d = (last_d - timedelta(days=7)) if last_d else date(2010, 1, 1)
        df = ak.futures_main_sina(symbol=sym, start_date=start_d.strftime("%Y%m%d"), end_date=end_str)
        if df is not None and not df.empty:
            df = df.rename(columns={
                "日期": "trading_date", "开盘价": "open", "最高价": "high",
                "最低价": "low", "收盘价": "close", "成交量": "volume", "持仓量": "open_interest",
            })
            df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.date
            df = df[df["trading_date"] <= today_bj].copy()
            df["symbol"] = sym
            df["name"] = name
            df["category"] = cat
            for col in ("open", "high", "low", "close"):
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            for col in ("volume", "open_interest"):
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64")
            new_futs.append(df[["symbol", "name", "category", "trading_date", "open", "high", "low", "close", "volume", "open_interest"]])
        time.sleep(0.15)

    if new_futs:
        merged_fut = pd.concat([old_fut, *new_futs], ignore_index=True) if not old_fut.empty else pd.concat(new_futs, ignore_index=True)
        merged_fut = merged_fut.drop_duplicates(["symbol", "trading_date"], keep="last").sort_values(["symbol", "trading_date"]).reset_index(drop=True)
        _atomic_write_parquet(merged_fut, fut_path, schema=fut_schema)
        manifest["futures_main"] = {
            "assets": int(merged_fut["symbol"].nunique()),
            "rows": len(merged_fut),
            "min": str(merged_fut["trading_date"].min()),
            "max": str(merged_fut["trading_date"].max()),
        }
        summary_rows.append({"dataset": "futures_main", **manifest["futures_main"], "added": len(merged_fut) - len(old_fut)})

    manifest.setdefault("global_indices", {})
    manifest["updated_at_bj"] = _bj_now().strftime("%Y-%m-%d %H:%M:%S")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return pd.DataFrame(summary_rows)


def task_other_assets(cfg: dict) -> Iterator[Item]:
    """跨资产日线增量更新（REITs / 商品与跨境 LOF / 21 国内期货主连），直接落 std/other_assets。"""
    std_root = Path(cfg.get("std_root", r"N:/投资系统/数据/std"))
    yield Item(
        key="other_assets:reits+lofs+futures",
        func=lambda: update_other_assets(std_root),
        params={"std_root": str(std_root)},
        source="std.other_assets",
        sleep=0.5,
    )


TASKS: dict[str, Callable[[dict], Iterator[Item]]] = {
    "index_cons": task_index_cons,
    "index_daily": task_index_daily,
    "other_assets": task_other_assets,
    "concept_cons": task_concept_cons,
    "industry_cons": task_industry_cons,
    "sw_level_info": task_sw_level_info,
    "sw_cons": task_sw_cons,
    "etf_spot": task_etf_spot,
    "spot_tx": task_spot_tx,
    "minute": task_minute,
    "fund_flow": task_fund_flow,
    "news": task_news,
}


# --------------------------------------------------------------- 驱动
def run(cfg: dict, only: list[str] | None, dry_run: bool, limit: int | None, force: bool = False) -> int:
    now_bj = _bj_now()
    if not dry_run and not force and (now_bj.hour, now_bj.minute) < (15, 5):
        intraday_only = only is not None and set(only).issubset({"index_daily", "other_assets"})
        if not intraday_only:
            print(
                f"收盘门禁拦截：当前北京时间 {now_bj:%Y-%m-%d %H:%M:%S} 早于 15:05，"
                "拒绝盘中执行全量日采集（手工调试请传 --force 或 --dry-run）"
            )
            return 3
    run_id = now_bj.strftime("%Y%m%dT%H%M%S") + "+0800"
    started = now_bj
    names = [t for t in TASKS if (only is None or t in only) and cfg["tasks"].get(t, True)]
    if not names:
        print(f"没有要跑的任务（only={only}）")
        return 2

    stats: list[TaskStat] = []
    print(f"== 运行 {run_id}  任务={names}  dry_run={dry_run}")

    for tname in names:
        stat = TaskStat(task=tname)
        t0 = time.time()

        if dry_run:
            try:
                items = list(TASKS[tname](cfg))
            except Exception as e:  # noqa: BLE001  连清单都拿不到（接口挂了）
                stat.failed += 1
                stat.errors.append({"key": "<清单>", "error": f"{type(e).__name__}: {e}",
                                    "traceback": traceback.format_exc()[-800:]})
                print(f"[{tname}] 清单失败：{type(e).__name__}: {e}")
            else:
                stat.total_planned = len(items)
                print(f"[{tname}] 计划 {len(items)} 个子项：{[i.key for i in items][:5]}...")
            stat.seconds = round(time.time() - t0, 1)
            stats.append(stat)
            continue

        consecutive_fail = 0
        planned = 0
        gen = TASKS[tname](cfg)  # 生成器：每 yield 一个就采一个，不预取全部（省内存/省请求）
        while True:
            try:
                item = next(gen)
            except StopIteration:
                break
            except Exception as e:  # 生成器内部（清单/成分接口）抛错
                stat.failed += 1
                stat.errors.append({"key": "<清单>", "error": f"{type(e).__name__}: {e}",
                                    "traceback": traceback.format_exc()[-800:]})
                print(f"[{tname}] 清单失败：{type(e).__name__}: {e}")
                break
            planned += 1
            if limit and planned > limit:
                break
            cap = RawSession()
            ts = time.time()
            try:
                with cap:
                    res = item.func()
                rows = len(res) if isinstance(res, pd.DataFrame) else None
                recs = cap.save(
                    source=item.source,
                    params=item.params,
                    row_count=rows,
                    status="ok",
                    parser=item.parser,
                    df=res if isinstance(res, pd.DataFrame) and not cap.responses else None,
                )
                stat.ok += 1
                consecutive_fail = 0
                print(f"  ok  {item.key}  rows={rows}  {time.time() - ts:.1f}s  -> {Path(recs[0]['path']).name}")
            except Exception as e:  # noqa: BLE001
                stat.failed += 1
                consecutive_fail += 1
                err = f"{type(e).__name__}: {e}"
                stat.errors.append({"key": item.key, "error": err, "traceback": traceback.format_exc()[-800:]})
                try:
                    cap.save(
                        source=item.source,
                        params=item.params,
                        row_count=0,
                        status="error",
                        error=err,
                        parser=item.parser,
                        df=pd.DataFrame({"_traceback": [traceback.format_exc()]}) if not cap.responses else None,
                    )
                except Exception as e2:  # 连 raw 都写不下去，必须喊出来
                    print(f"  !! raw 写入也失败：{type(e2).__name__}: {e2}")
                print(f"  FAIL {item.key}: {err}")
                if consecutive_fail >= 2:
                    stat.aborted = True
                    stat.abort_reason = f"连续 {consecutive_fail} 次失败，中止该任务剩余子项（最后一个错误：{err}）"
                    print(f"  ABORT [{tname}] {stat.abort_reason}")
                    break
            time.sleep(item.sleep if item.sleep is not None else cfg["interval_sec"])

        stat.total_planned = planned
        stat.seconds = round(time.time() - t0, 1)
        stats.append(stat)
        print(f"[{tname}] ok={stat.ok} failed={stat.failed} 计划={planned} {stat.seconds}s"
              + (f" 已中止：{stat.abort_reason}" if stat.aborted else ""))

    finished = _bj_now()
    total_ok = sum(s.ok for s in stats)
    total_fail = sum(s.failed for s in stats)
    record = {
        "run_id": run_id,
        "started_at_bj": started.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_at_bj": finished.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": round((finished - started).total_seconds(), 1),
        "dry_run": dry_run,
        "tasks": [s.to_dict() for s in stats],
        "totals": {"ok": total_ok, "failed": total_fail, "tasks": len(stats),
                   "aborted_tasks": [s.task for s in stats if s.aborted]},
        "config_used": {k: v for k, v in cfg.items() if k != "tasks"},
        "tasks_enabled": {k: v for k, v in cfg["tasks"].items()},
    }
    if not dry_run:
        out = Path(cfg["runlog_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / f"run_{run_id}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (out / "run_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "run_id": run_id, "started_at_bj": record["started_at_bj"],
                "finished_at_bj": record["finished_at_bj"], "duration_sec": record["duration_sec"],
                "ok": total_ok, "failed": total_fail,
                "per_task": {s.task: {"ok": s.ok, "failed": s.failed, "aborted": s.aborted} for s in stats},
            }, ensure_ascii=False) + "\n")
        print(f"\n运行记录：{out / f'run_{run_id}.json'}")

    print(f"总计 ok={total_ok} failed={total_fail}  用时 {record['duration_sec']}s")
    return 0 if total_fail == 0 or dry_run else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="逗号分隔的任务名")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="每个任务最多采多少个子项（试跑用）")
    ap.add_argument("--force", action="store_true", help="跳过北京时间 15:05 收盘门禁（仅手工调试用）")
    args = ap.parse_args()
    cfg = load_config()
    only = [x for x in args.only.split(",") if x] if args.only else None
    return run(cfg, only, args.dry_run, args.limit, force=args.force)


if __name__ == "__main__":
    sys.exit(main())
