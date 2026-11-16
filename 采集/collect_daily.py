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
    "interval_sec": 1.5,
    "em_interval_sec": 3.0,
    "timeout_sec": 60,
    "hs300_index": "000300",
    "extra_indexes": ["000905", "000016"],
    "etfs": ["510300", "510500"],
    "symbol_limit": 20,
    "minute_periods": ["1", "5"],
    "sw_levels": ["一级", "二级", "三级"],
    "sw_board_limit": 6,
    "concept_limit": 10,
    "industry_limit": 8,
    "tasks": {
        "index_cons": True,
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
        cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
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

    for lv in cfg["sw_levels"]:
        fn = {"一级": ak.index_first_info_sw, "二级": ak.index_second_info_sw, "三级": ak.index_third_info_sw}[lv]
        yield Item(f"sw_info:{lv}", fn, {"level": lv}, f"sw.index_{lv}_info_sw")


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
    """1 分钟 / 5 分钟 K 线：新浪只留最近约 1970 根，东财也只给滚动窗口，过期就没了。"""
    import akshare as ak

    syms = _symbols(cfg)
    for p in cfg["minute_periods"]:
        for s in syms:
            yield Item(
                key=f"min_em:{s}:{p}",
                func=lambda sy=s, pp=p: ak.stock_zh_a_hist_min_em(
                    symbol=sy,
                    start_date=(_bj_now() - timedelta(days=40)).strftime("%Y-%m-%d 09:30:00"),
                    end_date=_bj_now().strftime("%Y-%m-%d 15:00:00"),
                    period=pp,
                    adjust="",
                ),
                params={"symbol": s, "period": p},
                source="eastmoney.stock_zh_a_hist_min_em",
                sleep=cfg["em_interval_sec"],
            )
        for e in cfg.get("etfs", []):
            yield Item(
                key=f"min_etf:{e}:{p}",
                func=lambda ee=e, pp=p: ak.fund_etf_hist_min_em(
                    symbol=ee,
                    start_date=(_bj_now() - timedelta(days=40)).strftime("%Y-%m-%d 09:30:00"),
                    end_date=_bj_now().strftime("%Y-%m-%d 15:00:00"),
                    period=pp,
                    adjust="",
                ),
                params={"symbol": e, "period": p},
                source="eastmoney.fund_etf_hist_min_em",
                sleep=cfg["em_interval_sec"],
            )


def task_fund_flow(cfg: dict) -> Iterator[Item]:
    """个股资金流（东财）：只有最近一段，历史不补。"""
    import akshare as ak

    for s in _symbols(cfg):
        mk = "sh" if s.startswith(("6", "5", "9")) else "sz"
        yield Item(
            key=f"fund_flow:{s}",
            func=lambda sy=s, m=mk: ak.stock_fund_flow_individual_hist_em(stock=sy, market=m),
            params={"stock": s, "market": mk},
            source="eastmoney.stock_fund_flow_individual_hist_em",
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


TASKS: dict[str, Callable[[dict], Iterator[Item]]] = {
    "index_cons": task_index_cons,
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
def run(cfg: dict, only: list[str] | None, dry_run: bool, limit: int | None) -> int:
    run_id = _bj_now().strftime("%Y%m%dT%H%M%S") + "+0800"
    started = _bj_now()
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
    args = ap.parse_args()
    cfg = load_config()
    only = [x for x in args.only.split(",") if x] if args.only else None
    return run(cfg, only, args.dry_run, args.limit)


if __name__ == "__main__":
    sys.exit(main())
