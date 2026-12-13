"""ETF 权威拆分与分红事件表及总回报序列构造（P0-B）。

数据源：新浪基金分红与折算接口 `FdFundService.getJJFHAll`（同时提供场内除权日 `cqcxr_cn`、
份额折算系数 `radio_val` 与每十份分红 `sqhlmsf`），结合 `securities.parquet` 上市日过滤
上市前初始折算，落盘 `N:\\投资系统\\数据\\std\\etf_actions\\actions.parquet`。

权威反例校验（513100 纳指 ETF）：
- 2022-01-13 折算登记/基准日，2022-01-14 复牌日 1 拆 5（`split_ratio=5.0`）；
- 前收 5.192，复牌收盘 1.015，持有者真实总回报 = `5.0 * 1.015 / 5.192 - 1 = -2.2535%`。
"""
from __future__ import annotations

import os
import time
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from invest.platform.persistence.raw import write_http_bytes
from invest.platform.runtime.paths import STD_ROOT

ETF_ACTIONS_ROOT = STD_ROOT / "etf_actions"
ETF_ACTIONS_PATH = ETF_ACTIONS_ROOT / "actions.parquet"
SINA_ETF_URL = "https://stock.finance.sina.com.cn/fundInfo/api/openapi.php/FdFundService.getJJFHAll"

CORE_ETF_CODES: tuple[str, ...] = (
    # 核心跨资产 16 只 ETF
    "510880", "510300", "159920", "513100", "513500", "513030", "513520", "518880",
    "159985", "159980", "159981", "511010", "511260", "511220", "511380", "511880",
    # 实证与常用宽基补充
    "512890", "510500",
    # 生产同源美股 QDII / 黄金 / 30Y 国债 / 短融候选池（补齐 159941 1拆4、159934/518800 折算与 511090/511130 分红）
    "159941", "513110", "513300", "513650", "159612", "159655",
    "159934", "159937", "518800", "511090", "511130", "511360",
)

ACTION_COLUMNS = [
    "code", "event_type", "record_date", "change_date", "ex_date", "resume_date", "pay_date",
    "split_ratio", "cash_div", "rounding_mode", "source",
]

ACTION_SCHEMA = pa.schema([
    ("code", pa.large_string()),
    ("event_type", pa.large_string()),
    ("record_date", pa.date32()),
    ("change_date", pa.date32()),
    ("ex_date", pa.date32()),
    ("resume_date", pa.date32()),
    ("pay_date", pa.date32()),
    ("split_ratio", pa.float64()),
    ("cash_div", pa.float64()),
    ("rounding_mode", pa.large_string()),
    ("source", pa.large_string()),
])

# 交易所/基金公司正式折算公告精确口径（含登记日、变更日、复牌日、完整比例与零碎份额取整规则）
ETF_SPLIT_OVERRIDES: dict[tuple[str, date], dict] = {
    ("510500", date(2015, 4, 15)): {
        "record_date": date(2015, 4, 13),
        "change_date": date(2015, 4, 14),
        "ex_date": date(2015, 4, 15),
        "resume_date": date(2015, 4, 15),
        "split_ratio": 0.28032483,
        "rounding_mode": "floor",
        "source": "sse:510500_20150415_2",
    },
    ("510500", date(2022, 8, 29)): {
        "record_date": date(2022, 8, 26),
        "change_date": date(2022, 8, 26),
        "ex_date": date(2022, 8, 29),
        "resume_date": date(2022, 8, 29),
        "split_ratio": 1.14539,
        "rounding_mode": "ceil",
        "source": "sse:510500_20220823_1",
    },
}


def apply_etf_split_shares(shares: int, split_ratio: float, rounding_mode: str = "floor") -> int:
    """按官方公告折算比例与取整规则（floor 舍去 / ceil 进位）精确计算折算后份数。"""
    if shares < 0:
        raise ValueError(f"shares 不能为负：{shares}")
    if split_ratio <= 0:
        raise ValueError(f"split_ratio 必须 > 0：{split_ratio}")
    mode = (rounding_mode or "floor").strip().lower()
    if mode not in ("floor", "ceil"):
        raise ValueError(f"不支持的 rounding_mode：{rounding_mode!r}")
    exact = Decimal(str(shares)) * Decimal(str(split_ratio))
    rounding = ROUND_FLOOR if mode == "floor" else ROUND_CEILING
    return int(exact.to_integral_value(rounding=rounding))


def _to_date(val) -> date | None:
    if val is None or pd.isna(val) or str(val).strip() in ("", "--", "None", "nan"):
        return None
    return pd.Timestamp(val).date()


def _atomic_write_actions(df: pd.DataFrame, path: Path = ETF_ACTIONS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    work = df[ACTION_COLUMNS].copy()
    for col in ("record_date", "change_date", "ex_date", "resume_date", "pay_date"):
        work[col] = work[col].map(_to_date)
    work["split_ratio"] = pd.to_numeric(work["split_ratio"], errors="coerce").astype("float64")
    work["cash_div"] = pd.to_numeric(work["cash_div"], errors="coerce").astype("float64")
    for col in ("code", "event_type", "rounding_mode", "source"):
        work[col] = work[col].fillna("").astype(str)
    table = pa.Table.from_pandas(work, schema=ACTION_SCHEMA, preserve_index=False)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def fetch_etf_actions_from_sina(
    codes: tuple[str, ...] | list[str] = CORE_ETF_CODES,
    *,
    pause_seconds: float = 0.25,
) -> pd.DataFrame:
    """从新浪 FdFundService.getJJFHAll 拉取 ETF 全部拆分与分红事件，过滤上市前初始折算。"""
    sec = pd.read_parquet(STD_ROOT / "securities" / "securities.parquet", columns=["code", "instrument_type", "list_date"])
    etf_sec = sec[sec["instrument_type"] == "ETF"].drop_duplicates("code")
    list_dates = {
        str(r.code).zfill(6): _to_date(r.list_date)
        for r in etf_sec.itertuples(index=False)
    }

    session = requests.Session()
    rows: list[dict] = []
    for raw_code in codes:
        code = str(raw_code).zfill(6)
        list_d = list_dates.get(code)
        requested_at = datetime.now(timezone.utc)
        resp = session.get(SINA_ETF_URL, params={"symbol": code}, timeout=30)
        write_http_bytes("sina", "etf_actions_getJJFHAll", SINA_ETF_URL, {"symbol": code},
                         resp.content, requested_at, resp.status_code)
        resp.raise_for_status()
        data = (resp.json().get("result") or {}).get("data")
        if not isinstance(data, dict):
            raise ValueError(f"新浪 ETF {code} 分红折算返回缺少数据对象")

        # 1) 份额拆分 / 折算 (cf)
        for item in data.get("cf") or []:
            ex_d = _to_date(item.get("cqcxr_cn") or item.get("cqcxr_cw"))
            rec_d = _to_date(item.get("cqcxr_cw"))
            ratio = float(item["radio_val"]) if item.get("radio_val") not in (None, "") else None
            if ex_d is None or ratio is None or ratio <= 0:
                continue
            # 排除上市日及之前的成立初始份额折算（如 510300/510880/511010/511220/511880 上市前 0.01/0.37 折算）
            if list_d is not None and ex_d <= list_d:
                continue
            if abs(ratio - 1.0) <= 1e-9:
                continue
            ov = ETF_SPLIT_OVERRIDES.get((code, ex_d))
            if ov:
                rows.append({
                    "code": code,
                    "event_type": "SPLIT",
                    "record_date": ov["record_date"],
                    "change_date": ov["change_date"],
                    "ex_date": ov["ex_date"],
                    "resume_date": ov["resume_date"],
                    "pay_date": ov["resume_date"],
                    "split_ratio": ov["split_ratio"],
                    "cash_div": 0.0,
                    "rounding_mode": ov["rounding_mode"],
                    "source": ov["source"],
                })
            else:
                rows.append({
                    "code": code,
                    "event_type": "SPLIT",
                    "record_date": rec_d or ex_d,
                    "change_date": rec_d or ex_d,
                    "ex_date": ex_d,
                    "resume_date": ex_d,
                    "pay_date": ex_d,
                    "split_ratio": ratio,
                    "cash_div": 0.0,
                    "rounding_mode": "floor",
                    "source": "sina:FdFundService.getJJFHAll",
                })

        # 2) 现金分红 (fh)：每十份派息除 10 得每份分红
        for item in data.get("fh") or []:
            ex_d = _to_date(item.get("cqcxr_cn") or item.get("cqcxr_cw"))
            rec_d = _to_date(item.get("qydjr"))
            pay_d = _to_date(item.get("hlffr_cn") or item.get("hlffr_cw"))
            raw_amt = item.get("sqhlmsf")
            cash_div = float(raw_amt) / 10.0 if raw_amt not in (None, "") else 0.0
            if ex_d is None or cash_div <= 0:
                continue
            if list_d is not None and ex_d <= list_d:
                continue
            rows.append({
                "code": code,
                "event_type": "DIVIDEND",
                "record_date": rec_d or ex_d,
                "change_date": ex_d,
                "ex_date": ex_d,
                "resume_date": ex_d,
                "pay_date": pay_d or ex_d,
                "split_ratio": 1.0,
                "cash_div": cash_div,
                "rounding_mode": "",
                "source": "sina:FdFundService.getJJFHAll",
            })

        if pause_seconds > 0:
            time.sleep(pause_seconds)

    df = pd.DataFrame(rows, columns=ACTION_COLUMNS)
    if not df.empty:
        df = df.drop_duplicates(["code", "event_type", "ex_date"], keep="last")
        df = df.sort_values(["code", "ex_date", "event_type"]).reset_index(drop=True)
    return df


def build_etf_actions_table(codes: tuple[str, ...] | list[str] = CORE_ETF_CODES) -> pd.DataFrame:
    """更新指定 ETF 的分红折算，保留本轮未请求的证券。"""
    df = fetch_etf_actions_from_sina(codes)
    combined = df
    if ETF_ACTIONS_PATH.exists():
        previous = pd.read_parquet(ETF_ACTIONS_PATH)
        requested = {str(code).zfill(6) for code in codes}
        combined = pd.concat([previous[~previous["code"].isin(requested)], df], ignore_index=True)
    _atomic_write_actions(combined.sort_values(["code", "ex_date", "event_type"]), ETF_ACTIONS_PATH)
    return df


def load_etf_actions(
    code: str | None = None,
    start: date | None = None,
    end: date | None = None,
    path: Path = ETF_ACTIONS_PATH,
) -> pd.DataFrame:
    """读取权威 ETF 拆分与分红事件表。"""
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在，请先运行 build_etf_actions_table()")
    df = pd.read_parquet(path)
    if code is not None:
        df = df[df["code"] == str(code).zfill(6)]
    if start is not None:
        df = df[df["ex_date"] >= start]
    if end is not None:
        df = df[df["ex_date"] <= end]
    return df.sort_values(["code", "ex_date", "event_type"]).reset_index(drop=True)


def build_etf_total_return_series(
    code: str,
    bars: pd.DataFrame,
    actions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """基于权威拆分/分红事件表构建 ETF 复权总回报序列。

    规则：
    - 除权/复牌日（映射到 >= ex_date 的首个交易日）真实持有人单日总回报：
        1 + R_t = (split_ratio_t * C_t + cash_div_t) / C_{t-1}
      （严格包含复牌/除息隔夜真实涨跌，绝不用旧收/复牌开盘反推拆股倍数。）
    - 普通交易日：1 + R_t = C_t / C_{t-1}
    - 返回含 `trading_date`, `close`, `split_ratio`, `cash_div`, `event_type`,
      `daily_return`, `cum_total_return`, `adj_close`, `adj_factor`（后复权净值基准与前复权对齐末日收盘均可换算；
      此处 `adj_close` 以末日收盘价为锚向回推，保证 `adj_close_t / adj_close_{t-1} - 1 == daily_return_t`
      且最新交易日 `adj_close == close`）。
    """
    code6 = str(code).zfill(6)
    if bars is None or bars.empty:
        return pd.DataFrame(columns=[
            "trading_date", "close", "split_ratio", "cash_div", "event_type",
            "daily_return", "cum_total_return", "adj_close", "adj_factor",
        ])

    df = bars.copy()
    date_col = "trading_date" if "trading_date" in df.columns else "date"
    df["trading_date"] = pd.to_datetime(df[date_col]).dt.date
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df[df["close"].notna() & (df["close"] > 0)].drop_duplicates("trading_date", keep="last")
    df = df.sort_values("trading_date").reset_index(drop=True)

    if actions is None:
        actions = load_etf_actions(code=code6) if ETF_ACTIONS_PATH.exists() else pd.DataFrame(columns=ACTION_COLUMNS)
    else:
        actions = actions[actions["code"] == code6].copy()

    n = len(df)
    dates_arr = df["trading_date"].tolist()
    close_arr = df["close"].to_numpy(dtype=float)

    split_arr = np.ones(n, dtype=float)
    cash_arr = np.zeros(n, dtype=float)
    event_labels: list[str] = [""] * n

    if not actions.empty and n > 0:
        for act in actions.itertuples(index=False):
            ex_d = _to_date(act.ex_date)
            if ex_d is None or ex_d <= dates_arr[0] or ex_d > dates_arr[-1]:
                continue
            # 停牌跨除权/拆分时，顺延到 >= ex_d 的首个有行情交易日生效
            idx = next((i for i, d in enumerate(dates_arr) if d >= ex_d), None)
            if idx is None or idx == 0:
                continue
            etype = str(act.event_type)
            sr = float(act.split_ratio) if pd.notna(act.split_ratio) and act.split_ratio > 0 else 1.0
            cd = float(act.cash_div) if pd.notna(act.cash_div) else 0.0
            if etype == "SPLIT":
                split_arr[idx] *= sr
            elif etype == "DIVIDEND":
                cash_arr[idx] += cd
            else:
                split_arr[idx] *= sr
                cash_arr[idx] += cd
            event_labels[idx] = f"{event_labels[idx]}+{etype}" if event_labels[idx] else etype

    daily_ret = np.zeros(n, dtype=float)
    for i in range(1, n):
        daily_ret[i] = (split_arr[i] * close_arr[i] + cash_arr[i]) / close_arr[i - 1] - 1.0

    cum_ret = np.cumprod(1.0 + daily_ret)
    # 以末日真实收盘价为基准构造后复权口径等效价格（保持每日总回报比例严格等于 daily_return）
    adj_close = close_arr[-1] * (cum_ret / cum_ret[-1])
    adj_factor = adj_close / close_arr

    out = df.copy()
    out["split_ratio"] = split_arr
    out["cash_div"] = cash_arr
    out["event_type"] = event_labels
    out["daily_return"] = daily_ret
    out["cum_total_return"] = cum_ret
    out["adj_close"] = adj_close
    out["adj_factor"] = adj_factor
    return out
