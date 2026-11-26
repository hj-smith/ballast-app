"""VAL-3：中债全期限收益率与东财对照，原文保存、日期级 B1 可见。"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from io import StringIO
import subprocess
from time import monotonic, sleep

import pandas as pd
import requests

from invest.platform.persistence.files import write_parquet
from invest.platform.calendar import available_at
from invest.platform.persistence.raw import write_http_bytes
from invest.platform.runtime.paths import STD_ROOT

ROOT = STD_ROOT / "treasury_yield"
TENORS = {"3月": "3M", "6月": "6M", "1年": "1Y", "3年": "3Y",
          "5年": "5Y", "7年": "7Y", "10年": "10Y", "30年": "30Y"}
_LAST_REQUEST: dict[str, float] = {}


def _get(source, dataset, url, params=None, interval=1.0, download_method="requests"):
    elapsed = monotonic() - _LAST_REQUEST.get(source, 0.0)
    sleep(max(0.0, interval - elapsed))
    requested = datetime.now(timezone.utc)
    _LAST_REQUEST[source] = monotonic()
    if download_method == "curl":
        prepared = requests.Request("GET", url, params=params).prepare()
        result = subprocess.run(["curl.exe", "--location", "--fail-with-body", "--max-time", "60",
                                 "--silent", "--show-error", "--include", prepared.url],
                                capture_output=True, check=True)
        header, content = result.stdout.split(b"\r\n\r\n", 1)
        # 解析重定向后的最终响应头；原始实体字节仍经统一入口保存。
        while content.startswith(b"HTTP/"):
            header, content = content.split(b"\r\n\r\n", 1)
        response = requests.Response()
        response.status_code = int(header.splitlines()[0].split()[1])
        response._content = content
        response.encoding = "utf-8"
        response.headers = requests.structures.CaseInsensitiveDict(
            line.decode("latin1").split(": ", 1) for line in header.splitlines()[1:] if b": " in line)
    else:
        response = requests.get(url, params=params, timeout=60 if source == "damodaran" else 30)
    raw = write_http_bytes(source, dataset, url,
                           {**(params or {}), "download_method": download_method,
                            "http_last_modified": response.headers.get("Last-Modified")}, response.content,
                           requested, response.status_code)
    response.raise_for_status()
    return response, str(raw)


def _save(root, frame, keys):
    if frame.empty:
        return
    for year, part in frame.groupby(frame["trading_date"].map(lambda d: d.year)):
        path = root / f"year={year}" / "part-000.parquet"
        if path.exists():
            part = pd.concat([pd.read_parquet(path), part], ignore_index=True)
        part = part.drop_duplicates(keys, keep="last").sort_values(keys)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(part, path)


def _load(root, start, end):
    paths = [root / f"year={year}" / "part-000.parquet"
             for year in range(start.year, end.year + 1)]
    frames = [pd.read_parquet(path) for path in paths if path.exists()]
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    return frame[(frame.trading_date >= start) & (frame.trading_date <= end)].copy()


def _as_of(value):
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc)
    return datetime.combine(value, time(9, 30), timezone(timedelta(hours=8)))


def ingest_treasury_yield(start: date, end: date) -> dict:
    """按年请求中债（单请求不足一年）；重跑覆盖业务键，实现增量补齐。"""
    blocks = []
    cursor = start
    while cursor <= end:
        stop = min(end, cursor + timedelta(days=364))
        response, raw = _get(
            "chinabond", "treasury_yield",
            "https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/historyQuery",
            {"startDate": cursor.isoformat(), "endDate": stop.isoformat(),
             "gjqx": "0", "qxId": "ycqx", "locale": "cn_ZH"}, 2.0)
        table = pd.read_html(StringIO(response.text.replace("&nbsp", "")), header=0)[1]
        table["日期"] = pd.to_datetime(table["日期"]).dt.date
        rows = []
        for record in table.to_dict("records"):
            if "国债收益率" not in str(record["曲线名称"]):
                continue
            for column, tenor in TENORS.items():
                value = pd.to_numeric(record[column], errors="coerce")
                if pd.notna(value):
                    rows.append({"trading_date": record["日期"], "curve": record["曲线名称"],
                                 "tenor": tenor, "value": Decimal(str(record[column])) / 100,
                                 "unit": "RATIO", "source": "chinabond",
                                 "available_at": available_at("SSE", record["日期"]), "raw_ref": raw})
        frame = pd.DataFrame(rows)
        _save(ROOT, frame, ["trading_date", "curve", "tenor", "source"])
        blocks.append(frame)
        cursor = stop + timedelta(days=1)
    return {"rows": sum(map(len, blocks)), "start": start, "end": end}


def ingest_treasury_check(start: date, end: date) -> pd.DataFrame:
    """东财按页限速六秒；只留中国 2/5/10/30 年，原始返回完整存 raw。"""
    blocks = []
    page = 1
    while True:
        response, raw = _get("eastmoney", "treasury_yield",
            "https://datacenter.eastmoney.com/api/data/get",
            {"type": "RPTA_WEB_TREASURYYIELD", "sty": "ALL",
             "st": "SOLAR_DATE", "sr": "-1", "p": page,
             "ps": 500, "filter": f"(SOLAR_DATE>='{start}')(SOLAR_DATE<='{end}')"}, 6.0)
        result = response.json()["result"]
        if not result or not result.get("data"):
            break
        rows = []
        fields = {"2Y": "EMM00588704", "5Y": "EMM00166462",
                  "10Y": "EMM00166466", "30Y": "EMM00166469"}
        for record in result["data"]:
            day = date.fromisoformat(record["SOLAR_DATE"][:10])
            for tenor, field in fields.items():
                if record[field] is not None:
                    rows.append({"trading_date": day, "curve": "中国国债收益率", "tenor": tenor,
                                 "value": Decimal(str(record[field])) / 100, "unit": "RATIO",
                                 "source": "eastmoney", "available_at": available_at("SSE", day),
                                 "raw_ref": raw})
        blocks.append(pd.DataFrame(rows))
        if page >= result["pages"]:
            break
        page += 1
    frame = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
    _save(ROOT, frame, ["trading_date", "curve", "tenor", "source"])
    return frame


def treasury_yield(as_of, tenor="10Y") -> dict:
    """取 as_of 时点已可见的最近中债值；日期参数表示北京时间当日开盘。"""
    instant = _as_of(as_of)
    frame = _load(ROOT, date(2015, 1, 1), instant.date())
    if not frame.empty:
        frame = frame[(frame.source == "chinabond") & (frame.tenor == tenor)
                      & (frame.available_at <= instant)].sort_values("trading_date")
    if frame.empty:
        return {"value": None, "trading_date": None, "source": "chinabond", "tenor": tenor}
    row = frame.iloc[-1].to_dict()
    row["value"] = Decimal(str(row["value"]))
    return row
