"""VAL-3：Damodaran 国别表原值，归档链接从官网读取，不猜文件名。"""
from __future__ import annotations

import re
from datetime import date, datetime, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from io import BytesIO
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup

from invest.platform.calendar import add_trading_days, available_at, session_open_utc
from invest.platform.runtime.paths import STD_ROOT
from .rates import _as_of, _get, _load, _save

ROOT = STD_ROOT / "equity_risk_premium"
COUNTRY_PAGE = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/ctryprem.html"
DATA_PAGE = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/data.html"
NOTES = ["总 ERP 已含国家溢价，不再另加 CRP",
         "掌门假设：美元口径的溢价与人民币 10 年国债相加（设计 §5.4 要求同币种，此处为近似，单列）"]


def _parse_workbook(content, source_url, raw_ref, last_modified, current):
    table = pd.read_excel(BytesIO(content), sheet_name="ERPs by country", header=None)
    header_position = table.index[table[0].eq("Country")][0]
    header = table.loc[header_position]
    china = table.loc[table[0].eq("China")].iloc[0]
    def field(label):
        return china[header.index[header.eq(label)][0]]
    mature_row = table[table[0].astype(str).str.contains(
        "risk premium for a mature equity market", case=False, regex=False)].iloc[0]
    mature = next(value for value in mature_row if isinstance(value, (int, float)) and pd.notna(value))
    dates = []
    for value in table.loc[:header_position - 1].to_numpy().ravel():
        if isinstance(value, (datetime, pd.Timestamp)):
            dates.append(value.date())
        elif isinstance(value, str):
            match = re.search(r"Updated\s+([A-Za-z]+\s+\d{1,2},?\s+\d{4})", value, re.I)
            if match:
                dates.append(pd.Timestamp(match[1]).date())
    data_date = dates[0].replace(day=1)
    if current and last_modified:
        visible = available_at("SSE", parsedate_to_datetime(last_modified))
        basis = "HTTP Last-Modified，按 B1"
    elif current:
        visible = available_at("SSE", datetime.now(timezone.utc))
        basis = "HTTP 无 Last-Modified，以实际下载时点按 B1 保守取可见时间"
    else:
        next_month = (pd.Timestamp(data_date) + pd.offsets.MonthBegin(1)).date()
        visible = session_open_utc("SSE", add_trading_days("SSE", next_month, 0))
        basis = "归档表数据月份次月首个交易日，保守推定"
    return {"trading_date": data_date, "data_date": data_date, "country": "China",
            "rating": str(field("Moody's rating")),
            "default_spread": Decimal(str(field("Rating-based Default Spread"))),
            "crp": Decimal(str(field("Country Risk Premium"))),
            "value": Decimal(str(field("Total Equity Risk Premium"))),
            "mature_market_erp": Decimal(str(mature)), "unit": "RATIO", "currency": "USD",
            "source": "Damodaran", "source_url": source_url, "raw_ref": raw_ref,
            "available_at": visible, "available_at_basis": basis,
            "http_last_modified": last_modified, "is_current": current}


def discover_erp_files(download_method="curl"):
    response, _ = _get("damodaran", "country_page", COUNTRY_PAGE, download_method=download_method)
    links = BeautifulSoup(response.content, "html.parser").find_all("a", href=True)
    current = [urljoin(COUNTRY_PAGE, a["href"]) for a in links
               if "ctryprem" in a["href"].lower() and a["href"].lower().endswith((".xls", ".xlsx"))]
    response, _ = _get("damodaran", "data_page", DATA_PAGE, download_method=download_method)
    archive_url = next(urljoin(DATA_PAGE, a["href"])
        for a in BeautifulSoup(response.content, "html.parser").find_all("a", href=True)
        if a.get_text(" ", strip=True) == "Archived Data")
    response, _ = _get("damodaran", "archive_page", archive_url, download_method=download_method)
    archived = []
    for a in BeautifulSoup(response.content, "html.parser").find_all("a", href=True):
        href, label = a["href"], a.get_text(" ", strip=True)
        match = re.fullmatch(r"(\d{1,2})/(\d{2})", label)
        if "ctryprem" in href.lower() and match and 2000 + int(match[2]) >= 2015:
            archived.append(urljoin(archive_url, href))
    return {"current": current, "archives": list(dict.fromkeys(archived))}


def ingest_equity_risk_premium(download_method="curl", urls=None, include_current=True):
    """urls 可传官网已发现的一段归档链接，便于分段下载保存。"""
    files = discover_erp_files(download_method) if urls is None else {"archives": urls, "current": []}
    queue = [(url, False) for url in files["archives"]]
    if include_current:
        queue.extend((url, True) for url in files["current"])
    records = []
    for url, current in queue:
        response, raw = _get("damodaran", "country_workbook" if current else "country_archive",
                             url, download_method=download_method)
        row = _parse_workbook(response.content, url, raw, response.headers.get("Last-Modified"), current)
        _save(ROOT, pd.DataFrame([row]), ["country", "data_date", "source_url"])
        records.append(row)
        print("ERP 已保存", row["data_date"], row["rating"], row["crp"], row["value"], flush=True)
    return records


def equity_risk_premium(as_of, country="China") -> dict:
    instant = _as_of(as_of)
    table = _load(ROOT, date(2015, 1, 1), instant.date())
    if table.empty:
        return {"value": None, "crp": None, "mature_market_erp": None, "data_date": None,
                "source": "Damodaran", "notes": list(NOTES)}
    table = table[(table.country == country) & (table.available_at <= instant)]
    if table.empty:
        return {"value": None, "crp": None, "mature_market_erp": None, "data_date": None,
                "source": "Damodaran", "notes": list(NOTES)}
    row = table.sort_values(["data_date", "available_at"]).iloc[-1].to_dict()
    for field in ("value", "crp", "default_spread", "mature_market_erp"):
        row[field] = Decimal(str(row[field]))
    row["notes"] = list(NOTES)
    return row
