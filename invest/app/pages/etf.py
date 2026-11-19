"""ETF 与指数页（IND-1）：05-01 估值温度、05-02 持仓穿透重叠、05-03 份额申赎、
05-04 折溢价/IOPV、05-05 跟踪误差与费率、05-06 可转债双低。

重计算走 kit.cached(600)；抓取持仓/净值只在用户点按钮时发生（POST），页面首屏不联网。
"""
from __future__ import annotations

import csv
import io
import json
import math

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse

from invest.app import kit
from invest.modules.industry import analytics, etf, store

router = APIRouter()
NAV = [dict(group="行情", title="ETF与指数", path="/etf", section="etf", order=20,
            icon='<rect x="2" y="3" width="12" height="10" rx="1.5"/><path d="M2 6h12M5 10l2-3 2 2 2-4"/>')]

DEFAULT_CODES = ["510300", "510500", "512890"]


def _redirect(path: str = "/etf", **params) -> RedirectResponse:
    anchor = params.pop("anchor", "")
    return RedirectResponse(kit.page_url(path, **params) + (f"#{anchor}" if anchor else ""), status_code=303)


def _decode(upload: UploadFile) -> str:
    return upload.file.read().decode("utf-8-sig", "replace")


def _codes(codes: list[str] | str | None) -> list[str]:
    if not codes:
        return list(DEFAULT_CODES)
    if isinstance(codes, str):
        codes = [item for item in codes.split(",") if item.strip()]
    return [item.strip() for item in codes if item.strip()]


def _json(value) -> str:
    """图表数据内联：日期转字符串、NaN 转 null。"""
    def clean(item):
        if isinstance(item, float):
            return item if math.isfinite(item) else None
        if isinstance(item, dict):
            return {str(key): clean(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(val) for val in item]
        if hasattr(item, "isoformat"):
            return item.isoformat()
        return item
    return json.dumps(clean(value), ensure_ascii=False)


@router.get("/etf", response_class=HTMLResponse)
def etf_page(request: Request, account: str = "", codes: str = "", max_double_low: str = "",
             msg: str = "", error: str = ""):
    store.init_schema()
    selected = _codes(codes)
    limit = float(max_double_low) if max_double_low.strip() else None
    # 六块互不依赖的重计算并行跑；之后都命中 kit.cached
    valuation, tracking, premium, activity, flows, cb, overlap = analytics.gather(
        etf.valuation_temperature, etf.tracking_error, etf.premium_monitor,
        etf.activity_ranking, etf.share_flow_view, lambda: etf.cb_view(limit),
        lambda: etf.holdings_overlap(selected))
    tracking_chart = next((row["series"] for row in tracking["rows"] if row.get("series")), [])
    universe = [{"code": code, "name": (kit.find_security(code) or {}).get("name", code)}
                for code in etf.ETF_UNIVERSE]
    return kit.page(request, "etf.html", account or None,
                    valuation=valuation, overlap=overlap,
                    selected=selected, activity=activity, flows=flows,
                    premium=premium, tracking=tracking,
                    cb=cb, cb_limit=limit, fees=store.fees(),
                    universe=universe, msg=msg, error=error,
                    trend_json=_json(valuation["trend"]), te_json=_json(tracking_chart),
                    premium_json=_json([{k: row[k] for k in ("code", "name", "premium", "nav", "close")}
                                        for row in premium["rows"]]))


# ---------------------------------------------------------------- 05-02 持仓
@router.post("/etf/overlap")
def compute_overlap(codes: list[str] | None = Form(None), codes_text: str = Form("")):
    chosen = codes or _codes(codes_text)
    return _redirect(codes=",".join(chosen), anchor="overlap")


@router.post("/etf/holdings/fetch")
def fetch_holdings(code: str = Form(...), back: str = Form("")):
    sec = kit.find_security(code)
    if sec is None:
        return _redirect(error=f"证券主数据里没有「{code}」", anchor="overlap")
    result = etf.fetch_holdings(sec["code"])
    if not result["ok"]:
        return _redirect(error=f"{code} 抓取失败：{result['error']}", codes=back, anchor="overlap")
    analytics.bump()
    return _redirect(codes=back or sec["code"], msg=f"{sec['name']} 已抓取 {result['rows']} 条重仓"
                                                   f"（记录日 {result['as_of']}）", anchor="overlap")


@router.post("/etf/holdings/import")
def import_holdings(file: UploadFile = File(...)):
    count = 0
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in csv.DictReader(io.StringIO(_decode(file))):
        code = (row.get("code") or "").strip()
        as_of = (row.get("as_of") or "").strip()
        if not code or not as_of:
            continue
        weight = (row.get("weight") or "").strip()
        groups.setdefault((code, as_of), []).append(
            {"holding_code": (row.get("holding_code") or "").strip(),
             "holding_name": (row.get("holding_name") or "").strip(),
             "weight": float(weight) if weight else 0.0})
        count += 1
    for (code, as_of), rows in groups.items():
        store.save_holdings(code, as_of, rows, "CSV 导入（口径见文件）")
    analytics.bump()
    return _redirect(msg=f"已导入 {count} 条重仓明细", anchor="overlap")


# ---------------------------------------------------------------- 05-03 份额
@router.post("/etf/share")
def add_share(code: str = Form(...), as_of: str = Form(...), shares: str = Form(""),
              net_amount: str = Form(""), nav: str = Form(""), source: str = Form(""),
              note: str = Form("")):
    sec = kit.find_security(code)
    if sec is None:
        return _redirect(error=f"证券主数据里没有「{code}」", anchor="flow")
    store.add_share_flow(sec["code"], as_of.strip(), float(shares) if shares.strip() else None,
                         float(net_amount) if net_amount.strip() else None,
                         float(nav) if nav.strip() else None,
                         source.strip() or "用户录入", note.strip())
    analytics.bump()
    return _redirect(msg=f"已录入 {sec['name']} {as_of} 份额", anchor="flow")


@router.post("/etf/share/import")
def import_share(file: UploadFile = File(...)):
    count = store.import_share_flow_csv(_decode(file))
    analytics.bump()
    return _redirect(msg=f"已导入 {count} 条份额记录", anchor="flow")


# ---------------------------------------------------------------- 05-04 净值与折溢价
@router.post("/etf/nav/fetch")
def fetch_nav(codes: str = Form("")):
    selected = _codes(codes) if codes.strip() else list(etf.ETF_UNIVERSE)
    results = etf.fetch_nav(selected)
    analytics.bump()
    failed = [f"{item['code']}：{item['error']}" for item in results if not item["ok"]]
    saved = sum(item.get("saved", 0) for item in results)
    if failed:
        return _redirect(error="抓取部分失败（原文）：" + "；".join(failed), anchor="premium")
    return _redirect(msg=f"已抓取 {len(selected)} 只 ETF 的 {saved} 条单位净值", anchor="premium")


@router.post("/etf/nav")
def add_nav(code: str = Form(...), as_of: str = Form(...), unit_nav: str = Form(...),
            iopv: str = Form(""), source: str = Form("")):
    sec = kit.find_security(code)
    if sec is None:
        return _redirect(error=f"证券主数据里没有「{code}」", anchor="premium")
    store.save_nav(sec["code"], as_of.strip(), float(unit_nav) if unit_nav.strip() else None,
                   source.strip() or "用户录入", float(iopv) if iopv.strip() else None)
    analytics.bump()
    return _redirect(msg=f"已录入 {sec['name']} {as_of} 单位净值", anchor="premium")


@router.post("/etf/nav/import")
def import_nav(file: UploadFile = File(...)):
    count = 0
    for row in csv.DictReader(io.StringIO(_decode(file))):
        code = (row.get("code") or "").strip()
        as_of = (row.get("as_of") or "").strip()
        nav = (row.get("unit_nav") or "").strip()
        if not code or not as_of or not nav:
            continue
        iopv = (row.get("iopv") or "").strip()
        store.save_nav(code, as_of, float(nav),
                       (row.get("source") or "CSV 导入").strip(),
                       float(iopv) if iopv else None)
        count += 1
    analytics.bump()
    return _redirect(msg=f"已导入 {count} 条单位净值", anchor="premium")


# ---------------------------------------------------------------- 05-05 费率与指数映射
@router.post("/etf/fee")
def save_fee(code: str = Form(...), index_code: str = Form(""), mgmt_fee: str = Form(""),
             custody_fee: str = Form(""), source: str = Form(""), note: str = Form("")):
    sec = kit.find_security(code)
    if sec is None:
        return _redirect(error=f"证券主数据里没有「{code}」", anchor="tracking")
    store.set_fee(sec["code"], index_code.strip() or None,
                  float(mgmt_fee) if mgmt_fee.strip() else None,
                  float(custody_fee) if custody_fee.strip() else None,
                  source.strip() or "用户录入", note.strip())
    analytics.bump()
    return _redirect(msg=f"已更新 {sec['name']} 的费率/跟踪指数", anchor="tracking")


# ---------------------------------------------------------------- 05-06 可转债
@router.post("/etf/cb")
def add_cb(code: str = Form(...), name: str = Form(""), price: str = Form(""),
           conv_premium: str = Form(""), conv_price: str = Form(""), stock_price: str = Form(""),
           redeem_trigger_count: str = Form(""), redeem_status: str = Form(""),
           revision_status: str = Form(""), as_of: str = Form(""), source: str = Form(""),
           note: str = Form("")):
    store.add_cb(dict(code=code.strip(), name=name.strip(),
                      price=float(price) if price.strip() else None,
                      conv_premium=float(conv_premium) if conv_premium.strip() else None,
                      conv_price=float(conv_price) if conv_price.strip() else None,
                      stock_price=float(stock_price) if stock_price.strip() else None,
                      redeem_trigger_count=int(float(redeem_trigger_count)) if redeem_trigger_count.strip() else None,
                      redeem_status=redeem_status.strip(), revision_status=revision_status.strip(),
                      as_of=as_of.strip(), source=source.strip() or "用户录入", note=note.strip()))
    analytics.bump()
    return _redirect(msg=f"已保存可转债 {code.strip()}", anchor="cb")


@router.post("/etf/cb/import")
def import_cb(file: UploadFile = File(...)):
    count = store.import_cb_csv(_decode(file))
    analytics.bump()
    return _redirect(msg=f"已导入 {count} 条可转债记录", anchor="cb")


@router.post("/etf/cb/delete")
def delete_cb(code: str = Form(...)):
    store.delete_cb(code.strip())
    analytics.bump()
    return _redirect(msg=f"已删除可转债 {code.strip()}", anchor="cb")
