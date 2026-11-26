"""场内外基金与指数中心（IND-1 + 场外开放式/联接基金）：
- 页签 1：场内 ETF 与指数（估值温度、持仓穿透重叠、份额申赎、折溢价/IOPV、跟踪误差与费率、可转债双低）
- 页签 2：场外开放式与 ETF 联接基金（按大类筛选、净值走势、近1月/3月/1年/3年收益、限购状态与费率）
- 页签 3：场内 ETF vs 场外联接实操对照

重计算走 kit.cached(600)；场外基金首屏直读本地 std/otc_funds/ 落盘文件，仅在点「刷新场外净值」时联网采集。
"""
from __future__ import annotations

import csv
import io
import json
import math

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from invest.app import kit
from invest.modules.data import otc_funds
from invest.modules.industry import analytics, etf, store

router = APIRouter()
NAV = [dict(group="行情", title="场内外基金", path="/etf", section="etf", order=20,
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


def _zero_pct(value: float | None) -> float | None:
    if value is None:
        return None
    v = float(value)
    return 0.0 if abs(v) < 0.00005 else v


def _clean_rows_pct(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    out = []
    for row in rows:
        patched = dict(row)
        for k in keys:
            if k in patched and patched[k] is not None:
                patched[k] = _zero_pct(patched[k])
        out.append(patched)
    return out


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


def _build_compare_pairs(funds: list[dict]) -> list[dict]:
    """按对应场内 ETF 聚合生成「场内 ETF ↔ 场外 A/C 联接」实操对照表。"""
    groups: dict[str, dict] = {}
    for f in funds:
        etf_code = f.get("etf_code") or ""
        if not etf_code:
            continue
        grp = groups.setdefault(etf_code, {
            "etf_code": etf_code,
            "etf_name": f.get("etf_name") or etf_code,
            "category_label": f.get("category_label") or "",
            "role": f.get("role") or "",
            "a_fund": None,
            "c_fund": None,
            "other_fund": None,
        })
        sc = f.get("share_class")
        if sc == "A" and grp["a_fund"] is None:
            grp["a_fund"] = f
        elif sc == "C" and grp["c_fund"] is None:
            grp["c_fund"] = f
        elif grp["other_fund"] is None:
            grp["other_fund"] = f

    rows = []
    for grp in groups.values():
        primary = grp["a_fund"] or grp["c_fund"] or grp["other_fund"]
        if primary is None:
            continue
        status = primary["purchase_status"]
        limit_val = primary.get("daily_limit")
        if primary["is_money"]:
            tip = "余额宝/天天理财零申赎费，小额随存随取优先场外；股票账户闲置保证金选场内 511880"
        elif status == "暂停申购" or (limit_val is not None and limit_val <= 1000):
            tip = f"场外当前{primary['daily_limit_text']}：小额定投选场外，大额一次性建仓优先场内 {grp['etf_code']}（注意看折溢价）"
        else:
            tip = "场外开放不限额：定投/无券商账户选场外联接（长持选A、短持选C）；已有证券账户大额选场内 ETF 省运作费"
        rows.append({**grp, "primary": primary, "tip": tip})
    return rows


@router.get("/etf", response_class=HTMLResponse)
def etf_page(
    request: Request,
    account: str = "",
    tab: str = "etf",
    cat: str = "",
    fund: str = "",
    codes: str = "",
    max_double_low: str = "",
    msg: str = "",
    error: str = "",
):
    store.init_schema()
    active_tab = tab if tab in ("etf", "otc", "compare") else "etf"
    selected = _codes(codes)
    limit = float(max_double_low) if max_double_low.strip() else None

    # 场内六块重计算并行跑（命中 kit.cached）
    valuation, tracking, premium, activity, flows, cb, overlap = analytics.gather(
        etf.valuation_temperature, etf.tracking_error, etf.premium_monitor,
        etf.activity_ranking, etf.share_flow_view, lambda: etf.cb_view(limit),
        lambda: etf.holdings_overlap(selected))
    premium = {**premium, "rows": _clean_rows_pct(premium["rows"], ("premium", "iopv_premium"))}
    activity = {**activity, "rows": _clean_rows_pct(activity["rows"], ("chg",))}
    tracking = {**tracking, "rows": _clean_rows_pct(tracking["rows"], ("tracking_diff", "cum_deviation", "cum_etf", "cum_idx"))}
    tracking_chart = next((row["series"] for row in tracking["rows"] if row.get("series")), [])
    universe = [{"code": code, "name": (kit.find_security(code) or {}).get("name", code)}
                for code in etf.ETF_UNIVERSE]

    # 场外基金数据（离线直读本地 std/otc_funds/）
    otc_catalog = otc_funds.load_otc_catalog()
    all_otc = otc_catalog.get("funds", [])
    cat_counts: dict[str, int] = {}
    for item in all_otc:
        cat_counts[item["category"]] = cat_counts.get(item["category"], 0) + 1

    open_count = sum(1 for f in all_otc if f["purchase_status"] == "开放申购" and f.get("daily_limit") is None)
    limited_count = sum(1 for f in all_otc if f["purchase_status"] == "限大额" or (f.get("daily_limit") is not None and f["purchase_status"] != "暂停申购"))
    paused_count = sum(1 for f in all_otc if f["purchase_status"] == "暂停申购")

    default_otc = next((f for f in all_otc if f["code"] == fund), None)
    if default_otc is None:
        default_otc = next((f for f in all_otc if f["code"] == "000216"), all_otc[0] if all_otc else None)
    otc_chart_history = otc_funds.load_otc_history(default_otc["code"]) if default_otc else []
    compare_pairs = _build_compare_pairs(all_otc)

    return kit.page(
        request, "etf.html", account or None,
        active_tab=active_tab,
        active_cat=cat,
        valuation=valuation, overlap=overlap,
        selected=selected, activity=activity, flows=flows,
        premium=premium, tracking=tracking,
        cb=cb, cb_limit=limit, fees=store.fees(),
        universe=universe, msg=msg, error=error,
        trend_json=_json(valuation["trend"]),
        te_json=_json(tracking_chart),
        premium_json=_json([{k: row[k] for k in ("code", "name", "premium", "nav", "close")}
                            for row in premium["rows"]]),
        otc=otc_catalog,
        otc_cat_counts=cat_counts,
        otc_open_count=open_count,
        otc_limited_count=limited_count,
        otc_paused_count=paused_count,
        otc_default_fund=default_otc,
        otc_chart_json=_json({
            "fund": default_otc,
            "history": otc_chart_history,
        }),
        compare_pairs=compare_pairs,
    )


# ---------------------------------------------------------------- 场外开放式基金 API 与刷新
@router.get("/api/otc-funds")
def api_otc_funds(cat: str = "", code: str = "", q: str = "", include_history: int = 0):
    catalog = otc_funds.load_otc_catalog()
    funds = catalog.get("funds", [])
    if cat:
        funds = [f for f in funds if f["category"] == cat]
    if code:
        funds = [f for f in funds if f["code"] == code.strip()]
    if q.strip():
        kw = q.strip().lower()
        funds = [f for f in funds if kw in f["code"].lower() or kw in f["name"].lower() or kw in f.get("etf_code", "").lower()]
    payload = {
        "updated_at": catalog.get("updated_at", ""),
        "as_of": catalog.get("as_of", ""),
        "count": len(funds),
        "total_count": catalog.get("count", 0),
        "categories": catalog.get("categories", otc_funds.CATEGORIES),
        "funds": funds,
    }
    if include_history and len(funds) == 1:
        payload["history"] = otc_funds.load_otc_history(funds[0]["code"])
    return JSONResponse(payload)


@router.get("/api/otc-funds/{code}/history")
def api_otc_fund_history(code: str, days: int = 365 * 3):
    fund_map = otc_funds.load_otc_fund_map()
    meta = fund_map.get(code.strip())
    if meta is None:
        return JSONResponse({"error": f"场外基金目录中未找到 {code}"}, status_code=404)
    return JSONResponse({
        "code": meta["code"],
        "fund": meta,
        "history": otc_funds.load_otc_history(meta["code"], days=days),
    })


@router.post("/etf/otc/refresh")
def refresh_otc(account: str = Form(""), cat: str = Form("")):
    result = otc_funds.refresh_otc_funds()
    if result["error_count"]:
        failed = "；".join(f"{e['code']}({e['error']})" for e in result["errors"][:3])
        return _redirect(
            tab="otc", account=account, cat=cat,
            msg=f"已刷新 {result['count']} 只场外基金净值（截至 {result['as_of']}）",
            error=f"另有 {result['error_count']} 只采集失败：{failed}",
        )
    return _redirect(
        tab="otc", account=account, cat=cat,
        msg=f"已实时刷新全部 {result['count']} 只场外开放式与联接基金净值与限购状态（最新净值日 {result['as_of']}，北京时间 {result['updated_at']}）",
    )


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
