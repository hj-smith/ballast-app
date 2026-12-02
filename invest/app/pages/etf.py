"""场内外基金与指数中心（IND-1 + 场外开放式/联接基金 + B1 单券可转债工作台）：
- 页签 1：场内 ETF 与指数（估值温度、持仓穿透重叠、份额申赎、折溢价/IOPV、跟踪误差与费率、手工可转债台账）
- 页签 2：场外开放式与 ETF 联接基金（按大类筛选、净值走势、近1月/3月/1年/3年收益、限购状态与费率）
- 页签 3：场内 ETF vs 场外联接实操对照
- 页签 4：可转债双低与下修（B1）（全市场转债温度计、8年无幸存者偏差实证、当日实时四分区扫描）

重计算走 kit.cached(600)；场外基金首屏直读本地 std/otc_funds/ 落盘文件，仅在点「刷新场外净值」时联网采集。
"""
from __future__ import annotations

import csv
import io
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import pandas as pd

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from invest.app import kit
from invest.modules.data import otc_funds
from invest.modules.industry import analytics, etf, store
from invest.modules.research import cb_strategy
from invest.platform.runtime.paths import BUSINESS_DB, STD_ROOT

router = APIRouter()
NAV = [dict(group="行情", title="场内外基金", path="/etf", section="etf", order=20,
            icon='<rect x="2" y="3" width="12" height="10" rx="1.5"/><path d="M2 6h12M5 10l2-3 2 2 2-4"/>')]

DEFAULT_CODES = ["510300", "510500", "512890"]
CROSS_BORDER_ETFS = {"513100", "513500", "513030", "513520", "159920"}
MONITOR_ETF_CODES = [
    "510300", "510310", "510500", "512890", "510050", "159915", "588000", "159919",
    "513100", "513500", "513030", "513520", "159920",
    "518880", "511010", "510880", "511260", "511220", "511380", "511880",
]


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


def _reconcile_premium(raw_premium: dict) -> dict:
    """严格用各 ETF 本地最新交易日收盘价核对净值日：落后于最新收盘日一律标红『净值滞后』，不再拿旧净值自比。"""
    end = datetime.now(kit.BJ).date()
    start = end - timedelta(days=20)
    rows = []
    for row in raw_premium.get("rows", []):
        patched = dict(row)
        code = patched["code"]
        sec = kit.find_security(code)
        bars = kit.daily_bars(sec["security_id"], start, end, adjust="none") if sec else None
        if bars is not None and not bars.empty:
            bar = bars.iloc[-1]
            latest_close = float(bar["close"])
            latest_close_date = str(bar["trading_date"])
            nav = patched.get("nav")
            iopv = patched.get("iopv")
            prem = (latest_close / float(nav) - 1.0) if nav else None
            iopv_prem = (latest_close / float(iopv) - 1.0) if iopv else None
            patched["close"] = latest_close
            patched["close_date"] = latest_close_date
            patched["premium"] = _zero_pct(prem)
            patched["iopv_premium"] = _zero_pct(iopv_prem)
            patched["stale"] = str(patched["nav_date"]) < latest_close_date
            flags = [v for v in (prem, iopv_prem) if v is not None]
            thresh = 0.02 if code in CROSS_BORDER_ETFS else 0.01
            patched["warning"] = any(v >= thresh or v <= -thresh for v in flags)
        else:
            patched["premium"] = _zero_pct(patched.get("premium"))
            patched["iopv_premium"] = _zero_pct(patched.get("iopv_premium"))
        patched["is_cross_border"] = code in CROSS_BORDER_ETFS
        rows.append(patched)

    rows.sort(key=lambda r: (r.get("premium") is None, -(r.get("premium") or 0)))
    present = {r["code"] for r in rows}
    return {
        **raw_premium,
        "rows": rows,
        "missing": [c for c in MONITOR_ETF_CODES if c not in present],
        "rules": "A股ETF溢价 ≥ +1% 或跨境ETF溢价 ≥ +2% 标红预警；净值日期落后于最新交易日收盘日一律标红『净值滞后』",
    }


def _fetch_lsjz_pages(code: str, pages: int = 2) -> dict:
    """快速并发抓取单只 ETF 的天天基金 lsjz 净值（优先 curl.exe，避免 requests SSL 挂起 20s）。"""
    saved = 0
    error = None
    page_idx = None
    for page_idx in range(1, pages + 1):
        url = f"{etf.NAV_URL}?fundCode={code}&pageIndex={page_idx}&pageSize=20"
        res = subprocess.run(
            ["curl.exe", "--silent", "--show-error", "--max-time", "12",
             "-H", "User-Agent: Mozilla/5.0", "-H", "Referer: https://fundf10.eastmoney.com/", url],
            capture_output=True,
        )
        if res.returncode != 0:
            error = res.stderr.decode("utf-8", "replace").strip() or f"curl exit {res.returncode}"
            break
        try:
            payload = json.loads(res.stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
        items = ((payload.get("Data") or {}).get("LSJZList")) or []
        for item in items:
            nav = item.get("DWJZ")
            day = item.get("FSRQ")
            if not nav or not day:
                continue
            chg = item.get("JZZZL")
            store.save_nav(
                code, day, float(nav),
                "天天基金 api.fund.eastmoney.com/f10/lsjz（自动刷新）",
                nav_chg=float(chg) / 100 if chg not in (None, "", "--") else None,
            )
            saved += 1
        if len(items) < 20:
            break
    return {"code": code, "ok": saved > 0 and error is None, "saved": saved,
            "error": error if error is not None else (None if saved else "接口未返回净值"),
            "failed_page": page_idx if error is not None else None}


def refresh_etf_nav_daily(codes: list[str] | None = None, pages: int = 2) -> dict:
    """每日/按需刷新场内核心与配置跨境 ETF 单位净值，写入 `etf_nav` 并清理分析缓存。"""
    store.init_schema()
    target_codes = list(codes) if codes else list(MONITOR_ETF_CODES)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda c: _fetch_lsjz_pages(c, pages=pages), target_codes))
    analytics.bump()
    ok_rows = [r for r in results if r["ok"]]
    failed_rows = [r for r in results if not r["ok"]]
    latest_rows = store.navs(target_codes)
    latest_nav_date = max((r["as_of"] for r in latest_rows), default="")
    return {
        "ok": len(failed_rows) == 0,
        "updated_at": datetime.now(kit.BJ).strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(target_codes),
        "ok_count": len(ok_rows),
        "failed_count": len(failed_rows),
        "saved_rows": sum(r.get("saved", 0) for r in results),
        "latest_nav_date": latest_nav_date,
        "errors": [f"{r['code']}（页码 {r['failed_page'] or '—'}）：{r['error']}" for r in failed_rows],
        "results": results,
    }


def _json(value) -> str:
    """图表数据内联：日期转字符串、NaN 转 null。"""
    return json.dumps(kit.clean_json(value), ensure_ascii=False, default=lambda value: value.isoformat())


def _load_b1_live_scan(as_of_day: str | None = None, top_n: int = 30) -> dict:
    root = cb_strategy.CB_STD_DIR
    sources = [
        root / "cb_basic.parquet", root / "cb_index_daily.parquet", kit.STD_SECURITIES_PATH,
        *sorted((root / "cb_daily_bars").glob("year=*/*.parquet")),
        *sorted((STD_ROOT / "financials").glob("year=*/*.parquet")),
    ]
    model = cb_strategy.MODEL_JSON_PATH
    model_sig = kit.file_sig(model)
    sig = kit.files_sig(sources)

    def build():
        if not as_of_day and top_n == 30 and model_sig and all(
            fingerprint and fingerprint[0] <= model_sig[0] for _, fingerprint in sig
        ):
            report = cb_strategy.load_phase2_b1_report()
            snapshot = report.get("live_scan")
            if snapshot:
                return kit.clean_json(snapshot)
        return kit.clean_json(cb_strategy.scan_live_cb_double_low(as_of_day=as_of_day or None, top_n=int(top_n)))

    slot = "b1-cb-live-default" if not as_of_day and top_n == 30 else "b1-cb-live-query"
    return kit.cached_sig(slot, (as_of_day, top_n, model_sig, sig), build)


def _batch_activity(day: date) -> dict:
    # 用最近 90 个交易日的 ETF 行情复用原活跃度口径。
    years = [day.year - 1, day.year] if day.month < 7 else [day.year]
    files = kit.daily_partitions(date(years[0], 1, 1), day)
    sig = (kit.files_sig(files), kit.file_sig(kit.STD_SECURITIES_PATH))

    def build():
        from contextlib import closing

        import duckdb

        empty = {"date": None, "rows": [], "gaps": ["本机没有日线"]}
        if not files:
            return empty
        with closing(duckdb.connect(config={"threads": 2})) as db:
            dates = db.execute(
                "SELECT DISTINCT trading_date FROM read_parquet(?) ORDER BY trading_date DESC LIMIT 90",
                [[str(path) for path in files]],
            ).fetchall()
        if not dates:
            return empty
        latest, first = dates[0][0], dates[-1][0]
        avg_start = dates[min(4, len(dates) - 1)][0]
        sec = kit.securities()
        sec = sec.loc[sec["instrument_type"].eq("ETF"), ["security_id", "name", "code"]]
        frame = kit.batch_daily(
            files, sec["security_id"].tolist(), ["security_id", "trading_date", "close", "amount"],
            first, latest,
        )
        frame = frame.sort_values(["security_id", "trading_date"])
        frame["prev_close"] = frame.groupby("security_id")["close"].shift(1)
        frame["chg"] = frame["close"] / frame["prev_close"] - 1
        today_rows = frame[frame["trading_date"].eq(latest)]
        if today_rows.empty:
            return {"date": str(latest), "rows": [], "gaps": ["最新交易日没有 ETF 日线"]}
        leaders = today_rows.nlargest(20, "amount").merge(sec, on="security_id")
        avg = frame[frame["trading_date"].ge(avg_start)].groupby("security_id")["amount"].mean()
        leaders["avg5"] = leaders["security_id"].map(avg)
        rows = [
            {"code": row.code, "name": row.name, "amount": float(row.amount) / 1e8,
             "avg5": float(row.avg5) / 1e8 if pd.notna(row.avg5) else None,
             "chg": float(row.chg) if pd.notna(row.chg) else None}
            for row in leaders.itertuples()
        ]
        return {"date": str(latest), "rows": rows,
                "gaps": ["换手率没有本地份额数据，按成交额和近 5 日均额排活跃度"]}

    return kit.cached_sig("etf-activity-batch", sig, build)


def _etf_market_data() -> tuple:
    day = kit.today()
    start = min(date(day.year - 3, 1, 1), day - timedelta(days=750))
    files = kit.daily_partitions(start, day)
    sig = (
        day, kit.files_sig(files), kit.file_sig(kit.STD_SECURITIES_PATH), kit.db_sig(BUSINESS_DB),
        kit.files_sig(kit._partition_paths(analytics.INDEX_ROOT, start, day)),
        kit.file_sig(STD_ROOT / "corporate_actions" / "corporate_actions.parquet"),
    )

    def build():
        codes = list(dict.fromkeys([*MONITOR_ETF_CODES, *(row["code"] for row in store.navs())]))
        pairs = [(row["code"], row["index_code"]) for row in store.fees() if row["index_code"]]
        inputs = set(etf.ETF_UNIVERSE) | set(codes) | {code for code, _ in pairs}
        ids = [(kit.find_security(code) or {}).get("security_id") for code in inputs]
        with kit.prefetch_daily(filter(None, ids), start, day), kit.fresh_cache_scope():
            valuation = etf.valuation_temperature()
            tracking = etf.tracking_error(pairs)
            premium = _reconcile_premium(etf.premium_monitor(codes))
        tracking = {**tracking, "rows": _clean_rows_pct(
            tracking["rows"], ("tracking_diff", "cum_deviation", "cum_etf", "cum_idx"),
        )}
        activity = _batch_activity(day)
        activity = {**activity, "rows": _clean_rows_pct(activity["rows"], ("chg",))}
        return valuation, tracking, premium, activity

    return kit.cached_sig("etf-market-data", sig, build)


def _build_b1_view_context(report: dict) -> dict:
    """从 phase2_b1_cb_strategy.json 动态组装第 4 页签实证指标、8 年对照表与周频净值曲线。"""
    bm = report["benchmarks"]
    b11 = report["b1_1_double_low"]
    b12 = report["b1_2_downward_revision"]["strategies"]
    b13 = report["b1_3_core_portfolio_integration"]
    ev = report["b1_2_downward_revision"]["event_study"]
    cov = report["data_coverage"]
    meta = report["meta"]

    def _row(group: str, tag: str, name: str, entry: dict, note: str = "", highlight: bool = False) -> dict:
        m = entry["metrics_full"]
        mi = entry.get("metrics_is_2018_2021") or {}
        mo = entry.get("metrics_oos_2022_2026") or {}
        s2 = (entry.get("stress_2x") or {}).get("metrics_full") or {}
        c24 = entry.get("crisis_2024_may_jul") or {}
        return {
            "group": group,
            "tag": tag,
            "name": name,
            "cagr": m.get("cagr"),
            "sharpe": m.get("sharpe"),
            "max_dd": m.get("max_dd"),
            "ann_vol": m.get("ann_vol"),
            "is_cagr": mi.get("cagr"),
            "oos_cagr": mo.get("cagr"),
            "stress_2x_cagr": s2.get("cagr"),
            "stress_2x_sharpe": s2.get("sharpe"),
            "turnover": entry.get("ann_turnover_twoway"),
            "crisis_2024_ret": c24.get("return"),
            "crisis_2024_dd": c24.get("max_dd"),
            "win_years": entry.get("win_years", ""),
            "note": note,
            "highlight": highlight,
        }

    comparison_rows = [
        _row("单券策略", "高收益主推", "双周双低 Top10（完整 PIT 排雷）", b11["dl_biweekly_top10_pit"],
             "高弹性单券轮动；强赎次日开盘强制退出", highlight=True),
        _row("单券策略", "低换手主推", "月度双低 Top20（完整 PIT 排雷）", b11["dl_monthly_top20_pit"],
             "月度换手 9.8x，2x 费率压测仍稳健", highlight=True),
        _row("单券策略", "平衡分散", "双周双低 Top20（完整 PIT 排雷）", b11["dl_biweekly_top20_pit"],
             "20 只分散度更高，容量友好"),
        _row("下修与哑铃", "熊市高夏普", "B1-2c 低价高溢价临期债底下修（月度 Top15）", b12["b1_2c_bond_floor_short_m_top15"],
             "债底到期/回售双保护，OOS 22–26 年化领先", highlight=True),
        _row("下修与哑铃", "对称哑铃", "对称哑铃（50% 月度双低 + 50% 临期债底下修）", b12["cb_barbell_50dl_50floor"],
             "零参数 50/50 分散，最大回撤压至 -14.5%", highlight=True),
        _row("被动基准", "反面对照", "中证转债指数（000832）", bm["csi_cb_000832"],
             "含大量高价高溢价权重债，OOS 转负"),
        _row("核卫并入", "基准主锚", "核卫官方基准 core_band_rebal（45股/20金/15美/20债）", bm["core_band_rebal_official"],
             "±5% 偏离带再平衡主锚"),
        _row("核卫并入", "三重帕累托", "核卫替权益 10% → 月度双低 Top20", b13["replace_stock_10_monthly"],
             "收益↑、夏普↑、回撤↓ 同步改善", highlight=True),
        _row("核卫并入", "哑铃增厚", "核卫股债各替 10% → 对称哑铃转债（20% 卫星）", b13["split_10_10_cb20_barbell"],
             "年化抬升 +1.26pp、夏普达 0.958"),
        _row("核卫并入", "被动拖累", "反面对照：核卫替国债 10% → 被动转债指数 000832", b13["passive_cb_idx_bond10"],
             "并入主锚反而拖累夏普与回撤，绝不追买被动转债指数"),
    ]

    crisis_rows = [
        _row("2024 信用危机", "无排雷基准", "裸双低 Top20（无 PIT 信用排雷）", b11["ablation_bare_no_veto"],
             "2024-05-20 ~ 07-05 踩雷小盘低价违约风险"),
        _row("2024 信用危机", "基础 PIT 盾", "仅正股 ST + 2 元面值排雷（双周 Top20）", b11["ablation_st_price_only"],
             "危机跌幅与最大回撤直接腰斩"),
        _row("2024 信用危机", "完整 PIT 盾", "完整 PIT 排雷（ST + 2元 + PIT 财报雷 · 双周 Top20）", b11["dl_biweekly_top20_pit"],
             "严格零前视，危机跌幅较裸双低腰斩", highlight=True),
        _row("2024 信用危机", "低换手 PIT", "完整 PIT 排雷（月度双低 Top20）", b11["dl_monthly_top20_pit"],
             "低换手版本同样稳健抵御信用冲击"),
        _row("2024 信用危机", "前视警示", "事后静态评级 ≥ AA-（含前视偏差，仅作警示对照）", b11["ablation_static_rating_warn"],
             "使用事后下调结果存在前视偏差，严禁用于历史回测"),
    ]

    # 周频抽样（每 5 个交易日 + 尾日），轻量化渲染 8 年累计净值对比图
    curves = report.get("curves_daily") or {}
    dates = curves.get("dates") or []
    step = 5
    idxs = list(range(0, len(dates), step))
    if dates and idxs[-1] != len(dates) - 1:
        idxs.append(len(dates) - 1)
    series_keys = (
        "dl_biweekly_top10_pit",
        "dl_monthly_top20_pit",
        "core_replace_stock_10",
        "core_band_rebal_official",
        "csi_cb_000832",
    )
    chart_curves = {"dates": [dates[i] for i in idxs]}
    for sk in series_keys:
        arr = curves.get(sk) or []
        chart_curves[sk] = [arr[i] for i in idxs] if len(arr) == len(dates) else []

    return {
        "meta": meta,
        "coverage": cov,
        "event_study": ev,
        "kpis": {
            "dl_bw10": b11["dl_biweekly_top10_pit"],
            "dl_m20": b11["dl_monthly_top20_pit"],
            "b12c": b12["b1_2c_bond_floor_short_m_top15"],
            "barbell": b12["cb_barbell_50dl_50floor"],
            "core_base": bm["core_band_rebal_official"],
            "core_rep_stock10": b13["replace_stock_10_monthly"],
            "passive_idx": bm["csi_cb_000832"],
            "passive_core_drag": b13["passive_cb_idx_bond10"],
            "bare_crisis": b11["ablation_bare_no_veto"].get("crisis_2024_may_jul") or {},
            "pit_crisis": b11["dl_biweekly_top20_pit"].get("crisis_2024_may_jul") or {},
        },
        "comparison_rows": comparison_rows,
        "crisis_rows": crisis_rows,
        "chart_curves": chart_curves,
    }


def _build_compare_pairs(funds: list[dict]) -> list[dict]:
    """按同指数场内参考 ETF 聚合生成「场内 ETF ↔ 场外 A/C 联接」实操对照表，并明示法定合同标的。"""
    groups: dict[str, dict] = {}
    for f in funds:
        sub_code = f.get("index_substitute_etf") or f.get("etf_code") or ""
        if not sub_code:
            continue
        grp = groups.setdefault(sub_code, {
            "etf_code": sub_code,
            "etf_name": f.get("index_substitute_name") or f.get("etf_name") or sub_code,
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
        status = primary.get("purchase_status") or "未知"
        limit_val = primary.get("daily_limit")
        contract_code = primary.get("contract_etf") or ""
        if primary["is_money"]:
            tip = "余额宝/天天理财零申赎费，小额随存随取优先场外；股票账户闲置保证金选场内 511880"
        elif status == "暂停申购" or status == "未知" or (limit_val is not None and limit_val <= 1000):
            alt_target = contract_code or grp["etf_code"]
            tip = f"场外当前{primary['daily_limit_text']}：小额定投选场外，大额一次性建仓优先场内 {alt_target}（注意看折溢价）"
        else:
            tip = "场外开放不限额：定投/无券商账户选场外联接（长持选A、短持选C）；已有证券账户大额选场内 ETF 省运作费"
        rows.append({**grp, "primary": primary, "tip": tip})
    return rows


def _etf_database_view(selected, limit):
    sig = (tuple(selected), limit, kit.db_sig(BUSINESS_DB), kit.file_sig(kit.STD_SECURITIES_PATH))

    def build():
        return etf.share_flow_view(), etf.cb_view(limit), etf.holdings_overlap(selected), store.fees()

    return kit.cached_sig("etf-user-data", sig, build)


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
    active_tab = tab if tab in ("etf", "otc", "compare", "cb") else "etf"
    selected = _codes(codes)
    limit = float(max_double_low) if max_double_low.strip() else None
    valuation, tracking, premium, activity = _etf_market_data()
    flows, cb, overlap, fees = _etf_database_view(selected, limit)
    cb_b1_live = _load_b1_live_scan()
    tracking_chart = next((row["series"] for row in tracking["rows"] if row.get("series")), [])
    universe = [{"code": code, "name": (kit.find_security(code) or {}).get("name", code)}
                for code in etf.ETF_UNIVERSE]

    # B1 实证 JSON（mtime 内存缓存直读，零硬编码）
    cb_b1_raw = cb_strategy.load_phase2_b1_report()
    cb_b1 = _build_b1_view_context(cb_b1_raw)

    # 场外基金数据（离线直读本地 std/otc_funds/）
    otc_catalog = kit.cached_sig(
        "etf-otc-catalog", kit.file_sig(otc_funds.CATALOG_PATH), otc_funds.load_otc_catalog,
    )
    all_otc = otc_catalog.get("funds", [])
    cat_counts: dict[str, int] = {}
    for item in all_otc:
        cat_counts[item["category"]] = cat_counts.get(item["category"], 0) + 1

    open_count = sum(1 for f in all_otc if f["purchase_status"] == "开放申购" and f.get("daily_limit") is None)
    limited_count = sum(1 for f in all_otc if f["purchase_status"] == "限大额" or (f.get("daily_limit") is not None and f["purchase_status"] not in ("暂停申购", "未知")))
    paused_count = sum(1 for f in all_otc if f["purchase_status"] == "暂停申购")

    default_otc = next((f for f in all_otc if f["code"] == fund), None)
    if default_otc is None:
        default_otc = next((f for f in all_otc if f["code"] == "000216"), all_otc[0] if all_otc else None)
    otc_chart_history = kit.cached_sig(
        "etf-otc-chart", (default_otc["code"], kit.file_sig(otc_funds.HISTORY_PATH)),
        lambda: otc_funds.load_otc_history(default_otc["code"]),
    ) if default_otc else []
    compare_pairs = _build_compare_pairs(all_otc)

    return kit.page(
        request, "etf.html", account or None,
        active_tab=active_tab,
        active_cat=cat,
        valuation=valuation, overlap=overlap,
        selected=selected, activity=activity, flows=flows,
        premium=premium, tracking=tracking,
        cb=cb, cb_limit=limit, fees=fees,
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
        cb_b1=cb_b1,
        cb_b1_live=cb_b1_live,
        cb_b1_curve_json=_json(cb_b1["chart_curves"]),
    )


# ---------------------------------------------------------------- B1 可转债双低与下修只读 API
@router.get("/api/etf/cb-double-low")
def api_etf_cb_double_low(as_of: str = "", top_n: int = 30, include_curves: int = 0):
    """只读返回 B1 可转债实时温度计、四分区扫描（双低Top30/强赎红灯/下修观察/信用拦截）及 8 年实证摘要。"""
    n = max(1, int(top_n))
    live = _load_b1_live_scan(as_of_day=as_of.strip() or None, top_n=n)
    report = cb_strategy.load_phase2_b1_report()
    summary = {
        "meta": report.get("meta"),
        "data_coverage": report.get("data_coverage"),
        "calibration_check": report.get("calibration_check"),
        "benchmarks": report.get("benchmarks"),
        "cb_etf_511380_window_compare": report.get("cb_etf_511380_window_compare"),
        "b1_1_double_low": report.get("b1_1_double_low"),
        "b1_2_downward_revision": report.get("b1_2_downward_revision"),
        "b1_3_core_portfolio_integration": report.get("b1_3_core_portfolio_integration"),
    }
    payload = {
        "as_of_day": live.get("as_of_day"),
        "market_temperature": live.get("market_temperature"),
        "double_low_top30": live.get("double_low_top30", []),
        "redeem_red_alerts": live.get("redeem_red_alerts", []),
        "downward_revision_watchlist": live.get("downward_revision_watchlist", []),
        "credit_veto_excluded": live.get("credit_veto_excluded", []),
        "empirical_summary": summary,
    }
    if include_curves:
        payload["curves_daily"] = report.get("curves_daily")
    return Response(_json(payload), media_type="application/json")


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
        funds = [
            f for f in funds
            if kw in f["code"].lower()
            or kw in f["name"].lower()
            or kw in f.get("contract_etf", "").lower()
            or kw in f.get("index_substitute_etf", "").lower()
            or kw in f.get("etf_code", "").lower()
        ]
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
    selected = _codes(codes) if codes.strip() else list(MONITOR_ETF_CODES)
    res = refresh_etf_nav_daily(selected, pages=6)
    if res["errors"]:
        return _redirect(error=f"已入库 {res['saved_rows']} 条；抓取失败（原文）：" + "；".join(res["errors"]), anchor="premium")
    return _redirect(
        msg=f"已抓取 {res['total']} 只 ETF 的 {res['saved_rows']} 条单位净值（最新净值日 {res['latest_nav_date']}）",
        anchor="premium",
    )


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
