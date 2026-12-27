"""跨资产配置中心页面路由（支持「场内整手 ETF+个股」与「场外按金额申购」一键切换）。"""
from __future__ import annotations

import csv
import io
import json
import math

import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

from invest.app import kit
from invest.app.kit import page
from invest.modules.allocation import engine as alloc, stock_concise
from invest.modules.allocation.lots import domestic_qty
from invest.modules.data import live_risk_radars, otc_funds
from invest.modules.data.etf_premium import CROSS_BORDER_ETFS, etf_quote, last_closed_session
from invest.modules.data.multi_asset_nav import FUND_CATALOG
from invest.modules.research import dca_kelly, erp_allocation
from invest.modules.screening import alpha_rules
from invest.platform.runtime import paths

router = APIRouter()
NAV = [dict(group='线 2 · 选股', title='跨资产配置', path='/allocation', section='allocation', order=13,
            icon='<path d="M8 2a6 6 0 1 0 6 6H8V2Zm1.5 0A6 6 0 0 1 14 6.5H9.5V2Z"/>')]

QUICK_CAPITALS = (
    (10_000, "1万"),
    (100_000, "10万"),
    (300_000, "30万"),
    (500_000, "50万"),
    (1_000_000, "100万"),
    (3_000_000, "300万"),
)

CONCISE_MODES = stock_concise.CONCISE_MODES
MIN_COMMISSION = 5

CLEAN_METRICS_PATH = paths.DATA_ROOT / '回测' / 'clean_11y_metrics.json'


def _norm_mode(mode: str) -> str:
    return 'otc' if str(mode).lower() == 'otc' else 'etf'


def _norm_share_class(share_class: str) -> str:
    return 'C' if str(share_class).upper() == 'C' else 'A'


def _rescale_spot_allocation(
    data: dict,
    total_capital: float,
    spot_cap: float,
    *,
    futures_cash: float = 0.0,
    borrow_amount: float = 0.0,
) -> dict:
    """将按现货腿资金 `spot_cap` 算出的配置清单对齐到总自有本金 `total_capital` 口径。

    确保：
    - 全天候不借钱（87%/88% 现货 + 13%/12% 期货现金）：ETF 权重 + 个股权重 + 期货现金权重严格等于 100.0%；
    - 猛将增压 1.5 倍两融（150% 现货 = 100% 自有 + 50% 融资）：ETF + 个股合计 150.0%，明确区分自有与融资；
    - 整手股数与参考金额均基于真实的 `spot_cap` 计算，杜绝上下账自相矛盾。
    """
    if total_capital <= 0:
        return data
    scale = spot_cap / total_capital
    out = dict(data)
    out["capital"] = round(total_capital, 2)
    out["spot_capital"] = round(spot_cap, 2)
    out["spot_scale"] = round(scale, 6)
    out["futures_cash"] = round(futures_cash, 2)
    out["borrow_amount"] = round(borrow_amount, 2)
    out["stock_weight"] = float(data.get("stock_weight") or 0.0) * scale

    new_rows = []
    for r in data.get("rows") or []:
        nr = dict(r)
        nr["weight"] = float(r.get("weight") or 0.0) * scale
        new_rows.append(nr)
    out["rows"] = new_rows
    out["etf_rows"] = [r for r in new_rows if not r.get("is_stock_sleeve")]

    new_picks = []
    for p in data.get("stock_picks") or []:
        npk = dict(p)
        npk["total_weight"] = float(p.get("total_weight") or 0.0) * scale
        new_picks.append(npk)
    out["stock_picks"] = new_picks

    es = dict(data.get("execution_summary") or {})
    spot_residual = float(es.get("cash_residual") or 0.0)
    es["total_capital"] = round(total_capital, 2)
    es["spot_capital"] = round(spot_cap, 2)
    es["spot_cash_residual"] = round(spot_residual, 2)
    es["futures_cash"] = round(futures_cash, 2)
    es["borrow_amount"] = round(borrow_amount, 2)
    if futures_cash > 0 and borrow_amount <= 0:
        es["cash_residual"] = round(futures_cash + spot_residual, 2)
        es["strategic_cash"] = round(futures_cash, 2)
    else:
        es["cash_residual"] = round(spot_residual, 2)
    out["execution_summary"] = es
    return out


def _allocation(scheme: str, capital: float | str, sources: tuple | None = None, account="") -> dict:
    if scheme not in alloc.SCHEMES:
        raise HTTPException(422, f"未知配置方案：{scheme}")
    try:
        amount = 1_000_000.0 if capital == '' else float(capital)
    except ValueError as exc:
        raise HTTPException(422, "本金须为数字") from exc
    if not math.isfinite(amount) or amount < 0:
        raise HTTPException(422, "本金须为非负有限数值")
    if scheme in alloc.fund_portfolios.CATALOG:
        from invest.modules.data import derivatives_live as dl
        from invest.modules.portfolio.rebalance_diff import load_account_holdings
        from invest.modules.simulation import derivatives_paper as dp

        held = load_account_holdings("real", account or "ALL")["holdings"]
        entries = alloc.fund_portfolios.cash_entries(scheme, amount, with_details=True)
        extra: dict = {'cash_entries': entries}
        spot_cap = amount
        futures_cash = 0.0
        borrow_amount = 0.0
        if scheme in alloc.fund_portfolios.APEX_CTA_SPECS:
            raw_plan = alloc.fund_portfolios.apex_cta_execution_plan(scheme, capital=amount)
            ap = dl.enrich_apex_plan_with_live_quotes(raw_plan)
            extra['apex_cta_plan'] = ap
            extra['futures_paper'] = dp.get_futures_paper_summary(scheme)
            if ap:
                futures_cash = float(ap.get("futures_cash") or 0.0)
                if scheme == alloc.fund_portfolios.APEX_FUT15:
                    # 期指免息版：现货自有 85%，额外 0.5x 通过股指期货合约承载，不借两融
                    spot_cap = float(ap.get("spot_own") or amount * 0.85)
                    borrow_amount = 0.0
                else:
                    spot_cap = float(ap.get("spot_gross") or ap.get("spot_own") or amount)
                    borrow_amount = float(ap.get("spot_borrow") or 0.0)
        elif scheme in alloc.fund_portfolios.VANGUARD_BOOST_SPECS:
            vb = alloc.fund_portfolios.vanguard_boost_status(scheme, capital=amount)
            extra['vanguard_boost'] = vb
            if vb:
                if vb.get("mode") == "futures_basis":
                    # 期指免息 1.5 倍：自有资金拆为 90% 证券现货 + 10% 期货保证金现金，额外 0.5x 由股指期货合约承载
                    spot_cap = float(vb.get("spot_own") or amount * 0.90)
                    futures_cash = float(vb.get("futures_cash") or amount * 0.10)
                    borrow_amount = 0.0
                    extra['futures_paper'] = dp.get_futures_paper_summary(scheme)
                else:
                    spot_cap = float(vb.get("target_gross") or amount)
                    borrow_amount = float(vb.get("borrow_amount") or 0.0)
        data = alloc.compute_live_allocation(scheme, capital=spot_cap, held_codes=set(held))
        if abs(spot_cap - amount) > 1e-6 or futures_cash > 0 or borrow_amount > 0:
            data = _rescale_spot_allocation(
                data, amount, spot_cap, futures_cash=futures_cash, borrow_amount=borrow_amount
            )
        return {**data, **extra}
    if scheme != 'core_band_rebal':
        return alloc.compute_live_allocation(scheme, capital=amount)
    anchor = kit.cached_sig('alloc-main-anchor', sources if sources is not None else _allocation_sources(),
                            _load_main_anchor)
    return anchor if amount == anchor['capital'] else stock_concise.resize_live_allocation(anchor, amount)


def _apply_concise(data: dict, concise: str) -> dict:
    if concise not in CONCISE_MODES:
        raise HTTPException(422, f'未知精简档位：{concise}')
    return stock_concise.apply_concise_mode_to_allocation(data, concise)


def _list_view(data: dict, concise: str, mode: str) -> dict:
    active = _apply_concise(data, concise)
    if mode == 'etf':
        active['stock_modes'] = stock_concise.stock_mode_comparison(data, active)
    return active


def _default_concise(scheme: str) -> str:
    if scheme.startswith('dual_track_') or scheme in alloc.fund_portfolios.CATALOG:
        return 'full'
    return 'etf' if scheme in stock_concise.ETF_TO_STOCK_TOGGLE_SCHEMES else 'top8'


def _etf_feeders(etf_rows: list[dict], share_class: str) -> dict[str, dict]:
    """场外基金名称使用本地全市场名录，申购状态由场外清单提供。"""
    def load_names():
        if not FUND_CATALOG.exists():
            return {code: fund['name'] for code, fund in otc_funds.load_otc_fund_map().items()}
        names = pd.read_parquet(FUND_CATALOG, columns=['code', 'name'])
        return names.set_index('code')['name'].to_dict()

    names = kit.cached_sig('alloc-feeder-names', kit.files_sig([FUND_CATALOG, otc_funds.CATALOG_PATH]), load_names)
    fund_specs = {fund['code']: fund for fund in otc_funds.OTC_UNIVERSE}
    feeders = {}
    for row in etf_rows:
        etf_code = row['code']
        feeder = row.get('otc_feeder') or {}
        code = otc_funds.allocation_otc_code(row, share_class)
        if not code:
            feeders[etf_code] = dict(code="", name="", label="暂无对应场外基金")
            continue
        name = names.get(code) or (feeder.get('name') if code == feeder.get('code') else None)
        feeders[etf_code] = {
            'code': code,
            'name': name,
            'label': ('同一 LOF 场外申购' if code == etf_code else
                      '场外联接' if fund_specs.get(code, {}).get('contract_etf') == etf_code else '场外替代'),
        }
    return feeders


def _load_main_anchor() -> dict:
    with kit.fresh_cache_scope():
        return alloc.compute_live_allocation('core_band_rebal')


LOW_LIQUIDITY_YUAN = 50_000_000

DEFAULT_DCA_NEW_CASH = 10_000.0
DEFAULT_DCA_HOLDINGS: dict[str, float] = {
    'stock': 40_000.0,
    'gold': 26_000.0,
    'us': 19_000.0,
    'bond': 15_000.0,
}

class DcaPlanRequest(BaseModel):
    new_cash: float = DEFAULT_DCA_NEW_CASH
    current_holdings: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_DCA_HOLDINGS))
    target_weights: dict[str, float] | None = None
    scheme: str = alloc.DEFAULT_SCHEME
    min_trade: float = 100.0
    fee_scale: float = 1.0


def _allocation_sources() -> tuple:
    sources = [
        erp_allocation.ERP_MODEL_JSON_PATH, dca_kelly.MODEL_JSON_PATH, kit.STD_SECURITIES_PATH,
        paths.STD_ROOT / 'other_assets' / 'futures_main.parquet',
        paths.STD_ROOT / 'corporate_actions' / 'corporate_actions.parquet',
        alloc.ADAPTIVE_SNAPSHOT_PATH, alpha_rules.INDUSTRY,
    ]
    for table in ('daily_bars', 'index_daily', 'treasury_yield', 'fundamental_daily', 'financials'):
        sources.extend(sorted((paths.STD_ROOT / table).glob('year=*/*.parquet')))
    sources.extend(sorted((paths.DATA_ROOT / '回测').glob('*.json')))
    quotes = paths.RAW_ROOT / 'tencent' / 'spot_quotes_http'
    latest_quotes = max(quotes.glob('dt=*'), default=None)
    if latest_quotes:
        sources.extend(sorted(latest_quotes.glob('*.bin')))
    return kit.today(), kit.files_sig(sources)


def _load_a3_model_json() -> dict | None:
    p = dca_kelly.MODEL_JSON_PATH
    if not p.exists():
        return None
    return kit.cached_sig('alloc-a3-model', p.stat().st_mtime_ns,
                          lambda: json.loads(p.read_text(encoding='utf-8')))


def _extract_4class_targets(data: dict) -> dict[str, float]:
    """将配置方案行归并为定投分流四大类权重（stock / gold / us / bond）。"""
    agg = {'stock': 0.0, 'gold': 0.0, 'us': 0.0, 'bond': 0.0}
    for row in data.get('rows', []):
        w = float(row.get('weight') or 0.0)
        if w <= 0:
            continue
        grp = str(row.get('group') or '')
        if row.get('is_stock_sleeve') or grp in ('STOCK_ALPHA', 'CN_EQ'):
            agg['stock'] += w
        elif grp == 'GOLD':
            agg['gold'] += w
        elif grp == 'GL_EQ':
            agg['us'] += w
        elif grp == 'BOND':
            agg['bond'] += w
    total = sum(agg.values())
    if total <= 0:
        return dict(dca_kelly.ANCHOR_WEIGHTS)
    return {k: round(v / total, 6) for k, v in agg.items()}


def _build_phase1_insights(as_of: str = '') -> dict:
    """聚合 A2 全市场 PIT ERP 温度计、A3 免卖出定投实证摘要与分数凯利（504D/252D）风险预算诊断。"""
    req_day = as_of.strip() or None
    erp_state = erp_allocation.compute_live_erp_state(as_of_day=req_day)
    erp_weights = erp_allocation._build_weights_dict(erp_state, mode='a2_2', non_eq_mode='bond_absorb')
    erp_doc = erp_allocation._load_erp_model_json() or {}
    quintiles = (erp_doc.get('quintile_forward_1y_test') or {}).get('mcap_pit', [])
    a2_strat = next(
        (s for s in (erp_doc.get('backtest_11y') or {}).get('strategies', []) if s.get('id') == 'erp_a2_2_core_tilt'),
        None,
    )
    erp_a2_2_metrics = None
    if a2_strat:
        mf = a2_strat['metrics_full']
        mo = a2_strat['metrics_oos']
        erp_a2_2_metrics = {
            'cagr': mf['cagr'],
            'sharpe': mf['sharpe'],
            'calmar': mf['calmar'],
            'max_dd': mf['max_dd'],
            'oos_cagr': mo['cagr'],
            'oos_dd': mo['max_dd'],
            'win_years': a2_strat['win_years'],
            'rebal_count': (a2_strat.get('trade_stats') or {}).get('rebal_count'),
        }

    a3_doc = _load_a3_model_json() or {}
    a3_cutoff = str((a3_doc.get('meta') or {}).get('data_cutoff') or '')
    snaps = a3_doc.get('live_api_snapshots') or {}
    if req_day is None and snaps.get('kelly_504d_core5') and snaps.get('kelly_252d_core5') and a3_cutoff >= erp_state['as_of']:
        kelly_504d = snaps['kelly_504d_core5']
        kelly_252d = snaps['kelly_252d_core5']
    else:
        ds = dca_kelly._load_core_dataset(as_of_day=req_day)
        kelly_504d = dca_kelly.compute_fractional_kelly_budget(as_of_day=req_day, fraction=0.25, window=504, _dataset=ds)
        kelly_252d = dca_kelly.compute_fractional_kelly_budget(as_of_day=req_day, fraction=0.25, window=252, _dataset=ds)

    k_study = ((a3_doc.get('fractional_kelly_study') or {}).get('pool_a_11y') or {}).get('results') or {}
    kelly_backtest = {}
    for key in ('w504_f25', 'w252_f25'):
        item = k_study.get(key)
        if item:
            f1 = item['fee_1x']
            kelly_backtest[key] = {
                'cagr': f1['metrics_full']['cagr'],
                'sharpe': f1['metrics_full']['sharpe'],
                'max_dd': f1['metrics_full']['max_dd'],
                'oos_cagr': f1['metrics_oos']['cagr'],
                'oos_dd': f1['metrics_oos']['max_dd'],
                'ann_turnover': f1['ann_turnover'],
            }

    dca_study = a3_doc.get('dca_xirr_study') or {}
    dca_paths = dca_study.get('paths') or {}
    p_pure = (dca_paths.get('init0_m1w') or {}).get('strategies') or {}
    p_10w = (dca_paths.get('init10w_m1w') or {}).get('strategies') or {}
    p_50w = (dca_paths.get('init50w_m2w') or {}).get('strategies') or {}
    dca_empirical = {
        'window': dca_study.get('window', '2015-07-01..2026-11-26'),
        'pure_dca_xirr': ((p_pure.get('no_sell_gap_plus_band') or {}).get('fee_1x') or {}).get('xirr'),
        'pure_dca_no_sell_xirr': ((p_pure.get('no_sell_gap') or {}).get('fee_1x') or {}).get('xirr'),
        'fee_saved_band_min_pct': (p_pure.get('no_sell_gap_plus_band') or {}).get('fee_saved_pct_1x'),
        'fee_saved_band_max_pct': (p_50w.get('no_sell_gap_plus_band') or {}).get('fee_saved_pct_1x'),
        'fee_saved_nosell_min_pct': (p_pure.get('no_sell_gap') or {}).get('fee_saved_pct_1x'),
        'fee_saved_nosell_max_pct': (p_50w.get('no_sell_gap') or {}).get('fee_saved_pct_1x'),
        'fee_saved_10w_band_pct': (p_10w.get('no_sell_gap_plus_band') or {}).get('fee_saved_pct_1x'),
    }

    w504 = kelly_504d['quarter_kelly_025']['weights']
    w252 = kelly_252d['quarter_kelly_025']['weights']
    a252_map = {a['asset']: a for a in kelly_252d.get('assets', [])}
    kelly_shift = {
        'gold_504': w504.get('gold', 0.0),
        'gold_252': w252.get('gold', 0.0),
        'gold_252_excess': (a252_map.get('gold') or {}).get('trailing_excess_return'),
        'bond_504': w504.get('bond', 0.0),
        'bond_252': w252.get('bond', 0.0),
        'stock_504': w504.get('stock', 0.0),
        'stock_252': w252.get('stock', 0.0),
        'us_504': w504.get('us', 0.0),
        'us_252': w252.get('us', 0.0),
        'cash_504': w504.get('cash', 0.0),
        'cash_252': w252.get('cash', 0.0),
    }

    return {
        'as_of': erp_state['as_of'],
        'erp_state': erp_state,
        'erp_weights_a2_2': erp_weights,
        'erp_quintiles': quintiles,
        'erp_a2_2_metrics': erp_a2_2_metrics,
        'kelly_504d': kelly_504d,
        'kelly_252d': kelly_252d,
        'kelly_backtest': kelly_backtest,
        'kelly_shift': kelly_shift,
        'dca_empirical': dca_empirical,
    }


def _load_clean_bench() -> dict | None:
    """动态读取 clean_11y_metrics.json 里的沪深 300 基准指标，彻底消除写死旧数。"""
    if CLEAN_METRICS_PATH.exists():
        raw = kit.cached_sig('alloc-clean-bench', kit.file_sig(CLEAN_METRICS_PATH),
                             lambda: json.loads(CLEAN_METRICS_PATH.read_text(encoding='utf-8')))
        bench = (raw.get('rules') or {}).get('benchmark_hs300')
        if bench:
            return bench
    return None


def _etf_premiums(etf_rows: list[dict], as_of: str) -> dict[str, dict]:
    """只展示在同一已收盘交易日可比较的 ETF 折溢价。"""
    from invest.modules.portfolio import rebalance_diff

    codes = [r['code'] for r in etf_rows]
    if not codes:
        return {}
    snapshots, _ = rebalance_diff.fetch_market_snapshots(codes)
    session = last_closed_session()
    out: dict[str, dict] = {}
    for r in etf_rows:
        c = r['code']
        snap = dict(snapshots.get(c, {}), code=c, name=r.get('name', ''))
        if snap.get('price_date') != as_of or round(float(r.get('close') or 0), 4) != round(snap.get('close') or 0, 4):
            snap['is_missing_price'] = True
        quote = etf_quote(snap, session)
        out[c] = {
            'nav': quote.get('unit_nav'),
            'nav_date': quote['nav_date'],
            'iopv': quote.get('iopv'),
            'iopv_date': quote.get('iopv_date'),
            'premium': quote['premium'],
            'premium_basis': quote.get('premium_basis'),
            'historical_premium': quote['historical_premium'],
            'historical_warning': quote['historical_warning'],
            'is_cross_border': quote['is_cross_border'],
            'is_high': quote['premium_alert'],
            'warning': quote['premium_warning'],
            'stale': not quote['premium_date_matched'],
        }
    return out


def _stock_liquidity(codes: list[str]) -> dict[str, float]:
    """个股近 20 个交易日日均成交额（元）。"""
    sec = kit.securities()
    sec = sec[sec['code'].isin(codes) & sec['instrument_type'].eq('STOCK')]
    sid_to_code = dict(zip(sec['security_id'], sec['code']))
    if not sid_to_code:
        return {}
    path = sorted((paths.STD_ROOT / 'daily_bars').glob('year=*/*.parquet'))[-1]
    df = pd.read_parquet(path, columns=['security_id', 'trading_date', 'amount'], filters=[('security_id', 'in', list(sid_to_code))])
    out: dict[str, float] = {}
    for sid, grp in df.groupby('security_id'):
        out[sid_to_code[sid]] = float(grp.sort_values('trading_date')['amount'].tail(20).mean())
    return out


def _risk_notes(data: dict, etf_premiums: dict[str, dict], stock_codes: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    etf_notes: dict[str, str] = {}
    for r in data['etf_rows']:
        c = r['code']
        pinfo = etf_premiums.get(c)
        if c not in CROSS_BORDER_ETFS and not (pinfo and pinfo['is_cross_border']):
            continue
        if pinfo and pinfo['premium'] is None:
            etf_notes[c] = "同日折溢价待核，份额仅供预览。"
        elif pinfo is not None:
            pct_str = f"{pinfo['premium'] * 100:+.2f}%"
            if pinfo['is_high']:
                etf_notes[c] = f"收盘溢价 {pct_str}，达到 2% 提醒线。超过 5% 时暂停新增买单。"
            elif pinfo['warning']:
                etf_notes[c] = f"收盘折价 {pct_str}，请核对两地交易时间和份额折算。"
            else:
                etf_notes[c] = f"跨境 ETF 当日溢价 {pct_str}（净值日 {pinfo['nav_date']}），低于 2% 警戒线"
        else:
            etf_notes[c] = '跨境 ETF 尚未采集净值，下单前请先到「场内外基金」页刷新溢价率'
    liq = {}
    if stock_codes:
        latest = max((paths.STD_ROOT / 'daily_bars').glob('year=*/*.parquet'))
        sig = (tuple(stock_codes), kit.files_sig([latest, kit.STD_SECURITIES_PATH]))
        liq = kit.cached_sig('alloc-liquidity', sig, lambda: _stock_liquidity(stock_codes))
    stock_notes = {c: f'流动性提醒：近 20 日日均成交额仅 {v / 1e4:,.0f} 万元，大额下单需分批、限价'
                   for c, v in liq.items() if v < LOW_LIQUIDITY_YUAN}
    return etf_notes, stock_notes


@router.get('/allocation')
def allocation_page(
    request: Request,
    scheme: str = alloc.DEFAULT_SCHEME,
    capital: float | str = 1000000.0,
    mode: str = 'etf',
    channel: str = '',
    share_class: str = 'A',
    account: str = '',
    concise: str = '',
):
    m = _norm_mode(channel or mode)
    sc = _norm_share_class(share_class)
    concise = concise or _default_concise(scheme)
    sources = _allocation_sources()
    full_data = _allocation(scheme, capital, sources, account)
    data = _list_view(full_data, concise, m)
    otc_plan = otc_funds.build_otc_allocation_plan(data, share_class=sc) if m == 'otc' else None
    etf_feeders = _etf_feeders(data['etf_rows'], sc) if m == 'etf' else {}
    etf_premiums = _etf_premiums(data['etf_rows'], data['as_of']) if m == 'etf' else {}
    stock_codes = [p['code'] for p in data['stock_picks']] if data['stock_picks'] else []
    etf_notes, stock_notes = _risk_notes(data, etf_premiums, stock_codes) if m == 'etf' else ({}, {})
    bench_metrics = _load_clean_bench()
    insights = kit.cached_sig('alloc-phase1-insights', sources, _build_phase1_insights)
    scheme_4class = _extract_4class_targets(data)
    erp_4class = {
        'stock': float(insights['erp_weights_a2_2']['stock_weight']),
        'gold': float(insights['erp_weights_a2_2']['etf_weights']['518880']),
        'us': float(insights['erp_weights_a2_2']['etf_weights']['513100']) + float(insights['erp_weights_a2_2']['etf_weights']['513500']),
        'bond': float(insights['erp_weights_a2_2']['etf_weights']['511010']),
    }
    initial_dca_plan = dca_kelly.plan_no_sell_dca(
        new_cash=DEFAULT_DCA_NEW_CASH,
        current_holdings=DEFAULT_DCA_HOLDINGS,
        target_weights=scheme_4class,
        min_trade=100.0,
    )
    live_radars = kit.cached_sig(
        'alloc-live-radars',
        live_risk_radars.radar_signature(kit.files_sig),
        live_risk_radars.build_all_live_radars,
    )
    return page(
        request,
        'allocation.html',
        account=account,
        data=data,
        concise_modes=CONCISE_MODES,
        min_commission=MIN_COMMISSION,
        etf_feeders=etf_feeders,
        etf_premiums=etf_premiums,
        etf_notes=etf_notes,
        stock_notes=stock_notes,
        bench_metrics=bench_metrics,
        insights=insights,
        live_radars=live_radars,
        scheme_4class=scheme_4class,
        erp_4class=erp_4class,
        default_dca_new_cash=DEFAULT_DCA_NEW_CASH,
        default_dca_holdings=DEFAULT_DCA_HOLDINGS,
        initial_dca_plan=initial_dca_plan,
        mode=m,
        share_class=sc,
        otc_plan=otc_plan,
        schemes=data["all_schemes"] if scheme in alloc.fund_portfolios.CATALOG else {**alloc.SCHEMES, **alloc._fund_schemes(full_data["capital"])},
        category_order=alloc.fund_portfolios.SCHEME_CATEGORY_ORDER,
        fund_catalog_ids=set(alloc.fund_portfolios.CATALOG),
        default_scheme=alloc.DEFAULT_SCHEME,
        quick_capitals=QUICK_CAPITALS,
    )


@router.get('/api/allocation')
def allocation_api(
    scheme: str = alloc.DEFAULT_SCHEME,
    capital: float | str = 1000000.0,
    mode: str = 'etf',
    channel: str = '',
    share_class: str = 'A',
    concise: str = '',
    account: str = '',
):
    m = _norm_mode(channel or mode)
    sc = _norm_share_class(share_class)
    data = _allocation(scheme, capital, account=account)
    if concise or m == 'otc':
        data = _list_view(data, concise or _default_concise(scheme), m)
    if m == 'otc':
        return {
            **data,
            'mode': 'otc',
            'share_class': sc,
            'otc_plan': otc_funds.build_otc_allocation_plan(data, share_class=sc),
        }
    return {**data, 'mode': 'etf', 'etf_premiums': _etf_premiums(data['etf_rows'], data['as_of'])}


@router.get('/api/allocation/phase1-insights')
def allocation_phase1_insights_api(as_of: str = ''):
    if not as_of.strip():
        return kit.cached_sig('alloc-phase1-insights', _allocation_sources(), _build_phase1_insights)
    return _build_phase1_insights(as_of=as_of)


@router.post('/api/allocation/dca-plan')
def allocation_dca_plan_api(req: DcaPlanRequest):
    target_w = req.target_weights
    target_label = '自定义目标权重'
    if target_w is None:
        if req.scheme == 'erp_gravity_balanced':
            ew = erp_allocation.compute_erp_gravity_weights(mode='a2_2')
            target_w = {
                'stock': float(ew['stock_weight']),
                'gold': float(ew['etf_weights']['518880']),
                'us': float(ew['etf_weights']['513100']) + float(ew['etf_weights']['513500']),
                'bond': float(ew['etf_weights']['511010']),
            }
            target_label = f"ERP 估值重力增强（A2-2，股票 {target_w['stock']*100:.1f}% / 国债 {target_w['bond']*100:.1f}%）"
        elif req.scheme == 'core_band_rebal':
            target_w = dict(dca_kelly.ANCHOR_WEIGHTS)
            target_label = '实盘主锚（45% 股票 / 20% 黄金 / 15% 美股 / 20% 国债）'
        else:
            live = _allocation(req.scheme, 1_000_000.0)
            target_w = _extract_4class_targets(live)
            target_label = f"{live['scheme']['short']}（四大类目标权重）"
    if not any(v > 0 for v in target_w.values()):
        raise HTTPException(422, "目标权重至少须有一项大于零")
    plan = dca_kelly.plan_no_sell_dca(
        new_cash=req.new_cash,
        current_holdings=req.current_holdings,
        target_weights=target_w,
        min_trade=req.min_trade,
        fee_scale=req.fee_scale,
    )
    return {
        **plan,
        'scheme': req.scheme,
        'target_label': target_label,
    }


@router.get('/allocation/export.csv')
def allocation_export_csv(
    scheme: str = alloc.DEFAULT_SCHEME,
    capital: float | str = 1000000.0,
    mode: str = 'etf',
    channel: str = '',
    share_class: str = 'A',
    concise: str = '',
    account: str = '',
):
    m = _norm_mode(channel or mode)
    sc = _norm_share_class(share_class)
    data = _allocation(scheme, capital, account=account)
    if concise or m == 'otc':
        data = _apply_concise(data, concise or _default_concise(scheme))
    cap = data['capital']

    buf = io.StringIO()
    writer = csv.writer(buf)

    if m == 'otc':
        plan = otc_funds.build_otc_allocation_plan(data, share_class=sc)
        writer.writerow([
            '资产大类', '场外基金代码', '基金名称', '份额类别', '对应原配置', '合同联接标的', '同指数场内替代',
            '目标权重(%)', '目标金额(元)', '单日参考申购额(元)', '渠道未安排(元)',
            '最新净值/万份收益', '净值日期', '申购状态', '单日限额', '申购费率或固定费用', '预计申购费(元)',
            '年运作费率(%)', '赎回费率说明', '限购与执行提醒',
        ])
        for r in plan['rows']:
            nav_str = '' if r['unit_nav'] is None else f"{r['unit_nav']:.4f}"
            if nav_str and r['is_money']:
                nav_str += '(万份)'
            buy_fee_str = r['fee_label']
            est_fee_str = f"{r['est_buy_fee']:.2f}" if r['est_buy_fee'] is not None else '未知'
            hold_fee_str = f"{r['annual_hold_fee'] * 100:.2f}" if r['annual_hold_fee'] is not None else '未知'
            writer.writerow([
                r['category_label'],
                r['code'],
                r['name'],
                r['share_class'],
                r['source_label'],
                r['contract_etf'] or '非联接',
                r['index_substitute_etf'] or '',
                f"{r['weight'] * 100:.2f}",
                f"{r['target_amount']:.2f}",
                f"{r['order_amount']:.2f}",
                f"{r['unallocated_amount']:.2f}",
                nav_str,
                r['nav_date'],
                r['purchase_status'],
                r['daily_limit_text'],
                buy_fee_str,
                est_fee_str,
                hold_fee_str,
                r['redeem_fee_desc'],
                ' '.join(filter(None, [r['limit_warning'], r['note'], '申购资料 ' + (r['purchase_updated_at'] or '日期未知')])),
            ])
        for row in plan['unmapped']:
            writer.writerow(['待匹配', '', row['name'], '', row['code'], '', '',
                             f"{row['weight']*100:.2f}", f"{row['target_amount']:.2f}", '0.00', '',
                             *([''] * 8), '保留原资产目标，尚无对应场外基金'])
        if plan['reserved_cash']:
            writer.writerow(['策略留现', '', '现金', '', '', '', '',
                             f"{plan['reserved_weight']*100:.2f}", f"{plan['reserved_cash']:.2f}", '0.00', '',
                             *([''] * 8), '方案目标现金，不参与申购'])
        writer.writerow([
            '合计',
            'TOTAL',
            f"场外申购合计（{plan['fund_count']} 只，{sc}类优先）",
            sc,
            data['scheme']['short'],
            '',
            '',
            '100.00',
            f"{plan['total_capital']:.2f}",
            f"{plan['total_order_amount']:.2f}",
            f"{plan['total_unallocated_amount']:.2f}",
            '',
            plan['as_of'],
            '',
            '',
            '',
            f"{plan['est_buy_fee_total']:.2f}" if not plan['unknown_fee_count'] else '未齐',
            '',
            '',
            f"本金 {plan['total_capital']:,.2f} 元 = 参考申购 {plan['total_order_amount']:,.2f} 元 + 渠道未安排 {plan['total_unallocated_amount']:,.2f} 元 + 策略留现 {plan['reserved_cash']:,.2f} 元 + 待匹配 {plan['unmapped_amount']:,.2f} 元。"
            f"申购资料 {plan['updated_at']}，未扣除已用额度。{plan['description']}",
        ])
        filename = f"allocation_otc_{sc}_{data['scheme_id']}_{int(cap)}_{plan['as_of'] or data['as_of']}.csv"
        return Response(
            content=buf.getvalue().encode('utf-8-sig'),
            media_type='text/csv; charset=utf-8',
            headers={'Content-Disposition': f'attachment; filename="{filename}"'},
        )

    es = data['execution_summary']
    writer.writerow([
        '资产类别', '代码', '名称', '角色/行业', '来源/规则',
        '占总资金权重(%)', '目标金额(元)', '参考价(元)',
        '参考股/份数', '参考金额(元)', '备注', '价格日期', '起买数量', '起买金额(元)',
        '距起买差额(元)', '未分配金额(元)', '状态',
    ])

    for r in data['etf_rows']:
        note = f"{r['trend']}；{r['note']}" if r['note'] else r['trend']
        if r.get('reference_shares'):
            note += f"。按市价折合 {r['reference_shares']:,} 份，暂未安排"
        writer.writerow([
            '场内ETF',
            r['code'],
            r['name'],
            r['role'],
            data['scheme']['short'],
            f"{r['weight'] * 100:.2f}",
            f"{r['amount']:.2f}",
            f"{r['close']:.3f}" if r['close'] else '',
            '' if r.get('pending_quote') else r['shares'],
            f"{r['actual_amount']:.2f}",
            note, r.get('price_date'), 100,
            '' if r.get('pending_quote') else f"{r['close'] * 100:.2f}",
            '' if r.get('pending_quote') or r['shares'] or not r['amount'] else f"{r['close'] * 100 - r['amount']:.2f}",
            f"{r['amount'] - r['actual_amount']:.2f}",
            '待核' if r.get('pending_quote') else ('已换算' if r['shares'] else '未分配'),
        ])

    for p in data['stock_picks']:
        writer.writerow([
            '港股个股' if p.get('is_hk') else 'A股个股',
            p['code'],
            p['name'],
            p['industry'],
            ' + '.join(p['sources']),
            f"{p['total_weight'] * 100:.2f}",
            f"{p['target_amount']:.2f}",
            f"{p['close']:.2f}" if p['close'] else '',
            '' if p['pending_quote'] else p['shares'],
            f"{p['actual_amount']:.2f}",
            p['note'], p['price_date'], p['lot_size'],
            f"{p['min_lot_amount']:.2f}" if p['min_lot_amount'] is not None else '',
            f"{p['shortfall']:.2f}" if p['shortfall'] is not None else '',
            f"{p['unallocated_amount']:.2f}",
            {'short':'目标不足起买额', 'quote':'待核价', 'unit':'待核每手股数', 'volume':'当日无量',
             'ready':'已换算', 'zero':'目标为零'}[p['lot_status']],
        ])

    apex_plan = data.get('apex_cta_plan')
    if apex_plan:
        if apex_plan.get('treasury_t_lots', 0) > 0:
            writer.writerow([
                '衍生品期货',
                apex_plan.get('treasury_t_contract') or 'T主力',
                '10年期国债期货（常驻多头）',
                '中金所利率期货',
                apex_plan.get('label') or data['scheme']['short'],
                f"{apex_plan.get('treasury_t_notional_pct', 0):.2f}",
                f"{apex_plan.get('treasury_t_actual_notional', 0):.2f}",
                f"{apex_plan['treasury_t_live_price']:.3f}" if apex_plan.get('treasury_t_live_price') else '',
                apex_plan['treasury_t_lots'],
                f"{apex_plan.get('treasury_t_margin', 0):.2f}",
                f"做多 {apex_plan['treasury_t_lots']} 手 · 参考金额列为占用保证金 · 实划期货现金 {apex_plan.get('futures_cash', 0):,.0f} 元内覆盖",
                apex_plan.get('treasury_t_as_of') or '',
                1, '', '', '0.00', '期货做多',
            ])
        for o in apex_plan.get('cta_orders') or []:
            writer.writerow([
                '衍生品期货',
                o.get('contract') or '',
                f"{o.get('name') or ''}（{o.get('direction') or ''}）",
                o.get('sector') or '商品CTA',
                apex_plan.get('label') or data['scheme']['short'],
                f"{(float(o.get('notional_rmb') or 0) / cap * 100):.2f}" if cap else '',
                f"{float(o.get('notional_rmb') or 0):.2f}",
                f"{o['live_price']:.2f}" if o.get('live_price') else '',
                o.get('lots') or 0,
                f"{float(o.get('margin_rmb') or 0):.2f}",
                f"{o.get('direction')}{o.get('abs_lots')}手 · 综合信号 {o.get('signal', 0):+.3f} · 参考金额列为占用保证金 · {o.get('exec_window') or ''}",
                apex_plan.get('cta_as_of') or '',
                1, '', '', '0.00', f"期货{o.get('direction') or ''}",
            ])

    concentration_notes = []
    for key, label in (("target", "个股目标"), ("reference", "整手参考")):
        metrics = (es.get("stock_concentration") or {}).get(key)
        if metrics:
            leader = metrics["largest_code"] if metrics["tied"] == 1 else f"{metrics['tied']} 只并列"
            concentration_notes.append(
                f"{label} {metrics['count']} 只，最大单股 {leader} {metrics['largest_amount']:.2f} 元"
                f"（本金的 {metrics['largest_weight']:.2%}），前 {min(5, metrics['count'])} 只合计"
                f" {metrics['top_five_amount']:.2f} 元（本金的 {metrics['top_five_weight']:.2%}），"
                f"个股仓内等效 {metrics['effective_count']:.2f} 只")
    if concentration_notes:
        concentration_notes.append(f"整手参考未计入待核 {es['stock_pending_count']} 只及不足起买额 {es['stock_short_count']} 只")
    writer.writerow([
        '留存现金',
        'CASH',
        '配置后未分配金额',
        '现金余额',
        '含策略留现与待核金额',
        f"{es['strategic_cash'] / cap * 100:.2f}" if cap else '',
        f"{es['strategic_cash']:.2f}",
        '',
        '',
        f"{es['cash_residual']:.2f}",
        f"截至 {data['as_of']}，未扣费。策略留现 {es['strategic_cash']:.2f}，个股取整 {es['stock_rounding']:.2f}，"
        f"基金取整 {es['etf_rounding']:.2f}，待核 {es['stock_pending_amount'] + es['stock_unassigned'] + es['etf_pending_amount']:.2f}"
        + "".join(f"。{note}" for note in concentration_notes),
        '', '', '', '', '', '汇总',
    ])

    filename = f"allocation_{data['scheme_id']}_{int(cap)}_{data['as_of']}.csv"
    return Response(
        content=buf.getvalue().encode('utf-8-sig'),
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )


def _load_dual_track_navs(def_scheme: str = 'p_vm30_dual_ai_v2') -> pd.DataFrame | None:
    if def_scheme == 'p_vm30_valboom4':
        p_tp = paths.DATA_ROOT / '回测' / 'pvm30_valboom4_trueprewarm_19y_navs.parquet'
        if p_tp.is_file():
            dtp = pd.read_parquet(p_tp)
            if 'PVM30_ValBoom4_TruePrewarm_19Y' in dtp.columns and 'AlphaMax_19Y' in dtp.columns:
                return pd.concat(
                    [dtp['PVM30_ValBoom4_TruePrewarm_19Y'].rename('def'), dtp['AlphaMax_19Y'].rename('agg')],
                    axis=1,
                ).dropna().sort_index()
    p_def = paths.DATA_ROOT / '回测' / 'round11b_nn_v2_19y_navs.parquet'
    p_agg = paths.DATA_ROOT / '回测' / 'alpha_max_valboom_eq3_19y_navs.parquet'
    if not p_def.is_file() or not p_agg.is_file():
        return None
    d1 = pd.read_parquet(p_def)
    d2 = pd.read_parquet(p_agg)
    c1 = 'Dual_v2_Neut_in_PVM30_19Y' if 'Dual_v2_Neut_in_PVM30_19Y' in d1.columns else d1.columns[0]
    c2 = 'AlphaMax_19Y_NAV' if 'AlphaMax_19Y_NAV' in d2.columns else d2.columns[0]
    df = pd.concat([d1[c1].rename('def'), d2[c2].rename('agg')], axis=1).dropna().sort_index()
    return df


def _calc_nav_metrics(nav: pd.Series, rf: float = 0.02) -> dict:
    s = nav.dropna()
    if len(s) < 20:
        return {'cagr': None, 'mdd': None, 'sharpe': None, 'omega_8': None}
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.25)
    cagr = float((s.iloc[-1] / s.iloc[0]) ** (1.0 / yrs) - 1.0)
    dd = float((s / s.cummax() - 1.0).min())
    dr = s.pct_change().dropna()
    vol = float(dr.std() * math.sqrt(252.0)) if len(dr) > 5 else 0.0
    sharpe = (cagr - rf) / vol if vol > 1e-9 else 0.0
    thr = (1.0 + 0.08) ** (1.0 / 252.0) - 1.0
    gains = float(dr[dr > thr].sub(thr).sum())
    losses = float((thr - dr[dr < thr]).sum())
    omega_8 = round(gains / losses, 2) if losses > 1e-9 else None
    return {'cagr': round(cagr, 4), 'mdd': round(dd, 4), 'sharpe': round(sharpe, 2), 'omega_8': omega_8}


def compute_dual_track_cockpit(
    w_def: float = 0.5,
    capital: float = 1_000_000.0,
    def_scheme: str = 'p_vm30_dual_ai_v2',
) -> dict:
    """确定性双轨分仓（防御 P-VM30 × 进取 Alpha-Max，0% 择时气囊）与跨轨净额轧差试算。"""
    if def_scheme not in ('p_vm30_dual_ai_v2', 'p_vm30_valboom4', 'p_vm30_dual_ai_v4_km', 'p_vm30_allweather'):
        def_scheme = 'p_vm30_dual_ai_v2'
    wd = max(0.0, min(1.0, float(w_def)))
    wa = round(1.0 - wd, 4)
    cap = max(0.0, float(capital))

    # 1) 19Y 实数净值月频再平衡合成 + 四大历史危机压力测试
    p_def = paths.DATA_ROOT / '回测' / 'round11b_nn_v2_19y_navs.parquet'
    p_agg = paths.DATA_ROOT / '回测' / 'alpha_max_valboom_eq3_19y_navs.parquet'
    p_tp = paths.DATA_ROOT / '回测' / 'pvm30_valboom4_trueprewarm_19y_navs.parquet'
    sig_files = [p_tp] if (def_scheme == 'p_vm30_valboom4' and p_tp.is_file()) else [p_def, p_agg]
    df = kit.cached_sig(
        f'dual-track-19y-navs-{def_scheme}',
        kit.files_sig(sig_files),
        lambda: _load_dual_track_navs(def_scheme),
    )
    metrics = {}
    crises = []
    if df is not None and len(df) > 60:
        r_d = df['def'].pct_change().fillna(0.0).to_numpy()
        r_a = df['agg'].pct_change().fillna(0.0).to_numpy()
        n = len(df)
        nav = [1.0] * n
        cd, ca = wd, wa
        prev_ym = (df.index[0].year, df.index[0].month)
        for i in range(1, n):
            pr = cd * r_d[i] + ca * r_a[i]
            cd *= (1.0 + r_d[i])
            ca *= (1.0 + r_a[i])
            tot = cd + ca
            if tot > 0:
                cd /= tot
                ca /= tot
            ym = (df.index[i].year, df.index[i].month)
            tc = 0.0
            if ym != prev_ym:
                turn = 0.5 * (abs(wd - cd) + abs(wa - ca))
                tc = turn * 0.0010
                cd, ca = wd, wa
                prev_ym = ym
            nav[i] = nav[i - 1] * (1.0 + pr - tc)
        s_nav = pd.Series(nav, index=df.index)
        metrics = {
            '19y': _calc_nav_metrics(s_nav),
            '10y': _calc_nav_metrics(s_nav.loc['2016-12-12':]),
            '5y': _calc_nav_metrics(s_nav.loc['2021-12-10':]),
            '3y': _calc_nav_metrics(s_nav.loc['2023-12-10':]),
        }
        crisis_defs = [
            ('2008 全球金融危机', '2008-01-02', '2009-01-05'),
            ('2015 A股去杠杆股灾', '2015-06-01', '2016-03-01'),
            ('2018 贸易战去杠杆熊市', '2018-01-25', '2019-01-04'),
            ('2022 美联储急加息股债双杀', '2022-01-04', '2022-11-01'),
        ]
        for label, s_dt, e_dt in crisis_defs:
            seg = s_nav.loc[s_dt:e_dt]
            if len(seg) >= 10:
                mdd = float((seg / seg.cummax() - 1.0).min())
                crises.append({
                    'label': label,
                    'period': f'{s_dt[:7]} ~ {e_dt[:7]}',
                    'mdd': round(mdd, 4),
                    'loss_wan': round(cap * abs(mdd) / 10000.0, 2),
                })

    # 2) 跨双轨净额轧差（禁止分头对敲下单）
    base_def_id = 'p_vm30_dual_ai_v2' if def_scheme == 'p_vm30_valboom4' else def_scheme
    d_alloc = alloc.compute_live_allocation(base_def_id, capital=cap) if wd > 0 else None
    a_alloc = alloc.compute_live_allocation('ballast_alpha_max', capital=cap) if (wa > 0 or def_scheme == 'p_vm30_valboom4') else None

    if def_scheme == 'p_vm30_valboom4' and d_alloc and a_alloc:
        # 双长老放行可选升级防御腿：复用 P-VM30 实时大类外壳权重，股票腿替换为与 Alpha-Max 20/20 同源的 ValBoom_Eq3 (cap=4) 蓝筹
        def_stk_w = float(d_alloc.get('stock_weight') or 0.0)
        a_picks = a_alloc.get('stock_picks') or []
        a_sum = sum(float(pk.get('total_weight') or 0.0) for pk in a_picks) or 1.0
        d_alloc = dict(d_alloc)
        d_alloc['stock_picks'] = [
            dict(pk, total_weight=def_stk_w * (float(pk.get('total_weight') or 0.0) / a_sum))
            for pk in a_picks
        ]
    if wa <= 0:
        a_alloc = None

    etf_map: dict[str, dict] = {}
    etf_def_codes, etf_agg_codes = set(), set()
    for src_tag, w_track, obj in (('def', wd, d_alloc), ('agg', wa, a_alloc)):
        if not obj or w_track <= 0:
            continue
        for r in obj.get('etf_rows') or []:
            c = str(r['code'])
            (etf_def_codes if src_tag == 'def' else etf_agg_codes).add(c)
            e = etf_map.setdefault(c, {
                'code': c, 'name': r['name'], 'role': r.get('role') or '',
                'weight': 0.0, 'close': float(r.get('close') or 0.0), 'tracks': [],
            })
            e['weight'] += w_track * float(r['weight'])
            if r.get('pending_quote'):
                e['close'] = 0.
            if src_tag not in e['tracks']:
                e['tracks'].append(src_tag)

    stock_map: dict[str, dict] = {}
    stk_def_codes, stk_agg_codes = set(), set()
    for src_tag, w_track, obj in (('def', wd, d_alloc), ('agg', wa, a_alloc)):
        if not obj or w_track <= 0:
            continue
        for pk in obj.get('stock_picks') or []:
            c = str(pk['code'])
            (stk_def_codes if src_tag == 'def' else stk_agg_codes).add(c)
            e = stock_map.setdefault(c, {
                'code': c, 'name': pk['name'], 'industry': pk.get('industry') or '',
                'weight': 0.0, 'close': float(pk.get('close') or 0.0), 'tracks': [],
            })
            e['weight'] += w_track * float(pk['total_weight'])
            if pk.get('pending_quote'):
                e['close'] = 0.
            if src_tag not in e['tracks']:
                e['tracks'].append(src_tag)

    netted_etfs = []
    for e in sorted(etf_map.values(), key=lambda x: -x['weight']):
        amt = cap * e['weight']
        px = e['close']
        shares = domestic_qty(e['code'], 'ETF', px, amt)
        netted_etfs.append({
            'code': e['code'], 'name': e['name'], 'role': e['role'],
            'weight': round(e['weight'], 4), 'target_amount': round(amt, 2),
            'close': px, 'shares': shares, 'actual_amount': round(shares * px, 2),
            'shared': len(e['tracks']) > 1,
        })

    netted_stocks = []
    for s in sorted(stock_map.values(), key=lambda x: -x['weight']):
        amt = cap * s['weight']
        px = s['close']
        shares = domestic_qty(s['code'], 'STOCK', px, amt)
        netted_stocks.append({
            'code': s['code'], 'name': s['name'], 'industry': s['industry'],
            'weight': round(s['weight'], 4), 'target_amount': round(amt, 2),
            'close': px, 'shares': shares, 'actual_amount': round(shares * px, 2),
            'shared': len(s['tracks']) > 1,
        })

    etf_actual = sum(x['actual_amount'] for x in netted_etfs)
    stk_actual = sum(x['actual_amount'] for x in netted_stocks)
    def_name = (
        'P-VM30 × ValBoom4（收益增强防御腿 · 20股同源）'
        if def_scheme == 'p_vm30_valboom4'
        else alloc.SCHEMES[def_scheme]['short']
    )
    def_disclosure = (
        '双轨试算可选 ValBoom4。19 年归档年化 12.46%，最大回撤 −17.0%。单边年换手约 240%，高于 Dual_v2 的 150%，近 5 年整手最大回撤为 −9.5%，Dual_v2 为 −7.0%。'
        if def_scheme == 'p_vm30_valboom4'
        else '原双轨的防御部分采用 Dual_v2 行业中性 30 股，近 5 年整手最大回撤 −7.0%，单边年换手约 150%。也可切换到 ValBoom4 比较。'
    )
    return {
        'schema': 'ballast.gbwm.dual_cockpit.v1.1',
        'def_scheme': def_scheme,
        'def_name': def_name,
        'def_options': [
            {'id': 'p_vm30_dual_ai_v2', 'label': 'Dual_v2（两套选股·低换手）'},
            {'id': 'p_vm30_valboom4', 'label': '增强 ValBoom4（20股合单·高复利）'},
        ],
        'def_disclosure': def_disclosure,
        'agg_scheme': 'ballast_alpha_max',
        'agg_name': alloc.SCHEMES['ballast_alpha_max']['short'],
        'w_def': round(wd, 4),
        'w_agg': round(wa, 4),
        'capital': cap,
        'metrics': metrics,
        'four_crisis_stress': crises,
        'netting_summary': {
            'overlap_etfs': len(etf_def_codes & etf_agg_codes),
            'overlap_stocks': len(stk_def_codes & stk_agg_codes),
            'total_etfs': len(netted_etfs),
            'total_stocks': len(netted_stocks),
            'stocks_buyable_100sh': sum(1 for x in netted_stocks if x['shares'] > 0),
            'total_actual_amount': round(etf_actual + stk_actual, 2),
            'cash_residual': round(max(0.0, cap - etf_actual - stk_actual), 2),
        },
        'netted_etfs': netted_etfs,
        'netted_stocks': netted_stocks[:20],
        'airbag_policy': '双盲审一致定案：进攻轨保持 0% 择时气囊（规避 N=1 拟合与 2015 急跌打脸），以确定性双轨分仓控制总组合回撤。',
        'asset_location_tips': [
            'A/C 类分水岭 T*=175 天：持仓超半年选 A 类免 0.25%/年销售服务费；短期波段再选 C 类。',
            '个人养老金 Y 份额税盾：每年 1.2 万抵扣个税、领取仅 3% 税率，优先放纳指/标普/红利联接 Y 份额。',
            'QDII 溢价 >1.5% 零 QDII 替代：香港互认（968061/968050）+ 港股通 ETF（03033/02800）+ 境内黄金/豆粕（518880/159985）。',
        ],
    }


@router.get('/api/allocation/dual-track')
def api_allocation_dual_track(
    w_def: float = 0.5,
    capital: float = 1_000_000.0,
    def_scheme: str = 'p_vm30_dual_ai_v2',
):
    return kit.clean_json(compute_dual_track_cockpit(w_def=w_def, capital=capital, def_scheme=def_scheme))


@router.get('/api/allocation/live-radars')
def api_allocation_live_radars():
    data = kit.cached_sig(
        'alloc-live-radars',
        live_risk_radars.radar_signature(kit.files_sig),
        live_risk_radars.build_all_live_radars,
    )
    return kit.clean_json(data)
