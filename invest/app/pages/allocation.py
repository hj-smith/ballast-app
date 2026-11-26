"""跨资产配置中心页面路由（支持「场内整手 ETF+个股」与「场外按金额申购」一键切换）。"""
from __future__ import annotations

import csv
import io
import json

import pandas as pd
from fastapi import APIRouter, Request
from fastapi.responses import Response

from invest.app import kit
from invest.app.kit import page
from invest.modules.allocation import engine as alloc
from invest.modules.data import otc_funds
from invest.modules.industry import store as ind_store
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

CLEAN_METRICS_PATH = paths.DATA_ROOT / '回测' / 'clean_11y_metrics.json'


def _norm_mode(mode: str) -> str:
    return 'otc' if str(mode).lower() == 'otc' else 'etf'


def _norm_share_class(share_class: str) -> str:
    return 'C' if str(share_class).upper() == 'C' else 'A'


def _clamp_capital(capital: float, mode: str = 'etf') -> float:
    low = 100.0 if mode == 'otc' else 10_000.0
    return max(low, min(float(capital or 1_000_000.0), 1_000_000_000.0))


CROSS_BORDER_ETFS = {'513100', '513500', '513030', '513520', '159920'}
CROSS_BORDER_HIGH_PREM = 0.02
LOW_LIQUIDITY_YUAN = 50_000_000


def _load_clean_bench() -> dict:
    """动态读取 clean_11y_metrics.json 里的沪深 300 基准指标，彻底消除写死旧数。"""
    if CLEAN_METRICS_PATH.exists():
        raw = json.loads(CLEAN_METRICS_PATH.read_text(encoding='utf-8'))
        bench = (raw.get('rules') or {}).get('benchmark_hs300')
        if bench:
            return bench
    return {'cagr': -0.007557, 'sharpe': -0.0327, 'max_dd': -0.456021, 'start_date': '2015-07-01', 'end_date': ''}


def _etf_premiums(etf_rows: list[dict], as_of: str) -> dict[str, dict]:
    """实时计算清单内各 ETF（含纳指/标普/德国/日经/恒生跨境 ETF）对最新单位净值的折溢价率。"""
    codes = [r['code'] for r in etf_rows]
    if not codes:
        return {}
    nav_rows = ind_store.navs(codes)
    latest_nav: dict[str, dict] = {}
    for row in nav_rows:
        c = row['code']
        if c not in latest_nav or row['as_of'] > latest_nav[c]['as_of']:
            latest_nav[c] = row

    out: dict[str, dict] = {}
    for r in etf_rows:
        c = r['code']
        nav_row = latest_nav.get(c)
        if not nav_row or not nav_row.get('unit_nav'):
            continue
        nav = float(nav_row['unit_nav'])
        prem = float(r['close']) / nav - 1.0
        if abs(prem) < 0.00005:
            prem = 0.0
        nav_date = str(nav_row['as_of'])
        out[c] = {
            'nav': nav,
            'nav_date': nav_date,
            'premium': prem,
            'is_cross_border': c in CROSS_BORDER_ETFS,
            'is_high': prem >= CROSS_BORDER_HIGH_PREM,
            'stale': bool(as_of and nav_date < as_of),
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


def _risk_notes(data: dict, etf_premiums: dict[str, dict]) -> tuple[dict[str, str], dict[str, str]]:
    etf_notes: dict[str, str] = {}
    for r in data['etf_rows']:
        c = r['code']
        if c not in CROSS_BORDER_ETFS:
            continue
        pinfo = etf_premiums.get(c)
        if pinfo is not None:
            pct_str = f"{pinfo['premium'] * 100:+.2f}%"
            if pinfo['is_high']:
                etf_notes[c] = f"高溢价警戒：当前溢价 {pct_str}（>2%，净值日 {pinfo['nav_date']}），暂缓追高或改场外联接"
            else:
                etf_notes[c] = f"跨境 ETF 当日溢价 {pct_str}（净值日 {pinfo['nav_date']}），低于 2% 警戒线"
        else:
            etf_notes[c] = '跨境 ETF 尚未采集净值，下单前请先到「场内外基金」页刷新溢价率'
    codes = [p['code'] for p in data['stock_picks']]
    liq = kit.cached(('alloc-liquidity', tuple(codes)), 600, lambda: _stock_liquidity(codes)) if codes else {}
    stock_notes = {c: f'流动性提醒：近 20 日日均成交额仅 {v / 1e4:,.0f} 万元，大额下单需分批、限价'
                   for c, v in liq.items() if v < LOW_LIQUIDITY_YUAN}
    return etf_notes, stock_notes


@router.get('/allocation')
def allocation_page(
    request: Request,
    scheme: str = 'core_band_rebal',
    capital: float = 1000000.0,
    mode: str = 'etf',
    share_class: str = 'A',
    account: str = '',
):
    m = _norm_mode(mode)
    sc = _norm_share_class(share_class)
    cap = _clamp_capital(capital, mode=m)
    data = alloc.compute_live_allocation(scheme, capital=cap)
    otc_plan = otc_funds.build_otc_allocation_plan(data, share_class=sc) if m == 'otc' else None
    etf_premiums = _etf_premiums(data['etf_rows'], data['as_of']) if m == 'etf' else {}
    etf_notes, stock_notes = _risk_notes(data, etf_premiums) if m == 'etf' else ({}, {})
    bench_metrics = _load_clean_bench()
    return page(
        request,
        'allocation.html',
        account=account,
        data=data,
        etf_premiums=etf_premiums,
        etf_notes=etf_notes,
        stock_notes=stock_notes,
        bench_metrics=bench_metrics,
        mode=m,
        share_class=sc,
        otc_plan=otc_plan,
        schemes=alloc.SCHEMES,
        quick_capitals=QUICK_CAPITALS,
    )


@router.get('/api/allocation')
def allocation_api(
    scheme: str = 'core_band_rebal',
    capital: float = 1000000.0,
    mode: str = 'etf',
    share_class: str = 'A',
):
    m = _norm_mode(mode)
    sc = _norm_share_class(share_class)
    cap = _clamp_capital(capital, mode=m)
    data = alloc.compute_live_allocation(scheme, capital=cap)
    if m == 'otc':
        return {
            **data,
            'mode': 'otc',
            'share_class': sc,
            'otc_plan': otc_funds.build_otc_allocation_plan(data, share_class=sc),
        }
    return {**data, 'mode': 'etf', 'etf_premiums': _etf_premiums(data['etf_rows'], data['as_of'])}


@router.get('/allocation/export.csv')
def allocation_export_csv(
    scheme: str = 'core_band_rebal',
    capital: float = 1000000.0,
    mode: str = 'etf',
    share_class: str = 'A',
):
    m = _norm_mode(mode)
    sc = _norm_share_class(share_class)
    cap = _clamp_capital(capital, mode=m)
    data = alloc.compute_live_allocation(scheme, capital=cap)

    buf = io.StringIO()
    writer = csv.writer(buf)

    if m == 'otc':
        plan = otc_funds.build_otc_allocation_plan(data, share_class=sc)
        writer.writerow([
            '资产大类', '场外基金代码', '基金名称', '份额类别', '对应原配置', '合同联接标的', '同指数场内替代',
            '目标权重(%)', '目标金额(元)', '今日可申购额(元)', '暂停/限额未安排余款(元)',
            '最新净值/万份收益', '净值日期', '申购状态', '单日限额', '优惠申购费率(%)', '预计申购费(元)',
            '年运作费率(%)', '赎回费率说明', '限购与执行提醒',
        ])
        for r in plan['rows']:
            nav_str = f"{r['unit_nav']:.4f}(万份)" if r['is_money'] else f"{r['unit_nav']:.4f}"
            buy_fee_str = f"{r['buy_fee'] * 100:.2f}" if r['buy_fee'] is not None else '未知'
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
                r['limit_warning'] or r['note'],
            ])
        writer.writerow([
            '合计',
            'TOTAL',
            f"场外申购合计（{plan['fund_count']} 只，{sc}类优先）",
            sc,
            data['scheme']['short'],
            '',
            '',
            '100.00',
            f"{plan['total_target_amount']:.2f}",
            f"{plan['total_order_amount']:.2f}",
            f"{plan['total_unallocated_amount']:.2f}",
            '',
            plan['as_of'],
            '',
            '',
            '',
            f"{plan['est_buy_fee_total']:.2f}",
            '',
            '',
            f"目标总资金 {plan['total_capital']:,.2f} 元 = 今日可申购 {plan['total_order_amount']:,.2f} 元 + 暂停/限额未安排 {plan['total_unallocated_amount']:,.2f} 元",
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
        '占总资金权重(%)', '目标金额(元)', '最新价(元)',
        '整手参考股/份数', '实买金额(元)', '备注',
    ])

    for r in data['etf_rows']:
        note = f"{r['trend']}；{r['note']}" if r['note'] else r['trend']
        writer.writerow([
            '场内ETF',
            r['code'],
            r['name'],
            r['role'],
            data['scheme']['short'],
            f"{r['weight'] * 100:.2f}",
            f"{r['amount']:.2f}",
            f"{r['close']:.3f}",
            r['shares'],
            f"{r['actual_amount']:.2f}",
            note,
        ])

    for p in data['stock_picks']:
        writer.writerow([
            'A股个股',
            p['code'],
            p['name'],
            p['industry'],
            ' + '.join(p['sources']),
            f"{p['total_weight'] * 100:.2f}",
            f"{p['target_amount']:.2f}",
            f"{p['close']:.2f}",
            p['shares'],
            f"{p['actual_amount']:.2f}",
            p['note'],
        ])

    writer.writerow([
        '留存现金',
        'CASH',
        '整手余款留存现金',
        '现金余额',
        '整手取整汇总',
        f"{(es['cash_residual'] / es['total_capital']) * 100:.2f}",
        '0.00',
        '',
        '',
        f"{es['cash_residual']:.2f}",
        f"实买合计 {es['total_actual_amount']:,.2f} 元 + 留存现金 {es['cash_residual']:,.2f} 元 = 总资金 {es['total_capital']:,.2f} 元（截至 {data['as_of']}）",
    ])

    filename = f"allocation_{data['scheme_id']}_{int(cap)}_{data['as_of']}.csv"
    return Response(
        content=buf.getvalue().encode('utf-8-sig'),
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )
