"""跨资产配置中心页面路由。"""
from __future__ import annotations

import csv
import io

from fastapi import APIRouter, Request
from fastapi.responses import Response

from invest.app.kit import page
from invest.modules.allocation import engine as alloc

router = APIRouter()
NAV = [dict(group='线 2 · 选股', title='跨资产配置', path='/allocation', section='allocation', order=13,
            icon='<path d="M8 2a6 6 0 1 0 6 6H8V2Zm1.5 0A6 6 0 0 1 14 6.5H9.5V2Z"/>')]

QUICK_CAPITALS = (
    (100_000, "10万"),
    (300_000, "30万"),
    (500_000, "50万"),
    (1_000_000, "100万"),
    (3_000_000, "300万"),
)


def _clamp_capital(capital: float) -> float:
    return max(10_000.0, min(float(capital or 1_000_000.0), 1_000_000_000.0))


@router.get('/allocation')
def allocation_page(request: Request, scheme: str = 'core_band_rebal', capital: float = 1000000.0, account: str = ''):
    cap = _clamp_capital(capital)
    data = alloc.compute_live_allocation(scheme, capital=cap)
    return page(
        request,
        'allocation.html',
        account=account,
        data=data,
        schemes=alloc.SCHEMES,
        quick_capitals=QUICK_CAPITALS,
    )


@router.get('/api/allocation')
def allocation_api(scheme: str = 'core_band_rebal', capital: float = 1000000.0):
    return alloc.compute_live_allocation(scheme, capital=_clamp_capital(capital))


@router.get('/allocation/export.csv')
def allocation_export_csv(scheme: str = 'core_band_rebal', capital: float = 1000000.0):
    cap = _clamp_capital(capital)
    data = alloc.compute_live_allocation(scheme, capital=cap)
    es = data['execution_summary']

    buf = io.StringIO()
    writer = csv.writer(buf)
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
