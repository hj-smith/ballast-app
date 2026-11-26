"""跨资产配置中心页面路由。"""
from __future__ import annotations

from fastapi import APIRouter, Request

from invest.app.kit import page
from invest.modules.allocation import engine as alloc

router = APIRouter()
NAV = [dict(group='线 2 · 选股', title='跨资产配置', path='/allocation', section='allocation', order=13,
            icon='<path d="M8 2a6 6 0 1 0 6 6H8V2Zm1.5 0A6 6 0 0 1 14 6.5H9.5V2Z"/>')]


@router.get('/allocation')
def allocation_page(request: Request, scheme: str = 'core_band_rebal', capital: float = 1000000.0, account: str = ''):
    cap = max(10000.0, min(float(capital or 1000000.0), 1_000_000_000.0))
    data = alloc.compute_live_allocation(scheme, capital=cap)
    return page(request, 'allocation.html', account=account, data=data, schemes=alloc.SCHEMES)


@router.get('/api/allocation')
def allocation_api(scheme: str = 'core_band_rebal', capital: float = 1000000.0):
    return alloc.compute_live_allocation(scheme, capital=capital)
