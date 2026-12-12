from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import HTMLResponse

from invest.app import kit
from invest.app.pages.mobile import _plain, device_from_request
from invest.modules.portfolio import live_returns


router = APIRouter()
NAV = [dict(group="线 1 · 持仓", title="我的收益", path="/my-returns", section="live_returns", order=10,
            icon='<path d="M1.5 2v12h13M3.5 10l3-4 3 2 4-5"/>')]
Period = Literal["day", "week", "month", "year", "all"]


@router.get("/api/m/my-returns")
def mobile_returns(response: Response, account: str = "", period: Period = "all",
                   device: dict = Depends(device_from_request)):
    response.headers["Cache-Control"] = "private, no-store"
    try:
        return _plain(live_returns.report(account, period))
    except live_returns.UnknownAccount as error:
        raise HTTPException(422, "请重新选择现有实盘账户") from error


@router.get("/my-returns", response_class=HTMLResponse)
def returns_page(request: Request, account: str = "", period: Period = "all"):
    try:
        report = live_returns.report(account, period)
    except live_returns.UnknownAccount:
        report = dict(reason="当前选择不属于可用实盘账户，请切换到实盘查看收益。", options=[])
    result = kit.page(request, "live_returns.html", account=account or "ALL_REAL", data=_plain(report),
                      period=period, periods=live_returns.PERIODS)
    result.headers["Cache-Control"] = "private, no-store"
    return result
