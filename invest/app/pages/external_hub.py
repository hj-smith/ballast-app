"""外部观点与研报库页面。"""
from datetime import timedelta
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from invest.app import kit
from invest.modules.reporting.open_tools import latest_close
from invest.modules.research import external

router = APIRouter()
NAV = [dict(group='研究', title='外部观点库', path='/external', section='external_hub', order=40,
            icon='<path d="M3 2h8l2 2v10H3zM5 6h6M5 9h6M5 12h4"/>')]


def _resolve(text):
    return kit.find_security(text) if text else None


def _code(text):
    if not text.strip():
        return ''
    security = _resolve(text)
    if security is None:
        raise HTTPException(422, f'未找到证券「{text}」')
    return security['code']


@router.get('/external', response_class=HTMLResponse)
def external_page(request: Request, account: str = '', tab: str = 'consensus', code: str = '',
                  year: str = '', q: str = '', tag: str = '', portfolio: str = '',
                  old: str = '', new: str = '', market: bool = False, done: str = ''):
    try:
        year = int(year) if year.strip() else None
    except ValueError as exc:
        raise HTTPException(422, '预测年份应为整数') from exc
    context = dict(tab=tab, code=code, year=year, q=q, tag=tag, portfolio=portfolio, old=old, new=new,
                   fields=external.FIELDS, done=done)
    today = kit.today()
    if tab == 'consensus' and code:
        symbol = _code(code)
        close, close_day = kit.cached(('external_close', symbol, today), 60,
                                      lambda: latest_close(_resolve(symbol)['security_id'], today))
        context.update(consensus=external.consensus(symbol, year, today, float(close) if close is not None else None),
                       close_day=close_day)
    elif tab == 'qa':
        context['rows'] = external.qa_search(_code(code), q, tag)
    elif tab == 'survey' and code:
        files = tuple((file, file.stat().st_mtime_ns) for file in sorted(external.DISCLOSURE_ROOT.glob('day=*/*.parquet')))
        official = kit.cached(('external_surveys', files), 300, external.official_surveys)
        context.update(code=_code(code), rows=external.survey_timeline(_code(code), official), coverage=len(files))
        context['compare_rows'] = [row for row in context['rows'] if row['source'] == '自建纪要' and row['summary']]
    elif tab == 'research':
        context['rows'] = external.document_search(q)
    elif tab == 'holding':
        context['periods'] = external.holding_periods()
        if portfolio and old and new:
            from invest.app.server import _held
            context['changes'] = external.holding_changes(portfolio, old, new, set(_held(account)) if account else set(), today)
    elif tab == 'crowd':
        context['rows'] = external.crowd_snapshots(_code(code))
        if market:
            context['market'] = kit.cached(('external_market', today), 60,
                                           lambda: external.market_crowding(today, kit.securities()))
            context['market_requested'] = True
    return kit.page(request, 'external_hub.html', account, **context)


@router.post('/external/record/{kind}')
async def record(request: Request, kind: str):
    if kind not in external.FIELDS:
        raise HTTPException(404, '未知记录类型')
    async with request.form() as form:
        file = form.get('file')
        try:
            records = (external.file_records(file.filename, await file.read())
                       if isinstance(file, UploadFile) and file.filename else [dict(form)])
            count = await run_in_threadpool(external.record, kind, records, _resolve)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        account = form.get('account', '')
        code = _code(str(records[0].get('code', records[0].get('证券代码', '')))) if records else ''
    return RedirectResponse(kit.page_url('/external', account=account, tab=kind, code=code,
                                         done=f'已归档 {count} 条记录'), status_code=303)


@router.post('/external/documents')
async def upload_document(request: Request):
    async with request.form() as form:
        file = form.get('file')
        if not isinstance(file, UploadFile) or not file.filename:
            raise HTTPException(422, '请选择研报文件')
        try:
            result = await run_in_threadpool(external.document_upload, file.filename, await file.read(),
                                              form.get('title', '').strip(), _code(form.get('code', '')))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        account = form.get('account', '')
    done = f"已归档 {result['pages']} 页，其中 {result['text_pages']} 页可检索"
    return RedirectResponse(kit.page_url(f"/external/documents/{result['id']}/1", account=account, done=done), status_code=303)


@router.get('/external/documents/{doc_id}/{page}', response_class=HTMLResponse)
def document(request: Request, doc_id: int, page: int, account: str = '', done: str = '', code: str = ''):
    row = external.document_page(doc_id, page)
    if not row:
        raise HTTPException(404, '未找到该文档页')
    row['code'] = _code(code) or row['code']
    return kit.page(request, 'external_hub.html', account, tab='research', doc=row, done=done,
                    ai_text='\f' * (page - 1) + f"{row['title']} · 原文第 {page} 页\n\n{row['body']}")
