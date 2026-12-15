"""开放接口与联动页面。"""
import csv
import io
import sqlite3
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from invest.app import kit
from invest.modules.reporting import open_tools as tools

router = APIRouter()
NAV = [dict(group='数据', title='开放接口与联动', path='/open-api', section='open_api', order=40,
            icon='<path d="M6 3L1 8l5 5m4-10l5 5-5 5M9 2L7 14"/>')]
METRIC_NAMES = {'close': '收盘价', 'pe_ttm': '市盈率（近四季）', 'dividend_yield': '股息率'}


def _render(request, account, pool='', **context):
    pools, matched, pending = tools.watchlists(pool)
    metrics = {key: METRIC_NAMES[key] for key in tools.METRICS}
    return kit.page(request, 'open_api.html', account, pool=pool, pools=pools, matched=matched,
                    pending=pending, data_guide=tools.DATA_GUIDE, dictionary=tools.DICTIONARY,
                    sdk=tools.SDK, metrics=metrics, profiles=tools.excel_profiles(), **context)


@router.get('/open-api', response_class=HTMLResponse)
def open_api_page(request: Request, account: str = '', pool: str = '', done: str = ''):
    return _render(request, account, pool, done=done, privacy=False)


@router.post('/open-api/import')
def import_watchlist(pool: str = Form(...), account: str = Form(''), file: UploadFile = File(...)):
    _, total, pending = tools.import_watchlist(pool, file.filename, file.file.read(),
                                              kit.securities().to_dict('records'))
    return RedirectResponse(kit.page_url('/open-api', account=account, pool=pool,
                                         done=f'已保留 {total} 条，其中 {pending} 条待核对') + '#watchlist', status_code=303)


@router.post('/open-api/sql', response_class=HTMLResponse)
def query(request: Request, sql: str = Form(...), privacy: bool = Form(False),
          output: str = Form('table'), account: str = Form(''), pool: str = Form('')):
    try:
        result = tools.query_sql(sql, privacy, limit=200 if output == 'table' else None)
    except (ValueError, sqlite3.Error) as exc:
        if output != 'table':
            raise HTTPException(422, str(exc)) from exc
        page = _render(request, account, pool, sql=sql, privacy=privacy, sql_error=str(exc))
        page.status_code = 422
        return page
    # SQLite 的 BLOB 按十六进制表示，数值与 NULL 保持原类型。
    result['rows'] = [[v.hex() if isinstance(v, bytes) else v for v in row] for row in result['rows']]
    if output == 'json':
        return JSONResponse(result, headers={'Content-Disposition': 'attachment; filename="query.json"'})
    if output == 'csv':
        text = io.StringIO()
        writer = csv.writer(text)
        writer.writerow(result['columns'])
        writer.writerows(result['rows'])
        return Response(text.getvalue().encode('utf-8-sig'), media_type='text/csv',
                        headers={'Content-Disposition': 'attachment; filename="query.csv"'})
    return _render(request, account, pool, sql=sql, privacy=privacy, sql_result=result)


@router.post('/open-api/excel')
def refresh_excel(file: UploadFile = File(...), profile: str = Form(...), mappings: str = Form('')):
    if Path(file.filename).suffix.lower() != '.xlsx':
        raise HTTPException(422, '请上传 .xlsx 工作簿')
    try:
        output, missing = tools.refresh_workbook(file.file.read(), profile, mappings, kit.today(),
                                                  lambda code: kit.find_security(code) if code else None)
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc
    filename = quote(Path(file.filename).stem + '_已刷新.xlsx')
    return Response(output, media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                    headers={'Content-Disposition': f"attachment; filename*=UTF-8''{filename}",
                             'X-Excel-Missing-Count': str(len(missing)),
                             'X-Excel-Missing': quote('\n'.join(missing))})
