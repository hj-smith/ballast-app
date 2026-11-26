"""外部观点与研报库页面：六个页签均展示真实来源/覆盖说明、一键导入入口及本地已有真实关联数据。"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from invest.app import kit
from invest.modules.reporting.open_tools import latest_close
from invest.modules.research import external
from invest.platform.runtime.paths import ACCOUNTS_DB, BUSINESS_DB

router = APIRouter()
NAV = [dict(group='研究', title='外部观点库', path='/external', section='external_hub', order=40,
            icon='<path d="M3 2h8l2 2v10H3zM5 6h6M5 9h6M5 12h4"/>')]

CSV_SAMPLES = {
    'consensus': ['600036', '中信证券', '2026-11-26', '2026', '5.92', '342000000000', '52.00', '买入'],
    'qa': ['600036', '上证e互动', '2026-11-25 10:00:00', '2026-11-26 16:30:00', '请介绍三季度净息差走势', '三季度净息差企稳回升…', '零售金融', ''],
    'survey': ['600036', '2026-11-20', '35', '中信证券、易方达基金等', '管理层表示资产质量保持稳健', ''],
    'holding': ['600036', '示例公募组合', '2026-09-30', '2026-10-28', '12000000', '0.0006', '510000000'],
    'crowd': ['600036', '雪球热度', '2026-11-26 15:00:00', '18', '92.5'],
}


def _resolve(text):
    return kit.find_security(text) if text else None


def _code(text):
    if not text.strip():
        return ''
    security = _resolve(text)
    if security is None:
        raise HTTPException(422, f'未找到证券「{text}」')
    return security['code']


def _sec_map() -> dict[str, dict]:
    return kit.securities().set_index('security_id')[['code', 'name']].to_dict('index')


def _focus_codes(account: str) -> set[str]:
    """收集本地真实/模拟持仓与自选池证券代码（用于高亮与关联过滤）。"""
    codes: set[str] = set()
    secs = _sec_map()
    if ACCOUNTS_DB.exists():
        with closing(sqlite3.connect(ACCOUNTS_DB)) as conn:
            for (sid,) in conn.execute("SELECT DISTINCT security_id FROM ledger_position_lot WHERE qty_remaining > 0"):
                if sid in secs:
                    codes.add(secs[sid]['code'])
    if BUSINESS_DB.exists():
        with closing(sqlite3.connect(BUSINESS_DB)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'invest_watchlist' in tables:
                for (sid,) in conn.execute("SELECT DISTINCT security_id FROM invest_watchlist"):
                    if sid in secs:
                        codes.add(secs[sid]['code'])
            if 'user_watchlist' in tables:
                for (c,) in conn.execute("SELECT DISTINCT code FROM user_watchlist WHERE code IS NOT NULL"):
                    codes.add(str(c))
            if 'port_paper_position' in tables:
                for (c,) in conn.execute("SELECT DISTINCT code FROM port_paper_position WHERE qty > 0"):
                    codes.add(str(c))
            if not codes and 'port_paper_order' in tables:
                for (c,) in conn.execute("SELECT DISTINCT code FROM port_paper_order WHERE status='PENDING' LIMIT 60"):
                    codes.add(str(c))
    return codes


def _coverage_stats() -> dict:
    """六个页签的真实已归档条数 + 本地关联数据源覆盖统计。"""
    stats = {k: 0 for k in ('consensus', 'qa', 'survey', 'research', 'holding', 'crowd')}
    local = dict(valuation=0, review=0, debate=0, disclosure=0, announcement=0, etf_snap=0, port_orders=0)
    if BUSINESS_DB.exists():
        with closing(sqlite3.connect(BUSINESS_DB)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for k, tbl in external.TABLES.items():
                if tbl in tables:
                    stats[k] = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            if 'ext_research_doc' in tables:
                stats['research'] = conn.execute("SELECT COUNT(*) FROM ext_research_doc").fetchone()[0]
            for key, tbl in (('valuation', 'valuation_run'), ('review', 'llm_candidate_review'),
                             ('debate', 'ai_debate_report'), ('announcement', 'market_announcement'),
                             ('etf_snap', 'etf_holding_snapshot'), ('port_orders', 'port_paper_order')):
                if tbl in tables:
                    local[key] = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    local['disclosure'] = len(list(external.DISCLOSURE_ROOT.glob('day=*/*.parquet')))
    return {'ext': stats, 'local': local}


def _local_consensus_refs(limit: int = 20) -> list[dict]:
    """读取本地最新估值主锚与 AI 候选评级作为内部对照参考（不冒充券商一致预期）。"""
    if not BUSINESS_DB.exists():
        return []
    secs = _sec_map()
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        conn.row_factory = sqlite3.Row
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        rows = []
        if 'valuation_run' in tables and 'valuation_result' in tables:
            vrows = conn.execute(
                """SELECT vr.security_id, vr.as_of, res.method, res.per_share, res.discount_premium
                   FROM valuation_run vr
                   JOIN valuation_result res ON vr.run_id = res.run_id
                   WHERE res.role = '主锚' AND res.per_share IS NOT NULL
                   ORDER BY vr.created_at DESC LIMIT ?""", (limit * 2,),
            ).fetchall()
            seen = set()
            for r in vrows:
                sid = r['security_id']
                if sid in seen or sid not in secs:
                    continue
                seen.add(sid)
                info = secs[sid]
                from invest.app.server import METHOD_LABELS
                rows.append({
                    'code': info['code'], 'name': info['name'],
                    'as_of': str(r['as_of'])[:10],
                    'method': METHOD_LABELS.get(r['method'], r['method']),
                    'per_share': float(r['per_share']),
                    'discount_premium': float(r['discount_premium']) if r['discount_premium'] is not None else None,
                })
                if len(rows) >= limit:
                    break
        if 'llm_candidate_review' in tables:
            rrows = conn.execute(
                """SELECT security_id, day, rule_id, output_json
                   FROM llm_candidate_review ORDER BY created_at DESC LIMIT ?""", (limit * 2,),
            ).fetchall()
            reviews = []
            seen_rev = set()
            for r in rrows:
                sid = r['security_id']
                if sid in seen_rev or sid not in secs:
                    continue
                seen_rev.add(sid)
                out = json.loads(r['output_json']) if r['output_json'] else {}
                rating = out.get('rating')
                if not rating:
                    continue
                info = secs[sid]
                reviews.append({
                    'code': info['code'], 'name': info['name'],
                    'day': r['day'], 'rating': rating,
                    'summary': (out.get('reasons') or [''])[0],
                })
                if len(reviews) >= limit:
                    break
            return {'valuations': rows, 'reviews': reviews}
    return {'valuations': [], 'reviews': []}


def _local_announcements(keywords: tuple[str, ...], code: str = '', limit: int = 40) -> list[dict]:
    """优先从全市场公告表 `market_announcement` 取数，再合并 `std/disclosures` 本地归档。"""
    results: list[dict] = []
    if BUSINESS_DB.exists():
        with closing(sqlite3.connect(BUSINESS_DB)) as conn:
            conn.row_factory = sqlite3.Row
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'market_announcement' in tables:
                sql = "SELECT code, name, title, category, published_at, trading_date, source, url FROM market_announcement"
                params: list = []
                if code:
                    sql += " WHERE code = ?"
                    params.append(code)
                sql += " ORDER BY trading_date DESC, published_at DESC LIMIT 400"
                for r in conn.execute(sql, params):
                    title = r['title'] or ''
                    if keywords and not any(k in title for k in keywords):
                        continue
                    results.append({
                        'code': r['code'], 'name': r['name'],
                        'survey_date': r['trading_date'] or str(r['published_at'])[:10],
                        'summary': title, 'source': r['source'], 'source_url': r['url'],
                        'institution_count': None, 'institutions': r['category'] or None,
                    })
                    if len(results) >= limit:
                        return results
    return results


def _local_research_summaries(limit: int = 20) -> list[dict]:
    """读取本地已生成的 AI 辩论与个股研判记录作为研报库默认关联。"""
    if not BUSINESS_DB.exists():
        return []
    secs = _sec_map()
    items = []
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        conn.row_factory = sqlite3.Row
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'ai_debate_report' in tables:
            for r in conn.execute("SELECT security_id, created_at, mode, output FROM ai_debate_report ORDER BY id DESC LIMIT ?", (limit,)):
                sec = secs.get(r['security_id'], {})
                out = json.loads(r['output']) if r['output'] else {}
                items.append({
                    'code': sec.get('code', r['security_id']),
                    'name': sec.get('name', ''),
                    'kind': f"多空辩论（{r['mode']}）",
                    'created_at': str(r['created_at'])[:16].replace('T', ' '),
                    'verdict': out.get('verdict', '—'),
                    'summary': (out.get('reasons') or [{}])[0].get('text', '') if isinstance(out.get('reasons'), list) and out.get('reasons') else '',
                })
    return items


def _local_etf_and_port_holdings() -> dict:
    """读取本地 ETF 重仓快照与 18 套组合模拟盘关注持仓，避免机构重仓页签空壳。"""
    if not BUSINESS_DB.exists():
        return {'etf_holdings': [], 'port_focus': []}
    with closing(sqlite3.connect(BUSINESS_DB)) as conn:
        conn.row_factory = sqlite3.Row
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        etf_rows = [dict(r) for r in conn.execute(
            "SELECT code, holding_code, holding_name, weight, as_of, source FROM etf_holding_snapshot ORDER BY code, weight DESC LIMIT 40"
        )] if 'etf_holding_snapshot' in tables else []
        port_focus = []
        if 'port_paper_order' in tables:
            port_focus = [dict(r) for r in conn.execute(
                """SELECT code, name, COUNT(DISTINCT account_id) AS port_count, SUM(qty) AS total_qty
                   FROM port_paper_order WHERE status='PENDING' AND side='BUY'
                   GROUP BY code, name ORDER BY port_count DESC, total_qty DESC LIMIT 25"""
            )]
    return {'etf_holdings': etf_rows, 'port_focus': port_focus}


@router.get('/external/template/{kind}.csv')
def download_template(kind: str):
    if kind not in external.FIELDS:
        raise HTTPException(404, '未知模板类型')
    headers = list(external.FIELDS[kind].keys())
    sample = CSV_SAMPLES.get(kind, [])
    lines = [','.join(headers), ','.join(sample)]
    body = ('\ufeff' + '\n'.join(lines) + '\n').encode('utf-8')
    return Response(body, media_type='text/csv; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename={kind}_template.csv'})


@router.get('/external', response_class=HTMLResponse)
def external_page(request: Request, account: str = '', tab: str = 'consensus', code: str = '',
                  year: str = '', q: str = '', tag: str = '', portfolio: str = '',
                  old: str = '', new: str = '', market: bool = False, done: str = ''):
    try:
        year = int(year) if year.strip() else None
    except ValueError as exc:
        raise HTTPException(422, '预测年份应为整数') from exc
    today = kit.today()
    coverage_stats = kit.cached(('external_coverage', today), 30, _coverage_stats)
    focus_codes = kit.cached(('external_focus', account, today), 60, lambda: _focus_codes(account))

    context = dict(
        tab=tab, code=code, year=year, q=q, tag=tag, portfolio=portfolio, old=old, new=new,
        fields=external.FIELDS, done=done, coverage_stats=coverage_stats,
        focus_codes=sorted(focus_codes)[:12],
    )

    if tab == 'consensus':
        if code:
            symbol = _code(code)
            close, close_day = kit.cached(('external_close', symbol, today), 60,
                                          lambda: latest_close(_resolve(symbol)['security_id'], today))
            context.update(consensus=external.consensus(symbol, year, today, float(close) if close is not None else None),
                           close_day=close_day)
        else:
            with external.database() as conn:
                archived = [dict(r) for r in conn.execute(
                    "SELECT code, COUNT(*) AS n, MAX(report_date) AS latest FROM ext_consensus_estimate "
                    "GROUP BY code ORDER BY latest DESC LIMIT 20"
                )]
            context['archived_consensus'] = archived
            context['local_refs'] = kit.cached(('external_local_consensus', today), 60, _local_consensus_refs)

    elif tab == 'qa':
        context['rows'] = external.qa_search(_code(code), q, tag)
        if not context['rows']:
            context['local_notices'] = _local_announcements(('问答', '互动', '说明会', '投资者'), _code(code), 30)

    elif tab == 'survey':
        files = tuple((file, file.stat().st_mtime_ns) for file in sorted(external.DISCLOSURE_ROOT.glob('day=*/*.parquet')))
        official = kit.cached(('external_surveys', files), 300, external.official_surveys)
        ann_surveys = _local_announcements(('调研', '投资者关系', '业绩说明会', '接待'), _code(code) if code else '', 40)
        if code:
            sym = _code(code)
            rows = external.survey_timeline(sym, official)
            seen = {(r.get('survey_date'), r.get('summary')) for r in rows}
            for r in ann_surveys:
                if (r.get('survey_date'), r.get('summary')) not in seen:
                    rows.append(r)
            rows.sort(key=lambda r: r.get('survey_date') or '', reverse=True)
            context.update(code=sym, rows=rows, coverage=len(files))
            context['compare_rows'] = [row for row in rows if row['source'] == '自建纪要' and row['summary']]
        else:
            # 默认视图：合并本地全市场公告调研记录 + std/disclosures 投资者关系公告 + 自建纪要
            with external.database() as conn:
                own = [dict(row, source='自建纪要') for row in conn.execute(
                    "SELECT * FROM ext_ir_survey ORDER BY survey_date DESC LIMIT 20"
                )]
            combined = own + ann_surveys + official
            combined.sort(key=lambda r: r.get('survey_date') or '', reverse=True)
            dedup, seen = [], set()
            for r in combined:
                key = (r.get('code'), r.get('survey_date'), r.get('summary'))
                if key in seen:
                    continue
                seen.add(key)
                dedup.append(r)
                if len(dedup) >= 50:
                    break
            context.update(rows=dedup, coverage=len(files), compare_rows=[])

    elif tab == 'research':
        context['rows'] = external.document_search(q) if q.strip() else []
        with external.database() as conn:
            context['docs'] = [dict(r) for r in conn.execute(
                "SELECT id, code, title, pages FROM ext_research_doc ORDER BY id DESC LIMIT 30"
            )]
        context['local_ai_reports'] = kit.cached(('external_ai_reports', today), 60, _local_research_summaries)

    elif tab == 'holding':
        context['periods'] = external.holding_periods()
        if portfolio and old and new:
            from invest.app.server import _held
            context['changes'] = external.holding_changes(portfolio, old, new, set(_held(account)) if account else set(), today)
        context['local_holdings'] = kit.cached(('external_local_holdings', today), 60, _local_etf_and_port_holdings)

    elif tab == 'crowd':
        context['rows'] = external.crowd_snapshots(_code(code))
        if market or not code.strip():
            context['market'] = kit.cached(('external_market', today), 300,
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
    today = kit.today()
    coverage_stats = kit.cached(('external_coverage', today), 30, _coverage_stats)
    return kit.page(request, 'external_hub.html', account, tab='research', doc=row, done=done,
                    coverage_stats=coverage_stats,
                    ai_text='\f' * (page - 1) + f"{row['title']} · 原文第 {page} 页\n\n{row['body']}")
