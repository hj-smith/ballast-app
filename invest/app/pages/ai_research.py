"""AI 投研中心及个股页签。"""
from __future__ import annotations

import json
from datetime import date

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse

from invest.app import kit
from invest.modules.research import multi_agent as research

router = APIRouter()
NAV = [dict(group='研究', title='AI 投研', path='/ai', section='ai_research', order=20,
            icon='<path d="M8 2l1.6 4.4L14 8l-4.4 1.6L8 14l-1.6-4.4L2 8l4.4-1.6Z"/>')]
kit.STOCK_PANELS.append(dict(key='ai', title='AI 辩论与追问', order=40))


def _security(code):
    security = kit.find_security(code) if code.strip() else None
    if security is None:
        raise HTTPException(404, '未找到该证券')
    return security


def _render(request, security, panel=False, account='', action='', output=None, error=None):
    sid = security['security_id']
    context = dict(sec=security, panel=panel, ai_action=action, ai_output=output, ai_error=error,
                   reports=research.debates(sid), notes=research.notes(sid), chat=research.conversation(sid),
                   fields=research.SCREEN_FIELDS, topics=research.TOPICS, account=account)
    if panel:
        return kit.fragment(request, 'stock_panel_ai.html', **context)
    return kit.page(request, 'ai_research.html', **context)


@router.get('/ai', response_class=HTMLResponse)
def ai_page(request: Request, code: str = '600036', account: str = ''):
    security = kit.find_security(code) if code.strip() else None
    if security is None:
        return kit.page(request, 'ai_research.html', account, sec=None, ai_error=f'未找到证券「{code}」')
    return _render(request, security, account=account)


@router.get('/stock/{code}/panel/ai', response_class=HTMLResponse)
def stock_panel(request: Request, code: str, account: str = ''):
    return _render(request, _security(code), panel=True, account=account)


@router.get('/ai/{code}/fact-pack', response_class=HTMLResponse)
def facts_view(request: Request, code: str, panel: bool = False, account: str = ''):
    security = _security(code)
    facts = research.build_fact_pack(security)
    return _render(request, security, panel=panel, account=account, action='facts', output=facts)


@router.get('/ai/{code}/report/{report_id}', response_class=HTMLResponse)
def report_view(request: Request, code: str, report_id: int, panel: bool = False, account: str = ''):
    security = _security(code)
    report = research.debate_report(security['security_id'], report_id)
    if report is None:
        raise HTTPException(404, '未找到该研究报告')
    return _render(request, security, panel=panel, account=account, action='debate',
                   output=dict(report['output'], id=report_id, facts=report['fact_pack']))


def _text(text, upload):
    return research.file_text(upload.filename, upload.file.read()) if upload and upload.filename else text


@router.post('/ai/{code}/run', response_class=HTMLResponse)
def run(request: Request, code: str, action: str = Form(...), panel: bool = Form(False),
        account: str = Form(''), text: str = Form(''), previous: str = Form(''),
        mode: str = Form('quick'), side: str = Form('看多'), url: str = Form(''),
        day: date | None = Form(None), disclosure: str | None = Form(None),
        upload: UploadFile | None = File(None), previous_file: UploadFile | None = File(None)):
    security = _security(code)
    sid = security['security_id']
    output, error = None, None
    try:
        if action == 'debate':
            facts = research.build_fact_pack(security)
            output = dict(research.run_debate(facts, mode), facts=facts)
        elif action == 'note':
            output = {'id': research.add_note(sid, side, _text(text, upload), url)}
        elif action == 'ask':
            output = research.ask(research.build_fact_pack(security), text)
        elif action == 'clear':
            research.clear_chat(sid)
        elif action == 'close_read':
            if disclosure is not None:
                material, title = research.disclosure_text(sid, disclosure)
            else:
                material, title = _text(text, upload), upload.filename if upload and upload.filename else '粘贴原文'
            output = research.close_read(sid, material, title)
        elif action == 'guidance_diff':
            output = research.guidance_diff(sid, _text(previous, previous_file), _text(text, upload))
        elif action == 'anomaly':
            output = research.anomaly(security, day)
        elif action == 'screen_proposal':
            output = research.propose(sid, text)
        elif action == 'screen':
            try:
                conditions = json.loads(text)
            except json.JSONDecodeError as exc:
                raise research.ResearchError('筛选条件格式错误，请重新确认条件表。') from exc
            output = research.screen(sid, conditions)
        else:
            raise HTTPException(404, '未找到该投研功能')
    except research.ResearchError as exc:
        error = str(exc)
    return _render(request, security, panel=panel, account=account, action=action, output=output, error=error)
