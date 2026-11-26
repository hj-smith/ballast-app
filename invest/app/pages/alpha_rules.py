"""实证选股规则工作台和程序化扫描接口。"""
from datetime import date
import csv
import io
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from invest.app.kit import cached, fragment, page
from invest.modules.screening import alpha_rules as alpha

ADAPTIVE_ML_SNAPSHOT_PATH = Path(__file__).resolve().parents[2] / "modules" / "screening" / "adaptive_ml_snapshot.json"

router = APIRouter()
NAV = [dict(group='线 2 · 选股', title='实证选股规则', path='/alpha-rules', section='alpha_rules', order=12,
            icon='<path d="M2 13L5.5 8.5l3 2.5L13.5 3.5M10.5 3.5h3v3"/>')]

TUNABLE = dict(top_k='入选数量', min_amt20='20 日均成交额下限（元）',
               breadth_center='广度中心 / 门槛（小数）', sector_cap='单行业持仓上限',
               yield_floor='股息率下限（小数）', trim='成交额剔除比例', buffer='缓冲倍数',
               rs='RS20 下限', dry='缩量比上限', narrow='波动比上限', ignite='当日量比下限')
FACTORS = dict(amt20='20 日均成交额（元）', cash_vol20='20 日波动', ocf_ni='经营现金流 / 净利润',
               roe='ROE', yield12='12M 股息率', yield_blend='混合股息率', dividend_years='连续派息年数',
               div_vol20='20 日波动', div_vol60='60 日波动', vol60='60 日波动', amp20='20 日振幅',
               pos60='60 日上涨天数占比', abs_gap20='距 MA20 偏离绝对值', dry='缩量比', narrow='波动比',
               ignite='当日量比', rs20='RS20', slope20='MA20 抬升', gap20='距 MA20 偏离', ret1='单日涨幅',
               gpa='毛利/总资产', accruals='会计应计项', fcf_a='自由现金流/总资产', fcf_yield='自由现金流收益率',
               turn20='20 日真实换手率', ep='盈利收益率(E/P)', bp='账面市值比(B/P)',
               delta_roe='ΔROE(盈利改善)', asset_growth='总资产增速')


def _adaptive_ml_snapshot() -> dict:
    return cached(
        'adaptive-ml-snapshot',
        300,
        lambda: json.loads(ADAPTIVE_ML_SNAPSHOT_PATH.read_text(encoding='utf-8')),
    )


def _rule(rule_id):
    if rule_id not in alpha.ALPHA_RULES:
        raise HTTPException(404, '未找到该实证规则')
    return alpha.ALPHA_RULES[rule_id]


def _overrides(fields):
    return {key: fields[key] for key in TUNABLE if fields.get(key) not in (None, '')}


def _scan(rule_id, day, overrides=None):
    if rule_id:
        _rule(rule_id)
        return {rule_id: alpha.scan_rule(rule_id, day, overrides)}
    return alpha.scan_all(day)


def _context(rule, day, account, results=None, saved=False, choices=()):
    return dict(rules=alpha.ALPHA_RULES, rule=rule, day=day or '', account=account,
                results=results, fields=TUNABLE, factors=FACTORS, saved=saved, presets=choices)


@router.get('/alpha-rules')
def workbench(request: Request, rule: str = '', day: date | None = None, account: str = '',
              scan_body: bool = False, preset: int | None = None):
    if rule:
        _rule(rule)
    if scan_body:
        choices = alpha.presets()
        selected = next((item for item in choices if item['id'] == preset and item['rule_id'] == rule), None)
        results = _scan(rule, day, selected['params'] if selected else None)
        return fragment(request, 'alpha_rules.html', partial=True, **_context(rule, day, account, results, choices=choices))
    return page(
        request,
        'alpha_rules.html',
        preset=preset,
        evidence=alpha.snapshot(),
        adaptive_ml=_adaptive_ml_snapshot(),
        **_context(rule, day, account),
    )


def _render_scan(request, fields, save=False):
    rule = fields['rule']
    _rule(rule)
    day = date.fromisoformat(fields['day']) if fields.get('day') else None
    account = fields.get('account', '')
    overrides = _overrides(fields)
    if save:
        alpha.save_preset(rule, fields['name'], overrides)
    return fragment(request, 'alpha_rules.html', partial=True,
                    **_context(rule, day, account, _scan(rule, day, overrides), saved=save, choices=alpha.presets()))


@router.post('/alpha-rules/scan')
async def tune(request: Request):
    fields = {**request.query_params, **await request.form()}
    return await run_in_threadpool(_render_scan, request, fields)


@router.post('/alpha-rules/preset')
async def save(request: Request):
    fields = {**request.query_params, **await request.form()}
    return await run_in_threadpool(_render_scan, request, fields, save=True)


@router.get('/alpha-rules/{rule_id}/export.csv')
def export(request: Request, rule_id: str, day: date | None = None):
    _rule(rule_id)
    result = alpha.scan_rule(rule_id, day, _overrides(request.query_params))
    text = io.StringIO()
    columns = ['日期', '分组', '证券代码', '证券名称', '收盘价', '申万一级行业', '名次', '得分',
               *(FACTORS[field] for field in result['columns'])]
    writer = csv.writer(text)
    writer.writerow(columns)
    for group, label in [('top', '入选'), ('buffer', '缓冲保留区')]:
        for row in result[group]:
            writer.writerow([result['day'], label, row['code'], row['name'], row['close'], row['industry'],
                             row['rank'], row['score'], *(row[field] for field in result['columns'])])
    return Response(text.getvalue().encode('utf-8-sig'), media_type='text/csv', headers={
        'Content-Disposition': f'attachment; filename="{rule_id}-{result["day"]}.csv"'})


@router.get('/api/alpha-rules')
def catalog():
    return dict(rules=alpha.ALPHA_RULES, evidence=alpha.snapshot(), adaptive_ml=_adaptive_ml_snapshot())


@router.get('/api/alpha-rules/{rule_id}/scan')
def scan_api(request: Request, rule_id: str, day: date | None = None):
    _rule(rule_id)
    return alpha.scan_rule(rule_id, day, _overrides(request.query_params))
