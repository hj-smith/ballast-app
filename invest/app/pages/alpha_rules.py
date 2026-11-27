"""实证选股规则工作台和程序化扫描接口。"""
from datetime import date
import csv
import io
import json
import math
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from invest.app.kit import cached, fragment, page
from invest.modules.backtest.multi_year import load_clean_11y_metrics
from invest.modules.research import event_veto as ev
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
    clean = load_clean_11y_metrics(rebuild_if_missing=False)
    clean_tag = clean.get("generation_id") or clean.get("computed_at") if clean else None
    snap_mtime = ADAPTIVE_ML_SNAPSHOT_PATH.stat().st_mtime

    def build():
        data = json.loads(ADAPTIVE_ML_SNAPSHOT_PATH.read_text(encoding='utf-8'))
        dc = ((clean or {}).get("schemes") or {}).get("dual_core_nn_balanced")
        if not dc:
            return data
        cagr, sharpe, max_dd = dc["cagr"], dc["sharpe"], dc["max_dd"]
        data.setdefault("highlights", {}).update({
            "dual_core_bal_cagr_9y": cagr,
            "dual_core_bal_sharpe_9y": sharpe,
            "dual_core_bal_dd_9y": max_dd,
        })
        aud = data.setdefault("meta", {}).setdefault("elder_audit_summary", {})
        aud.update({
            "dual_strict_9y_cagr": cagr,
            "dual_strict_9y_sharpe_rf2": sharpe,
            "dual_strict_9y_dd": max_dd,
        })
        note = (
            f"静态基本面与小神经网络 50/50 对冲（相关性约 0.58），rf=2% 夏普 0.68；"
            f"叠加核卫严格重放（干净 11 年基石 + 外部小神经 9 年融合）年化 {cagr * 100:+.2f}%、"
            f"夏普 {sharpe:.2f}、回撤 −{abs(max_dd) * 100:.2f}%，建议先影子盘观察 12 个月。"
        )
        for row in data.get("stock_models", []):
            if row.get("id") == "dual_all":
                row["note"] = note
        return data

    return cached(("adaptive-ml-snapshot", snap_mtime, clean_tag), 300, build)


def _sanitize_json(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


_RULE_COMPARISON_SPECS = [
    (
        "five_core_combo",
        "核心组合 · VETO_ADAPTIVE",
        "highlight",
        "工业核心接 V1–V6 全盾，纯红利仅接 V1 + 资不抵债",
        "主组合按行业属性自适应叠加：工业 4 规则接全盾、纯红利低波仅守硬底线，收益、夏普、回撤与 2× 费率全线增厚。",
    ),
    (
        "five_core_equal",
        "核心组合（等权）· VETO_ADAPTIVE",
        "highlight",
        "同上（五项等权汇总）",
        "验证非权重敏感：等权口径下叠加 VETO_ADAPTIVE 同样显著增厚年化与夏普。",
    ),
    (
        "lowturn_fcf_dividend@1",
        "工业核心 · 全盾 V1–V6",
        "core",
        "全盾 V1–V6",
        "非金融高现金流低换手核心锚，排雷后显著剔除周期反转与业绩断崖陷阱。",
    ),
    (
        "gross_quality_accrual@1",
        "工业核心 · 全盾 V1–V6",
        "core",
        "全盾 V1–V6",
        "高毛利低应计池叠加 V1–V6 后进一步过滤突发亏损与偿债危机，回撤同步收窄。",
    ),
    (
        "fscore_deep_value@1",
        "工业核心 · 全盾 V1–V6",
        "core",
        "全盾 V1–V6",
        "深度价值池天然易遇价值陷阱，排雷层对伪便宜/业绩断崖标的拦截收益弹性最大。",
    ),
    (
        "lowvol_cash_large@1",
        "工业核心 · 全盾 V1–V6",
        "core",
        "全盾 V1–V6",
        "中大盘低波现金流池叠加全盾后大幅压降最大回撤，同时提升全周期与样本外年化。",
    ),
    (
        "dividend_lowvol_hold@1",
        "纯红利低波 · 仅硬底线",
        "dividend",
        "仅硬底线（V1 + 资不抵债）",
        "含银行/公用事业及高息周期股，原始暴雷持仓已为 0；若强加 V1–V6 全盾反而会误杀周期股单季波动导致收益回落，故仅接硬风险底线。",
    ),
    (
        "dividend_lowvol_smooth@1",
        "纯红利低波 · 仅硬底线",
        "dividend",
        "仅硬底线（V1 + 资不抵债）",
        "纯现金红利低波含金融与平滑仓位控制，原始暴雷率极低，仅守硬风险底线即可保持低波稳健特征。",
    ),
    (
        "lowvol_cash_sectorcap@1",
        "观察级小盘 · 不强加全盾",
        "observe",
        "不强加全盾（实证对照）",
        "全市场不剔除小盘且强行单行业上限 3 只，强加全盾会迫使补位下沉至更弱标的并推高换手，实证收益下滑，明确不强加全盾。",
    ),
]

_SHIELD_ORDER = [
    ("V1_RISK_ALERT_COOLDOWN", "V1", "FULL_2015_2026"),
    ("V4_DEBT_LIQUIDITY_CRISIS", "V4", "FULL_2015_2026"),
    ("V2_LOSS_CASH_COLLAPSE", "V2", "FULL_2015_2026"),
    ("V5_EARNINGS_CLIFF", "V5", "FULL_2015_2026"),
    ("V6_FINANCIAL_ANOMALY", "V6", "FULL_2015_2026"),
    ("V3_HIGH_ACCRUAL_AR", "V3", "FULL_2015_2026"),
    ("STRICT_V1_V2_V4_V6", "STRICT", "COMBO_2015_2026"),
    ("FULL_V1_TO_V6", "FULL", "COMBO_2015_2026"),
]


def _event_veto_snapshot() -> dict | None:
    if not ev.MODEL_JSON_PATH.exists():
        return None
    mtime = ev.MODEL_JSON_PATH.stat().st_mtime

    def build() -> dict:
        data = _sanitize_json(json.loads(ev.MODEL_JSON_PATH.read_text(encoding="utf-8")))
        vbc = data.get("veto_backtest_comparison") or {}
        base_map = vbc.get("base") or {}
        adap_map = vbc.get("veto_adaptive") or {}
        full_map = vbc.get("veto_full") or {}
        strict_map = vbc.get("veto_strict") or {}

        combo_base = base_map.get("five_core_combo") or {}
        combo_adap = adap_map.get("five_core_combo") or {}
        combo_full = full_map.get("five_core_combo") or {}
        combo_strict = strict_map.get("five_core_combo") or {}

        def _diff(a, b):
            if a is None or b is None:
                return None
            return a - b

        cb1, ca1 = combo_base.get("fee_1x") or {}, combo_adap.get("fee_1x") or {}
        cb2, ca2 = combo_base.get("fee_2x") or {}, combo_adap.get("fee_2x") or {}
        cb_cr, ca_cr = combo_base.get("crash_stats") or {}, combo_adap.get("crash_stats") or {}

        combo_deltas = {
            "cagr_1x": _diff(ca1.get("cagr"), cb1.get("cagr")),
            "sharpe_1x": _diff(ca1.get("sharpe"), cb1.get("sharpe")),
            "max_dd_1x": _diff(ca1.get("max_dd"), cb1.get("max_dd")),
            "oos_cagr_1x": _diff(ca1.get("oos_cagr"), cb1.get("oos_cagr")),
            "cagr_2x": _diff(ca2.get("cagr"), cb2.get("cagr")),
            "sharpe_2x": _diff(ca2.get("sharpe"), cb2.get("sharpe")),
            "turnover": _diff(combo_adap.get("ann_one_way_turnover"), combo_base.get("ann_one_way_turnover")),
            "crash_positions": _diff(ca_cr.get("crash_positions"), cb_cr.get("crash_positions")),
        }

        comparison_rows = []
        for rid, group_tag, row_kind, shield_policy, policy_reason in _RULE_COMPARISON_SPECS:
            b_row = base_map.get(rid)
            a_row = adap_map.get(rid)
            f_row = full_map.get(rid)
            if not b_row or not a_row:
                continue
            b1, a1 = b_row.get("fee_1x") or {}, a_row.get("fee_1x") or {}
            b2, a2 = b_row.get("fee_2x") or {}, a_row.get("fee_2x") or {}
            f1 = (f_row or {}).get("fee_1x") or {}
            comparison_rows.append({
                "rule_id": rid,
                "name": b_row.get("name") or rid,
                "group_tag": group_tag,
                "row_kind": row_kind,
                "shield_policy": shield_policy,
                "policy_reason": policy_reason,
                "base_1x": b1,
                "adap_1x": a1,
                "full_1x": f1,
                "base_2x": b2,
                "adap_2x": a2,
                "base_crash": b_row.get("crash_stats") or {},
                "adap_crash": a_row.get("crash_stats") or {},
                "base_turnover": b_row.get("ann_one_way_turnover"),
                "adap_turnover": a_row.get("ann_one_way_turnover"),
                "delta_cagr_1x": _diff(a1.get("cagr"), b1.get("cagr")),
                "delta_sharpe_1x": _diff(a1.get("sharpe"), b1.get("sharpe")),
                "delta_oos_cagr_1x": _diff(a1.get("oos_cagr"), b1.get("oos_cagr")),
                "delta_cagr_2x": _diff(a2.get("cagr"), b2.get("cagr")),
                "delta_dd_1x": _diff(a1.get("max_dd"), b1.get("max_dd")),
            })

        cs_power = data.get("cross_sectional_veto_power") or {}
        by_shield = cs_power.get("by_shield") or {}
        rule_defs = data.get("veto_rule_definitions") or {}
        lv = data.get("live_veto_shield") or {}
        live_counts = lv.get("by_rule_counts") or {}

        combo_meta = {
            "STRICT_V1_V2_V4_V6": {
                "name": "严格硬盾组合（V1+V2+V4+V6）",
                "severity": "CRITICAL",
                "desc": "仅包含退市警示冷却、资不抵债/双负连亏、偿债危机与财务异常四条硬财务红线。",
            },
            "FULL_V1_TO_V6": {
                "name": "全周期排雷全盾（V1–V6 合并）",
                "severity": "CRITICAL",
                "desc": "2015–2026 全历史 PIT 财务与风险警示六条子盾并集，工业核心规则默认加载。",
            },
        }
        shield_rows = []
        for skey, short_code, scope_kind in _SHIELD_ORDER:
            st = by_shield.get(skey)
            if not st:
                continue
            meta = rule_defs.get(skey) or combo_meta.get(skey) or {}
            shield_rows.append({
                "key": skey,
                "short_code": short_code,
                "name": meta.get("name") or skey,
                "severity": meta.get("severity") or "HIGH",
                "scope_kind": scope_kind,
                "desc": meta.get("desc") or "",
                "blocked_ratio": st.get("blocked_ratio"),
                "crash_rate_vetoed": st.get("crash_rate_vetoed"),
                "crash_rate_passed": st.get("crash_rate_passed"),
                "crash_lift_ratio": st.get("crash_lift_ratio"),
                "fwd20_spread": st.get("fwd20_spread_pass_minus_veto"),
                "live_hit_count": live_counts.get(skey) if skey in live_counts else None,
            })

        v7_meta = rule_defs.get("V7_LIVE_ANNOUNCEMENT_RISK") or {}
        v7_row = {
            "key": "V7_LIVE_ANNOUNCEMENT_RISK",
            "short_code": "V7",
            "name": v7_meta.get("name") or "公告流负面事件拦截",
            "severity": v7_meta.get("severity") or "CRITICAL",
            "scope_kind": "LIVE_2026_ONLY",
            "desc": v7_meta.get("desc") or "",
            "live_hit_count": live_counts.get("V7_LIVE_ANNOUNCEMENT_RISK", 0),
            "live_announcements_scanned": lv.get("live_announcements_scanned", 0),
        }

        lp = data.get("live_positive_events") or {}
        positive_view = {
            "as_of_day": lp.get("as_of_day") or lv.get("as_of_day") or data.get("data_cutoff"),
            "pead_window_start": lp.get("pead_window_start", ""),
            "ann_window_start": lp.get("ann_window_start", ""),
            "counts": lp.get("counts") or {},
            "pead_sue_pool": (lp.get("pead_sue_pool") or [])[:25],
            "cancel_buyback_pool": (lp.get("cancel_buyback_pool") or [])[:30],
            "insider_increase_pool": (lp.get("insider_increase_pool") or [])[:30],
            "buyback_plan_pool": (lp.get("buyback_plan_pool") or [])[:25],
        }

        data["view"] = {
            "combo_base": combo_base,
            "combo_adaptive": combo_adap,
            "combo_full": combo_full,
            "combo_strict": combo_strict,
            "combo_deltas": combo_deltas,
            "comparison_rows": comparison_rows,
            "shield_rows": shield_rows,
            "v7_row": v7_row,
            "baseline_crash_rate": cs_power.get("baseline_universe_crash_rate"),
            "crash_definition": cs_power.get("crash_definition", ""),
            "live_veto": lv,
            "positive": positive_view,
            "landmines": data.get("historical_intercepted_landmines") or [],
            "pead_backtest": data.get("pead_backtest") or {},
        }
        return data

    return cached(("phase1-a1-event-veto", mtime), 300, build)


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
        event_veto=_event_veto_snapshot(),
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


@router.get('/api/alpha-rules/event-veto')
def event_veto_api():
    snap = _event_veto_snapshot()
    if snap is None:
        raise HTTPException(404, '尚未生成 A1 负面排雷与正向事件实证文件（phase1_a1_event_veto.json）')
    return {k: v for k, v in snap.items() if k != "view"}


@router.get('/api/alpha-rules/{rule_id}/scan')
def scan_api(request: Request, rule_id: str, day: date | None = None):
    _rule(rule_id)
    return alpha.scan_rule(rule_id, day, _overrides(request.query_params))
