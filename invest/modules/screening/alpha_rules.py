"""十一年实证选股规则、收盘特征快照和参数方案。"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

import duckdb
import numpy as np
import pandas as pd

from invest.app.kit import BJ, cached
from invest.modules.data.financials import select_cross_section_values
from invest.modules.screening.scan import SCHEMA
from invest.platform.runtime import paths

HERE = Path(__file__).parent
SNAPSHOT = HERE / 'alpha_rules_snapshot.json'
CLEAN_METRICS_PATH = paths.DATA_ROOT / '回测' / 'clean_11y_metrics.json'
INDUSTRY = HERE / 'sw_industry_map.csv'
FIN = 'CURRENT_TABLE + available_at ≤ T'
DIV = '100% 零财报重述 PIT'
PV = '100% 纯量价零财报'
BASE = dict(min_amt20=30_000_000, min_listed=120)
FINANCIAL_INDUSTRIES = frozenset({'银行', '非银金融', '证券', '保险'})
INDUSTRIAL_CF_RULES = frozenset({
    'lowvol_cash_large',
    'lowvol_cash_sectorcap',
    'lowturn_fcf_dividend',
    'gross_quality_accrual',
    'fscore_deep_value',
})
CLASSIC_RULES = (
    'trend_breakout@1', 'support_pullback@1', 'turtle_breakout@1', 'main_wave@1',
    'bottom_first_limit@1', 'dragon_pullback@1', 'oversold_reversal@1', 'value_dip@1',
)
RULE_LIFECYCLE_LABELS = {'ACTIVE': '在用', 'WATCH': '观察', 'DISABLED': '停用'}


def _rule(name, short, source, evidence, risk, formula, status='ACTIVE', **params):
    return dict(name=name, short=short, source=source, evidence=evidence, risk=risk,
                formula=formula, status=status, defaults={**BASE, **params})


_BASE_ALPHA_SPECS = {
    'allsec_int30@1': (
        '全行业四维多因子 30 股（20.6年双审去微盘）', '全行业四维30股', '20.6年跨时代实证 · 双盲审',
        '20.6年(2006–2026) 5,564股零幸存者实证：单腿年化 +17.27%、装入P-VM30年化 +11.85%(夏普1.05)、300万整百股实盘 +10.67%(+0.57pp超ETF)，已通过持衡+明镜双长老独立盲审与零TQ纯PIT检验。',
        '剔除后30%微盘壳股与低流动性股，行业内中性化、单申万行业上限3只、季频财报对齐低换手；100万以下资金建议在配置页一键切精选 8–15 股或极简 ETF。',
        '行业内中性化：30%股息现金流价值(股息/FCF/EP) + 30%现金质量(毛利/FCF/−应计) + 15%ROE改善 + 25%低波低换手(−vol120/−turn20/−异常换手)',
        'ACTIVE', dict(top_k=30, buffer=2, hold=60, min_price=2., min_listed=240, min_amt20=5_000_000, sector_cap=3),
    ),
    'lowvol_cash_large@1': (
        '中大盘低波现金流', '中大盘低波', 'ALPHA-4 B7', FIN,
        '历史财报可能追溯重述；已排除银行及非银金融等金融股（工业现金流口径不适用）。',
        '0.6·R(−vol20) + 0.2·R(经营现金流/净利润) + 0.2·R(ROE)',
        'ACTIVE', dict(top_k=8, buffer=3, hold=10, min_price=2., trim=.4),
    ),
    'lowvol_cash_sectorcap@1': (
        '行业分散低波现金流', '行业分散低波', 'ALPHA-4 D8', FIN,
        '历史财报可能追溯重述，采用申万一级行业上限；已排除金融股（工业现金流口径不适用）。',
        '0.6·R(−vol20) + 0.2·R(经营现金流/净利润) + 0.2·R(ROE)',
        'ACTIVE', dict(top_k=8, buffer=3, hold=10, min_price=2., trim=0., sector_cap=3),
    ),
    'dividend_lowvol_smooth@1': (
        '纯现金红利低波·平滑风控', '平滑红利低波', 'ALPHA-5 A1', DIV,
        '依赖已实施现金分红及复权行情，弱市最低目标仓位 50%。',
        '0.5·R(12M 股息率) + 0.5·R(−vol20)，连续派息 ≥ 1 年',
        'ACTIVE', dict(top_k=10, buffer=2, hold=10, yield_floor=.03, streak=1,
                       breadth_center=.45, breadth_span=.2, floor=.5),
    ),
    'dividend_lowvol_hold@1': (
        '持续红利低波·低换手', '低换手红利', 'ALPHA-5 A6', DIV,
        '使用三倍保留区降低换手。',
        '0.3·R(12M 与 3Y 年均混合股息率) + 0.7·R(−vol60)，连续派息 ≥ 2 年',
        'ACTIVE', dict(top_k=10, buffer=3, hold=15, yield_floor=.03, streak=2),
    ),
    'pv_lowvol_steady@1': (
        '纯量价60日低波稳健轮动', '量价低波', 'ALPHA-6 N', PV,
        '剔除成交额最低 20%，按 MA20 广度平滑减仓，最低目标仓位 70%（纯量价对照观察）。',
        '2·R(−vol60) + R(−amp20) + R(pos60) + R(−|C/MA20−1|)',
        'WATCH', dict(top_k=10, buffer=3, hold=15, trim=.2, breadth_center=.35, breadth_span=.4, floor=.7),
    ),
    'vcp_breadth_breakout@1': (
        '广度门控 VCP 缩量突破', 'VCP 缩量突破', 'ALPHA-2 A', '100% 纯量价右侧突破',
        '长周期波动与回撤较大，仅适合强趋势行情辅助观察。',
        '均线抬升 + RS20 + 缩量与波动收敛 + 突破 10 日高点放量，按缩量比升序',
        'WATCH', dict(top_k=10, buffer=1, hold=10, breadth_center=.51, rs=.04, dry=.85,
                      narrow=.85, ignite=1.15, stretch=.18, max_ret1=.075, breakout_days=10,
                      take_profit=.14, stop_loss=.08),
    ),
    'lowturn_fcf_dividend@1': (
        '低换手现金流红利', '低换手现金红利', '11年基本面实证', '11年全周期稳健夏普核心',
        '单申万行业上限 2 只防集中，已排除金融股工业现金流误算。',
        '0.25·R(混合股息率) + 0.20·R(FCF收益率) + 0.20·R(−20日真实换手) + 0.25·R(−vol60) + 0.10·R(ROE)',
        'ACTIVE', dict(top_k=12, buffer=3, hold=15, yield_floor=.025, streak=2, sector_cap=2),
    ),
    'gross_quality_accrual@1': (
        '毛利质量与低应计', '毛利质量低应计', '11年基本面实证', 'Novy-Marx + Sloan 会计硬质量',
        '侧重高毛利质量与低应计特征，与红利低波形成风格互补，已排除金融股。',
        '0.30·R(毛利/总资产) + 0.25·R(−应计项) + 0.25·R(自由现金流/总资产) + 0.20·R(−vol60)',
        'ACTIVE', dict(top_k=12, buffer=3, hold=20, trim=.2, sector_cap=3),
    ),
    'fscore_deep_value@1': (
        '财务健康 F 分深度价值', 'F分深度价值', '11年基本面实证', '连续财务健康改善 × 深度低估',
        '侧重低估值与盈利质量改善，已排除金融股。',
        '0.20·R(E/P) + 0.15·R(B/P) + 0.15·R(FCF收益率) + 0.15·R(ΔROE) + 0.15·R(−资产增速) + 0.20·R(−vol60)',
        'ACTIVE', dict(top_k=12, buffer=3, hold=20, trim=.2, sector_cap=2),
    ),
}


def clean_metrics() -> dict:
    """读取干净 11 年向量化重算结果（按文件 mtime 自动失效，绝不用旧静态数）。"""
    mtime = CLEAN_METRICS_PATH.stat().st_mtime_ns if CLEAN_METRICS_PATH.exists() else 0
    return cached(('alpha-clean-metrics', mtime), 60,
                  lambda: json.loads(CLEAN_METRICS_PATH.read_text(encoding='utf-8')) if CLEAN_METRICS_PATH.exists() else {'rules': {}})


def _format_rule_entry(rule_id: str, metrics_rules: dict) -> dict:
    name, short, source, base_ev, base_risk, formula, status, params = _BASE_ALPHA_SPECS[rule_id]
    m = metrics_rules.get(rule_id)
    if m:
        evidence = f"{base_ev}（干净重算年化 {m['cagr']*100:+.2f}% / 夏普 {m['sharpe']:.2f}）"
        risk = (f"{m['start_date'][:4]}–{m['end_date'][:4]} 年化 {m['cagr']*100:+.2f}%、"
                f"夏普 {m['sharpe']:.2f}、最大回撤 {m['max_dd']*100:.2f}%，"
                f"样本外年化 {m['oos_cagr']*100:+.2f}%（{m['oos_win_years']}）；{base_risk}")
    else:
        evidence, risk = base_ev, base_risk
    return _rule(name, short, source, evidence, risk, formula, status=status, **params)


ALPHA_RULES = {rid: _format_rule_entry(rid, clean_metrics().get('rules') or {}) for rid in _BASE_ALPHA_SPECS}
RULE_LIFECYCLE = {
    **{rid: spec[6] for rid, spec in _BASE_ALPHA_SPECS.items()},
    **{rid: 'DISABLED' for rid in CLASSIC_RULES},
}


def refresh_alpha_rules() -> dict:
    """按最新 clean_11y_metrics.json 同步 ALPHA_RULES 文本并返回最新指标。"""
    doc = clean_metrics()
    metrics_rules = doc.get('rules') or {}
    for rid in _BASE_ALPHA_SPECS:
        ALPHA_RULES[rid] = _format_rule_entry(rid, metrics_rules)
    return doc


def rule_lifecycle(rule_id: str) -> str:
    return RULE_LIFECYCLE.get(rule_id, 'ACTIVE')


def snapshot():
    return cached('alpha-evidence', 3600, lambda: json.loads(SNAPSHOT.read_text(encoding='utf-8')))


def _parquets(table, start=None, end=None):
    files = sorted((paths.STD_ROOT / table).glob('year=*/*.parquet'))
    return [str(p) for p in files if (start is None or p.parent.name[5:] >= str(start)[:4])
            and (end is None or p.parent.name[5:] <= str(end)[:4])]


def _latest_day():
    file = _parquets('daily_bars')[-1]
    return pd.read_parquet(file, columns=['trading_date']).trading_date.max()


def _read(db, table, fields, start, end, extra='', args=()):
    return db.execute(f'''SELECT {fields} FROM read_parquet(?)
        WHERE trading_date BETWEEN ? AND ? {extra}''', [_parquets(table, start, end), start, end, *args]).df()


def _actions(end):
    start = end - pd.DateOffset(years=3)
    cutoff = end.tz_localize(BJ) + pd.Timedelta(hours=15)
    rows = pd.read_parquet(paths.STD_ROOT / 'corporate_actions/corporate_actions.parquet')
    priority = rows.source.map({'sina': 0, 'cninfo': 1, 'eastmoney': 2})
    valid = (rows.ex_date.between(start, end) & rows.available_at.le(cutoff)
             & (rows.plan_status.str.startswith('实施', na=False) | rows.action_type.eq('RIGHTS'))
             & priority.notna())
    return (rows.loc[valid].assign(priority=priority[valid]).sort_values(['priority', 'available_at'], kind='stable')
            .drop_duplicates(['security_id', 'ex_date', 'action_type']))


def _action_fields(actions):
    kind = actions.action_type
    ratio = actions.ratio_per_share.fillna(0)
    return actions.assign(cash=actions.cash_per_share.where(kind.eq('CASH_DIVIDEND'), 0).fillna(0),
                          shares=ratio.where(kind.isin(['BONUS_SHARE', 'TRANSFER_SHARE', 'RIGHTS']), 0),
                          paid=(ratio * actions.rights_price).where(kind.eq('RIGHTS'), 0).fillna(0))


def _tencent_shares(end_day: date) -> dict[str, float]:
    """读取截至 end_day 最新腾讯行情快照的真实总股数（单位：股），避免非 1 元面值 10 倍错算。"""
    def load():
        root = paths.RAW_ROOT / 'tencent' / 'spot_quotes_http'
        if not root.exists():
            return {}
        limit = f'dt={end_day.isoformat()}'
        folders = sorted(p for p in root.glob('dt=*') if p.is_dir() and p.name <= limit)
        if not folders:
            return {}
        out: dict[str, float] = {}
        for path in sorted(folders[-1].glob('*.bin')):
            text = path.read_bytes().decode('gb18030', errors='ignore')
            for match in re.finditer(r'v_(?:sh|sz|bj)(\d{6})="([^"]*)"', text):
                fields = match.group(2).split('~')
                if len(fields) > 73 and fields[73]:
                    val = float(fields[73])
                    if val > 0:
                        out[match.group(1)] = val
        return out

    return cached(('alpha-tq-shares', end_day), 300, load)


def _financials(db, end):
    cutoff = end.tz_localize(BJ) + pd.Timedelta(hours=15)
    start_fin = end - pd.DateOffset(years=4)
    # 季报累计数转 TTM：先按时点过滤，再复用 data/financials.py 权威 CAS 截面选值函数。
    fin_items = ('net_income_parent', 'operating_cash_flow', 'equity_parent', 'revenue',
                 'cost_of_goods_sold', 'capital_expenditure', 'total_assets', 'total_liabilities',
                 'share_capital_amount', 'eps_basic')
    rows = db.execute(f'''SELECT security_id, report_date, statement, std_item, source,
            value::DOUBLE AS value, asset_class, available_at, version_seen_at,
            pit_evidence, accounting_standard
        FROM read_parquet(?)
        WHERE report_date BETWEEN ? AND ?
          AND available_at IS NOT NULL
          AND available_at <= ?
          AND (pit_evidence = 'CURRENT_TABLE' OR version_seen_at <= ?)
          AND scope = '合并'
          AND value IS NOT NULL
          AND std_item IN {fin_items}''',
        [_parquets('financials', start_fin, end), start_fin, end, cutoff, cutoff]).df()
    # The TTM calculations below use the latest report, two comparable periods,
    # and the previous two year ends. Keep every source/version for those dates.
    report_dates = rows.report_date
    latest_dates = rows.groupby('security_id', sort=False).report_date.transform('max')
    year_lag = latest_dates.dt.year - report_dates.dt.year
    year_ends = (report_dates.dt.month == 12) & (report_dates.dt.day == 31) & year_lag.isin([1, 2])
    needed = (report_dates.eq(latest_dates) | year_ends
              | report_dates.eq(latest_dates - pd.DateOffset(years=1))
              | report_dates.eq(latest_dates - pd.DateOffset(years=2)))
    rows = select_cross_section_values(rows.loc[needed], as_of=None, prefer_standard='CAS')
    rows = rows.rename(columns={'value': 'val'})
    asset_cls = (rows.sort_values('report_date')
                     .drop_duplicates('security_id', keep='last')
                     .set_index('security_id')['asset_class'])
    wide = rows.pivot(index=['security_id', 'report_date'], columns='std_item', values='val')
    wide = wide.reindex(columns=list(fin_items))
    last = wide.groupby(level=0).tail(1).copy()
    security = last.index.get_level_values(0)
    report = last.index.get_level_values(1)
    prior = pd.MultiIndex.from_arrays([security, report - pd.DateOffset(years=1)])
    annual = pd.MultiIndex.from_arrays([security, pd.to_datetime((report.year - 1).astype(str) + '-12-31')])
    prior2 = pd.MultiIndex.from_arrays([security, report - pd.DateOffset(years=2)])
    annual2 = pd.MultiIndex.from_arrays([security, pd.to_datetime((report.year - 2).astype(str) + '-12-31')])
    is_annual = np.asarray(report.month) == 12
    flows = ['net_income_parent', 'operating_cash_flow', 'revenue', 'cost_of_goods_sold',
             'capital_expenditure', 'eps_basic']
    ttm = last[flows].to_numpy() + wide[flows].reindex(annual).to_numpy() - wide[flows].reindex(prior).to_numpy()
    last[flows] = np.where(is_annual[:, None], last[flows].to_numpy(), ttm)
    # 上年同期 TTM 净利润：与当期严格同为 12 个月 TTM 口径，缺失跨期分量时保持 NaN。
    ni_col = wide['net_income_parent']
    ni_prev_ttm = np.where(
        is_annual,
        ni_col.reindex(prior).to_numpy(),
        ni_col.reindex(prior).to_numpy() + ni_col.reindex(annual2).to_numpy() - ni_col.reindex(prior2).to_numpy(),
    )
    income = last.net_income_parent
    ta = last.total_assets
    eq = last.equity_parent
    ocf = last.operating_cash_flow
    # 缺失 CapEx 绝不填 0，保留 NaN；真实 0 与有值流出各自精确参与计算。
    capex = last.capital_expenditure.abs()
    fcf = ocf - capex
    ta_prev = wide['total_assets'].reindex(prior).to_numpy()
    p_eq = wide['equity_parent'].reindex(prior).to_numpy()
    roe_now = np.where(eq.to_numpy() > 0, income.to_numpy() / eq.to_numpy(), np.nan)
    roe_prev = np.where(p_eq > 0, ni_prev_ttm / p_eq, np.nan)
    share_cap = last.share_capital_amount.to_numpy()
    eps_ttm = last.eps_basic.to_numpy()
    ni_arr = income.to_numpy()
    with np.errstate(invalid='ignore', divide='ignore'):
        implied_shares = np.abs(ni_arr / eps_ttm)
        par_ratio = implied_shares / share_cap
        use_implied = (np.isfinite(par_ratio) & (np.abs(ni_arr) > 5e7)
                       & (np.abs(eps_ttm) >= 0.20) & ((par_ratio > 1.8) | (par_ratio < 0.5)))
        shares_est = np.where(use_implied, implied_shares, share_cap)
    return pd.DataFrame({
        'ocf_ni': ocf.div(income.where(income.gt(0))).to_numpy(),
        'roe': roe_now,
        'roa': income.div(ta.where(ta.gt(0))).to_numpy(),
        'gpa': (last.revenue - last.cost_of_goods_sold).div(ta.where(ta.gt(0))).to_numpy(),
        'accruals': (income - ocf).div(ta.where(ta.gt(0))).to_numpy(),
        'fcf_a': fcf.div(ta.where(ta.gt(0))).to_numpy(),
        'leverage': last.total_liabilities.div(ta.where(ta.gt(0))).to_numpy(),
        'asset_growth': np.where(ta_prev > 0, ta.to_numpy() / ta_prev - 1.0, np.nan),
        'delta_roe': roe_now - roe_prev,
        'ni_ttm': ni_arr,
        'eq_parent': eq.to_numpy(),
        'fcf_ttm': fcf.to_numpy(),
        'shares': shares_est,
        'asset_class': asset_cls.reindex(security).to_numpy(),
    }, index=security)


def _dividends(actions, end, ids, close):
    by_event = actions.groupby(['security_id', 'ex_date'], sort=True)[['cash', 'shares']].sum()
    reversed_factors = (1 + by_event.shares).iloc[::-1]
    after = reversed_factors.groupby(level=0, sort=False).cumprod().iloc[::-1]
    cash = by_event.cash / after
    ex = cash.index.get_level_values('ex_date')
    yearly = np.stack([cash[(ex > end - pd.DateOffset(years=k + 1)) & (ex <= end - pd.DateOffset(years=k))]
                       .groupby(level=0).sum().reindex(ids, fill_value=0).to_numpy() for k in range(3)])
    with np.errstate(invalid='ignore', divide='ignore'):
        return yearly[0] / close, yearly.mean(axis=0) / close, np.cumprod(yearly > 0, axis=0).sum(axis=0)


def _features(day):
    std = paths.STD_ROOT
    calendar = pd.DatetimeIndex(pd.read_parquet(std / 'calendar/exchange=CN').trading_date).sort_values()
    days = calendar[calendar <= day][-260:]
    end = days[-1]
    sec = pd.read_parquet(std / 'securities')
    sec = sec[sec.instrument_type.eq('STOCK') & sec.exchange.isin(['SSE', 'SZSE'])
              & sec.board.isin(['MAIN', 'CHINEXT', 'STAR']) & sec.valid_from.le(end)
              & (sec.valid_to.isna() | sec.valid_to.gt(days[0]))].sort_values('valid_from')
    ids = pd.Index(sorted(sec.security_id.unique()), name='security_id')
    meta = sec.drop_duplicates('security_id', keep='last').set_index('security_id').reindex(ids)
    with closing(duckdb.connect(config={'threads': 4})) as db:
        bars = _read(db, 'daily_bars', 'security_id, trading_date, open, close, high, low, volume, amount', days[0], end)
        indexes = _read(db, 'index_daily', 'trading_date, code, close', days[-21], end,
                        "AND code IN ('000300', '000905')").pivot(index='trading_date', columns='code', values='close')
        financial = _financials(db, end).reindex(ids)
    row = days.get_indexer(bars.trading_date)
    col = ids.get_indexer(bars.security_id)
    use = (row >= 0) & (col >= 0)
    rr, cc = row[use], col[use]
    shape = len(days), len(ids)

    def panel(field):
        a = np.full(shape, np.nan)
        a[rr, cc] = bars.loc[use, field].to_numpy()
        return a

    close, high, low, volume, amount, op = map(panel, ('close', 'high', 'low', 'volume', 'amount', 'open'))
    seen = (close > 0) & (volume > 0) & (amount > 0)
    tradable = seen & (op > 0)
    raw = np.where(seen, close, np.nan)
    previous = pd.DataFrame(raw).ffill().shift().to_numpy()
    listing = calendar.searchsorted(meta.list_date)
    age = calendar.get_indexer(days)[:, None] - listing + 1
    active = np.zeros(shape, dtype=bool)
    start_dates = sec.list_date.where(~sec.valid_from.gt(sec.list_date), sec.valid_from)
    starts = days.searchsorted(start_dates)
    stops = np.minimum(days.searchsorted(sec.delist_date), days.searchsorted(sec.valid_to))
    for start, stop, column in zip(starts, stops, ids.get_indexer(sec.security_id)):
        active[start:stop, column] = True
    history = pd.read_parquet(std / 'name_history/name_history.parquet').dropna(subset=['valid_from'])
    history = history[history.valid_from.le(end) & (history.valid_to.isna() | history.valid_to.gt(days[0]))]
    history = history[history.security_id.isin(ids)].sort_values('valid_from')
    normal = np.zeros(shape, dtype=bool)
    risky = np.zeros(shape, dtype=bool)
    names = meta.name.to_numpy(copy=True)
    starts = days.searchsorted(history.valid_from)
    stops = days.searchsorted(history.valid_to)
    columns = ids.get_indexer(history.security_id)
    for start, stop, column, rec in zip(starts, stops, columns, history.itertuples(index=False)):
        if start <= len(days) - 1 < stop:
            names[column] = rec.name
        bad = (rec.risk_status != 'NORMAL' or rec.delisting_period or '退市' in rec.name
               or rec.name.upper().startswith(('ST', '*ST', 'SST', 'S*ST')))
        (risky if bad else normal)[start:stop, column] = True
    eligible = active & normal & ~risky & tradable
    actions = _action_fields(_actions(end))
    price_events = actions[actions.ex_date.ge(days[0]) & actions.security_id.isin(ids)]
    # 收盘技术因子使用除权参考价，B7/D8 的收益波动沿用现金再投资口径。
    grouped = price_events.groupby(['ex_date', 'security_id'])[['cash', 'shares', 'paid']].sum().reset_index()
    ar = days.searchsorted(grouped.ex_date)
    ac = ids.get_indexer(grouped.security_id)
    pre = previous[ar, ac]
    ref = (pre - grouped.cash.to_numpy() + grouped.paid.to_numpy()) / (1 + grouped.shares.to_numpy())
    good = (pre > 0) & (ref > 0)
    jumps = np.ones(shape)
    jumps[ar[good], ac[good]] = pre[good] / ref[good]
    limit_ref = previous[-1].copy()
    session_events = good & (ar == len(days) - 1)
    limit_ref[ac[session_events]] = np.floor(ref[session_events] * 100 + .500001) / 100
    adjusted = raw * jumps.cumprod(axis=0)
    adj = pd.DataFrame(adjusted[-66:])
    adj126 = pd.DataFrame(adjusted[-126:])
    returns120 = adj126.pct_change(fill_method=None)
    mark = pd.DataFrame(adjusted).ffill().iloc[-66:]
    returns = adj.pct_change(fill_method=None)
    mark_returns = mark.pct_change(fill_method=None).where(tradable[-66:])
    cash_ret = pd.DataFrame(raw[-66:]).pct_change(fill_method=None).to_numpy(copy=True)
    cash_event = good & (ar >= len(days) - 66) & (ar > 0)
    er, ec = ar[cash_event], ac[cash_event]
    events = grouped.loc[cash_event]
    cash_ret[er - (len(days) - 66), ec] = np.where(
        np.isfinite(raw[er - 1, ec]),
        (raw[er, ec] * (1 + events.shares.to_numpy()) + events.cash.to_numpy() - events.paid.to_numpy())
        / previous[er, ec] - 1, np.nan)
    ma20 = adj.rolling(20).mean().to_numpy()
    ma60 = adj.rolling(60).mean().to_numpy()
    broad_pool = eligible[-5:] & (age[-5:] >= 120)
    amount20 = pd.DataFrame(np.where(tradable[-25:], amount[-25:], 0.)).rolling(20).mean().to_numpy()[-5:]
    div_pool = broad_pool & (amount20 >= BASE['min_amt20'])
    mark_ma60 = mark.rolling(60).mean().to_numpy()[-5:]

    def breadth(pool, values, means):
        valid = pool & np.isfinite(means)
        return (valid & (values > means)).sum(axis=1) / valid.sum(axis=1).clip(1)

    b20 = breadth(broad_pool, adjusted[-5:], ma20[-5:])
    b60 = breadth(broad_pool, adjusted[-5:], ma60[-5:])
    dividend_b60 = breadth(div_pool, adjusted[-5:], mark_ma60)
    y1, y3, streak = _dividends(actions, end, ids, raw[-1])
    benchmark = indexes.reindex(index=days[-21:], columns=['000300', '000905'])
    index_return = (benchmark.iloc[-1] / benchmark.iloc[0] - 1).mean(skipna=False)
    prior_high = (high[-61:-1] / raw[-61:-1]) * adjusted[-61:-1]
    tq_shares = _tencent_shares(end.date())
    tq_arr = meta.code.map(tq_shares).to_numpy(dtype=float)
    shares = np.where(np.isfinite(tq_arr) & (tq_arr > 0), tq_arr, financial.shares.to_numpy(dtype=float))
    mkt_cap = raw[-1] * shares
    cash_sample = pd.DataFrame(cash_ret[-20:])
    with np.errstate(invalid='ignore', divide='ignore'):
        data = pd.DataFrame(dict(code=meta.code, name=names, close=raw[-1],
            chg1=raw[-1] / previous[-1] - 1, day_amount=amount[-1],
            eligible=eligible[-1], age=age[-1], amt20=amount20[-1],
            amt_cash=pd.DataFrame(amount[-20:]).mean().to_numpy(), cash_age_bar=seen.sum(axis=0),
            cash_vol20=cash_sample.std().where(cash_sample.count().ge(16)).to_numpy(),
            div_vol20=mark_returns.iloc[-20:].std().where(mark_returns.iloc[-20:].count().ge(16)).to_numpy(),
            div_vol60=mark_returns.iloc[-60:].std().where(mark_returns.iloc[-60:].count().ge(48)).to_numpy(),
            yield12=y1, yield_blend=(y1 + y3) / 2, dividend_years=streak,
            vol60=returns.iloc[-60:].std(skipna=False).to_numpy(),
            amp20=np.mean((high[-20:] - low[-20:]) / raw[-20:], axis=0),
            pos60=(returns.iloc[-60:] > 0).mean().where(returns.iloc[-60:].count().eq(60)).to_numpy(),
            gap20=adjusted[-1] / ma20[-1] - 1, ma20=ma20[-1], ma60=ma60[-1],
            slope20=ma20[-1] / ma20[-6] - 1, rs20=adjusted[-1] / adjusted[-21] - 1 - index_return,
            dry=np.mean(volume[-6:-1], axis=0) / np.mean(volume[-21:-1], axis=0),
            narrow=returns.iloc[-6:-1].std(skipna=False).to_numpy() / returns.iloc[-21:-1].std(skipna=False).to_numpy(),
            ignite=volume[-1] / np.mean(volume[-21:-1], axis=0),
            adjusted_close=adjusted[-1], ret1=returns.iloc[-1].to_numpy(),
            at_limit=raw[-1] >= np.floor(limit_ref * np.where(meta.board.eq('MAIN'), 1.1, 1.2) * 100 + .500001) / 100 - .00003,
            ocf_ni=financial.ocf_ni, roe=financial.roe, roa=financial.roa, gpa=financial.gpa,
            accruals=financial.accruals, fcf_a=financial.fcf_a, leverage=financial.leverage,
            asset_growth=financial.asset_growth, delta_roe=financial.delta_roe,
            ep=np.where(mkt_cap > 0, financial.ni_ttm / mkt_cap, np.nan),
            bp=np.where(mkt_cap > 0, financial.eq_parent / mkt_cap, np.nan),
            fcf_yield=np.where(mkt_cap > 0, financial.fcf_ttm / mkt_cap, np.nan),
            mktcap=mkt_cap,
            vol120=returns120.iloc[-120:].std(skipna=False).to_numpy(),
            turn20=np.where(shares > 0, np.nanmean(volume[-20:], axis=0) / shares, np.nan),
            abn_turn=np.where(
                (shares > 0) & (np.nanmean(volume[-250:], axis=0) > 0),
                np.nanmean(volume[-20:], axis=0) / np.maximum(np.nanmean(volume[-250:], axis=0), 1e-6),
                np.nan,
            )))
    industries = cached('alpha-industry', 3600, lambda: pd.read_csv(INDUSTRY, dtype=str).set_index('证券代码').industry)
    data['industry'] = data.code.map(industries).fillna('未知')
    is_financial = (data['industry'].isin(FINANCIAL_INDUSTRIES)
                    | financial['asset_class'].isin(['BANK', 'INSURER']).fillna(False))
    data['is_financial'] = is_financial
    for col in ('ocf_ni', 'gpa', 'accruals', 'fcf_a', 'fcf_yield'):
        data.loc[is_financial, col] = np.nan
    return dict(day=end.date().isoformat(), data=data, b20=float(b20[-1]), b60=float(b60[-1]),
                b20_ma5=float(b20.mean()), b60_ma5=float(dividend_b60.mean()),
                prior_high=prior_high, benchmark_ready=bool(np.isfinite(index_return)))


def _panel(day):
    latest = pd.Timestamp(cached('alpha-latest-date', 30, _latest_day))
    target = min(pd.Timestamp(day), latest) if day else latest
    return cached(('alpha-features', target.date()), 300, lambda: _features(target))


def parameters(rule_id, overrides=None):
    defaults = ALPHA_RULES[rule_id]['defaults']
    return {key: type(value)(overrides[key]) if overrides and overrides.get(key) not in (None, '') else value
            for key, value in defaults.items()}


def _rank(values, factors, style):
    score = pd.Series(0., index=values.index)
    for field, weight in factors.items():
        feature = values[field] * np.sign(weight)
        if style == 'cash':
            ok = np.isfinite(feature)
            if ok.sum() < 50:
                return score.iloc[:0]
            ranks = np.argsort(np.argsort(values.loc[ok, field].to_numpy())) / (ok.sum() - 1.)
            ranks = pd.Series(ranks, index=feature.index[ok]).reindex(feature.index).fillna(.5)
            score += abs(weight) * (ranks if weight > 0 else 1 - ranks)
        elif style == 'div':
            score += abs(weight) * (feature.rank() - 1) / max(len(values) - 1, 1)
        else:
            score += abs(weight) * feature.rank(pct=True)
    return score.sort_values(ascending=False, kind='stable')


def _ind_neutral_rank(df: pd.DataFrame, col: str, ascending: bool = True) -> pd.Series:
    """申万一级行业内横截面百分位排序（单行业样本不足 5 只时平滑退回全市场排序）。"""
    s = df[col].astype(float)
    mkt = s.rank(pct=True, ascending=ascending)
    out = mkt.copy()
    for _, grp in df.groupby('industry', sort=False):
        sub = grp[col].astype(float)
        if sub.notna().sum() >= 5:
            out.loc[grp.index] = sub.rank(pct=True, ascending=ascending).fillna(0.5)
    return out.fillna(0.5)


def _select(rule_id, panel, p):
    key = rule_id.split('@')[0]
    data = panel['data']
    cash = key.startswith('lowvol_cash_')
    valid = data.eligible & data.age.ge(p['min_listed']) & data['amt_cash' if cash else 'amt20'].ge(p['min_amt20'])
    if cash:
        valid &= data.cash_age_bar.ge(p['min_listed']) & data.close.ge(p['min_price'])
    values = data.loc[valid].copy()
    if key in INDUSTRIAL_CF_RULES:
        values = values[~values['is_financial'] & ~values['industry'].isin(FINANCIAL_INDUSTRIES)]
    count, w, message = len(values), 1., ''
    if p.get('trim') and count:
        if cash:
            values = values[values.amt_cash >= values.amt_cash.quantile(p['trim'])]
        else:
            values = values[values.amt20.rank(pct=True, method='first') > p['trim']]
    factors = {}
    if cash:
        factors = dict(cash_vol20=-.6, ocf_ni=.2, roe=.2)
        values = values.dropna(subset=['cash_vol20'])
        order = _rank(values, factors, 'cash')
    elif key.startswith('dividend_'):
        hold = key.endswith('_hold')
        dividend = 'yield_blend' if hold else 'yield12'
        factors = {dividend: .3 if hold else .5, 'div_vol60' if hold else 'div_vol20': -.7 if hold else -.5}
        values = values[values.yield12.ge(p['yield_floor']) & values[dividend].ge(p['yield_floor'])
                        & values.dividend_years.ge(p['streak'])].dropna(subset=list(factors))
        order = _rank(values, factors, 'div')
        if not hold:
            w = p['floor'] + (1 - p['floor']) * np.clip(.5 + (panel['b60_ma5'] - p['breadth_center']) / p['breadth_span'], 0, 1)
    elif key == 'pv_lowvol_steady':
        values['abs_gap20'] = values.gap20.abs()
        factors = dict(vol60=-2., amp20=-1., pos60=1., abs_gap20=-1.)
        order = _rank(values.dropna(subset=list(factors)), factors, 'pv')
        w = p['floor'] + (1 - p['floor']) * np.clip(.5 + (panel['b20_ma5'] - p['breadth_center']) / p['breadth_span'], 0, 1)
    elif key == 'lowturn_fcf_dividend':
        factors = dict(yield_blend=.25, fcf_yield=.20, turn20=-.20, vol60=-.25, roe=.10)
        values = values[values.yield12.ge(p['yield_floor']) & values.dividend_years.ge(p['streak'])
                        & values.ocf_ni.gt(.75) & values.ep.gt(.04)].dropna(subset=list(factors))
        order = _rank(values, factors, 'pv')
    elif key == 'gross_quality_accrual':
        factors = dict(gpa=.30, accruals=-.25, fcf_a=.25, vol60=-.20)
        values = values[values.roe.gt(.08) & values.ocf_ni.gt(.60) & values.leverage.lt(.75)].dropna(subset=list(factors))
        order = _rank(values, factors, 'pv')
    elif key == 'allsec_int30':
        # 20.6 年双盲审去微盘全行业四维正交综合打分（严格复现 Round #10b/#11 AllSec-Int30）
        base_v = values[values.close.ge(p.get('min_price', 2.0))].copy()
        amt_pct = base_v['amt20'].rank(pct=True)
        mcap_pct = base_v['mktcap'].rank(pct=True)
        pool_mask = (
            (amt_pct >= 0.30)
            & (mcap_pct >= 0.30)
            & (base_v['ep'] > 0.0)
            & (base_v['is_financial'] | ((base_v['ocf_ni'] > 0.50) & (base_v['leverage'] < 0.78)))
        )
        values = base_v.loc[pool_mask].copy()
        count = len(values)
        if count >= 20:
            r_yield = (
                0.40 * _ind_neutral_rank(values, 'yield_blend', True)
                + 0.35 * _ind_neutral_rank(values, 'fcf_yield', True)
                + 0.25 * _ind_neutral_rank(values, 'ep', True)
            )
            r_qual = (
                0.35 * _ind_neutral_rank(values, 'gpa', True)
                + 0.35 * _ind_neutral_rank(values, 'fcf_a', True)
                + 0.30 * _ind_neutral_rank(values, 'accruals', False)
            )
            r_accel = (
                0.55 * _ind_neutral_rank(values, 'delta_roe', True)
                + 0.45 * _ind_neutral_rank(values, 'roe', True)
            )
            r_pmo = (
                0.50 * _ind_neutral_rank(values, 'vol120', False)
                + 0.25 * _ind_neutral_rank(values, 'turn20', False)
                + 0.25 * _ind_neutral_rank(values, 'abn_turn', False)
            )
            order = (0.30 * r_yield + 0.30 * r_qual + 0.15 * r_accel + 0.25 * r_pmo).sort_values(
                ascending=False, kind='stable'
            )
        else:
            order = pd.Series(dtype=float)
        factors = dict(yield_blend=.30, fcf_yield=.20, ep=.15, gpa=.15, roe=.10, vol120=-.15, turn20=-.10)
    elif key == 'fscore_deep_value':
        factors = dict(ep=.20, bp=.15, fcf_yield=.15, delta_roe=.15, asset_growth=-.15, vol60=-.20)
        values = values[values.roa.gt(.02) & values.ocf_ni.gt(.80) & values.ep.gt(.04) & values.bp.gt(.40)].dropna(subset=list(factors))
        order = _rank(values, factors, 'pv')
    else:
        if panel['b20'] < p['breadth_center']:
            w, message = 0., 'MA20 广度低于门槛，今日空仓。'
        elif not panel['benchmark_ready']:
            w, message = 0., '指数行情缺失，无法计算 RS20。'
        factors = dict(dry=-1., narrow=-1., ignite=1., rs20=1., slope20=1., gap20=-1., ret1=1.)
        peak = np.max(panel['prior_high'][-p['breakout_days']:], axis=0)
        peak = pd.Series(peak, index=data.index).reindex(values.index)
        match = (values.ma20.gt(values.ma60) & values.slope20.gt(0) & values.rs20.ge(p['rs'])
                 & values.dry.le(p['dry']) & values.narrow.le(p['narrow']) & values.ignite.ge(p['ignite'])
                 & values.adjusted_close.gt(peak) & values.gap20.le(p['stretch'])
                 & values.ret1.lt(p['max_ret1']) & ~values.at_limit & bool(w))
        order = -values.loc[match, 'dry'].sort_values(kind='stable')

    selected = []
    sectors = Counter()
    capacity = p['top_k']
    if capacity > 0:
        for sid in order.index:
            industry = values.at[sid, 'industry']
            if 'sector_cap' not in p or sectors[industry] < p['sector_cap']:
                selected.append(sid)
                sectors[industry] += 1
                if len(selected) == capacity:
                    break
    buffer = [sid for sid in order.index[:capacity * p['buffer']] if sid not in selected]
    display = ['code', 'name', 'close', 'industry', 'amt20', *factors]
    if cash:
        values['amt20'] = values.amt_cash
    if key.startswith('dividend_'):
        display += [field for field in ('yield12', 'yield_blend', 'dividend_years') if field not in display]
    rank = pd.Series(np.arange(1, len(order) + 1), index=order.index)

    def records(ids):
        rows = values.loc[ids, display].assign(rank=rank.reindex(ids), score=order.reindex(ids)).reset_index()
        return rows.astype(object).where(pd.notna(rows), None).to_dict('records')

    return dict(rule_id=rule_id, day=panel['day'], b20=panel['b20'], b60=panel['b60'],
                b20_ma5=panel['b20_ma5'], b60_ma5=panel['b60_ma5'], target_weight=float(w),
                pool_count=count, hit_count=len(order), benchmark_ready=panel['benchmark_ready'], message=message,
                params=p, columns=display[4:], top=records(selected), buffer=records(buffer))


def scan_rule(rule_id, day=None, overrides=None):
    p = parameters(rule_id, overrides)
    panel = _panel(day)
    return cached(('alpha-result', id(panel), panel['day'], rule_id, tuple(p.items())), 300,
                  lambda: _select(rule_id, panel, p))


def scan_all(day=None):
    return {rule_id: scan_rule(rule_id, day) for rule_id in ALPHA_RULES}


FACTOR_SPECS = {
    'cash_vol20': ('20日波动', 'pct'),
    'div_vol20': ('20日波动', 'pct'),
    'div_vol60': ('60日波动', 'pct'),
    'vol60': ('60日波动', 'pct'),
    'vol120': ('120日波动', 'pct'),
    'abn_turn': ('异常换手比', 'x'),
    'ocf_ni': ('经营现金流/净利', 'x'),
    'roe': ('ROE', 'pct'),
    'yield12': ('12M股息率', 'pct'),
    'yield_blend': ('混合股息率', 'pct'),
    'dividend_years': ('连续派息', 'yr'),
    'amp20': ('20日振幅', 'pct'),
    'pos60': ('60日上涨占比', 'pct'),
    'abs_gap20': ('MA20偏离', 'pct'),
    'dry': ('缩量比', 'x'),
    'narrow': ('波动比', 'x'),
    'ignite': ('当日量比', 'x'),
    'rs20': ('RS20', 'pct'),
    'slope20': ('MA20抬升', 'pct'),
    'gap20': ('MA20偏离', 'pct'),
    'ret1': ('单日涨幅', 'pct'),
    'gpa': ('毛利/总资产', 'pct'),
    'accruals': ('会计应计项', 'pct'),
    'fcf_a': ('自由现金流/总资产', 'pct'),
    'fcf_yield': ('自由现金流收益率', 'pct'),
    'turn20': ('20日换手率', 'pct'),
    'ep': ('盈利收益率', 'pct'),
    'bp': ('账面市值比', 'pct'),
    'delta_roe': ('ΔROE', 'pct'),
    'asset_growth': ('总资产增速', 'pct'),
}


def _clean_num(value):
    if value is None or pd.isna(value):
        return None
    num = float(value)
    return num if np.isfinite(num) else None


def _fmt_factor(field, value):
    num = _clean_num(value)
    if num is None:
        return None
    label, kind = FACTOR_SPECS[field]
    if kind == 'pct':
        text = f'{num * 100:.2f}%'
    elif kind == 'yr':
        text = f'{int(round(num))}年'
    else:
        text = f'{num:.2f}'
    return {'condition': label, 'unit': kind, 'actual': text, 'threshold': ''}


def scan_alpha_to_db(day: date | None = None) -> dict:
    """将 9 条实证选股规则当日扫描结果幂等写入业务库 scan_run / scan_candidate。"""
    refresh_alpha_rules()
    started_at = datetime.now(timezone.utc)
    results = scan_all(day)
    scan_day = next(iter(results.values()))['day']
    panel_data = _panel(date.fromisoformat(scan_day))['data']
    run_id = f'ALPHA:{scan_day}'
    rule_ids = list(ALPHA_RULES)
    rule_hashes = [
        sha256(json.dumps(ALPHA_RULES[rid], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        for rid in rule_ids
    ]
    signal_at = f'{scan_day}T07:00:00+00:00'
    candidate_rows = []
    for rule_id in rule_ids:
        result = results[rule_id]
        for row in result['top']:
            sid = row['security_id']
            rank = int(row['rank'])
            score = _clean_num(row['score'])
            chg1 = _clean_num(panel_data.at[sid, 'chg1']) if sid in panel_data.index else None
            day_amount = _clean_num(panel_data.at[sid, 'day_amount']) if sid in panel_data.index else None
            hits = [{'condition': f'实证排名第 {rank}', 'unit': '名次',
                     'actual': f'/ 得分 {score:.3f}' if score is not None else '', 'threshold': f"Top {result['params']['top_k']}"}]
            for col in result['columns']:
                if col != 'amt20' and col in FACTOR_SPECS:
                    item = _fmt_factor(col, row.get(col))
                    if item is not None:
                        hits.append(item)
            features = {
                'close': {'value': _clean_num(row.get('close')), 'unit': '元'},
                'chg1': {'value': chg1, 'unit': '比例'},
                'amount': {'value': day_amount, 'unit': '元'},
                'amount_ma20': {'value': _clean_num(row.get('amt20')), 'unit': '元'},
                'rank': {'value': rank, 'unit': '名次'},
                'score': {'value': score, 'unit': '分'},
                'industry': {'value': row.get('industry'), 'unit': '行业'},
                'target_weight': {'value': _clean_num(result.get('target_weight')), 'unit': '比例'},
            }
            for col in result['columns']:
                if col != 'amt20' and col in FACTOR_SPECS:
                    features[col] = {'value': _clean_num(row.get(col)), 'unit': FACTOR_SPECS[col][1]}
            snapshot_payload = {'asof': scan_day, 'features': features}
            candidate_rows.append((
                f'{run_id}-{sid}-{rule_id}', run_id, scan_day, sid, rule_id, signal_at,
                json.dumps(hits, ensure_ascii=False), json.dumps(snapshot_payload, ensure_ascii=False),
            ))

    pool_count = max((int(r['pool_count']) for r in results.values()), default=0)
    status = '成功' if candidate_rows else '零命中'
    excluded = {rid: r['message'] for rid, r in results.items() if r.get('message')}
    finished_at = datetime.now(timezone.utc)

    register_rules()
    with closing(sqlite3.connect(paths.BUSINESS_DB)) as conn:
        conn.executescript(';\n'.join(SCHEMA))
        with conn:
            conn.execute('DELETE FROM scan_candidate WHERE run_id = ?', (run_id,))
            conn.execute('DELETE FROM scan_run WHERE run_id = ?', (run_id,))
            conn.execute(
                'INSERT INTO scan_run VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (run_id, scan_day, 'ALPHA',
                 json.dumps(rule_ids, ensure_ascii=False),
                 json.dumps(rule_hashes, ensure_ascii=False),
                 scan_day, status, pool_count, pool_count, len(candidate_rows), 0,
                 json.dumps(excluded, ensure_ascii=False),
                 started_at.isoformat(), finished_at.isoformat()),
            )
            conn.executemany('INSERT INTO scan_candidate VALUES (?, ?, ?, ?, ?, ?, ?, ?)', candidate_rows)
    return {
        'run_id': run_id, 'trading_date': scan_day, 'mode': 'ALPHA', 'status': status,
        'rule_count': len(rule_ids), 'hit_count': len(candidate_rows),
        'by_rule': {rid: len(results[rid]['top']) for rid in rule_ids},
    }


def register_rules():
    refresh_alpha_rules()
    now = datetime.now(BJ).isoformat()
    rows = []
    for rule_id, rule in ALPHA_RULES.items():
        payload = json.dumps(rule, sort_keys=True, ensure_ascii=False)
        rows.append((rule_id, 1, sha256(payload.encode()).hexdigest(), json.dumps(rule['defaults']),
                     f"{rule['name']}｜{rule['formula']}", rule['status'], now))
    with closing(sqlite3.connect(paths.BUSINESS_DB)) as conn, conn:
        conn.execute(SCHEMA[0])
        conn.executemany(
            'INSERT INTO rule_def VALUES (?,?,?,?,?,?,?) '
            'ON CONFLICT(rule_id) DO UPDATE SET '
            'version=excluded.version, rule_hash=excluded.rule_hash, '
            'params_json=excluded.params_json, description=excluded.description, '
            'status=excluded.status, registered_at=excluded.registered_at',
            rows,
        )


PRESET_SCHEMA = '''CREATE TABLE IF NOT EXISTS alpha_rule_preset (
    preset_id INTEGER PRIMARY KEY, rule_id TEXT NOT NULL, name TEXT NOT NULL,
    params_json TEXT NOT NULL, created_at TEXT NOT NULL)'''


def save_preset(rule_id, name, overrides=None):
    payload = json.dumps(parameters(rule_id, overrides), ensure_ascii=False)
    with closing(sqlite3.connect(paths.BUSINESS_DB)) as conn, conn:
        conn.execute(PRESET_SCHEMA)
        return conn.execute('INSERT INTO alpha_rule_preset(rule_id,name,params_json,created_at) VALUES (?,?,?,?)',
                            (rule_id, name, payload, datetime.now(BJ).isoformat())).lastrowid


def presets():
    with closing(sqlite3.connect(paths.BUSINESS_DB)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'alpha_rule_preset'").fetchone():
            return []
        return [dict(id=i, rule_id=rule, name=name, params=json.loads(payload))
                for i, rule, name, payload in conn.execute('SELECT preset_id,rule_id,name,params_json FROM alpha_rule_preset ORDER BY preset_id DESC')]
