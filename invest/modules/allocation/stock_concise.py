from collections import Counter
from copy import deepcopy
from invest.modules.allocation.lots import domestic_qty, execution_summary, stock_reference

CONCISE_MODES = {
    'etf': '极简 ETF',
    'top5': '精选 5 股',
    'top8': '精选 8 股',
    'top10': '精选 10 股',
    'top15': '精选 15 股',
    'top30': '精选 30 股',
    'full': '原全量',
}

ETF_TO_OTC_FEEDER: dict[str, dict[str, str]] = {
    '512890': {'code': '007466', 'name': '华泰柏瑞红利低波ETF联接A', 'c_code': '007467'},
    '510880': {'code': '009051', 'name': '易方达中证红利ETF联接A', 'c_code': '009052'},
    '518880': {'code': '000216', 'name': '华安黄金ETF联接A', 'c_code': '000217'},
    '511010': {'code': '001512', 'name': '国债3-5年纯债A', 'c_code': ''},
    '511260': {'code': '003376', 'name': '7-10年国开债A', 'c_code': '003377'},
    '513100': {'code': '000834', 'name': '大成纳指100联接A', 'c_code': '008971'},
    '513500': {'code': '050025', 'name': '博时标普500联接A', 'c_code': ''},
    '511880': {'code': '000198', 'name': '天弘余额宝货币', 'c_code': ''},
}


def recommended_mode_for_capital(capital: float) -> str:
    if capital < 100000:
        return 'etf'
    if capital < 300000:
        return 'top5'
    if capital <= 1000000:
        return 'top8'
    return 'top10'


def condense_stock_picks(
    stock_picks: list[dict],
    equity_weight: float,
    mode: str = 'top8',
    capital: float = 0.0,
    max_per_industry: int | None = None,
) -> dict:
    if mode not in CONCISE_MODES:
        raise ValueError(f'未知精简模式: {mode}')
    if mode == 'full':
        return {'stock_picks': deepcopy(stock_picks), 'etf_weights': []}
    if mode == 'etf':
        return {
            'stock_picks': [],
            'etf_weights': [
                {'code': '512890', 'weight': equity_weight * 0.6, 'otc_feeder': ETF_TO_OTC_FEEDER['512890']},
                {'code': '510880', 'weight': equity_weight * 0.4, 'otc_feeder': ETF_TO_OTC_FEEDER['510880']},
            ],
        }
    if equity_weight > 0 and not stock_picks:
        raise ValueError('股票仓位非零，但没有可供精简的候选个股')
    n = int(mode[3:])
    limit = max_per_industry if max_per_industry is not None else (1 if n == 5 else (2 if n <= 10 else 3))
    if limit < 1:
        raise ValueError('行业上限必须大于零')
    ranked = sorted(stock_picks, key=lambda p: (-len(set(p['sources'])), -p['total_weight'], p['code']))
    selected, counts = [], Counter()
    for p in ranked:
        industry = p.get('industry') or '未知'
        if counts[industry] < limit:
            selected.append(p)
            counts[industry] += 1
            if len(selected) == n:
                break
    if len(selected) < n:
        chosen = {p['code'] for p in selected}
        selected.extend(p for p in ranked if p['code'] not in chosen and len(selected) < n)
    if selected and len(selected) < 4 and equity_weight > 0:
        raise ValueError('候选不足4只，无法同时满足单只30%上限及权重守恒')
    out = []
    for p in selected:
        item = deepcopy(p)
        item['sleeve_weight'] = 1 / len(selected)
        item['total_weight'] = equity_weight / len(selected)
        item['target_amount'] = capital * item['total_weight']
        stock_reference(item, item.get('quote_session'))
        item['reason'] = f"{len(set(item['sources']))}条规则共振 · {item.get('industry') or '未知'}"
        out.append(item)
    return {'stock_picks': out, 'etf_weights': []}


def _etf_quotes(codes, day):
    from contextlib import closing
    import duckdb
    import pandas as pd
    from invest.modules.allocation.engine import _bar_files_for_day
    from invest.platform.runtime import paths

    sec = (
        pd.read_parquet(paths.STD_ROOT / 'securities' / 'securities.parquet')
        .sort_values('valid_from')
        .drop_duplicates('security_id', keep='last')
    )
    sub = sec[sec['code'].isin(codes) & sec['instrument_type'].eq('ETF')]
    mapping = dict(zip(sub.security_id, sub.code))
    with closing(duckdb.connect(config={'threads': 4})) as db:
        frame = db.execute(
            '''SELECT security_id, close FROM read_parquet(?)
               WHERE security_id IN (SELECT UNNEST(?)) AND trading_date = ? AND close > 0 AND volume > 0
               QUALIFY row_number() OVER (PARTITION BY security_id ORDER BY trading_date DESC)=1''',
            [_bar_files_for_day(day, 1), list(mapping), day.isoformat()],
        ).df()
    return {mapping[r.security_id]: float(r.close) for r in frame.itertuples()}


def resize_live_allocation(alloc_data: dict, capital: float) -> dict:
    """使用同一套行情、标的和权重，按新本金重算整手金额。"""
    data = deepcopy(alloc_data)
    data['capital'] = capital
    for row in data['rows']:
        amount = capital * row['weight']
        row['amount'] = row['target_amount'] = amount
        if row['is_stock_sleeve']:
            continue
        close = row['close']
        if not close:
            row['pending_quote'] = True
        shares = 0 if row.get('pending_quote') else domestic_qty(row['code'], 'ETF', close, amount)
        if row.get('premium_blocked'):
            row['reference_shares'] = domestic_qty(row['code'], 'ETF', close, amount)
        row['shares'] = shares
        row['actual_amount'] = round(shares * close, 2) if shares else 0.
        note = row['note'].split('当前资金不足 1 手', 1)[0].rstrip('；')
        if shares == 0 and close and close > 0 and not row.get('pending_quote'):
            short_tip = f'当前资金不足 1 手（100 份约需 {close * 100:,.0f} 元），余款并入现金'
            note = f'{note}；{short_tip}' if note else short_tip
        row['note'] = note
    for pick in data['stock_picks']:
        pick['target_amount'] = capital * pick['total_weight']
    _summarize_execution(data)
    return data


ETF_TO_STOCK_TOGGLE_SCHEMES = {'p_vm30_allweather', 'lvbap30_adaptive', 'lowrate_cb_reserve'}


def apply_concise_mode_to_allocation(alloc_data: dict, mode: str = 'top8') -> dict:
    from datetime import date
    from invest.modules.allocation import engine as alloc_engine

    data = deepcopy(alloc_data)
    capital = data['capital']
    scheme_id = str(data.get('scheme_id') or '')
    supports_toggle = scheme_id in ETF_TO_STOCK_TOGGLE_SCHEMES or float(data.get('stock_weight') or 0.0) > 0
    data['supports_stock_toggle'] = supports_toggle
    data['full_stock_count'] = len(alloc_data.get('stock_picks', []))
    if scheme_id == 'hk_connect_v2_lowbeta':
        data.update(supports_stock_toggle=False, concise_mode='full', recommended_concise_mode='full')
        return data
    data['concise_mode'] = mode
    data['recommended_concise_mode'] = 'etf' if scheme_id in ETF_TO_STOCK_TOGGLE_SCHEMES else recommended_mode_for_capital(capital)

    # 20.8 年波管全天候方案默认 A 股腿买 512890；当用户切换到 精选 5/8/10/15 股 或 原全量 时，一键穿透替换为五核基本面个股
    if scheme_id in ETF_TO_STOCK_TOGGLE_SCHEMES and mode in ('top5', 'top8', 'top10', 'top15', 'top30', 'full') and not data.get('stock_weight'):
        cn_row = next((r for r in data.get('rows', []) if r.get('code') == '512890'), None)
        if cn_row and float(cn_row.get('weight') or 0.0) > 0:
            a_weight = float(cn_row['weight'])
            as_of_dt = date.fromisoformat(data['as_of']) if data.get('as_of') else None
            picks, stock_as_of, _, _ = alloc_engine._penetrate_stock_picks(
                a_weight,
                0.0,
                capital,
                as_of_day=as_of_dt,
            )
            if picks:
                new_rows = [r for r in data.get('rows', []) if r.get('code') != '512890']
                new_rows.append(
                    dict(
                        code='五项基本面组合',
                        name='A股五核精选个股（替换 512890）',
                        role='A股核心 · 个股',
                        group='STOCK_ALPHA',
                        weight=a_weight,
                        amount=capital * a_weight,
                        target_amount=capital * a_weight,
                        close=0.0,
                        shares=0,
                        actual_amount=0.0,
                        ann_vol=cn_row.get('ann_vol'),
                        ret60=cn_row.get('ret60'),
                        trend=f'已穿透 {len(picks)} 只五核候选',
                        note='沿用方案的 A 股仓位，用五项基本面规则选出的股票替代 512890。历史曲线仍采用原方案。',
                        is_stock_sleeve=True,
                        href='/alpha-rules#alpha-live',
                        otc_feeder=None,
                    )
                )
                data['rows'] = sorted(new_rows, key=lambda r: -float(r.get('weight') or 0.0))
                data['etf_rows'] = [r for r in data['rows'] if not r.get('is_stock_sleeve')]
                data['stock_weight'] = a_weight
                data['stock_picks'] = picks
                data['full_stock_count'] = len(picks)
                if 'execution_summary' in data and isinstance(data['execution_summary'], dict):
                    data['execution_summary']['stock_as_of'] = stock_as_of

    result = condense_stock_picks(data['stock_picks'], data['stock_weight'], mode, capital)
    for row in data.get('rows', []):
        if row.get('code') in ETF_TO_OTC_FEEDER:
            row['otc_feeder'] = ETF_TO_OTC_FEEDER[row['code']]
    for row in data.get('etf_rows', []):
        if row.get('code') in ETF_TO_OTC_FEEDER:
            row['otc_feeder'] = ETF_TO_OTC_FEEDER[row['code']]
    if mode == 'full':
        data['a_share_leg_mode'] = 'stocks' if data.get('stock_picks') else 'etf'
        _summarize_execution(data)
        return data
    data['stock_picks'] = result['stock_picks']
    if mode == 'etf' and data['stock_weight']:
        day = date.fromisoformat(data['as_of'])
        quotes = _etf_quotes([x['code'] for x in result['etf_weights']], day)
        rows = [r for r in data['rows'] if not r['is_stock_sleeve']]
        for entry in result['etf_weights']:
            code, weight = entry['code'], entry['weight']
            close = quotes.get(code, 0.)
            existing = next((r for r in rows if r['code'] == code), None)
            if existing:
                weight += existing['weight']
                rows.remove(existing)
            amount = capital * weight
            shares = domestic_qty(code, 'ETF', close, amount)
            rows.append(
                dict(
                    code=code,
                    name={'512890': '红利低波ETF', '510880': '红利ETF'}[code],
                    role='A股红利',
                    group='CN_EQ',
                    weight=weight,
                    amount=amount,
                    target_amount=amount,
                    close=close,
                    price_date=day.isoformat() if close else None,
                    pending_quote=not close,
                    shares=shares,
                    actual_amount=round(shares * close, 2),
                    ann_vol=None,
                    ret60=None,
                    trend='',
                    note='替代股票仓位' if close else '缺当日收盘价，保留目标金额',
                    is_stock_sleeve=False,
                    href=None,
                    otc_feeder=ETF_TO_OTC_FEEDER.get(code),
                )
            )
        data['rows'] = sorted(rows, key=lambda r: -r['weight'])
        data['etf_rows'] = list(data['rows'])
        data['stock_weight'] = 0.0
    data['a_share_leg_mode'] = 'stocks' if data.get('stock_picks') else 'etf'
    _summarize_execution(data)
    return data


def _summarize_execution(data: dict) -> None:
    previous = data['execution_summary']
    spot_cap = float(data.get('spot_capital') or data['capital'])
    total_cap = float(data['capital'])
    futures_cash = float(data.get('futures_cash') or previous.get('futures_cash') or 0.0)
    borrow_amt = float(data.get('borrow_amount') or previous.get('borrow_amount') or 0.0)
    stock_w = sum(row['weight'] for row in data['rows'] if row['is_stock_sleeve']) or data['stock_weight']
    # execution_summary 内部以现货腿预算（spot_cap）为基准算整手/门禁余款，避免两融 1.5x 用自有 100 万减 123 万算出负余款
    scale = (spot_cap / total_cap) if total_cap > 0 else 1.0
    norm_stock_w = (stock_w / scale) if scale > 0 else stock_w
    summary = execution_summary(
        spot_cap, data['etf_rows'], data['stock_picks'], previous.get('stock_as_of'),
        data.get('as_of'), norm_stock_w,
    )
    spot_residual = round(float(summary.get('cash_residual') or 0.0), 2)
    summary['total_capital'] = round(total_cap, 2)
    summary['spot_capital'] = round(spot_cap, 2)
    summary['spot_cash_residual'] = spot_residual
    summary['futures_cash'] = round(futures_cash, 2)
    summary['borrow_amount'] = round(borrow_amt, 2)
    if futures_cash > 0 and borrow_amt <= 0:
        summary['cash_residual'] = round(futures_cash + spot_residual, 2)
        summary['strategic_cash'] = round(futures_cash, 2)
    else:
        summary['cash_residual'] = spot_residual
    previous.update(summary)


def stock_mode_comparison(original: dict, active: dict) -> list[dict]:
    if not active.get('supports_stock_toggle'):
        return []
    source = original
    if not source.get('stock_picks') and source.get('scheme_id') in ETF_TO_STOCK_TOGGLE_SCHEMES:
        source = active if active['concise_mode'] == 'full' else apply_concise_mode_to_allocation(original, 'full')
    stocks = source.get('stock_picks') or []
    if len(stocks) < 4:
        return []
    weight = source['stock_weight']
    capital = source['capital']
    options = []
    for mode in ('full', 'top30', 'top15', 'top10', 'top8', 'top5'):
        if mode != 'full' and int(mode[3:]) >= len(stocks) and mode != active['concise_mode']:
            continue
        picks = condense_stock_picks(stocks, weight, mode, capital)['stock_picks']
        counts = execution_summary(capital, [], picks, None, source['as_of'], weight)
        options.append(dict(mode=mode, label=CONCISE_MODES[mode], total=len(picks),
                            used=counts['stock_count_used'], pending=counts['stock_pending_count'],
                            pending_amount=counts['stock_pending_amount'], rounding=counts['stock_rounding'],
                            largest=max(row['total_weight'] for row in picks)))
    return options
