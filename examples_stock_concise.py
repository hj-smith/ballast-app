from collections import Counter
from datetime import date
from contextlib import closing
import duckdb
import numpy as np
import pandas as pd
from invest.modules.allocation.engine import compute_live_allocation, _bar_files_for_day
from invest.modules.allocation.stock_concise import apply_concise_mode_to_allocation, recommended_mode_for_capital
from invest.modules.backtest.multi_year import _load_actions
from invest.modules.data.etf_actions import load_etf_actions, build_etf_total_return_series
from invest.platform.runtime import paths

modes = ('full','top10','top8','top5','etf')
base = compute_live_allocation('core_band_rebal', 100000)
variants = {mode: apply_concise_mode_to_allocation(base, mode) for mode in modes}
assert [recommended_mode_for_capital(x) for x in (99999,100000,300000,1000000,1000001)] == ['etf','top5','top8','top8','top10']
print('最新交易日:',base['as_of'])
for mode, a in variants.items():
    picks = a['stock_picks']
    assert abs(sum(p['total_weight'] for p in picks) + sum(r['weight'] for r in a['etf_rows']) - 1) < 1e-8
    if mode.startswith('top'):
        assert len(picks) == int(mode[3:])
        assert max(p['total_weight'] for p in picks) <= .45*.30
    print(mode, '标的数',len(picks)+len(a['etf_rows']), '行业',dict(Counter(p['industry'] for p in picks)))
    for capital in (100000,300000,1000000):
        amounts = [capital*p['total_weight'] for p in picks] + [capital*r['weight'] for r in a['etf_rows']]
        print('  资金',capital,'理论单笔目标范围',round(min(amounts),2),'-',round(max(amounts),2),'每笔最低5元合计/资金',f'{5*len(amounts)/capital:.3%}')

# 今日名单回看，带未来信息，不能作为历史选股回测或预测。
codes = sorted({p['code'] for a in variants.values() for p in a['stock_picks']} | {r['code'] for a in variants.values() for r in a['etf_rows']})
sec = pd.read_parquet(paths.STD_ROOT / 'securities' / 'securities.parquet').sort_values('valid_from').drop_duplicates('security_id', keep='last')
sec = sec[sec.code.isin(codes) & sec.instrument_type.isin(['STOCK','ETF'])]
ids = dict(zip(sec.security_id, sec.code))
types = dict(zip(sec.code,sec.instrument_type))
day = date.fromisoformat(base['as_of'])
with closing(duckdb.connect(config={'threads':4})) as db:
    bars = db.execute('SELECT security_id,trading_date,close FROM read_parquet(?) WHERE security_id IN (SELECT UNNEST(?)) AND trading_date <= ? AND close > 0 ORDER BY trading_date', [_bar_files_for_day(day,5),list(ids),day.isoformat()]).df()
bars['trading_date'] = pd.to_datetime(bars.trading_date)
actions = _load_actions()
etf_actions = load_etf_actions(end=day)
series = {}
for sid, group in bars.groupby('security_id'):
    code = ids[sid]
    group = group.drop_duplicates('trading_date').sort_values('trading_date').set_index('trading_date')
    if types[code] == 'ETF':
        data = build_etf_total_return_series(code, group.reset_index(), actions=etf_actions)
        series[code] = pd.Series(data.adj_close.to_numpy(),index=pd.to_datetime(data.trading_date))
    else:
        g = actions[actions.security_id.eq(sid)].groupby('ex_date')[['cash','shares','paid']].sum()
        pre = group.close.shift()
        g = g.reindex(group.index).fillna(0)
        ref = (pre-g.cash+g.paid)/(1+g.shares)
        factor = (pre/ref).where((pre>0)&(ref>0),1).cumprod()
        series[code] = group.close*factor
prices = pd.DataFrame(series).sort_index().ffill().dropna()
assert len(prices)>252, '共同有效历史不足一年'
print('今日名单回看（存在未来信息，不是历史策略回测；复权、每日偏离带5个百分点再平衡、无交易成本）：',prices.index[0].date(),'至',prices.index[-1].date(),len(prices),'交易日')
for mode,a in variants.items():
    weights = {r['code']:r['weight'] for r in a['etf_rows']}
    weights.update({p['code']:p['total_weight'] for p in a['stock_picks']})
    cols = list(weights)
    target = np.array([weights[c] for c in cols]); values = target.copy(); nav=[1.0]
    returns = prices[cols].pct_change().fillna(0).to_numpy()
    for daily in returns[1:]:
        values *= 1+daily
        total=values.sum(); nav.append(total)
        if np.max(np.abs(values/total-target)) > .05: values=target*total
    nav=np.array(nav); ret=nav[1:]/nav[:-1]-1
    print(mode,'累计',f'{nav[-1]-1:.2%}','年化',f'{nav[-1]**(252/len(ret))-1:.2%}','最大回撤',f'{np.min(nav/np.maximum.accumulate(nav)-1):.2%}','年化波动',f'{np.std(ret,ddof=1)*np.sqrt(252):.2%}')
print('断言通过')
