"""量化实验室。信号取调仓日收盘，组合收益取下一交易日开盘到下次再平衡开盘。"""
from __future__ import annotations

from datetime import timedelta

import duckdb
import numpy as np
import pandas as pd

from invest.modules.screening.features import ACTION_SOURCE_PRIORITY
from invest.platform.runtime.paths import STD_ROOT

FACTORS = {
    "momentum": "20 日动量", "reversal": "5 日反转", "volatility": "20 日波动率",
    "amount": "成交额对数", "volume_ratio": "20 日量比", "ma_gap": "20 日均线偏离度",
}
BAR_COLUMNS = ["security_id", "trading_date", "open", "high", "low", "close", "volume", "amount"]


def partitions(table, start=None, end=None):
    return sorted(str(path) for path in (STD_ROOT / table).rglob("*.parquet")
                  if not path.parent.name.startswith("year=") or
                  (start is None or int(path.parent.name[5:]) >= start.year) and
                  (end is None or int(path.parent.name[5:]) <= end.year))


def query(sql, args):
    with duckdb.connect(config={"threads": 4}) as conn:
        return conn.execute(sql, args).df()


def bars(start, end, ids=None, stocks=False, columns=BAR_COLUMNS):
    files = partitions("daily_bars", start, end)
    if not files:
        return pd.DataFrame(columns=columns)
    where, args = "trading_date between ? and ?", [files, start, end]
    if ids is not None:
        where += " and security_id in (select unnest(?))"
        args.append(ids)
    if stocks:
        where += " and security_id in (select security_id from read_parquet(?) where instrument_type='STOCK')"
        args.append(partitions("securities"))
    return query(f"select {', '.join(columns)} from read_parquet(?) where {where}", args)


def latest_day(end):
    files = partitions("daily_bars", end=end)
    if files:
        return query("select max(trading_date) as day from read_parquet(?) where trading_date <= ?",
                     [files[-1:], end]).day.iloc[0]
    return pd.NaT


def _adjust(opening, close):
    """把实施的公司行动折为后复权价格。停牌期间仍保留除权事件，使用停牌前最后收盘价。"""
    files = partitions("corporate_actions")
    if not files or close.empty:
        return opening, close
    actions = query("""select security_id, ex_date, action_type, source, cash_per_share,
                              ratio_per_share, rights_price
                       from read_parquet(?) where ex_date > ? and ex_date <= ?
                         and plan_status like '实施%' and security_id in (select unnest(?))""",
                    [files, close.index[0], close.index[-1], list(close.columns)])
    if actions.empty:
        return opening, close
    actions["priority"] = actions.source.map({s: i for i, s in enumerate(ACTION_SOURCE_PRIORITY)})
    actions = actions.sort_values("priority").drop_duplicates(["security_id", "ex_date", "action_type"])
    actions["cash"] = actions.cash_per_share.where(actions.action_type.eq("CASH_DIVIDEND"), 0)
    actions["bonus"] = actions.ratio_per_share.where(actions.action_type.isin(["BONUS_SHARE", "TRANSFER_SHARE"]), 0)
    actions["rights"] = actions.ratio_per_share.where(actions.action_type.eq("RIGHTS") & actions.rights_price.notna(), 0)
    actions["cost"] = actions.rights * actions.rights_price.fillna(0)
    items = actions.groupby(["security_id", "ex_date"], as_index=False)[["cash", "bonus", "rights", "cost"]].sum()
    row = close.index.searchsorted(items.ex_date)
    col = close.columns.get_indexer(items.security_id)
    previous = close.ffill().to_numpy()[row - 1, col]
    reference = (previous - items.cash.to_numpy() + items.cost.to_numpy()) / (1 + items.bonus.to_numpy() + items.rights.to_numpy())
    valid = (reference > 0) & (previous > 0)
    steps = np.ones(close.shape)
    np.multiply.at(steps, (row[valid], col[valid]), previous[valid] / reference[valid])
    factors = np.cumprod(steps, axis=0)
    return opening * factors, close * factors


def _prices(frame, columns):
    return {key: frame.pivot(index="trading_date", columns="security_id", values=key).astype(float)
            for key in columns}


def sample(start, end, horizon, pool):
    frame = bars(start - timedelta(days=70), end, stocks=True,
                 columns=["security_id", "trading_date", "open", "close", "amount", "volume"])
    prices = _prices(frame, ["open", "close", "amount", "volume"])
    close = prices["close"].where(prices["close"] > 0)
    opening, close = _adjust(prices["open"].where(prices["open"] > 0), close)
    day = close.index
    signal = np.arange(day.searchsorted(pd.Timestamp(start)), len(day), horizon)
    activity = prices["amount"].rolling(20, min_periods=15).mean()
    eligible = (activity > 0) & (prices["amount"] > 0) & close.notna()
    if pool:
        eligible &= activity.where(eligible).rank(axis=1, ascending=False, method="first") <= pool
    daily_return = close.pct_change(fill_method=None)
    features = {
        "momentum": close / close.shift(20) - 1,
        "reversal": 1 - close / close.shift(5),
        "volatility": daily_return.rolling(20).std(),
        "amount": np.log(prices["amount"].where(prices["amount"] > 0)),
        "volume_ratio": prices["volume"] / prices["volume"].shift().rolling(20).mean().replace(0, np.nan),
        "ma_gap": close / close.rolling(20).mean() - 1,
    }
    forward = opening.shift(-horizon - 1) / opening.shift(-1) - 1
    ready = pd.Series(day, index=day).shift(-horizon - 1)
    return {"features": {k: x.where(eligible).iloc[signal] for k, x in features.items()},
            "forward": forward.iloc[signal], "ready": ready.iloc[signal]}


def correlations(score, future, minimum):
    mask = score.notna() & future.notna()
    x, y = score.where(mask), future.where(mask)
    count = mask.sum(axis=1)
    return (x.T.corrwith(y.T).where(count >= minimum),
            x.rank(axis=1).T.corrwith(y.rank(axis=1).T).where(count >= minimum), count)


def _number(value):
    return float(value) if np.isfinite(value) else None


def _series(values):
    return [_number(value) for value in values]


def _stats(values):
    clean = values.dropna()
    mean = clean.mean()
    sd = clean.std()
    ratio = mean / sd if sd > 0 else np.nan
    return {"mean": _number(mean), "ir": _number(ratio), "t": _number(ratio * np.sqrt(len(clean))),
            "n": len(clean)}


def _groups(score, future, layers):
    # 只按信号日可见分数分层；缺失未来价格单独从该期已兑现收益统计剔除。
    ranks = score.rank(axis=1, method="first")
    group = np.floor((ranks - 1).div(score.count(axis=1).replace(0, np.nan), axis=0) * layers)
    results = [future.where(group.eq(k)).mean(axis=1) for k in range(layers)]
    return results, results[-1] - results[0]


def _curve(values):
    return _series((1 + values).cumprod())


def single_factor(data, key, layers):
    score, future = data["features"][key], data["forward"]
    ic, rank, count = correlations(score, future, layers)
    groups, spread = _groups(score, future, layers)
    dates = [day.date().isoformat() for day in future.index]
    return {"name": FACTORS[key], "dates": dates, "ic": _stats(ic), "rank": _stats(rank),
            "rows": list(zip(dates, _series(ic), _series(rank), map(int, count))),
            "curves": {**{f"第 {i} 层": _curve(r) for i, r in enumerate(groups, 1)}, "最高减最低": _curve(spread)},
            "spread": _number((1 + spread.dropna()).prod() - 1) if spread.notna().any() else None}


def _normalize(features):
    ranks = [feature.rank(axis=1, pct=True) for feature in features]
    return np.stack([rank.sub(rank.mean(axis=1), axis=0).div(rank.std(axis=1).replace(0, np.nan), axis=0)
                     .to_numpy() for rank in ranks], axis=-1)


def model(data, keys, method, training_end):
    future = data["forward"]
    ready = data["ready"]
    x = _normalize([data["features"][k] for k in keys])
    valid_x = np.isfinite(x).all(axis=2)
    y = future.to_numpy()
    dates = future.index
    training_end = pd.Timestamp(training_end)
    history = np.full(y.shape, np.nan)
    equal = np.full(y.shape, np.nan)
    coefficients = []
    last = []
    for i in np.flatnonzero(dates > training_end):
        # 每期只取已兑现的最近 24 个历史信号。开盘尚未发生的标签无资格进入训练。
        past = np.flatnonzero(ready < dates[i])[-24:]
        if method != "equal" and len(past) < 4:
            continue
        mask = valid_x[i]
        if not mask.any():
            continue
        weights = np.ones(len(keys)) / len(keys)
        intercept = 0.0
        if method == "icir":
            estimates = []
            for j in range(len(keys)):
                row = pd.DataFrame(x[past, :, j])
                _, rank, _ = correlations(row, pd.DataFrame(y[past]), 10)
                estimates.append(_stats(rank)["ir"])
            weights = np.array([v if v is not None else 0.0 for v in estimates])
            weights = weights / np.abs(weights).sum() if weights.any() else np.ones(len(keys)) / len(keys)
        elif method == "ridge":
            labeled = valid_x[past] & np.isfinite(y[past])
            train_x, target = x[past][labeled], y[past][labeled]
            if len(target) <= len(keys):
                continue
            center, mean = train_x.mean(axis=0), target.mean()
            centered = train_x - center
            weights = np.linalg.solve(centered.T @ centered + .1 * len(target) * np.eye(len(keys)),
                                      centered.T @ (target - mean))
            intercept = mean - center @ weights
        equal[i, mask] = x[i, mask].mean(axis=1)
        history[i, mask] = x[i, mask] @ weights + intercept
        stamp = dates[i].date().isoformat()
        coefficients.append([stamp, *_series(weights)])
        idx = np.flatnonzero(mask)
        top = idx[np.argsort(-history[i, idx], kind="stable")[:20]]
        last = [(future.columns[j], float(history[i, j])) for j in top]
    scores = pd.DataFrame(history, index=dates, columns=future.columns)
    baseline = pd.DataFrame(equal, index=dates, columns=future.columns)
    _, rank, _ = correlations(scores, future, 10)
    _, equal_rank, _ = correlations(baseline, future, 10)
    # 真实执行按当期得分取 Top20。等权基准用同一批可预测日期与同样的组合构建规则。
    top_ret = lambda frame: future.where(frame.rank(axis=1, method="first", ascending=False) <= 20).mean(axis=1)
    known = scores.notna().any(axis=1) & ready.notna()
    curves = {"所选模型 Top20": _curve(top_ret(scores)[known]), "等权因子 Top20": _curve(top_ret(baseline)[known])}
    return {"dates": [d.date().isoformat() for d in dates[known]], "curves": curves,
            "rank": _stats(rank), "baseline": _stats(equal_rank), "coefficients": coefficients,
            "factors": [FACTORS[k] for k in keys], "top": last}


def allocation(frame, ids, weights, frequency, years, initial, monthly):
    prices = _prices(frame, ["open", "close"])
    _, adjusted = _adjust(prices["open"], prices["close"].where(prices["close"] > 0))
    close = adjusted.reindex(columns=ids).dropna()
    if len(close) < 3:
        return None
    weights = np.asarray(weights) / sum(weights)
    returns = close.pct_change(fill_method=None).iloc[1:]
    period = close.index.to_period(frequency)
    changes = np.r_[np.flatnonzero(period[1:] != period[:-1]), len(close) - 1]
    # 每段持有份额固定，在月/季/年末最后一个共同交易日收盘再平衡。
    positions = np.unique(np.r_[0, changes])
    asset = close.to_numpy()
    nav = np.ones(len(close))
    for left, right in zip(positions[:-1], positions[1:]):
        nav[left + 1:right + 1] = nav[left] * ((asset[left + 1:right + 1] / asset[left]) @ weights)
    realized = nav[1:] / nav[:-1] - 1
    sd = realized.std(ddof=1)
    # 多元日对数收益，以 21 个交易日换算到月，相关性由协方差保留。
    log_ret = np.log1p(returns.to_numpy())
    mean, covariance = log_ret.mean(axis=0), np.cov(log_ret, rowvar=False)
    rng = np.random.default_rng(1729)
    simulated = np.exp(rng.multivariate_normal(mean * 21, covariance * 21, size=(years * 12, 1000)))
    wealth = np.full(1000, float(initial))
    holdings = wealth[:, None] * weights
    fan = [[float(initial)] * 5]
    step = {"M": 1, "Q": 3, "Y": 12}[frequency]
    for i, multipliers in enumerate(simulated, 1):
        holdings *= multipliers
        value = holdings.sum(axis=1)
        wealth = np.maximum(value + monthly, 0)
        if i % step == 0:
            holdings = wealth[:, None] * weights
        else:
            scale = np.divide(wealth, value, out=np.zeros_like(wealth), where=value > 0)
            holdings *= scale[:, None]
            holdings[value == 0] = wealth[value == 0, None] * weights
        fan.append(np.percentile(wealth, [10, 25, 50, 75, 90]).tolist())
    return {"dates": [d.date().isoformat() for d in close.index], "nav": _series(nav),
            "annual": float(nav[-1] ** (252 / len(realized)) - 1),
            "drawdown": float((nav / np.maximum.accumulate(nav) - 1).min()),
            "sharpe": _number(realized.mean() / sd * np.sqrt(252)) if sd > 0 else None,
            "paths": 1000, "fan": np.asarray(fan).T.tolist(), "months": list(range(years * 12 + 1)),
            "weights": weights.tolist()}
