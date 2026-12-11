"""quant_stats 数学与回测统计审计单元测试（对齐 Bailey/López de Prado 2012/2014 与 Lo 2002）。"""
from __future__ import annotations

import math
import numpy as np

from invest.modules.backtest.quant_stats import (
    audit_return_series,
    deflated_sharpe_ratio,
    drawdown_stats,
    expected_max_sharpe,
    historical_var_es,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_t_stat_autocorr,
    sqrt_impact,
)


def test_psr_dsr_mintrl_reference_values():
    assert round(expected_max_sharpe(50, 0.5), 2) == 1.14
    assert round(probabilistic_sharpe_ratio(0.1, 0.0, 100), 2) == 0.84
    assert deflated_sharpe_ratio(0.5, 1, 0.1, 100) > 0.99
    assert round(min_track_record_length(0.1, 0.0)) == 273
    assert min_track_record_length(-0.05, 0.0) is None


def test_lo_autocorr_t_stat_shrinks_under_positive_autocorr():
    rng = np.random.default_rng(7)
    eps = rng.normal(0.003, 0.01, 500)
    # Construct positively autocorrelated return series (AR(1), phi=0.5)
    ar = np.empty_like(eps)
    ar[0] = eps[0]
    for i in range(1, len(eps)):
        ar[i] = 0.5 * ar[i - 1] + eps[i]
    naive_t = (ar.mean() / ar.std(ddof=1)) * np.sqrt(len(ar))
    lo_t = sharpe_t_stat_autocorr(ar)
    assert 0.0 < lo_t < naive_t


def test_var_es_drawdown_and_sqrt_impact():
    r = np.array([-0.08, -0.05, -0.02, 0.01, 0.02, 0.03, -0.01, 0.01, 0.02, 0.01] * 5)
    var95, es95 = historical_var_es(r, 0.95)
    assert es95 >= var95 > 0.04
    mdd, underwater = drawdown_stats([-0.10, -0.10, 0.05, 0.05, 0.30])
    assert math.isclose(mdd, 0.19, rel_tol=1e-4)
    assert underwater == 4
    assert round(sqrt_impact(0.02, 1_000_000, 100_000_000), 6) == 0.002


def test_audit_return_series_outputs_all_keys():
    rng = np.random.default_rng(42)
    r = rng.normal(0.002, 0.01, 500)
    out = audit_return_series(r, n_trials=20, risk_free=0.02)
    for k in ("psr", "dsr", "lo_t_stat", "min_track_years", "hist_var_95", "hist_es_95", "longest_underwater_days"):
        assert k in out and out[k] is not None
    assert out["dsr"] < out["psr"]
