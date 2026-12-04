import math

import numpy as np

from xgxai.evaluate import calibration_table, compute_metrics, residual_by_bin


def test_metrics_perfect_and_constant():
    y = np.array([0, 1, 0, 1])
    m = compute_metrics(y, np.array([0.5] * 4))
    assert math.isclose(m["log_loss"], math.log(2)) and math.isclose(m["brier"], 0.25)
    assert m["goals"] == 2 and m["sum_xg"] == 2.0 and m["n"] == 4


def test_calibration_table_counts_sum_to_n():
    p = np.linspace(0.01, 0.99, 500)
    y = (np.random.default_rng(0).random(500) < p).astype(int)
    t = calibration_table(y, p)
    assert t["count"].sum() == 500 and list(t.columns) == ["mean_pred", "frac_goals", "count"]


def test_residual_by_bin_detects_underprediction():
    values = np.array([0, 0, 1, 1])
    r = residual_by_bin(np.array([1, 1, 0, 0]), np.array([0.5, 0.5, 0.5, 0.5]), values, bins=[-0.5, 0.5, 1.5])
    assert r["residual"].round(2).tolist() == [0.5, -0.5]
    assert r["n"].tolist() == [2, 2]
