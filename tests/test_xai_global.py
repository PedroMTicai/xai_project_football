import numpy as np
import pandas as pd

from xgxai.xai.global_ import (ale_1d, global_importance, group_attributions,
                               grouped_permutation_importance, pdp_1d, shap_values, xg_grid)


def test_shap_additivity(fitted):
    model, X = fitted
    e = shap_values(model, X)
    margin = model.predict(X, output_margin=True)
    assert e.values.shape == X.shape and list(e.feature_names) == list(X.columns)
    assert np.allclose(e.values.sum(1) + e.base_values, margin, atol=1e-4)


def test_group_attributions_sums_dummies():
    a = pd.DataFrame({"body_part=Head": [1.0], "body_part=Right Foot": [2.0], "distance": [3.0]})
    assert group_attributions(a).to_dict("records") == [{"body_part": 3.0, "distance": 3.0}]


def test_global_importance_sorted_desc():
    a = pd.DataFrame({"a": [1.0, -1.0], "b": [3.0, -3.0]})
    imp = global_importance(a)
    assert imp.index.tolist() == ["b", "a"] and imp["b"] == 3.0


def test_ale_is_decreasing_for_decreasing_function():
    X = pd.DataFrame({"distance": np.linspace(0, 40, 400), "z": 0.0})
    ale = ale_1d(lambda d: np.exp(-d["distance"].to_numpy() / 10), X, "distance")
    assert (np.diff(ale["ale"]) < 0).all()
    assert abs(np.average(ale["ale"], weights=ale["count"])) < 1e-6


def test_pdp_returns_one_row_per_grid_value(fitted):
    model, X = fitted
    pdp = pdp_1d(lambda d: model.predict_proba(d)[:, 1], X, "distance", np.array([5.0, 30.0]))
    assert pdp["value"].tolist() == [5.0, 30.0] and pdp["mean_pred"].iloc[0] > pdp["mean_pred"].iloc[1]


def test_permutation_importance_of_noise_is_near_zero(fitted_with_noise):
    model, X, y = fitted_with_noise
    imp = grouped_permutation_importance(model, X, y, n_repeats=3)
    assert imp.loc["distance", "mean"] > imp.loc["noise", "mean"]
    assert {"mean", "std"} <= set(imp.columns)


def test_xg_grid_shape_and_far_is_lower(fitted_raw):
    model, ref = fitted_raw
    g = xg_grid(model, ref, "v1", xs=np.array([90.0, 115.0]), ys=np.array([40.0]))
    assert g.shape == (1, 2) and g[0, 1] > g[0, 0]
