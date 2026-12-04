import math

import numpy as np
import pandas as pd
import pytest

from xgxai.xai.local import (counterfactual_map, dice_counterfactuals, geometric_consistency,
                             lime_explain, nearest_counterfactual)


def test_lime_returns_weight_per_column(fitted):
    model, X = fitted
    w = lime_explain(model, X, X.iloc[0], num_samples=500)
    assert list(w.index) == list(X.columns)
    assert w.abs().sum() > 0


def test_lime_is_seed_deterministic(fitted):
    model, X = fitted
    a = lime_explain(model, X, X.iloc[0], 500, seed=1)
    b = lime_explain(model, X, X.iloc[0], 500, seed=1)
    assert a.equals(b)


def test_geometric_consistency_flags_incoherent_rows():
    cf = pd.DataFrame({"x": [108, 108], "y": [40, 40], "distance": [12, 30],
                       "angle": [2 * math.atan(1 / 3)] * 2})
    assert geometric_consistency(cf).tolist() == [True, False]


def test_counterfactual_map_closer_is_better_and_nearest(fitted_raw_v2):
    model, row = fitted_raw_v2
    cmap = counterfactual_map(model, row, "v2", xs=np.array([95.0, 112.0]), ys=np.array([40.0]),
                              body_parts=("Right Foot",))
    assert list(cmap.columns) == ["x", "y", "body_part", "xg"]
    assert cmap.set_index("x").loc[112.0, "xg"] > cmap.set_index("x").loc[95.0, "xg"]
    best = nearest_counterfactual(cmap, 95.0, 40.0, target_xg=cmap.xg.max())
    assert best["x"] == 112.0
    assert nearest_counterfactual(cmap, 95.0, 40.0, target_xg=2.0) is None


@pytest.mark.slow
def test_dice_returns_requested_rows(fitted_raw):
    from xgxai.features import get_X
    model, _ = fitted_raw
    from tests.conftest import _synthetic_raw_shots  # noqa: E402
    df = _synthetic_raw_shots(500)
    X, y = get_X(df, "v1"), df["is_goal"]
    far = X.sort_values("distance").iloc[-1]
    cfs = dice_counterfactuals(model, X, y, far, total_cfs=2, target_xg=0.30)
    assert 1 <= len(cfs) <= 2 and set(X.columns) <= set(cfs.columns)
    assert (model.predict_proba(cfs[X.columns].astype(float))[:, 1] >= 0.30).all()


@pytest.mark.slow
def test_dice_constrained_is_coherent_and_reaches_target(fitted_raw_v2, raw_shots_synth):
    from xgxai.features import get_X, shot_features_from_location
    from xgxai.xai.local import dice_constrained
    model, _ = fitted_raw_v2
    df = raw_shots_synth
    row = df.sort_values("distance").iloc[-1]
    cfs = dice_constrained(model, df, row, "v2", total_cfs=2, target_xg=0.30)
    assert 1 <= len(cfs) <= 2
    assert {"x", "y", "body_part", "first_time", "xg"} <= set(cfs.columns)
    assert (cfs["xg"] >= 0.30).all()
    for _, c in cfs.iterrows():  # every counterfactual is a real situation: features recomputed
        r = row.to_dict()
        r.update(shot_features_from_location(c["x"], c["y"], row["freeze_frame"]))
        r["body_part"], r["first_time"] = c["body_part"], bool(c["first_time"])
        p = model.predict_proba(get_X(pd.DataFrame([r]), "v2"))[:, 1][0]
        assert abs(p - c["xg"]) < 1e-6
