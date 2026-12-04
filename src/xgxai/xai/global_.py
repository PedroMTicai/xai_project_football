"""Global explanations: TreeSHAP, grouped permutation importance, ALE / PDP and xG pitch maps."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import log_loss

from xgxai.config import SEED
from xgxai.features import feature_groups, get_X, shot_angle, shot_distance

PredictFn = Callable[[pd.DataFrame], np.ndarray]


def _iteration_range(model) -> tuple[int, int]:
    best = getattr(model, "best_iteration", None)
    return (0, best + 1) if best is not None else (0, 0)


def shap_values(model, X: pd.DataFrame) -> shap.Explanation:
    """Exact TreeSHAP values (log-odds) computed natively by XGBoost (``pred_contribs``)."""
    dm = xgb.DMatrix(X, feature_names=list(X.columns))
    contribs = model.get_booster().predict(dm, pred_contribs=True,
                                           iteration_range=_iteration_range(model))
    return shap.Explanation(values=contribs[:, :-1], base_values=contribs[:, -1],
                            data=X.to_numpy(), feature_names=list(X.columns))


def group_attributions(attr: pd.DataFrame) -> pd.DataFrame:
    """Sum attributions of columns that belong to the same raw feature (one-hot dummies)."""
    groups = feature_groups(list(attr.columns))
    order = list(dict.fromkeys(groups.values()))
    return attr.T.groupby(pd.Series(groups), sort=False).sum().T[order]


def global_importance(attr: pd.DataFrame) -> pd.Series:
    """Mean absolute grouped attribution per raw feature, sorted descending."""
    return group_attributions(attr).abs().mean().sort_values(ascending=False)


def grouped_permutation_importance(model, X: pd.DataFrame, y, n_repeats: int = 10,
                                   seed: int = SEED) -> pd.DataFrame:
    """Increase in log-loss when all columns of a raw feature are permuted jointly."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    base = log_loss(y, model.predict_proba(X)[:, 1], labels=[0, 1])
    groups = feature_groups(list(X.columns))
    rows = {}
    for g in dict.fromkeys(groups.values()):
        cols = [c for c, gg in groups.items() if gg == g]
        scores = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].to_numpy()[perm]
            scores.append(log_loss(y, model.predict_proba(Xp)[:, 1], labels=[0, 1]) - base)
        rows[g] = {"mean": float(np.mean(scores)), "std": float(np.std(scores))}
    return pd.DataFrame(rows).T.sort_values("mean", ascending=False)


def ale_1d(predict_fn: PredictFn, X: pd.DataFrame, feature: str, n_bins: int = 20) -> pd.DataFrame:
    """First-order Accumulated Local Effects (Apley & Zhu, 2020), centred to weighted mean zero.

    Each row of the output is one quantile bin: its upper ``edge``, the centred ``ale`` value and
    the number of rows in the bin.
    """
    values = X[feature].to_numpy(dtype=float)
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
    bins = pd.cut(values, bins=edges, include_lowest=True, labels=False)
    effects, counts = [], []
    for k in range(len(edges) - 1):
        idx = np.where(bins == k)[0]
        counts.append(len(idx))
        if len(idx) == 0:
            effects.append(0.0)
            continue
        lo, hi = X.iloc[idx].copy(), X.iloc[idx].copy()
        lo[feature], hi[feature] = edges[k], edges[k + 1]
        effects.append(float(np.mean(predict_fn(hi) - predict_fn(lo))))
    ale = np.cumsum(effects)
    counts = np.asarray(counts)
    ale = ale - np.average(ale, weights=counts)
    return pd.DataFrame({"edge": edges[1:], "ale": ale, "count": counts})


def pdp_1d(predict_fn: PredictFn, X: pd.DataFrame, feature: str, grid: np.ndarray) -> pd.DataFrame:
    """Partial dependence: mean prediction with ``feature`` forced to each grid value."""
    out = []
    for v in grid:
        Xv = X.copy()
        Xv[feature] = v
        out.append(float(np.mean(predict_fn(Xv))))
    return pd.DataFrame({"value": grid, "mean_pred": out})


def xg_grid(model, reference: pd.Series, version: str, xs: np.ndarray, ys: np.ndarray,
            features: list[str] | None = None) -> np.ndarray:
    """xG over a pitch grid for a reference shot: only location, distance and angle change.

    Returns an array of shape (len(ys), len(xs)).
    """
    gx, gy = np.meshgrid(xs, ys)
    rows = pd.DataFrame([reference] * gx.size).reset_index(drop=True)
    rows["x"], rows["y"] = gx.ravel(), gy.ravel()
    rows["distance"] = [shot_distance(a, b) for a, b in zip(rows["x"], rows["y"])]
    rows["angle"] = [shot_angle(a, b) for a, b in zip(rows["x"], rows["y"])]
    p = model.predict_proba(get_X(rows, version, features))[:, 1]
    return p.reshape(gx.shape)
