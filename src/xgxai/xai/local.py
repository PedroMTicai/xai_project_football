"""Local explanations: LIME, DiCE counterfactuals and geometry-consistent counterfactual maps."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from xgxai.config import BOOL_FEATURES, SEED
from xgxai.features import get_X, shot_angle, shot_distance, shot_features_from_location

log = logging.getLogger(__name__)

_BINARY_EXTRA = {"gk_in_cone", "gk_in_frame", "saved_to_post", "deflected", "saved_off_target"}


def _is_binary(col: str) -> bool:
    return "=" in col or col in BOOL_FEATURES or col in _BINARY_EXTRA


def _proba_fn(model, columns):
    return lambda arr: model.predict_proba(pd.DataFrame(arr, columns=columns))


def lime_explain(model, X_train: pd.DataFrame, x_row: pd.Series, num_samples: int = 5000,
                 seed: int = SEED) -> pd.Series:
    """LIME weights (goal class) for one instance, one entry per design-matrix column."""
    cols = list(X_train.columns)
    explainer = LimeTabularExplainer(
        X_train.to_numpy(), feature_names=cols, class_names=["miss", "goal"],
        categorical_features=[i for i, c in enumerate(cols) if _is_binary(c)],
        discretize_continuous=True, random_state=seed, mode="classification")
    exp = explainer.explain_instance(x_row[cols].to_numpy(dtype=float), _proba_fn(model, cols),
                                     num_features=len(cols), num_samples=num_samples, labels=(1,))
    weights = pd.Series(0.0, index=cols)
    for idx, w in exp.as_map()[1]:
        weights.iloc[idx] = w
    return weights


class _ThresholdModel:
    """Monotone rescaling of xG so that DiCE's 'class 1' (p >= 0.5) means xG >= target."""

    def __init__(self, model, target: float):
        self.model, self.target = model, target

    def predict_proba(self, X):
        p = self.model.predict_proba(X)[:, 1]
        t = self.target
        q = np.where(p < t, 0.5 * p / t, 0.5 + 0.5 * (p - t) / (1 - t))
        return np.column_stack([1 - q, q])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _seed_dice(seed: int) -> None:
    """Seed DiCE's random method once, globally.

    Passing ``random_seed`` to DiCE re-seeds NumPy before sampling *each* continuous feature, so
    all continuous features receive the same uniform draws (x, y, distance, angle move in
    lockstep). Seeding once and calling DiCE with ``random_seed=None`` keeps runs reproducible
    while sampling features independently.
    """
    import random

    random.seed(seed)
    np.random.seed(seed)


def dice_counterfactuals(model, X_train: pd.DataFrame, y_train, x_row: pd.Series,
                         total_cfs: int = 5,
                         features_to_vary=("x", "y", "distance", "angle", "first_time"),
                         target_xg: float = 0.30, seed: int = SEED) -> pd.DataFrame:
    """DiCE (random method) counterfactuals reaching xG >= ``target_xg``.

    DiCE treats columns independently, so it can move x/y without updating distance/angle (or the
    reverse): this is measured with :func:`geometric_consistency` as part of the critique.
    """
    import dice_ml

    cols = list(X_train.columns)
    data = dice_ml.Data(dataframe=X_train.assign(is_goal=np.asarray(y_train)),
                        continuous_features=cols, outcome_name="is_goal")
    wrapped = _ThresholdModel(model, target_xg)
    dice = dice_ml.Dice(data, dice_ml.Model(model=wrapped, backend="sklearn"), method="random")
    query = x_row[cols].to_frame().T.astype(float)
    _seed_dice(seed)
    try:
        exp = dice.generate_counterfactuals(
            query, total_CFs=total_cfs, desired_class=1, features_to_vary=list(features_to_vary),
            permitted_range={"x": [60, 120], "y": [0, 80]}, random_seed=None)
        cfs = exp.cf_examples_list[0].final_cfs_df
    except Exception as exc:  # DiCE raises when it finds no counterfactual
        log.warning("DiCE found no counterfactual: %r", exc)
        return pd.DataFrame(columns=cols)
    return (cfs if cfs is not None else pd.DataFrame(columns=cols)).reset_index(drop=True)


class _ShotSituationModel:
    """xG of one real shot situation as a function of its actionable inputs only.

    Input columns: ``x``, ``y``, ``body_part``, ``first_time``. Distance, angle and every
    location-dependent freeze-frame feature are recomputed from the shot's freeze-frame (all other
    players stay where they were), so any input maps to a physically coherent situation.
    """

    def __init__(self, model, raw_row: pd.Series, version: str, features: list[str] | None):
        self.model, self.row, self.version, self.features = model, raw_row, version, features

    def xg(self, X: pd.DataFrame) -> np.ndarray:
        rows = []
        for x, y, bp, ft in zip(X["x"], X["y"], X["body_part"], X["first_time"]):
            r = self.row.to_dict()
            r.update(shot_features_from_location(float(x), float(y), self.row["freeze_frame"]))
            r["body_part"] = bp
            r["first_time"] = str(ft) in ("1", "1.0", "True")
            rows.append(r)
        return self.model.predict_proba(get_X(pd.DataFrame(rows), self.version, self.features))[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.xg(X)
        return np.column_stack([1 - p, p])


def dice_constrained(model, train_raw: pd.DataFrame, raw_row: pd.Series, version: str,
                     features: list[str] | None = None, total_cfs: int = 5,
                     target_xg: float = 0.30, seed: int = SEED) -> pd.DataFrame:
    """DiCE over actionable inputs only (location, body part, first time) with geometry and
    freeze-frame features recomputed for every candidate: counterfactuals are always coherent.

    Returns columns ``x, y, body_part, first_time, xg`` (empty frame if none is found).
    """
    import dice_ml
    from raiutils.exceptions import UserConfigValidationException

    cols = ["x", "y", "body_part", "first_time"]
    situation = _ShotSituationModel(model, raw_row, version, features)
    data_df = train_raw[cols].assign(first_time=train_raw["first_time"].astype(int).astype(str),
                                     is_goal=np.asarray(train_raw["is_goal"]))
    data = dice_ml.Data(dataframe=data_df, continuous_features=["x", "y"], outcome_name="is_goal")
    dice = dice_ml.Dice(data, dice_ml.Model(model=_ThresholdModel(situation, target_xg),
                                            backend="sklearn"), method="random")
    query = pd.DataFrame([{"x": float(raw_row["x"]), "y": float(raw_row["y"]),
                           "body_part": raw_row["body_part"],
                           "first_time": str(int(bool(raw_row["first_time"])))}])
    empty = pd.DataFrame(columns=cols + ["xg"])
    _seed_dice(seed)
    try:
        exp = dice.generate_counterfactuals(
            query, total_CFs=total_cfs, desired_class=1, features_to_vary=cols,
            permitted_range={"x": [60, 120], "y": [0, 80],
                             "body_part": ["Right Foot", "Left Foot", "Head"]},
            random_seed=None)
        cfs = exp.cf_examples_list[0].final_cfs_df
    except UserConfigValidationException as exc:
        log.warning("constrained DiCE found no counterfactual: %r", exc)
        return empty
    if cfs is None or cfs.empty:
        return empty
    cfs = cfs[cols].reset_index(drop=True)
    cfs["x"], cfs["y"] = cfs["x"].astype(float), cfs["y"].astype(float)
    cfs["first_time"] = cfs["first_time"].astype(str).isin(["1", "1.0", "True"])
    cfs["xg"] = situation.xg(cfs)
    return cfs


def geometric_consistency(cfs: pd.DataFrame, tol: float = 0.5) -> pd.Series:
    """True where distance/angle still agree with the (possibly changed) x/y location."""
    d = np.array([shot_distance(a, b) for a, b in zip(cfs["x"], cfs["y"])])
    a = np.array([shot_angle(x, y) for x, y in zip(cfs["x"], cfs["y"])])
    ok = (np.abs(cfs["distance"].to_numpy(float) - d) < tol) & \
         (np.abs(cfs["angle"].to_numpy(float) - a) < 0.05)
    return pd.Series(ok, index=cfs.index)


def counterfactual_map(model, raw_row: pd.Series, version: str, xs, ys,
                       body_parts=("Right Foot", "Left Foot", "Head"),
                       features: list[str] | None = None) -> pd.DataFrame:
    """xG of the same situation if the shot were taken from each grid location / body part.

    Every other player stays where the freeze-frame put them; all location-dependent features
    (distance, angle, cone counts, goalkeeper geometry) are recomputed consistently.
    """
    rows = []
    for bp in body_parts:
        for y in ys:
            for x in xs:
                r = raw_row.to_dict()
                r.update(shot_features_from_location(x, y, raw_row["freeze_frame"]))
                r["body_part"] = bp
                rows.append(r)
    df = pd.DataFrame(rows)
    df["xg"] = model.predict_proba(get_X(df, version, features))[:, 1]
    return df[["x", "y", "body_part", "xg"]]


def nearest_counterfactual(cmap: pd.DataFrame, x0: float, y0: float,
                           target_xg: float) -> pd.Series | None:
    """Closest grid option (in metres from the original spot) reaching at least ``target_xg``."""
    ok = cmap[cmap["xg"] >= target_xg]
    if ok.empty:
        return None
    dist = np.hypot(ok["x"] - x0, ok["y"] - y0)
    return ok.loc[dist.idxmin()]
