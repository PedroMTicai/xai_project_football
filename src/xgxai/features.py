"""Shot features: pitch geometry, freeze-frame context and the design matrix per model version."""
from __future__ import annotations

import math

import pandas as pd

from xgxai.config import (CATEGORIES, FEATURE_SETS, FREEZE_FEATURES, GOAL_CENTER, GOAL_X,
                          POST_LEFT_Y, POST_RIGHT_Y)

_EPS = 1e-9
_NO_DEFENDER_DISTANCE = 40.0  # used when no outfield opponent appears in the freeze-frame


# --- Geometry ------------------------------------------------------------------
def shot_distance(x: float, y: float) -> float:
    """Euclidean distance (StatsBomb yards) from the shot location to the goal centre."""
    return math.hypot(GOAL_CENTER[0] - x, GOAL_CENTER[1] - y)


def shot_angle(x: float, y: float) -> float:
    """Angle (radians) subtended by the two goal posts as seen from the shot location."""
    if shot_distance(x, y) < 1e-6:
        return math.pi
    ax, ay = GOAL_X - x, POST_LEFT_Y - y
    bx, by = GOAL_X - x, POST_RIGHT_Y - y
    cross = ax * by - ay * bx
    dot = ax * bx + ay * by
    return math.atan2(abs(cross), dot)


def _cross(ox: float, oy: float, ax: float, ay: float, bx: float, by: float) -> float:
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def in_shot_cone(px: float, py: float, x: float, y: float) -> bool:
    """True if point (px, py) lies inside (or on the border of) the shooter-posts triangle."""
    d1 = _cross(x, y, GOAL_X, POST_LEFT_Y, px, py)
    d2 = _cross(GOAL_X, POST_LEFT_Y, GOAL_X, POST_RIGHT_Y, px, py)
    d3 = _cross(GOAL_X, POST_RIGHT_Y, x, y, px, py)
    has_neg = d1 < -_EPS or d2 < -_EPS or d3 < -_EPS
    has_pos = d1 > _EPS or d2 > _EPS or d3 > _EPS
    return not (has_neg and has_pos)


def point_line_distance(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Perpendicular distance from (px, py) to the line through (x1, y1) and (x2, y2)."""
    length = math.hypot(x2 - x1, y2 - y1)
    if length < _EPS:
        return math.hypot(px - x1, py - y1)
    return abs(_cross(x1, y1, x2, y2, px, py)) / length


# --- Freeze-frame context ------------------------------------------------------
def _is_goalkeeper(player: dict) -> bool:
    return (player.get("position") or {}).get("name") == "Goalkeeper"


def freeze_frame_features(x: float, y: float, freeze_frame: list[dict]) -> dict[str, float]:
    """Context features from the StatsBomb shot freeze-frame (positions at the moment of the shot).

    Defenders are opponents other than the goalkeeper. If the opposing goalkeeper is not in the
    frame, it is assumed to stand on the goal centre and ``gk_in_frame`` is 0.
    """
    freeze_frame = freeze_frame or []
    opponents = [p for p in freeze_frame if not p.get("teammate", False)]
    keepers = [p for p in opponents if _is_goalkeeper(p)]
    defenders = [p["location"] for p in opponents if not _is_goalkeeper(p)]

    def_dists = [math.hypot(px - x, py - y) for px, py in defenders]
    if keepers:
        gkx, gky = keepers[0]["location"][:2]
    else:
        gkx, gky = GOAL_CENTER

    feats = {
        "n_def_in_cone": float(sum(in_shot_cone(px, py, x, y) for px, py in defenders)),
        "n_players_in_cone": float(sum(in_shot_cone(p["location"][0], p["location"][1], x, y)
                                       for p in freeze_frame)),
        "dist_nearest_def": min(def_dists) if def_dists else _NO_DEFENDER_DISTANCE,
        "n_def_within_2m": float(sum(d <= 2.0 for d in def_dists)),
        "n_def_within_5m": float(sum(d <= 5.0 for d in def_dists)),
        "gk_dist_to_goal_line": abs(GOAL_X - gkx),
        "gk_dist_to_shot_line": point_line_distance(gkx, gky, x, y, *GOAL_CENTER),
        "gk_in_cone": float(in_shot_cone(gkx, gky, x, y)),
        "gk_dist_to_shooter": math.hypot(gkx - x, gky - y),
        "gk_in_frame": float(bool(keepers)),
    }
    return {k: feats[k] for k in FREEZE_FEATURES}


def shot_features_from_location(x: float, y: float, freeze_frame: list[dict]) -> dict[str, float]:
    """All location-dependent features for a shot taken from (x, y) with the given freeze-frame."""
    return {"x": float(x), "y": float(y), "distance": shot_distance(x, y),
            "angle": shot_angle(x, y), **freeze_frame_features(x, y, freeze_frame)}


# --- Tabular features and design matrix ----------------------------------------
def build_features(shots: pd.DataFrame) -> pd.DataFrame:
    """Add geometric and freeze-frame features to a normalised shots table."""
    derived = pd.DataFrame(
        [shot_features_from_location(x, y, ff)
         for x, y, ff in zip(shots["x"], shots["y"], shots["freeze_frame"])],
        index=shots.index,
    )
    out = shots.copy()
    for col in derived.columns:
        out[col] = derived[col]
    return out


def get_X(df: pd.DataFrame, version: str, features: list[str] | None = None) -> pd.DataFrame:
    """Numeric design matrix for a model version.

    Categorical features are one-hot encoded against the fixed ``CATEGORIES`` lists (unseen values
    give all-zero dummies), so every split and every subset produces identical columns.
    ``features`` overrides ``FEATURE_SETS[version]`` (used for the selected v2 feature list).
    """
    raw = FEATURE_SETS[version] if features is None else features
    cols: dict[str, pd.Series] = {}
    for feat in raw:
        if feat in CATEGORIES:
            values = df[feat].astype("object")
            for cat in CATEGORIES[feat]:
                cols[f"{feat}={cat}"] = (values == cat).astype("float64")
        else:
            cols[feat] = pd.to_numeric(df[feat], errors="coerce").astype("float64")
    return pd.DataFrame(cols, index=df.index)


def feature_groups(columns: list[str]) -> dict[str, str]:
    """Map each design-matrix column to its raw feature (one-hot dummies share a group)."""
    return {c: c.split("=", 1)[0] for c in columns}
