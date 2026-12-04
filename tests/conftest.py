"""Shared test fixtures (synthetic data shaped like the real pipeline's)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _ff(loc, teammate=False, pos="Center Back"):
    return {"location": list(loc), "teammate": teammate, "position": {"name": pos}}


FRAME_0 = [_ff((115, 40)), _ff((112, 41)), _ff((109, 45)), _ff((114, 40), teammate=True),
           _ff((119, 40.5), pos="Goalkeeper")]


def _make_shots() -> pd.DataFrame:
    """Three shots in the normalised schema produced by ``data.extract_shots``."""
    return pd.DataFrame({
        "id": ["s0", "s1", "s2"],
        "match_id": [1, 1, 2],
        "minute": [10, 55, 80],
        "x": [108.0, 100.0, 90.0],
        "y": [40.0, 30.0, 45.0],
        "end_x": [120.0, 118.0, 120.0],
        "end_y": [39.0, 30.0, 47.0],
        "end_z": [1.0, 2.0, np.nan],
        "statsbomb_xg": [0.7, 0.05, 0.03],
        "body_part": ["Right Foot", "Head", "Left Foot"],
        "shot_type": ["Open Play", "Corner", "Free Kick"],
        "technique": ["Normal", "Normal", "Normal"],
        "play_pattern": ["Regular Play", "From Corner", "From Free Kick"],
        "under_pressure": [False, True, False],
        "first_time": [True, False, False],
        "one_on_one": [False, False, False],
        "open_goal": [False, False, False],
        "follows_dribble": [False, False, False],
        "aerial_won": [False, True, False],
        "saved_to_post": [False, False, False],
        "deflected": [False, False, True],
        "saved_off_target": [False, False, False],
        "freeze_frame": [FRAME_0, [_ff((110, 31)), _ff((100, 35), teammate=True)],
                         [_ff((100, 44)), _ff((118, 41), pos="Goalkeeper")]],
        "team": ["A", "B", "A"],
        "player": ["P1", "P2", "P3"],
        "is_goal": [1, 0, 0],
    })


@pytest.fixture
def make_shots():
    return _make_shots


def _raw_events() -> pd.DataFrame:
    """Five StatsBomb-style events: goal, headed miss, penalty, shot without freeze-frame, pass."""
    nan = np.nan
    return pd.DataFrame({
        "id": ["e0", "e1", "e2", "e3", "e4"],
        "match_id": [1] * 5,
        "type": ["Shot", "Shot", "Shot", "Shot", "Pass"],
        "minute": [10, 20, 30, 40, 50],
        "location": [[108.0, 40.0], [100.0, 30.0], [108.0, 40.0], [95.0, 40.0], [60.0, 40.0]],
        "under_pressure": [nan, True, nan, nan, nan],
        "play_pattern": ["Regular Play", "From Corner", "Regular Play", "Regular Play", "Regular Play"],
        "team": ["A", "B", "A", "A", "A"],
        "player": ["P1", "P2", "P1", "P3", "P1"],
        "shot_type": ["Open Play", "Corner", "Penalty", "Open Play", nan],
        "shot_outcome": ["Goal", "Saved", "Goal", "Off T", nan],
        "shot_body_part": ["Right Foot", "Head", "Right Foot", "Left Foot", nan],
        "shot_technique": ["Normal", "Normal", "Normal", "Volley", nan],
        "shot_end_location": [[120.0, 39.0, 1.0], [118.0, 30.0], [120.0, 41.0, 0.5],
                              [120.0, 50.0, 3.0], nan],
        "shot_statsbomb_xg": [0.7, 0.05, 0.78, 0.04, nan],
        "shot_first_time": [True, nan, nan, nan, nan],
        "shot_one_on_one": [nan, nan, nan, True, nan],
        "shot_aerial_won": [nan, True, nan, nan, nan],
        "shot_freeze_frame": [FRAME_0, [_ff((110, 31))], [_ff((110, 40))], nan, nan],
    })


def _competitions() -> pd.DataFrame:
    return pd.DataFrame({
        "competition_id": [11, 37],
        "season_id": [27, 90],
        "competition_name": ["La Liga", "FA Women's Super League"],
        "season_name": ["2015/2016", "2020/2021"],
        "competition_gender": ["male", "female"],
    })


@pytest.fixture
def raw_events():
    return _raw_events()


@pytest.fixture
def competitions_df():
    return _competitions()


def _synth(n: int = 2000, seed: int = 42):
    """(X, y, groups): goal probability decreases with distance; ``z`` is pure noise."""
    from xgxai.features import shot_angle

    rng = np.random.default_rng(seed)
    x = rng.uniform(80, 119, n)
    y = rng.uniform(15, 65, n)
    distance = np.hypot(120 - x, 40 - y)
    angle = np.array([shot_angle(a, b) for a, b in zip(x, y)])
    p = 1 / (1 + np.exp(-(1.5 - 0.15 * distance)))
    target = (rng.random(n) < p).astype(int)
    X = pd.DataFrame({"distance": distance, "angle": angle, "z": rng.normal(size=n)})
    groups = np.repeat(np.arange(20), n // 20)
    return X, pd.Series(target, name="is_goal"), groups


@pytest.fixture(scope="session")
def synth():
    return _synth()


_SMALL_XGB = {"max_depth": 3, "learning_rate": 0.1, "n_estimators": 50}


def _synthetic_raw_shots(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Raw shots (normalised schema + features) with goal probability decreasing in distance."""
    from xgxai.features import build_features

    rng = np.random.default_rng(seed)
    base = _make_shots().iloc[[0]]
    df = base.loc[base.index.repeat(n)].reset_index(drop=True)
    df["id"] = [f"r{i}" for i in range(n)]
    df["match_id"] = rng.integers(0, 50, n)
    df["x"] = rng.uniform(85, 119, n)
    df["y"] = rng.uniform(18, 62, n)
    df["minute"] = rng.integers(1, 95, n)
    df["body_part"] = rng.choice(["Right Foot", "Left Foot", "Head"], n)
    df["freeze_frame"] = [[] for _ in range(n)]
    df = build_features(df)
    logit = 1.0 - 0.15 * df["distance"] - 1.0 * (df["body_part"] == "Head")
    df["is_goal"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def _fit_small(X, y):
    from xgxai.models import fit_xgb_fixed
    return fit_xgb_fixed(X, y, _SMALL_XGB)


@pytest.fixture(scope="session")
def fitted():
    X, y, _ = _synth()
    rng = np.random.default_rng(1)
    parts = rng.choice(["Right Foot", "Head"], len(X))
    X = X.assign(**{"body_part=Right Foot": (parts == "Right Foot").astype(float),
                    "body_part=Head": (parts == "Head").astype(float)})
    return _fit_small(X, y), X


@pytest.fixture(scope="session")
def fitted_with_noise():
    X, y, _ = _synth()
    X = X.rename(columns={"z": "noise"})
    return _fit_small(X, y), X, y


@pytest.fixture(scope="session")
def raw_shots_synth():
    return _synthetic_raw_shots()


@pytest.fixture(scope="session")
def fitted_raw(raw_shots_synth):
    from xgxai.features import get_X
    df = raw_shots_synth
    return _fit_small(get_X(df, "v1"), df["is_goal"]), df.iloc[0]


@pytest.fixture(scope="session")
def fitted_raw_v2(raw_shots_synth):
    from xgxai.features import get_X
    df = raw_shots_synth
    return _fit_small(get_X(df, "v2"), df["is_goal"]), df.iloc[0]


@pytest.fixture(scope="session")
def synth_signal():
    X, y, _ = _synth()
    X = X.rename(columns={"z": "noise"})
    model = _fit_small(X[:1500], y[:1500])
    return model, dict(_SMALL_XGB), X[:1500], y[:1500], X[1500:]


@pytest.fixture(scope="session")
def synth_signal_split():
    X, y, _ = _synth()
    X = X.rename(columns={"z": "noise"})
    return dict(_SMALL_XGB), X[:1500], y[:1500], X[1500:], y[1500:]
