"""Project-wide configuration: paths, data selection, pitch geometry and feature sets."""
from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "reports" / "figures"

# --- Reproducibility and evaluation protocol -------------------------------
SEED = 42
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train / val / test, grouped by match
CV_FOLDS = 5
OPTUNA_TRIALS = 60

# --- StatsBomb pitch geometry (120 x 80, attacking goal at x = 120) --------
GOAL_X = 120.0
POST_LEFT_Y = 36.0
POST_RIGHT_Y = 44.0
GOAL_CENTER = (120.0, 40.0)

# --- Data selection (men's football only) ----------------------------------
# competition_name -> list of season_name, or "all" for every available season.
COMPETITIONS: dict[str, list[str] | str] = {
    "La Liga": "all",
    "Premier League": ["2003/2004", "2015/2016"],
    "1. Bundesliga": ["2015/2016", "2023/2024"],
    "Serie A": ["2015/2016"],
    "Ligue 1": ["2015/2016", "2021/2022", "2022/2023"],
    "FIFA World Cup": ["2018", "2022"],
    "UEFA Euro": ["2020", "2024"],
    "Copa America": ["2024"],
    "African Cup of Nations": ["2023"],
    "Major League Soccer": ["2023"],
}

SHOT_TYPES = ["Open Play", "Free Kick", "Corner"]

# --- Features ----------------------------------------------------------------
CATEGORIES: dict[str, list[str]] = {
    "body_part": ["Right Foot", "Left Foot", "Head", "Other"],
    "shot_type": SHOT_TYPES,
    "technique": ["Normal", "Half Volley", "Volley", "Lob", "Backheel",
                  "Diving Header", "Overhead Kick"],
    "play_pattern": ["Regular Play", "From Corner", "From Free Kick", "From Throw In",
                     "Other", "From Counter", "From Goal Kick", "From Keeper",
                     "From Kick Off"],
}

NUMERIC_V1 = ["distance", "angle", "x", "y", "minute"]
BOOL_FEATURES = ["under_pressure", "first_time", "one_on_one", "open_goal",
                 "follows_dribble", "aerial_won"]

FREEZE_FEATURES = ["n_def_in_cone", "n_players_in_cone", "dist_nearest_def",
                   "n_def_within_2m", "n_def_within_5m", "gk_dist_to_goal_line",
                   "gk_dist_to_shot_line", "gk_in_cone", "gk_dist_to_shooter",
                   "gk_in_frame"]

# Information only available AFTER the shot is taken (deliberate leakage in v0).
LEAKY_FEATURES = ["end_x", "end_y", "end_z", "statsbomb_xg", "saved_to_post",
                  "deflected", "saved_off_target"]

_V1 = NUMERIC_V1 + list(CATEGORIES) + BOOL_FEATURES
FEATURE_SETS: dict[str, list[str]] = {
    "v0": _V1 + LEAKY_FEATURES,
    "v1": _V1,
    "v2": _V1 + FREEZE_FEATURES,
}
