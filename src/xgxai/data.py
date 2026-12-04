"""StatsBomb Open Data: match selection, cached shot download and shot normalisation."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from xgxai import config
from xgxai.config import DATA_PROCESSED, SHOT_TYPES

log = logging.getLogger(__name__)

_JSON_PREFIX = "json__"

# StatsBomb flag columns -> normalised names (missing column or NaN means False).
_FLAG_COLUMNS = {
    "under_pressure": "under_pressure",
    "shot_first_time": "first_time",
    "shot_one_on_one": "one_on_one",
    "shot_open_goal": "open_goal",
    "shot_follows_dribble": "follows_dribble",
    "shot_aerial_won": "aerial_won",
    "shot_saved_to_post": "saved_to_post",
    "shot_deflected": "deflected",
    "shot_saved_off_target": "saved_off_target",
}


# --- Match selection -------------------------------------------------------------
def select_matches(competitions: pd.DataFrame,
                   fetch_matches: Callable[[int, int], pd.DataFrame]) -> pd.DataFrame:
    """Matches of the men's competitions/seasons listed in ``config.COMPETITIONS``."""
    comps = competitions[competitions["competition_gender"] == "male"]
    wanted, missing = [], []
    for name, seasons in config.COMPETITIONS.items():
        rows = comps[comps["competition_name"] == name]
        if seasons == "all":
            if rows.empty:
                missing.append((name, "all"))
            wanted.append(rows)
            continue
        for season in seasons:
            match = rows[rows["season_name"] == season]
            if match.empty:
                missing.append((name, season))
            wanted.append(match)
    if missing:
        raise ValueError(f"Competitions/seasons not found in StatsBomb Open Data: {missing}")

    frames = []
    for _, r in pd.concat(wanted).iterrows():
        m = fetch_matches(int(r["competition_id"]), int(r["season_id"]))
        if m.empty:
            continue
        frames.append(pd.DataFrame({
            "match_id": m["match_id"].astype(int),
            "competition": r["competition_name"],
            "season": r["season_name"],
            "match_date": m["match_date"].astype(str),
        }))
    if not frames:
        return pd.DataFrame(columns=["match_id", "competition", "season", "match_date"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("match_id")


# --- Download cache ------------------------------------------------------------------
def _is_nested(v) -> bool:
    return isinstance(v, (list, dict, tuple, np.ndarray))


def _to_jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def _encode_nested(df: pd.DataFrame) -> pd.DataFrame:
    """JSON-encode object columns holding lists/dicts so they survive a parquet round-trip."""
    out = df.copy()
    for col in df.columns:
        if df[col].dtype == object and df[col].map(_is_nested).any():
            out[_JSON_PREFIX + col] = df[col].map(lambda v: json.dumps(_to_jsonable(v)))
            out = out.drop(columns=col)
        elif df[col].dtype == object:
            # Mixed scalar columns (e.g. True/NaN flags) -> pandas nullable types parquet can store.
            out[col] = df[col].infer_objects()
    return out


def _decode_nested(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in [c for c in df.columns if c.startswith(_JSON_PREFIX)]:
        out[col[len(_JSON_PREFIX):]] = df[col].map(lambda s: None if s is None else json.loads(s))
        out = out.drop(columns=col)
    return out


def download_shots(match_ids: Iterable[int], out_dir: Path,
                   fetch_events: Callable[[int], pd.DataFrame]) -> list[int]:
    """Download and cache the shot events of each match as ``out_dir/<match_id>.parquet``.

    Cached matches are skipped; files are written to a temporary name and renamed, so an
    interrupted run never leaves a partial file that looks valid. Failures are logged, not raised.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for match_id in match_ids:
        target = out_dir / f"{match_id}.parquet"
        if target.exists():
            continue
        tmp = out_dir / f"{match_id}.parquet.tmp"
        try:
            events = fetch_events(match_id)
            shots = events[events["type"] == "Shot"].reset_index(drop=True)
            shots = shots.assign(match_id=match_id)
            _encode_nested(shots).to_parquet(tmp, index=False)
            tmp.replace(target)
            downloaded.append(match_id)
        except Exception as exc:  # network errors, malformed matches: keep going
            log.warning("match %s failed: %r", match_id, exc)
            tmp.unlink(missing_ok=True)
    return downloaded


def load_raw_shots(raw_dir: Path) -> pd.DataFrame:
    """Concatenate all cached per-match shot files and decode nested columns."""
    files = sorted(Path(raw_dir).glob("*.parquet"))
    frames = [_decode_nested(pd.read_parquet(f)) for f in files]
    return pd.concat(frames, ignore_index=True)


# --- Normalisation ---------------------------------------------------------------------
def _xyz(loc) -> tuple[float, float, float]:
    if not isinstance(loc, (list, tuple, np.ndarray)) or len(loc) < 2:
        return (np.nan, np.nan, np.nan)
    z = float(loc[2]) if len(loc) > 2 and loc[2] is not None else np.nan
    return (float(loc[0]), float(loc[1]), z)


def _flag(events: pd.DataFrame, col: str) -> pd.Series:
    if col not in events:
        return pd.Series(False, index=events.index)
    return events[col].map(lambda v: v is True or v == 1.0 or v == "True").astype(bool)


def extract_shots(events: pd.DataFrame) -> pd.DataFrame:
    """Normalised shots table (one row per non-penalty shot that has a freeze-frame)."""
    ev = events[events["type"] == "Shot"]
    ev = ev[ev["shot_type"].isin(SHOT_TYPES)]
    has_ff = ev["shot_freeze_frame"].map(lambda f: isinstance(f, list) and len(f) > 0)
    ev = ev[has_ff].reset_index(drop=True)

    start = ev["location"].map(_xyz)
    end = ev["shot_end_location"].map(_xyz)
    out = pd.DataFrame({
        "id": ev["id"],
        "match_id": ev["match_id"].astype(int),
        "minute": ev["minute"].astype(int),
        "x": start.map(lambda t: t[0]),
        "y": start.map(lambda t: t[1]),
        "end_x": end.map(lambda t: t[0]),
        "end_y": end.map(lambda t: t[1]),
        "end_z": end.map(lambda t: t[2]),
        "statsbomb_xg": ev["shot_statsbomb_xg"].astype(float),
        "body_part": ev["shot_body_part"],
        "shot_type": ev["shot_type"],
        "technique": ev["shot_technique"],
        "play_pattern": ev["play_pattern"],
    })
    for src, dst in _FLAG_COLUMNS.items():
        out[dst] = _flag(ev, src).to_numpy()
    out["freeze_frame"] = ev["shot_freeze_frame"]
    out["team"] = ev["team"]
    out["player"] = ev["player"]
    out["is_goal"] = (ev["shot_outcome"] == "Goal").astype(int)
    return out


# --- Processed dataset -------------------------------------------------------------------
def save_processed(df: pd.DataFrame, path: Path = DATA_PROCESSED / "shots.parquet") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["freeze_frame"] = out["freeze_frame"].map(json.dumps)
    out.to_parquet(path, index=False)


def load_processed(path: Path = DATA_PROCESSED / "shots.parquet") -> pd.DataFrame:
    """Processed shots table with decoded freeze-frames and the ``split`` column."""
    df = pd.read_parquet(path)
    df["freeze_frame"] = df["freeze_frame"].map(json.loads)
    return df
