from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from xgxai import config
from xgxai.config import SHOT_TYPES
from xgxai.data import download_shots, extract_shots, load_raw_shots, select_matches


def test_extract_shots_filters_and_target(raw_events):
    s = extract_shots(raw_events)
    assert len(s) == 2 and s["is_goal"].tolist() == [1, 0]
    assert s["shot_type"].isin(SHOT_TYPES).all()
    assert s["end_z"].isna().tolist() == [False, True]


def test_missing_or_nan_flags_become_false(raw_events):  # Review Focus 4
    ev = raw_events.drop(columns=["shot_one_on_one"])
    ev.loc[:, "under_pressure"] = np.nan
    s = extract_shots(ev)
    assert not s["one_on_one"].any() and not s["under_pressure"].any()
    assert s["first_time"].tolist() == [True, False]


def test_select_matches_filters_gender_and_seasons(competitions_df):
    calls = []

    def fetch(c, s):
        calls.append((c, s))
        return pd.DataFrame({"match_id": [7], "match_date": ["2016-01-01"]})

    with patch.dict(config.COMPETITIONS, {"La Liga": "all"}, clear=True):
        m = select_matches(competitions_df, fetch)
    assert calls == [(11, 27)]
    assert m.columns.tolist() == ["match_id", "competition", "season", "match_date"]


def test_select_matches_unknown_competition_raises(competitions_df):
    with patch.dict(config.COMPETITIONS, {"Fake League": ["1999"]}):
        with pytest.raises(ValueError, match="Fake League"):
            select_matches(competitions_df, lambda c, s: pd.DataFrame())


def test_download_skips_cached_and_leaves_no_partial_files(tmp_path, raw_events):  # Review Focus 5
    calls = []

    def fetch(m):
        calls.append(m)
        if m == 2:
            raise ConnectionError
        return raw_events

    assert download_shots([1, 2], tmp_path, fetch) == [1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1.parquet"]
    download_shots([1, 2], tmp_path, fetch)
    assert calls == [1, 2, 2]


def test_roundtrip_keeps_freeze_frame(tmp_path, raw_events):
    download_shots([1], tmp_path, lambda m: raw_events)
    s = extract_shots(load_raw_shots(tmp_path))
    assert isinstance(s["freeze_frame"].iloc[0], list)
    assert s["freeze_frame"].iloc[0][0]["location"] == [115, 40]
    assert len(s) == 2
