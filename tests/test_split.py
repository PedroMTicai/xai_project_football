import numpy as np
import pandas as pd

from xgxai.split import assign_splits


def test_no_match_in_two_splits():
    ids = pd.Series(np.repeat(np.arange(200), 25))
    s = assign_splits(ids)
    assert pd.crosstab(ids, s).gt(0).sum(axis=1).max() == 1


def test_split_fractions_by_match():
    ids = pd.Series(np.repeat(np.arange(1000), 3))
    frac = assign_splits(ids).groupby(ids).first().value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.01 and abs(frac["test"] - 0.15) < 0.01


def test_split_is_deterministic():
    ids = pd.Series(np.arange(100))
    assert assign_splits(ids).equals(assign_splits(ids))
