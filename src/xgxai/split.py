"""Train/validation/test assignment grouped by match (no match is shared between splits)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from xgxai.config import SEED, SPLIT_FRACTIONS


def assign_splits(match_ids: pd.Series, seed: int = SEED,
                  fractions: tuple[float, float, float] = SPLIT_FRACTIONS) -> pd.Series:
    """Label each row 'train' / 'val' / 'test' by shuffling unique matches and cutting by fraction."""
    unique = np.sort(match_ids.unique())
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_train = int(round(fractions[0] * len(unique)))
    n_val = int(round(fractions[1] * len(unique)))
    label = {m: "train" for m in shuffled[:n_train]}
    label.update({m: "val" for m in shuffled[n_train:n_train + n_val]})
    label.update({m: "test" for m in shuffled[n_train + n_val:]})
    return match_ids.map(label).rename("split")
