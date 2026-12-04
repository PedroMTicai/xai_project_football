"""Probabilistic metrics, calibration and residual diagnostics for xG models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

_CLIP = 1e-6


def compute_metrics(y, p) -> dict:
    """Log-loss, Brier, ROC-AUC and totals (goals vs. summed xG)."""
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), _CLIP, 1 - _CLIP)
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "n": int(len(y)),
        "goals": int(y.sum()),
        "sum_xg": float(p.sum()),
    }


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Reliability table with quantile bins of the predicted probability."""
    df = pd.DataFrame({"y": np.asarray(y).astype(int), "p": np.asarray(p, dtype=float)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    t = df.groupby("bin").agg(mean_pred=("p", "mean"), frac_goals=("y", "mean"), count=("y", "size"))
    return t.reset_index(drop=True)


def residual_by_bin(y, p, values, bins) -> pd.DataFrame:
    """Observed minus predicted goal rate within bins of another variable (positive = model under-predicts)."""
    df = pd.DataFrame({"y": np.asarray(y).astype(int), "p": np.asarray(p, dtype=float),
                       "bin": pd.cut(np.asarray(values, dtype=float), bins=bins)})
    t = df.groupby("bin", observed=True).agg(n=("y", "size"), mean_pred=("p", "mean"),
                                             frac_goals=("y", "mean"))
    t["residual"] = t["frac_goals"] - t["mean_pred"]
    return t.reset_index().assign(bin=lambda d: d["bin"].astype(str))
