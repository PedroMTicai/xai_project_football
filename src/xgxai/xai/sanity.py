"""Sanity checks and evaluation of explanations.

- label randomization (Adebayo et al., 2018): explanations of a model trained on shuffled labels
  should collapse;
- remove-and-retrain, ROAR (Hooker et al., 2019): removing truly important features should hurt
  more than removing random ones;
- agreement between explanation methods (global and local);
- stability of LIME (sampling seed / budget) and of SHAP (bootstrap retraining);
- domain plausibility of the learned effects.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import log_loss

from xgxai.config import SEED
from xgxai.features import feature_groups, get_X
from xgxai.models import fit_xgb_fixed
from xgxai.xai.global_ import ale_1d, global_importance, shap_values
from xgxai.xai.local import lime_explain


def _shap_importance(model, X: pd.DataFrame) -> pd.Series:
    e = shap_values(model, X)
    return global_importance(pd.DataFrame(e.values, columns=X.columns))


def _spearman(a: pd.Series, b: pd.Series) -> float:
    common = a.index.intersection(b.index)
    return float(spearmanr(a[common], b[common]).statistic)


def _topk(s: pd.Series, k: int) -> set:
    return set(s.abs().sort_values(ascending=False).index[:k])


def label_randomization_test(model, params: dict, X_train: pd.DataFrame, y_train,
                             X_eval: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Mean |SHAP| per feature for the real model vs. a model trained on permuted labels."""
    rng = np.random.default_rng(seed)
    y_perm = rng.permutation(np.asarray(y_train))
    random_model = fit_xgb_fixed(X_train, y_perm, params, seed=seed)
    orig = _shap_importance(model, X_eval)
    rand = _shap_importance(random_model, X_eval)
    out = pd.DataFrame({"importance_original": orig, "importance_random": rand.reindex(orig.index)})
    out.attrs["spearman"] = _spearman(orig, rand)
    return out


def roar(params: dict, X_train: pd.DataFrame, y_train, X_val: pd.DataFrame, y_val,
         ranking: list[str], ks=(1, 2, 3, 5, 8), n_random: int = 5,
         seed: int = SEED) -> pd.DataFrame:
    """Validation log-loss after removing the top-k ranked features vs. k random features.

    Includes a ``k = 0`` baseline (strategy ``"none"``) retrained under the same fixed-tree
    protocol, so deltas are measured against it rather than against an early-stopped model.
    """
    rng = np.random.default_rng(seed)
    groups = feature_groups(list(X_train.columns))
    all_groups = list(dict.fromkeys(groups.values()))

    def score(drop: list[str]) -> float:
        keep = [c for c in X_train.columns if groups[c] not in drop]
        m = fit_xgb_fixed(X_train[keep], y_train, params, seed=seed)
        return float(log_loss(y_val, m.predict_proba(X_val[keep])[:, 1], labels=[0, 1]))

    rows = [{"k": 0, "strategy": "none", "rep": 0, "val_log_loss": score([])}]
    for k in ks:
        if k >= len(all_groups):
            continue
        rows.append({"k": k, "strategy": "shap_top", "rep": 0, "val_log_loss": score(ranking[:k])})
        for rep in range(n_random):
            drop = list(rng.choice(all_groups, size=k, replace=False))
            rows.append({"k": k, "strategy": "random", "rep": rep, "val_log_loss": score(drop)})
    return pd.DataFrame(rows)


def method_agreement(importances: dict[str, pd.Series], k: int = 5) -> pd.DataFrame:
    """Pairwise Spearman correlation and top-k overlap between global importance rankings."""
    rows = []
    for (na, a), (nb, b) in combinations(importances.items(), 2):
        common = a.index.intersection(b.index)
        a, b = a[common], b[common]
        rows.append({"method_a": na, "method_b": nb, "spearman": _spearman(a, b),
                     "topk_overlap": len(_topk(a, k) & _topk(b, k)) / k})
    return pd.DataFrame(rows)


def local_agreement(a: pd.DataFrame, b: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Per-instance agreement between two (grouped) local attribution tables."""
    rows = []
    for idx in a.index:
        ra, rb = a.loc[idx].abs(), b.loc[idx].abs()
        rows.append({"index": idx, "spearman": float(spearmanr(ra, rb).statistic),
                     "topk_overlap": len(_topk(ra, k) & _topk(rb, k)) / k})
    return pd.DataFrame(rows).set_index("index")


def lime_stability(model, X_train: pd.DataFrame, x_row: pd.Series, seeds=range(10),
                   num_samples_list=(1000, 5000), k: int = 5) -> pd.DataFrame:
    """Mean pairwise Jaccard similarity of LIME's top-k features across random seeds."""
    rows = []
    for ns in num_samples_list:
        tops = [_topk(lime_explain(model, X_train, x_row, num_samples=ns, seed=s), k) for s in seeds]
        jac = [len(t1 & t2) / len(t1 | t2) for t1, t2 in combinations(tops, 2)]
        rows.append({"num_samples": ns, "mean_jaccard": float(np.mean(jac))})
    return pd.DataFrame(rows)


def shap_bootstrap_stability(params: dict, X_train: pd.DataFrame, y_train, X_eval: pd.DataFrame,
                             n_boot: int = 10, seed: int = SEED) -> pd.DataFrame:
    """Global SHAP importance of models retrained on bootstrap resamples of the training set."""
    rng = np.random.default_rng(seed)
    y_train = np.asarray(y_train)
    cols = {}
    for b in range(n_boot):
        idx = rng.integers(0, len(X_train), len(X_train))
        m = fit_xgb_fixed(X_train.iloc[idx], y_train[idx], params, seed=seed + b)
        cols[f"boot_{b}"] = _shap_importance(m, X_eval)
    out = pd.DataFrame(cols)
    boots = list(cols)
    out["mean"] = out[boots].mean(axis=1)
    out["std"] = out[boots].std(axis=1)
    return out.sort_values("mean", ascending=False)


def domain_checks(model, df_raw: pd.DataFrame, version: str,
                  features: list[str] | None = None) -> dict:
    """Does the model agree with football knowledge? (xG falls with distance; headers worth less)."""
    X = get_X(df_raw, version, features)
    predict = lambda d: model.predict_proba(d)[:, 1]  # noqa: E731
    ale = ale_1d(predict, X, "distance")
    steps = np.diff(ale["ale"].to_numpy())
    moving = steps[np.abs(steps) > 1e-9]  # tree models produce flat steps; ignore them
    decreasing = float(np.mean(moving < 0)) if len(moving) else float("nan")
    rho = float(spearmanr(ale["edge"], ale["ale"]).statistic)

    foot = df_raw[df_raw["body_part"].isin(["Right Foot", "Left Foot"])]
    head = foot.assign(body_part="Head")
    diff = predict(get_X(head, version, features)) - predict(get_X(foot, version, features))
    return {"ale_distance_decreasing_frac": decreasing,
            "ale_distance_spearman": rho,
            "head_minus_foot_mean_xg": float(np.mean(diff))}
