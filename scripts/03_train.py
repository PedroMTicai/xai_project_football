"""Step 3 - train baselines and the xG models v0 (leaky) -> v1 (clean) -> v2 (freeze-frame).

- Hyper-parameters: Optuna + GroupKFold (by match) inside the training split only.
- Early stopping and model/feature selection: validation split.
- Test split: only reported, never used for any decision.
- v2 feature selection: drop-one ablation of each freeze-frame feature on validation; a feature
  is removed if dropping it improves validation log-loss by more than ``ABLATION_TOL``.

Usage: python scripts/03_train.py [--trials N]
"""
import argparse
import json

import numpy as np
import pandas as pd

from xgxai.config import DATA_PROCESSED, FEATURE_SETS, FREEZE_FEATURES, OPTUNA_TRIALS, RESULTS_DIR
from xgxai.data import load_processed
from xgxai.evaluate import calibration_table, compute_metrics
from xgxai.features import get_X
from xgxai.models import fit_logistic_baseline, fit_xgb, save_model, tune_xgb

ABLATION_TOL = 0.0005
OVERFIT_WARN = 0.03
SPLITS = ("train", "val", "test")


def tune_and_fit(df: pd.DataFrame, version: str, trials: int, features=None):
    tr, va = df[df.split == "train"], df[df.split == "val"]
    Xtr, Xva = get_X(tr, version, features), get_X(va, version, features)
    params = tune_xgb(Xtr, tr.is_goal, tr.match_id, n_trials=trials)
    model = fit_xgb(Xtr, tr.is_goal, Xva, va.is_goal, params)
    print(f"[{version}] cv_log_loss={params['cv_log_loss']:.4f} trees={model.best_iteration + 1}")
    return model, params


def val_loss(model, df, version, features=None) -> float:
    va = df[df.split == "val"]
    return compute_metrics(va.is_goal, model.predict_proba(get_X(va, version, features))[:, 1])["log_loss"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=OPTUNA_TRIALS)
    trials = parser.parse_args().trials

    df = load_processed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preds = pd.DataFrame({"id": df.id, "split": df.split, "is_goal": df.is_goal,
                          "statsbomb_xg": df.statsbomb_xg})
    train = df[df.split == "train"]

    # Baselines
    preds["xg_constant"] = train.is_goal.mean()
    logreg = fit_logistic_baseline(get_X(train, "v1"), train.is_goal)
    save_model(logreg, "logreg")
    preds["xg_logreg"] = logreg.predict_proba(get_X(df, "v1"))[:, 1]

    # v0 (leaky) and v1 (clean)
    for v in ("v0", "v1"):
        model, params = tune_and_fit(df, v, trials)
        save_model(model, f"xgb_{v}")
        (RESULTS_DIR / f"params_{v}.json").write_text(json.dumps(params, indent=2))
        preds[f"xg_{v}"] = model.predict_proba(get_X(df, v))[:, 1]

    # v2: tune with all freeze-frame features, then drop-one ablation on validation
    full_feats = FEATURE_SETS["v2"]
    v2_full, params_v2 = tune_and_fit(df, "v2", trials)
    (RESULTS_DIR / "params_v2.json").write_text(json.dumps(params_v2, indent=2))
    base_loss = val_loss(v2_full, df, "v2")
    rows = [{"dropped_feature": "(none)", "val_log_loss": base_loss, "delta_vs_full": 0.0}]
    va = df[df.split == "val"]
    for f in FREEZE_FEATURES:
        feats = [c for c in full_feats if c != f]
        m = fit_xgb(get_X(train, "v2", feats), train.is_goal, get_X(va, "v2", feats), va.is_goal,
                    params_v2)
        loss = val_loss(m, df, "v2", feats)
        rows.append({"dropped_feature": f, "val_log_loss": loss, "delta_vs_full": loss - base_loss})
    ablation = pd.DataFrame(rows)
    ablation.to_csv(RESULTS_DIR / "v2_ablation.csv", index=False)
    print(ablation.round(5).to_string(index=False))
    to_drop = ablation.loc[ablation.delta_vs_full < -ABLATION_TOL, "dropped_feature"].tolist()
    v2_feats = [c for c in full_feats if c not in to_drop]
    (RESULTS_DIR / "v2_features.json").write_text(json.dumps(v2_feats, indent=2))
    print("v2 drops:", to_drop or "nothing")
    v2 = v2_full if not to_drop else fit_xgb(get_X(train, "v2", v2_feats), train.is_goal,
                                             get_X(va, "v2", v2_feats), va.is_goal, params_v2)
    save_model(v2, "xgb_v2")
    preds["xg_v2"] = v2.predict_proba(get_X(df, "v2", v2_feats))[:, 1]

    # Metrics, overfitting gap, calibration
    models = {"constant": "xg_constant", "logreg": "xg_logreg", "statsbomb_xg": "statsbomb_xg",
              "xgb_v0": "xg_v0", "xgb_v1": "xg_v1", "xgb_v2": "xg_v2"}
    rows = []
    for name, col in models.items():
        for s in SPLITS:
            part = preds[preds.split == s]
            rows.append({"model": name, "split": s, **compute_metrics(part.is_goal, part[col])})
    metrics = pd.DataFrame(rows)
    ll = metrics.pivot(index="model", columns="split", values="log_loss")
    metrics["overfit_gap"] = metrics.model.map(ll["val"] - ll["train"])
    metrics.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    print(metrics.round(4).to_string(index=False))
    for name, gap in (ll["val"] - ll["train"]).items():
        if gap > OVERFIT_WARN:
            print(f"WARNING: {name} overfit gap {gap:.4f} > {OVERFIT_WARN}")

    test = preds[preds.split == "test"]
    for name, col in models.items():
        if name != "constant":
            calibration_table(test.is_goal, test[col]).to_csv(
                RESULTS_DIR / f"calibration_{name}.csv", index=False)
    preds.drop(columns="xg_constant").to_parquet(DATA_PROCESSED / "predictions.parquet", index=False)


if __name__ == "__main__":
    np.random.seed(0)
    main()
