"""Baselines and the main XGBoost model (Optuna tuning with match-grouped CV)."""
from __future__ import annotations

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from xgxai.config import CV_FOLDS, MODELS_DIR, OPTUNA_TRIALS, SEED

_MAX_TREES = 3000
_EARLY_STOP = 100


def fit_logistic_baseline(X: pd.DataFrame, y) -> Pipeline:
    """Classic xG baseline: logistic regression on distance and angle only."""
    pipe = Pipeline([
        ("select", ColumnTransformer([("geo", StandardScaler(), ["distance", "angle"])])),
        ("lr", LogisticRegression()),
    ])
    return pipe.fit(X, y)


def _xgb(params: dict, seed: int, **extra) -> XGBClassifier:
    p = {k: v for k, v in params.items() if k != "n_estimators"}
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                         random_state=seed, n_jobs=-1, **p, **extra)


def tune_xgb(X: pd.DataFrame, y, groups, n_trials: int = OPTUNA_TRIALS, seed: int = SEED) -> dict:
    """Optuna TPE search minimising mean log-loss over GroupKFold folds of the training set."""
    y = np.asarray(y)
    folds = list(GroupKFold(n_splits=CV_FOLDS).split(X, y, groups))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20, log=True),
        }
        losses, iters = [], []
        for tr, va in folds:
            m = _xgb(params, seed, n_estimators=_MAX_TREES, early_stopping_rounds=_EARLY_STOP)
            m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], verbose=False)
            losses.append(log_loss(y[va], m.predict_proba(X.iloc[va])[:, 1], labels=[0, 1]))
            iters.append(m.best_iteration + 1)
        trial.set_user_attr("n_estimators", int(np.mean(iters)))
        return float(np.mean(losses))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    best["n_estimators"] = study.best_trial.user_attrs["n_estimators"]
    best["cv_log_loss"] = study.best_value
    return best


def _clean(params: dict) -> dict:
    return {k: v for k, v in params.items() if k != "cv_log_loss"}


def fit_xgb(X_train, y_train, X_val, y_val, params: dict, seed: int = SEED) -> XGBClassifier:
    """Fit with early stopping on the validation split (ignores params['n_estimators'])."""
    m = _xgb(_clean(params), seed, n_estimators=_MAX_TREES, early_stopping_rounds=_EARLY_STOP)
    return m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)


def fit_xgb_fixed(X, y, params: dict, seed: int = SEED) -> XGBClassifier:
    """Fit with a fixed number of trees (used for retraining in sanity checks)."""
    m = _xgb(_clean(params), seed, n_estimators=int(params["n_estimators"]))
    return m.fit(X, y)


def save_model(obj, name: str) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, MODELS_DIR / f"{name}.joblib")


def load_model(name: str):
    return joblib.load(MODELS_DIR / f"{name}.joblib")
