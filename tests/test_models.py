import numpy as np

from xgxai.evaluate import compute_metrics
from xgxai.models import fit_logistic_baseline, fit_xgb, fit_xgb_fixed, load_model, save_model, tune_xgb


def test_logistic_baseline_uses_only_distance_angle(synth):
    X, y, g = synth
    pipe = fit_logistic_baseline(X.assign(noise=np.random.rand(len(X))), y)
    p1 = pipe.predict_proba(X.assign(noise=0.0))[:, 1]
    p2 = pipe.predict_proba(X.assign(noise=5.0))[:, 1]
    assert p1.shape == (len(X),) and np.allclose(p1, p2)


def test_tune_and_fit_xgb_beats_constant(synth):
    X, y, g = synth
    params = tune_xgb(X, y, g, n_trials=3)
    assert params["n_estimators"] >= 1
    model = fit_xgb(X[:1500], y[:1500], X[1500:], y[1500:], params)
    p = model.predict_proba(X[1500:])[:, 1]
    base = np.full(500, y[:1500].mean())
    assert compute_metrics(y[1500:], p)["log_loss"] < compute_metrics(y[1500:], base)["log_loss"]


def test_fit_fixed_and_persistence(synth, tmp_path, monkeypatch):
    import xgxai.models as m
    X, y, _ = synth
    params = {"max_depth": 2, "learning_rate": 0.1, "n_estimators": 20}
    model = fit_xgb_fixed(X, y, params)
    monkeypatch.setattr(m, "MODELS_DIR", tmp_path)
    save_model(model, "tmp")
    assert np.allclose(load_model("tmp").predict_proba(X)[:, 1], model.predict_proba(X)[:, 1])
