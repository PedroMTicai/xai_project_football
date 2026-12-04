import numpy as np
import pandas as pd

from xgxai.xai.sanity import (domain_checks, label_randomization_test, lime_stability,
                              local_agreement, method_agreement, roar, shap_bootstrap_stability)


def test_label_randomization_collapses_importance(synth_signal):
    model, params, Xtr, ytr, Xev = synth_signal
    r = label_randomization_test(model, params, Xtr, ytr, Xev)
    assert r.loc["distance", "importance_random"] < 0.5 * r.loc["distance", "importance_original"]
    assert "spearman" in r.attrs


def test_roar_removing_signal_hurts_more_than_random(synth_signal_split):
    params, Xtr, ytr, Xv, yv = synth_signal_split
    r = roar(params, Xtr, ytr, Xv, yv, ranking=["distance", "angle", "noise"], ks=(1,), n_random=3)
    assert set(r.columns) == {"k", "strategy", "rep", "val_log_loss"}
    top = r.query("strategy=='shap_top'").val_log_loss.mean()
    assert top >= r.query("strategy=='random'").val_log_loss.mean()


def test_method_agreement_identical_rankings():
    s = pd.Series({"a": 3, "b": 2, "c": 1})
    row = method_agreement({"m1": s, "m2": s}, k=2).iloc[0]
    assert row.spearman == 1 and row.topk_overlap == 1


def test_local_agreement_shape():
    a = pd.DataFrame(np.random.default_rng(0).random((4, 6)))
    r = local_agreement(a, a, k=3)
    assert len(r) == 4 and (r.spearman == 1).all() and (r.topk_overlap == 1).all()


def test_lime_stability_bounds(fitted):
    model, X = fitted
    r = lime_stability(model, X, X.iloc[0], seeds=range(3), num_samples_list=(300,), k=3)
    assert ((r.mean_jaccard >= 0) & (r.mean_jaccard <= 1)).all()
    assert r.num_samples.tolist() == [300]


def test_shap_bootstrap_stability_columns(synth_signal):
    _, params, Xtr, ytr, Xev = synth_signal
    r = shap_bootstrap_stability(params, Xtr, ytr, Xev, n_boot=3)
    assert {"boot_0", "boot_1", "boot_2", "mean", "std"} <= set(r.columns)
    assert r["mean"].idxmax() == "distance"


def test_domain_checks_on_synthetic_model(fitted_raw, raw_shots_synth):
    model, _ = fitted_raw
    d = domain_checks(model, raw_shots_synth, "v1")
    assert d["ale_distance_decreasing_frac"] > 0.6  # among non-flat ALE steps
    assert d["ale_distance_spearman"] < -0.8
    assert d["head_minus_foot_mean_xg"] < 0


def test_roar_includes_k0_baseline_under_same_protocol(synth_signal_split):
    params, Xtr, ytr, Xv, yv = synth_signal_split
    r = roar(params, Xtr, ytr, Xv, yv, ranking=["distance", "angle", "noise"], ks=(1,), n_random=1)
    base = r[r.k == 0]
    assert len(base) == 1 and base.strategy.iloc[0] == "none"
    assert base.val_log_loss.iloc[0] <= r[r.strategy == "shap_top"].val_log_loss.mean()
