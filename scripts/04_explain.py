"""Step 4 - explanations, sanity checks, figures and result tables.

Writes PNGs to reports/figures/ and CSV/JSON to results/. Each section can be re-run alone:
    python scripts/04_explain.py                      # everything
    python scripts/04_explain.py --sections local roar
Sections: calibration, shap, global, maps, residuals, local, labelrand, roar, agreement,
          stability, domain
"""
import argparse
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from xgxai.config import (CATEGORIES, DATA_PROCESSED, FEATURE_SETS, FREEZE_FEATURES,
                          RESULTS_DIR, SEED)
from xgxai.data import load_processed
from xgxai.evaluate import residual_by_bin
from xgxai.features import get_X
from xgxai.models import load_model
from xgxai.plots import (plot_bar_importance, plot_calibration, plot_pitch_heatmap,
                         plot_shot_freeze_frame, save_fig)
from xgxai.xai.global_ import (ale_1d, global_importance, group_attributions,
                               grouped_permutation_importance, pdp_1d, shap_values, xg_grid)
from xgxai.xai.local import (counterfactual_map, dice_constrained, dice_counterfactuals,
                             geometric_consistency,
                             lime_explain, nearest_counterfactual)
from xgxai.xai.sanity import (domain_checks, label_randomization_test, lime_stability,
                              local_agreement, method_agreement, roar, shap_bootstrap_stability)

warnings.filterwarnings("ignore")

SHAP_SAMPLE = 5000
LIME_GLOBAL_N = 200
TARGET_XG = 0.30
BODY_PARTS = ("Right Foot", "Left Foot", "Head")
XS = np.arange(60, 120.5, 1.0)
YS = np.arange(0, 80.5, 1.0)
SECTIONS = ["calibration", "shap", "global", "maps", "residuals", "local", "labelrand", "roar",
            "agreement", "stability", "domain"]


class Ctx:
    """Loaded data, models and feature lists shared by all sections."""

    def __init__(self):
        self.df = load_processed().set_index("id", drop=False)
        preds = pd.read_parquet(DATA_PROCESSED / "predictions.parquet").set_index("id")
        self.df["xg_v2"] = preds["xg_v2"]
        self.models = {v: load_model(f"xgb_{v}") for v in ("v0", "v1", "v2")}
        self.feats = {"v0": FEATURE_SETS["v0"], "v1": FEATURE_SETS["v1"],
                      "v2": json.loads((RESULTS_DIR / "v2_features.json").read_text())}
        self.params_v2 = json.loads((RESULTS_DIR / "params_v2.json").read_text())
        self.train = self.df[self.df.split == "train"]
        self.val = self.df[self.df.split == "val"]
        self.test = self.df[self.df.split == "test"]
        self.val_sample = self.val.sample(min(SHAP_SAMPLE, len(self.val)), random_state=SEED)

    def X(self, part: pd.DataFrame, v: str) -> pd.DataFrame:
        return get_X(part, v, self.feats[v])

    def predict(self, v: str):
        model = self.models[v]
        return lambda d: model.predict_proba(d)[:, 1]


def _attr_df(e: shap.Explanation, index) -> pd.DataFrame:
    return pd.DataFrame(e.values, columns=e.feature_names, index=index)


# --- Sections ---------------------------------------------------------------------------
def calibration(c: Ctx):
    names = ["logreg", "statsbomb_xg", "xgb_v1", "xgb_v2"]
    save_fig(plot_calibration({n: pd.read_csv(RESULTS_DIR / f"calibration_{n}.csv") for n in names}),
             "calibration_test")


def shap_section(c: Ctx):
    for v in ("v0", "v1", "v2"):
        X = c.X(c.val_sample, v)
        e = shap_values(c.models[v], X)
        imp = global_importance(_attr_df(e, X.index))
        imp.to_csv(RESULTS_DIR / f"shap_importance_{v}.csv", header=["mean_abs_shap"])
        save_fig(plot_bar_importance(imp, f"Global SHAP importance - {v}"), f"shap_bar_{v}")
        shap.plots.beeswarm(e, max_display=15, show=False)
        plt.title(f"SHAP beeswarm - {v}")
        save_fig(plt.gcf(), f"shap_beeswarm_{v}")
        if v == "v2":
            shap.plots.scatter(e[:, "distance"], color=e[:, "angle"], show=False)
            plt.title("SHAP dependence: distance (colour = angle) - v2")
            save_fig(plt.gcf(), "shap_dependence_distance_v2")


def global_section(c: Ctx):
    X = c.X(c.val, "v2")
    perm = grouped_permutation_importance(c.models["v2"], X, c.val.is_goal, n_repeats=10)
    perm.to_csv(RESULTS_DIR / "perm_importance_v2.csv")
    save_fig(plot_bar_importance(perm["mean"], "Grouped permutation importance - v2",
                                 xlabel="increase in log-loss", err=perm["std"]),
             "perm_importance_v2")

    Xs = c.X(c.val_sample.iloc[:2000], "v2")
    ale = ale_1d(c.predict("v2"), Xs, "distance")
    pdp = pdp_1d(c.predict("v2"), Xs, "distance", ale["edge"].to_numpy())
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ale["edge"], ale["ale"], marker="o", ms=3, label="ALE (centred)")
    ax.plot(pdp["value"], pdp["mean_pred"] - pdp["mean_pred"].mean(), marker="s", ms=3,
            label="PDP (centred)")
    ax.set(xlabel="distance to goal centre (yards)", ylabel="effect on xG",
           title="Distance effect - ALE vs PDP (v2)")
    ax.legend(frameon=False)
    save_fig(fig, "ale_vs_pdp_distance_v2")

    freeze = [f for f in FREEZE_FEATURES if f in c.feats["v2"]]
    ncol = 4
    fig, axes = plt.subplots(int(np.ceil(len(freeze) / ncol)), ncol, figsize=(14, 3 * np.ceil(len(freeze) / ncol)))
    for ax, f in zip(axes.ravel(), freeze):
        a = ale_1d(c.predict("v2"), Xs, f)
        ax.plot(a["edge"], a["ale"], marker="o", ms=3)
        ax.set(title=f, ylabel="ALE on xG")
    for ax in axes.ravel()[len(freeze):]:
        ax.axis("off")
    fig.tight_layout()
    save_fig(fig, "ale_freeze_v2")


def typical_shot(c: Ctx) -> pd.Series:
    """Reference shot: mode of categorical/boolean features and median of numeric ones (train)."""
    t = c.train
    ref = t.iloc[0].copy()
    for col in list(CATEGORIES) + ["under_pressure", "first_time", "one_on_one", "open_goal",
                                   "follows_dribble", "aerial_won"]:
        ref[col] = t[col].mode().iloc[0]
    for col in ["minute", *FREEZE_FEATURES]:
        ref[col] = t[col].median()
    return ref


def maps(c: Ctx):
    ref = typical_shot(c)
    grids = {v: xg_grid(c.models[v], ref, v, XS, YS, c.feats[v]) for v in ("v1", "v2")}
    vmax = max(float(g.max()) for g in grids.values())
    for v, g in grids.items():
        save_fig(plot_pitch_heatmap(g, XS, YS, f"xG map, typical open-play right-foot shot ({v})",
                                    vmax=vmax), f"xg_map_{v}")


def residuals(c: Ctx):
    p1 = c.X(c.val, "v1").pipe(c.models["v1"].predict_proba)[:, 1]
    q = c.train.gk_dist_to_shot_line.quantile([0, .25, .5, .75, 1]).to_numpy().copy()
    q[0], q[-1] = -np.inf, np.inf
    specs = {"n_def_in_cone": [-0.5, 0.5, 1.5, 2.5, np.inf], "gk_dist_to_shot_line": q}
    out = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, (col, bins) in zip(axes, specs.items()):
        r = residual_by_bin(c.val.is_goal, p1, c.val[col], bins).assign(feature=col)
        out.append(r)
        ax.bar(r["bin"], r["residual"], color=np.where(r["residual"] > 0, "#2ca02c", "#d62728"))
        ax.axhline(0, c="gray", lw=0.8)
        ax.set(title=f"v1 residual by {col}", ylabel="observed - predicted goal rate")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    save_fig(fig, "residuals_v1_freeze")
    pd.concat(out).to_csv(RESULTS_DIR / "residuals_v1.csv", index=False)


def select_shots(c: Ctx) -> pd.DataFrame:
    t = c.test
    goals = t[t.is_goal == 1].nsmallest(2, "xg_v2").assign(reason="goal with lowest xG (test)")
    misses = t[t.is_goal == 0].nlargest(2, "xg_v2").assign(reason="miss with highest xG (test)")
    messi = c.df[(c.df.is_goal == 1) & c.df.player.str.contains("Messi", na=False)]
    messi = messi.nsmallest(1, "xg_v2").assign(reason="Messi's lowest-xG goal")
    sel = pd.concat([goals, misses, messi])
    sel["in_sample"] = sel.split != "test"
    cols = ["id", "split", "in_sample", "reason", "player", "team", "competition", "season",
            "minute", "x", "y", "body_part", "shot_type", "is_goal", "xg_v2", "statsbomb_xg"]
    sel[cols].to_csv(RESULTS_DIR / "selected_shots.csv", index=False)
    return sel


def local(c: Ctx):
    sel = select_shots(c)
    model, v = c.models["v2"], "v2"
    Xtr = c.X(c.train, v)
    Xtr_lime = Xtr.sample(5000, random_state=SEED)
    dice_rows = []
    for sid, row in sel.iterrows():
        Xrow = c.X(sel.loc[[sid]], v)
        e = shap_values(model, Xrow)[0]
        shap.plots.waterfall(e, max_display=12, show=False)
        plt.title(f"{row.player} - {row.reason}\nxG v2 = {row.xg_v2:.3f}, goal = {row.is_goal}")
        save_fig(plt.gcf(), f"local_{sid}_waterfall")

        w = lime_explain(model, Xtr_lime, Xrow.iloc[0])
        top = w.reindex(w.abs().sort_values(ascending=False).index[:12])[::-1]
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(top.index, top.values, color=np.where(top.values > 0, "#2ca02c", "#d62728"))
        ax.set(title=f"LIME - {row.player}", xlabel="local weight on P(goal)")
        save_fig(fig, f"local_{sid}_lime")

        cmap_all = counterfactual_map(model, row, v, XS[XS >= 85], YS[(YS >= 10) & (YS <= 70)],
                                      body_parts=BODY_PARTS, features=c.feats[v])
        own_bp = row.body_part if row.body_part in BODY_PARTS else "Right Foot"
        cmap = cmap_all[cmap_all.body_part == own_bp]
        # Counterfactuals answer 'where would this chance reach xG >= TARGET_XG?'; for shots
        # already above the target the question is vacuous, so they are skipped.
        below = row.xg_v2 < TARGET_XG
        best = nearest_counterfactual(cmap, row.x, row.y, TARGET_XG) if below else None
        gx, gy = np.sort(cmap.x.unique()), np.sort(cmap.y.unique())
        grid = cmap.pivot(index="y", columns="x", values="xg").loc[gy, gx].to_numpy()
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        plot_shot_freeze_frame(row, ax=ax[0], title=f"{row.player}: freeze-frame")
        plot_pitch_heatmap(grid, gx, gy, f"Counterfactual xG map ({own_bp})", ax=ax[1])
        ax[1].scatter(row.y, row.x, marker="*", s=200, c="gold", edgecolors="black", zorder=5)
        if best is not None:
            ax[1].scatter(best.y, best.x, marker="X", s=120, c="red", zorder=5)
        save_fig(fig, f"local_{sid}_cfmap")

        # DiCE, two variants: (geo) only the shot's own geometry may change -- location-dependent
        # freeze-frame features stay frozen; (geo+freeze) those may change too, independently.
        record = {"id": sid, "player": row.player, "xg_v2": row.xg_v2,
                  "nearest_cf_x": None if best is None else best.x,
                  "nearest_cf_y": None if best is None else best.y,
                  "nearest_cf_xg": None if best is None else best.xg,
                  "nearest_cf_move_yards": None if best is None else
                  float(np.hypot(best.x - row.x, best.y - row.y))}
        for bp in BODY_PARTS:
            b = nearest_counterfactual(cmap_all[cmap_all.body_part == bp], row.x, row.y,
                                       TARGET_XG) if below else None
            record[f"nearest_cf_move_yards_{bp}"] = (
                None if b is None else float(np.hypot(b.x - row.x, b.y - row.y)))
        if below:  # DiCE over actionable inputs, geometry + freeze-frame recomputed (coherent)
            cc = dice_constrained(model, c.train, row, v, features=c.feats[v], total_cfs=5,
                                  target_xg=TARGET_XG)
            record["dice_constrained_n_cfs"] = len(cc)
            record["dice_constrained_consistent"] = len(cc)  # coherent by construction
            if len(cc):
                cc = cc.assign(move_yards=np.hypot(cc.x - row.x, cc.y - row.y))
                record["dice_constrained_min_move_yards"] = float(cc.move_yards.min())
                cc.assign(id=sid, variant="constrained").to_csv(
                    RESULTS_DIR / f"dice_constrained_{sid}.csv", index=False)
        for variant, vary in (DICE_VARIANTS(c).items() if below else ()):
            cfs = dice_counterfactuals(model, Xtr_lime, c.train.loc[Xtr_lime.index, "is_goal"],
                                       Xrow.iloc[0], total_cfs=5, features_to_vary=vary,
                                       target_xg=TARGET_XG)
            consistent = geometric_consistency(cfs) if len(cfs) else pd.Series(dtype=bool)
            record[f"dice_{variant}_n_cfs"] = len(cfs)
            record[f"dice_{variant}_consistent"] = int(consistent.sum())
            if len(cfs):
                cfs.assign(id=sid, variant=variant, geometrically_consistent=consistent.values).to_csv(
                    RESULTS_DIR / f"dice_{variant}_{sid}.csv", index=False)
        dice_rows.append(record)
    pd.DataFrame(dice_rows).to_csv(RESULTS_DIR / "dice_consistency.csv", index=False)


def DICE_VARIANTS(c: Ctx) -> dict[str, list[str]]:
    geo = ["x", "y", "distance", "angle", "first_time"]
    freeze = [f for f in FREEZE_FEATURES if f in c.feats["v2"] and f != "gk_in_frame"]
    return {"geo": geo, "geo_freeze": geo + freeze}


def labelrand(c: Ctx):
    Xtr, Xev = c.X(c.train, "v2"), c.X(c.val_sample, "v2")
    r = label_randomization_test(c.models["v2"], c.params_v2, Xtr, c.train.is_goal, Xev)
    r.to_csv(RESULTS_DIR / "label_randomization.csv")
    top = r.iloc[:12][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    yy = np.arange(len(top))
    ax.barh(yy + 0.2, top.importance_original, height=0.4, label="trained on real labels")
    ax.barh(yy - 0.2, top.importance_random, height=0.4, label="trained on shuffled labels")
    ax.set_yticks(yy, top.index)
    ax.set(xlabel="mean |SHAP| (log-odds)",
           title=f"Label randomization (rank Spearman = {r.attrs['spearman']:.2f})")
    ax.legend(frameon=False)
    save_fig(fig, "sanity_label_randomization")


def roar_section(c: Ctx):
    ranking = pd.read_csv(RESULTS_DIR / "shap_importance_v2.csv", index_col=0).index.tolist()
    r = roar(c.params_v2, c.X(c.train, "v2"), c.train.is_goal, c.X(c.val, "v2"), c.val.is_goal,
             ranking=ranking)
    r.to_csv(RESULTS_DIR / "roar.csv", index=False)
    base = float(r.loc[r.strategy == "none", "val_log_loss"].iloc[0])
    g = r[r.strategy != "none"].groupby(["k", "strategy"]).val_log_loss.agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axhline(base, ls="--", c="gray", lw=1, label="k = 0 (same retraining protocol)")
    for s, d in g.groupby("strategy"):
        ax.errorbar(d.k, d["mean"], yerr=d["std"].fillna(0), marker="o", capsize=3,
                    label={"shap_top": "remove top-k by SHAP", "random": "remove k random"}[s])
    ax.set(xlabel="k features removed (and model retrained)", ylabel="validation log-loss",
           title="Remove-and-retrain (ROAR)")
    ax.legend(frameon=False)
    save_fig(fig, "sanity_roar")


def agreement(c: Ctx):
    model = c.models["v2"]
    Xtr = c.X(c.train, "v2").sample(5000, random_state=SEED)
    sub = c.val_sample.iloc[:LIME_GLOBAL_N]
    Xsub = c.X(sub, "v2")
    lime_w = pd.DataFrame([lime_explain(model, Xtr, Xsub.loc[i], num_samples=5000) for i in Xsub.index],
                          index=Xsub.index)
    shap_sub = _attr_df(shap_values(model, Xsub), Xsub.index)
    lime_g, shap_g = group_attributions(lime_w), group_attributions(shap_sub)
    importances = {
        "shap": pd.read_csv(RESULTS_DIR / "shap_importance_v2.csv", index_col=0).iloc[:, 0],
        "permutation": pd.read_csv(RESULTS_DIR / "perm_importance_v2.csv", index_col=0)["mean"],
        "lime": lime_g.abs().mean().sort_values(ascending=False),
    }
    pd.DataFrame(importances).to_csv(RESULTS_DIR / "global_importance_v2.csv")
    ag = method_agreement(importances, k=5)
    ag.to_csv(RESULTS_DIR / "agreement_global.csv", index=False)
    loc = local_agreement(shap_g, lime_g, k=5)
    loc.to_csv(RESULTS_DIR / "agreement_local.csv")

    norm = pd.DataFrame(importances).apply(lambda s: s / s.max())
    norm = norm.loc[norm["shap"].sort_values(ascending=False).index[:12]][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    yy = np.arange(len(norm))
    for i, m in enumerate(norm.columns):
        axes[0].barh(yy + (i - 1) * 0.27, norm[m], height=0.27, label=m)
    axes[0].set_yticks(yy, norm.index)
    axes[0].set(title="Global importance (normalised to max = 1)")
    axes[0].legend(frameon=False)
    axes[1].hist(loc.spearman, bins=20, color="#1f77b4")
    axes[1].set(title=f"Local SHAP vs LIME agreement ({LIME_GLOBAL_N} val shots)",
                xlabel="Spearman of |attributions|", ylabel="shots")
    fig.tight_layout()
    save_fig(fig, "agreement_global")


def stability(c: Ctx):
    model = c.models["v2"]
    Xtr = c.X(c.train, "v2").sample(5000, random_state=SEED)
    sel = pd.read_csv(RESULTS_DIR / "selected_shots.csv")
    rows = []
    for sid in sel.id:
        xr = c.X(c.df.loc[[sid]], "v2").iloc[0]
        rows.append(lime_stability(model, Xtr, xr).assign(id=sid))
    ls = pd.concat(rows)
    ls.to_csv(RESULTS_DIR / "lime_stability.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for ns, d in ls.groupby("num_samples"):
        ax.scatter([str(ns)] * len(d), d.mean_jaccard, s=40)
    ax.set(ylim=(0, 1.05), xlabel="LIME num_samples", ylabel="mean pairwise Jaccard of top-5",
           title="LIME stability across 10 seeds (selected shots)")
    save_fig(fig, "lime_stability")

    boot = shap_bootstrap_stability(c.params_v2, c.X(c.train, "v2"), c.train.is_goal,
                                    c.X(c.val_sample.iloc[:2000], "v2"), n_boot=10)
    boot.to_csv(RESULTS_DIR / "shap_bootstrap.csv")
    save_fig(plot_bar_importance(boot["mean"], "SHAP importance over 10 bootstrap retrains (±1 sd)",
                                 err=boot["std"]), "shap_bootstrap")


def domain(c: Ctx):
    out = {v: domain_checks(c.models[v], c.val, v, c.feats[v]) for v in ("v1", "v2")}
    (RESULTS_DIR / "domain_checks.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


RUN = {"calibration": calibration, "shap": shap_section, "global": global_section, "maps": maps,
       "residuals": residuals, "local": local, "labelrand": labelrand, "roar": roar_section,
       "agreement": agreement, "stability": stability, "domain": domain}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sections", nargs="*", default=SECTIONS, choices=SECTIONS)
    sections = parser.parse_args().sections
    c = Ctx()
    for s in SECTIONS:
        if s in sections:
            print(f"== {s}", flush=True)
            RUN[s](c)


if __name__ == "__main__":
    main()
