"""Shared plotting helpers (matplotlib + mplsoccer)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mplsoccer import VerticalPitch  # noqa: E402

from xgxai.config import FIGURES_DIR, GOAL_X, POST_LEFT_Y, POST_RIGHT_Y  # noqa: E402

plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})

MODEL_COLORS = {"logreg": "#8c8c8c", "statsbomb_xg": "#222222", "xgb_v0": "#d62728",
                "xgb_v1": "#1f77b4", "xgb_v2": "#2ca02c"}


def save_fig(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(tables: dict[str, pd.DataFrame]):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="lightgray", lw=1)
    for name, t in tables.items():
        ax.plot(t["mean_pred"], t["frac_goals"], marker="o", ms=4, label=name,
                c=MODEL_COLORS.get(name))
    ax.set(xlabel="Mean predicted xG (decile)", ylabel="Observed goal rate",
           title="Calibration on the test set", xlim=(0, 0.75), ylim=(0, 0.75))
    ax.legend(frameon=False)
    return fig


def _half_pitch(ax=None):
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, line_color="#555555", pad_bottom=-20)
    if ax is None:
        fig, ax = pitch.draw(figsize=(6, 5))
    else:
        fig = ax.figure
        pitch.draw(ax=ax)
    return pitch, fig, ax


def plot_pitch_heatmap(grid: np.ndarray, xs: np.ndarray, ys: np.ndarray, title: str, ax=None,
                       vmax: float | None = None):
    """Heatmap of a (len(ys), len(xs)) grid of xG values on a vertical half pitch."""
    pitch, fig, ax = _half_pitch(ax)
    mesh = ax.pcolormesh(ys, xs, grid.T, cmap="viridis", shading="nearest", vmin=0,
                         vmax=vmax if vmax is not None else float(np.nanmax(grid)), zorder=0.5)
    fig.colorbar(mesh, ax=ax, shrink=0.7, label="xG")
    ax.set_title(title)
    return fig


def plot_shot_freeze_frame(raw_row: pd.Series, ax=None, title: str | None = None):
    """The shot, its shooting cone and every player visible in the freeze-frame."""
    pitch, fig, ax = _half_pitch(ax)
    x, y = raw_row["x"], raw_row["y"]
    ax.fill([y, POST_LEFT_Y, POST_RIGHT_Y], [x, GOAL_X, GOAL_X], color="gold", alpha=0.25, zorder=1)
    for p in raw_row["freeze_frame"]:
        px, py = p["location"][:2]
        gk = (p.get("position") or {}).get("name") == "Goalkeeper"
        color = "#1f77b4" if p.get("teammate") else ("black" if gk else "#d62728")
        pitch.scatter(px, py, ax=ax, s=60, c=color, edgecolors="white", zorder=3)
    pitch.scatter(x, y, ax=ax, s=140, marker="*", c="gold", edgecolors="black", zorder=4)
    ax.set_title(title or f"{raw_row.get('player', '')}")
    return fig


def plot_bar_importance(s: pd.Series, title: str, xlabel: str = "mean |SHAP| (log-odds)",
                        top: int = 15, err: pd.Series | None = None):
    s = s.iloc[:top][::-1]
    fig, ax = plt.subplots(figsize=(6, 0.32 * len(s) + 1))
    ax.barh(s.index, s.values, xerr=None if err is None else err.reindex(s.index).values,
            color="#1f77b4")
    ax.set(title=title, xlabel=xlabel)
    return fig
