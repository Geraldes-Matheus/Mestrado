"""All-κ_λ plots: every κ_λ hypothesis in ONE axis (4 colors) and both models together
(AffinePNN = solid line, DNN_AN = dotted line).

Contents
--------
plot_all_kappas_models_cmp        -> ROC, background rejection, purity vs score, efficiency vs score,
                                     significance ratio (one figure each + one summary grid)
plot_scores_vs_events_all_kappas  -> network score vs weighted events, ONE figure per model,
                                     with ALL κ_λ in the same axis

Conventions
-----------
* ROC / purity / efficiency / σ_ratio use w_clf = max(w, 0)  (same as the rest of the project).
* Score-vs-events supports three weight modes: "unweighted", "positive" (Σ max(w,0)), "signed" (Σ w).
  In "signed" mode bins with net sum < 0 are drawn as markers at |Σ w|.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.performance_plots import KAPPA_COLORS, metrics_vs_score
from src.evaluation.plotting import _finalize_fig, _fs, LEGEND_MULTICOL_FS
from src.evaluation.roc import auc_from_roc, weighted_roc
from src.evaluation.significance import ams_significance_scan

ScoresDict = dict[str, dict[float, dict[str, np.ndarray]]]

# Affine = solid, DNN_AN = dotted, SingleDNN = dashed
LINESTYLES = {"AffinePNN": "-", "DNN_AN": ":", "SingleDNN": "--"}
LINEWIDTHS = {"AffinePNN": 2.0, "DNN_AN": 2.6, "SingleDNN": 2.2}
EXTRA_COLORS = ["#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"]


def _kcolor(k: float, i: int) -> str:
    for kk, c in KAPPA_COLORS.items():
        if np.isclose(kk, k):
            return c
    return EXTRA_COLORS[i % len(EXTRA_COLORS)]


def _ls(model: str, j: int) -> str:
    return LINESTYLES.get(model, ["-", ":", "--", "-."][j % 4])


def _lw(model: str) -> float:
    return LINEWIDTHS.get(model, 2.0)


def _get(scores: ScoresDict, name: str, k: float) -> dict[str, np.ndarray]:
    for kk, d in scores[name].items():
        if np.isclose(float(kk), float(k)):
            return d
    raise KeyError(f"kappa_lambda = {k} not found for model {name}")


def _ktag(k: float) -> str:
    return f"{float(k):g}".replace(".", "p").replace("-", "m")


def _legends(ax: plt.Axes, names: Sequence[str], loc_kappa: str, loc_model: str) -> None:
    """Two legends in the same axis: colors = κ_λ, line styles = models."""
    from matplotlib.lines import Line2D

    leg_k = ax.legend(loc=loc_kappa, title=r"$\kappa_\lambda$")
    ax.add_artist(leg_k)
    handles = [Line2D([0], [0], color="black", ls=_ls(n, j), lw=_lw(n), label=n) for j, n in enumerate(names)]
    ax.legend(handles=handles, loc=loc_model, title="Model")


# ------------------------------------------------------------------------------
# Single-axis drawers (shared by the individual figures and by the summary grid)
# ------------------------------------------------------------------------------
def _draw_roc(ax, scores, names, ks, with_auc=True):
    for j, n in enumerate(names):
        for i, k in enumerate(ks):
            d = _get(scores, n, k)
            fpr, tpr = weighted_roc(d["y"], d["s"], d["w"])
            lab = rf"$\kappa_\lambda={k:g}$" if j == 0 else None
            ax.plot(fpr, tpr, color=_kcolor(k, i), ls=_ls(n, j), lw=_lw(n), label=lab)
    ax.plot([0, 1], [0, 1], ":", color="gray", lw=0.9)
    ax.set_xlabel(r"Background efficiency $\epsilon_B$")
    ax.set_ylabel(r"Signal efficiency $\epsilon_S$")
    ax.set_title("ROC curves", fontweight="bold")
    ax.grid(alpha=0.3)
    _legends(ax, names, "lower right", "center right")


def _draw_rejection(ax, scores, names, ks):
    for j, n in enumerate(names):
        for i, k in enumerate(ks):
            d = _get(scores, n, k)
            fpr, tpr = weighted_roc(d["y"], d["s"], d["w"])
            m = (tpr > 0.02) & (fpr > 0)
            lab = rf"$\kappa_\lambda={k:g}$" if j == 0 else None
            ax.plot(tpr[m], 1.0 / fpr[m], color=_kcolor(k, i), ls=_ls(n, j), lw=_lw(n), label=lab)
    ax.set_yscale("log")
    ax.set_xlabel(r"Signal efficiency $\epsilon_S$")
    ax.set_ylabel(r"Background rejection $1/\epsilon_B$")
    ax.set_title("Background rejection vs signal efficiency", fontweight="bold")
    ax.grid(alpha=0.3, which="both")
    _legends(ax, names, "upper right", "lower left")


def _draw_metric(ax, scores, names, ks, metric, ylabel, title, loc_k="lower right", loc_m="upper left", n_thr=201):
    for j, n in enumerate(names):
        for i, k in enumerate(ks):
            d = _get(scores, n, k)
            c = metrics_vs_score(d["y"], d["s"], d["w"], n_thr=n_thr, mode="balanced")
            lab = rf"$\kappa_\lambda={k:g}$" if j == 0 else None
            ax.plot(c["thr"], c[metric], color=_kcolor(k, i), ls=_ls(n, j), lw=_lw(n), label=lab)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel(r"Cut on network score $P(\mathrm{HH})$")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=0.3)
    _legends(ax, names, loc_k, loc_m)


def _draw_sigma_ratio(ax, scores, names, ks):
    for j, n in enumerate(names):
        for i, k in enumerate(ks):
            d = _get(scores, n, k)
            r = ams_significance_scan(d["y"], d["s"], d["w"], balanced=True)
            col = _kcolor(k, i)
            lab = rf"$\kappa_\lambda={k:g}$" if j == 0 else None
            ax.plot(r["thr"], r["sigma_ratio"], color=col, ls=_ls(n, j), lw=_lw(n), label=lab)
            ax.plot(r["best_cut"], r["best_sigma_ratio"], "o", color=col, ms=5)
    ax.axhline(1.0 / np.sqrt(2.0), color="gray", ls="--", lw=0.9, alpha=0.6)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.68, 1.0)
    ax.set_xlabel(r"Threshold $t$ on $P(\mathrm{HH})$")
    ax.set_ylabel(r"Significance ratio $\sigma_{\mathrm{ratio}}$")
    ax.set_title(r"Significance ratio $\sigma_{\mathrm{ratio}}(t)$  (dot = optimal cut $t^*$)", fontweight="bold")
    ax.grid(alpha=0.3)
    _legends(ax, names, "upper left", "upper right")


# ------------------------------------------------------------------------------
# 1) ROC / purity / efficiency / significance ratio: all κ_λ + both models
# ------------------------------------------------------------------------------
def plot_all_kappas_models_cmp(
    scores: ScoresDict,
    models: Sequence[str] = ("AffinePNN", "DNN_AN"),
    kappas: Sequence[float] | None = None,
    save_dir: str | Path | None = None,
    show: bool = True,
) -> list[plt.Figure]:
    """Creates, with ALL κ_λ in the same axis (one color per κ_λ) and both models
    (AffinePNN solid, DNN_AN dotted):

        roc_all_kappas_cmp.png               ROC (ε_S vs ε_B)
        rejection_all_kappas_cmp.png         1/ε_B vs ε_S
        purity_vs_score_all_kappas_cmp.png   purity (balanced precision) vs score cut
        efficiency_vs_score_all_kappas_cmp.png  efficiency (recall = ε_S) vs score cut
        significance_ratio_all_kappas_cmp.png   σ_ratio(t)
        summary_all_kappas_cmp.png           2 x 3 grid with all of the above
    """
    names = [m for m in models if m in scores]
    if not names:
        raise KeyError(f"None of the models {list(models)} found in scores: {list(scores)}")
    ks = [float(k) for k in (kappas if kappas is not None else scores[names[0]].keys())]
    out = Path(save_dir) if save_dir else None
    figs: list[plt.Figure] = []

    def _path(name: str):
        return None if out is None else out / name

    specs = [
        ("roc_all_kappas_cmp.png", lambda ax: _draw_roc(ax, scores, names, ks)),
        ("rejection_all_kappas_cmp.png", lambda ax: _draw_rejection(ax, scores, names, ks)),
        (
            "purity_vs_score_all_kappas_cmp.png",
            lambda ax: _draw_metric(ax, scores, names, ks, "precision", "Purity (balanced precision)", "Purity vs score cut",
                                        "lower right", "upper left"),
        ),
        (
            "efficiency_vs_score_all_kappas_cmp.png",
            lambda ax: _draw_metric(ax, scores, names, ks, "recall", r"Efficiency (recall, $\epsilon_S$)", "Efficiency vs score cut",
                                        "lower left", "upper right"),
        ),
        ("significance_ratio_all_kappas_cmp.png", lambda ax: _draw_sigma_ratio(ax, scores, names, ks)),
    ]
    for fname, drawer in specs:
        fig, ax = plt.subplots(figsize=_fs((7.2, 5.0)))
        drawer(ax)
        fig.suptitle(" vs ".join(names) + "  (solid = AffinePNN, dotted = DNN_AN)", y=1.0)
        fig.tight_layout()
        figs.append(_finalize_fig(fig, save_path=_path(fname), show=show))

    fig, axes = plt.subplots(2, 3, figsize=_fs((20.0, 11.0)))
    for ax, (_, drawer) in zip(axes.ravel()[: len(specs)], specs):
        drawer(ax)
    axes.ravel()[-1].axis("off")
    fig.suptitle(" vs ".join(names) + " — all $\\kappa_\\lambda$ (solid = AffinePNN, dotted = DNN_AN)",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    figs.append(_finalize_fig(fig, save_path=_path("summary_all_kappas_cmp.png"), show=show))
    return figs


# ------------------------------------------------------------------------------
# 2) Network score vs weighted events: all κ_λ in the same axis, one figure per model
# ------------------------------------------------------------------------------
_MODE_LABEL = {
    "unweighted": "MC events per bin (unweighted)",
    "positive": r"Weighted events per bin ($\sum \max(w,0)$)",
    "signed": r"Weighted events per bin ($\sum w$, signed)",
}


def _weights_for_mode(w: np.ndarray, mode: str) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    if mode == "unweighted":
        return np.ones_like(w)
    if mode == "positive":
        return np.clip(w, 0.0, None)
    if mode == "signed":
        return w
    raise ValueError("mode must be 'unweighted', 'positive' or 'signed'")


def _step_with_neg(ax, bins, s, w, color, ls, lw, label, signed):
    h, _ = np.histogram(s, bins=bins, weights=w)
    err = np.sqrt(np.histogram(s, bins=bins, weights=w**2)[0])
    centers = 0.5 * (bins[:-1] + bins[1:])
    pos = h > 0
    ax.step(bins[:-1], np.where(pos, h, np.nan), where="post", color=color, ls=ls, lw=lw, label=label)
    ax.errorbar(centers[pos], h[pos], yerr=np.minimum(err[pos], 0.999 * h[pos]), fmt="none",
                ecolor=color, elinewidth=0.7, alpha=0.45)
    if signed and np.any(h < 0):
        ax.plot(centers[h < 0], np.abs(h[h < 0]), "x", color=color, ms=6, mew=1.4)
    return h


def plot_scores_vs_events_all_kappas(
    scores: ScoresDict,
    class_labels: dict[int, str],
    models: Sequence[str] = ("AffinePNN", "DNN_AN"),
    kappas: Sequence[float] | None = None,
    modes: Sequence[str] = ("positive", "signed"),
    n_bins: int = 40,
    show_background: bool = True,
    save_dir: str | Path | None = None,
    show: bool = True,
) -> list[plt.Figure]:
    """For EACH model (AffinePNN, DNN_AN) and each weight mode, ONE figure with ALL κ_λ in the same axis:

        solid line  = HH signal generated at κ_λ  (one color per κ_λ)
        dashed line = total background (DY + ttbar) evaluated with κ_λ as network input (same color)

    Files: scores_vs_events_all_kappas_<model>_<mode>.png
    ("positive" = Σ max(w,0); "signed" = Σ w with x markers for net-negative bins; "unweighted" = MC counts)
    """
    names = [m for m in models if m in scores]
    ks = [float(k) for k in (kappas if kappas is not None else scores[names[0]].keys())]
    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    out = Path(save_dir) if save_dir else None
    figs: list[plt.Figure] = []
    bkg_name = " + ".join(v for c, v in class_labels.items() if c != 2)

    for n in names:
        for mode in modes:
            fig, ax = plt.subplots(figsize=_fs((8.0, 5.4)))
            vals: list[np.ndarray] = []
            for i, k in enumerate(ks):
                d = _get(scores, n, k)
                y = d["y"].astype(bool)
                w = _weights_for_mode(d["w"], mode)
                col = _kcolor(k, i)
                hs = _step_with_neg(ax, bins, d["s"][y], w[y], col, "-", 2.0,
                                    rf"HH signal $\kappa_\lambda={k:g}$ ($\Sigma$={w[y].sum():.3g})", mode == "signed")
                vals.append(np.abs(hs[hs != 0]))
                if show_background:
                    hb = _step_with_neg(ax, bins, d["s"][~y], w[~y], col, "--", 1.5,
                                        rf"{bkg_name} @ $\kappa_\lambda={k:g}$ ($\Sigma$={w[~y].sum():.3g})", mode == "signed")
                    vals.append(np.abs(hb[hb != 0]))
            ax.set_yscale("log")
            allv = np.concatenate(vals) if vals else np.array([1.0])
            ax.set_ylim(max(allv.min() * 0.3, 1e-6), allv.max() * 40.0)  # headroom for the legend
            ax.set_xlim(0.0, 1.0)
            ax.set_xlabel(r"Network score $P(\mathrm{HH})$")
            ax.set_ylabel(_MODE_LABEL[mode])
            ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=LEGEND_MULTICOL_FS, ncol=2, loc="upper center")
            note = "\nx = bin with net sum < 0, shown as |Σw|" if mode == "signed" else ""
            ax.set_title(f"{n}: network score vs events, all $\\kappa_\\lambda$ (solid = signal, dashed = background){note}",
                         fontweight="bold")
            fig.tight_layout()
            sp = None if out is None else out / f"scores_vs_events_all_kappas_{n}_{mode}.png"
            figs.append(_finalize_fig(fig, save_path=sp, show=show))
    return figs