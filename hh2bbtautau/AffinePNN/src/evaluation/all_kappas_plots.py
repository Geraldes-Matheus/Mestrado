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

from src.evaluation.performance_plots import metrics_vs_score
from src.evaluation.plotting import _finalize_fig
from src.evaluation.roc import auc_from_roc, weighted_roc
from src.evaluation.significance import ams_significance_scan
from src.utils.style import (
    KAPPA_COLORS,
    LEGEND_MULTICOL_FS,
    MODEL_STYLES,
    add_cms_label,
    add_dual_legends,
    add_panel_tag,
    figsize,
    get_kappa_color,
    get_model_linestyle,
    get_model_linewidth,
    style_axis,
    symlog_linthresh,
)

ScoresDict = dict[str, dict[float, dict[str, np.ndarray]]]


def _fs(size: tuple[float, float]) -> tuple[float, float]:
    return figsize(size[0], size[1])


def _kcolor(k: float, i: int) -> str:
    return get_kappa_color(float(k), i)


def _ls(model: str, j: int) -> str:
    return get_model_linestyle(model, j)


def _lw(model: str) -> float:
    return get_model_linewidth(model)


def _get(scores: ScoresDict, name: str, k: float) -> dict[str, np.ndarray]:
    for kk, d in scores[name].items():
        if np.isclose(float(kk), float(k)):
            return d
    raise KeyError(f"kappa_lambda = {k} not found for model {name}")


def _ktag(k: float) -> str:
    return f"{float(k):g}".replace(".", "p").replace("-", "m")


def _legends(target: plt.Figure | plt.Axes, kappas: Sequence[float], names: Sequence[str], outside: bool = True) -> None:
    """Duas legendas independentes: cores = κ_λ, estilos de linha em preto = arquiteturas."""
    add_dual_legends(target, kappas=kappas, model_names=names, outside=outside)


# ------------------------------------------------------------------------------
# Single-axis drawers (shared by the individual figures and by the summary grid)
# ------------------------------------------------------------------------------
def _draw_roc(ax, scores, names, ks, with_auc=True):
    for j, n in enumerate(names):
        for i, k in enumerate(ks):
            d = _get(scores, n, k)
            fpr, tpr = weighted_roc(d["y"], d["s"], d["w"])
            ax.plot(fpr, tpr, color=_kcolor(k, i), ls=_ls(n, j), lw=_lw(n))
    ax.plot([0, 1], [0, 1], ":", color="#777777", lw=1.0)
    style_axis(ax, xlabel=r"Background efficiency $\epsilon_B$", ylabel=r"Signal efficiency $\epsilon_S$", xlim=(0.0, 1.0), ylim=(0.0, 1.02), grid=False)


def _draw_rejection(ax, scores, names, ks):
    for j, n in enumerate(names):
        for i, k in enumerate(ks):
            d = _get(scores, n, k)
            fpr, tpr = weighted_roc(d["y"], d["s"], d["w"])
            m = (tpr > 0.02) & (fpr > 0)
            ax.plot(tpr[m], 1.0 / fpr[m], color=_kcolor(k, i), ls=_ls(n, j), lw=_lw(n))
    style_axis(ax, xlabel=r"Signal efficiency $\epsilon_S$", ylabel=r"Background rejection $1/\epsilon_B$", yscale="log", xlim=(0.0, 1.0), grid=False)


def _draw_metric(ax, scores, names, ks, metric, ylabel, title=None, loc_k="lower right", loc_m="upper left", n_thr=201):
    for j, n in enumerate(names):
        for i, k in enumerate(ks):
            d = _get(scores, n, k)
            c = metrics_vs_score(d["y"], d["s"], d["w"], n_thr=n_thr, mode="balanced")
            ax.plot(c["thr"], c[metric], color=_kcolor(k, i), ls=_ls(n, j), lw=_lw(n))
    style_axis(ax, xlabel=r"Cut on network score $P(\mathrm{HH})$", ylabel=ylabel, xlim=(0.0, 1.0), ylim=(0.0, 1.03), grid=False)


def _draw_sigma_ratio(ax, scores, names, ks):
    for j, n in enumerate(names):
        for i, k in enumerate(ks):
            d = _get(scores, n, k)
            r = ams_significance_scan(d["y"], d["s"], d["w"], balanced=True)
            col = _kcolor(k, i)
            ax.plot(r["thr"], r["sigma_ratio"], color=col, ls=_ls(n, j), lw=_lw(n))
            ax.plot(r["best_cut"], r["best_sigma_ratio"], "o", color=col, ms=5)
    ax.axhline(1.0 / np.sqrt(2.0), color="#666666", ls="--", lw=1.0, alpha=0.7)
    style_axis(ax, xlabel=r"Threshold $t$ on $P(\mathrm{HH})$", ylabel=r"Significance ratio $\sigma_{\mathrm{ratio}}$", xlim=(0.0, 1.0), ylim=(0.68, 1.0), grid=False)


# ------------------------------------------------------------------------------
# 1) ROC / purity / efficiency / significance ratio: all κ_λ + all architectures
# ------------------------------------------------------------------------------
def plot_all_kappas_models_cmp(
    scores: ScoresDict,
    models: Sequence[str] = ("AffinePNN", "DNN_AN", "SingleDNN"),
    kappas: Sequence[float] | None = None,
    save_dir: str | Path | None = None,
    show: bool = True,
) -> list[plt.Figure]:
    """Creates, with ALL κ_λ in the same axis (one color per κ_λ) and architectures by linestyle:

        roc_all_kappas_cmp.png
        rejection_all_kappas_cmp.png
        purity_vs_score_all_kappas_cmp.png
        efficiency_vs_score_all_kappas_cmp.png
        significance_ratio_all_kappas_cmp.png
        summary_all_kappas_cmp.png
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
            lambda ax: _draw_metric(ax, scores, names, ks, "precision", "Purity (balanced precision)"),
        ),
        (
            "efficiency_vs_score_all_kappas_cmp.png",
            lambda ax: _draw_metric(ax, scores, names, ks, "recall", r"Efficiency (recall, $\epsilon_S$)"),
        ),
        ("significance_ratio_all_kappas_cmp.png", lambda ax: _draw_sigma_ratio(ax, scores, names, ks)),
    ]
    for fname, drawer in specs:
        fig, ax = plt.subplots(figsize=_fs((7.2, 5.2)))
        drawer(ax)
        add_cms_label(ax)
        _legends(fig, ks, names, outside=True)
        fig.tight_layout()
        figs.append(_finalize_fig(fig, save_path=_path(fname), show=show))

    fig, axes = plt.subplots(2, 3, figsize=_fs((18.5, 10.5)))
    for ax, (_, drawer) in zip(axes.ravel()[: len(specs)], specs):
        drawer(ax)
    axes.ravel()[-1].axis("off")
    add_cms_label(axes[0, 0])
    _legends(fig, ks, names, outside=True)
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
    if signed:
        ax.step(bins[:-1], h, where="post", color=color, ls=ls, lw=lw, label=label)
        ax.errorbar(centers, h, yerr=err, fmt="none", ecolor=color, elinewidth=0.7, alpha=0.45)
    else:
        pos = h > 0
        ax.step(bins[:-1], np.where(pos, h, np.nan), where="post", color=color, ls=ls, lw=lw, label=label)
        ax.errorbar(
            centers[pos],
            h[pos],
            yerr=np.minimum(err[pos], 0.999 * h[pos]),
            fmt="none",
            ecolor=color,
            elinewidth=0.7,
            alpha=0.45,
        )
    return h


def plot_scores_vs_events_all_kappas(
    scores: ScoresDict,
    class_labels: dict[int, str],
    models: Sequence[str] = ("AffinePNN", "DNN_AN", "SingleDNN"),
    kappas: Sequence[float] | None = None,
    modes: Sequence[str] = ("positive", "signed"),
    n_bins: int = 40,
    show_background: bool = True,
    save_dir: str | Path | None = None,
    show: bool = True,
) -> list[plt.Figure]:
    """For EACH model and each weight mode, ONE figure with ALL κ_λ in the same axis."""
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
                hs = _step_with_neg(
                    ax,
                    bins,
                    d["s"][y],
                    w[y],
                    col,
                    "-",
                    2.2,
                    rf"HH $\kappa_\lambda={k:g}$ ($\Sigma$={w[y].sum():.3g})",
                    mode == "signed",
                )
                vals.append(hs)
                if show_background:
                    hb = _step_with_neg(
                        ax,
                        bins,
                        d["s"][~y],
                        w[~y],
                        col,
                        "--",
                        1.7,
                        rf"{bkg_name} @ $\kappa_\lambda={k:g}$ ($\Sigma$={w[~y].sum():.3g})",
                        mode == "signed",
                    )
                    vals.append(hb)
            if mode == "signed":
                ax.axhline(0.0, color="#555555", ls="-", lw=1.0)
                lt = symlog_linthresh(vals, floor=1e-2)
                ax.set_yscale("symlog", linthresh=lt)
                style_axis(
                    ax,
                    xlabel=r"Network score $P(\mathrm{HH})$",
                    ylabel=_MODE_LABEL[mode],
                    xlim=(0.0, 1.0),
                    grid=True,
                    minor_ticks=False,
                )
            else:
                nz = np.concatenate([np.abs(v[v > 0]) for v in vals if np.any(v > 0)]) if vals else np.array([1.0])
                ylim = (max(float(nz.min()) * 0.3, 1e-6), float(nz.max()) * 40.0) if nz.size else None
                style_axis(
                    ax,
                    xlabel=r"Network score $P(\mathrm{HH})$",
                    ylabel=_MODE_LABEL[mode],
                    yscale="log",
                    xlim=(0.0, 1.0),
                    ylim=ylim,
                    grid=False,
                )
            add_panel_tag(ax, n)
            add_cms_label(ax)
            ax.legend(fontsize=LEGEND_MULTICOL_FS, ncol=2, loc="upper center")
            fig.tight_layout()
            sp = None if out is None else out / f"scores_vs_events_all_kappas_{n}_{mode}.png"
            figs.append(_finalize_fig(fig, save_path=sp, show=show))
    return figs