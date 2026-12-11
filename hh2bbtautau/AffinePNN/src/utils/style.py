"""Identidade visual centralizada CMS/CERN com paleta colorblind-friendly (Okabe-Ito).

Centraliza:
- Paleta de cores e estilos das arquiteturas (`MODEL_COLORS`, `MODEL_STYLES`)
- Paleta de cores das hipóteses de kappa_lambda (`KAPPA_COLORS`)
- Paleta de cores das classes físicas DY / ttbar / HH (`CLASS_COLORS`, `CLASS_NAME_COLORS`)
- Tipografia, dimensões (`figsize`), eixos/ticks (`style_axis`), legenda CMS (`add_cms_label`),
  legendas duplas all-kappas (`add_dual_legends`), escala `symlog` para pesos NLO assinados (`symlog_linthresh`)
  e exportação em PNG (300 DPI) + PDF (`save_figure`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator
import numpy as np

try:
    import mplhep as hep  # type: ignore[import-not-found]
except ImportError:
    hep = None

# ==============================================================================
# Constantes globais de estilo e paletas Okabe-Ito
# ==============================================================================
FIG_SCALE: float = 1.35
MAX_FIG_WIDTH: float = 28.0
LEGEND_MULTICOL_FS: float = 13

MODEL_COLORS: dict[str, str] = {
    "AffinePNN": "#0072B2",
    "DNN_AN": "#D55E00",
    "SingleDNN": "#009E73",
    "PNN_Concat": "#CC79A7",
}

MODEL_STYLES: dict[str, dict[str, Any]] = {
    "AffinePNN": {
        "color": "#0072B2",
        "linestyle": "-",
        "linewidth": 2.3,
        "marker": "o",
    },
    "DNN_AN": {
        "color": "#D55E00",
        "linestyle": "--",
        "linewidth": 2.1,
        "marker": "s",
    },
    "SingleDNN": {
        "color": "#009E73",
        "linestyle": "-.",
        "linewidth": 2.2,
        "marker": "^",
    },
    "PNN_Concat": {
        "color": "#CC79A7",
        "linestyle": ":",
        "linewidth": 2.0,
        "marker": "D",
    },
}

KAPPA_COLORS: dict[float, str] = {
    0.0: "#0072B2",
    1.0: "#E69F00",
    2.45: "#009E73",
    5.0: "#CC79A7",
}

CLASS_COLORS: dict[int, str] = {
    0: "#56B4E9",  # DY
    1: "#E69F00",  # ttbar
    2: "#882255",  # HH
}

CLASS_NAME_COLORS: dict[str, str] = {
    "DY": "#56B4E9",
    "ttbar": "#E69F00",
    "HH": "#882255",
}

_FALLBACK_COLORS: tuple[str, ...] = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
_FALLBACK_LINESTYLES: tuple[str, ...] = ("-", "--", "-.", ":")
_FALLBACK_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P")

_STYLE_APPLIED: bool = False


# ==============================================================================
# Funções auxiliares de lookup
# ==============================================================================
def get_model_style(name: str, index: int = 0) -> dict[str, Any]:
    """Retorna `{color, linestyle, linewidth, marker}` para uma arquitetura."""
    if name in MODEL_STYLES:
        return dict(MODEL_STYLES[name])
    return {
        "color": _FALLBACK_COLORS[index % len(_FALLBACK_COLORS)],
        "linestyle": _FALLBACK_LINESTYLES[index % len(_FALLBACK_LINESTYLES)],
        "linewidth": 2.2,
        "marker": _FALLBACK_MARKERS[index % len(_FALLBACK_MARKERS)],
    }


def get_model_color(name: str, index: int = 0) -> str:
    """Retorna a cor hexadecimal fixa da arquitetura."""
    if name in MODEL_COLORS:
        return MODEL_COLORS[name]
    return str(get_model_style(name, index)["color"])


def get_model_linestyle(name: str, index: int = 0) -> str:
    """Retorna o estilo de linha permanente da arquitetura."""
    return str(get_model_style(name, index)["linestyle"])


def get_model_linewidth(name: str, default: float = 2.2) -> float:
    """Retorna a espessura de linha da arquitetura."""
    if name in MODEL_STYLES:
        return float(MODEL_STYLES[name]["linewidth"])
    return float(default)


def get_model_marker(name: str, index: int = 0) -> str:
    """Retorna o marcador da arquitetura."""
    return str(get_model_style(name, index)["marker"])


def get_kappa_color(kappa: float, index: int = 0) -> str:
    """Retorna a cor hexadecimal da hipótese de `kappa_lambda`."""
    for k_ref, col in KAPPA_COLORS.items():
        if np.isclose(float(kappa), float(k_ref)):
            return col
    return _FALLBACK_COLORS[index % len(_FALLBACK_COLORS)]


def get_class_color(cls_id: int | str, index: int = 0) -> str:
    """Retorna a cor independente da classe física (`DY`, `ttbar`, `HH`)."""
    if isinstance(cls_id, str):
        if cls_id in CLASS_NAME_COLORS:
            return CLASS_NAME_COLORS[cls_id]
    else:
        cid = int(cls_id)
        if cid in CLASS_COLORS:
            return CLASS_COLORS[cid]
    return _FALLBACK_COLORS[index % len(_FALLBACK_COLORS)]


# ==============================================================================
# Estilo global, dimensões, eixos, rótulos CMS e exportação
# ==============================================================================
def set_cms_style(force: bool = False) -> None:
    """Aplica o estilo global CMS/CERN via `mplhep` (se disponível) e `rcParams`."""
    global _STYLE_APPLIED
    if _STYLE_APPLIED and not force:
        return

    if hep is not None:
        hep.style.use(hep.style.CMS)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 17,
            "axes.labelsize": 19,
            "axes.titlesize": 18,
            "figure.titlesize": 18,
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "legend.fontsize": 12,
            "legend.title_fontsize": 12,
            "legend.frameon": False,
            "axes.linewidth": 1.2,
            "lines.linewidth": 2.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 7,
            "ytick.major.size": 7,
            "xtick.major.width": 1.1,
            "ytick.major.width": 1.1,
            "xtick.minor.size": 4,
            "ytick.minor.size": 4,
            "xtick.minor.width": 0.8,
            "ytick.minor.width": 0.8,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )
    _STYLE_APPLIED = True


def figsize(width: float, height: float, scale: float | None = None) -> tuple[float, float]:
    """Aplica o fator global de escala (`1.35`) às dimensões base `(width, height)`."""
    s = float(FIG_SCALE if scale is None else scale)
    w = float(width) * s
    h = float(height) * s
    if w > MAX_FIG_WIDTH:
        ratio = MAX_FIG_WIDTH / w
        w *= ratio
        h *= ratio
    return (w, h)


def style_axis(
    ax: plt.Axes,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xscale: str | None = None,
    yscale: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    grid: bool = False,
    minor_ticks: bool = True,
    grid_which: str = "major",
) -> plt.Axes:
    """Configura escalas, limites, rótulos, ticks CMS e grid discreto em um `Axes`."""
    if xscale is not None:
        ax.set_xscale(xscale)
    if yscale is not None:
        ax.set_yscale(yscale)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)

    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
    ax.tick_params(axis="both", which="major", length=7, width=1.1)
    ax.tick_params(axis="both", which="minor", length=4, width=0.8)

    if minor_ticks:
        if ax.get_xscale() == "linear":
            ax.xaxis.set_minor_locator(AutoMinorLocator())
        if ax.get_yscale() == "linear":
            ax.yaxis.set_minor_locator(AutoMinorLocator())

    if grid:
        ax.grid(True, which=grid_which, alpha=0.18, linewidth=0.6)
    else:
        ax.grid(False)

    return ax


def add_cms_label(
    ax: plt.Axes,
    label: str = "Work in progress",
    lumi: float | None = None,
    energy: float | None = 13.6,
    data: bool = False,
    loc: int = 0,
    fontsize: float | None = None,
) -> None:
    """Adiciona a identificação oficial CMS acima do eixo (idempotente por `Axes`)."""
    if getattr(ax, "_cms_label_added", False):
        return

    fs = float(fontsize if fontsize is not None else 15)
    used_hep = False
    if hep is not None:
        prev_texts = list(ax.texts)
        try:
            hep.cms.label(
                label,
                data=data,
                lumi=lumi,
                com=energy,
                ax=ax,
                loc=loc,
                fontsize=fs,
            )
            new_texts = [t for t in ax.texts if t not in prev_texts]
            for t in new_texts:
                px, py = t.get_unitless_position()
                px_f = float(np.asarray(px).ravel()[0])
                py_f = float(np.asarray(py).ravel()[0])
                t.set_position((px_f, py_f))
                x2, y2 = t.get_unitless_position()
                float(t.convert_xunits(x2))
                float(t.convert_yunits(y2))
            used_hep = True
        except Exception:
            for t in [t for t in ax.texts if t not in prev_texts]:
                try:
                    t.remove()
                except Exception:
                    pass
            used_hep = False

    if not used_hep:
        ax.text(
            0.0,
            1.015,
            rf"$\mathbf{{CMS}}$  $\mathit{{{label}}}$",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=fs,
        )
        right_parts: list[str] = []
        if lumi is not None:
            right_parts.append(rf"{lumi:g} fb$^{{-1}}$")
        if energy is not None:
            right_parts.append(f"({energy:g} TeV)")
        if right_parts:
            ax.text(
                1.0,
                1.015,
                " ".join(right_parts),
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=fs - 1.0,
            )

    ax._cms_label_added = True  # type: ignore[attr-defined]


def add_panel_tag(
    ax: plt.Axes,
    text: str,
    x: float = 0.03,
    y: float = 0.96,
    ha: str = "left",
    va: str = "top",
    fontsize: float = 13,
    fontweight: str = "bold",
) -> None:
    """Insere identificador científico compacto dentro de um subpainel (sem `set_title`)."""
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight=fontweight,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.78},
    )


def add_dual_legends(
    target: plt.Figure | plt.Axes,
    kappas: Sequence[float],
    model_names: Sequence[str],
    outside: bool = True,
    kappa_title: str = r"$\kappa_\lambda$",
    model_title: str = "Architecture",
    fontsize: float = LEGEND_MULTICOL_FS,
) -> tuple[Any, Any]:
    """Constrói duas legendas independentes: hipóteses de `kappa_lambda` (cores) e arquiteturas (estilos)."""
    kappa_handles = [
        Line2D([0], [0], color=get_kappa_color(float(k), i), ls="-", lw=2.3, label=rf"$\kappa_\lambda = {float(k):g}$")
        for i, k in enumerate(kappas)
    ]
    model_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            ls=get_model_linestyle(name, j),
            lw=get_model_linewidth(name),
            label=name,
        )
        for j, name in enumerate(model_names)
    ]

    if outside:
        fig = target if isinstance(target, plt.Figure) else target.figure
        leg_k = fig.legend(
            handles=kappa_handles,
            title=kappa_title,
            loc="upper center",
            bbox_to_anchor=(0.30, -0.01),
            ncol=max(1, min(len(kappa_handles), 4)),
            fontsize=fontsize,
            title_fontsize=fontsize,
            frameon=False,
        )
        leg_m = fig.legend(
            handles=model_handles,
            title=model_title,
            loc="upper center",
            bbox_to_anchor=(0.76, -0.01),
            ncol=max(1, min(len(model_handles), 3)),
            fontsize=fontsize,
            title_fontsize=fontsize,
            frameon=False,
        )
        return leg_k, leg_m

    ax = target if isinstance(target, plt.Axes) else target.axes[0]
    leg_k = ax.legend(
        handles=kappa_handles,
        title=kappa_title,
        loc="lower right",
        fontsize=fontsize,
        title_fontsize=fontsize,
        frameon=False,
    )
    ax.add_artist(leg_k)
    leg_m = ax.legend(
        handles=model_handles,
        title=model_title,
        loc="upper left",
        fontsize=fontsize,
        title_fontsize=fontsize,
        frameon=False,
    )
    return leg_k, leg_m


def symlog_linthresh(values: Sequence[np.ndarray] | np.ndarray, floor: float = 1e-2) -> float:
    """Calcula `linthresh` positivo adequado para eixos `symlog` com pesos NLO assinados."""
    arr = np.concatenate([np.asarray(v, dtype=np.float64).ravel() for v in values]) if isinstance(values, (list, tuple)) else np.asarray(values, dtype=np.float64).ravel()
    nz = np.abs(arr[np.isfinite(arr) & (arr != 0.0)])
    if nz.size == 0:
        return float(floor)
    p10 = float(np.percentile(nz, 10))
    if p10 <= 0.0:
        return float(floor)
    exp = np.floor(np.log10(p10))
    return float(max(floor, 10.0 ** exp))


def save_figure(
    fig: plt.Figure,
    output_path: str | Path | None,
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
    show: bool = False,
) -> plt.Figure:
    """Salva `fig` em PNG (300 DPI) e PDF (e cria diretórios automaticamente), exibindo/fechando ao final."""
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        stem_path = p.with_suffix("") if p.suffix else p
        for fmt in formats:
            ext = fmt.lstrip(".").lower()
            out_file = stem_path.with_suffix(f".{ext}")
            save_kwargs: dict[str, Any] = {"bbox_inches": "tight", "facecolor": "white"}
            if ext == "png":
                save_kwargs["dpi"] = int(dpi)
            fig.savefig(out_file, **save_kwargs)

    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
