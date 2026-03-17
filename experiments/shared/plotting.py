"""Shared matplotlib plotting helpers for experiment notebooks."""

import matplotlib.pyplot as plt
import numpy as np


def setup_style():
    """Configure matplotlib for publication-quality charts."""
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "figure.dpi": 120,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def scaling_log(
    x_values,
    y_values,
    xlabel: str,
    ylabel: str,
    title: str,
    labels: list[str] | None = None,
    annotations: list[str] | None = None,
    ax=None,
):
    """Log-log scaling chart (e.g., gate count vs K*N)."""
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if isinstance(y_values[0], (list, np.ndarray)):
        for i, (ys, label) in enumerate(zip(y_values, labels or [])):
            ax.loglog(x_values, ys, "o-", label=label, markersize=6)
    else:
        ax.loglog(x_values, y_values, "o-", markersize=6, label=labels[0] if labels else None)

    if annotations:
        for x, y, note in zip(x_values, y_values if not isinstance(y_values[0], (list, np.ndarray)) else y_values[0], annotations):
            ax.annotate(note, (x, y), textcoords="offset points", xytext=(5, 10), fontsize=8)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if labels:
        ax.legend()
    fig.tight_layout()
    return fig, ax


def overhead_bar(
    labels: list[str],
    overhead_ratios: list[float],
    title: str = "GC / Plaintext Overhead Ratio",
    ax=None,
):
    """Bar chart of overhead ratios."""
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    x = np.arange(len(labels))
    bars = ax.bar(x, overhead_ratios, color="#e74c3c", alpha=0.8)

    for bar, ratio in zip(bars, overhead_ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(overhead_ratios) * 0.02,
            f"{ratio:,.0f}x",
            ha="center",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Overhead (×)")
    ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def stacked_bar(
    labels: list[str],
    values_dict: dict[str, list[float]],
    title: str,
    ylabel: str = "Time (ms)",
    ax=None,
):
    """Stacked bar chart (e.g., t_garble vs t_eval)."""
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    x = np.arange(len(labels))
    width = 0.6
    bottom = np.zeros(len(labels))
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]

    for i, (name, vals) in enumerate(values_dict.items()):
        ax.bar(x, vals, width, bottom=bottom, label=name, color=colors[i % len(colors)], alpha=0.85)
        bottom += np.array(vals)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig, ax
