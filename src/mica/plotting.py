"""Headless plotting helpers.

Matplotlib is imported lazily and forced to use the ``Agg`` backend so that
experiments run over SSH and in CI without a display.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def _pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt


def save_figure(fig, path: Path) -> str:
    """Save a figure and return its path as a string."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path.as_posix()


def plot_histogram(
    values: Sequence[float] | np.ndarray,
    path: Path,
    *,
    title: str,
    xlabel: str,
    bins: int = 40,
    vline: float | None = None,
):
    """Plot a histogram with an optional reference line."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.hist(np.asarray(values, dtype=float), bins=bins, color="#2f6f8f", alpha=0.85)
    if vline is not None:
        ax.axvline(vline, color="#b3402f", linestyle="--", linewidth=1.2, label="reference")
        ax.legend(frameon=False)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    return save_figure(fig, path)


def plot_series(
    x: Sequence[float] | np.ndarray,
    series: dict[str, Sequence[float] | np.ndarray],
    path: Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
):
    """Plot one or more named series on shared axes."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for name, values in series.items():
        ax.plot(np.asarray(x), np.asarray(values), label=name, linewidth=1.4)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    return save_figure(fig, path)


def plot_bars(
    labels: Sequence[str],
    values: Sequence[float],
    path: Path,
    *,
    title: str,
    ylabel: str,
    errors: Sequence[float] | None = None,
):
    """Plot a labelled bar chart with optional error bars."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    positions = np.arange(len(labels))
    ax.bar(
        positions,
        values,
        yerr=errors,
        capsize=3,
        color="#2f6f8f",
        alpha=0.9,
    )
    ax.set_xticks(positions, labels, rotation=15, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    return save_figure(fig, path)


def plot_grouped_bars(
    labels: Sequence[str],
    series: dict[str, Sequence[float]],
    path: Path,
    *,
    title: str,
    ylabel: str,
):
    """Plot several bar series side by side for each label."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    positions = np.arange(len(labels))
    width = 0.8 / max(1, len(series))
    for index, (name, values) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2.0) * width
        ax.bar(positions + offset, values, width, label=name, alpha=0.9)
    ax.set_xticks(positions, labels, rotation=15, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    return save_figure(fig, path)
