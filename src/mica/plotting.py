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
    ylim: tuple[float, float] | None = None,
):
    """Plot a labelled bar chart with optional error bars and y limits."""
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
    if ylim is not None:
        ax.set_ylim(*ylim)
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
    horizontal_line: float | None = None,
):
    """Plot several bar series side by side for each label."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    positions = np.arange(len(labels))
    width = 0.8 / max(1, len(series))
    for index, (name, values) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2.0) * width
        ax.bar(positions + offset, values, width, label=name, alpha=0.9)
    if horizontal_line is not None:
        ax.axhline(
            horizontal_line,
            color="#b3402f",
            linestyle="--",
            linewidth=1.2,
            label="fits exactly",
        )
    ax.set_xticks(positions, labels, rotation=15, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    return save_figure(fig, path)


def plot_operator_chain(
    steps: Sequence[dict[str, str]],
    path: Path,
    *,
    title: str,
    footnote: str | None = None,
):
    """Draw a left-to-right chain of operator boxes.

    Each step needs a ``label`` (usually name and operator type) and may carry a
    ``detail`` line such as the output dtype and shape. The layout is fixed:
    every box has the same width and the same gap, so the figure is reproducible.
    """
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    plt = _pyplot()
    count = max(1, len(steps))
    spacing = 1.62
    box_width = 1.46
    fig, ax = plt.subplots(figsize=(max(6.0, spacing * count), 3.0))
    ax.set_xlim(-0.15, spacing * count)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    box_height = 0.46
    bottom = 0.30
    for index, step in enumerate(steps):
        left = index * spacing
        box = FancyBboxPatch(
            (left, bottom),
            box_width,
            box_height,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            linewidth=1.0,
            edgecolor="#2f4f5f",
            facecolor="#d8e6ee",
        )
        ax.add_patch(box)
        longest_line = max(len(line) for line in step["label"].split("\n"))
        label_size = 8.0 if longest_line <= 12 else 6.2
        ax.text(
            left + box_width / 2,
            bottom + box_height * 0.68,
            step["label"],
            ha="center",
            va="center",
            fontsize=label_size,
            fontweight="bold",
            linespacing=1.15,
        )
        detail = step.get("detail")
        if detail:
            ax.text(
                left + box_width / 2,
                bottom + box_height * 0.24,
                detail,
                ha="center",
                va="center",
                fontsize=6.4,
                color="#33434c",
            )
        if index < count - 1:
            arrow = FancyArrowPatch(
                (left + box_width + 0.015, bottom + box_height / 2),
                ((index + 1) * spacing - 0.015, bottom + box_height / 2),
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=1.0,
                color="#2f4f5f",
            )
            ax.add_patch(arrow)

    ax.set_title(title, fontsize=10)
    if footnote:
        ax.text(0.0, 0.06, footnote, fontsize=7.0, color="#4a5b64", ha="left")
    return save_figure(fig, path)


def plot_heatmap(
    matrix: np.ndarray,
    path: Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    colorbar_label: str | None = None,
):
    """Draw a 2-D matrix as a heatmap with a colour bar."""
    plt = _pyplot()
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2:
        raise ValueError("heatmap input must be 2-D")
    height, width = values.shape
    fig, ax = plt.subplots(figsize=(max(4.0, width * 0.34), max(2.4, height * 0.24)))
    image = ax.imshow(values, aspect="auto", origin="lower", cmap="viridis")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(False)
    colorbar = fig.colorbar(image, ax=ax)
    if colorbar_label:
        colorbar.set_label(colorbar_label)
    return save_figure(fig, path)
