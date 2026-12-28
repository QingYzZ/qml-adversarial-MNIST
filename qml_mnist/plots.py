"""Build every numeric chart from persisted CSV or JSON records."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .config import Protocol
from .data import CONDITIONS
from .verify import read_table, verify

NAMES = {"cnn": "CNN", "mlp": "MLP gate", "frozen": "Frozen circuit", "hybrid": "Hybrid"}
COLORS = {"cnn": "#304f77", "mlp": "#b45219", "frozen": "#8762ab", "hybrid": "#00796b"}
MARKERS = {"cnn": "o", "mlp": "s", "frozen": "^", "hybrid": "D"}
for name in ("mlp", "frozen", "hybrid"):
    NAMES[name + "57"] = NAMES[name] + " 57"
    COLORS[name + "57"] = COLORS[name]
    MARKERS[name + "57"] = MARKERS[name]
INK, GRAY, GRID = "#122e45", "#48647a", "#dce6ee"
LABELS = ["Clean", "Noise", "Rotation", "Contrast", "Occlusion"]


def _header(fig, title, caption):
    fig.text(0.04, 0.925, title, size=20, weight="bold", color=INK, va="center")
    fig.text(0.04, 0.853, caption, size=12.4, color=GRAY, va="center")


def _axis(ax, direction="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color=GRID, linewidth=0.9)
    ax.tick_params(length=0, labelsize=11, colors=GRAY, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _save(fig, path):
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def learning(cfg: Protocol, rows: list[dict], out: Path):
    epochs = np.arange(1, cfg.epochs + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8))
    fig.subplots_adjust(left=0.095, bottom=0.115, right=0.965, top=0.74, hspace=0.55, wspace=0.23)
    _header(
        fig,
        "Learning curves",
        f"Mean across {len(cfg.seeds)} seed{'s' if len(cfg.seeds) != 1 else ''}   ·   {cfg.train_size:,} training and "
        f"{cfg.val_size:,} validation images   ·   batch size {cfg.batch_size}",
    )
    for ax, (column, title) in zip(
        axes.flat,
        [
            ("train_loss", "Training loss"),
            ("val_loss", "Validation loss"),
            ("train_accuracy", "Training accuracy"),
            ("val_accuracy", "Validation accuracy"),
        ],
        strict=True,
    ):
        _axis(ax)
        ax.set_title(title, color=INK, fontsize=13.5, weight="bold", loc="left", pad=10)
        for kind in cfg.models:
            avg = [
                np.mean(
                    [float(r[column]) for r in rows if r["model"] == kind and int(r["epoch"]) == e]
                )
                for e in epochs
            ]
            ax.plot(
                epochs,
                avg,
                marker=MARKERS[kind],
                markersize=6,
                color=COLORS[kind],
                lw=2,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label=NAMES[kind],
                linestyle="--" if kind.startswith(("mlp", "frozen")) else "-",
            )
        if len(epochs) <= 12:
            ax.set_xticks(epochs)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        if column.endswith("_accuracy"):
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel("Epoch", color=GRAY, size=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.825),
        ncol=len(cfg.models),
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    fig.text(
        0.04,
        0.025,
        "Training metrics use pre-update predictions. Validation runs after each epoch. Loss is mean cross-entropy.",
        color=GRAY,
        fontsize=11,
    )
    _save(fig, out / "learning.png")


def comparison(cfg: Protocol, rows: list[dict], out: Path):
    fig = plt.figure(figsize=(12.4, 5.6))
    ax = fig.add_axes([0.19, 0.21, 0.53, 0.52])
    _axis(ax, "x")
    _header(
        fig,
        "Clean MNIST test accuracy",
        f"Final epoch   ·   {cfg.test_size:,} test images   ·   {len(cfg.seeds)} paired seed{'s' if len(cfg.seeds) != 1 else ''}   ·   "
        f"{cfg.train_size:,} training images",
    )
    n = len(cfg.models)
    results = {
        (r["model"], int(r["seed"])): float(r["accuracy"]) * 100
        for r in rows
        if r["condition"] == "clean"
    }
    offsets = np.linspace(-0.2, 0.2, len(cfg.seeds)) if len(cfg.seeds) > 1 else [0]
    for i, kind in enumerate(cfg.models):
        c = COLORS[kind]
        values = [results[kind, s] for s in cfg.seeds]
        mean, sd = np.mean(values), np.std(values, ddof=1) if len(values) > 1 else 0
        ax.scatter(values, i + np.array(offsets), color=c, s=36, alpha=0.58, zorder=4, linewidth=0)
        ax.scatter(mean, i, s=110, marker="D", facecolor=c, edgecolor="white", lw=1.1, zorder=5)
        y = 0.21 + (n - i - 0.5) * 0.52 / n
        display = f"{mean:.3f}%" + (f"  ±  {sd:.3f}" if len(values) > 1 else "")
        fig.text(0.758, y, display, color=c, fontsize=14, weight="bold", va="center")
    ax.set_yticks(range(n), [NAMES[m] for m in cfg.models])
    for tick, kind in zip(ax.get_yticklabels(), cfg.models, strict=True):
        tick.set_color(COLORS[kind])
        tick.set_fontweight("bold")
        tick.set_fontsize(13)
    ax.set_ylim(n - 0.5, -0.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=2))
    pad = max(0.10, 0.12 * np.ptp(list(results.values())))
    ax.set_xlim(min(results.values()) - pad, max(results.values()) + pad)
    fig.text(
        0.758,
        0.744,
        "Mean ± SD (pp)" if len(cfg.seeds) > 1 else "Accuracy",
        fontsize=11.8,
        color=GRAY,
    )
    fig.legend(
        [
            Line2D([], [], lw=0, marker="o", color=GRAY, markersize=7),
            Line2D([], [], lw=0, marker="D", color=INK, markersize=8),
        ],
        ["One training seed", "Mean accuracy"],
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.035, 0.022),
        frameon=False,
        fontsize=11,
        labelcolor=GRAY,
    )
    fig.text(0.957, 0.055, "pp = percentage points", fontsize=11, color=GRAY, ha="right")
    _save(fig, out / "comparison.png")


def robustness(cfg: Protocol, rows: list[dict], out: Path):
    lookup = {(r["model"], r["condition"]): float(r["mean_pct"]) for r in rows}
    values = np.array([[lookup[k, c] for c in CONDITIONS] for k in cfg.models])
    fig = plt.figure(figsize=(12.4, 5.5))
    ax = fig.add_axes([0.19, 0.16, 0.77, 0.53])
    _header(
        fig,
        "Accuracy under input corruptions",
        f"Mean across {len(cfg.seeds)} seed{'s' if len(cfg.seeds) != 1 else ''}   ·   same {cfg.test_size:,} images and same random transformations for all models",
    )
    cmap = LinearSegmentedColormap.from_list("mint", ["#eef5f8", "#b6dfd8", "#00796b"])
    low, high = values.min(), values.max()
    ax.imshow(values, aspect="auto", cmap=cmap, vmin=low, vmax=high)
    for (i, j), val in np.ndenumerate(values):
        color = "white" if val > low + 0.81 * (high - low) else INK
        ax.text(j, i, f"{val:.2f}%", color=color, ha="center", va="center", size=14, weight="bold")
    ax.set_yticks(range(len(cfg.models)), [NAMES[k] for k in cfg.models])
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", which="major", length=0, pad=10, labelsize=12, colors=INK)
    ax.set_xticks(np.arange(0.5, values.shape[1]), minor=True)
    ax.set_yticks(np.arange(0.5, values.shape[0]), minor=True)
    ax.grid(which="minor", lw=3, color="white")
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(
        0.04,
        0.061,
        "Darker cells indicate higher accuracy within this table. Each corruption uses one fixed draw per image.",
        color=GRAY,
        fontsize=11.3,
    )
    _save(fig, out / "robustness.png")


def confusion(cfg: Protocol, matrices: dict, out: Path):
    n = len(cfg.models)
    fig = plt.figure(figsize=(13, 5.3))
    _header(
        fig,
        "Which digits are confused?",
        "Off-diagonal counts pooled across seeds on clean images. Rows are true digits and columns are predictions.",
    )
    arrays = []
    for kind in cfg.models:
        counts = np.sum([np.array(matrices[f"{kind}-{s}"]) for s in cfg.seeds], axis=0)
        np.fill_diagonal(counts, 0)
        arrays.append(counts)
    high = max(1, int(np.max(arrays)))
    cmap = LinearSegmentedColormap.from_list("ink", ["#ebf2f6", "#006c61"])
    for i, (kind, counts) in enumerate(zip(cfg.models, arrays, strict=True)):
        width = 0.94 / n
        ax = fig.add_axes([0.05 + width * i, 0.18, width - 0.033, 0.50])
        ax.imshow(counts, vmin=0, vmax=high, cmap=cmap)
        ax.set_title(NAMES[kind], weight="bold", fontsize=13, color=COLORS[kind], pad=12)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.tick_params(length=0, labelsize=10, colors=GRAY)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (r, c), val in np.ndenumerate(counts):
            if val and val >= high * 0.45:
                ax.text(
                    c,
                    r,
                    str(int(val)),
                    ha="center",
                    va="center",
                    size=9.5,
                    color="white" if val >= high * 0.65 else INK,
                )
    fig.text(
        0.04,
        0.055,
        f"Common scale from 0 to {high}. The same test images recur across training seeds. Only larger counts are labeled.",
        color=GRAY,
        fontsize=11.3,
    )
    _save(fig, out / "confusion.png")


def plot_run(run: Path, out: Path):
    verify(run)
    cfg = Protocol.read(run / "protocol.json")
    out.mkdir(exist_ok=True, parents=True)
    learning(cfg, read_table(run / "history.csv"), out)
    comparison(cfg, read_table(run / "test.csv"), out)
    robustness(cfg, read_table(run / "summary.csv"), out)
    confusion(cfg, json.loads((run / "confusion.json").read_text(encoding="utf-8")), out)
