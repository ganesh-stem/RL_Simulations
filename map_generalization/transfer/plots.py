"""Charts of the transfer experiment, in the same dark style as the animations."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config, theme  # noqa: E402

# one hue, dark (0%) to bright (100%)
SEQUENTIAL = LinearSegmentedColormap.from_list("success", ["#0d1730", "#1b4f72", "#2a9d8f", "#8fe3c8"])


def final_matrix(results):
    """(training sets x map types) mean success (%) at the end of training, and the per-seed values."""
    names = list(results)
    per_seed = np.array([[[curve[-1]["tests"][m]["success"] * 100 for m in config.MAP_TYPES]
                          for curve in results[n].values()] for n in names])      # (names, seeds, types)
    return names, per_seed.mean(1), per_seed


def heatmap(results, path):
    """Success of every agent (rows) on every map type (columns), unseen maps; mean over seeds."""
    names, mean, _ = final_matrix(results)
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=120, facecolor=theme.BACKGROUND)
    ax.set_facecolor(theme.BACKGROUND)
    ax.imshow(mean, cmap=SEQUENTIAL, vmin=0, vmax=100, aspect="auto")
    for i in range(len(names)):
        for j in range(len(config.MAP_TYPES)):
            ax.text(j, i, f"{mean[i, j]:.0f}%", ha="center", va="center", fontsize=12, family=theme.FONT,
                    color=theme.BACKGROUND if mean[i, j] > 62 else theme.TEXT,
                    fontweight="bold" if config.TRAINING_SETS[names[i]] == [config.MAP_TYPES[j]] else "normal")
    ax.set_xticks(range(len(config.MAP_TYPES)), [config.MAP_TITLES[m] for m in config.MAP_TYPES], color=theme.TEXT)
    ax.set_yticks(range(len(names)), [f"trained on {n.lower()}" if n != "All four" else "trained on all four"
                                      for n in names], color=theme.TEXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(config.MAP_TYPES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color=theme.BACKGROUND, lw=3)
    ax.tick_params(which="minor", length=0)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_xlabel("tested on unseen maps of type", color=theme.TEXT_DIM, labelpad=8)
    fig.suptitle("Robots reaching their goal (%)", color=theme.TEXT, fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=theme.BACKGROUND)
    plt.close(fig)
    return path


def home_vs_away(results, path):
    """For each specialist: success on its own map type against the mean over the other three; the generalist's
    mean over all four for reference. Dots are seeds."""
    names, _, per_seed = final_matrix(results)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120, facecolor=theme.BACKGROUND)
    ax.set_facecolor(theme.BACKGROUND)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#2a3550")
    ax.tick_params(colors=theme.TEXT_DIM, labelsize=9)
    ax.grid(axis="y", color="#1a2236", lw=0.8)
    ax.set_axisbelow(True)
    for k, n in enumerate(names):
        color = config.COLORS[n]
        own = config.TRAINING_SETS[n]
        if len(own) == 1:
            j = config.MAP_TYPES.index(own[0])
            home = per_seed[k][:, j]
            away = np.delete(per_seed[k], j, axis=1).mean(1)
            bars = [(home, 1.0), (away, 0.35)]
        else:
            bars = [(per_seed[k].mean(1), 0.6)]
        for b, (vals, alpha) in enumerate(bars):
            x = k + (b - (len(bars) - 1) / 2) * 0.36
            ax.bar(x, vals.mean(), width=0.32, color=color, alpha=alpha * 0.85, edgecolor=color, lw=1.2)
            ax.scatter(np.full(len(vals), x), vals, s=14, color=theme.TEXT, zorder=3, linewidths=0)
            ax.text(x, max(vals.max(), vals.mean()) + 3, f"{vals.mean():.0f}%", ha="center", color=theme.TEXT, fontsize=9)
    ax.set_xticks(range(len(names)), [f"trained on\n{n.lower()}" for n in names], color=theme.TEXT, fontsize=9)
    ax.tick_params(axis="x", length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=theme.TEXT_DIM, alpha=0.85, label="on its own map type"),
                       Patch(fc=theme.TEXT_DIM, alpha=0.3, label="on the other three types (mean)")],
              frameon=False, labelcolor=theme.TEXT, fontsize=9, loc="upper right")
    ax.set_ylim(0, 112)
    ax.set_ylabel("robots reaching the goal (%)", color=theme.TEXT_DIM)
    ax.set_title("Own map type versus the others (dots: seeds)", color=theme.TEXT, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=theme.BACKGROUND)
    plt.close(fig)
    return path
