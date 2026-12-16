"""Charts of the comparison, in the same dark style as the animations."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import theme  # noqa: E402


def _style(ax):
    ax.set_facecolor(theme.BACKGROUND)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#2a3550")
    ax.tick_params(colors=theme.TEXT_DIM, labelsize=9)
    ax.grid(color="#1a2236", lw=0.8)
    ax.set_axisbelow(True)


def _figure(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=120, facecolor=theme.BACKGROUND)
    _style(ax)
    return fig, ax


def learning_curves(results, path, x="seconds"):
    """Success rate on unseen mazes against training time (or steps): the mean over seeds, with the range shaded."""
    fig, ax = _figure(8, 4.2)
    for label, runs in results.items():
        color = theme.ALGORITHM_COLORS.get(label, theme.TEXT)
        xs = np.array([[p[x] for p in curve] for curve in runs.values()])
        ys = np.array([[p["success"] * 100 for p in curve] for curve in runs.values()])
        mx = xs.mean(0)
        ax.fill_between(mx, ys.min(0), ys.max(0), color=color, alpha=0.15, lw=0)
        ax.plot(mx, ys.mean(0), color=color, lw=2, label=label)
    ax.set_xlabel("training time (seconds)" if x == "seconds" else "environment steps", color=theme.TEXT_DIM)
    ax.set_ylabel("robots reaching the goal (%)", color=theme.TEXT_DIM)
    ax.set_ylim(0, 100)
    ax.set_title("Learning to cross unseen mazes", color=theme.TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, labelcolor=theme.TEXT, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, facecolor=theme.BACKGROUND)
    plt.close(fig)
    return path


def final_scores(results, path):
    """Final success rate per algorithm: one dot per seed, a bar for the mean."""
    fig, ax = _figure(8, 3.6)
    labels = list(results)
    for k, label in enumerate(labels):
        color = theme.ALGORITHM_COLORS.get(label, theme.TEXT)
        finals = np.array([curve[-1]["success"] * 100 for curve in results[label].values()])
        ax.bar(k, finals.mean(), width=0.6, color=color, alpha=0.35, edgecolor=color, lw=1.5)
        ax.scatter(np.full(len(finals), k) + np.linspace(-0.12, 0.12, len(finals)), finals, s=28, color=color,
                   edgecolor=theme.BACKGROUND, zorder=3)
        ax.text(k, finals.mean() + 3, f"{finals.mean():.0f}%", ha="center", color=theme.TEXT, fontsize=10)
    ax.set_xticks(range(len(labels)), labels, color=theme.TEXT)
    ax.set_ylabel("robots reaching the goal (%)", color=theme.TEXT_DIM)
    ax.set_ylim(0, 105)
    ax.set_title("After training: success on unseen mazes (dots: seeds)", color=theme.TEXT, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=theme.BACKGROUND)
    plt.close(fig)
    return path
