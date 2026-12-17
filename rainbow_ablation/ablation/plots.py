"""Charts of the ablation, in the same dark style as the videos."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config, theme  # noqa: E402


def _axes(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=120, facecolor=theme.BACKGROUND)
    ax.set_facecolor(theme.BACKGROUND)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#2a3550")
    ax.tick_params(colors=theme.TEXT_DIM, labelsize=9)
    ax.grid(axis="y", color="#1a2236", lw=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor=theme.BACKGROUND)
    plt.close(fig)
    return path


def finals(results, key="success"):
    """{label: per-seed final values (%)}"""
    return {label: np.array([curve[-1][key] * 100 for curve in runs.values()]) for label, runs in results.items()}


def ladder(results, path):
    """Final success after each added piece: bars for the mean, dots for seeds, the change from the step before."""
    fig, ax = _axes(9, 4.2)
    vals = finals(results)
    labels = list(vals)
    prev = None
    for k, label in enumerate(labels):
        v = vals[label]
        color = config.COLORS[k]
        ax.bar(k, v.mean(), width=0.62, color=color, alpha=0.85)
        ax.scatter(np.full(len(v), k) + np.linspace(-0.12, 0.12, len(v)), v, s=16, color=theme.TEXT, zorder=3,
                   linewidths=0)
        ax.text(k, max(v.max(), v.mean()) + 2.5, f"{v.mean():.0f}%", ha="center", color=theme.TEXT, fontsize=11,
                fontweight="bold")
        if prev is not None:
            d = v.mean() - prev
            ax.text(k, max(v.max(), v.mean()) + 8, f"{d:+.0f}", ha="center", color=theme.TEXT_DIM, fontsize=9)
        prev = v.mean()
    ax.set_xticks(range(len(labels)), labels, color=theme.TEXT, fontsize=9.5)
    ax.tick_params(axis="x", length=0)
    top = max(v.max() for v in vals.values())
    ax.set_ylim(0, max(50, top + 15))
    ax.set_ylabel("robots reaching the goal (%)", color=theme.TEXT_DIM)
    ax.set_title(f"Adding Rainbow's pieces one at a time ({config.STEPS / 1e6:.1f}M steps each, unseen mazes; "
                 f"dots: seeds)", color=theme.TEXT, fontsize=11, loc="left")
    return _save(fig, path)


def outcomes(results, path):
    """Where the robots end up: reached, crashed, out of time; stacked per variant (mean over seeds)."""
    fig, ax = _axes(9, 3.6)
    labels = list(results)
    parts = [("success", "reached the goal", "#2a9d8f"), ("crashed", "crashed", theme.CRASH),
             ("timed_out", "ran out of time", "#5c6b85")]
    left = np.zeros(len(labels))
    for key, name, color in parts:
        v = np.array([finals(results, key)[lab].mean() for lab in labels])
        ax.barh(range(len(labels)), v, left=left, color=color, height=0.62, label=name,
                edgecolor=theme.BACKGROUND, lw=1.5)
        for i, (x, w) in enumerate(zip(left, v)):
            if w >= 7:
                ax.text(x + w / 2, i, f"{w:.0f}%", ha="center", va="center", color=theme.TEXT, fontsize=9)
        left += v
    ax.set_yticks(range(len(labels)), labels, color=theme.TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.grid(axis="x", color="#1a2236", lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("robots (%)", color=theme.TEXT_DIM)
    ax.legend(frameon=False, labelcolor=theme.TEXT, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    return _save(fig, path)


def cost(results, path):
    """Training time of each variant for the same number of steps (mean over seeds)."""
    fig, ax = _axes(9, 3.2)
    labels = list(results)
    secs = [np.mean([curve[-1]["seconds"] for curve in results[lab].values()]) for lab in labels]
    for k, s in enumerate(secs):
        ax.bar(k, s, width=0.62, color=config.COLORS[k], alpha=0.85)
        ax.text(k, s + max(secs) * 0.03, f"{s:.0f} s", ha="center", color=theme.TEXT, fontsize=10)
    ax.set_xticks(range(len(labels)), labels, color=theme.TEXT, fontsize=9.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(secs) * 1.2)
    ax.set_ylabel("training time (s)", color=theme.TEXT_DIM)
    ax.set_title(f"What each piece costs: time for the same {config.STEPS / 1e6:.1f}M steps", color=theme.TEXT,
                 fontsize=11, loc="left")
    return _save(fig, path)


def learning_curves(results, path):
    """Success on unseen mazes against environment steps: mean over seeds."""
    fig, ax = _axes(9, 4.2)
    ax.grid(color="#1a2236", lw=0.8)
    for k, (label, runs) in enumerate(results.items()):
        xs = np.array([[p["steps"] for p in c] for c in runs.values()]).mean(0) / 1e6
        ys = np.array([[p["success"] * 100 for p in c] for c in runs.values()])
        ax.plot(xs, ys.mean(0), color=config.COLORS[k], lw=2.2 if k in (0, len(results) - 1) else 1.4, label=label)
    ax.set_xlabel("environment steps (millions)", color=theme.TEXT_DIM)
    ax.set_ylabel("robots reaching the goal (%)", color=theme.TEXT_DIM)
    ax.set_ylim(0, None)
    ax.set_title("Learning curves (mean of seeds)", color=theme.TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, labelcolor=theme.TEXT, fontsize=9, loc="upper left")
    return _save(fig, path)
