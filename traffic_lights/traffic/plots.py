"""Charts of the traffic experiment, in the same dark style as the video."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .draw import BG, TEXT, TEXT_DIM  # noqa: E402

COLORS = {"Fixed timer": "#8a97ad", "Queue rule": "#4cc9f0", "Learned (PPO)": "#ff9f1c"}


def _axes(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=120, facecolor=BG)
    ax.set_facecolor(BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#2a3550")
    ax.tick_params(colors=TEXT_DIM, labelsize=9)
    ax.grid(color="#1a2236", lw=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


def waits(final, path):
    """Average wait per car for each controller (bars), with the spread over test episodes (dots)."""
    fig, ax = _axes(8, 3.8)
    ax.grid(axis="x", visible=False)
    rng = np.random.default_rng(0)
    for k, (name, per_episode) in enumerate(final.items()):
        v = np.asarray(per_episode)
        ax.bar(k, v.mean(), width=0.55, color=COLORS[name], alpha=0.85)
        ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=5, color=TEXT, alpha=0.35, linewidths=0, zorder=3)
        ax.text(k, v.mean() + 0.6, f"{v.mean():.1f} s", ha="center", color=TEXT, fontsize=12, fontweight="bold")
    ax.set_xticks(range(len(final)), list(final), color=TEXT)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, None)
    ax.set_ylabel("seconds waited per car", color=TEXT_DIM)
    ax.set_title("Average wait per car (dots: test episodes of 10 minutes)", color=TEXT, fontsize=12, loc="left")
    return _save(fig, path)


def learning_curve(results, reference, path):
    """The learned controller's average wait as it trains (each seed and the mean), against the hand-written ones."""
    fig, ax = _axes(8, 4)
    runs = list(results.values())
    xs = np.array([[p["steps"] for p in c] for c in runs]).mean(0) / 1e6
    ys = np.array([[p["mean_wait"] for p in c] for c in runs])
    for y in ys:
        ax.plot(xs, y, color=COLORS["Learned (PPO)"], lw=0.8, alpha=0.4)
    ax.plot(xs, ys.mean(0), color=COLORS["Learned (PPO)"], lw=2.4, label=f"Learned (PPO), mean of {len(runs)} seeds")
    for name, value in reference.items():
        ax.axhline(value, color=COLORS[name], lw=1.6, ls="--", label=name)
    # an untrained controller that never switches makes waits explode (hundreds of seconds): keep the scale readable
    ax.set_ylim(0, max(reference.values()) * 2)
    ax.set_xlim(0, None)
    ax.set_xlabel("environment steps of training (millions)", color=TEXT_DIM)
    ax.set_ylabel("seconds waited per car", color=TEXT_DIM)
    ax.set_title("Learning to run the lights (lower is better)", color=TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=9, loc="upper right")
    return _save(fig, path)
