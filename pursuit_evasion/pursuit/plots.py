"""Charts of the pursuit experiment, in the same dark style as the video."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import theme  # noqa: E402

LEARNED = "Learned team (PPO)"
NAIVE = "Naive team"


def _axes(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=120, facecolor=theme.BACKGROUND)
    ax.set_facecolor(theme.BACKGROUND)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#2a3550")
    ax.tick_params(colors=theme.TEXT_DIM, labelsize=9)
    ax.grid(color="#1a2236", lw=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor=theme.BACKGROUND)
    plt.close(fig)
    return path


def learning_curve(results, naive, path):
    """Capture rate of the learned team as it trains (each seed, and the mean), against the naive team's."""
    fig, ax = _axes(8, 4)
    color = theme.TEAM_COLORS[LEARNED]
    runs = list(results.values())
    xs = np.array([[p["steps"] for p in c] for c in runs]).mean(0) / 1e6
    ys = np.array([[p["captured"] * 100 for p in c] for c in runs])
    for y in ys:
        ax.plot(xs, y, color=color, lw=0.8, alpha=0.4)
    ax.plot(xs, ys.mean(0), color=color, lw=2.4, label=f"{LEARNED}, mean of {len(runs)} seeds")
    ax.axhline(naive["captured"] * 100, color=theme.TEAM_COLORS[NAIVE], lw=1.6, ls="--",
               label=f"{NAIVE} (runs straight at the evader)")
    ax.set_ylim(0, 105)
    ax.set_xlim(0, None)
    ax.set_xlabel("chaser steps of training (millions)", color=theme.TEXT_DIM)
    ax.set_ylabel("episodes with a capture (%)", color=theme.TEXT_DIM)
    ax.set_title("Learning to catch a faster evader", color=theme.TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, labelcolor=theme.TEXT, fontsize=9, loc="lower right")
    return _save(fig, path)


def capture_times(times, path):
    """When the captures happen: share of episodes caught by each second, for both teams (higher, sooner is
    better). times: {team: (captured bool array, steps array)}"""
    fig, ax = _axes(8, 4)
    grid = np.linspace(0, 30, 301)
    for team, (captured, seconds) in times.items():
        caught_by = [(captured & (seconds <= g)).mean() * 100 for g in grid]
        ax.plot(grid, caught_by, color=theme.TEAM_COLORS[team], lw=2.2, label=team)
        ax.text(30.3, caught_by[-1], f"{caught_by[-1]:.0f}%", color=theme.TEXT, fontsize=10, va="center")
    ax.set_xlim(0, 33)
    ax.set_ylim(0, 105)
    ax.set_xlabel("seconds into the episode", color=theme.TEXT_DIM)
    ax.set_ylabel("evaders caught so far (%)", color=theme.TEXT_DIM)
    ax.set_title("How fast each team catches the evader", color=theme.TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, labelcolor=theme.TEXT, fontsize=9, loc="lower right")
    return _save(fig, path)
