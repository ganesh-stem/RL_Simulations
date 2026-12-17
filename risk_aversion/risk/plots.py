"""Charts of the risk experiment, in the same dark style as the video."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import theme  # noqa: E402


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


def _final(results, key):
    return {label: np.array([curve[-1][key] for curve in runs.values()]) for label, runs in results.items()}


def routes(results, path):
    """Share of test episodes on the edge route, per agent: bars for the mean, dots for seeds."""
    fig, ax = _axes(8, 3.6)
    ax.grid(axis="x", visible=False)
    edge = _final(results, "edge")
    for k, (label, v) in enumerate(edge.items()):
        color = theme.AGENT_COLORS[label]
        ax.bar(k, v.mean() * 100, width=0.6, color=color, alpha=0.85)
        ax.scatter(np.full(len(v), k) + np.linspace(-0.15, 0.15, len(v)), v * 100, s=16, color=theme.TEXT,
                   zorder=3, linewidths=0)
        ax.text(k, v.mean() * 100 + 4, f"{v.mean() * 100:.0f}%", ha="center", color=theme.TEXT, fontsize=11)
        # a seed that falls in every episode never runs the edge: it jumps into the lava at the start
        xs = np.full(len(v), k) + np.linspace(-0.15, 0.15, len(v))
        for x, f in zip(xs, _final(results, "fell")[label]):
            if f > 0.99:
                ax.annotate("jumps into the lava\nat the start", (x, 100), xytext=(0, -34),
                            textcoords="offset points", ha="center", color=theme.TEXT_DIM, fontsize=8,
                            arrowprops=dict(arrowstyle="-", color=theme.TEXT_DIM, lw=0.6))
    ax.set_xticks(range(len(edge)), list(edge), color=theme.TEXT)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("episodes on the edge route (%)", color=theme.TEXT_DIM)
    ax.set_title("Which route does each agent take? (dots: seeds)", color=theme.TEXT, fontsize=12, loc="left")
    return _save(fig, path)


def risk_return(results, reference, path):
    """Each trained agent (one dot per seed) by its average return and the average of its worst 25% of episodes,
    with the two scripted routes for reference. Up and right is better."""
    fig, ax = _axes(8, 5)
    markers = dict(zip(results, "osD^v"))
    for label in results:
        m = _final(results, "mean_return")[label]
        w = _final(results, "cvar25")[label]
        ax.scatter(m, w, s=90, facecolor="none", edgecolor=theme.AGENT_COLORS[label], lw=1.8, label=label,
                   marker=markers[label], zorder=3)
        for mm, ww, f in zip(m, w, _final(results, "fell")[label]):
            if f > 0.99:
                ax.annotate("jumps into the lava at the start", (mm, ww), xytext=(14, 0), textcoords="offset points",
                            va="center", color=theme.TEXT_DIM, fontsize=9)
    for name, r in reference.items():
        ax.scatter(r["mean_return"], r["cvar25"], s=260, facecolor="none", edgecolor=theme.TEXT_DIM, lw=1.4,
                   zorder=2)
        ax.annotate(f"always {name}", (r["mean_return"], r["cvar25"]), xytext=(12, -4), textcoords="offset points",
                    color=theme.TEXT_DIM, fontsize=9)
    ax.set_xlabel("average return  (higher is better)", color=theme.TEXT_DIM)
    ax.set_ylabel("average of the worst 25% of episodes", color=theme.TEXT_DIM)
    ax.set_title("Average outcome versus bad-day outcome (dots: seeds)", color=theme.TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, labelcolor=theme.TEXT, fontsize=9, loc="lower left")
    return _save(fig, path)
