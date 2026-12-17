"""Full-length MP4 videos: every step of every episode, over several unseen mazes, in full HD.

GIFs (animate.py) stay short and small so GitHub can play them inline; these are the long, sharp versions.
Needs an ffmpeg program: the FFMPEG environment variable, ffmpeg on the PATH, or the imageio-ffmpeg package."""
import os
import shutil
import subprocess

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import theme  # noqa: E402
from .draw import Panel  # noqa: E402

FPS = 30
HOLD = 45                  # frames kept still at the end of each maze (1.5 s)
DPI = 120


def algorithm_video(scenes, path, robots=range(12)):
    """One algorithm, one big panel: scenes is a list of Recordings (one per maze), played one after another."""
    fig = plt.figure(figsize=(9, 9), dpi=DPI, facecolor=theme.BACKGROUND)   # 1080 x 1080
    with _writer(fig, path) as send:
        for k, rec in enumerate(scenes):
            fig.clf()
            panel = Panel(fig.add_axes([0.01, 0.01, 0.98, 0.98]), rec, robots,
                          title=f"{rec.label}   Maze {k + 1} of {len(scenes)}")
            for t in _timeline(rec.steps):
                panel.show(t)
                send(fig)
    plt.close(fig)
    return path


def comparison_video(scenes, path, robots=range(12), title="Five algorithms, the same robots, the same unseen maze"):
    """Several algorithms side by side (3 x 2 grid, the last cell a live scoreboard). scenes is a list of mazes,
    each a list of Recordings (one per algorithm) made on that maze."""
    fig = plt.figure(figsize=(16, 9), dpi=DPI, facecolor=theme.BACKGROUND)  # 1920 x 1080
    with _writer(fig, path) as send:
        for k, recs in enumerate(scenes):
            fig.clf()
            fig.text(0.5, 0.965, f"{title}   (Maze {k + 1} of {len(scenes)})", ha="center", va="center",
                     color=theme.TEXT, fontsize=17, family=theme.FONT)
            panels = [Panel(fig.add_axes(_grid(i)), rec, robots) for i, rec in enumerate(recs)]
            board = Scoreboard(fig.add_axes(_grid(5)), recs, robots)
            for t in _timeline(max(r.steps for r in recs)):
                for p in panels:
                    p.show(t)
                board.show(t)
                send(fig)
    plt.close(fig)
    return path


class Scoreboard:
    """Live count per algorithm of robots that reached their goal, crashed, or are still on the way."""

    def __init__(self, ax, recs, robots):
        self.recs, self.robots = recs, list(robots)
        n = len(self.robots)
        ax.set_facecolor(theme.BACKGROUND)
        ax.set_xlim(-0.05, 1.0)
        ax.set_ylim(len(recs) + 0.4, -1.2)
        ax.set_axis_off()
        ax.text(0.0, -0.75, f"{n} robots each".capitalize(), color=theme.TEXT_DIM, fontsize=12, family=theme.FONT)
        self.bars, self.labels = [], []
        for row, rec in enumerate(recs):
            ax.text(0.0, row + 0.05, rec.label, color=theme.TEXT, fontsize=14, fontweight="bold",
                    family=theme.FONT, va="center")
            ax.plot([0.25, 0.25 + 0.7], [row + 0.05] * 2, color=theme.TEXT_DIM, lw=0.6, alpha=0.4)
            reached = ax.barh(row - 0.12, 0, left=0.25, height=0.22, color=theme.ALGORITHM_COLORS.get(rec.label))
            crashed = ax.barh(row + 0.18, 0, left=0.25, height=0.22, color=theme.CRASH)
            self.bars.append((reached[0], crashed[0]))
            self.labels.append(ax.text(0.25, row + 0.5, "", color=theme.TEXT_DIM, fontsize=10, family=theme.FONT,
                                       va="center"))
        self.scale = 0.7 / n

    def show(self, t):
        for rec, (reached, crashed), label in zip(self.recs, self.bars, self.labels):
            s = rec.states[min(t, rec.steps)][self.robots]
            r, c, d = (int(np.sum(s == st)) for st in (theme.REACHED, theme.CRASHED, theme.RUNNING))
            reached.set_width(r * self.scale)
            crashed.set_width(c * self.scale)
            label.set_text(f"Reached {r}    Crashed {c}    On the way {d}")


def _grid(i):
    """Axes rectangle of cell i in a 3 x 2 grid under the title."""
    r, c = divmod(i, 3)
    w, h, top = 1 / 3, 0.92 / 2, 0.92
    return [c * w + 0.006, top - (r + 1) * h + 0.006, w - 0.012, h - 0.012]


def _timeline(steps):
    return list(range(steps + 1)) + [steps] * HOLD


def _ffmpeg():
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
    except ImportError:
        raise RuntimeError("no ffmpeg found: install it, set FFMPEG, or pip install imageio-ffmpeg") from None
    return imageio_ffmpeg.get_ffmpeg_exe()


class _writer:
    """Context manager yielding send(fig), which pipes the figure's current frame to ffmpeg (H.264)."""

    def __init__(self, fig, path):
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        # a relative path, so that a Windows ffmpeg.exe called from WSL finds it too
        self.proc = subprocess.Popen(
            [_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "slow",
             "-movflags", "+faststart", os.path.relpath(path)],
            stdin=subprocess.PIPE)

    def __enter__(self):
        def send(fig):
            fig.canvas.draw()
            self.proc.stdin.write(np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).tobytes())
        return send

    def __exit__(self, *exc):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
