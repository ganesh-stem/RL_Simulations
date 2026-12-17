"""Full-length MP4 videos: every step, in full HD.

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
HOLD = 45                  # frames kept still at the end of each scene (1.5 s)
DPI = 120


def grid_video(scenes, row_titles, path, robots=range(12),
               title="One agent per row, four kinds of map it has never seen"):
    """Rows of recordings played together (1920 x 1080), one scene after another. scenes[k][r][c] is the
    Recording of row r (an agent) on column c (a map type) in scene k (a set of maps)."""
    fig = plt.figure(figsize=(16, 9), dpi=DPI, facecolor=theme.BACKGROUND)
    left, top, bottom = 0.075, 0.935, 0.01
    with _writer(fig, path) as send:
        for k, rows in enumerate(scenes):
            fig.clf()
            n_rows, n_cols = len(rows), len(rows[0])
            fig.text(0.5, 0.968, f"{title}   (Set {k + 1} of {len(scenes)})", ha="center", va="center",
                     color=theme.TEXT, fontsize=17, family=theme.FONT)
            h = (top - bottom) / n_rows
            w = (1 - left - 0.005) / n_cols
            panels = []
            for r, (recs, rt) in enumerate(zip(rows, row_titles)):
                fig.text(left / 2, top - (r + 0.5) * h, rt, ha="center", va="center", rotation=90,
                         color=theme.TEXT, fontsize=14, fontweight="bold", family=theme.FONT)
                for c, rec in enumerate(recs):
                    ax = fig.add_axes([left + c * w + 0.003, top - (r + 1) * h + 0.004, w - 0.006, h - 0.008])
                    panels.append(Panel(ax, rec, robots))
            for t in _timeline(max(p.rec.steps for p in panels)):
                for p in panels:
                    p.show(t)
                send(fig)
    plt.close(fig)
    return path


def tour_video(recs, path, robots=range(12)):
    """One agent on one map of each type, played one after another (1080 x 1080)."""
    fig = plt.figure(figsize=(9, 9), dpi=DPI, facecolor=theme.BACKGROUND)
    with _writer(fig, path) as send:
        for rec in recs:
            fig.clf()
            panel = Panel(fig.add_axes([0.01, 0.01, 0.98, 0.98]), rec, robots)
            for t in _timeline(rec.steps):
                panel.show(t)
                send(fig)
    plt.close(fig)
    return path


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
