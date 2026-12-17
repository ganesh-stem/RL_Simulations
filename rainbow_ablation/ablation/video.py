"""Full-length MP4 video of the six variants: every step, in full HD.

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


def ladder_video(scenes, path, robots=range(12), title="From DQN to Rainbow, one piece at a time"):
    """Six variants side by side (3 x 2 grid, 1920 x 1080); scenes is a list of mazes, each a list of Recordings
    (one per variant, in ladder order) made in that maze, played one after another."""
    fig = plt.figure(figsize=(16, 9), dpi=DPI, facecolor=theme.BACKGROUND)
    with _writer(fig, path) as send:
        for k, recs in enumerate(scenes):
            fig.clf()
            fig.text(0.5, 0.968, f"{title}   (Maze {k + 1} of {len(scenes)})", ha="center", va="center",
                     color=theme.TEXT, fontsize=17, family=theme.FONT)
            panels = []
            for i, rec in enumerate(recs):
                r, c = divmod(i, 3)
                w, h, top = 1 / 3, 0.935 / 2, 0.935
                ax = fig.add_axes([c * w + 0.004, top - (r + 1) * h + 0.004, w - 0.008, h - 0.008])
                panels.append(Panel(ax, rec, robots, title=f"{i + 1}  {rec.label}"))
            for t in _timeline(max(p.rec.steps for p in panels)):
                for p in panels:
                    p.show(t)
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
