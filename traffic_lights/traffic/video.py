"""Three controllers on the same traffic (2 x 2 grid: three intersections and a live chart): full-HD MP4, GIF
preview and a still. The MP4 needs an ffmpeg program: the FFMPEG environment variable, ffmpeg on the PATH, or the
imageio-ffmpeg package."""
import os
import shutil
import subprocess

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from . import config as C  # noqa: E402
from .draw import BG, TEXT, TEXT_DIM, Panel  # noqa: E402

TITLE = "The same 10 minutes of traffic, three ways to run the lights"
COLORS = {"Fixed timer": "#8a97ad", "Queue rule": "#4cc9f0", "Learned (PPO)": "#ff9f1c"}
SUBSTEPS = 3               # frames per simulated second: at 30 fps the 10 minutes play in 60 s (10x speed)


class LiveChart:
    """Cars waiting right now, for each controller, as the episode plays."""

    def __init__(self, ax, runs):
        self.runs = runs
        ax.set_facecolor(BG)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#2a3550")
        ax.tick_params(colors=TEXT_DIM, labelsize=9)
        ax.grid(color="#1a2236", lw=0.8)
        ax.set_xlim(0, C.EPISODE_STEPS / 60)
        top = max(max(f.waiting for f in frames) for frames in runs.values())
        ax.set_ylim(0, top * 1.1 + 1)
        ax.set_xlabel("minutes", color=TEXT_DIM, fontsize=10)
        ax.set_title("Cars waiting right now", color=TEXT, fontsize=13, loc="left")
        for k in range(1, 3):
            ax.axvline(k * C.PERIOD / 60, color="#2a3550", lw=1, ls=":")
        self.lines = {n: ax.plot([], [], color=COLORS[n], lw=1.8, label=n)[0] for n in runs}
        ax.legend(frameon=False, labelcolor=TEXT, fontsize=10, loc="upper right")

    def show(self, step):
        for n, frames in self.runs.items():
            ys = [f.waiting for f in frames[:step + 1]]
            self.lines[n].set_data(np.arange(len(ys)) / 60, ys)


def _figure(runs, width, height, dpi, fontsize):
    fig = plt.figure(figsize=(width, height), dpi=dpi, facecolor=BG)
    fig.text(0.5, 0.968, TITLE, ha="center", va="center", color=TEXT, fontsize=fontsize)
    cells = [[0.005, 0.475, 0.49, 0.47], [0.505, 0.475, 0.49, 0.47], [0.005, 0.0, 0.49, 0.47]]
    panels = [Panel(fig.add_axes(c), name) for c, name in zip(cells, runs)]
    chart = LiveChart(fig.add_axes([0.56, 0.07, 0.41, 0.33]), runs)
    return fig, panels, chart


def _frames(runs, panels, chart, every_step=1, substeps=SUBSTEPS, last=None):
    names = list(runs)
    steps = min(len(runs[n]) for n in names) - 1 if last is None else last
    for t in range(1, steps + 1, every_step):
        for sub in range(substeps):
            f = (sub + 1) / substeps
            for p, n in zip(panels, names):
                p.show(runs[n][t], f)
            chart.show(t)
            yield


def save_mp4(runs, path, fps=30):
    fig, panels, chart = _figure(runs, 16, 9, 120, 19)
    with _writer(fig, path, fps) as send:
        for _ in _frames(runs, panels, chart):
            send(fig)
        for _ in range(45):
            send(fig)
    plt.close(fig)
    return path


def save_gif(runs, path, seconds=90, fps=12):
    """The first `seconds` simulated seconds, one frame per second."""
    fig, panels, chart = _figure(runs, 10, 5.6, 80, 12)
    frames = []
    for _ in _frames(runs, panels, chart, substeps=1, last=seconds):
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
    palette = frames[len(frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [fr.quantize(palette=palette, dither=Image.Dither.NONE) for fr in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True, disposal=1)
    return path


def still(runs, path, step):
    fig, panels, chart = _figure(runs, 16, 9, 120, 19)
    for p, n in zip(panels, runs):
        p.show(runs[n][step], 1.0)
    chart.show(step)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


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

    def __init__(self, fig, path, fps):
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        # a relative path, so that a Windows ffmpeg.exe called from WSL finds it too
        self.proc = subprocess.Popen(
            [_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "slow",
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
