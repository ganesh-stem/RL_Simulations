"""The four agents' crowds side by side (2 x 2): a full-HD MP4 and a small GIF preview.

The MP4 needs an ffmpeg program: the FFMPEG environment variable, ffmpeg on the PATH, or the imageio-ffmpeg package."""
import os
import shutil
import subprocess

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from . import theme  # noqa: E402
from .board import Board  # noqa: E402

TITLE = "The short way along the lava, or the long safe way? Wind gusts push walkers down"


def _figure(recs, width, height, dpi, title=TITLE, fontsize=17):
    fig = plt.figure(figsize=(width, height), dpi=dpi, facecolor=theme.BACKGROUND)
    fig.text(0.5, 0.965, title, ha="center", va="center", color=theme.TEXT, fontsize=fontsize, family=theme.FONT)
    boards = []
    for i, rec in enumerate(recs):
        r, c = divmod(i, 2)
        ax = fig.add_axes([0.02 + c * 0.49, 0.47 - r * 0.46, 0.47, 0.45])
        boards.append(Board(ax, rec, theme.AGENT_COLORS[rec.label], rec.label))
    return fig, boards


def save_mp4(recs, path, fps=30, hold=45):
    fig, boards = _figure(recs, 16, 9, 120)
    frames = max(b.frames() for b in boards)
    with _writer(fig, path, fps) as send:
        for f in list(range(frames)) + [frames - 1] * hold:
            for b in boards:
                b.show(f)
            send(fig)
    plt.close(fig)
    return path


def save_gif(recs, path, steps=90, every=2, fps=15):
    """The first `steps` steps, smaller and at a lower frame rate."""
    fig, boards = _figure(recs, 10, 5.6, 80, fontsize=12)
    frames = []
    for f in range(0, min(steps * 4, boards[0].frames()), every):
        for b in boards:
            b.show(f)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
    palette = frames[len(frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [fr.quantize(palette=palette, dither=Image.Dither.NONE) for fr in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True, disposal=1)
    return path


def still(recs, path, frame):
    fig, boards = _figure(recs, 16, 9, 120)
    for f in range(frame + 1):          # boards accumulate visits frame by frame
        for b in boards:
            b.show(f)
    fig.savefig(path, facecolor=theme.BACKGROUND)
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
