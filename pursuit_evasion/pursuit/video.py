"""The naive team and the learned team side by side on the same arenas: a full-HD MP4 and a small GIF preview.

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
from .draw import ArenaPanel  # noqa: E402

TITLE = "Catching an evader that is faster than any single chaser"
HOLD = 30                  # frames after both episodes end


def _figure(teams, width, height, dpi, fontsize):
    fig = plt.figure(figsize=(width, height), dpi=dpi, facecolor=theme.BACKGROUND)
    fig.text(0.5, 0.962, TITLE, ha="center", va="center", color=theme.TEXT, fontsize=fontsize, family=theme.FONT)
    tally = fig.text(0.5, 0.915, "", ha="center", va="center", color=theme.TEXT_DIM, fontsize=fontsize * 0.7,
                     family=theme.FONT)
    panels = [ArenaPanel(fig.add_axes([0.03 + k * 0.49, 0.01, 0.45, 0.88]), name) for k, name in enumerate(teams)]
    return fig, panels, tally


def _frames(teams, episodes, panels, tally, every=1):
    """Yield once per frame after drawing it: every episode of both teams, one pair after another."""
    names = list(teams)
    caught = {n: 0 for n in names}
    for k in range(episodes):
        eps = [teams[n][k] for n in names]
        for p, ep in zip(panels, eps):
            p.set_episode(ep)
        last = max(ep.steps for ep in eps)
        for t in list(range(0, last + 1, every)) + [last] * (HOLD // every):
            for p, ep, n in zip(panels, eps, names):
                p.show(t)
                p.burst_at(t - ep.steps if ep.captured and t >= ep.steps else None)
            done = {n: caught[n] + (ep.captured and t >= ep.steps) for n, ep in zip(names, eps)}
            tally.set_text(f"episode {k + 1} of {episodes}      " +
                           "      ".join(f"{n}: caught {done[n]} of {k + (t >= ep.steps)}"
                                         for n, ep in zip(names, eps)))
            yield
        for n, ep in zip(names, eps):
            caught[n] += ep.captured


def save_mp4(teams, path, fps=30):
    episodes = min(len(v) for v in teams.values())
    fig, panels, tally = _figure(teams, 16, 9, 120, 19)
    with _writer(fig, path, fps) as send:
        for _ in _frames(teams, episodes, panels, tally):
            send(fig)
    plt.close(fig)
    return path


def save_gif(teams, path, episodes=2, fps=15):
    fig, panels, tally = _figure(teams, 9, 5.2, 80, 13)
    frames = []
    for _ in _frames(teams, episodes, panels, tally, every=2):
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
    palette = frames[len(frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [fr.quantize(palette=palette, dither=Image.Dither.NONE) for fr in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True, disposal=1)
    return path


def still(teams, path, episode=0, t=40):
    fig, panels, tally = _figure(teams, 16, 9, 120, 19)
    for p, eps in zip(panels, teams.values()):
        p.set_episode(eps[episode])
        p.show(t)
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
