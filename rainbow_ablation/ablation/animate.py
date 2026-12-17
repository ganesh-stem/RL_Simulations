"""Writing recordings as GIF animations: one algorithm, or several side by side on the same maze."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from . import theme  # noqa: E402
from .draw import Panel  # noqa: E402


def save_gif(recordings, path, robots=range(8), columns=None, every=2, hold=20, panel_inches=4.2, dpi=80,
             title=None, fps=20):
    """Animate recordings (one panel each) into a GIF.

    robots: which robots to draw; every: keep one frame in this many steps; hold: extra frames at the end."""
    n = len(recordings)
    columns = columns or n
    rows = int(np.ceil(n / columns))
    top = 0.5 if title else 0.0
    fig = plt.figure(figsize=(panel_inches * columns, panel_inches * rows + top), dpi=dpi,
                     facecolor=theme.BACKGROUND)
    panels = []
    for k, rec in enumerate(recordings):
        ax = fig.add_axes(_cell(k, columns, rows, top / (panel_inches * rows + top)))
        panels.append(Panel(ax, rec, robots))
    if title:
        fig.text(0.5, 1 - 0.5 * top / (panel_inches * rows + top), title, ha="center", va="center",
                 color=theme.TEXT, fontsize=14, family=theme.FONT)
    last = max(r.steps for r in recordings)
    frames = []
    for t in list(range(0, last + 1, every)) + [last] * hold:
        for p in panels:
            p.show(t)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
    _write(frames, path, fps)
    return path


def save_still(recordings, path, t, robots=range(8), columns=None, panel_inches=4.2, dpi=110):
    """One frame (step t) of the recordings as a PNG."""
    n = len(recordings)
    columns = columns or n
    rows = int(np.ceil(n / columns))
    fig = plt.figure(figsize=(panel_inches * columns, panel_inches * rows), dpi=dpi, facecolor=theme.BACKGROUND)
    for k, rec in enumerate(recordings):
        Panel(fig.add_axes(_cell(k, columns, rows, 0.0)), rec, robots).show(t)
    fig.savefig(path, facecolor=theme.BACKGROUND)
    plt.close(fig)
    return path


def _cell(k, columns, rows, top_frac):
    """Axes rectangle of panel k, with a small gap between panels."""
    r, c = divmod(k, columns)
    gap = 0.008
    w = 1 / columns
    h = (1 - top_frac) / rows
    return [c * w + gap, (rows - 1 - r) * h + gap, w - 2 * gap, h - 2 * gap]


def _write(frames, path, fps):
    """One shared 128-colour palette keeps colours steady between frames and the file small."""
    palette = frames[len(frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(path, save_all=True, append_images=quantized[1:], duration=int(1000 / fps), loop=0,
                      optimize=True, disposal=1)
