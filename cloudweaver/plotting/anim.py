"""Animated figures: matplotlib figures to GIF frames."""
import numpy as np
from PIL import Image


def fig_to_pil(fig):
    """A matplotlib figure -> an RGB PIL image (size fixed by figsize * dpi)."""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[..., :3].copy())


def save_gif(frames, path, duration=200):
    """PIL frames -> a looping GIF at `path`, `duration` ms per frame."""
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, duration=duration)


