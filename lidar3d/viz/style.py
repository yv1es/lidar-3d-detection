import numpy as np
from matplotlib.colors import LinearSegmentedColormap

BACKGROUND = "#07090d"
TEXT = "#c9d1d9"
MUTED = "#6e7681"
GT_COLOR = "#3ddc84"
PRED_COLOR = "#ff9f43"

ICE = LinearSegmentedColormap.from_list(
    "ice", ["#0b1a3a", "#14407a", "#1f78b4", "#38b6d8", "#9be7f5", "#f4fbff"]
)


def glow_lines(ax, segments, color, width=1.6, glow=6.0, alpha=1.0, zorder=10):
    """Draw 2D segments (S, 2, 2) as a soft halo plus a crisp core."""
    from matplotlib.collections import LineCollection

    if len(segments) == 0:
        return
    for w, a in ((glow, 0.10), (glow * 0.5, 0.22), (width, 1.0)):
        ax.add_collection(LineCollection(segments, colors=color, linewidths=w, alpha=a * alpha,
                                         capstyle="round", joinstyle="round", zorder=zorder))


def normalize(values, low, high):
    return np.clip((values - low) / (high - low), 0, 1)
