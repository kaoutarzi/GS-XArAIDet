"""
Helpers for correctly rendering Arabic text in matplotlib plots.
"""

import textwrap
import matplotlib.pyplot as plt
import arabic_reshaper
from bidi.algorithm import get_display


def ar_text(txt):
    """Reshape Arabic text for correct right-to-left plotting."""
    if not isinstance(txt, str):
        txt = str(txt)
    try:
        return get_display(arabic_reshaper.reshape(txt))
    except Exception:
        return txt


def wrap_arabic_text(txt, width=22):
    txt = ar_text(txt)
    return "\n".join(textwrap.wrap(txt, width=width))


def ensure_plot_font():
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


ensure_plot_font()
