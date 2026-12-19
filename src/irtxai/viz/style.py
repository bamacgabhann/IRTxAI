"""Non-intrusive publication styling and dual-format figure export for ``irtxai.viz``.

Uses a context manager (:func:`use_publication_style`) so importing ``irtxai`` never
mutates global ``matplotlib.rcParams`` behind a user's back.

Compatible with Python >= 3.10.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import matplotlib.pyplot as plt

# IEEE PDF eXpress-safe serif styling (TrueType font embedding via fonttype=42)
PUBLICATION_RC: dict[str, object] = {
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.3,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "figure.titlesize": 11.6,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

# Colorblind-safe qualitative cycle (Okabe-Ito + crisp publication accents)
COLORBLIND_PALETTE: tuple[str, ...] = (
"#1f77b4",  # royal blue
"#17becf",  # cyan
"#2ca02c",  # forest green
"#9467bd",  # purple
"#d62728",  # crimson
"#ff7f0e",  # orange
"#8c564b",  # saddle brown
"#e377c2",  # pink
"#7f7f7f",  # slate gray
"#bcbd22",  # olive
"#0b3c5d",  # deep navy
"#008080",  # teal
"#b2182b",  # dark maroon
"#e6ab02",  # gold
"#66a61e",  # bright lime-green
"#386cb0",  # steel blue
)


@contextmanager
def use_publication_style(overrides: dict[str, object] | None = None) -> Iterator[None]:
    """Temporarily applies publication-ready Matplotlib styling inside a ``with`` block."""
    merged = dict(PUBLICATION_RC)
    if overrides:
        merged.update(overrides)
    with plt.rc_context(merged):
        yield


def get_group_colors(
    groups: list[str],
    color_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Assigns deterministic publication colors to an ordered list of groups/models."""
    out: dict[str, str] = {}
    custom = color_map or {}
    for idx, grp in enumerate(groups):
        out[grp] = custom.get(grp, COLORBLIND_PALETTE[idx % len(COLORBLIND_PALETTE)])
    return out


def save_figure(
    fig: plt.Figure,
    out_dir: str | Path,
    stem: str,
    *,
    formats: tuple[str, ...] = ("png", "pdf"),
    dpi: int = 300,
    close: bool = True,
) -> list[Path]:
    """Saves a Matplotlib figure cleanly to PNG and/or vector PDF and optionally closes it."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        ext = fmt.lstrip(".").lower()
        out_path = target_dir / f"{stem}.{ext}"
        if ext == "png":
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        else:
            fig.savefig(out_path, format=ext, bbox_inches="tight")
        written.append(out_path)
    if close:
        plt.close(fig)
    return written