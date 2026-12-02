"""Shared cartographic helpers: Web Mercator scale bar, north arrow, and tile overlays."""

from __future__ import annotations

import math

import matplotlib.patches as patches
import pyproj
from matplotlib.axes import Axes

from .config import CENTER_LAT_FOR_SCALE, EPSG_CALC, EPSG_WGS84


def add_north_arrow(
    ax: Axes,
    x_frac: float = 0.94,
    y_frac: float = 0.90,
    arrow_len_frac: float = 0.06,
    color: str = "#111827",
) -> None:
    """Draw a clean north arrow in axes-fraction coordinates."""
    ax.annotate(
        "N",
        xy=(x_frac, y_frac + arrow_len_frac),
        xytext=(x_frac, y_frac),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=color,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, mutation_scale=14),
        zorder=20,
    )


def add_scale_bar(
    ax: Axes,
    length_m: float = 2000.0,
    is_web_mercator: bool = False,
    lat_deg: float = CENTER_LAT_FOR_SCALE,
    x_frac: float = 0.04,
    y_frac: float = 0.04,
    label: str | None = None,
) -> None:
    """Draw a calibrated scale bar.

    When plotting in Web Mercator (EPSG:3857), scales true ground meters by 1 / cos(lat).
    """
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_span = xlim[1] - xlim[0]
    y_span = ylim[1] - ylim[0]

    map_units = length_m / math.cos(math.radians(lat_deg)) if is_web_mercator else length_m
    x0 = xlim[0] + x_frac * x_span
    y0 = ylim[0] + y_frac * y_span
    bar_h = 0.012 * y_span

    # Background pill
    pad_x = 0.015 * x_span
    pad_y = 0.014 * y_span
    bg = patches.FancyBboxPatch(
        (x0 - pad_x, y0 - pad_y),
        map_units + 2 * pad_x,
        bar_h + 3.2 * pad_y,
        boxstyle="round,pad=0.0",
        facecolor="white",
        edgecolor="#94a3b8",
        linewidth=0.7,
        alpha=0.88,
        zorder=19,
    )
    ax.add_patch(bg)

    # Alternating black/white segments
    half = map_units / 2.0
    ax.add_patch(
        patches.Rectangle(
            (x0, y0), half, bar_h, facecolor="#111827", edgecolor="#111827", lw=0.8, zorder=20
        )
    )
    ax.add_patch(
        patches.Rectangle(
            (x0 + half, y0), half, bar_h, facecolor="white", edgecolor="#111827", lw=0.8, zorder=20
        )
    )

    text_label = label or (f"{length_m / 1000:.0f} km" if length_m >= 1000 else f"{length_m:.0f} m")
    ax.text(
        x0, y0 + bar_h * 1.45, "0", fontsize=8, ha="center", va="bottom", color="#111827", zorder=20
    )
    ax.text(
        x0 + half,
        y0 + bar_h * 1.45,
        f"{length_m / 2000:.1f}" if length_m >= 1000 else f"{length_m / 2:.0f}",
        fontsize=8,
        ha="center",
        va="bottom",
        color="#111827",
        zorder=20,
    )
    ax.text(
        x0 + map_units,
        y0 + bar_h * 1.45,
        text_label,
        fontsize=8,
        fontweight="bold",
        ha="center",
        va="bottom",
        color="#111827",
        zorder=20,
    )


def plot_landmarks(
    ax: Axes,
    landmarks: dict[str, tuple[float, float]],
    target_crs: str = EPSG_CALC,
    text_color: str = "#111827",
) -> None:
    """Project and annotate Himeji landmarks onto a matplotlib Axes."""
    transformer = pyproj.Transformer.from_crs(EPSG_WGS84, target_crs, always_xy=True)
    for name, (lon, lat) in landmarks.items():
        x, y = transformer.transform(lon, lat)
        ax.scatter([x], [y], s=24, c="#ef4444", edgecolors="white", linewidths=0.8, zorder=15)
        ax.annotate(
            name,
            xy=(x, y),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=text_color,
            bbox=dict(
                boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cbd5e1", alpha=0.82
            ),
            zorder=16,
        )
