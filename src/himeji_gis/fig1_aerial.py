"""Generate Figure 1: Historical (1979-1983) vs latest GSI aerial imagery comparison for Himeji."""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from .cartography import add_north_arrow, add_scale_bar, plot_landmarks
from .config import EPSG_WEB, HIMEJI_LANDMARKS, OUTPUTS_DIR
from .data_fetch import GSITileMosaic
from .fonts import setup_japanese_font

logger = logging.getLogger(__name__)


def generate_fig1(
    aoi_gdf: gpd.GeoDataFrame,
    rail_gdf: gpd.GeoDataFrame,
    hist_mosaic: GSITileMosaic,
    seamless_mosaic: GSITileMosaic,
    output_path: Path | None = None,
) -> Path:
    """Create and save fig1_aerial_comparison.png at >= 300 dpi."""
    setup_japanese_font()
    if output_path is None:
        output_path = OUTPUTS_DIR / "fig1_aerial_comparison.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    aoi_web = aoi_gdf.to_crs(EPSG_WEB)
    rail_web = rail_gdf.to_crs(EPSG_WEB) if len(rail_gdf) > 0 else rail_gdf
    xmin, ymin, xmax, ymax = aoi_web.total_bounds
    pad_x = (xmax - xmin) * 0.03
    pad_y = (ymax - ymin) * 0.03

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.6), dpi=300, constrained_layout=False)
    panels = [
        (axes[0], hist_mosaic, "(a) 1979〜1983年 空中写真（国土地理院 gazo2・全域網羅）"),
        (axes[1], seamless_mosaic, "(b) 最新シームレス空中写真（国土地理院 seamlessphoto）"),
    ]

    for idx, (ax, mosaic, title) in enumerate(panels):
        m_xmin, m_xmax, m_ymin, m_ymax = mosaic.extent_3857
        ax.imshow(
            mosaic.image,
            extent=(m_xmin, m_xmax, m_ymin, m_ymax),
            origin="upper",
            interpolation="bilinear",
            zorder=1,
        )
        if len(rail_web) > 0:
            rail_web.plot(
                ax=ax, color="#facc15", linewidth=1.1, linestyle="--", alpha=0.85, zorder=5
            )
        aoi_web.boundary.plot(ax=ax, edgecolor="#06b6d4", linewidth=2.0, zorder=6)

        ax.set_xlim(xmin - pad_x, xmax + pad_x)
        ax.set_ylim(ymin - pad_y, ymax + pad_y)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)

        plot_landmarks(ax, HIMEJI_LANDMARKS, target_crs=EPSG_WEB)
        add_scale_bar(ax, length_m=2000.0, is_web_mercator=True, x_frac=0.03, y_frac=0.04)
        add_north_arrow(ax, x_frac=0.94, y_frac=0.88)

        if idx == 0:
            legend_handles = [
                mpatches.Patch(
                    facecolor="none",
                    edgecolor="#06b6d4",
                    linewidth=2.0,
                    label="解析対象範囲（姫路市AOI）",
                ),
                mlines.Line2D(
                    [],
                    [],
                    color="#facc15",
                    linewidth=1.4,
                    linestyle="--",
                    label="主要鉄道路線（OSM）",
                ),
                mlines.Line2D(
                    [],
                    [],
                    color="white",
                    marker="o",
                    markerfacecolor="#ef4444",
                    markersize=6,
                    label="主要地点・河川",
                ),
            ]
            leg = ax.legend(
                handles=legend_handles,
                loc="lower right",
                fontsize=8.5,
                framealpha=0.96,
                facecolor="white",
                edgecolor="#64748b",
            )
            leg.set_zorder(20)

    fig.suptitle(
        "図1 姫路市中心部・下流低平地における土地利用変遷の空中写真比較（1979〜1983年 vs 最新）",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.02,
        "出典：国土地理院 地理院タイル（国土画像情報 1979〜1983年 gazo2 / 全国最新写真 seamlessphoto）、"
        "国土数値情報 N03（2024年）、OpenStreetMap\n"
        "※1984〜1990年タイル（gazo3/gazo4）は姫路市中心部で未整備（欠損）のため直近全域網羅年代のgazo2を使用 ／ 表示：EPSG:3857（34.82°N真距離補正）",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#334155",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.10, wspace=0.05)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", output_path)
    return output_path
