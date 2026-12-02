"""End-to-end CLI entrypoint for the Himeji disaster spatial analysis pipeline."""

from __future__ import annotations

import logging
import sys

from .config import GSI_HIST_URL, GSI_PALE_URL, GSI_SEAMLESS_URL, ensure_dirs
from .data_fetch import (
    build_aoi,
    fetch_a31,
    fetch_estat_mesh,
    fetch_gsi_tiles,
    fetch_l03b,
    fetch_osm_data,
    fetch_p20,
    fetch_sentinel2_l2a,
)
from .evacuation_analysis import run_evacuation_analysis
from .fig1_aerial import generate_fig1
from .fonts import setup_japanese_font
from .impervious_analysis import run_impervious_analysis
from .report_export import export_summary_and_limitations


def main() -> None:
    """Execute the complete Himeji spatial analysis pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    logger = logging.getLogger("himeji_gis.pipeline")
    ensure_dirs()
    setup_japanese_font()

    logger.info("=== Step 1/5: Building Himeji AOI (28201) in EPSG:6673 ===")
    aoi_gdf = build_aoi()
    aoi_area_km2 = float(aoi_gdf.geometry.area.iloc[0] / 1e6)

    logger.info("=== Step 2/5: Fetching GSI tiles, Sentinel-2 L2A, KSJ, e-Stat, OSM ===")
    hist_mosaic = fetch_gsi_tiles(GSI_HIST_URL, "gazo2")
    seamless_mosaic = fetch_gsi_tiles(GSI_SEAMLESS_URL, "seamlessphoto")
    pale_mosaic = fetch_gsi_tiles(GSI_PALE_URL, "pale")

    s2 = fetch_sentinel2_l2a(aoi_gdf)
    l03b_gdf = fetch_l03b(aoi_gdf)
    a31_gdf, a31_source_note = fetch_a31(aoi_gdf)
    p20_gdf = fetch_p20(aoi_gdf)
    mesh_gdf, estat_stats = fetch_estat_mesh(aoi_gdf)
    walk_graph, rail_gdf = fetch_osm_data(aoi_gdf)

    logger.info("=== Step 3/5: Generating Figure 1 (Aerial Comparison) ===")
    generate_fig1(aoi_gdf, rail_gdf, hist_mosaic, seamless_mosaic)

    logger.info("=== Step 4/5: Running Impervious Analysis & Figure 2 + Table 1 ===")
    impervious_res = run_impervious_analysis(aoi_gdf, l03b_gdf, s2)

    logger.info("=== Step 5/5: Running Evacuation Priority Analysis & Figure 3 + Reports ===")
    evacuation_res = run_evacuation_analysis(
        aoi_gdf=aoi_gdf,
        mesh_gdf=mesh_gdf,
        a31_gdf=a31_gdf,
        a31_source_note=a31_source_note,
        p20_gdf=p20_gdf,
        walk_graph=walk_graph,
        rail_gdf=rail_gdf,
        pale_mosaic=pale_mosaic,
    )

    export_summary_and_limitations(
        aoi_area_km2=aoi_area_km2,
        s2=s2,
        hist_mosaic=hist_mosaic,
        seamless_mosaic=seamless_mosaic,
        pale_mosaic=pale_mosaic,
        impervious_res=impervious_res,
        evacuation_res=evacuation_res,
        estat_stats=estat_stats,
    )
    logger.info("=== Pipeline completed successfully ===")


if __name__ == "__main__":
    main()
