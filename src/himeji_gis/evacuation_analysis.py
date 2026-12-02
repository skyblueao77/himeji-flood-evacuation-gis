"""Evacuation accessibility, railway severance, and priority support area analysis (EPSG:6673)."""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from .cartography import add_north_arrow, add_scale_bar, plot_landmarks
from .config import EPSG_CALC, EPSG_WEB, EPSG_WGS84, GEOJSON_DIR, HIMEJI_LANDMARKS, OUTPUTS_DIR
from .data_fetch import GSITileMosaic
from .fonts import setup_japanese_font

logger = logging.getLogger(__name__)


def _compute_network_distances(
    mesh_centroids_xy: np.ndarray,
    shelter_xy: np.ndarray,
    walk_graph: nx.MultiDiGraph,
) -> tuple[np.ndarray, int]:
    """Compute shortest walking distance (m) from each mesh centroid to nearest shelter via OSM graph."""
    # Convert directed MultiDiGraph to undirected weighted graph using minimum edge length
    undir_g = nx.Graph()
    node_ids: list = []
    node_coords: list[tuple[float, float]] = []

    for nid, data in walk_graph.nodes(data=True):
        if "x" in data and "y" in data:
            node_ids.append(nid)
            node_coords.append((float(data["x"]), float(data["y"])))
            undir_g.add_node(nid)

    for u, v, data in walk_graph.edges(data=True):
        if u not in undir_g or v not in undir_g:
            continue
        length = float(data.get("length", 0.0))
        if undir_g.has_edge(u, v):
            if length < undir_g[u][v]["length"]:
                undir_g[u][v]["length"] = length
        else:
            undir_g.add_edge(u, v, length=length)

    node_xy = np.asarray(node_coords, dtype=np.float64)
    tree = cKDTree(node_xy)

    # Connect virtual super-source to nearest node of each shelter with snap distance
    super_source = "__SHELTER_SUPER_SOURCE__"
    undir_g.add_node(super_source)
    s_dists, s_idxs = tree.query(shelter_xy)
    for d_snap, n_idx in zip(s_dists, s_idxs, strict=True):
        s_node = node_ids[int(n_idx)]
        d_val = float(d_snap)
        if undir_g.has_edge(super_source, s_node):
            if d_val < undir_g[super_source][s_node]["length"]:
                undir_g[super_source][s_node]["length"] = d_val
        else:
            undir_g.add_edge(super_source, s_node, length=d_val)

    path_lengths = nx.single_source_dijkstra_path_length(undir_g, super_source, weight="length")

    m_dists, m_idxs = tree.query(mesh_centroids_xy)
    net_distances = np.full(len(mesh_centroids_xy), np.inf, dtype=np.float64)
    unreachable_count = 0
    for i, (d_snap, n_idx) in enumerate(zip(m_dists, m_idxs, strict=True)):
        m_node = node_ids[int(n_idx)]
        if m_node in path_lengths:
            net_distances[i] = float(d_snap) + float(path_lengths[m_node])
        else:
            unreachable_count += 1

    return net_distances, unreachable_count


def run_evacuation_analysis(
    aoi_gdf: gpd.GeoDataFrame,
    mesh_gdf: gpd.GeoDataFrame,
    a31_gdf: gpd.GeoDataFrame,
    a31_source_note: str,
    p20_gdf: gpd.GeoDataFrame,
    walk_graph: nx.MultiDiGraph,
    rail_gdf: gpd.GeoDataFrame,
    pale_mosaic: GSITileMosaic,
    fig_path: Path | None = None,
) -> dict:
    """Compute flood exposure, straight vs OSM road 500m reachability, railway severance, and Fig 3."""
    setup_japanese_font()
    GEOJSON_DIR.mkdir(parents=True, exist_ok=True)
    if fig_path is None:
        fig_path = OUTPUTS_DIR / "fig3_evacuation_priority_map.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    meshes = mesh_gdf.copy().reset_index(drop=True)
    if len(meshes) == 0:
        raise RuntimeError("No e-Stat 500m meshes found inside Himeji AOI.")
    if len(p20_gdf) == 0:
        raise RuntimeError("No P20 shelters found inside Himeji AOI+buffer.")

    # 1. Flood inundation intersection in EPSG:6673
    if len(a31_gdf) > 0:
        flood_union = a31_gdf.geometry.union_all()
        inter_areas = meshes.geometry.intersection(flood_union).area
        meshes["flood_ratio"] = np.clip(inter_areas / meshes.geometry.area, 0.0, 1.0)
    else:
        meshes["flood_ratio"] = 0.0
    meshes["is_flood_affected"] = meshes["flood_ratio"] > 0.01
    meshes["flood_pop_total_pro_rata"] = meshes["pop_total"] * meshes["flood_ratio"]
    meshes["flood_pop_65_pro_rata"] = meshes["pop_65plus"] * meshes["flood_ratio"]

    # 2. Euclidean straight-line distance to nearest P20 shelter (EPSG:6673)
    centroids = meshes.geometry.centroid
    mesh_xy = np.column_stack([centroids.x.to_numpy(), centroids.y.to_numpy()])
    shelter_pts = (
        p20_gdf.geometry.centroid
        if p20_gdf.geometry.geom_type.iloc[0] != "Point"
        else p20_gdf.geometry
    )
    shelter_xy = np.column_stack([shelter_pts.x.to_numpy(), shelter_pts.y.to_numpy()])

    shelter_tree = cKDTree(shelter_xy)
    straight_dist, nearest_shelter_idx = shelter_tree.query(mesh_xy)
    meshes["dist_straight_m"] = straight_dist
    meshes["straight_500m"] = meshes["dist_straight_m"] <= 500.0

    # 3. Real OSM walking network distance (EPSG:6673)
    net_dist, unreachable_nodes = _compute_network_distances(mesh_xy, shelter_xy, walk_graph)
    meshes["dist_network_m"] = net_dist
    meshes["network_500m"] = meshes["dist_network_m"] <= 500.0
    meshes["detour_ratio"] = np.where(
        meshes["dist_straight_m"] > 1.0,
        meshes["dist_network_m"] / meshes["dist_straight_m"],
        1.0,
    )

    # Hidden isolation: within straight 500m but outside real-road 500m
    meshes["hidden_isolated"] = meshes["straight_500m"] & (~meshes["network_500m"])

    # 4. Railway severance check: straight-line segment to nearest shelter crosses OSM railway
    if len(rail_gdf) > 0:
        rail_union = rail_gdf.geometry.union_all()
        crosses = []
        for i in range(len(meshes)):
            line = LineString([mesh_xy[i], shelter_xy[int(nearest_shelter_idx[i])]])
            crosses.append(bool(line.intersects(rail_union)))
        meshes["crosses_railway_straight"] = crosses
    else:
        meshes["crosses_railway_straight"] = False

    meshes["rail_severed_isolated"] = meshes["hidden_isolated"] & meshes["crosses_railway_straight"]

    # 5. Priority support areas: flood-affected & outside real-road 500m & high 65+ density
    populated_65 = meshes.loc[meshes["pop_65plus"] > 0, "pop_65_density_km2"]
    density_threshold = float(np.percentile(populated_65, 75)) if len(populated_65) > 0 else 1000.0
    meshes["is_priority_support"] = (
        meshes["is_flood_affected"]
        & (~meshes["network_500m"])
        & (meshes["pop_65_density_km2"] >= density_threshold)
    )

    # Save GeoJSON outputs in WGS84
    meshes.to_crs(EPSG_WGS84).to_file(
        GEOJSON_DIR / "evacuation_priority_meshes.geojson", driver="GeoJSON"
    )
    if len(a31_gdf) > 0:
        a31_gdf.to_crs(EPSG_WGS84).to_file(GEOJSON_DIR / "flood_a31_aoi.geojson", driver="GeoJSON")
    p20_gdf.to_crs(EPSG_WGS84).to_file(GEOJSON_DIR / "shelters_p20_aoi.geojson", driver="GeoJSON")

    # Summary metrics
    total_pop = float(meshes["pop_total"].sum())
    total_65 = float(meshes["pop_65plus"].sum())
    flood_pop_pro_rata = float(meshes["flood_pop_total_pro_rata"].sum())
    flood_65_pro_rata = float(meshes["flood_pop_65_pro_rata"].sum())
    flood_pop_mesh = float(meshes.loc[meshes["is_flood_affected"], "pop_total"].sum())
    flood_65_mesh = float(meshes.loc[meshes["is_flood_affected"], "pop_65plus"].sum())

    straight_out = ~meshes["straight_500m"]
    network_out = ~meshes["network_500m"]
    hidden_iso = meshes["hidden_isolated"]
    rail_sev = meshes["rail_severed_isolated"]
    priority = meshes["is_priority_support"]

    evac_metrics = {
        "crs": EPSG_CALC,
        "a31_source": a31_source_note,
        "aoi_mesh_count": int(len(meshes)),
        "aoi_pop_total": round(total_pop, 1),
        "aoi_pop_65plus": round(total_65, 1),
        "aoi_elderly_ratio_pct": round(total_65 / max(total_pop, 1.0) * 100.0, 2),
        "flood_affected_mesh_count": int(meshes["is_flood_affected"].sum()),
        "flood_pop_total_pro_rata": round(flood_pop_pro_rata, 1),
        "flood_pop_65plus_pro_rata": round(flood_65_pro_rata, 1),
        "flood_pop_total_mesh_sum": round(flood_pop_mesh, 1),
        "flood_pop_65plus_mesh_sum": round(flood_65_mesh, 1),
        "shelters_p20_count_aoi_plus_buf": int(len(p20_gdf)),
        "straight_500m_outside_mesh_count": int(straight_out.sum()),
        "straight_500m_outside_pop_total": round(
            float(meshes.loc[straight_out, "pop_total"].sum()), 1
        ),
        "straight_500m_outside_pop_65plus": round(
            float(meshes.loc[straight_out, "pop_65plus"].sum()), 1
        ),
        "network_500m_outside_mesh_count": int(network_out.sum()),
        "network_500m_outside_pop_total": round(
            float(meshes.loc[network_out, "pop_total"].sum()), 1
        ),
        "network_500m_outside_pop_65plus": round(
            float(meshes.loc[network_out, "pop_65plus"].sum()), 1
        ),
        "diff_hidden_isolated_mesh_count": int(hidden_iso.sum()),
        "diff_hidden_isolated_pop_total": round(
            float(meshes.loc[hidden_iso, "pop_total"].sum()), 1
        ),
        "diff_hidden_isolated_pop_65plus": round(
            float(meshes.loc[hidden_iso, "pop_65plus"].sum()), 1
        ),
        "rail_severed_isolated_mesh_count": int(rail_sev.sum()),
        "rail_severed_isolated_pop_total": round(float(meshes.loc[rail_sev, "pop_total"].sum()), 1),
        "rail_severed_isolated_pop_65plus": round(
            float(meshes.loc[rail_sev, "pop_65plus"].sum()), 1
        ),
        "rail_crossing_all_meshes_count": int(meshes["crosses_railway_straight"].sum()),
        "priority_65_density_threshold_km2": round(density_threshold, 1),
        "priority_support_mesh_count": int(priority.sum()),
        "priority_support_pop_total": round(float(meshes.loc[priority, "pop_total"].sum()), 1),
        "priority_support_pop_65plus": round(float(meshes.loc[priority, "pop_65plus"].sum()), 1),
        "osm_unreachable_mesh_count": int(unreachable_nodes),
    }
    logger.info("Evacuation analysis metrics: %s", evac_metrics)

    _plot_fig3(
        aoi_gdf=aoi_gdf,
        meshes=meshes,
        a31_gdf=a31_gdf,
        p20_gdf=p20_gdf,
        walk_graph=walk_graph,
        rail_gdf=rail_gdf,
        pale_mosaic=pale_mosaic,
        evac_metrics=evac_metrics,
        output_path=fig_path,
    )
    return evac_metrics


def _plot_fig3(
    aoi_gdf: gpd.GeoDataFrame,
    meshes: gpd.GeoDataFrame,
    a31_gdf: gpd.GeoDataFrame,
    p20_gdf: gpd.GeoDataFrame,
    walk_graph: nx.MultiDiGraph,
    rail_gdf: gpd.GeoDataFrame,
    pale_mosaic: GSITileMosaic,
    evac_metrics: dict,
    output_path: Path,
) -> None:
    aoi_web = aoi_gdf.to_crs(EPSG_WEB)
    meshes_web = meshes.to_crs(EPSG_WEB)
    a31_web = a31_gdf.to_crs(EPSG_WEB) if len(a31_gdf) > 0 else a31_gdf
    p20_web = p20_gdf.to_crs(EPSG_WEB)
    rail_web = rail_gdf.to_crs(EPSG_WEB) if len(rail_gdf) > 0 else rail_gdf

    xmin, ymin, xmax, ymax = aoi_web.total_bounds
    pad_x = (xmax - xmin) * 0.03
    pad_y = (ymax - ymin) * 0.03

    fig, (ax_main, ax_zoom) = plt.subplots(
        1, 2, figsize=(16.5, 8.2), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    m_xmin, m_xmax, m_ymin, m_ymax = pale_mosaic.extent_3857

    # --- Left Panel: Full AOI Priority Map ---
    ax_main.imshow(
        pale_mosaic.image,
        extent=(m_xmin, m_xmax, m_ymin, m_ymax),
        origin="upper",
        alpha=0.82,
        zorder=1,
    )
    pop_meshes = meshes_web[meshes_web["pop_65_density_km2"] > 0]
    pop_meshes.plot(
        ax=ax_main,
        column="pop_65_density_km2",
        cmap="YlOrRd",
        scheme=None,
        vmin=0,
        vmax=float(np.percentile(pop_meshes["pop_65_density_km2"], 95))
        if len(pop_meshes) > 0
        else 4000,
        alpha=0.62,
        edgecolor="#cbd5e1",
        linewidth=0.35,
        legend=True,
        legend_kwds={"label": "65歳以上人口密度（人/km²）", "shrink": 0.65, "pad": 0.02},
        zorder=3,
    )
    if len(a31_web) > 0:
        a31_web.plot(ax=ax_main, facecolor="#2563eb", edgecolor="none", alpha=0.26, zorder=4)
    if len(rail_web) > 0:
        rail_web.plot(ax=ax_main, color="#111827", linewidth=1.7, zorder=6)
        rail_web.plot(ax=ax_main, color="#f8fafc", linewidth=0.9, linestyle=(0, (4, 4)), zorder=7)

    prio_web = meshes_web[meshes_web["is_priority_support"]]
    if len(prio_web) > 0:
        prio_web.boundary.plot(ax=ax_main, edgecolor="#b91c1c", linewidth=1.9, zorder=8)

    p20_web.plot(
        ax=ax_main,
        color="#15803d",
        marker="^",
        markersize=34,
        edgecolor="white",
        linewidth=0.6,
        zorder=9,
    )
    aoi_web.boundary.plot(ax=ax_main, edgecolor="#0f172a", linewidth=1.6, zorder=10)

    # Zoom inset rectangle around JR Himeji Sta. - Shikama railway corridor
    zoom_wgs = gpd.GeoSeries(
        [
            LineString([(134.655, 34.790), (134.715, 34.835)]).envelope,
        ],
        crs=EPSG_WGS84,
    ).to_crs(EPSG_WEB)
    z_xmin, z_ymin, z_xmax, z_ymax = zoom_wgs.total_bounds
    zoom_rect = mpatches.Rectangle(
        (z_xmin, z_ymin),
        z_xmax - z_xmin,
        z_ymax - z_ymin,
        facecolor="none",
        edgecolor="#0284c7",
        linewidth=1.8,
        linestyle="--",
        zorder=12,
    )
    ax_main.add_patch(zoom_rect)

    ax_main.set_xlim(xmin - pad_x, xmax + pad_x)
    ax_main.set_ylim(ymin - pad_y, ymax + pad_y)
    ax_main.set_aspect("equal")
    ax_main.set_xticks([])
    ax_main.set_yticks([])
    ax_main.set_title(
        "(a) 全体図：65歳以上人口密度 × 浸水想定A31 × 避難場所P20 × 重点支援エリア",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    plot_landmarks(ax_main, HIMEJI_LANDMARKS, target_crs=EPSG_WEB)
    add_scale_bar(ax_main, length_m=2000.0, is_web_mercator=True, x_frac=0.03, y_frac=0.04)
    add_north_arrow(ax_main, x_frac=0.94, y_frac=0.90)

    main_handles = [
        mpatches.Patch(facecolor="#2563eb", alpha=0.35, label="洪水浸水想定区域（A31）"),
        mpatches.Patch(
            facecolor="none",
            edgecolor="#b91c1c",
            linewidth=1.8,
            label="重点支援エリア（浸水×実道路500m圏外×高齢高密度）",
        ),
        mlines.Line2D([], [], color="#111827", linewidth=1.8, label="OSM 鉄道線路（分断要素）"),
        mlines.Line2D(
            [],
            [],
            color="white",
            marker="^",
            markerfacecolor="#15803d",
            markersize=7,
            label="避難施設（P20）",
        ),
        mpatches.Patch(
            facecolor="none",
            edgecolor="#0284c7",
            linewidth=1.5,
            linestyle="--",
            label="右図(b) 拡大範囲",
        ),
    ]
    leg_main = ax_main.legend(
        handles=main_handles,
        loc="lower right",
        fontsize=8.0,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#64748b",
    )
    leg_main.set_zorder(20)

    # --- Right Panel: Zoomed Railway Severance & Reachability Comparison ---
    ax_zoom.imshow(
        pale_mosaic.image,
        extent=(m_xmin, m_xmax, m_ymin, m_ymax),
        origin="upper",
        alpha=0.85,
        zorder=1,
    )
    # Classify meshes in zoom view by reachability status
    reach_net = meshes_web[meshes_web["network_500m"]]
    hidden_iso = meshes_web[meshes_web["hidden_isolated"]]
    far_both = meshes_web[~meshes_web["straight_500m"]]

    if len(reach_net) > 0:
        reach_net.plot(
            ax=ax_zoom,
            facecolor="#22c55e",
            edgecolor="#64748b",
            linewidth=0.35,
            alpha=0.32,
            zorder=3,
        )
    if len(hidden_iso) > 0:
        hidden_iso.plot(
            ax=ax_zoom,
            facecolor="#f97316",
            edgecolor="#9a3412",
            linewidth=0.7,
            alpha=0.58,
            zorder=4,
        )
    if len(far_both) > 0:
        far_both.plot(
            ax=ax_zoom,
            facecolor="#94a3b8",
            edgecolor="#475569",
            linewidth=0.3,
            alpha=0.22,
            zorder=2,
        )

    # Plot OSM pedestrian edges clipped to zoom extent in EPSG:3857
    import osmnx as ox

    edges_gdf = ox.graph_to_gdfs(walk_graph, nodes=False, edges=True).to_crs(EPSG_WEB)
    edges_zoom = edges_gdf.cx[z_xmin:z_xmax, z_ymin:z_ymax]
    if len(edges_zoom) > 0:
        edges_zoom.plot(ax=ax_zoom, color="#64748b", linewidth=0.45, alpha=0.55, zorder=5)

    if len(rail_web) > 0:
        rail_web.plot(ax=ax_zoom, color="#111827", linewidth=2.3, zorder=7)
        rail_web.plot(ax=ax_zoom, color="#fde047", linewidth=1.0, linestyle=(0, (4, 4)), zorder=8)

    if len(prio_web) > 0:
        prio_web.boundary.plot(ax=ax_zoom, edgecolor="#b91c1c", linewidth=2.0, zorder=9)

    p20_web.plot(
        ax=ax_zoom,
        color="#15803d",
        marker="^",
        markersize=46,
        edgecolor="white",
        linewidth=0.8,
        zorder=10,
    )

    ax_zoom.set_xlim(z_xmin, z_xmax)
    ax_zoom.set_ylim(z_ymin, z_ymax)
    ax_zoom.set_aspect("equal")
    ax_zoom.set_xticks([])
    ax_zoom.set_yticks([])
    ax_zoom.set_title(
        "(b) 鉄道沿線拡大：直線500m圏 vs OSM実道路500m到達圏（鉄道分断）",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    add_scale_bar(ax_zoom, length_m=1000.0, is_web_mercator=True, x_frac=0.04, y_frac=0.04)
    add_north_arrow(ax_zoom, x_frac=0.93, y_frac=0.90)

    zoom_handles = [
        mpatches.Patch(facecolor="#22c55e", alpha=0.45, label="実道路500m圏内（到達可能）"),
        mpatches.Patch(
            facecolor="#f97316",
            alpha=0.70,
            edgecolor="#9a3412",
            label=f"隠れ避難困難（直線500m内・実道路外: {evac_metrics['diff_hidden_isolated_mesh_count']}メッシュ）",
        ),
        mpatches.Patch(facecolor="#94a3b8", alpha=0.35, label="直線・実道路とも500m圏外"),
        mpatches.Patch(
            facecolor="none",
            edgecolor="#b91c1c",
            linewidth=2.0,
            label=f"重点支援エリア（{evac_metrics['priority_support_mesh_count']}メッシュ）",
        ),
        mlines.Line2D([], [], color="#64748b", linewidth=1.0, label="OSM 歩行者道路網"),
        mlines.Line2D([], [], color="#111827", linewidth=2.2, label="鉄道線路（分断線）"),
    ]
    leg_zoom = ax_zoom.legend(
        handles=zoom_handles,
        loc="lower right",
        fontsize=8.0,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#64748b",
    )
    leg_zoom.set_zorder(20)

    fig.suptitle(
        "図3 姫路市鉄道沿線・低平地における高齢人口分布・洪水浸水想定・避難到達圏と重点支援エリア",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.015,
        "出典：総務省統計局 令和2年国勢調査（500mメッシュ）、国土数値情報 A31（洪水浸水想定区域）・P20（避難施設）・N03、"
        "OpenStreetMap（道路網・鉄道）、国土地理院 淡色地図\n"
        f"距離・面積・到達圏算出：{EPSG_CALC}（JGD2024（水平座標はJGD2011から継承）平面直角座標系 第V系）／ 背景地図表示：{EPSG_WEB}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#334155",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.09, wspace=0.07)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", output_path)
