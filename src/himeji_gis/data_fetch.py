"""Data acquisition and preprocessing utilities for open geospatial datasets."""

from __future__ import annotations

import io
import logging
import math
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import pyproj
import rasterio
import requests
from PIL import Image
from pystac_client import Client
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from shapely.geometry import box

from .config import (
    AOI_BBOX_WGS84,
    DATA_CACHE_DIR,
    DATA_RAW_DIR,
    EPSG_CALC,
    EPSG_WEB,
    EPSG_WGS84,
    GEOJSON_DIR,
    GSI_TILE_ZOOM,
    MUNICIPALITY_CODE,
    NETWORK_BUFFER_M,
    SENTINEL_RES_M,
    STAC_API_URL,
    STAC_COLLECTION,
    URL_A31_FALLBACK,
    URL_A31_HYOGO_SHP,
    URL_A31_KINKI_SHP,
    URL_ESTAT_CSV,
    URL_ESTAT_SHP,
    URL_L03B,
    URL_N03,
    URL_P20,
)

logger = logging.getLogger(__name__)

REQUEST_HEADERS = {"User-Agent": "HimejiFloodEvacuationGIS/0.1 (Open Geospatial Analysis)"}


@dataclass
class Sentinel2Data:
    """Container for resampled Sentinel-2 L2A bands on EPSG:6673 10m grid."""

    red: np.ndarray
    green: np.ndarray
    blue: np.ndarray
    nir: np.ndarray
    swir16: np.ndarray
    scl: np.ndarray
    transform: rasterio.Affine
    bounds_6673: tuple[float, float, float, float]
    crs: str
    scene_id: str
    acquisition_date: str
    product_cloud_cover: float
    aoi_cloud_shadow_ratio: float
    nodata_ratio: float
    scale_offset_note: str


@dataclass
class GSITileMosaic:
    """Container for GSI XYZ tile mosaic in EPSG:3857."""

    image: np.ndarray
    extent_3857: tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)
    zoom: int
    total_tiles: int
    missing_tiles: int


def download_file(url: str, dest_path: Path, timeout: int = 120, retries: int = 3) -> Path:
    """Download a file with caching and retry logic."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        logger.info("Using cached file: %s", dest_path.name)
        return dest_path

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            logger.info("Downloading (%d/%d): %s", attempt, retries, url)
            with requests.get(url, headers=REQUEST_HEADERS, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                tmp_path.replace(dest_path)
            return dest_path
        except Exception as exc:
            last_exc = exc
            logger.warning("Download attempt %d failed for %s: %s", attempt, url, exc)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url}") from last_exc


def extract_zip(zip_path: Path, extract_dir: Path) -> Path:
    """Extract a ZIP archive idempotently."""
    marker = extract_dir / ".extracted_ok"
    if marker.exists():
        return extract_dir
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    marker.write_text("ok", encoding="utf-8")
    return extract_dir


def _read_vector_file(
    path: Path, bbox_wgs84: tuple[float, float, float, float] | None = None
) -> gpd.GeoDataFrame:
    """Read a vector file trying fast spatial bbox filtering and CP932/UTF-8 encodings."""
    read_kwargs: dict = {}
    if bbox_wgs84 is not None:
        try:
            import pyogrio

            info = pyogrio.read_info(path)
            crs_str = str(info.get("crs") or "")
            if (
                any(code in crs_str for code in ("4326", "4612", "6668"))
                or "WGS" in crs_str
                or "JGD" in crs_str
            ):
                read_kwargs["bbox"] = bbox_wgs84
        except Exception:
            pass

    if path.suffix.lower() == ".shp":
        for enc in ("cp932", "utf-8", None):
            try:
                kw = {**read_kwargs, "encoding": enc} if enc else read_kwargs
                gdf = gpd.read_file(path, **kw)
                break
            except Exception:
                continue
        else:
            gdf = gpd.read_file(path, **read_kwargs)
    else:
        gdf = gpd.read_file(path, **read_kwargs)

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:6668")
    return gdf


def load_ksj_zip(
    url: str,
    tag: str,
    bbox_wgs84: tuple[float, float, float, float] | None = None,
    filename_filter: str | None = None,
) -> gpd.GeoDataFrame:
    """Download, extract, and load a MLIT National Land Numerical Information ZIP."""
    zip_path = DATA_RAW_DIR / f"{tag}.zip"
    extract_dir = DATA_RAW_DIR / tag
    download_file(url, zip_path)
    extract_zip(zip_path, extract_dir)

    # Prefer Shapefile (fast native spatial bbox filter via pyogrio) -> GeoJSON -> GML
    candidates: list[Path] = []
    for ext in ("*.shp", "*.geojson", "*.gml"):
        found = sorted(extract_dir.rglob(ext))
        if found:
            candidates = found
            break
    if not candidates:
        raise FileNotFoundError(f"No vector files found inside {extract_dir}")

    # Filter out metadata XML/GML if non-metadata GML exists
    if candidates[0].suffix.lower() == ".gml":
        non_meta = [p for p in candidates if "KS-META" not in p.name.upper()]
        if non_meta:
            candidates = non_meta

    if filename_filter:
        filtered = [p for p in candidates if filename_filter in p.name]
        if filtered:
            candidates = filtered

    frames: list[gpd.GeoDataFrame] = []
    for path in candidates:
        logger.info("Reading %s (%s)", path.name, tag)
        gdf = _read_vector_file(path, bbox_wgs84=bbox_wgs84)
        if bbox_wgs84 is not None and len(gdf) > 0:
            gdf_wgs = gdf.to_crs(EPSG_WGS84) if str(gdf.crs) != EPSG_WGS84 else gdf
            bbox_geom = box(*bbox_wgs84)
            gdf = gdf[gdf_wgs.intersects(bbox_geom)].copy()
        if len(gdf) > 0:
            frames.append(gdf)

    if not frames:
        return gpd.GeoDataFrame(geometry=[], crs=EPSG_CALC)

    merged = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    return merged.to_crs(EPSG_CALC)


def build_aoi() -> gpd.GeoDataFrame:
    """Build the Himeji AOI polygon (city 28201 intersected with AOI_BBOX_WGS84) in EPSG:6673."""
    GEOJSON_DIR.mkdir(parents=True, exist_ok=True)
    aoi_cache = GEOJSON_DIR / "aoi_himeji.geojson"

    n03 = load_ksj_zip(URL_N03, "n03_2024", bbox_wgs84=AOI_BBOX_WGS84)
    if "N03_007" in n03.columns:
        himeji = n03[n03["N03_007"].astype(str) == MUNICIPALITY_CODE].copy()
    elif "N03_004" in n03.columns:
        himeji = n03[n03["N03_004"].astype(str).str.contains("姫路", na=False)].copy()
    else:
        himeji = n03.copy()

    if len(himeji) == 0:
        raise RuntimeError("Himeji municipal boundary (28201) not found in N03.")

    bbox_6673 = gpd.GeoSeries([box(*AOI_BBOX_WGS84)], crs=EPSG_WGS84).to_crs(EPSG_CALC).iloc[0]
    himeji_union = himeji.geometry.union_all()
    aoi_geom = himeji_union.intersection(bbox_6673)
    aoi_gdf = gpd.GeoDataFrame(
        {"municipality_code": [MUNICIPALITY_CODE], "name": ["姫路市中心部・下流低平地AOI"]},
        geometry=[aoi_geom],
        crs=EPSG_CALC,
    )
    aoi_gdf.to_crs(EPSG_WGS84).to_file(aoi_cache, driver="GeoJSON")
    logger.info("Built AOI: area = %.3f km^2", aoi_gdf.geometry.area.iloc[0] / 1e6)
    return aoi_gdf


def _deg2num(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    lat_rad = math.radians(lat_deg)
    n = 2.0**zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def _tile_bounds_3857(xtile: int, ytile: int, zoom: int) -> tuple[float, float, float, float]:
    n = 2.0**zoom

    def num2deg(x: float, y: float) -> tuple[float, float]:
        lon = x / n * 360.0 - 180.0
        lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n)))
        return math.degrees(lat_rad), lon

    lat_north, lon_west = num2deg(xtile, ytile)
    lat_south, lon_east = num2deg(xtile + 1, ytile + 1)
    transformer = pyproj.Transformer.from_crs(EPSG_WGS84, EPSG_WEB, always_xy=True)
    xmin, ymin = transformer.transform(lon_west, lat_south)
    xmax, ymax = transformer.transform(lon_east, lat_north)
    return xmin, ymin, xmax, ymax


def fetch_gsi_tiles(
    url_template: str,
    layer_name: str,
    bbox_wgs84: tuple[float, float, float, float] = AOI_BBOX_WGS84,
    zoom: int = GSI_TILE_ZOOM,
) -> GSITileMosaic:
    """Download and stitch GSI XYZ tiles into an RGB mosaic in EPSG:3857."""
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    x_min, y_min = _deg2num(max_lat, min_lon, zoom)
    x_max, y_max = _deg2num(min_lat, max_lon, zoom)

    nx_tiles = x_max - x_min + 1
    ny_tiles = y_max - y_min + 1
    tile_size = 256
    canvas = np.full((ny_tiles * tile_size, nx_tiles * tile_size, 3), 240, dtype=np.uint8)

    cache_dir = DATA_CACHE_DIR / "gsi_tiles" / layer_name / str(zoom)
    cache_dir.mkdir(parents=True, exist_ok=True)

    missing_tiles = 0
    total_tiles = nx_tiles * ny_tiles
    session = requests.Session()
    session.headers.update(REQUEST_HEADERS)

    for ix, x in enumerate(range(x_min, x_max + 1)):
        for iy, y in enumerate(range(y_min, y_max + 1)):
            ext = "png" if url_template.endswith(".png") else "jpg"
            tile_file = cache_dir / f"{x}_{y}.{ext}"
            tile_bytes: bytes | None = None
            if tile_file.exists() and tile_file.stat().st_size > 0:
                tile_bytes = tile_file.read_bytes()
            else:
                url = url_template.format(z=zoom, x=x, y=y)
                try:
                    r = session.get(url, timeout=15)
                    if r.status_code == 200 and len(r.content) > 100:
                        tile_bytes = r.content
                        tile_file.write_bytes(tile_bytes)
                    else:
                        missing_tiles += 1
                except Exception:
                    missing_tiles += 1

            if tile_bytes is not None:
                try:
                    img = Image.open(io.BytesIO(tile_bytes)).convert("RGB")
                    arr = np.asarray(img, dtype=np.uint8)
                    canvas[
                        iy * tile_size : (iy + 1) * tile_size,
                        ix * tile_size : (ix + 1) * tile_size,
                    ] = arr
                except Exception:
                    missing_tiles += 1

    xmin_3857, _, _, ymax_3857 = _tile_bounds_3857(x_min, y_min, zoom)
    _, ymin_3857, xmax_3857, _ = _tile_bounds_3857(x_max, y_max, zoom)
    logger.info(
        "Fetched GSI %s (z=%d): %dx%d tiles, missing=%d/%d",
        layer_name,
        zoom,
        nx_tiles,
        ny_tiles,
        missing_tiles,
        total_tiles,
    )
    return GSITileMosaic(
        image=canvas,
        extent_3857=(xmin_3857, xmax_3857, ymin_3857, ymax_3857),
        zoom=zoom,
        total_tiles=total_tiles,
        missing_tiles=missing_tiles,
    )


def _select_best_sentinel_item(aoi_wgs84_geom) -> tuple[object, dict]:
    """Search Element84 Earth Search for the best cloud-free Sentinel-2 L2A scene."""
    client = Client.open(STAC_API_URL)
    aoi_bounds = aoi_wgs84_geom.bounds

    for max_cloud in (10, 20, 35):
        search = client.search(
            collections=[STAC_COLLECTION],
            bbox=aoi_bounds,
            datetime="2024-04-01/2026-11-30",
            query={"eo:cloud_cover": {"lt": max_cloud}},
            max_items=50,
        )
        items = list(search.items())
        if not items:
            continue

        # Filter to items covering >= 98% of AOI
        from shapely.geometry import shape

        scored: list[tuple[float, object]] = []
        for item in items:
            geom = shape(item.geometry)
            cov = geom.intersection(aoi_wgs84_geom).area / aoi_wgs84_geom.area
            if cov < 0.98:
                continue
            cloud = float(item.properties.get("eo:cloud_cover", 100.0))
            dt_str = item.properties.get("datetime", "2024-01-01")
            month = int(dt_str[5:7])
            # Prefer May-Oct (vegetated season, good NDVI separation) and low cloud cover
            season_penalty = 0.0 if 5 <= month <= 10 else 6.0
            recency_bonus = (int(dt_str[:4]) - 2024) * 1.5
            score = cloud + season_penalty - recency_bonus
            scored.append((score, item))

        if scored:
            scored.sort(key=lambda pair: pair[0])
            best_item = scored[0][1]
            return best_item, {"max_cloud_query": max_cloud, "candidates": len(scored)}

    raise RuntimeError("No suitable Sentinel-2 L2A scene found covering Himeji AOI.")


def _read_and_reproject_band(
    asset,
    dst_transform: rasterio.Affine,
    dst_shape: tuple[int, int],
    resampling: Resampling,
    is_scl: bool = False,
) -> tuple[np.ndarray, str]:
    """Read a STAC COG asset and reproject to the EPSG:6673 10m AOI grid."""
    href = asset.href
    with rasterio.open(href) as src:
        dst = np.zeros(dst_shape, dtype=np.uint8 if is_scl else np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=EPSG_CALC,
            resampling=resampling,
            src_nodata=src.nodata,
            dst_nodata=0 if is_scl else np.nan,
        )

    if is_scl:
        return dst, "SCL categorical"

    # Earth Search COGs may retain STAC offset=-0.1 even when pixel DN values already have +1000 removed.
    # Verify actual raw pixel distribution before applying offset to avoid double-subtraction.
    bands_meta = asset.extra_fields.get("raster:bands", [])
    scale = 0.0001
    meta_offset = 0.0
    if bands_meta and isinstance(bands_meta, list):
        meta = bands_meta[0]
        scale = float(meta.get("scale", 0.0001))
        meta_offset = float(meta.get("offset", 0.0))

    valid = dst[np.isfinite(dst) & (dst > 0)]
    raw_p5 = float(np.percentile(valid, 5)) if len(valid) > 0 else 0.0
    if raw_p5 > 1000.0:
        dst = (dst - 1000.0) * scale
        note = f"baseline04_dn_corrected(raw_p5={raw_p5:.1f}, scale={scale}, offset=-0.1)"
    else:
        dst = dst * scale
        note = f"verified_scale_{scale}_offset_0.0 (raw_p5={raw_p5:.1f}<=1000; stac_meta_offset={meta_offset} overridden)"

    dst = np.where(np.isfinite(dst), np.clip(dst, 0.0, 1.0), np.nan).astype(np.float32)
    return dst, note


def fetch_sentinel2_l2a(aoi_gdf: gpd.GeoDataFrame) -> Sentinel2Data:
    """Fetch and resample Sentinel-2 L2A bands onto an EPSG:6673 10m grid."""
    cache_npz = DATA_CACHE_DIR / "sentinel2_himeji_10m.npz"
    cache_meta = DATA_CACHE_DIR / "sentinel2_himeji_10m_meta.json"

    minx, miny, maxx, maxy = aoi_gdf.total_bounds
    # Align bounds to 10m multiples
    minx = math.floor(minx / SENTINEL_RES_M) * SENTINEL_RES_M
    miny = math.floor(miny / SENTINEL_RES_M) * SENTINEL_RES_M
    maxx = math.ceil(maxx / SENTINEL_RES_M) * SENTINEL_RES_M
    maxy = math.ceil(maxy / SENTINEL_RES_M) * SENTINEL_RES_M

    width = int(round((maxx - minx) / SENTINEL_RES_M))
    height = int(round((maxy - miny) / SENTINEL_RES_M))
    transform = from_origin(minx, maxy, SENTINEL_RES_M, SENTINEL_RES_M)

    if cache_npz.exists() and cache_meta.exists():
        import json

        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        arrs = np.load(cache_npz)
        logger.info(
            "Loaded cached Sentinel-2 scene: %s (%s)", meta["scene_id"], meta["acquisition_date"]
        )
        return Sentinel2Data(
            red=arrs["red"],
            green=arrs["green"],
            blue=arrs["blue"],
            nir=arrs["nir"],
            swir16=arrs["swir16"],
            scl=arrs["scl"],
            transform=transform,
            bounds_6673=(minx, miny, maxx, maxy),
            crs=EPSG_CALC,
            scene_id=meta["scene_id"],
            acquisition_date=meta["acquisition_date"],
            product_cloud_cover=float(meta["product_cloud_cover"]),
            aoi_cloud_shadow_ratio=float(meta["aoi_cloud_shadow_ratio"]),
            nodata_ratio=float(meta["nodata_ratio"]),
            scale_offset_note=meta["scale_offset_note"],
        )

    aoi_wgs_geom = aoi_gdf.to_crs(EPSG_WGS84).geometry.union_all()
    item, _ = _select_best_sentinel_item(aoi_wgs_geom)
    scene_id = item.id
    acq_date = item.properties.get("datetime", "")[:10]
    prod_cloud = float(item.properties.get("eo:cloud_cover", 0.0))
    logger.info(
        "Selected Sentinel-2 scene: %s (date=%s, cloud=%.2f%%)", scene_id, acq_date, prod_cloud
    )

    shape = (height, width)
    red, note_r = _read_and_reproject_band(
        item.assets["red"], transform, shape, Resampling.bilinear
    )
    green, _ = _read_and_reproject_band(item.assets["green"], transform, shape, Resampling.bilinear)
    blue, _ = _read_and_reproject_band(item.assets["blue"], transform, shape, Resampling.bilinear)
    nir, _ = _read_and_reproject_band(item.assets["nir"], transform, shape, Resampling.bilinear)
    swir16, _ = _read_and_reproject_band(
        item.assets["swir16"], transform, shape, Resampling.bilinear
    )
    scl, _ = _read_and_reproject_band(
        item.assets["scl"], transform, shape, Resampling.nearest, is_scl=True
    )

    # SCL codes: 0=no data, 1=saturated/defective, 3=cloud shadows, 8=cloud med, 9=cloud high, 10=thin cirrus
    from rasterio.features import geometry_mask

    outside_aoi = geometry_mask(
        [aoi_gdf.geometry.union_all()], out_shape=shape, transform=transform, invert=False
    )
    inside = ~outside_aoi
    n_inside = int(inside.sum())
    cloud_shadow_mask = inside & np.isin(scl, [3, 8, 9, 10])
    nodata_mask = inside & ((scl == 0) | (~np.isfinite(red)))
    cloud_shadow_ratio = float(cloud_shadow_mask.sum() / max(n_inside, 1))
    nodata_ratio = float(nodata_mask.sum() / max(n_inside, 1))

    import json

    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, red=red, green=green, blue=blue, nir=nir, swir16=swir16, scl=scl)
    cache_meta.write_text(
        json.dumps(
            {
                "scene_id": scene_id,
                "acquisition_date": acq_date,
                "product_cloud_cover": prod_cloud,
                "aoi_cloud_shadow_ratio": cloud_shadow_ratio,
                "nodata_ratio": nodata_ratio,
                "scale_offset_note": note_r,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return Sentinel2Data(
        red=red,
        green=green,
        blue=blue,
        nir=nir,
        swir16=swir16,
        scl=scl,
        transform=transform,
        bounds_6673=(minx, miny, maxx, maxy),
        crs=EPSG_CALC,
        scene_id=scene_id,
        acquisition_date=acq_date,
        product_cloud_cover=prod_cloud,
        aoi_cloud_shadow_ratio=cloud_shadow_ratio,
        nodata_ratio=nodata_ratio,
        scale_offset_note=note_r,
    )


def fetch_l03b(aoi_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Load MLIT L03-b (2021) land use mesh clipped to AOI in EPSG:6673."""
    l03b = load_ksj_zip(URL_L03B, "l03b_2021_5234", bbox_wgs84=AOI_BBOX_WGS84)
    clipped = gpd.clip(l03b, aoi_gdf)
    logger.info("Loaded L03-b clipped features: %d", len(clipped))
    return clipped


def fetch_a31(aoi_gdf: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, str]:
    """Load MLIT A31 flood inundation polygons (L2 max scale) clipped to AOI in EPSG:6673."""
    parts: list[gpd.GeoDataFrame] = []
    try:
        hyogo = load_ksj_zip(
            URL_A31_HYOGO_SHP,
            "a31a_2024_28_shp",
            bbox_wgs84=AOI_BBOX_WGS84,
            filename_filter="A31a-20-",
        )
        if len(hyogo) > 0:
            parts.append(hyogo[["geometry"]].copy())
        kinki = load_ksj_zip(
            URL_A31_KINKI_SHP,
            "a31a_2024_86_shp",
            bbox_wgs84=AOI_BBOX_WGS84,
            filename_filter="A31a-20-",
        )
        if len(kinki) > 0:
            parts.append(kinki[["geometry"]].copy())
        source_note = "A31a-24 (2024年・想定最大規模 兵庫県管理+国管理)"
    except Exception as exc:
        logger.warning("Primary A31a-24 SHP failed (%s); falling back to A31-20", exc)
        fb = load_ksj_zip(
            URL_A31_FALLBACK,
            "a31_2020_28",
            bbox_wgs84=AOI_BBOX_WGS84,
            filename_filter="A31-20-",
        )
        if len(fb) > 0:
            parts.append(fb[["geometry"]].copy())
        source_note = "A31-20 (2020年)"

    if not parts:
        return gpd.GeoDataFrame(geometry=[], crs=EPSG_CALC), source_note

    combined = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=EPSG_CALC)
    clipped = gpd.clip(combined, aoi_gdf)
    logger.info("Loaded A31 clipped features (%s): %d", source_note, len(clipped))
    return clipped, source_note


def fetch_p20(aoi_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Load MLIT P20 evacuation shelters within AOI + 1.5km buffer in EPSG:6673."""
    buf_geom_6673 = aoi_gdf.geometry.buffer(NETWORK_BUFFER_M).union_all()
    buf_wgs_bounds = gpd.GeoSeries([buf_geom_6673], crs=EPSG_CALC).to_crs(EPSG_WGS84).total_bounds
    p20 = load_ksj_zip(URL_P20, "p20_2012_28", bbox_wgs84=tuple(buf_wgs_bounds))
    p20_buf = p20[p20.geometry.intersects(buf_geom_6673)].copy()
    logger.info("Loaded P20 shelters in AOI+buffer: %d", len(p20_buf))
    return p20_buf


def fetch_estat_mesh(aoi_gdf: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict]:
    """Load e-Stat 2020 Census 500m mesh polygons and join total & 65+ population."""
    shp_zip = DATA_RAW_DIR / "estat_5234_shp.zip"
    shp_dir = DATA_RAW_DIR / "estat_5234_shp"
    csv_zip = DATA_RAW_DIR / "estat_5234_h_csv.zip"
    csv_dir = DATA_RAW_DIR / "estat_5234_h_csv"

    download_file(URL_ESTAT_SHP, shp_zip)
    extract_zip(shp_zip, shp_dir)
    download_file(URL_ESTAT_CSV, csv_zip)
    extract_zip(csv_zip, csv_dir)

    shp_files = sorted(shp_dir.rglob("*.shp"))
    if not shp_files:
        raise FileNotFoundError("No shapefile found in e-Stat 5234 archive.")
    mesh_gdf = _read_vector_file(shp_files[0]).to_crs(EPSG_CALC)
    mesh_gdf = mesh_gdf[mesh_gdf.geometry.intersects(aoi_gdf.geometry.union_all())].copy()

    # Find mesh code column (e-Stat DBF header may be 'KEY_CODE' or garbled '属性2')
    key_col = next((c for c in mesh_gdf.columns if "KEY_CODE" in c.upper()), None)
    if key_col is None:
        key_col = next(
            (
                c
                for c in mesh_gdf.columns
                if c != "geometry" and mesh_gdf[c].astype(str).str.match(r"^\d{9}$").any()
            ),
            mesh_gdf.columns[0],
        )
    mesh_gdf["KEY_CODE"] = mesh_gdf[key_col].astype(str).str.strip()

    # Load e-Stat CSV/TXT (row 0 = machine code, row 1 = Japanese header)
    csv_files = sorted(list(csv_dir.rglob("*.txt")) + list(csv_dir.rglob("*.csv")))
    if not csv_files:
        raise FileNotFoundError("No CSV/TXT file found in e-Stat T001101 archive.")

    raw_df = pd.read_csv(csv_files[0], encoding="cp932", dtype=str, low_memory=False)
    jp_header = raw_df.iloc[0].fillna("").astype(str).to_dict()
    df = raw_df.iloc[1:].copy().reset_index(drop=True)

    csv_key_col = "KEY_CODE" if "KEY_CODE" in df.columns else df.columns[0]
    df["KEY_CODE"] = df[csv_key_col].astype(str).str.strip()

    # Dynamically identify total population and 65+ population columns from Japanese header
    import unicodedata

    pop_total_col: str | None = None
    pop_65_col: str | None = None
    for col, jp_name in jp_header.items():
        clean = unicodedata.normalize("NFKC", jp_name).replace(" ", "")
        if (
            ("人口(総数)" in clean or "人口総数" in clean)
            and "総数" in clean
            and "男" not in clean
            and "女" not in clean
        ):
            if pop_total_col is None:
                pop_total_col = col
        if (
            "65歳以上" in clean
            and "総数" in clean
            and "男" not in clean
            and "女" not in clean
            and "割合" not in clean
            and "世帯" not in clean
        ):
            if pop_65_col is None:
                pop_65_col = col

    # Fallback by standard T001102 column IDs if Japanese phrasing differs
    if pop_total_col is None:
        for cand in ("T001102001", "T001101001"):
            if cand in df.columns:
                pop_total_col = cand
                break
    if pop_65_col is None:
        for cand in ("T001102019", "T001101019"):
            if cand in df.columns:
                pop_65_col = cand
                break
    if pop_65_col is None:
        for col, jp_name in jp_header.items():
            clean = unicodedata.normalize("NFKC", jp_name).replace(" ", "")
            if (
                "65歳以上" in clean
                and "割合" not in clean
                and "世帯" not in clean
                and "男" not in clean
                and "女" not in clean
            ):
                pop_65_col = col
                break

    if pop_total_col is None or pop_65_col is None:
        raise RuntimeError(
            f"Could not identify population columns in e-Stat CSV. Headers: {jp_header}"
        )

    # Track suppressed '*' or missing '-' values within AOI meshes
    df_sub = df[["KEY_CODE", pop_total_col, pop_65_col]].copy()
    merged = mesh_gdf.merge(df_sub, on="KEY_CODE", how="left")

    suppressed_total = int((merged[pop_total_col].astype(str).str.strip() == "*").sum())
    suppressed_65 = int((merged[pop_65_col].astype(str).str.strip() == "*").sum())
    missing_rows = int(merged[pop_total_col].isna().sum())

    merged["pop_total"] = pd.to_numeric(merged[pop_total_col], errors="coerce").fillna(0.0)
    merged["pop_65plus"] = pd.to_numeric(merged[pop_65_col], errors="coerce").fillna(0.0)
    merged["area_km2"] = merged.geometry.area / 1e6
    merged["pop_65_density_km2"] = np.where(
        merged["area_km2"] > 0, merged["pop_65plus"] / merged["area_km2"], 0.0
    )
    keep_cols = [
        "KEY_CODE",
        "pop_total",
        "pop_65plus",
        "area_km2",
        "pop_65_density_km2",
        "geometry",
    ]
    merged = gpd.GeoDataFrame(merged[keep_cols].copy(), geometry="geometry", crs=EPSG_CALC)

    stats = {
        "mesh_count_aoi": int(len(merged)),
        "pop_total_col": pop_total_col,
        "pop_total_label": jp_header.get(pop_total_col, ""),
        "pop_65_col": pop_65_col,
        "pop_65_label": jp_header.get(pop_65_col, ""),
        "suppressed_total_count": suppressed_total,
        "suppressed_65_count": suppressed_65,
        "unmatched_mesh_count": missing_rows,
    }
    logger.info("Loaded e-Stat 500m meshes in AOI: %s", stats)
    return merged, stats


def fetch_osm_data(aoi_gdf: gpd.GeoDataFrame) -> tuple[nx.MultiDiGraph, gpd.GeoDataFrame]:
    """Fetch OSM walkable road network and railway geometries for AOI + 1.5km buffer."""
    graph_path = DATA_CACHE_DIR / "osm_walk_himeji.graphml"
    rail_path = GEOJSON_DIR / "railways_aoi.geojson"

    buf_6673 = aoi_gdf.geometry.buffer(NETWORK_BUFFER_M).union_all()
    buf_wgs = gpd.GeoSeries([buf_6673], crs=EPSG_CALC).to_crs(EPSG_WGS84).iloc[0]

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(DATA_CACHE_DIR / "osmnx_cache")

    if graph_path.exists():
        logger.info("Loading cached OSM walk graph: %s", graph_path)
        g_proj = ox.load_graphml(graph_path)
    else:
        logger.info("Downloading OSM walkable road network...")
        g_wgs = ox.graph_from_polygon(buf_wgs, network_type="walk", simplify=True)
        g_proj = ox.project_graph(g_wgs, to_crs=EPSG_CALC)
        ox.save_graphml(g_proj, graph_path)

    if rail_path.exists():
        rail_gdf = gpd.read_file(rail_path).to_crs(EPSG_CALC)
    else:
        logger.info("Downloading OSM railway features...")
        rail_raw = ox.features_from_polygon(buf_wgs, tags={"railway": ["rail", "light_rail"]})
        rail_lines = rail_raw[
            rail_raw.geometry.geom_type.isin(["LineString", "MultiLineString"])
        ].copy()
        keep_cols = [
            c for c in ("name", "railway", "operator", "geometry") if c in rail_lines.columns
        ]
        rail_gdf = rail_lines[keep_cols].to_crs(EPSG_CALC)
        rail_gdf.to_crs(EPSG_WGS84).to_file(rail_path, driver="GeoJSON")

    logger.info(
        "OSM data ready: nodes=%d, edges=%d, railways=%d",
        g_proj.number_of_nodes(),
        g_proj.number_of_edges(),
        len(rail_gdf),
    )
    return g_proj, rail_gdf
