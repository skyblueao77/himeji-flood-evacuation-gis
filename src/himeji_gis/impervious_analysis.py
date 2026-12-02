"""Impervious surface extraction (NDVI thresholds vs Pretrained SegFormer) & L03-b validation."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from rasterio.features import geometry_mask, rasterize
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

from .cartography import add_north_arrow, add_scale_bar
from .config import EPSG_CALC, MODEL_LOVEDA, MODEL_SEN2LULC, OUTPUTS_DIR
from .data_fetch import Sentinel2Data
from .fonts import setup_japanese_font

logger = logging.getLogger(__name__)

# MLIT L03-b land use codes:
# 0700: Building site, 0901: Road, 0902: Railway -> Impervious
# 1100: Inland water, 1400: Beach/sandbar, 1500: Marine water -> Water/non-land excluded from land eval
IMPERVIOUS_L03B_CODES = {"0700", "0901", "0902"}
WATER_EXCLUDED_L03B_CODES = {"1100", "1400", "1500"}


def _detect_l03b_code_col(l03b_gdf: gpd.GeoDataFrame) -> str:
    for cand in ("L03b_002", "土地利用種別"):
        if cand in l03b_gdf.columns:
            return cand
    for col in l03b_gdf.columns:
        if col != "geometry" and l03b_gdf[col].astype(str).str.match(r"^\d{4}$").any():
            return col
    raise RuntimeError(f"Could not detect L03-b land use code column in {list(l03b_gdf.columns)}")


def _rasterize_l03b_ground_truth(
    l03b_gdf: gpd.GeoDataFrame,
    aoi_gdf: gpd.GeoDataFrame,
    s2: Sentinel2Data,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rasterize L03-b polygons to 10m Sentinel-2 grid (EPSG:6673)."""
    code_col = _detect_l03b_code_col(l03b_gdf)
    l03b = l03b_gdf.copy()
    l03b["lu_code"] = l03b[code_col].astype(str).str.zfill(4)
    l03b["area_km2"] = l03b.geometry.area / 1e6

    code_summary = (
        l03b.groupby("lu_code")["area_km2"].sum().sort_values(ascending=False).round(4).to_dict()
    )
    logger.info("L03-b land use code distribution (km^2): %s", code_summary)

    shape = s2.red.shape
    aoi_union = aoi_gdf.geometry.union_all()
    inside_aoi = ~geometry_mask([aoi_union], out_shape=shape, transform=s2.transform, invert=False)

    # Rasterize classes: 1 = impervious, 2 = water/excluded, 0 = pervious land
    l03b_imp = l03b[l03b["lu_code"].isin(IMPERVIOUS_L03B_CODES)]
    l03b_wat = l03b[l03b["lu_code"].isin(WATER_EXCLUDED_L03B_CODES)]
    l03b_cov = l03b[l03b["lu_code"].notna()]

    imp_mask = (
        rasterize(
            [(g, 1) for g in l03b_imp.geometry],
            out_shape=shape,
            transform=s2.transform,
            fill=0,
            dtype=np.uint8,
        )
        == 1
    )
    water_mask = (
        rasterize(
            [(g, 1) for g in l03b_wat.geometry],
            out_shape=shape,
            transform=s2.transform,
            fill=0,
            dtype=np.uint8,
        )
        == 1
    )
    covered_mask = (
        rasterize(
            [(g, 1) for g in l03b_cov.geometry],
            out_shape=shape,
            transform=s2.transform,
            fill=0,
            dtype=np.uint8,
        )
        == 1
    )

    scl_bad = np.isin(s2.scl, [0, 1, 3, 8, 9, 10]) | (~np.isfinite(s2.red)) | (~np.isfinite(s2.nir))
    valid_land_eval = inside_aoi & covered_mask & (~water_mask) & (~scl_bad)

    gt_stats = {
        "code_col": code_col,
        "code_area_km2": code_summary,
        "other_1000_area_km2": float(code_summary.get("1000", 0.0)),
        "valid_eval_pixels": int(valid_land_eval.sum()),
        "valid_eval_area_km2": float(valid_land_eval.sum() * 100.0 / 1e6),
        "water_excluded_pixels": int((inside_aoi & water_mask).sum()),
        "scl_cloud_excluded_pixels": int((inside_aoi & scl_bad).sum()),
    }
    return imp_mask, valid_land_eval, gt_stats


def _sliding_window_segformer_probs(
    rgb_uint8: np.ndarray,
    model_id: str,
    target_class_ids: list[int],
    tile_size: int = 512,
    overlap: int = 64,
    batch_size: int = 16,
    device: str = "cpu",
) -> tuple[np.ndarray, float, dict[int, int]]:
    """Run batched sliding-window inference with a Hugging Face SegFormer model."""
    t0 = time.perf_counter()
    try:
        processor = SegformerImageProcessor.from_pretrained(model_id)
    except Exception:
        logger.warning("Falling back to default SegformerImageProcessor for %s", model_id)
        processor = SegformerImageProcessor(do_resize=False, do_rescale=True, do_normalize=True)
    model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device)
    model.eval()

    h, w, _ = rgb_uint8.shape
    stride = tile_size - overlap
    prob_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)

    wy = np.hanning(tile_size)[:, None] + 0.1
    wx = np.hanning(tile_size)[None, :] + 0.1
    window_weight = (wy * wx).astype(np.float32)

    y_starts = list(range(0, max(h - tile_size, 0) + 1, stride))
    if not y_starts or y_starts[-1] + tile_size < h:
        y_starts.append(max(h - tile_size, 0))
    x_starts = list(range(0, max(w - tile_size, 0) + 1, stride))
    if not x_starts or x_starts[-1] + tile_size < w:
        x_starts.append(max(w - tile_size, 0))

    coords = [(y0, x0) for y0 in y_starts for x0 in x_starts]
    class_counts: dict[int, int] = {}

    with torch.no_grad():
        for start in range(0, len(coords), batch_size):
            batch_coords = coords[start : start + batch_size]
            batch_imgs: list[Image.Image] = []
            batch_shapes: list[tuple[int, int, int, int, int, int]] = []

            for y0, x0 in batch_coords:
                y1 = min(y0 + tile_size, h)
                x1 = min(x0 + tile_size, w)
                patch = rgb_uint8[y0:y1, x0:x1]
                ph, pw, _ = patch.shape
                if ph < tile_size or pw < tile_size:
                    padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                    padded[:ph, :pw] = patch
                    patch_in = padded
                else:
                    patch_in = patch
                batch_imgs.append(Image.fromarray(patch_in))
                batch_shapes.append((y0, y1, x0, x1, ph, pw))

            inputs = processor(images=batch_imgs, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(**inputs).logits
            upsampled = torch.nn.functional.interpolate(
                logits,
                size=(tile_size, tile_size),
                mode="bilinear",
                align_corners=False,
            )
            probs = torch.softmax(upsampled, dim=1)
            preds_cls = torch.argmax(probs, dim=1).cpu().numpy()
            target_probs = sum(probs[:, cid] for cid in target_class_ids).cpu().numpy()

            for idx, (y0, y1, x0, x1, ph, pw) in enumerate(batch_shapes):
                w_slice = window_weight[:ph, :pw]
                prob_sum[y0:y1, x0:x1] += target_probs[idx, :ph, :pw] * w_slice
                weight_sum[y0:y1, x0:x1] += w_slice
                uniq, cnts = np.unique(preds_cls[idx, :ph, :pw], return_counts=True)
                for u, c in zip(uniq, cnts, strict=True):
                    class_counts[int(u)] = class_counts.get(int(u), 0) + int(c)

    elapsed = time.perf_counter() - t0
    prob_map = prob_sum / np.maximum(weight_sum, 1e-6)
    return prob_map, float(elapsed), class_counts


def _compute_metrics(pred: np.ndarray, gt: np.ndarray, eval_mask: np.ndarray, method: str) -> dict:
    p = pred[eval_mask].astype(bool)
    g = gt[eval_mask].astype(bool)
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    tn = int(np.logical_and(~p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    total = tp + fp + tn + fn
    acc = (tp + tn) / max(total, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    pred_area_km2 = float(p.sum() * 100.0 / 1e6)
    eval_area_km2 = float(total * 100.0 / 1e6)
    imp_ratio = float(p.sum() / max(total, 1))
    return {
        "method": method,
        "eval_area_km2": round(eval_area_km2, 4),
        "impervious_area_km2": round(pred_area_km2, 4),
        "impervious_rate_pct": round(imp_ratio * 100.0, 2),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "iou": round(iou, 4),
        "f1": round(f1, 4),
        "tp_pixels": tp,
        "fp_pixels": fp,
        "tn_pixels": tn,
        "fn_pixels": fn,
    }


def run_impervious_analysis(
    aoi_gdf: gpd.GeoDataFrame,
    l03b_gdf: gpd.GeoDataFrame,
    s2: Sentinel2Data,
    fig_path: Path | None = None,
    csv_path: Path | None = None,
) -> dict:
    """Run NDVI baselines and pretrained GPU/PyTorch SegFormer inference, validate against L03-b."""
    setup_japanese_font()
    if fig_path is None:
        fig_path = OUTPUTS_DIR / "fig2_ndvi_vs_gpu_impervious.png"
    if csv_path is None:
        csv_path = OUTPUTS_DIR / "validation_table.csv"
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    gt_imp, eval_mask, gt_stats = _rasterize_l03b_ground_truth(l03b_gdf, aoi_gdf, s2)

    eps = 1e-6
    ndvi = (s2.nir - s2.red) / (s2.nir + s2.red + eps)
    ndwi = (s2.green - s2.nir) / (s2.green + s2.nir + eps)  # McFeeters NDWI
    mndwi = (s2.green - s2.swir16) / (s2.green + s2.swir16 + eps)  # Xu MNDWI
    ndbi = (s2.swir16 - s2.nir) / (s2.swir16 + s2.nir + eps)

    # Diagnostic percentiles on valid land pixels
    for band_name, arr in [
        ("red", s2.red),
        ("green", s2.green),
        ("blue", s2.blue),
        ("nir", s2.nir),
        ("ndvi", ndvi),
    ]:
        vals = arr[eval_mask & np.isfinite(arr)]
        p5, p50, p95 = np.percentile(vals, [5, 50, 95]) if len(vals) > 0 else (0.0, 0.0, 0.0)
        logger.info("Land %s p5/p50/p95 = [%.4f, %.4f, %.4f]", band_name, p5, p50, p95)

    pred_ndvi_raw = ndvi < 0.20
    pred_ndvi_water = (ndvi < 0.20) & (ndwi < 0.0)
    pred_spectral = (ndvi < 0.25) & (ndbi > 0.0) & (mndwi < 0.0)

    # Prepare True Color uint8 RGB for pretrained SegFormer models
    rgb_float = np.stack([s2.red, s2.green, s2.blue], axis=-1)
    rgb_clean = np.nan_to_num(rgb_float, nan=0.0)
    rgb_uint8 = np.clip(rgb_clean / 0.30 * 255.0, 0, 255).astype(np.uint8)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = (
        torch.cuda.get_device_name(0) if device == "cuda" else "CPU fallback (CUDA unavailable)"
    )
    logger.info("Running SegFormer inference on device=%s (%s)", device, gpu_name)

    # Model 1: Sentinel-2 pretrained SegFormer (Sen2LULC, native 128x128, class 2 = built-up)
    prob_sen2lulc, time_sen2lulc, cls_sen2lulc = _sliding_window_segformer_probs(
        rgb_uint8,
        MODEL_SEN2LULC,
        target_class_ids=[2],
        tile_size=128,
        overlap=32,
        batch_size=16,
        device=device,
    )
    logger.info("Sen2LULC predicted class distribution: %s", cls_sen2lulc)
    pred_sen2lulc = prob_sen2lulc >= 0.50

    # Model 2: LoveDA pretrained SegFormer (native 512x512, class 2 = Building, class 3 = Road)
    prob_loveda, time_loveda, cls_loveda = _sliding_window_segformer_probs(
        rgb_uint8,
        MODEL_LOVEDA,
        target_class_ids=[2, 3],
        tile_size=512,
        overlap=64,
        batch_size=4,
        device=device,
    )
    logger.info("LoveDA predicted class distribution: %s", cls_loveda)
    pred_loveda = prob_loveda >= 0.50

    rows = [
        _compute_metrics(gt_imp, gt_imp, eval_mask, "L03-b (2021) 正解参照 [0700/0901/0902]"),
        _compute_metrics(
            pred_ndvi_raw, gt_imp, eval_mask, "従来法1: 単純NDVIしきい値法 (NDVI < 0.20)"
        ),
        _compute_metrics(
            pred_ndvi_water, gt_imp, eval_mask, "従来法2: 水域除外NDVI法 (NDVI < 0.20 & NDWI < 0)"
        ),
        _compute_metrics(
            pred_spectral,
            gt_imp,
            eval_mask,
            "参考: 複合スペクトル指標 (NDVI<0.25 & NDBI>0 & MNDWI<0)",
        ),
        _compute_metrics(
            pred_sen2lulc,
            gt_imp,
            eval_mask,
            f"GPU事前学習モデル1: SegFormer Sen2LULC ({MODEL_SEN2LULC})",
        ),
        _compute_metrics(
            pred_loveda, gt_imp, eval_mask, f"GPU事前学習モデル2: SegFormer LoveDA ({MODEL_LOVEDA})"
        ),
    ]
    val_df = pd.DataFrame(rows)
    val_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    logger.info(
        "Saved validation table: %s\n%s", csv_path, val_df[["method", "accuracy", "iou", "f1"]]
    )

    # Choose the better pretrained model as primary for Figure 2 display
    m1_row = rows[4]
    m2_row = rows[5]
    if m1_row["iou"] >= m2_row["iou"]:
        best_pred = pred_sen2lulc
        best_row = m1_row
        best_label = "SegFormer-B0 (Sen2LULC 事前学習済み)"
    else:
        best_pred = pred_loveda
        best_row = m2_row
        best_label = "SegFormer-B2 (LoveDA 事前学習済み)"

    # Also compute 100m-mesh aggregated validation for L03-b scale comparison
    mesh_eval = _compute_mesh_level_metrics(l03b_gdf, aoi_gdf, s2, pred_ndvi_water, best_pred)

    # Plot Figure 2 (2x2 comparison)
    _plot_fig2(
        s2=s2,
        aoi_gdf=aoi_gdf,
        rgb_uint8=rgb_uint8,
        gt_imp=gt_imp,
        eval_mask=eval_mask,
        pred_ndvi=pred_ndvi_water,
        ndvi_row=rows[2],
        pred_gpu=best_pred,
        gpu_row=best_row,
        gpu_label=best_label,
        output_path=fig_path,
    )

    return {
        "device": device,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "inference_time_sen2lulc_sec": round(time_sen2lulc, 2),
        "inference_time_loveda_sec": round(time_loveda, 2),
        "primary_gpu_model": best_label,
        "gt_stats": gt_stats,
        "validation_rows": rows,
        "mesh_level_100m_comparison": mesh_eval,
        "fig2_path": str(fig_path),
        "validation_csv_path": str(csv_path),
    }


def _compute_mesh_level_metrics(
    l03b_gdf: gpd.GeoDataFrame,
    aoi_gdf: gpd.GeoDataFrame,
    s2: Sentinel2Data,
    pred_ndvi: np.ndarray,
    pred_gpu: np.ndarray,
) -> dict:
    """Aggregate 10m predictions to 100m L03-b polygons by majority vote for scale-matched evaluation."""
    from rasterio.features import geometry_window

    code_col = _detect_l03b_code_col(l03b_gdf)
    l03b = l03b_gdf.copy()
    l03b["lu_code"] = l03b[code_col].astype(str).str.zfill(4)
    l03b = l03b[~l03b["lu_code"].isin(WATER_EXCLUDED_L03B_CODES)].copy()

    # Sample mean predicted fraction inside each 100m polygon bounds quickly using pixel coords
    inv_t = ~s2.transform
    gt_vals: list[int] = []
    ndvi_vals: list[int] = []
    gpu_vals: list[int] = []
    h, w = pred_ndvi.shape
    for _, row in l03b.iterrows():
        minx, miny, maxx, maxy = row.geometry.bounds
        c0, r1 = inv_t * (minx, miny)
        c1, r0 = inv_t * (maxx, maxy)
        r0i = max(0, int(np.floor(r0)))
        r1i = min(h, int(np.ceil(r1)))
        c0i = max(0, int(np.floor(c0)))
        c1i = min(w, int(np.ceil(c1)))
        if r1i <= r0i or c1i <= c0i:
            continue
        _ = geometry_window  # keep import hint clean if needed
        gt_vals.append(1 if row["lu_code"] in IMPERVIOUS_L03B_CODES else 0)
        ndvi_vals.append(1 if pred_ndvi[r0i:r1i, c0i:c1i].mean() >= 0.5 else 0)
        gpu_vals.append(1 if pred_gpu[r0i:r1i, c0i:c1i].mean() >= 0.5 else 0)

    if not gt_vals:
        return {}
    gt_arr = np.array(gt_vals, dtype=bool)
    ndvi_arr = np.array(ndvi_vals, dtype=bool)
    gpu_arr = np.array(gpu_vals, dtype=bool)
    mask = np.ones_like(gt_arr, dtype=bool)
    return {
        "mesh_count": int(len(gt_arr)),
        "ndvi_water_100m": _compute_metrics(ndvi_arr, gt_arr, mask, "NDVI(水域除外) 100m集約"),
        "gpu_best_100m": _compute_metrics(gpu_arr, gt_arr, mask, "GPUモデル 100m集約"),
    }


def _plot_fig2(
    s2: Sentinel2Data,
    aoi_gdf: gpd.GeoDataFrame,
    rgb_uint8: np.ndarray,
    gt_imp: np.ndarray,
    eval_mask: np.ndarray,
    pred_ndvi: np.ndarray,
    ndvi_row: dict,
    pred_gpu: np.ndarray,
    gpu_row: dict,
    gpu_label: str,
    output_path: Path,
) -> None:
    minx, miny, maxx, maxy = s2.bounds_6673
    extent = (minx, maxx, miny, maxy)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 12.2), dpi=300)
    cmap_bin = mcolors.ListedColormap(["#f1f5f9", "#dc2626", "#93c5fd"])
    # 0 = pervious land (light gray), 1 = impervious (red), 2 = water/excluded (light blue)

    def make_class_img(pred: np.ndarray) -> np.ndarray:
        arr = np.zeros_like(pred, dtype=np.uint8)
        arr[pred] = 1
        arr[~eval_mask] = 2
        return arr

    # Panel (a): Sentinel-2 True Color
    ax0 = axes[0, 0]
    ax0.imshow(rgb_uint8, extent=extent, origin="upper")
    aoi_gdf.boundary.plot(ax=ax0, edgecolor="#06b6d4", linewidth=1.6)
    ax0.set_title(
        f"(a) Sentinel-2 L2A トゥルーカラー（撮像日: {s2.acquisition_date} / 被雲率: {s2.product_cloud_cover:.1f}%）",
        fontsize=11,
        fontweight="bold",
    )

    # Panel (b): L03-b Ground Truth
    ax1 = axes[0, 1]
    ax1.imshow(make_class_img(gt_imp), extent=extent, origin="upper", cmap=cmap_bin, vmin=0, vmax=2)
    aoi_gdf.boundary.plot(ax=ax1, edgecolor="#0f172a", linewidth=1.3)
    ax1.set_title(
        "(b) 正解参照：国土数値情報 L03-b（2021年 建物・道路・鉄道）",
        fontsize=11,
        fontweight="bold",
    )

    # Panel (c): NDVI + Water Mask
    ax2 = axes[1, 0]
    ax2.imshow(
        make_class_img(pred_ndvi), extent=extent, origin="upper", cmap=cmap_bin, vmin=0, vmax=2
    )
    aoi_gdf.boundary.plot(ax=ax2, edgecolor="#0f172a", linewidth=1.3)
    ax2.set_title(
        f"(c) 従来法：水域除外NDVI法（Acc={ndvi_row['accuracy']:.3f}, IoU={ndvi_row['iou']:.3f}, F1={ndvi_row['f1']:.3f}）",
        fontsize=11,
        fontweight="bold",
    )

    # Panel (d): Pretrained GPU SegFormer
    ax3 = axes[1, 1]
    ax3.imshow(
        make_class_img(pred_gpu), extent=extent, origin="upper", cmap=cmap_bin, vmin=0, vmax=2
    )
    aoi_gdf.boundary.plot(ax=ax3, edgecolor="#0f172a", linewidth=1.3)
    ax3.set_title(
        f"(d) GPU事前学習モデル：{gpu_label}（Acc={gpu_row['accuracy']:.3f}, IoU={gpu_row['iou']:.3f}, F1={gpu_row['f1']:.3f}）",
        fontsize=11,
        fontweight="bold",
    )

    for idx, ax in enumerate(axes.ravel()):
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        add_scale_bar(ax, length_m=2000.0, is_web_mercator=False, x_frac=0.03, y_frac=0.04)
        add_north_arrow(ax, x_frac=0.94, y_frac=0.87)
        if idx == 1:
            handles = [
                mpatches.Patch(color="#dc2626", label="不浸透域（建物・道路・鉄道等）"),
                mpatches.Patch(color="#f1f5f9", label="透水・植生・農地等"),
                mpatches.Patch(color="#93c5fd", label="水域・評価対象外（AOI外/雲・影）"),
                mpatches.Patch(
                    facecolor="none",
                    edgecolor="#0f172a",
                    linewidth=1.3,
                    label="解析対象範囲（AOI）",
                ),
            ]
            ax.legend(
                handles=handles,
                loc="lower right",
                fontsize=8.5,
                framealpha=0.92,
                edgecolor="#94a3b8",
            )

    fig.suptitle(
        "図2 Sentinel-2 L2A による従来NDVI法とGPU事前学習済みモデルの不浸透域抽出比較（EPSG:6673）",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.015,
        f"出典：Copernicus Sentinel-2 L2A（{s2.scene_id}, 撮像日 {s2.acquisition_date}）、"
        f"国土数値情報 L03-b（2021年）・N03（2024年）\n"
        f"解析・面積計算座標系：{EPSG_CALC}（JGD2024（水平座標はJGD2011から継承）平面直角座標系 第V系, 解像度 10m）",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#334155",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.07, wspace=0.06, hspace=0.14)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", output_path)
