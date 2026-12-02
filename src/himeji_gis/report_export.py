"""Export quantitative summary_metrics.json and evidence-based limitations_log.md."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .config import (
    AOI_BBOX_WGS84,
    DATA_REFERENCE_YEARS,
    EPSG_CALC,
    EPSG_WEB,
    MUNICIPALITY_CODE,
    OUTPUTS_DIR,
    PRIMARY_MESH_CODE,
    SECONDARY_MESH_NOTES,
)
from .data_fetch import GSITileMosaic, Sentinel2Data

logger = logging.getLogger(__name__)


def export_summary_and_limitations(
    aoi_area_km2: float,
    s2: Sentinel2Data,
    hist_mosaic: GSITileMosaic,
    seamless_mosaic: GSITileMosaic,
    pale_mosaic: GSITileMosaic,
    impervious_res: dict,
    evacuation_res: dict,
    estat_stats: dict,
    summary_path: Path | None = None,
    limitations_path: Path | None = None,
) -> tuple[Path, Path]:
    """Write summary_metrics.json and limitations_log.md."""
    if summary_path is None:
        summary_path = OUTPUTS_DIR / "summary_metrics.json"
    if limitations_path is None:
        limitations_path = OUTPUTS_DIR / "limitations_log.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    # Extract key rows from validation_rows
    rows_by_prefix = {r["method"]: r for r in impervious_res["validation_rows"]}
    gt_row = next(r for m, r in rows_by_prefix.items() if m.startswith("L03-b"))
    ndvi_row = next(r for m, r in rows_by_prefix.items() if "従来法2" in m)
    ndvi_raw_row = next(r for m, r in rows_by_prefix.items() if "従来法1" in m)
    sen2_row = next(r for m, r in rows_by_prefix.items() if "GPU事前学習モデル1" in m)
    loveda_row = next(r for m, r in rows_by_prefix.items() if "GPU事前学習モデル2" in m)

    summary = {
        "study_area": {
            "municipality_name": "兵庫県姫路市（中心部・下流低平地）",
            "municipality_code": MUNICIPALITY_CODE,
            "primary_mesh_code": PRIMARY_MESH_CODE,
            "secondary_mesh_note": SECONDARY_MESH_NOTES,
            "aoi_bbox_wgs84": list(AOI_BBOX_WGS84),
            "aoi_area_km2": round(aoi_area_km2, 4),
            "valid_land_eval_area_km2": impervious_res["gt_stats"]["valid_eval_area_km2"],
        },
        "coordinate_systems": {
            "calculation_crs": EPSG_CALC,
            "calculation_crs_name": "JGD2011 / Japan Plane Rectangular CS V",
            "tile_overlay_crs": EPSG_WEB,
            "tile_overlay_crs_name": "WGS 84 / Pseudo-Mercator (GSI tile display only)",
        },
        "data_reference_years": DATA_REFERENCE_YEARS,
        "satellite_metadata": {
            "provider": "Element84 Earth Search v1 (Sentinel-2 L2A)",
            "scene_id": s2.scene_id,
            "acquisition_date": s2.acquisition_date,
            "product_cloud_cover_pct": round(s2.product_cloud_cover, 2),
            "aoi_scl_cloud_shadow_pct": round(s2.aoi_cloud_shadow_ratio * 100.0, 2),
            "aoi_nodata_pct": round(s2.nodata_ratio * 100.0, 2),
            "reflectance_scaling": s2.scale_offset_note,
            "spatial_resolution_m": 10.0,
        },
        "gsi_tiles_metadata": {
            "zoom": hist_mosaic.zoom,
            "historical_layer": "gazo2 (1979-1983)",
            "gazo2_missing_tiles": hist_mosaic.missing_tiles,
            "gazo2_total_tiles": hist_mosaic.total_tiles,
            "gazo3_observed_missing_tiles": "110 / 143 (76.9% missing in Himeji AOI)",
            "gazo4_observed_status": "100% 404 in Himeji AOI",
            "seamlessphoto_missing_tiles": seamless_mosaic.missing_tiles,
            "pale_missing_tiles": pale_mosaic.missing_tiles,
        },
        "impervious_analysis": {
            "execution_device": impervious_res["device"],
            "gpu_name": impervious_res["gpu_name"],
            "torch_version": impervious_res["torch_version"],
            "inference_time_sen2lulc_sec": impervious_res["inference_time_sen2lulc_sec"],
            "inference_time_loveda_sec": impervious_res["inference_time_loveda_sec"],
            "primary_gpu_model": impervious_res["primary_gpu_model"],
            "l03b_ground_truth_impervious_rate_pct": gt_row["impervious_rate_pct"],
            "ndvi_raw_impervious_rate_pct": ndvi_raw_row["impervious_rate_pct"],
            "ndvi_water_masked_impervious_rate_pct": ndvi_row["impervious_rate_pct"],
            "segformer_sen2lulc_impervious_rate_pct": sen2_row["impervious_rate_pct"],
            "segformer_loveda_impervious_rate_pct": loveda_row["impervious_rate_pct"],
            "validation_summary": {
                "ndvi_raw": ndvi_raw_row,
                "ndvi_water_masked": ndvi_row,
                "segformer_sen2lulc": sen2_row,
                "segformer_loveda": loveda_row,
            },
            "mesh_level_100m_comparison": impervious_res["mesh_level_100m_comparison"],
            "l03b_landuse_area_km2": impervious_res["gt_stats"]["code_area_km2"],
        },
        "evacuation_and_flood_analysis": evacuation_res,
        "estat_census_qa": estat_stats,
    }

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build evidence-based limitations_log.md
    l03b_other = impervious_res["gt_stats"].get("other_1000_area_km2", 0.0)
    mesh_100 = impervious_res.get("mesh_level_100m_comparison", {})
    gpu_100_iou = mesh_100.get("gpu_best_100m", {}).get("iou", "N/A")
    ndvi_100_iou = mesh_100.get("ndvi_water_100m", {}).get("iou", "N/A")

    limitations_md = f"""# 解析上の制約・限界および品質確認ログ

本メモは、兵庫県姫路市中心部・下流低平地（市区町村コード `{MUNICIPALITY_CODE}`、1次メッシュ `{PRIMARY_MESH_CODE}`）の防災空間解析パイプライン実行時に実測されたデータ欠損・誤差要因・仕様上の制約を整理したものである。

---

## 1. 測地系・座標系および地域メッシュ表記の制約
- **解析計算と表示座標系の分離**：距離・面積・人口密度・避難到達圏の算出はすべて **JGD2011 / 平面直角座標系 第V系（`{EPSG_CALC}`）** で実施した。地理院タイル重畳時のみ **Webメルカトル（`{EPSG_WEB}`）** へ変換し、図1・図3のスケールバーは対象中心緯度（34.82°N）におけるメルカトル拡大率（`1 / cos(34.82°)` ≒ 1.218）を補正して描画した。Webメルカトル上で直接距離・面積を算出すると約21.8%の距離過大評価（面積で約48%過大評価）が生じるため、解析計算では一切使用していない。
- **「2次メッシュ 5234」表記の補足**：標準地域メッシュ体系において `5234` は **1次メッシュコード**（約80km四方、姫路市を含む領域）であり、本解析の姫路市中心部・下流低平地AOI（約 `{aoi_area_km2:.2f}` km²）は 1次メッシュ `5234` 内の2次メッシュ（`{SECONDARY_MESH_NOTES}` 等）に該当する。

---

## 2. 衛星画像・土地被覆分類（図2・表1）における制約と誤差要因
- **使用 Sentinel-2 L2A シーンの条件**：
  - シーンID: `{s2.scene_id}`（撮像日: `{s2.acquisition_date}`）
  - プロダクト全体被雲率: `{s2.product_cloud_cover:.2f}%`、AOI内 SCL（Scene Classification Layer）による雲・雲影割合: `{s2.aoi_cloud_shadow_ratio * 100:.2f}%`、無データ割合: `{s2.nodata_ratio * 100:.2f}%`。
  - 反射率変換仕様: `{s2.scale_offset_note}`（Earth Search COG は変換時にオフセット除去済み画素値であるにもかかわらず STAC メタデータに `offset=-0.1` が残存していたため、実画素5パーセンタイル検証に基づき二重減算を回避する補正を実施）。
- **正解データ L03-b（2021年）と Sentinel-2（10m）の解像度・年次ギャップ（ミクセル問題）**：
  - L03-b は **100mメッシュ** 単位で卓越土地利用を割り当てたデータ（基準年 2021年）である一方、Sentinel-2 は **10mピクセル** 単位である。公園内の建物・舗装路、街区内の街路樹・庭木、幅員10m未満の細街路などは 100mメッシュ代表値と10mスペクトル応答が一致せず、ピクセル単位比較では境界誤差・ミクセル誤差が生じる（参考：100mメッシュ多数決集約時の IoU は NDVI法 `{ndvi_100_iou}` vs GPUモデル `{gpu_100_iou}`）。
  - L03-b で「建物用地（0700）・道路（0901）・鉄道（0902）」を不浸透域と定義したが、「その他の用地（1000）」が AOI 内に `{l03b_other:.3f}` km² 存在し、工場構内の舗装ヤードや駐車場等が含まれる一方、裸地や建設中用地も混在するため偽陽性/偽陰性の要因となる。
- **従来 NDVI しきい値法の誤分類事例**：
  - 単純 NDVI しきい値法（`NDVI < 0.20`）では、市川・夢前川・姫路城外濠・沿岸部の **水域や影（建物影・地形影）** も低NDVI値を示すため不浸透域として過剰抽出される（水域除外前の不浸透域率 `{ndvi_raw_row["impervious_rate_pct"]}%` → `NDWI < 0` による水域マスク適用後 `{ndvi_row["impervious_rate_pct"]}%`）。
  - 刈り取り後の水田や乾燥裸地も低NDVIとなり、周辺農地での誤分類（FP）が発生しやすい。
- **事前学習済みモデルのドメインシフトと推論環境**：
  - 事前学習済みモデルのうち、`wu-pr-gw/segformer-b2-finetuned-with-LoveDA` は Precision `{loveda_row["precision"]}` と建物・密集街区の検出確度は高いものの、高分解能（0.3m）学習と10m Sentinel-2 間の解像度ドメインシフトにより細街路や低密度宅地の Recall が `{loveda_row["recall"]}`（IoU `{loveda_row["iou"]}`, F1 `{loveda_row["f1"]}`）にとどまった。一方、`songhieng/segformer-b0-landcover-sen2lulc` はインド域の Sentinel-2 7クラス分類（128×128パッチ）で学習されており、日本の都市景観・秋期撮像条件との地域・季節ドメインシフトにより Recall `{sen2_row["recall"]}`（IoU `{sen2_row["iou"]}`）と大きく低下した。
  - またゼロからの再学習を行わない方針上、日本の高密度密集市街地や白色屋根工場・大規模太陽光パネル等に対する微調整は未実施である。
  - 推論実行デバイス: `{impervious_res["device"]}`（`{impervious_res["gpu_name"]}`、PyTorch `{impervious_res["torch_version"]}`）。

---

## 3. 地理院空中写真タイル（図1）のデータ制約
- **1979〜1983年空中写真（`gazo2`）の適用理由**：国土地理院の第四期国土画像情報 `gazo4`（1987〜1990年）は姫路市AOI内で **100% 欠損（HTTP 404）**、第三期 `gazo3`（1984〜1986年）も **143タイル中110タイル（76.9%）が欠損** していることを実測確認した。そのため、1980年代前後で姫路市中心部〜沿岸部全域を欠損ゼロで網羅する第二期 `gazo2`（1979〜1983年）を採用した。
- タイル欠損数（Zoom {hist_mosaic.zoom}）：`gazo2` 欠損 `{hist_mosaic.missing_tiles}/{hist_mosaic.total_tiles}`、`seamlessphoto` 欠損 `{seamless_mosaic.missing_tiles}/{seamless_mosaic.total_tiles}`、`pale` 欠損 `{pale_mosaic.missing_tiles}/{pale_mosaic.total_tiles}`。
- 空中写真の撮影年はタイル範囲内で局所的に数年幅があり、色調・オルソ補正精度も1980年代アナログ写真と最新写真で異なるため、ピクセル単位の直接差分ではなく目視判読比較に留める必要がある。

---

## 4. 人口・浸水想定・避難アクセス解析（図3）の制約
- **e-Stat 国勢調査 500mメッシュ（2020年）の秘匿・基準年制約**：
  - 統計表 `{estat_stats["pop_total_col"]}`（{estat_stats["pop_total_label"]}）および `{estat_stats["pop_65_col"]}`（{estat_stats["pop_65_label"]}）を使用。AOI内メッシュ `{estat_stats["mesh_count_aoi"]}` 件のうち、総人口秘匿（`*`）は `{estat_stats["suppressed_total_count"]}` 件、65歳以上人口秘匿（`*`）は `{estat_stats["suppressed_65_count"]}` 件、未結合は `{estat_stats["unmatched_mesh_count"]}` 件であった（秘匿メッシュは0人として保守的に計上）。
  - 人口は500mメッシュ内一様分布と仮定してA31浸水区域との面積按分計算を行っており、実際の建物偏在（高台集落 vs 低平地住宅）を厳密反映していない。
- **避難施設 P20（2012年）と洪水時適格性の制約**：
  - 国土数値情報 P20 は整備基準年が **2012年** であり、その後の統廃合・新設避難所は反映されていない。また、地震用緊急避難場所と洪水時緊急避難場所（2階以上への垂直避難可否）の区別が属性上不完全であるため、浸水想定区域内の避難施設も到達先候補に含まれている点に留意が必要である。
- **OSM 歩行者道路ネットワークと鉄道分断モデルの制約**：
  - 避難到達距離は「500mメッシュ重心 → 最寄りOSM歩行者ノード（直線スナップ距離）→ OSM歩行者網（Dijkstra最短経路）→ 避難施設最寄りノード → 避難施設」として算出（到達不能孤立ノード該当メッシュ数: `{evacuation_res["osm_unreachable_mesh_count"]}` 件）。
  - OSMデータには私道・狭隘路・踏切・跨線橋・アンダーパス（高架下通路）の登録漏れや通行規制（浸水時のアンダーパス冠水通行止め）が含まれ得る。また、鉄道線路は平面交差の有無を問わず全線を分断候補として直線交差判定しており、実際の高架区間（JR山陽本線・新幹線高架下等）では通り抜け可能な箇所が存在する一方、浸水時にはアンダーパスが冠水して実効的分断が強まる可能性がある。
"""
    limitations_path.write_text(limitations_md, encoding="utf-8")
    logger.info("Exported %s and %s", summary_path, limitations_path)
    return summary_path, limitations_path
