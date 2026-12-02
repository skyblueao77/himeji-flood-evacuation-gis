# 姫路市中心部・下流低平地 防災空間解析パイプライン

兵庫県姫路市中心部・下流低平地を対象とした、オープンデータに基づく空間解析・リモートセンシング（不浸透域抽出）・避難アクセシビリティ評価パイプラインです。

## 対象範囲・測地系
- **対象自治体**: 兵庫県姫路市（市区町村コード `28201`、1次メッシュ `5234` 内の中心部・下流低平地）
- **解析用座標系**: JGD2011 / 平面直角座標系 第V系（`EPSG:6673`）
- **タイル重畳表示用**: Webメルカトル（`EPSG:3857`、描画時のみ変換・中心緯度 34.82°N に基づく真距離補正スケールバー適用）

## 主な成果物（`outputs/`）
- `fig1_aerial_comparison.png`: 1979〜1983年空中写真（地理院 `gazo2`）vs 最新シームレス空中写真（`seamlessphoto`）比較図
- `fig2_ndvi_vs_gpu_impervious.png`: Sentinel-2 L2A による従来 NDVI しきい値法 vs GPU 事前学習済みモデル不浸透域抽出比較図
- `fig3_evacuation_priority_map.png`: 65歳以上人口密度 × 浸水想定区域（A31） × 避難施設（P20） × OSM 歩行者道路・鉄道分断 重点支援エリアマップ
- `validation_table.csv`: 国土数値情報 L03-b（2021年）参照データに基づく精度検証表
- `summary_metrics.json`: 定量サマリー・使用衛星メタデータ・各データ基準年度・EPSGコード
- `limitations_log.md`: データ欠損・雲/影誤分類・座標系・OSMネットワーク制約メモ
- `outputs/geojson/`: パイプライン実行時に自動生成される GeoJSON 出力先（第三者データの直接再配布および ODbL 適用・大容量化を避けるため `.gitignore` で除外しています）

## 環境構築・品質検査（uv / ruff）
```bash
uv sync
uv run ruff check .
uv run ruff format --check .
```

## 実行方法
ローカルの CLI エントリポイントを実行するか、`notebooks/himeji_spatial_analysis.ipynb` を GPU 環境（Google Colab 等）で実行します：
```bash
uv run python -m himeji_gis.run_pipeline
```

## データ出典・ライセンス表記

本リポジトリのソースコードは [MIT License](LICENSE) のもとで公開されています。同梱する解析結果図表（`outputs/*.png`）およびパイプライン実行時に取得・利用するオープンデータ／事前学習済みモデルには、それぞれ以下の利用規約・ライセンスが適用されます。

| データ / モデル | 提供元 / 作成者 | ライセンス / 利用規約 | 出典・帰属表記 |
| --- | --- | --- | --- |
| 地理院タイル（`gazo2`, `seamlessphoto`, `pale`） | 国土地理院 | 国土地理院コンテンツ利用規約（政府標準利用規約 第2.0版 / CC BY 4.0 互換） | 出典：国土地理院 地理院タイル |
| 国土数値情報（N03 2024年, L03-b 2021年, A31a-24 2024年, P20 2012年） | 国土交通省 | 国土数値情報利用規約（政府標準利用規約 第2.0版 / CC BY 4.0 互換） | 出典：国土交通省 国土数値情報ダウンロードサイト |
| 令和2年国勢調査 500mメッシュ人口統計（2020年） | 総務省統計局（e-Stat） | 政府標準利用規約 第2.0版（CC BY 4.0 互換） | 出典：総務省統計局 令和2年国勢調査（e-Stat） |
| 歩行者道路網・鉄道路線データ | OpenStreetMap | Open Database License (ODbL) 1.0 | © OpenStreetMap contributors |
| Sentinel-2 L2A 衛星画像（Earth Search v1 経由） | Copernicus / ESA | Copernicus Sentinel データ利用規約 | Contains modified Copernicus Sentinel data (2026) |
| SegFormer 事前学習済みモデル | Hugging Face Hub (`songhieng/segformer-b0-landcover-sen2lulc`, `wu-pr-gw/segformer-b2-finetuned-with-LoveDA`) | 各モデルリポジトリ記載のライセンスに準拠（重みは同梱せず実行時に参照） | 各モデル提供元 |

## 研究倫理・利用上の注意（免責事項）
- **防災・避難判断への非適用**: 本リポジトリの解析結果・図表・指標はオープンデータを用いた空間解析手法の検証および研究・技術参考資料であり、実際の災害時の避難判断や防災計画には使用しないでください。実際の避難にあたっては、**姫路市公式の最新ハザードマップおよび最新の指定緊急避難場所情報**を必ずご確認ください。
- **データの基準年・解像度制約**: 避難施設データ（P20）は 2012年時点のデータであり統廃合・新設や洪水時垂直避難可否の属性差異が含まれます。また、OpenStreetMap の歩行者道路網および鉄道高架・アンダーパス等の通行可否には登録漏れや災害時冠水リスクが反映されていません。詳細は [`outputs/limitations_log.md`](outputs/limitations_log.md) をご参照ください。
- **統計秘匿の扱い**: 国勢調査 500mメッシュにおいて秘匿（`*`）とされている小地域は個人・世帯特定防止の観点から原データの秘匿処理を尊重し、一律 0 人として保守的に計上しています。
