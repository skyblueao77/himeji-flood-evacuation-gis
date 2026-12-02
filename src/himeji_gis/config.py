"""Project configuration, AOI definition, coordinate reference systems, and data URLs."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_CACHE_DIR = PROJECT_ROOT / "data" / "cache"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
GEOJSON_DIR = OUTPUTS_DIR / "geojson"

# Coordinate Reference Systems (Strict adherence to EPSG:6673 for calculations)
EPSG_CALC = "EPSG:6673"  # JGD2011 / Japan Plane Rectangular CS V
EPSG_WEB = "EPSG:3857"  # Web Mercator (only for GSI tile overlay)
EPSG_WGS84 = "EPSG:4326"  # WGS84 geographic

# Target area: Himeji City center & downstream lowland (City code 28201, 1st mesh 5234)
MUNICIPALITY_CODE = "28201"
PRIMARY_MESH_CODE = "5234"
SECONDARY_MESH_NOTES = "5234-15, 5234-16, 5234-25, 5234-26 (within primary mesh 5234)"

# WGS84 Bounding Box covering Himeji Castle, JR Himeji Sta., Ichikawa/Yumesakigawa lowlands
AOI_BBOX_WGS84 = (134.615, 34.775, 134.745, 34.860)  # (min_lon, min_lat, max_lon, max_lat)
NETWORK_BUFFER_M = 1500.0  # Buffer around AOI for boundary-effect-free routing/shelters
CENTER_LAT_FOR_SCALE = 34.8175  # Reference latitude for Web Mercator scale correction

# GSI Tile URLs (Zoom 15)
# Note: In Himeji AOI, gazo4 (1987-1990) is 100% 404 and gazo3 (1984-1986) misses 110/143 tiles.
# gazo2 (1979-1983) provides 100% coverage of the study area.
GSI_TILE_ZOOM = 15
GSI_HIST_URL = "https://cyberjapandata.gsi.go.jp/xyz/gazo2/{z}/{x}/{y}.jpg"  # 1979-1983
GSI_SEAMLESS_URL = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg"
GSI_PALE_URL = "https://cyberjapandata.gsi.go.jp/xyz/pale/{z}/{x}/{y}.png"

# Sentinel-2 L2A STAC (Element84 Earth Search v1)
STAC_API_URL = "https://earth-search.aws.element84.com/v1"
STAC_COLLECTION = "sentinel-2-l2a"
SENTINEL_RES_M = 10.0

# Pretrained Segmentation Models (Hugging Face)
MODEL_SEN2LULC = "songhieng/segformer-b0-landcover-sen2lulc"
MODEL_LOVEDA = "wu-pr-gw/segformer-b2-finetuned-with-LoveDA"

# National Land Numerical Information (MLIT) - Free open ZIPs
URL_N03 = "https://nlftp.mlit.go.jp/ksj/gml/data/N03/N03-2024/N03-20240101_28_GML.zip"
URL_L03B = "https://nlftp.mlit.go.jp/ksj/gml/data/L03-b/L03-b-21/L03-b-21_5234-jgd2011_GML.zip"
URL_A31_HYOGO_SHP = "https://nlftp.mlit.go.jp/ksj/gml/data/A31a/A31a-24/A31a-24_28_10_SHP.zip"
URL_A31_KINKI_SHP = "https://nlftp.mlit.go.jp/ksj/gml/data/A31a/A31a-24/A31a-24_86_10_SHP.zip"
URL_A31_FALLBACK = "https://nlftp.mlit.go.jp/ksj/gml/data/A31/A31-20/A31-20_28_GML.zip"
URL_P20 = "https://nlftp.mlit.go.jp/ksj/gml/data/P20/P20-12/P20-12_28_GML.zip"

# e-Stat 2020 Census 500m Mesh (4th mesh within primary mesh 5234)
URL_ESTAT_SHP = (
    "https://www.e-stat.go.jp/gis/statmap-search/data"
    "?dlserveyId=H002005112020&code=5234&coordSys=1&format=shape&downloadType=5"
)
URL_ESTAT_CSV = (
    "https://www.e-stat.go.jp/gis/statmap-search/data?statsId=T001101&code=5234&downloadType=2"
)

# Data reference years for metadata & report transparency
DATA_REFERENCE_YEARS = {
    "gsi_historical_aerial": "1979-1983 (gazo2; gazo3は110/143欠損・gazo4は全域未整備のためgazo2を採用)",
    "gsi_latest_seamlessphoto": "最新シームレス空中写真（2007-2024年頃合成）",
    "mlit_n03_boundary": "2024",
    "mlit_l03b_landuse": "2021",
    "mlit_a31_flood": "2024 (想定最大規模・A31a-24 兵庫県管理+国管理SHP)",
    "mlit_p20_shelters": "2012",
    "estat_census_500m_mesh": "2020 (令和2年国勢調査)",
    "osm_network_railways": "2026 (OpenStreetMap取得時点)",
}

# Landmarks in Himeji (lon, lat) for cartographic annotation
HIMEJI_LANDMARKS = {
    "姫路城": (134.6939, 34.8394),
    "JR姫路駅": (134.6908, 34.8268),
    "飾磨": (134.6697, 34.7945),
    "広畑": (134.6290, 34.7920),
    "市川": (134.7195, 34.8170),
    "夢前川": (134.6365, 34.8120),
}


def ensure_dirs() -> None:
    """Create required workspace directories if missing."""
    for directory in (DATA_RAW_DIR, DATA_CACHE_DIR, OUTPUTS_DIR, GEOJSON_DIR):
        directory.mkdir(parents=True, exist_ok=True)
