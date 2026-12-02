"""Japanese font configuration helpers for Matplotlib on Windows and Linux/Colab."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

logger = logging.getLogger(__name__)

CANDIDATE_FONT_PATHS = [
    # Linux / Google Colab (fonts-noto-cjk / fonts-ipafont)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKjp-Regular.otf",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/usr/share/fonts/truetype/ipaexg/ipaexg.ttf",
    # Windows
    "C:/Windows/Fonts/YuGothM.ttc",
    "C:/Windows/Fonts/YuGothR.ttc",
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
    "C:/Windows/Fonts/BIZ-UDGothicR.ttc",
]


def setup_japanese_font() -> str:
    """Register and configure a Japanese-capable font for Matplotlib.

    Returns the configured font family name.
    """
    for font_path_str in CANDIDATE_FONT_PATHS:
        font_path = Path(font_path_str)
        if font_path.exists():
            try:
                font_manager.fontManager.addfont(str(font_path))
                prop = font_manager.FontProperties(fname=str(font_path))
                font_name = prop.get_name()
                mpl.rcParams["font.family"] = font_name
                mpl.rcParams["axes.unicode_minus"] = False
                logger.info("Configured Japanese font: %s (%s)", font_name, font_path)
                return font_name
            except Exception as exc:  # pragma: no cover - fallback loop
                logger.warning("Failed to load font %s: %s", font_path, exc)

    # Search already discovered system fonts
    available_names = {f.name for f in font_manager.fontManager.ttflist}
    for fallback_name in (
        "Noto Sans CJK JP",
        "Noto Sans JP",
        "IPAexGothic",
        "IPAGothic",
        "Yu Gothic",
        "Meiryo",
        "MS Gothic",
    ):
        if fallback_name in available_names:
            mpl.rcParams["font.family"] = fallback_name
            mpl.rcParams["axes.unicode_minus"] = False
            logger.info("Configured discovered Japanese font: %s", fallback_name)
            return fallback_name

    logger.warning("No Japanese font found; characters may render as fallback glyphs.")
    mpl.rcParams["axes.unicode_minus"] = False
    return str(mpl.rcParams.get("font.family", "sans-serif"))
