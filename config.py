from __future__ import annotations

import os
from pathlib import Path


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MANUAL_DIR = DATA_DIR / "manual"
CACHE_DIR = BASE_DIR / "cache"
HTML_CACHE_DIR = CACHE_DIR / "release_pages"
WASDE_CACHE_DIR = CACHE_DIR / "wasde_xls"
PRICE_CACHE_DIR = CACHE_DIR / "prices"
OUTPUT_DIR = BASE_DIR / "output"

for path in [DATA_DIR, MANUAL_DIR, CACHE_DIR, HTML_CACHE_DIR, WASDE_CACHE_DIR, PRICE_CACHE_DIR, OUTPUT_DIR]:
    path.mkdir(parents=True, exist_ok=True)

WASDE_ROOT = "https://esmis.nal.usda.gov"
WASDE_RELEASE_PAGE = f"{WASDE_ROOT}/publication/world-agricultural-supply-and-demand-estimates"

SAMPLE_START_MONTH = "2013-01"
SAMPLE_END_MONTH = "2024-12"

EVENT_ESTIMATION_START = -60
EVENT_ESTIMATION_END = -10
EVENT_WINDOWS = {
    "car_m5_m1": (-5, -1),
    "car_m1_p1": (-1, 1),
    "car_0_0": (0, 0),
    "car_0_p5": (0, 5),
}
GROWING_SEASON_MONTHS = {5, 6, 7, 8}

PREDICTOR_TEMPLATE_COLUMNS = [
    "date",
    "signal_date",
    "ndvi_anomaly",
    "precip_anomaly",
    "temp_anomaly",
    "pdsi",
    "inventory_to_use",
    "basis",
    "notes",
]
