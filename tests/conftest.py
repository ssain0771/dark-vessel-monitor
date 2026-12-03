import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import geoenv  # noqa: E402,F401  (before any rasterio / geopandas import in tests)
