"""
Import before rasterio / geopandas / pyproj.

The rasterio, pyogrio and pyproj wheels each bundle their own PROJ and GDAL data. A
system-wide PROJ_LIB / PROJ_DATA / GDAL_DATA (PostGIS on Windows sets these) overrides
the bundled data with an older, incompatible proj.db, and EPSG lookups then fail with
"DATABASE.LAYOUT.VERSION.MINOR = 2 whereas a number >= 6 is expected". Drop those
variables for this process when they point outside the active environment.
"""
import os
import sys
import logging
from pathlib import Path

logging.getLogger("rasterio").setLevel(logging.ERROR)

_prefix = Path(sys.prefix).resolve()
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    _val = os.environ.get(_var)
    if _val and _prefix not in Path(_val).resolve().parents:
        del os.environ[_var]