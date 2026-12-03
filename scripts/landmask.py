"""
Static-clutter mask: drop detections that sit on (or within buffer_m of) land.

Land polygons come from data/coastline/<aoi>.parquet, made once per AOI by
prep_coastline.py (OSM land polygons clipped to the AOI). Loading is lazy and cached,
so importing this module never touches the disk.

    kept, n_dropped, applied = drop_land(detections, aoi, buffer_m=30)

Works in the AOI's UTM CRS so buffer_m is real metres, using a shapely STRtree with the
"dwithin" predicate (no polygon buffering needed).
"""
from functools import lru_cache
from pathlib import Path

import geoenv  # noqa: F401  (must precede geopandas / pyproj)
import geopandas as gpd
import numpy as np
import shapely
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
COAST_DIR = ROOT / "data" / "coastline"


def coast_path(aoi_name):
    return COAST_DIR / f"{aoi_name}.parquet"


@lru_cache(maxsize=None)
def _land_tree(aoi_name, utm_epsg):
    path = coast_path(aoi_name)
    if not path.exists():
        return None
    land = gpd.read_parquet(path).to_crs(utm_epsg)
    return shapely.STRtree(land.geometry.values)


def drop_land(detections, aoi, buffer_m=30):
    """detections: list of dicts with lon/lat. Returns (kept, n_dropped, applied).
    applied=False means no coastline file exists for this AOI and nothing was filtered,
    so the caller must say so in the brief rather than imply the mask ran."""
    tree = _land_tree(aoi["name"], aoi["utm_epsg"])
    if tree is None:
        return list(detections), 0, False
    if not detections:
        return [], 0, True

    to_utm = Transformer.from_crs(4326, aoi["utm_epsg"], always_xy=True)
    x, y = to_utm.transform([d["lon"] for d in detections], [d["lat"] for d in detections])
    pts = shapely.points(np.asarray(x), np.asarray(y))
    if buffer_m > 0:
        hit_idx, _ = tree.query(pts, predicate="dwithin", distance=buffer_m)
    else:
        hit_idx, _ = tree.query(pts, predicate="intersects")
    on_land = set(hit_idx.tolist())
    kept = [d for i, d in enumerate(detections) if i not in on_land]
    return kept, len(on_land), True
