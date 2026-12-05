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
LAND_SRC = ROOT / "data" / "raw" / "land_polygons.shp"      # OSM land polygons (ODbL)
REGION_DIR = COAST_DIR / "context"                          # per-AOI regional cache (gitignored)
REGION_KM = 350                                             # regional land radius
REGION_SIMPLIFY_M = 500


def coast_path(aoi_name):
    return COAST_DIR / f"{aoi_name}.parquet"


@lru_cache(maxsize=None)
def regional_land(aoi_name):
    """Land within REGION_KM of the AOI centre, in the AOI's UTM, simplified to
    REGION_SIMPLIFY_M (locator maps, distance offshore). Cached to REGION_DIR; built once
    from the raw OSM shapefile. None if neither exists."""
    from aois import get_aoi
    from shapely.geometry import box
    cache = REGION_DIR / f"{aoi_name}.parquet"
    if cache.exists():
        return gpd.read_parquet(cache)
    if not LAND_SRC.exists():
        return None
    aoi = get_aoi(aoi_name)
    w, s, e, n = aoi["bbox"]
    lat0 = (s + n) / 2
    dlat = REGION_KM / 111.0
    dlon = min(REGION_KM / (111.0 * max(np.cos(np.radians(lat0)), 0.05)), 179)
    ll = (max((w + e) / 2 - dlon, -180), max(lat0 - dlat, -90),
          min((w + e) / 2 + dlon, 180), min(lat0 + dlat, 90))
    land = gpd.read_file(LAND_SRC, bbox=ll).to_crs(aoi["utm_epsg"])
    cx, cy = Transformer.from_crs(4326, aoi["utm_epsg"], always_xy=True).transform((w + e) / 2, lat0)
    R = REGION_KM * 1000 * 1.2
    clipped = land.clip(box(cx - R, cy - R, cx + R, cy + R)).union_all().simplify(REGION_SIMPLIFY_M)
    out = gpd.GeoDataFrame(geometry=[clipped], crs=aoi["utm_epsg"]).explode(index_parts=False)
    out = out[~out.is_empty]
    REGION_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out


def km_to_land(lon, lat, aoi):
    """Distance to the nearest mapped land in km: the exact AOI coastline where it has land,
    else the regional layer (+-0.5 km from simplification). None if no land data, or no land
    within REGION_KM (i.e. farther than that)."""
    x, y = Transformer.from_crs(4326, aoi["utm_epsg"], always_xy=True).transform(lon, lat)
    p = shapely.Point(x, y)
    best = None
    tree = _land_tree(aoi["name"], aoi["utm_epsg"])
    if tree is not None and len(tree.geometries):
        best = float(shapely.distance(p, tree.geometries[tree.nearest(p)]))
    region = regional_land(aoi["name"])
    if region is not None and len(region):
        d = float(region.distance(p).min())
        best = d if best is None else min(best, d)
    if best is None or best > REGION_KM * 1000:
        return None
    return best / 1000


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
