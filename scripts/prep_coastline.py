"""
One-time prep: clip land polygons to each AOI -> data/coastline/<aoi>.parquet (a few KB each).

Source: OSM land polygons, WGS84 split version (ODbL, (c) OpenStreetMap contributors):
    https://osmdata.openstreetmap.de/data/land-polygons.html
    -> "land-polygons-split-4326.zip" (~800 MB). Unzip anywhere, then:

    python scripts/prep_coastline.py path/to/land-polygons-split-4326/land_polygons.shp
    python scripts/prep_coastline.py path/to/land_polygons.shp --aoi halifax --pad-km 3

Only the features touching each padded bbox are read (pyogrio bbox filter on the
spatial index), so this is quick even though the source file is huge. Natural Earth's
ne_10m_land.shp works as a source too, just with coarser near-shore precision.
"""
import argparse
from pathlib import Path

import geoenv  # noqa: F401  (must precede geopandas)
import geopandas as gpd
from shapely.geometry import box

from aois import AOIS
from landmask import COAST_DIR, coast_path


def prep(source, name, bbox, pad_km=2.0):
    pad = pad_km / 111.0                         # degrees; generous so edge buffers still work
    w, s, e, n = bbox
    padded = (w - pad * 3, s - pad, e + pad * 3, n + pad)   # lon degrees shrink with latitude
    land = gpd.read_file(source, bbox=padded)
    if land.crs is None:
        land = land.set_crs(4326)
    land = land.to_crs(4326)
    clipped = gpd.clip(land[["geometry"]], box(*padded))
    clipped = clipped[~clipped.geometry.is_empty]
    out = coast_path(name)
    clipped.to_parquet(out)
    print(f"{name}: {len(clipped)} polygons -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="land polygon shapefile (OSM or Natural Earth)")
    ap.add_argument("--aoi", nargs="*", default=list(AOIS), help="AOI names (default: all)")
    ap.add_argument("--pad-km", type=float, default=2.0)
    args = ap.parse_args()
    COAST_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.aoi:
        prep(args.source, name, AOIS[name]["bbox"], args.pad_km)


if __name__ == "__main__":
    main()
