"""
One-time prep: maritime zones around each AOI from Marine Regions -> data/eez/<aoi>/*.parquet

    python scripts/prep_eez.py                 # all AOIs
    python scripts/prep_eez.py halifax --pad-km 500

Layers (Marine Regions, Flanders Marine Institute, CC-BY 4.0), fetched once over the
public WFS for a box around the AOI and clipped locally:
    eez             EEZ polygons (pol_type 200NM / Joint regime / Overlapping claim)
    eez_12nm        territorial seas
    eez_24nm        contiguous zones
    eez_internal_waters  waters landward of the baselines (e.g. claimed straits and sounds)
    eez_boundaries  boundary lines with line_type (200 NM, Treaty, Median line, ...)

The pad (default 450 km) must exceed 200 nm (370 km) so the EEZ's outer limit is in the
clip and the distance to it is real, not clipped. Zones are reported exactly as Marine
Regions labels them, disputed areas included; this project takes no position on claims.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import geoenv  # noqa: F401  (must precede geopandas)
import geopandas as gpd
import numpy as np
from shapely.geometry import box

from aois import AOIS
from net import session

ROOT = Path(__file__).resolve().parents[1]
EEZ_DIR = ROOT / "data" / "eez"
WFS = "https://geo.vliz.be/geoserver/MarineRegions/wfs"
LAYERS = {
    "eez": ["geoname", "pol_type", "sovereign1", "iso_sov1", "sovereign2", "iso_sov2"],
    "eez_12nm": ["geoname", "pol_type", "sovereign1", "iso_sov1"],
    "eez_24nm": ["geoname", "pol_type", "sovereign1", "iso_sov1"],
    "eez_internal_waters": ["geoname", "pol_type", "sovereign1", "iso_sov1"],
    "eez_boundaries": ["line_type", "line_name", "sovereign1", "sovereign2"],
}


def padded_bbox(bbox, pad_km):
    w, s, e, n = bbox
    lat = (s + n) / 2
    dlat = pad_km / 111.0
    dlon = min(pad_km / (111.0 * max(np.cos(np.radians(lat)), 0.05)), 179)
    return (max(w - dlon, -180), max(s - dlat, -90), min(e + dlon, 180), min(n + dlat, 90))


def fetch_layer(layer, bbox):
    params = {"service": "WFS", "version": "1.0.0", "request": "GetFeature",
              "typeName": f"MarineRegions:{layer}", "outputFormat": "application/json",
              "propertyName": ",".join(LAYERS[layer] + ["the_geom"]),
              "bbox": ",".join(f"{v:.4f}" for v in bbox)}          # WFS 1.0.0: lon,lat order
    r = session().get(WFS, params=params, timeout=600)
    r.raise_for_status()
    gj = r.json()
    if not gj.get("features"):
        return gpd.GeoDataFrame(columns=LAYERS[layer] + ["geometry"], geometry="geometry", crs=4326)
    g = gpd.GeoDataFrame.from_features(gj["features"], crs=4326)
    # bbox filters on feature envelopes, so antimeridian-spanning zones leak in: clip locally
    g = g.clip(box(*bbox))
    return g[~g.is_empty][LAYERS[layer] + ["geometry"]]


def prep(name, pad_km=450, layers=None):
    bbox = padded_bbox(AOIS[name]["bbox"], pad_km)
    out = EEZ_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for layer in layers or LAYERS:
        g = fetch_layer(layer, bbox)
        g.to_parquet(out / f"{layer}.parquet")
        counts[layer] = len(g)
    meta = out / "source.json"
    if meta.exists():                                   # keep counts of layers not refetched
        counts = {**json.loads(meta.read_text()).get("features", {}), **counts}
    (out / "source.json").write_text(json.dumps({
        "source": "Marine Regions (Flanders Marine Institute), WFS geo.vliz.be, CC-BY 4.0",
        "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bbox": bbox, "pad_km": pad_km, "features": counts}, indent=2))
    print(f"{name}: {counts}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("aois", nargs="*", default=list(AOIS))
    ap.add_argument("--pad-km", type=float, default=450)
    ap.add_argument("--layers", nargs="+", choices=list(LAYERS), help="refetch only these")
    args = ap.parse_args()
    for name in args.aois:
        prep(name, args.pad_km, args.layers)


if __name__ == "__main__":
    main()
