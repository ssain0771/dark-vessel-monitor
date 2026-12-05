"""
Deterministic context for a scene summary: where each target sits legally, whether it was
there before, and whether the pass was in daylight. Computed in code so the brief's
assessment can reason over facts instead of recalling them.

    summary = enrich(summary)                  # adds matches[i]["context"] and summary["context"]
    python scripts/enrich.py data/runs/<aoi>/<scene_id> [...]   # enrich saved runs in place
    python scripts/enrich.py --all

Per target:
    zone            internal waters / territorial sea / contiguous zone / EEZ / beyond any EEZ,
                    with the coastal state and the zone's Marine Regions name
    disputed        True inside a Marine Regions "Overlapping claim" or "Joint regime" polygon
    km_to_eez_limit distance to the state's own 200 NM outer limit (None if not within the
                    cached extent, so it cannot be measured without clipping artefacts)
    other_state_boundary  nearest boundary shared with another state (treaty, median line, ...)
    repeat          same spot (<= REPEAT_M) on earlier passes over the AOI within HISTORY_DAYS
    km_to_land      distance to the nearest mapped coast (OSM)
    flags           which non-vessel explanations are physically plausible for this target:
                    near_land (rocks, islets, shore clutter), sea_ice (region and month),
                    ambiguity_source (a much brighter target or land close enough to throw an
                    azimuth ghost), weak_return (barely above sea clutter). The brief offers an
                    alternative explanation only when its flag is set.
Per scene:
    sun_elevation_deg, light (daylight / low sun / civil, nautical twilight / night),
    sea_ice_possible (+ basis), prior passes.

Zones describe jurisdiction, not intent; they are reported exactly as Marine Regions labels
them (Flanders Marine Institute, CC-BY 4.0) and this project takes no position on claims.
Requires scripts/prep_eez.py to have been run for the AOI; without it zones are omitted and
the context says so.
"""
import argparse
import json
import math
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import geoenv  # noqa: F401  (must precede geopandas)
import geopandas as gpd
from pyproj import Geod, Transformer
from shapely.geometry import Point
from shapely.ops import nearest_points

from aois import get_aoi, sea_ice_possible
from landmask import km_to_land
from match_ais import parse_utc

ROOT = Path(__file__).resolve().parents[1]
EEZ_DIR = ROOT / "data" / "eez"
RUNS = ROOT / "data" / "runs"
HISTORY_DAYS = 30
REPEAT_M = 200            # same-spot radius for repeat detections: geolocation + box jitter
NEAR_LAND_KM = 5          # rocks / islets / shoreline clutter plausible within this
AMBIGUITY_KM = 10         # Sentinel-1 IW azimuth ghosts sit a few km along-track of their source
AMBIGUITY_DB = 10         # a ghost is far weaker than its source: needs a source >= this much brighter
WEAK_RETURN_DB = 15       # contrast below this is near the clutter floor (Prince Rupert false alarms)
geod = Geod(ellps="WGS84")

# innermost first: a point in several layers gets the most specific zone
ZONES = [("eez_internal_waters", "internal_waters", "internal waters (landward of the baselines)"),
         ("eez_12nm", "territorial_sea", "territorial sea (within 12 NM)"),
         ("eez_24nm", "contiguous_zone", "contiguous zone (12-24 NM)"),
         ("eez", "eez", "exclusive economic zone (24-200 NM)")]
NOT_STATE_BOUNDARY = {"200 NM", "Straight baseline", "Archipelagic baseline", "Normal baseline",
                      "Unsettled (land)", "Connection line"}
SOURCE = "Maritime zones: Marine Regions (Flanders Marine Institute), CC-BY 4.0"


@lru_cache(maxsize=None)
def _layers(aoi_name):
    d = EEZ_DIR / aoi_name
    if not (d / "eez.parquet").exists():
        return None
    epsg = get_aoi(aoi_name)["utm_epsg"]
    out = {}
    for p in d.glob("*.parquet"):
        g = gpd.read_parquet(p)
        out[p.stem] = (g, g.to_crs(epsg))
    extent = tuple(json.loads((d / "source.json").read_text())["bbox"])
    return out, Transformer.from_crs(4326, epsg, always_xy=True), \
        Transformer.from_crs(epsg, 4326, always_xy=True), extent


def _km_to_extent_edge(lon, lat, extent):
    """Lines were clipped to `extent`; a nearest-line distance beyond this may be an artefact
    of the clip (the true nearest part can lie outside), so it is only trusted below it."""
    w, s, e, n = extent
    return min(geod.inv(lon, lat, w, lat)[2], geod.inv(lon, lat, e, lat)[2],
               geod.inv(lon, lat, lon, s)[2], geod.inv(lon, lat, lon, n)[2]) / 1000


def _km(lon, lat, utm_pt, geom_utm, back):
    """Geodesic km from (lon, lat) to the nearest point of geom (nearest found in UTM)."""
    q = nearest_points(utm_pt, geom_utm)[1]
    qlon, qlat = back.transform(q.x, q.y)
    return geod.inv(lon, lat, qlon, qlat)[2] / 1000


def _round_km(km):
    return None if km is None else (round(km, 1) if km < 10 else round(km))


def zone_context(lon, lat, aoi_name):
    loaded = _layers(aoi_name)
    if loaded is None:
        return None
    layers, fwd, back, extent = loaded
    p, pu = Point(lon, lat), Point(*fwd.transform(lon, lat))
    trusted = _km_to_extent_edge(lon, lat, extent)
    ctx = {"zone": "beyond any EEZ (high seas)", "zone_key": "high_seas", "state": None,
           "zone_name": None, "disputed": False}
    for layer, key, label in ZONES:
        if layer not in layers:
            continue
        g = layers[layer][0]
        hit = g[g.contains(p)]
        if len(hit):
            r = hit.iloc[0]
            ctx.update(zone=label, zone_key=key, state=r["sovereign1"], zone_name=r["geoname"])
            break
    eez = layers["eez"][0]
    claim = eez[eez.contains(p) & eez.pol_type.isin(["Overlapping claim", "Joint regime"])]
    if len(claim):
        r = claim.iloc[0]
        # no single coastal state in an overlapping claim: naming one would take a side
        ctx.update(disputed=True, zone_name=r["geoname"], state=None,
                   claimants=[s for s in (r["sovereign1"], r.get("sovereign2")) if s])

    bnd, bnd_u = layers["eez_boundaries"]
    if ctx["state"]:
        own = bnd_u[(bnd.line_type == "200 NM") & (bnd.sovereign1 == ctx["state"])]
        km = _km(lon, lat, pu, own.union_all(), back) if len(own) else None
        ctx["km_to_eez_limit"] = _round_km(km) if km is not None and km < trusted else None
    ctx["other_state_boundary"] = None
    shared = bnd_u[~bnd.line_type.isin(NOT_STATE_BOUNDARY) & bnd.sovereign2.notna()]
    if len(shared):
        i = shared.distance(pu).idxmin()
        km = _km(lon, lat, pu, shared.loc[i].geometry, back)
        if km < trusted:
            r = bnd.loc[i]
            ctx["other_state_boundary"] = {"type": r["line_type"], "name": r["line_name"],
                                           "km": _round_km(km)}
    return ctx


def solar_elevation(t, lat, lon):
    """Sun elevation in degrees (low-precision almanac, ~0.5 deg): enough to call day/night."""
    n = (t.timestamp() / 86400 + 2440587.5) - 2451545.0
    L = (280.460 + 0.9856474 * n) % 360
    g = math.radians((357.528 + 0.9856003 * n) % 360)
    lam = math.radians(L + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 0.0000004 * n)
    ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    dec = math.asin(math.sin(eps) * math.sin(lam))
    gmst = (18.697374558 + 24.06570982441908 * n) % 24
    ha = math.radians(gmst * 15 + lon) - ra
    phi = math.radians(lat)
    return math.degrees(math.asin(math.sin(phi) * math.sin(dec)
                                  + math.cos(phi) * math.cos(dec) * math.cos(ha)))


def light_label(elev):
    if elev > 6:
        return "daylight"
    if elev > -0.833:                     # -0.833: sun's upper limb at the horizon (refraction)
        return "low sun (sunrise/sunset)"
    if elev > -6:
        return "civil twilight"
    if elev > -12:
        return "nautical twilight"
    return "night"


def prior_passes(summary, days=HISTORY_DAYS):
    """Earlier saved passes over the same AOI within `days` (strictly before this one)."""
    t = parse_utc(summary["acquired_utc"])
    out = []
    for f in (RUNS / summary["aoi_id"]).glob("*/scene_summary.json"):
        s = json.loads(f.read_text())
        ts = parse_utc(s["acquired_utc"])
        if s["scene_id"] != summary["scene_id"] and t - timedelta(days=days) <= ts < t:
            out.append(s)
    return sorted(out, key=lambda s: s["acquired_utc"])


def repeat(m, prior):
    seen = seen_dark = 0
    for s in prior:
        near = [p for p in s["matches"]
                if geod.inv(m["lon"], m["lat"], p["lon"], p["lat"])[2] <= REPEAT_M]
        seen += bool(near)
        seen_dark += any(not p["matched_vessel"] for p in near)
    return {"prior_passes": len(prior), "seen": seen, "seen_dark": seen_dark}


def flags(m, others, land_km, ice):
    """Which non-vessel explanations are physically plausible for target m (see module doc)."""
    c = m.get("contrast_db")
    brighter = any(o is not m and o.get("contrast_db") is not None and c is not None
                   and o["contrast_db"] >= c + AMBIGUITY_DB
                   and geod.inv(m["lon"], m["lat"], o["lon"], o["lat"])[2] <= AMBIGUITY_KM * 1000
                   for o in others)
    near = land_km is not None and land_km <= NEAR_LAND_KM
    return {"near_land": near,
            "sea_ice": ice,
            "ambiguity_source": brighter or (land_km is not None and land_km <= AMBIGUITY_KM),
            "weak_return": c is not None and c < WEAK_RETURN_DB}


def enrich(summary):
    aoi = get_aoi(summary["aoi_id"])
    prior = prior_passes(summary)
    t = parse_utc(summary["acquired_utc"])
    ice, ice_basis = sea_ice_possible(aoi, t.month)
    for m in summary["matches"]:
        zc = zone_context(m["lon"], m["lat"], aoi["name"])
        land = km_to_land(m["lon"], m["lat"], aoi)
        m["context"] = {**(zc or {}), "km_to_land": _round_km(land), "repeat": repeat(m, prior),
                        "flags": flags(m, summary["matches"], land, ice)}
    w, s, e, n = aoi["bbox"]
    elev = solar_elevation(t, (s + n) / 2, (w + e) / 2)
    summary["context"] = {
        "zones_available": _layers(aoi["name"]) is not None,
        "sun_elevation_deg": round(elev, 1),
        "light": light_label(elev),
        "sea_ice_possible": ice,
        "sea_ice_basis": ice_basis,
        "history_days": HISTORY_DAYS,
        "repeat_radius_m": REPEAT_M,
        "prior_passes": [{"acquired_utc": p["acquired_utc"], "n_detections": p["n_detections"],
                          "n_dark": p["n_dark"]} for p in prior],
        "sources": [SOURCE] if _layers(aoi["name"]) is not None else [],
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--all", action="store_true", help="every run under data/runs")
    args = ap.parse_args()
    runs = sorted(p.parent for p in RUNS.glob("*/*/scene_summary.json")) if args.all else args.runs
    for run in runs:
        f = run / "scene_summary.json"
        s = enrich(json.loads(f.read_text()))
        f.write_text(json.dumps(s, indent=2))
        dark = [m["context"] for m in s["matches"] if not m["matched_vessel"]]
        print(f"{run.name[:32]}  {s['context']['light']:<17} prior={len(s['context']['prior_passes'])}"
              + "".join(f"\n    dark: {c.get('zone')} ({c.get('state')}), "
                        f"{c.get('km_to_eez_limit')} km to EEZ limit, repeat {c['repeat']}" for c in dark))


if __name__ == "__main__":
    main()
