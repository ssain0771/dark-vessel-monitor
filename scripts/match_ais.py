"""
Correlate SAR detections with AIS (Global Fishing Watch 4Wings presence) for one scene.

    summary = run_match(detections, meta, aoi)

The AIS hour and the SAR-to-AIS time gap come from meta["acquired_utc"]; the query
polygon comes from the AOI. GFW responses are cached per AOI + hour in data/ais/, so
re-running a scene never re-hits the API (delete the file to refresh).

Powered by Global Fishing Watch.
"""
import json
import os
import hashlib
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from pyproj import Geod
from scipy.optimize import linear_sum_assignment

from net import session

ROOT = Path(__file__).resolve().parents[1]
URL = "https://gateway.api.globalfishingwatch.org/v3/4wings/report"
DATASET = "public-global-presence:latest"
CACHE_DIR = ROOT / "data" / "ais"
TOL_M = 1200              # grid-cell coarseness + azimuth-displacement slop
KN_TO_MS = 0.514444

geod = Geod(ellps="WGS84")


def parse_utc(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def ais_hour(acquired_utc):
    """(date-range string for the hourly AIS bucket containing the SAR shot, worst-case
    seconds between the AIS position and the shot).

    A 4Wings presence cell only says the vessel was there at some point during [h0, h1),
    not at h0. So the defensible reachability horizon is the farther hour edge,
    max(t - h0, h1 - t): between 30 and 60 minutes, never the time since h0 alone."""
    t = parse_utc(acquired_utc)
    h0 = t.replace(minute=0, second=0, microsecond=0)
    h1 = h0 + timedelta(hours=1)
    fmt = "%Y-%m-%dT%H:%M:%S.000Z"
    gap_s = max((t - h0).total_seconds(), (h1 - t).total_seconds())
    return f"{h0.strftime(fmt)},{h1.strftime(fmt)}", gap_s


def gfw_report(aoi, date_range, group_by, spatial_agg):
    token = os.environ.get("GFW_API_TOKEN")
    if not token:
        raise RuntimeError("GFW_API_TOKEN is not set (and no cached AIS file for this scene)")
    params = {"datasets[0]": DATASET, "format": "JSON", "group-by": group_by,
              "temporal-resolution": "HOURLY", "spatial-aggregation": spatial_agg,
              "date-range": date_range}
    if spatial_agg == "false":
        params["spatial-resolution"] = "HIGH"
    r = session().post(URL, headers={"Authorization": f"Bearer {token}"},
                      params=params, json={"geojson": aoi["geojson"]}, timeout=120)
    r.raise_for_status()
    entries = r.json()["entries"]
    return (list(entries[0].values())[0] or []) if entries else []   # null = no AIS in AOI


def cache_path(aoi, acquired_utc):
    h = hashlib.md5(repr(aoi["bbox"]).encode()).hexdigest()[:6]
    return CACHE_DIR / f"{aoi['name']}_{parse_utc(acquired_utc):%Y%m%d%H}_{h}.json"


def get_ais_raw(aoi, acquired_utc):
    path = cache_path(aoi, acquired_utc)
    if path.exists():
        data = json.loads(path.read_text())
        return {k: data.get(k) or [] for k in ("ident", "positions")}   # GFW gives null when empty
    date_range, _ = ais_hour(acquired_utc)
    data = {"ident": gfw_report(aoi, date_range, "VESSEL_ID", "true"),
            "positions": gfw_report(aoi, date_range, "FLAG", "false")}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)                       # atomic: an interrupted run never leaves half a cache
    return data


def build_ais(raw):
    """Join identity (no position) to positions (no identity) by flag; conservative max
    speed per flag for the reachability test."""
    flag_speed, flag_names = defaultdict(float), defaultdict(list)
    for v in raw["ident"]:
        flag_speed[v["flag"]] = max(flag_speed[v["flag"]], v.get("speed") or 0)
        flag_names[v["flag"]].append(v.get("shipName") or v.get("mmsi"))
    return [{"lat": p["lat"], "lon": p["lon"], "flag": p["flag"],
             "speed_kn": flag_speed[p["flag"]], "names": flag_names[p["flag"]]}
            for p in raw["positions"]]


def match(detections, ais, gap_s):
    pairs = []                                   # all feasible (detection, ais) pairs, nearest first
    for di, d in enumerate(detections):
        for ai, a in enumerate(ais):
            _, _, dist = geod.inv(d["lon"], d["lat"], a["lon"], a["lat"])
            reach = a["speed_kn"] * KN_TO_MS * gap_s + TOL_M
            if dist <= reach:
                pairs.append((dist, di, ai, reach))
    assign = {}
    if pairs:
        # One-to-one, maximum-cardinality, then minimum total distance. Unreachable pairs
        # cost more than every feasible pair combined, so the solver first explains as many
        # radar targets as possible and only then minimises distance. Unlike greedy
        # (closest pair first), a target left unmatched is therefore forced by the data:
        # some group of targets has fewer reachable AIS positions than members (Hall).
        # So n_dark is the minimum number of non-broadcasters the data proves.
        big = 1.0 + sum(p[0] for p in pairs)
        cost = np.full((len(detections), len(ais)), big)
        reach_m = {}
        for dist, di, ai, reach in pairs:
            cost[di, ai] = dist
            reach_m[di, ai] = reach
        for di, ai in zip(*linear_sum_assignment(cost)):
            if (di, ai) in reach_m:                  # drop forced infeasible fillers
                assign[int(di)] = (ais[ai], cost[di, ai], reach_m[di, ai])
    reachable = defaultdict(list)                # detection -> distances to AIS fixes in reach
    for dist, di, _, _ in pairs:
        reachable[di].append(dist)
    out = []
    for di, d in enumerate(detections):
        a = assign.get(di)
        out.append({**d, "match": a[0] if a else None,
                    "gap_km": a[1] / 1000 if a else None,
                    "reach_km": a[2] / 1000 if a else None,
                    "n_reachable_ais": len(reachable[di]),
                    "nearest_ais_km": min(reachable[di]) / 1000 if reachable[di] else None})
    return out


def _r(x, nd):
    return None if x is None else round(x, nd)


def _basis(r):
    """Deterministic one-line justification, so the LLM never has to compose it."""
    if r["match"] is None:
        if not r.get("n_reachable_ais"):
            return "no broadcasting AIS vessel within reachable distance"
        # Within reach of AIS, but under a maximum matching the targets competing for those
        # positions outnumber them: a non-broadcaster among them is proven; which one is
        # best-fit (minimum total distance).
        return (f"within reach of {r['n_reachable_ais']} AIS position(s) (nearest "
                f"{r['nearest_ais_km']:.1f} km), but the radar targets competing for them "
                f"outnumber them, so at least one is not transmitting; this is the best-fit candidate")
    a = r["match"]
    who = a["names"][0] if len(a["names"]) == 1 else f"one of {len(a['names'])} {a['flag']}-flagged vessels"
    return (f"{r['gap_km']:.1f} km from the {a['flag']} AIS position, within the "
            f"{r['reach_km']:.1f} km reachable at {a['speed_kn']:.1f} kn; likely {who}")


def run_match(detections, meta, aoi, land_mask_applied=True, n_land_dropped=0):
    raw = get_ais_raw(aoi, meta["acquired_utc"])
    _, gap_s = ais_hour(meta["acquired_utc"])
    results = match(detections, build_ais(raw), gap_s)

    caveats = [
        "AIS is hourly and ~1 km position-coarse; matches are reachability-based "
        "(speed x worst-case time offset within the AIS hour + tolerance), not pinpoint.",
        "Same-flag vessels are not individually attributable to a position.",
        "Vessel length is box-derived; vessels <= ~115 m are reported as unresolved.",
    ]
    if not land_mask_applied:
        caveats.append("LAND MASK NOT APPLIED for this AOI: detections on land or shoreline "
                       "may be reported as dark. Run prep_coastline.py.")
    cov = meta.get("aoi_coverage")
    if cov is not None and cov < 0.95:
        caveats.append(f"This pass imaged only {cov:.0%} of the AOI; AIS vessels in the "
                       "unimaged part could not have been detected.")
    if meta.get("polarization", "VV+VH") != "VV+VH":
        caveats.append(f"Scene is {meta['polarization']}; the detector was trained on VV+VH "
                       "and is run on co/cross-pol aliases without HH+HV validation.")

    summary = {
        "scene_id": meta["scene_id"],
        "acquired_utc": meta["acquired_utc"],
        "sensor": meta["sensor"],
        "orbit": {"relative": meta.get("relative_orbit"), "pass": meta.get("pass")},
        "aoi": aoi["label"],
        "aoi_id": aoi["name"],
        "aoi_coverage": cov,
        "coast": aoi["coast"],
        "ais_max_time_gap_min": round(gap_s / 60, 1),
        "n_detections": len(detections),
        "n_land_dropped": n_land_dropped,
        "n_dark": sum(1 for r in results if r["match"] is None),
        "ais_present": [{"name": v.get("shipName") or v.get("mmsi"), "flag": v.get("flag"),
                         "type": v.get("geartype") or v.get("vesselType"),
                         "speed_kn": round(v.get("speed") or 0, 1)}
                        for v in raw["ident"]],
        "matches": [{"lat": _r(r["lat"], 5), "lon": _r(r["lon"], 5), "detector_conf": _r(r["conf"], 2),
                     "length_m": r.get("length_m"),
                     "contrast_db": _r(r.get("contrast_db"), 1),
                     "matched_vessel": r["match"]["names"] if r["match"] else None,
                     "gap_km": _r(r["gap_km"], 1), "reach_km": _r(r["reach_km"], 1),
                     "basis": _basis(r)}
                    for r in results],
        "caveats": " ".join(caveats),
    }

    n_matched = sum(1 for r in results if r["match"])
    n_present = len(raw["ident"])
    underway = sum(1 for v in raw["ident"] if (v.get("speed") or 0) > 1.0)
    moored = n_present - underway
    n_undetected = max(0, n_present - n_matched)

    parts = [f"{len(detections)} radar detection(s); {n_matched} matched to a broadcasting "
             f"AIS vessel; {summary['n_dark']} dark."]
    if n_present == 0:
        parts.append("No vessels were broadcasting AIS in this AOI during the hour.")
    else:
        parts.append(f"{n_present} AIS vessel(s) were broadcasting this hour "
                     f"({underway} under way, {moored} near-stationary).")
        if n_undetected > 0:
            note = (" consistent with moored or small craft below SAR's reliable detection size"
                    if moored >= n_undetected else "")
            parts.append(f"At least {n_undetected} broadcasting vessel(s) went undetected by radar{note}.")
    summary["assessment"] = " ".join(parts)
    return summary


if __name__ == "__main__":
    # Re-match a saved run without re-detecting:  python scripts/match_ais.py data/runs/<aoi>/<scene_id>
    import sys
    from aois import get_aoi
    from enrich import enrich
    run = Path(sys.argv[1])
    dets = json.loads((run / "detections.json").read_text())
    prev = json.loads((run / "scene_summary.json").read_text())
    s = enrich(run_match(dets, prev, get_aoi(prev["aoi_id"])))   # summary carries the meta fields
    (run / "scene_summary.json").write_text(json.dumps(s, indent=2))
    print(s["n_detections"], "detections,", s["n_dark"], "dark vessels")