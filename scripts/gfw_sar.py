"""
Global Fishing Watch SAR vessel detections (public-global-sar-presence): scouting + validation.

GFW runs its own detector on the same Sentinel-1 archive and matches each detection to
full-resolution AIS tracks (not the hourly ~1 km presence grid this pipeline gets). That
makes it an independent reference for both halves of our result: what was detected, and
which detections are dark.

    python scripts/gfw_sar.py scout --bbox -64 -48 -56 -43 --from 2024-02-01 --to 2024-05-01
        Rank ~1 km cells by GFW detections with no AIS match: where to put an AOI.

    python scripts/gfw_sar.py check data/runs/<aoi>/<scene_id>
        Compare one of our runs to GFW's detections for the same AOI and day. Writes
        gfw_check.json into the run folder and prints the agreement.

Note for the writeup: if an AOI was chosen with `scout`, a dark detection there is a
reproduction of GFW's result by an independent detector and matcher, not a discovery.

Powered by Global Fishing Watch.
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from pyproj import Geod
from scipy.optimize import linear_sum_assignment

from aois import bbox_geojson, get_aoi
from net import session

URL = "https://gateway.api.globalfishingwatch.org/v3/4wings/report"
DATASET = "public-global-sar-presence:latest"
PAIR_TOL_KM = 1.5          # GFW HIGH resolution is a 0.01 deg grid (~1.1 km); cell centre slop
geod = Geod(ellps="WGS84")


def sar_detections(geojson, start, end, unmatched_only=False):
    """GFW SAR detections per day and 0.01 deg cell. flag == '' means no AIS match."""
    params = {"datasets[0]": DATASET, "format": "JSON", "group-by": "FLAG",
              "temporal-resolution": "DAILY", "spatial-aggregation": "false",
              "spatial-resolution": "HIGH", "date-range": f"{start},{end}"}
    if unmatched_only:
        params["filters[0]"] = "matched='false'"
    r = session().post(URL, headers={"Authorization": f"Bearer {os.environ['GFW_API_TOKEN']}"},
                       params=params, json={"geojson": geojson}, timeout=180)
    r.raise_for_status()
    entries = r.json()["entries"]
    return (list(entries[0].values())[0] or []) if entries else []


# --- scout -----------------------------------------------------------------------------
def scout(bbox, start, end, top=15):
    rows = sar_detections(bbox_geojson(bbox), start, end, unmatched_only=True)
    cells, days = Counter(), defaultdict(set)
    for r in rows:
        key = (r["lat"], r["lon"])
        cells[key] += r["detections"]
        days[key].add(r["date"])
    print(f"{sum(cells.values())} unmatched GFW SAR detections in {len(cells)} cells, {start}..{end}\n")
    print(f"{'lat':>8} {'lon':>8} {'dark':>5} {'days':>5}  first..last")
    for (lat, lon), n in cells.most_common(top):
        d = sorted(days[lat, lon])
        print(f"{lat:8.2f} {lon:8.2f} {n:5d} {len(d):5d}  {d[0]}..{d[-1]}")


# --- check -----------------------------------------------------------------------------
def _pair(ours, theirs):
    """One-to-one nearest pairing within PAIR_TOL_KM. Returns {our_idx: (their_idx, km)}."""
    if not ours or not theirs:
        return {}
    D = np.array([[geod.inv(o["lon"], o["lat"], t["lon"], t["lat"])[2] / 1000 for t in theirs]
                  for o in ours])
    cost = np.where(D <= PAIR_TOL_KM, D, 1e6)
    return {int(i): (int(j), float(D[i, j])) for i, j in zip(*linear_sum_assignment(cost))
            if D[i, j] <= PAIR_TOL_KM}


def check(run):
    run = Path(run)
    s = json.loads((run / "scene_summary.json").read_text())
    aoi = get_aoi(s["aoi_id"])
    day = date.fromisoformat(s["acquired_utc"][:10])
    gfw = sar_detections(aoi["geojson"], day, day + timedelta(days=1))
    ours = s["matches"]
    pairs = _pair(ours, gfw)

    rows = []
    for i, o in enumerate(ours):
        j, km = pairs.get(i, (None, None))
        rows.append({"det": f"D{i}", "lat": o["lat"], "lon": o["lon"],
                     "ours_dark": not o["matched_vessel"],
                     "gfw_found": j is not None,
                     "gfw_dark": (gfw[j]["flag"] == "") if j is not None else None,
                     "gfw_flag": gfw[j]["flag"] or None if j is not None else None,
                     "offset_km": round(km, 2) if km is not None else None})
    paired = {j for j, _ in pairs.values()}
    gfw_only = [g for k, g in enumerate(gfw) if k not in paired]
    both = [r for r in rows if r["gfw_found"]]
    result = {
        "scene_id": s["scene_id"], "date": str(day), "dataset": DATASET,
        "ours": len(ours), "gfw": len(gfw), "paired": len(both),
        "ours_only": [r["det"] for r in rows if not r["gfw_found"]],
        "gfw_only": [{"lat": g["lat"], "lon": g["lon"], "dark": g["flag"] == ""} for g in gfw_only],
        "dark_agree": sum(r["ours_dark"] and r["gfw_dark"] for r in both),
        "dark_ours_not_gfw": [r["det"] for r in both if r["ours_dark"] and not r["gfw_dark"]],
        "dark_gfw_not_ours": [r["det"] for r in both if r["gfw_dark"] and not r["ours_dark"]],
        "detections": rows,
        "attribution": "Powered by Global Fishing Watch",
    }
    (run / "gfw_check.json").write_text(json.dumps(result, indent=2))

    print(f"{s['scene_id']}  ({day})")
    print(f"  detections: ours {len(ours)}, GFW {len(gfw)}, paired within {PAIR_TOL_KM} km: {len(both)}")
    print(f"  ours only: {result['ours_only'] or 'none'}   GFW only: {len(gfw_only) or 'none'}")
    for r in rows:
        if r["ours_dark"] or r["gfw_dark"]:
            print(f"  {r['det']} {r['lat']:.5f}, {r['lon']:.5f}: ours {'DARK' if r['ours_dark'] else 'matched'}, "
                  f"GFW {'DARK' if r['gfw_dark'] else ('matched' if r['gfw_found'] else 'not detected')}"
                  + (f" ({r['offset_km']} km)" if r["offset_km"] is not None else ""))
    print(f"  dark agreement: {result['dark_agree']} | ours-only dark: {result['dark_ours_not_gfw'] or 'none'}"
          f" | GFW-only dark: {result['dark_gfw_not_ours'] or 'none'}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("scout", help="rank cells by unmatched GFW SAR detections")
    sc.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    sc.add_argument("--from", dest="start", required=True)
    sc.add_argument("--to", dest="end", required=True)
    sc.add_argument("--top", type=int, default=15)
    ck = sub.add_parser("check", help="compare a run to GFW SAR detections")
    ck.add_argument("run", type=Path)
    a = ap.parse_args()
    if a.cmd == "scout":
        scout(tuple(a.bbox), a.start, a.end, a.top)
    else:
        check(a.run)


if __name__ == "__main__":
    main()
