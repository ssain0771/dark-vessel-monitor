"""
Dark-vessel monitor: Earth Engine scene -> detect -> land mask -> AIS match -> context -> brief.

    python scripts/main.py                                  # all AOIs, default window
    python scripts/main.py vancouver halifax --date 2024-06-01 --days 12
    python scripts/main.py vancouver --tiff data/aoi/x.tiff --scene-id S1A_... --time 2024-06-03T14:21:29Z
    python scripts/main.py --no-brief                      # skip the LLM (Ollama) step

Every pass over each AOI in the window is processed. Outputs land in
data/runs/<aoi>/<scene_id>/ (detections.json, scene_summary.json, brief.txt); a pass that
already has a scene_summary.json is skipped unless --force.
"""
import argparse
import json
import logging
import math
from datetime import date, timedelta
from pathlib import Path
from rasterio.io import MemoryFile
from export_scene import download, find_scenes               # imports ee lazily
from aois import AOIS, get_aoi
from calibration import DbSceneReader
from detect_scene import detect
from landmask import drop_land
from enrich import enrich
from match_ais import run_match

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "runs"
log = logging.getLogger("dvm")


def _clean(x):
    """NaN/inf -> None recursively, so outputs are valid JSON."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def process(reader, meta, aoi, brief=True, cfar_db=10.0):
    """detect -> drop land -> AIS match -> enrich -> brief, for one already-open scene."""
    meta = {**meta, "aoi_coverage": round(reader.coverage(), 3)}
    detections = detect(reader, cfar_db=cfar_db)
    detections, n_land, applied = drop_land(detections, aoi)    # right after reprojection
    summary = run_match(detections, meta, aoi, land_mask_applied=applied, n_land_dropped=n_land)
    summary = enrich(summary)                                   # zones, persistence, light

    out = RUNS / aoi["name"] / meta["scene_id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "detections.json").write_text(json.dumps(_clean(detections), indent=2))
    if brief:
        from brief import generate_brief                         # only needs Ollama if used
        summary["brief"], summary["brief_assessment"] = generate_brief(summary)
        (out / "brief.txt").write_text(summary["brief"], encoding="utf-8")
    (out / "scene_summary.json").write_text(json.dumps(_clean(summary), indent=2))
    return summary


def run_aoi(aoi, start, end, latest_only=False, force=False, save_scene=False, **kw):
    """Process every pass over the AOI in [start, end). Yields one summary per pass.
    Pixels stay in memory; save_scene=True also writes them to the run dir as scene.tif
    (opt-in, for scenes you want a full SAR-backed figure of: see visual.py)."""
    scenes = find_scenes(aoi, start, end)
    if latest_only and scenes:
        scenes = [scenes[-1]]
    if not scenes:
        log.info("[%s] no Sentinel-1 pass %s..%s", aoi["name"], start, end)
    for meta in scenes:
        if not force and (RUNS / aoi["name"] / meta["scene_id"] / "scene_summary.json").exists():
            log.info("[%s] %s already processed, skipping", aoi["name"], meta["scene_id"])
            continue
        data = download(meta, aoi)
        with MemoryFile(data) as mem, mem.open() as ds:
            summary = process(DbSceneReader(ds), meta, aoi, **kw)
        if save_scene:
            (RUNS / aoi["name"] / meta["scene_id"] / "scene.tif").write_bytes(data)
        yield summary


def run_local(aoi, tiff, scene_id, acquired_utc, **kw):
    """Offline path: an already-downloaded VV+VH dB GeoTIFF."""
    meta = {"scene_id": scene_id, "acquired_utc": acquired_utc, "polarization": "VV+VH",
            "sensor": "Sentinel-1 IW GRD, VV+VH, 10 m"}
    with DbSceneReader(tiff) as reader:
        return process(reader, meta, aoi, **kw)


def report(name, s):
    log.info("[%s] %s %s: %d detections (%d on land dropped), %d dark", name, s["scene_id"],
             s["acquired_utc"], s["n_detections"], s["n_land_dropped"], s["n_dark"])
    for m in s["matches"]:
        tag = ", ".join(m["matched_vessel"]) if m["matched_vessel"] else "DARK"
        log.info("    %.5f, %.5f  conf %.2f  contrast %s dB  -> %s",
                 m["lat"], m["lon"], m["detector_conf"], m["contrast_db"], tag)
    if "brief" in s:
        print("\n" + s["brief"] + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("aois", nargs="*", default=list(AOIS), help=f"any of {list(AOIS)}")
    ap.add_argument("--date", help="search start YYYY-MM-DD; omit to use the most recent scenes")
    ap.add_argument("--days", type=int, default=1, help="window length (used with --date)")
    ap.add_argument("--lookback", type=int, default=14, help="days searched back when no --date given")
    ap.add_argument("--all-passes", action="store_true", help="process every pass, not just the newest")
    ap.add_argument("--tiff", type=Path, help="run offline on a local GeoTIFF (one AOI)")
    ap.add_argument("--scene-id", default="local")
    ap.add_argument("--time", help="acquisition UTC, e.g. 2024-06-03T14:21:29Z (with --tiff)")
    ap.add_argument("--no-brief", action="store_true", help="skip the Ollama brief")
    ap.add_argument("--force", action="store_true", help="re-process passes already in data/runs")
    ap.add_argument("--save-scene", action="store_true",
                    help="also keep the pixels as <run>/scene.tif (enables the full figure in visual.py)")
    ap.add_argument("--cfar-db", type=float, default=10.0, help="min peak-vs-background dB (<=0 disables)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    unknown = set(args.aois) - set(AOIS)
    if unknown:
        ap.error(f"unknown AOI(s) {sorted(unknown)}; choose from {list(AOIS)}")
    kw = {"brief": not args.no_brief, "cfar_db": args.cfar_db if args.cfar_db > 0 else None}

    if args.tiff:
        if len(args.aois) != 1 or not args.time:
            ap.error("--tiff needs exactly one AOI and --time")
        report(args.aois[0], run_local(get_aoi(args.aois[0]), args.tiff, args.scene_id, args.time, **kw))
        return

    AIS_LAG_DAYS = 5     # stay behind GFW's ~96 h AIS horizon (and EE ingestion lag)

    if args.date:
        start = date.fromisoformat(args.date)
        end = start + timedelta(days=args.days)
    else:
        end = date.today() - timedelta(days=AIS_LAG_DAYS)   # newest AIS-safe day
        start = end - timedelta(days=args.lookback)
    latest_only = not args.all_passes and not args.date      # "just the newest" when no date

    failed = 0
    for name in args.aois:
        try:
            for summary in run_aoi(get_aoi(name), start.isoformat(), end.isoformat(),
                                   latest_only=latest_only, force=args.force,
                                   save_scene=args.save_scene, **kw):
                report(name, summary)
        except Exception:                                         # one bad AOI shouldn't kill the loop
            log.exception("[%s] FAILED", name)
            failed += 1
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()