"""
Find Sentinel-1 GRD passes over an AOI in Earth Engine and stream each clip into memory.

    for meta in find_scenes(aoi, "2024-06-01", "2024-06-13"):     # one metadata call
        data = download(meta, aoi)                                 # one pixel call per pass
        with MemoryFile(data) as mem, mem.open() as ds:
            ...

A "scene" here is one satellite pass: GRD products are cut into ~25 s frames, and an AOI on
a frame boundary is split across two of them. Frames from the same pass (same platform,
relative orbit and day) are mosaicked so the whole AOI is covered and no ship is seen twice.

Polarization: dual-pol IW is VV+VH almost everywhere, but the Arctic is often HH+HV. Both
pairs are exported in the same band order, (co-pol, cross-pol), so the detector reads
band 1 = co, band 2 = cross either way. meta["polarization"] records which pair it was.
"""
import os
from datetime import datetime, timezone
from itertools import groupby

import ee

from net import session

EE_PROJECT = os.environ.get("EE_PROJECT", "darkvesselmonitor")
MAX_BYTES = 50 * 1024 * 1024          # EE getDownloadURL hard cap
POL_PAIRS = [("VV", "VH"), ("HH", "HV")]
PROPS = ["system:time_start", "relativeOrbitNumber_start", "orbitProperties_pass",
         "platform_number", "transmitterReceiverPolarisation"]

_ee_ready = False


def _init_ee():
    global _ee_ready
    if not _ee_ready:
        ee.Initialize(project=EE_PROJECT)
        _ee_ready = True


def _dual_pol_filter():
    has = lambda p: ee.Filter.listContains("transmitterReceiverPolarisation", p)
    return ee.Filter.Or(*[ee.Filter.And(has(co), has(cross)) for co, cross in POL_PAIRS])


def find_scenes(aoi, start, end, mode="IW", scale=10, min_coverage=0.5, max_frames=200):
    """Metadata for every pass over the AOI in [start, end), oldest first, in one EE call.
    Passes whose footprint covers less than min_coverage of the AOI are dropped before any
    pixels are downloaded (a swath edge clipping a corner of the box is not worth a run)."""
    _init_ee()
    region = ee.Geometry.Rectangle(list(aoi["bbox"]))
    col = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(region)
           .filterDate(start, end)
           .filter(ee.Filter.eq("instrumentMode", mode))
           .filter(_dual_pol_filter())
           .sort("system:time_start"))
    # only the properties we need, not the full ~100-field metadata of every frame
    aoi_area = region.area(1)
    slim = col.limit(max_frames).map(lambda i: ee.Feature(None, i.toDictionary(PROPS)).set({
        "id": i.get("system:id"),
        "cov": i.geometry().intersection(region, 1).area(1).divide(aoi_area)}))
    frames = [{"id": f["properties"].pop("id"), "properties": f["properties"]}
              for f in slim.getInfo()["features"]]

    def pass_key(f):
        p = f["properties"]
        day = datetime.fromtimestamp(p["system:time_start"] / 1000, tz=timezone.utc).date()
        return p.get("platform_number"), p.get("relativeOrbitNumber_start"), day

    scenes = []
    for _, group in groupby(frames, key=pass_key):          # frames already time-sorted
        group = list(group)
        coverage = min(1.0, sum(f["properties"]["cov"] for f in group))   # frames ~abut
        if coverage < min_coverage:
            continue
        p = group[0]["properties"]
        pols = next(pair for pair in POL_PAIRS
                    if set(pair) <= set(p["transmitterReceiverPolarisation"]))
        t = datetime.fromtimestamp(p["system:time_start"] / 1000, tz=timezone.utc)
        scenes.append({
            "scene_id": group[0]["id"].split("/")[-1],
            "frames": [f["id"] for f in group],
            "acquired_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "relative_orbit": p.get("relativeOrbitNumber_start"),
            "pass": p.get("orbitProperties_pass"),
            "platform": p.get("platform_number"),
            "instrument_mode": mode,
            "polarization": "+".join(pols),
            "sensor": f"Sentinel-1{p.get('platform_number') or ''} {mode} GRD, {'+'.join(pols)}, {scale} m",
            "crs": f"EPSG:{aoi['utm_epsg']}",
            "scale": scale,
            "footprint_coverage": round(coverage, 3),
        })
    return scenes


def download(meta, aoi):
    """GeoTIFF bytes (float32 dB, band 1 co-pol, band 2 cross-pol) for one pass."""
    _init_ee()
    pols = meta["polarization"].split("+")
    frames = [ee.Image(f).select(pols) for f in meta["frames"]]
    img = frames[0] if len(frames) == 1 else ee.ImageCollection(frames).mosaic()
    region = ee.Geometry.Rectangle(list(aoi["bbox"]))
    url = img.toFloat().getDownloadURL({                       # S1_GRD is float64: halve the bytes
        "region": region, "scale": meta["scale"], "crs": meta["crs"], "format": "GEO_TIFF"})

    with session().get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        buf = bytearray()
        for block in r.iter_content(1 << 20):
            buf.extend(block)
            if len(buf) > MAX_BYTES:
                raise ValueError(f"{aoi['name']}: download exceeds 50 MB, shrink the AOI")
    if not buf.startswith((b"II*\x00", b"MM\x00*")):           # TIFF magic
        raise ValueError(f"EE did not return a GeoTIFF: {bytes(buf[:200])!r}")
    return bytes(buf)


if __name__ == "__main__":
    import sys
    from aois import get_aoi
    name = sys.argv[1] if len(sys.argv) > 1 else "vancouver"
    start = sys.argv[2] if len(sys.argv) > 2 else "2024-02-01"
    end = sys.argv[3] if len(sys.argv) > 3 else "2024-04-15"
    scenes = find_scenes(get_aoi(name), start, end)
    print(f"{name}: {len(scenes)} pass(es) {start}..{end}")
    for m in scenes:
        print(m["acquired_utc"], m["scene_id"], m["polarization"], len(m["frames"]), "frame(s)")