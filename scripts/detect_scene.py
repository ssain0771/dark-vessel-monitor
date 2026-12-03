"""
Run the frozen YOLO vessel detector over a whole scene and geolocate the hits.

    detections = detect(path_or_reader)      # list of dicts, see below

Each detection: {lon, lat, conf, length_m, peak_db, contrast_db}
  - conf: detector confidence (not a match confidence)
  - length_m: box-derived length, None when the box is at the training-label floor
  - contrast_db: CFAR-style check, co-pol peak inside the box minus the median of the
    surrounding 400 m background. Real hard targets sit ~20-50 dB above sea clutter;
    sidelobe arms and speckle spikes do not. Detections below cfar_db are dropped
    (cfar_db=None keeps everything and just reports the value). The 10 dB default is a
    conservative floor, not yet tuned on labelled data.
"""
import argparse
from pathlib import Path

import numpy as np
from pyproj import Transformer

from calibration import DbSceneReader, length_from_box

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/vessel_yolov8s_v1.pt"
CHIP, STRIDE, MERGE = 640, 512, 10                # same tiling as training; 10 px dedup radius
BATCH = 16                                        # tiles per GPU forward pass
MAX_NODATA = 0.5                                  # skip tiles that are mostly outside the swath
CFAR_RING_PX, CFAR_GUARD_PX = 40, 3               # 400 m background window, 30 m guard

_models = {}


def _model(path):
    if path not in _models:                       # load once per process, reuse across scenes
        from ultralytics import YOLO              # heavy import, only when detecting
        _models[path] = YOLO(path)
    return _models[path]


def tile_origins(n, chip=CHIP, stride=STRIDE):
    """Tile starts along one axis that cover all n pixels. The last tile is shifted back to
    end exactly at the edge (a plain range(0, n - chip + 1, stride) silently skips the
    remainder strip). If n < chip there is one tile and the reader NaN-pads it."""
    if n <= chip:
        return [0]
    starts = list(range(0, n - chip + 1, stride))
    if starts[-1] + chip < n:
        starts.append(n - chip)
    return starts


def cfar_contrast(reader, x, y, w, h):
    """(peak_db, contrast_db) for a box centred at pixel (x, y) on the co-pol band;
    either is None when there is not enough valid data to say."""
    half = int(max(w, h) / 2) + CFAR_GUARD_PX
    R = max(CFAR_RING_PX, half + 10)
    cx, cy = int(round(x)), int(round(y))
    db = reader.band_db("vv", cy - R, cx - R, 2 * R + 1, 2 * R + 1)   # band 1 = co-pol
    inner = np.zeros(db.shape, bool)
    inner[R - half:R + half + 1, R - half:R + half + 1] = True
    box, bg = db[inner], db[~inner]
    box, bg = box[np.isfinite(box)], bg[np.isfinite(bg)]
    if box.size == 0:
        return None, None
    peak = float(box.max())
    if bg.size < 50:
        return peak, None
    return peak, peak - float(np.median(bg))


def _predict(model, batch, conf):
    """batch: list of (r0, c0, chip). Returns [(x, y, w, h, conf)] in scene pixels."""
    # ultralytics treats numpy input as BGR and flips it; pre-flip so the model sees the
    # trained [VV, VH, VV-VH] order (see LEARNED.md, 2026-11-21).
    results = model.predict([c[..., ::-1] for _, _, c in batch], conf=conf, verbose=False)
    out = []
    for (r0, c0, _), res in zip(batch, results):
        for (x, y, w, h), c in zip(res.boxes.xywh.tolist(), res.boxes.conf.tolist()):
            out.append((c0 + x, r0 + y, w, h, c))
    return out


def dedup(dets, radius=MERGE):
    """Greedy centre-distance suppression across overlapping tiles, highest conf first.
    Distance, not IoU: IoU is unstable on near-point targets."""
    kept = []
    for d in sorted(dets, key=lambda d: d[4], reverse=True):
        if all((d[0] - k[0]) ** 2 + (d[1] - k[1]) ** 2 > radius ** 2 for k in kept):
            kept.append(d)
    return kept


def detect(src, model_path=MODEL, conf=0.3, cfar_db=10.0):
    """src: a dB GeoTIFF path or an open DbSceneReader (anything with chip, band_db,
    height, width, transform, crs)."""
    model = _model(str(model_path))
    owns = not hasattr(src, "chip")
    reader = DbSceneReader(src) if owns else src
    try:
        raw, batch = [], []
        for r0 in tile_origins(reader.height):
            for c0 in tile_origins(reader.width):
                chip = (reader.chip(r0, c0, CHIP, CHIP) * 255).astype("uint8")
                if (chip == 0).all(axis=-1).mean() > MAX_NODATA:
                    continue
                batch.append((r0, c0, chip))
                if len(batch) == BATCH:
                    raw += _predict(model, batch, conf)
                    batch = []
        if batch:
            raw += _predict(model, batch, conf)

        to_wgs84 = Transformer.from_crs(reader.crs, "EPSG:4326", always_xy=True)
        detections = []
        for x, y, w, h, c in dedup(raw):
            peak, contrast = cfar_contrast(reader, x, y, w, h)
            if cfar_db is not None and contrast is not None and contrast < cfar_db:
                continue
            lon, lat = to_wgs84.transform(*(reader.transform * (x, y)))
            detections.append({"lon": lon, "lat": lat, "conf": c,
                               "length_m": length_from_box(w, h),
                               "peak_db": peak, "contrast_db": contrast})
    finally:
        if owns:
            reader.close()
    return detections


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Detect vessels in a local dB GeoTIFF.")
    ap.add_argument("tiff", type=Path)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--cfar-db", type=float, default=None, help="drop below this contrast")
    args = ap.parse_args()
    for v in detect(args.tiff, conf=args.conf, cfar_db=args.cfar_db):
        print(f"{v['lat']:.5f}, {v['lon']:.5f}  conf {v['conf']:.2f}  "
              f"length {v['length_m']}  contrast {v['contrast_db']}")
