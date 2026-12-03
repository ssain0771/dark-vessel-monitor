"""
SAR preprocessing for the dark-vessel project.

Turns raw Sentinel-1 GRD scenes into model-ready chips:
  raw DN -> calibrated sigma0 dB (per-band LUT) -> normalized 3-channel [VV, VH, VV-VH].

The same recipe is applied to the xView3 training scenes and to the Earth Engine
inference clips, so both ends normalize identically.

Use SceneCalibrator per scene: it parses each band's calibration LUT once and keeps
the tiff files open, so tiling a scene into many chips does not re-do that work.

    with SceneCalibrator(scene_dir) as cal:
        chip = cal.chip(r0, c0, 640, 640)      # (640, 640, 3) float in [0, 1]
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import geoenv  # noqa: F401  (must precede rasterio)
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.interpolate import RegularGridInterpolator

PIXEL_M = 10                                      # Sentinel-1 GRD ground sampling, metres/pixel
DB_WINDOWS = {                                    # per-channel clip windows (dB) for normalization
    "vv": (-30, 15),
    "vh": (-35, 5),
    "ratio": (0, 20),
}


def db_to_input(db, lo, hi):
    """Clip a dB array to [lo, hi] and scale to [0, 1]."""
    return np.clip((db - lo) / (hi - lo), 0, 1)


def box_side(length_m, default_m=25, min_px=10, pad=4):
    """Pixel side length for a vessel's box, from its length in metres."""
    L = length_m if np.isfinite(length_m) else default_m
    return max(L / PIXEL_M, min_px) + pad         # floor so tiny boats are not sub-tiny


class SceneCalibrator:
    """Per-scene calibrator: loads both bands' LUTs and tiffs once, reuses across chips."""

    def __init__(self, scene_dir):
        scene_dir = Path(scene_dir)
        self._interp = {}                         # band -> sigmaNought interpolator
        self._ds = {}                             # band -> open rasterio dataset
        for band in ("vv", "vh"):
            cal = next((scene_dir / "annotation" / "calibration").glob(f"calibration-*-{band}-*.xml"))
            tiff = next((scene_dir / "measurement").glob(f"*-{band}-*.tiff"))
            self._interp[band] = self._load_lut(cal)
            self._ds[band] = rasterio.open(tiff)
        self.height = self._ds["vv"].height
        self.width = self._ds["vv"].width

    @staticmethod
    def _load_lut(cal_path):
        """Parse a calibration XML into a sigmaNought interpolator over (line, pixel)."""
        vecs = ET.parse(cal_path).getroot().findall(".//calibrationVectorList/calibrationVector")
        lines = np.array([int(v.findtext("line")) for v in vecs])
        pixels = np.array([int(x) for x in vecs[0].findtext("pixel").split()])
        sigma = np.array([[float(x) for x in v.findtext("sigmaNought").split()] for v in vecs])
        return RegularGridInterpolator((lines, pixels), sigma, bounds_error=False, fill_value=None)

    def band_db(self, band, r0, c0, h, w):
        """Calibrated sigma0 in dB for one band over a window (DN=0 nodata -> NaN)."""
        dn = self._ds[band].read(1, window=Window(c0, r0, w, h)).astype("float32")
        rr, cc = np.meshgrid(np.arange(r0, r0 + dn.shape[0]),
                             np.arange(c0, c0 + dn.shape[1]), indexing="ij")
        sig = self._interp[band](np.column_stack([rr.ravel(), cc.ravel()])).reshape(dn.shape)
        sigma0 = np.where(dn > 0, dn ** 2 / sig ** 2, np.nan)
        return 10 * np.log10(sigma0)

    def chip(self, r0, c0, h, w):
        """Normalized 3-channel [VV, VH, VV-VH] input for a window, float in [0, 1]."""
        vv = self.band_db("vv", r0, c0, h, w)
        vh = self.band_db("vh", r0, c0, h, w)
        chans = np.stack([
            db_to_input(vv, *DB_WINDOWS["vv"]),
            db_to_input(vh, *DB_WINDOWS["vh"]),
            db_to_input(vv - vh, *DB_WINDOWS["ratio"]),   # log ratio = dB difference
        ], axis=-1)
        return np.nan_to_num(chans, nan=0.0)              # nodata -> black

    def close(self):
        for ds in self._ds.values():
            ds.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def length_from_box(w_px, h_px, min_px=10, pad=4):
    """Inverse of box_side: vessel length (m) from a predicted box, or None when the box is
    at the min_px floor (training boxes for anything <= min_px*PIXEL_M were all floored to
    the same size, so the model cannot tell a 15 m boat from a 100 m one)."""
    side = max(w_px, h_px) - pad
    if side <= min_px * 1.15:                     # within ~15% of the floor -> unresolved
        return None
    return round(side * PIXEL_M)


class DbSceneReader:
    """Already-calibrated (sigma0 dB) 2-band GeoTIFF, band 1 = co-pol (VV or HH),
       band 2 = cross-pol (VH or HV), e.g. an Earth Engine export.
       Same .chip interface as SceneCalibrator, so the detection loop is identical.

       src is a path or an already-open rasterio dataset (e.g. from a MemoryFile). An open
       dataset stays owned by the caller and is not closed here."""

    BAND = {"vv": 1, "vh": 2, "co": 1, "cross": 2}

    def __init__(self, src):
        self._owns = not hasattr(src, "read")
        self.ds = rasterio.open(src) if self._owns else src
        self.height, self.width = self.ds.height, self.ds.width
        self.transform, self.crs = self.ds.transform, self.ds.crs   # kept for reprojection

    def _read_db(self, bands, r0, c0, h, w):
        """Read bands as float32 dB with nodata -> NaN. EE exports declare nodata=0.0, which
        is otherwise a legal dB value and would normalize to mid-grey instead of black.
        Boundless, so windows past the raster edge are NaN-padded to the requested size."""
        a = self.ds.read(bands, window=Window(c0, r0, w, h), masked=True,
                         boundless=True, out_dtype="float32")
        return a.filled(np.nan)

    def band_db(self, band, r0, c0, h, w):
        """sigma0 dB for one band over a window (same signature as SceneCalibrator)."""
        return self._read_db(self.BAND[band], r0, c0, h, w)

    def chip(self, r0, c0, h, w):
        vv, vh = self._read_db([1, 2], r0, c0, h, w)            # co-pol, cross-pol
        with np.errstate(invalid="ignore"):                     # NaN nodata is expected here
            chans = np.stack([
                db_to_input(vv, *DB_WINDOWS["vv"]),
                db_to_input(vh, *DB_WINDOWS["vh"]),
                db_to_input(vv - vh, *DB_WINDOWS["ratio"]),
            ], axis=-1)
        return np.nan_to_num(chans, nan=0.0)

    def coverage(self):
        """Fraction of the raster with valid data (a pass can clip the AOI at swath edge)."""
        return float((self.ds.read_masks(1) > 0).mean())

    def close(self):
        if self._owns:
            self.ds.close()

    def __enter__(self): return self
    def __exit__(self, *a): self.close()


if __name__ == "__main__":
    # Self-test on one scene: reproduce the band dB stats and save a chip with its boxes.
    import pandas as pd
    import matplotlib.pyplot as plt

    ROOT = Path(__file__).resolve().parents[1]
    SCENE = "S1A_IW_GRDH_1SDV_20200114T051927_20200114T051952_030792_038823_CCB8"
    SCENE_DIR = ROOT / "data/raw/scenes" / f"{SCENE}.SAFE"

    lab = pd.read_csv(ROOT / "data/labels/GRD_train.csv")
    lab = lab[(lab.scene_id == "81f64a8d90b22463t") & (lab.is_vessel == True)]
    v = lab.loc[lab.vessel_length_m.idxmax()]
    cr, cc = int(v.detect_scene_row), int(v.detect_scene_column)
    R = 200
    r0, c0, S = cr - R, cc - R, 2 * R

    with SceneCalibrator(SCENE_DIR) as cal:
        for band in ("vv", "vh"):
            db = cal.band_db(band, r0, c0, S, S)
            print(band, "median %.1f | max %.1f" % (np.nanmedian(db), np.nanmax(db)))
        img = cal.chip(r0, c0, S, S)
    print("chip", img.shape, "min %.3f | max %.3f" % (img.min(), img.max()))

    sub = lab[(lab.detect_scene_row >= r0) & (lab.detect_scene_row < r0 + S) &
              (lab.detect_scene_column >= c0) & (lab.detect_scene_column < c0 + S)]
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(img)
    for _, d in sub.iterrows():
        x, y = d.detect_scene_column - c0, d.detect_scene_row - r0
        s = box_side(d.vessel_length_m)
        ax.add_patch(plt.Rectangle((x - s / 2, y - s / 2), s, s, fill=False, edgecolor="lime", lw=1.2))
    ax.axis("off")
    plt.savefig(ROOT / "data/chip_check.png", dpi=120, bbox_inches="tight")
    print("saved chip_check.png,", len(sub), "vessels")
