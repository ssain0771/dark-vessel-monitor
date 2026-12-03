"""
Figure for any pipeline run: load_run -> render -> save.

    python scripts/visual.py data/runs/<aoi>/<scene_id>
    python scripts/visual.py data/runs/<aoi>/<scene_id> --out figures/lancaster.png
    python scripts/visual.py data/runs/<aoi>/<scene_id> --fetch      # get pixels for the full figure

Two tiers, chosen by what the run directory holds:
  full    <run>/scene.tif exists (main.py --save-scene, or --fetch here): the map is drawn
          on the SAR backscatter and the featured target gets co-/cross-pol close-ups.
  simple  no pixels: the same map on a coastline basemap, everything else identical.
Both tiers carry the analytical panels, which need only the run's JSON:
  - featured-target facts (the dark target if there is one, else the strongest detection)
  - one dark target: leave-one-out ranking ("which target is the non-broadcaster?")
    otherwise: each detection's distance to its assigned AIS position vs. reachable radius
  - locator built from the AOI bbox, with distance to the nearest coast
  - footer caveats from the summary, plus the GFW cross-check if gfw_check.json exists

Correlation is recomputed with match_ais.match (the pipeline's own maximum one-to-one
matching) on the run's detections and cached AIS, and checked against scene_summary.json.
"""
import argparse
import json
import re
import textwrap
from datetime import datetime, timedelta
from pathlib import Path

import geoenv  # noqa: F401  (must precede rasterio / geopandas)
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from pyproj import Transformer
from shapely.geometry import Point, box

from aois import get_aoi
from calibration import DbSceneReader
from landmask import coast_path
from match_ais import ais_hour, build_ais, cache_path, match

ROOT = Path(__file__).resolve().parents[1]
LAND_SRC = ROOT / "data" / "raw" / "land_polygons.shp"      # OSM land polygons (ODbL)
CONTEXT_DIR = ROOT / "data" / "coastline" / "context"       # per-AOI locator cache (gitignored)
LOCATOR_HALF_KM = 350
CHIP_HALF_PX = 80                                           # 160 px = 1.6 km close-ups

# --- tokens (dataviz validate_palette: all-pairs PASS in both modes) ----------------------
INK, INK_2, HAIR, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
CRITICAL = "#dc3c3d"                                        # status critical, always labelled
MUTED, TRACK = "#bdbdbd", "#e6e6e6"
LAND, LAND_EDGE, SEA = "#e4e4e4", "#c4c4c4", "#f5f7f9"
ON_IMAGERY = {"radar": "#338ced", "ais": "#00a888", "text": "#ffffff",   # dark steps
              "halo": [pe.withStroke(linewidth=2.2, foreground="#000000", alpha=0.55)]}
ON_PAPER = {"radar": "#257de0", "ais": "#00b894", "text": INK,            # light steps
            "halo": [pe.withStroke(linewidth=2.4, foreground="#ffffff", alpha=0.9)]}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": HAIR, "axes.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "svg.fonttype": "none",
})


# --- loading -------------------------------------------------------------------------------
def load_run(run):
    """(detections, ais_raw, summary) for a run directory, any AOI."""
    run = Path(run)
    summary = json.loads((run / "scene_summary.json").read_text())
    detections = json.loads((run / "detections.json").read_text())
    path = cache_path(get_aoi(summary["aoi_id"]), summary["acquired_utc"])
    if not path.exists():
        # Never fall back to "no AIS": every detection would render as dark.
        raise SystemExit(f"AIS cache {path.name} not found (the AOI bbox may have changed, or the run "
                         f"predates bbox-keyed caching). Refresh the run first:\n"
                         f"    python scripts/match_ais.py {run}")
    ais = json.loads(path.read_text())
    return detections, {k: ais.get(k) or [] for k in ("ident", "positions")}, summary


def load_raster(path):
    with DbSceneReader(path) as r:
        return {"vv": r.band_db("vv", 0, 0, r.height, r.width),
                "vh": r.band_db("vh", 0, 0, r.height, r.width),
                "transform": r.transform, "crs": r.crs, "path": Path(path)}


def fetch_scene(run, summary):
    """Opt-in: download this pass's pixels into <run>/scene.tif."""
    from export_scene import download, find_scenes
    aoi = get_aoi(summary["aoi_id"])
    day = datetime.strptime(summary["acquired_utc"][:10], "%Y-%m-%d")
    metas = find_scenes(aoi, f"{day:%Y-%m-%d}", f"{day + timedelta(days=1):%Y-%m-%d}")
    meta = next((m for m in metas if m["scene_id"] == summary["scene_id"]), None)
    if meta is None:
        raise SystemExit(f"{summary['scene_id']} not found in Earth Engine for {day:%Y-%m-%d}")
    tmp = Path(run) / "scene.tmp"
    tmp.write_bytes(download(meta, aoi))
    tmp.replace(Path(run) / "scene.tif")


# --- analysis (recomputed with the pipeline's own matcher) ---------------------------------
def correlate(detections, ais_raw, summary):
    """Assignment links, per-detection results, and leave-one-out ranking."""
    ais = build_ais(ais_raw)
    _, gap_s = ais_hour(summary["acquired_utc"])
    results = match(detections, ais, gap_s)
    links = {k: next(i for i, a in enumerate(ais) if a is r["match"])
             for k, r in enumerate(results) if r["match"] is not None}
    dark = [k for k, r in enumerate(results) if r["match"] is None]

    recorded = [k for k, m in enumerate(summary["matches"]) if not m["matched_vessel"]]
    if dark != recorded:
        print(f"note: current matcher marks {dark} dark, scene_summary.json says {recorded}; "
              f"re-run match_ais.py on this run to refresh it")

    loo = None
    if len(dark) == 1 and len(detections) > 1:
        # hypothesis k = "target k is the non-broadcaster": how well do the rest explain AIS?
        # Ranked by targets left unexplained, then total residual distance.
        loo = []
        for k in range(len(detections)):
            rest = match([d for i, d in enumerate(detections) if i != k], ais, gap_s)
            loo.append((sum(r["match"] is None for r in rest),
                        sum(r["gap_km"] for r in rest if r["match"] is not None)))
    return ais, results, links, dark, loo


# --- geometry helpers ----------------------------------------------------------------------
def nice_length(span_km):
    return max(v for v in (0.5, 1, 2, 5, 10, 20, 50, 100, 200) if v <= span_km / 3)


def utm_label(epsg):
    south = epsg > 32700
    return f"UTM {epsg - (32700 if south else 32600)}{'S' if south else 'N'}, EPSG:{epsg}"


def context_land(aoi):
    """Land within LOCATOR_HALF_KM of the AOI centre, in the AOI's UTM, cached per AOI."""
    cache = CONTEXT_DIR / f"{aoi['name']}.parquet"
    if cache.exists():
        return gpd.read_parquet(cache)
    if not LAND_SRC.exists():
        return None
    w, s, e, n = aoi["bbox"]
    lat0 = (s + n) / 2
    dlat = LOCATOR_HALF_KM / 111.0
    dlon = min(LOCATOR_HALF_KM / (111.0 * max(np.cos(np.radians(lat0)), 0.05)), 179)
    ll = (max((w + e) / 2 - dlon, -180), max(lat0 - dlat, -90),
          min((w + e) / 2 + dlon, 180), min(lat0 + dlat, 90))
    land = gpd.read_file(LAND_SRC, bbox=ll).to_crs(aoi["utm_epsg"])
    cx, cy = Transformer.from_crs(4326, aoi["utm_epsg"], always_xy=True).transform((w + e) / 2, lat0)
    R = LOCATOR_HALF_KM * 1000 * 1.2
    clipped = land.clip(box(cx - R, cy - R, cx + R, cy + R)).union_all().simplify(500)
    out = gpd.GeoDataFrame(geometry=[clipped], crs=aoi["utm_epsg"]).explode(index_parts=False)
    out = out[~out.is_empty]
    CONTEXT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out


def rounded_hbar(ax, y, x0, width, height, color):
    """Bar from x0 with a rounded data-end."""
    r = min(height / 2, width / 2)
    ax.add_patch(Rectangle((x0, y - height / 2), max(width - r, 0), height, color=color, lw=0))
    ax.add_patch(FancyBboxPatch((x0 + max(width - 2 * r, 0), y - height / 2), 2 * r, height,
                                boxstyle=f"round,pad=0,rounding_size={r}", color=color, lw=0))


def panel_title(ax, text, sub=None):
    ax.set_title(text, loc="left", fontsize=9, fontweight="bold", color=INK, pad=14 if sub else 4)
    if sub:
        ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=7.5, color=INK_2, va="bottom")


def stretch(db):
    v = db[np.isfinite(db)]
    return (np.percentile(v, 2), np.percentile(v, 99.7)) if v.size else (-25, 0)


def chip(band, row, col, half=CHIP_HALF_PX):
    padded = np.pad(band, half, constant_values=np.nan)
    return padded[row:row + 2 * half, col:col + 2 * half]


# --- panels --------------------------------------------------------------------------------
def draw_map(ax, frame, detections, ais, links, dark, target, aoi, raster, st):
    to_km, ext = frame["to_km"], frame["extent"]
    if raster is not None:
        lo, hi = stretch(raster["vv"])
        ax.imshow(raster["vv"], cmap="gray", vmin=lo, vmax=hi, extent=ext, interpolation="nearest")
    else:
        ax.set_facecolor(SEA)
        land = gpd.read_parquet(coast_path(aoi["name"])) if coast_path(aoi["name"]).exists() else None
        if land is not None and len(land):                       # open-water AOIs have none
            land = land.to_crs(frame["crs"])
            ox, oy = frame["origin"]
            land = land.translate(-ox, -oy).scale(1e-3, 1e-3, origin=(0, 0))
            land.plot(ax=ax, color=LAND, edgecolor=LAND_EDGE, linewidth=0.5, zorder=1)
        ax.add_patch(Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2], fill=False,
                               ec=INK_2, lw=0.6, ls="-", zorder=2))

    D = np.array([to_km(d["lon"], d["lat"]) for d in detections]).reshape(-1, 2)
    A = np.array([to_km(a["lon"], a["lat"]) for a in ais]).reshape(-1, 2)
    for k, i in links.items():
        ax.plot(*zip(D[k], A[i]), color=st["radar"], lw=1.0, alpha=0.9, zorder=3, solid_capstyle="round")
    if len(A):
        ax.scatter(*A.T, marker="s", s=34, facecolors="none", edgecolors=st["ais"], linewidths=1.6,
                   zorder=4, path_effects=st["halo"])
    plain = [k for k in range(len(D)) if k not in dark]
    if plain:
        ax.scatter(*D[plain].T, marker="o", s=46, facecolors="none", edgecolors=st["radar"],
                   linewidths=1.6, zorder=5, path_effects=st["halo"])
    if dark:
        ax.scatter(*D[dark].T, marker="o", s=170, facecolors="none", edgecolors=CRITICAL,
                   linewidths=2.2, zorder=6, path_effects=st["halo"])

    w, h = ext[1] - ext[0], ext[3] - ext[2]
    placed = []                                                   # (x, y, left, below) of earlier labels
    for k, (x, y) in enumerate(D):
        left, below = x > ext[1] - 0.12 * w, y > ext[3] - 0.06 * h
        for px_, py_, pl, pb in placed:                           # dodge a neighbour's label
            if abs(x - px_) < 0.08 * w and abs(y - py_) < 0.05 * h and (left, below) == (pl, pb):
                left, below = not left, not below
        placed.append((x, y, left, below))
        ax.text(x + (-1 if left else 1) * 0.025 * w, y + (-1 if below else 1) * 0.018 * h, f"D{k}",
                ha="right" if left else "left", va="top" if below else "bottom",
                fontsize=8 if k == target else 7, fontweight="bold" if k == target else "normal",
                color=st["text"], zorder=7, path_effects=st["halo"])
    if raster is not None and target is not None:
        half_km = CHIP_HALF_PX * frame["px_km"]
        ax.add_patch(Rectangle(D[target] - half_km, 2 * half_km, 2 * half_km, fill=False,
                               ec=st["text"], lw=0.8, zorder=6))

    L = nice_length(w)
    x0, y0 = ext[0] + w / 2 - L / 2, ext[2] + 0.045 * h
    ax.add_patch(Rectangle((x0, y0), L, 0.011 * h, color=st["text"], lw=0, zorder=6))
    ax.text(x0 + L / 2, y0 + 0.022 * h, f"{L:g} km", color=st["text"], ha="center", va="bottom",
            fontsize=7.5, zorder=6, path_effects=st["halo"])
    ax.annotate("", xy=(ext[1] - 0.06 * w, ext[3] - 0.04 * h), xytext=(ext[1] - 0.06 * w, ext[3] - 0.12 * h),
                arrowprops=dict(arrowstyle="-|>", color=st["text"], lw=1.2), zorder=6)
    ax.text(ext[1] - 0.06 * w, ext[3] - 0.14 * h, "N", color=st["text"], ha="center", va="top",
            fontsize=8, fontweight="bold", path_effects=st["halo"])
    m = 0 if raster is not None else 0.03                         # simple: room for edge AIS cells
    ax.set_xlim(ext[0] - m * w, ext[1] + m * w); ax.set_ylim(ext[2] - m * h, ext[3] + m * h)
    ax.set_aspect("equal")
    ax.set_xlabel(f"km east  ({utm_label(frame['epsg'])})"); ax.set_ylabel("km north")
    panel_title(ax, "Radar detections and AIS presence",
                "Links show the pipeline's maximum one-to-one radar↔AIS assignment")

    hs, labels = [], []
    if plain:
        hs.append(ax.scatter([], [], marker="o", s=46, facecolors="none", edgecolors=st["radar"], linewidths=1.6))
        labels.append("Radar detection")
    if len(A):
        hs.append(ax.scatter([], [], marker="s", s=34, facecolors="none", edgecolors=st["ais"], linewidths=1.6))
        labels.append("AIS presence (GFW, 0.01° grid)")
    if links:
        hs.append(ax.plot([], [], color=st["radar"], lw=1.0)[0]); labels.append("Radar↔AIS assignment")
    if dark:
        hs.append(ax.scatter([], [], marker="o", s=110, facecolors="none", edgecolors=CRITICAL, linewidths=2.2))
        labels.append("Radar target, no AIS counterpart")
    if hs:
        leg = ax.legend(hs, labels, loc="best", frameon=True, fontsize=7.2, handletextpad=0.5,
                        borderpad=0.6, labelspacing=0.45, handlelength=1.6)
        leg.get_frame().set(facecolor=SURFACE, alpha=0.92, edgecolor="none")
        for t in leg.get_texts():
            t.set_color(INK)
    if not len(D):
        ax.text(0.5, 0.5, "No radar detections in this pass", transform=ax.transAxes, ha="center",
                color=st["text"], fontsize=10, path_effects=st["halo"])


def model_input(raster, row, col, half=CHIP_HALF_PX):
    """The detector's input for this window, through the detector's own preprocessing
    (DbSceneReader.chip -> uint8), so the panel cannot drift from what inference sees.
    Channels are [co-pol, cross-pol, co - cross] in dB windows, the trained order, shown
    as R, G, B."""
    with DbSceneReader(raster["path"]) as r:
        return (r.chip(row - half, col - half, 2 * half, 2 * half) * 255).astype("uint8")


def _chip_axes(cax, title):
    for sx, sy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:                # open crosshair
        cax.plot([sx * 90, sx * 220], [sy * 90, sy * 220], color=CRITICAL, lw=1.4, solid_capstyle="round")
    cax.add_patch(Rectangle((-740, -740), 200, 22, color="white", lw=0))
    cax.text(-640, -705, "200 m", color="white", ha="center", va="bottom", fontsize=7,
             path_effects=ON_IMAGERY["halo"])
    cax.set_xticks([]); cax.set_yticks([])
    for sp in cax.spines.values():
        sp.set_visible(False)
    panel_title(cax, title)


def draw_chips(fig, raster, frame, det, k, pols, x0, y0, w, gap=0.014):
    to_px = ~raster["transform"]
    col, row = (int(round(v)) for v in to_px * frame["to_crs"](det["lon"], det["lat"]))
    ext = [-CHIP_HALF_PX * 10, CHIP_HALF_PX * 10] * 2
    h = w * 13.33 / 7.5 * 0.96
    for i, (band, pol, kind) in enumerate([("vv", pols[0], "co-pol"), ("vh", pols[1], "cross-pol")]):
        cax = fig.add_axes([x0 + i * (w + gap), y0, w, h])
        c = chip(raster[band], row, col)
        lo, hi = stretch(c)
        im = cax.imshow(c, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest", extent=ext)
        _chip_axes(cax, f"D{k}  ·  {pol} ({kind})" if i == 0 else f"{pol} ({kind})")
        cb = fig.colorbar(im, cax=fig.add_axes([x0 + i * (w + gap), y0 - 0.03, w, 0.012]),
                          orientation="horizontal")
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=6.5, length=2, color=INK_2)
        cb.set_label("σ⁰ (dB)", fontsize=7, color=INK_2, labelpad=1)

    # What the detector receives: same window, model preprocessing, channels shown as RGB
    # (colours are true to the input, so they are not muted).
    cax = fig.add_axes([x0 + 2 * (w + gap), y0, w, h])
    cax.imshow(model_input(raster, row, col), interpolation="nearest", extent=ext)
    _chip_axes(cax, "Model input")
    fig.text(x0 + 2 * (w + gap), y0 - 0.012,
             f"R {pols[0]} · G {pols[1]} · B {pols[0]}-{pols[1]} (dB)\n"
             "Sea reads blue: co-cross\nis large over water",
             fontsize=6.8, color=INK_2, va="top", linespacing=1.35)


def draw_facts(fig, x, y, k, det, result, summary, coast_km, ais, results, links):
    if k is None:
        fig.text(x, y, "No radar detections to feature", fontsize=9, fontweight="bold", color=INK)
        return
    m = summary["matches"][k] if k < len(summary["matches"]) else {}
    status = "No AIS counterpart" if result["match"] is None else "Matched to broadcasting AIS"
    fig.text(x, y, f"Target D{k}", fontsize=9, fontweight="bold", color=INK)
    fig.text(x, y - 0.028, status, fontsize=8, color=CRITICAL if result["match"] is None else INK_2,
             fontweight="bold" if result["match"] is None else "normal")
    facts = [("Position", f"{det['lat']:.5f}°, {det['lon']:.5f}°"),
             ("Offshore", f"{coast_km:.0f} km to nearest coast" if coast_km is not None
              else f"> {LOCATOR_HALF_KM} km from mapped coast"),
             ("Detector confidence", f"{det['conf']:.2f}"),
             ("Peak vs. sea clutter", f"+{det['contrast_db']:.1f} dB" if det.get("contrast_db") is not None else "n/a"),
             ("Length", f"~{det['length_m']} m" if det.get("length_m") else "unresolved (≤ ~115 m)")]
    if result["match"] is None:
        if result.get("nearest_ais_km") is not None:
            # which target took the nearest reachable AIS position
            near = min(range(len(ais)), key=lambda i: _km(det, ais[i]))
            taker = next((j for j, i in links.items() if i == near), None)
            facts.append(("Nearest AIS position", f"{result['nearest_ais_km']:.1f} km"
                          + (f", assigned to D{taker} ({results[taker]['gap_km']:.1f} km)" if taker is not None else "")))
        else:
            facts.append(("Nearest AIS position", "none within reachable distance"))
    else:
        names = result["match"]["names"]
        who = names[0] if len(names) == 1 else f"one of {len(names)} {result['match']['flag']}-flagged"
        facts.append(("AIS assignment", f"{result['gap_km']:.1f} km of {result['reach_km']:.1f} km reachable; {who}"))
    yy = y - 0.068
    for label, value in facts:
        fig.text(x, yy, label, fontsize=7.2, color=INK_2)
        fig.text(x, yy - 0.024, value, fontsize=8.2, color=INK)
        yy -= 0.054
    if m:
        assert abs(m["lat"] - det["lat"]) < 1e-4                      # summary and detections agree


def _km(det, a):
    from match_ais import geod
    return geod.inv(det["lon"], det["lat"], a["lon"], a["lat"])[2] / 1000


def draw_ranking(ax, loo, target):
    order = sorted(range(len(loo)), key=lambda k: loo[k])
    alts = [k for k in order if k != target][:2]
    vmax = max(t for _, t in loo) or 1
    for row, k in enumerate(order):
        extra, total = loo[k]
        rounded_hbar(ax, row, 0, max(total, vmax * 0.004), 0.55, CRITICAL if k == target else MUTED)
        label = f"{total:.1f} km" + (f"  +{extra} unexplained" if extra else "")
        if k == target or k in alts or extra:
            ax.text(total + vmax * 0.012, row, label, va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(order)), [f"D{k}" for k in order])
    ax.set_ylim(len(order) - 0.4, -0.6); ax.set_xlim(0, vmax * 1.25)
    ax.set_xlabel("Total radar↔AIS residual if this target is the non-broadcaster (km)")
    margins = ", ".join(f"D{k} +{loo[k][1] - loo[target][1]:.1f} km" for k in alts if loo[k][0] == loo[target][0])
    panel_title(ax, "Which target is the non-broadcaster?",
                f"Lower = better fit. D{target} fits best" + (f" ({margins})." if margins else "."))


def draw_correlation(ax, results, st):
    n = len(results)
    vmax = max([r["reach_km"] or 0 for r in results] + [r.get("nearest_ais_km") or 0 for r in results] + [1])
    for row, r in enumerate(results):
        if r["match"] is not None:
            rounded_hbar(ax, row, 0, r["reach_km"], 0.42, TRACK)
            ax.scatter(r["gap_km"], row, s=42, color=st["radar"], zorder=3, edgecolors=SURFACE, linewidths=1.2)
        else:
            ax.text(0, row, "no AIS counterpart", va="center", fontsize=7.5, color=CRITICAL, fontweight="bold")
    ax.set_yticks(range(n), [f"D{k}" for k in range(n)])
    ax.set_ylim(n - 0.4, -0.6); ax.set_xlim(0, vmax * 1.08)
    ax.set_xlabel("Distance to assigned AIS position (dot) within reachable radius (bar), km")
    panel_title(ax, "How each detection is explained",
                "AIS position must be reachable: speed × worst-case time offset + 1.2 km tolerance")


def draw_locator(ax, land, aoi, coast_km):
    w, s, e, n = aoi["bbox"]
    t = Transformer.from_crs(4326, aoi["utm_epsg"], always_xy=True)
    cx, cy = t.transform((w + e) / 2, (s + n) / 2)
    R = LOCATOR_HALF_KM * 1000
    if land is not None and len(land):
        land.translate(-cx, -cy).scale(1e-3, 1e-3, origin=(0, 0)).plot(
            ax=ax, color=LAND, edgecolor=LAND_EDGE, linewidth=0.4)
    xs, ys = t.transform([w, e, e, w], [s, s, n, n])
    bx, by = (np.array(xs) - cx) / 1000, (np.array(ys) - cy) / 1000
    pad = 6                                                           # keep tiny AOIs visible
    ax.add_patch(Rectangle((bx.min() - pad, by.min() - pad), np.ptp(bx) + 2 * pad, np.ptp(by) + 2 * pad,
                           fill=False, ec=CRITICAL, lw=1.6, zorder=5))
    label = "AOI" + (f"\n{coast_km:.0f} km offshore" if coast_km is not None else "")
    ax.annotate(label, xy=(0, by.min() - pad), xytext=(0, -0.55 * LOCATOR_HALF_KM), ha="center", va="top",
                fontsize=7.2, color=INK, arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.6),
                path_effects=ON_PAPER["halo"])
    L = 100
    ax.add_patch(Rectangle((-0.9 * R / 1000, -0.9 * R / 1000), L, 6, color=INK_2, lw=0))
    ax.text(-0.9 * R / 1000 + L / 2, -0.9 * R / 1000 + 14, f"{L} km", ha="center", fontsize=6.5, color=INK_2)
    ax.set_xlim(-R / 1000, R / 1000); ax.set_ylim(-R / 1000, R / 1000); ax.set_aspect("equal")
    ax.set_facecolor(SEA if land is not None else SURFACE)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    panel_title(ax, "Location", f"{aoi['coast']}")
    if land is None:
        ax.text(0, 0.35 * R / 1000, "coastline source not found", ha="center", fontsize=7, color=INK_2)


# --- figure --------------------------------------------------------------------------------
def render(detections, ais_raw, summary, raster=None, gfw=None):
    aoi = get_aoi(summary["aoi_id"])
    ais, results, links, dark, loo = correlate(detections, ais_raw, summary)
    target = dark[0] if dark else (int(np.argmax([d["conf"] for d in detections])) if detections else None)
    st = ON_IMAGERY if raster is not None else ON_PAPER

    # common planar frame: km from the SW corner of the raster (full) or the AOI (simple)
    crs = raster["crs"] if raster is not None else f"EPSG:{aoi['utm_epsg']}"
    to_crs = Transformer.from_crs(4326, crs, always_xy=True).transform
    if raster is not None:
        T, (H, W) = raster["transform"], raster["vv"].shape
        x_min, y_max = T.c, T.f
        x_max, y_min = x_min + W * T.a, y_max + H * T.e
        px_km = abs(T.a) / 1000
    else:
        w, s, e, n = aoi["bbox"]
        xs, ys = to_crs([w, e, e, w], [s, s, n, n])
        x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
        px_km = None
    frame = {"crs": crs, "epsg": aoi["utm_epsg"], "origin": (x_min, y_min), "to_crs": to_crs,
             "px_km": px_km, "extent": [0, (x_max - x_min) / 1000, 0, (y_max - y_min) / 1000],
             "to_km": lambda lon, lat: tuple((v - o) / 1000 for v, o in zip(to_crs(lon, lat), (x_min, y_min)))}

    land = context_land(aoi)
    coast_km = None
    if land is not None and len(land) and target is not None:
        p = Point(Transformer.from_crs(4326, aoi["utm_epsg"], always_xy=True)
                  .transform(detections[target]["lon"], detections[target]["lat"]))
        coast_km = float(land.distance(p).min() / 1000)

    fig = plt.figure(figsize=(13.33, 7.5), facecolor=SURFACE)
    when = datetime.strptime(summary["acquired_utc"], "%Y-%m-%dT%H:%M:%SZ")
    n_det, n_ais, n_dark = len(detections), len(ais_raw["ident"]), len(dark)
    headline = ({0: "Every radar detection explained by a broadcasting AIS vessel",
                 1: "One radar-detected vessel without an AIS counterpart"}
                .get(n_dark, f"{n_dark} radar-detected vessels without an AIS counterpart"))
    if n_det == 0:
        headline = "No radar detections in this pass"
    fig.text(0.035, 0.955, f"{headline}  ·  {summary['aoi']}", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.035, 0.918, f"{summary['sensor']}  ·  {when:%d %b %Y, %H:%M} UTC  ·  {n_det} radar "
             f"target{'s' if n_det != 1 else ''}, {n_ais} vessel{'s' if n_ais != 1 else ''} broadcasting AIS "
             f"in the same hour, {n_dark} without an AIS counterpart", fontsize=9.5, color=INK_2)

    ax = fig.add_axes([0.035, 0.175, 0.36, 0.68])
    draw_map(ax, frame, detections, ais, links, dark, target, aoi, raster, st)

    if raster is not None and target is not None:
        pols = re.search(r"(VV|HH)\+(VH|HV)", summary["sensor"]).groups()
        draw_chips(fig, raster, frame, detections[target], target, pols, 0.44, 0.60, 0.118)
        draw_facts(fig, 0.835, 0.845, target, detections[target], results[target], summary, coast_km,
                   ais, results, links)
        lx = fig.add_axes([0.79, 0.175, 0.175, 0.235])
        bx = fig.add_axes([0.475, 0.175, 0.27, 0.235])
    else:
        if target is not None:
            draw_facts(fig, 0.44, 0.845, target, detections[target], results[target], summary, coast_km,
                       ais, results, links)
        lx = fig.add_axes([0.70, 0.50, 0.265, 0.35])
        bx = fig.add_axes([0.475, 0.175, 0.49, 0.235])

    has_links = bool(links)
    if loo is not None:
        draw_ranking(bx, loo, target)
    elif has_links:
        draw_correlation(bx, results, st)
    else:
        bx.axis("off")
        msg = ("No radar detections in this pass." if not results else
               "No vessel was broadcasting AIS in this AOI during the hour, so every radar\n"
               "detection is unexplained by construction. Before treating this as dark activity,\n"
               "rule out an AIS coverage gap (python scripts/gfw_sar.py check <run>).")
        bx.text(0, 0.75, msg, transform=bx.transAxes, fontsize=8.5, color=INK, va="top", linespacing=1.6)
        panel_title(bx, "How each detection is explained")
    if loo is not None or has_links:
        bx.grid(axis="x", color=HAIR, lw=0.5); bx.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            bx.spines[sp].set_visible(False)
        bx.tick_params(axis="y", length=0)
    draw_locator(lx, land, aoi, coast_km)

    # footer
    reach = max([r["reach_km"] or 0 for r in results] + [0])
    offset = (f"With a worst-case {summary['ais_max_time_gap_min']:.0f} min AIS time offset an AIS position can be "
              f"up to {reach:.0f} km from where its vessel was imaged. " if reach else
              "No AIS was present in this AOI during the hour. ")
    read = ("How to read this: a flag marks a lead to investigate, rather than a confirmed dark vessel. " + offset +
            f"A target is dark when a maximum one-to-one assignment cannot pair it "
            f"with any reachable AIS position; within a competing group, which target is dark is the best fit. "
            + summary["caveats"])
    if gfw:
        agree = gfw["dark_agree"] == n_dark and not gfw["dark_gfw_not_ours"] and not gfw["dark_ours_not_gfw"]
        read += (f" Independent check: GFW's SAR detections for this pass pair with {gfw['paired']} of our "
                 f"{gfw['ours']} detections ({gfw['gfw']} GFW total); dark-vessel calls "
                 f"{'agree' if agree else 'differ'}.")
    fig.text(0.035, 0.040, "\n".join(textwrap.wrap(read, 235)), fontsize=7.0, color=INK_2, va="bottom",
             linespacing=1.45)
    credits = [f"Contains modified Copernicus Sentinel data {when:%Y} ({summary['scene_id']})",
               "AIS: Powered by Global Fishing Watch"]
    if land is not None or coast_path(aoi["name"]).exists():
        credits.append("Coastline © OpenStreetMap contributors (ODbL)")
    credits.append("Detector: YOLOv8s trained on xView3-SAR")
    fig.text(0.035, 0.014, "  ·  ".join(credits) + ".", fontsize=6.8, color=INK_2)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="data/runs/<aoi>/<scene_id>")
    ap.add_argument("--out", type=Path, help="output .png (an .svg is written beside it); default <run>/figure.png")
    ap.add_argument("--fetch", action="store_true", help="download this pass's pixels into <run>/scene.tif first")
    args = ap.parse_args()

    detections, ais_raw, summary = load_run(args.run)
    scene = args.run / "scene.tif"
    if args.fetch and not scene.exists():
        fetch_scene(args.run, summary)
    gfw_file = args.run / "gfw_check.json"
    fig = render(detections, ais_raw, summary,
                 raster=load_raster(scene) if scene.exists() else None,
                 gfw=json.loads(gfw_file.read_text()) if gfw_file.exists() else None)

    out = args.out or args.run / "figure.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=220, facecolor=SURFACE)
    fig.savefig(out.with_suffix(".svg"), facecolor=SURFACE)
    plt.close(fig)
    print(f"{out.with_suffix('.png')}  ({'full, SAR-backed' if scene.exists() else 'simple, no scene.tif'})")


if __name__ == "__main__":
    main()
