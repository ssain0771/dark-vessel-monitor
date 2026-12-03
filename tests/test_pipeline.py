"""Unit tests for the deterministic parts of the pipeline (no network, no GPU)."""
import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

import landmask
from aois import AOIS, get_aoi, utm_epsg
from calibration import DbSceneReader, box_side, length_from_box
from detect_scene import CHIP, STRIDE, cfar_contrast, dedup, tile_origins
from match_ais import ais_hour, build_ais, match


# --- tiling ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [100, 640, 641, 1152, 1320, 1896, 5000])
def test_tiles_cover_every_pixel(n):
    starts = tile_origins(n)
    covered = np.zeros(n, bool)
    for s in starts:
        covered[s:s + CHIP] = True
    assert covered.all()
    assert all(0 <= s and (s + CHIP <= n or n < CHIP) for s in starts)
    assert all(b - a <= STRIDE for a, b in zip(starts, starts[1:]))   # overlap never shrinks


def test_dedup_keeps_highest_conf_and_distinct_targets():
    dets = [(100, 100, 14, 14, 0.4), (103, 104, 14, 14, 0.9), (300, 300, 14, 14, 0.5)]
    kept = dedup(dets)
    assert [d[4] for d in kept] == [0.9, 0.5]


# --- box geometry ---------------------------------------------------------------------
@pytest.mark.parametrize("L", [150, 200, 300])
def test_length_inverts_box_side(L):
    s = box_side(L)
    assert length_from_box(s, s) == pytest.approx(L, abs=1)


@pytest.mark.parametrize("L", [10, 25, 100, float("nan")])
def test_length_unresolved_at_label_floor(L):
    s = box_side(L)
    assert length_from_box(s, s) is None


# --- reader: nodata + edges -----------------------------------------------------------
@pytest.fixture
def dataset():
    a = np.full((2, 50, 50), -20.0)
    a[1] = -30.0
    a[:, :10, :] = 0.0                            # EE nodata
    a[0, 30, 30] = 20.0                           # one bright target, 40 dB above clutter
    with MemoryFile() as m:
        with m.open(driver="GTiff", width=50, height=50, count=2, dtype="float64",
                    nodata=0.0, crs="EPSG:32610", transform=from_origin(500000, 5450000, 10, 10)) as d:
            d.write(a)
        with m.open() as ds:
            yield ds


def test_nodata_is_black_not_zero_db(dataset):
    chip = DbSceneReader(dataset).chip(0, 0, 20, 20)
    assert (chip[:10] == 0).all()                 # nodata rows -> 0 in every channel
    assert (chip[10:] > 0).any()


def test_boundless_chip_is_padded(dataset):
    chip = DbSceneReader(dataset).chip(40, 40, 32, 32)
    assert chip.shape == (32, 32, 3)
    assert (chip[10:] == 0).all() and (chip[:, 10:] == 0).all()


def test_reader_does_not_close_borrowed_dataset(dataset):
    with DbSceneReader(dataset):
        pass
    assert not dataset.closed


def test_cfar_contrast(dataset):
    r = DbSceneReader(dataset)
    peak, contrast = cfar_contrast(r, 30, 30, 4, 4)
    assert peak == pytest.approx(20)
    assert contrast == pytest.approx(40)          # nodata excluded from the background


# --- AIS timing + reachability --------------------------------------------------------
def test_ais_hour_uses_worst_case_offset():
    rng, gap = ais_hour("2024-06-03T14:21:29Z")
    assert rng == "2024-06-03T14:00:00.000Z,2024-06-03T15:00:00.000Z"
    assert gap == pytest.approx((60 - 21.4833) * 60, abs=1)
    _, gap = ais_hour("2024-06-03T14:50:00Z")
    assert gap == pytest.approx(50 * 60)


def test_match_is_motion_aware():
    raw = {"ident": [{"flag": "MHL", "speed": 10.0, "shipName": "FAST"},
                     {"flag": "CAN", "speed": 0.0, "shipName": "STILL"}],
           "positions": [{"lat": 49.0, "lon": -123.0, "flag": "MHL"},
                         {"lat": 49.2, "lon": -123.0, "flag": "CAN"}]}
    ais = build_ais(raw)
    # 5 km from the fast fix: reachable at 10 kn over 30 min (~9.3 km + tol), naive NN would fail
    det = {"lon": -123.0, "lat": 49.045, "conf": 0.5}
    far = {"lon": -123.0, "lat": 49.6, "conf": 0.5}
    near_still = {"lon": -123.0, "lat": 49.205, "conf": 0.5}
    res = match([det, far, near_still], ais, gap_s=1800)
    assert res[0]["match"]["names"] == ["FAST"]
    assert res[1]["match"] is None                # dark
    assert res[2]["match"]["names"] == ["STILL"]  # within tolerance only


def _ais(lat, lon, speed, name):
    return {"lat": lat, "lon": lon, "flag": name, "speed_kn": speed, "names": [name]}


def test_match_does_not_invent_dark_vessels():
    # A reaches FAST (0.17 km) and STILL (0.95 km); B reaches only FAST. Greedy takes A-FAST
    # first and strands B as 'dark'; a maximum matching explains both (A-STILL, B-FAST).
    ais = [_ais(0.0, 0.0, 10.0, "FAST"), _ais(0.0, 0.010, 0.0, "STILL")]
    dets = [{"lon": 0.0015, "lat": 0.0, "conf": 0.9}, {"lon": -0.05, "lat": 0.0, "conf": 0.9}]
    res = match(dets, ais, gap_s=1800)
    assert [r["match"]["names"] for r in res] == [["STILL"], ["FAST"]]


def test_match_is_one_to_one_and_surplus_is_dark():
    # three targets all within reach of the same two AIS positions: exactly one is dark,
    # and it is the one whose removal leaves the smallest total distance
    ais = [_ais(0.0, 0.0, 10.0, "P"), _ais(0.0, 0.02, 10.0, "Q")]
    dets = [{"lon": 0.001, "lat": 0.0, "conf": 0.5}, {"lon": 0.021, "lat": 0.0, "conf": 0.5},
            {"lon": 0.010, "lat": 0.0, "conf": 0.5}]
    res = match(dets, ais, gap_s=1800)
    names = [r["match"]["names"][0] for r in res if r["match"]]
    assert sorted(names) == ["P", "Q"]                          # each AIS used once
    assert [r["match"] is None for r in res] == [False, False, True]
    assert res[2]["n_reachable_ais"] == 2                       # dark despite being in reach


# --- land mask ------------------------------------------------------------------------
def test_drop_land(tmp_path, monkeypatch):
    import geopandas as gpd
    from shapely.geometry import box
    monkeypatch.setattr(landmask, "coast_path", lambda n: tmp_path / f"{n}.parquet")
    landmask._land_tree.cache_clear()
    gpd.GeoDataFrame(geometry=[box(-123.30, 49.0, -123.0, 49.4)], crs=4326).to_parquet(
        tmp_path / "vancouver.parquet")
    aoi = get_aoi("vancouver")
    dets = [{"lon": -123.35, "lat": 49.2}, {"lon": -123.25, "lat": 49.2},
            {"lon": -123.3002, "lat": 49.2}]      # sea, land, ~15 m offshore
    kept, n, ok = landmask.drop_land(dets, aoi, buffer_m=0)
    assert ok and n == 1 and len(kept) == 2
    landmask._land_tree.cache_clear()
    kept, n, ok = landmask.drop_land(dets, aoi, buffer_m=30)
    assert n == 2 and kept == [dets[0]]
    landmask._land_tree.cache_clear()


def test_drop_land_reports_missing_mask(tmp_path, monkeypatch):
    monkeypatch.setattr(landmask, "coast_path", lambda n: tmp_path / f"{n}.parquet")
    landmask._land_tree.cache_clear()
    kept, n, ok = landmask.drop_land([{"lon": 0, "lat": 0}], get_aoi("halifax"))
    assert not ok and n == 0 and len(kept) == 1
    landmask._land_tree.cache_clear()


# --- AOIs -----------------------------------------------------------------------------
def test_aoi_utm_zones():
    assert utm_epsg(AOIS["vancouver"]["bbox"]) == 32610
    assert utm_epsg(AOIS["halifax"]["bbox"]) == 32620


@pytest.mark.parametrize("name", list(AOIS))
def test_aoi_fits_ee_download_cap(name):
    w, s, e, n = AOIS[name]["bbox"]
    km_x = (e - w) * 111.32 * np.cos(np.radians((s + n) / 2))
    km_y = (n - s) * 110.57
    assert km_x * km_y * 1e4 * 8 < 50 * 2 ** 20  # px * 8 bytes (2 x float32) under 50 MB
