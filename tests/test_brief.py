"""Unit tests for enrichment, retrieval and assessment validation (no network, no LLM)."""
import json
from datetime import datetime, timezone

import geopandas as gpd
import pytest
from shapely.geometry import LineString, box

import aois
import brief
import enrich
import kb
import landmask


# --- fixtures -------------------------------------------------------------------------
FLAGS_NONE = {"near_land": False, "sea_ice": False, "ambiguity_source": False, "weak_return": False}


def _summary(dark_ctx=None, ais=None, sensor="Sentinel-1A IW GRD, VV+VH, 10 m", light="daylight"):
    """A minimal enriched summary: one matched target, optionally one dark target."""
    matches = [{"lat": 49.20, "lon": -123.20, "detector_conf": 0.8, "length_m": None, "contrast_db": 20.0,
                "matched_vessel": ["TEST VESSEL ONE"], "gap_km": 0.5, "reach_km": 5.0,
                "basis": "0.5 km from the CAN AIS position; likely TEST VESSEL ONE",
                "context": {"zone": "internal waters", "zone_key": "internal_waters", "flags": FLAGS_NONE}}]
    if dark_ctx is not None:
        matches.append({"lat": 49.25, "lon": -123.30, "detector_conf": 0.7, "length_m": None,
                        "contrast_db": 18.0, "matched_vessel": None, "gap_km": None, "reach_km": None,
                        "basis": "no broadcasting AIS vessel within reachable distance",
                        "context": {"repeat": {"prior_passes": 0, "seen": 0, "seen_dark": 0},
                                    "km_to_land": 150, "flags": dict(FLAGS_NONE), **dark_ctx}})
    return {"scene_id": "S1A_TEST", "acquired_utc": "2024-06-03T14:21:29Z", "sensor": sensor,
            "aoi": "Test", "aoi_id": "vancouver", "coast": "Test coast", "aoi_coverage": 1.0,
            "n_detections": len(matches), "n_land_dropped": 0,
            "n_dark": sum(m["matched_vessel"] is None for m in matches),
            "ais_present": ais if ais is not None else
            [{"name": "TEST VESSEL ONE", "flag": "CAN", "type": "SQUID_JIGGER", "speed_kn": 3.0}],
            "matches": matches, "assessment": "counts", "caveats": "caveats",
            "context": {"zones_available": True, "sun_elevation_deg": 40.0, "light": light,
                        "sea_ice_possible": False, "sea_ice_basis": "test",
                        "history_days": 30, "repeat_radius_m": 200, "prior_passes": [], "sources": []}}


EEZ_CTX = {"zone": "exclusive economic zone (24-200 NM)", "zone_key": "eez", "state": "Canada",
           "zone_name": "Canadian Exclusive Economic Zone", "disputed": False, "km_to_eez_limit": 150,
           "other_state_boundary": None}


def _good():
    return {"significance": "The unmatched target is in the EEZ and far offshore. Its nature is open.",
            "confidence": "moderate", "confidence_reason": "A strong return with no AIS counterpart.",
            "background_used": ["K1.1"], "alternatives": ["fixed_structure"], "follow_up": ["repeat_pass"]}


def _dark_ctx(s):
    return s["matches"][-1]["context"]


# --- light ----------------------------------------------------------------------------
def test_solar_elevation_noon_and_midnight():
    noon = datetime(2024, 3, 20, 12, 7, tzinfo=timezone.utc)          # equinox, solar noon at lon 0
    assert enrich.solar_elevation(noon, 0, 0) == pytest.approx(90, abs=1.5)
    midnight = datetime(2024, 6, 21, 0, 0, tzinfo=timezone.utc)
    assert enrich.solar_elevation(midnight, 50, 0) == pytest.approx(-16.5, abs=1.0)


@pytest.mark.parametrize("elev,label", [(30, "daylight"), (2, "low sun (sunrise/sunset)"),
                                        (-3, "civil twilight"), (-9, "nautical twilight"), (-20, "night")])
def test_light_label(elev, label):
    assert enrich.light_label(elev) == label


# --- zones ----------------------------------------------------------------------------
@pytest.fixture
def zones(tmp_path, monkeypatch):
    """Synthetic zones near the vancouver AOI: EEZ box, inner 12 NM box, own 200 NM line on
    the west edge, and a treaty line with another state to the south."""
    d = tmp_path / "vancouver"
    d.mkdir()

    def save(name, rows, geoms):
        gpd.GeoDataFrame(rows, geometry=geoms, crs=4326).to_parquet(d / f"{name}.parquet")

    save("eez", [{"geoname": "Test EEZ", "pol_type": "200NM", "sovereign1": "Canada", "iso_sov1": "CAN",
                  "sovereign2": None, "iso_sov2": None}], [box(-128, 47, -122, 51)])
    save("eez_12nm", [{"geoname": "Test 12 NM", "pol_type": "12NM", "sovereign1": "Canada",
                       "iso_sov1": "CAN"}], [box(-123.5, 49.0, -123.0, 49.5)])
    save("eez_boundaries",
         [{"line_type": "200 NM", "line_name": "Canada 200 NM", "sovereign1": "Canada", "sovereign2": None},
          {"line_type": "Treaty", "line_name": "Canada - United States", "sovereign1": "Canada",
           "sovereign2": "United States"}],
         [LineString([(-128, 47), (-128, 51)]), LineString([(-126, 48.5), (-122, 48.5)])])
    (d / "source.json").write_text(json.dumps({"bbox": [-134, 44, -112, 54]}))   # far edges: trusted
    monkeypatch.setattr(enrich, "EEZ_DIR", tmp_path)
    enrich._layers.cache_clear()
    yield d
    enrich._layers.cache_clear()


def test_zone_innermost_wins_and_distances(zones):
    c = enrich.zone_context(-123.2, 49.2, "vancouver")
    assert c["zone_key"] == "territorial_sea" and c["state"] == "Canada"
    assert c["other_state_boundary"]["type"] == "Treaty"
    assert c["other_state_boundary"]["km"] == pytest.approx(78, abs=2)       # 0.7 deg of latitude
    assert c["km_to_eez_limit"] == pytest.approx(350, abs=5)                 # 4.8 deg lon at 49.2 N
    assert enrich.zone_context(-125.0, 50.0, "vancouver")["zone_key"] == "eez"
    assert enrich.zone_context(-129.0, 50.0, "vancouver")["zone_key"] == "high_seas"


def test_distance_beyond_clip_extent_is_not_reported(zones):
    (zones / "source.json").write_text(json.dumps({"bbox": [-126, 47.5, -121, 50.5]}))
    enrich._layers.cache_clear()
    # the 200 NM line lies outside this extent: a clipped line cannot give a trustworthy distance
    assert enrich.zone_context(-123.2, 49.2, "vancouver")["km_to_eez_limit"] is None


def test_overlapping_claim_names_no_single_state(zones):
    gpd.GeoDataFrame([{"geoname": "Overlapping claim A / B", "pol_type": "Overlapping claim",
                       "sovereign1": "A", "iso_sov1": "AAA", "sovereign2": "B", "iso_sov2": "BBB"}],
                     geometry=[box(-128, 47, -122, 51)], crs=4326).to_parquet(zones / "eez.parquet")
    enrich._layers.cache_clear()
    c = enrich.zone_context(-125.0, 50.0, "vancouver")
    assert c["disputed"] and c["state"] is None and c["claimants"] == ["A", "B"]
    assert "km_to_eez_limit" not in c                     # whose limit? not measured


def test_zones_missing_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(enrich, "EEZ_DIR", tmp_path)
    enrich._layers.cache_clear()
    assert enrich.zone_context(-123.2, 49.2, "vancouver") is None
    enrich._layers.cache_clear()


def test_repeat_counts_same_spot_only():
    m = {"lat": 49.25, "lon": -123.30}
    near = {"lat": 49.2505, "lon": -123.3005, "matched_vessel": None}           # ~70 m away
    far = {"lat": 49.26, "lon": -123.30, "matched_vessel": None}                # ~1.1 km away
    prior = [{"matches": [near]}, {"matches": [far]},
             {"matches": [{**near, "matched_vessel": ["X"]}]}]
    assert enrich.repeat(m, prior) == {"prior_passes": 3, "seen": 2, "seen_dark": 1}


# --- physical plausibility ------------------------------------------------------------
def test_sea_ice_by_aoi_season_and_latitude():
    assert aois.sea_ice_possible(aois.get_aoi("lancaster_sound"), 8)[0]
    assert not aois.sea_ice_possible(aois.get_aoi("argentine_shelf"), 2)[0]      # 45 S in summer
    assert not aois.sea_ice_possible(aois.get_aoi("vancouver"), 1)[0]
    assert aois.sea_ice_possible({"bbox": (0, -70, 1, -69)}, 7)[0]                 # default: poleward


def test_flags_gate_non_vessel_explanations():
    far = {"lat": -45.69, "lon": -63.24, "contrast_db": 23.5}
    bright_neighbour = {"lat": -45.70, "lon": -63.24, "contrast_db": 40.0}       # ~1 km, +16.5 dB
    assert enrich.flags(far, [far], 178, False) == FLAGS_NONE
    f = enrich.flags(far, [far, bright_neighbour], 178, False)
    assert f["ambiguity_source"] and not f["near_land"]
    weak_near = {"lat": 54.3, "lon": -130.5, "contrast_db": 11.7}
    f = enrich.flags(weak_near, [weak_near], 3.6, False)
    assert f["near_land"] and f["weak_return"] and f["ambiguity_source"]          # shore can throw ghosts


def test_km_to_land_uses_exact_then_regional(tmp_path, monkeypatch):
    aoi = aois.get_aoi("vancouver")
    land = gpd.GeoDataFrame(geometry=[box(-123.10, 49.0, -123.0, 49.3)], crs=4326)
    monkeypatch.setattr(landmask, "COAST_DIR", tmp_path)
    monkeypatch.setattr(landmask, "REGION_DIR", tmp_path / "none")
    monkeypatch.setattr(landmask, "LAND_SRC", tmp_path / "missing.shp")
    land.to_parquet(tmp_path / "vancouver.parquet")
    landmask._land_tree.cache_clear()
    landmask.regional_land.cache_clear()
    # 0.1 deg of longitude at 49.2 N is ~7.3 km
    assert landmask.km_to_land(-123.20, 49.2, aoi) == pytest.approx(7.3, abs=0.2)
    landmask._land_tree.cache_clear()
    landmask.regional_land.cache_clear()


# --- knowledge base -------------------------------------------------------------------
def test_kb_notes_parse_with_unique_ids_claims_and_sources():
    notes = kb.load()
    assert len({n["id"] for n in notes}) == len(notes) >= 10
    assert all(n["source"] and n["claims"] and n["tags"] for n in notes)
    ids = [c["id"] for n in notes for c in n["claims"]]
    assert len(ids) == len(set(ids)) and "K15.3" in ids


def test_claims_are_scoped_to_the_scene():
    k15 = next(n for n in kb.load() if n["id"] == "K15")
    inside = {c["id"] for c in kb.scoped(k15, {"zone:eez"})["claims"]}
    assert "K15.3" not in inside and "K15.5" in inside           # no "unregulated high seas" in an EEZ
    assert "K15.3" in {c["id"] for c in kb.scoped(k15, {"zone:high_seas"})["claims"]}
    k2 = next(n for n in kb.load() if n["id"] == "K2")
    assert "ice" not in kb.scoped(k2, {"dark"})["text"].lower()   # ice only where ice is possible
    assert "ice" in kb.scoped(k2, {"dark", "sea_ice"})["text"].lower()


def test_tags_follow_dark_targets_only():
    assert kb.tags_for(_summary()) == set()                 # nothing dark: nothing to retrieve
    s = _summary({**EEZ_CTX, "km_to_eez_limit": 10}, ais=[], light="night",
                 sensor="Sentinel-1A IW GRD, HH+HV, 10 m")
    _dark_ctx(s)["flags"]["sea_ice"] = True
    tags = kb.tags_for(s)
    assert {"dark", "zone:eez", "near_eez_limit", "ais_none", "light:night", "pol:HH",
            "region:vancouver", "sea_ice"} <= tags
    assert "zone:internal_waters" not in tags              # that zone belongs to the matched target


def test_retrieve_selects_by_tag():
    ids = {n["id"] for n in kb.retrieve(_summary(EEZ_CTX))}
    assert {"K1", "K7"} <= ids                             # always-on dark note + EEZ note
    assert "K8" not in ids                                 # high seas note not relevant
    assert "K13" in ids                                    # squid-jigger fleet present -> VIIRS note


# --- menus, tiers and caps ------------------------------------------------------------
def test_alternatives_offered_only_when_plausible():
    s = _summary(EEZ_CTX)
    assert brief.allowed_alternatives(s) == ["ais_not_received", "no_ais_required", "fixed_structure"]
    _dark_ctx(s)["flags"].update(sea_ice=True, near_land=True)
    assert {"sea_ice", "rock_or_islet"} <= set(brief.allowed_alternatives(s))


def test_follow_ups_gated_by_pass():
    day = brief.allowed_actions(_summary(EEZ_CTX))
    assert "optical_imagery" in day and "gfw_sar_crosscheck" in day
    hh_night = brief.allowed_actions(_summary(EEZ_CTX, light="night", sensor="Sentinel-1A IW GRD, HH+HV, 10 m"))
    assert "optical_imagery" not in hh_night and "gfw_sar_crosscheck" not in hh_night


def test_tier_and_confidence_cap():
    s = _summary(EEZ_CTX)
    assert brief.tier(s) == "full" and brief.confidence_cap(s) == ("high", None)
    assert brief.tier(_summary()) == "none"
    no_ais = _summary(EEZ_CTX, ais=[])
    assert brief.tier(no_ais) == "short" and brief.confidence_cap(no_ais)[0] == "moderate"
    rec = _summary(EEZ_CTX)
    _dark_ctx(rec)["repeat"] = {"prior_passes": 3, "seen": 3, "seen_dark": 3}
    assert brief.allowed_levels(rec) == ["low"]            # a recurring target is not a likely vessel
    assert brief.schema(rec, kb.retrieve(rec))["properties"]["confidence"]["enum"] == ["low"]


# --- validation -----------------------------------------------------------------------
@pytest.fixture
def case():
    s = _summary(EEZ_CTX)
    return s, kb.retrieve(s)


def test_valid_assessment_passes(case):
    assert brief.validate(_good(), *case) == []


@pytest.mark.parametrize("field,value,needle", [
    ("significance", "The unmatched target in the EEZ matters [K1]. It is open.", "citations"),
    ("significance", "The unmatched target in the EEZ is at 49.25 N. It is open.", "number"),
    ("significance", "The target in the EEZ is likely TEST VESSEL ONE. It is open.", "names the vessel"),
    ("significance", "The unmatched target is a lead. It is open.", "EEZ"),
    ("significance", "The dark vessel is in the EEZ. It is open.", "dark vessel"),
    ("significance", "The unmatched target in the EEZ raises legitimacy concerns. It is open.", "wrongdoing"),
    ("significance", "In the EEZ.", "sentences"),
    ("confidence", "certain", "confidence"),
    ("background_used", ["K99.1"], "not offered"),
    ("alternatives", ["sea_ice"], "not offered"),
    ("follow_up", ["repeat_pass", "repeat_pass"], "repeats"),
])
def test_validator_rejects(case, field, value, needle):
    errs = brief.validate({**_good(), field: value}, *case)
    assert any(needle in e for e in errs), errs


def test_validator_catches_unlisted_background(case):
    borrowed = ("The unmatched target is in the EEZ. Coastal states have sovereign rights over "
                "living resources there.")                          # K7.1 wording
    errs = brief.validate({**_good(), "significance": borrowed}, *case)
    assert any("K7.1" in e for e in errs), errs
    assert brief.validate({**_good(), "significance": borrowed, "background_used": ["K7.1"]}, *case) == []


def test_validator_allows_zone_widths(case):
    a = {**_good(), "significance": "Inside the EEZ, between 24 and 200 nautical miles, seen by "
                                    "Sentinel-1. It is beyond the 12 NM territorial sea."}
    assert brief.validate(a, *case) == []


def test_overlapping_claim_must_be_named_without_taking_sides():
    s = _summary({**EEZ_CTX, "state": None, "disputed": True, "claimants": ["United Kingdom", "Argentina"],
                  "zone_name": "Overlapping claim Falkland / Malvinas Islands: United Kingdom / Argentina"})
    notes = kb.retrieve(s)
    sided = {**_good(), "significance": "The unmatched target is in Argentina's exclusive economic zone, "
                                        "near the overlapping claim. It is open."}
    errs = brief.validate(sided, s, notes)
    assert any("not near" in e for e in errs) and any("assigns" in e for e in errs)
    ok = {**_good(), "significance": "The unmatched target is in an exclusive economic zone inside the "
                                     "Falkland / Malvinas overlapping claim area. It is open."}
    assert brief.validate(ok, s, notes) == []


# --- assess loop and rendering (LLM stubbed) ------------------------------------------
def test_nothing_dark_needs_no_llm(monkeypatch):
    monkeypatch.setattr(brief, "_generate", lambda *a, **k: pytest.fail("LLM called"))
    res = brief.assess(_summary())
    assert res["status"] == "not_needed"
    assert brief.NOTHING_ANOMALOUS in " ".join(brief.render_assessment(res, "m").split())


def test_retry_with_feedback_then_accept(monkeypatch):
    replies = iter([json.dumps({**_good(), "significance": "In the EEZ at 49.25 N. Open."}), json.dumps(_good())])
    prompts = []
    monkeypatch.setattr(brief, "_generate", lambda p, *a: prompts.append(p) or next(replies))
    text, res = brief.generate_brief(_summary(EEZ_CTX))
    assert res["status"] == "ok" and res["attempts"] == 2
    assert "number" in res["rejections"][0][0] and "rejected because" in prompts[1]
    assert "CONTEXT (computed)" in text
    json.dumps(res)                                       # saved in scene_summary.json


def test_citations_are_attached_by_code(monkeypatch):
    monkeypatch.setattr(brief, "_generate", lambda *a: json.dumps(_good()))
    text, res = brief.generate_brief(_summary(EEZ_CTX))
    k11 = kb.claim("K1.1", res["notes"])[1]["text"]
    assert f"{k11} [K1]" in " ".join(text.split())        # selected claim quoted verbatim, cited
    assert "A fixed structure (platform, buoy, aquaculture gear): a repeat pass" in text
    assert "[K2, K3]" in text and "[K3]" in text           # menu items carry their own notes
    sources = text[text.index("SOURCES"):]
    assert "[K1]" in sources and "[K2]" in sources and "[K7]" not in sources   # only what is shown


def test_persistent_failure_falls_back_to_facts(monkeypatch):
    monkeypatch.setattr(brief, "_generate", lambda *a: "not json")
    text, res = brief.generate_brief(_summary(EEZ_CTX))
    assert res["status"] == "rejected" and len(res["rejections"]) == 3
    assert "Not generated" in text and "DARK VESSELS" in text
