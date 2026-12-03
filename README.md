# Dark Vessel GeoAI Monitor

**Finding ships that don't want to be found: an open, reproducible, on-device SAR + AIS pipeline for dark-vessel detection, demonstrated across Canada's three coasts and a known illegal-fishing hotspot.**

A "dark vessel" is a ship that shows up on satellite radar but is not broadcasting AIS (its Automatic Identification System transponder is off or absent). Finding them is the core of maritime domain awareness and illegal-fishing enforcement. This project rebuilds that capability end to end from open data: it detects vessels in Sentinel-1 radar imagery, correlates each detection against AIS, flags the ones with no AIS counterpart, and writes a short analyst brief, all on a single machine, with nothing leaving it.

![Validated dark vessel in the Patagonian squid fleet](figures/argentine_dark_vessel.png)

## Headline result

Over the Patagonian shelf (a documented illegal-fishing hotspot) on 8 Feb 2024, the pipeline found 9 radar targets among 8 vessels broadcasting AIS. Because a one-to-one assignment cannot pair every target with a reachable AIS position, at least one target is provably non-broadcasting: a dark vessel. The flagged target sits at 45.69S, 63.24W with a +23.5 dB radar contrast (a solid metal-hull signature).

Independently, Global Fishing Watch's own SAR product flags an unmatched detection at the same location on the same date, to within about 15 m. A from-scratch pipeline, built on free data, reaches the same conclusion as the authoritative system.

## What makes it different

This is not a better detector than the operational systems (Global Fishing Watch, Canada's Polar Epsilon). It stands on standard primitives: a YOLO detector, Sentinel-1, GFW's AIS. What is distinctive is how it is built:

- **Open and reproducible.** Every input is free and open (Sentinel-1 via Earth Engine, GFW's non-commercial API, OpenStreetMap). A reviewer can clone the repo and regenerate every result and figure.
- **On-device and private.** Detection and the LLM brief both run locally (YOLO + Ollama). Vessel positions never leave the machine, the correct stance for a surveillance tool, and one the cloud systems cannot offer.
- **Uncertainty-honest.** Matching is physics-aware (a moving ship is displaced from its last AIS fix) and the dark-vessel count is a provable minimum (via a maximum one-to-one assignment, Hall's theorem), not a guess. The figures surface the system's own doubt: which specific target is dark is shown as a best fit, and every flag is framed as a lead to investigate, rather than a confirmed dark vessel.

## How it works

```
Sentinel-1 GRD (Earth Engine)
  -> calibrate to sigma0 dB, build 3-channel [VV, VH, VV-VH] input
  -> tile + YOLOv8s detector -> CFAR contrast filter -> dedup -> geolocate (WGS84)
  -> land / static-clutter mask (OSM coastline)
  -> motion-aware one-to-one AIS match (GFW presence)
  -> deterministic facts -> local LLM (Ollama) analyst brief
```

**Detection.** A YOLOv8s model trained on the [xView3-SAR](https://iuu.xview.us/) benchmark runs over the full scene in tiles. Inputs are a 3-channel false-colour composite: co-pol (VV or HH), cross-pol (VH or HV), and their dB ratio, matching the radiometric calibration used in training. A CFAR-style contrast check (peak vs. surrounding sea clutter) rejects sidelobes and speckle. On a held-out scene the detector reaches about 0.89 recall against the available labels; the labels are themselves incomplete, so this is a floor, not a ceiling.

**Geolocation.** Pixel detections are reprojected from the scene's UTM grid to WGS84 lat/lon.

**Static-clutter mask.** Detections on land or shoreline are dropped using OpenStreetMap coastline polygons, so fixed structures are not mistaken for dark ships.

**Motion-aware AIS matching.** GFW's hourly AIS presence gives roughly 1 km resolution vessel positions. A moving ship is displaced from its last AIS fix by up to speed times time-offset, so each detection is matched to any AIS position within that reachable radius. Crucially, matching is one-to-one (a maximum-cardinality, minimum-distance assignment): when a group of targets has fewer reachable AIS positions than members, at least one is provably dark, independent of which specific one it is.

**Analyst brief.** Every factual line (detections, correlations, dark vessels, caveats) is rendered deterministically in code so no number or caveat can be garbled. A local LLM writes only the closing analyst assessment, significance and recommended follow-up, reasoning over those facts.

## Across three coasts (and one hotspot)

Six areas of interest, chosen to stress different regimes:

| AOI | What it shows |
|---|---|
| **Patagonian shelf (Argentina)** | The headline: a validated dark vessel in a dense squid-jigger fleet. |
| **Vancouver / Strait of Georgia** | Motion-aware matching: a tanker caught 6 km up-track from its AIS fix, correctly matched by its 8.8 kn speed. |
| **Halifax approaches** | The limit of coarse AIS: in an all-Canadian-flagged harbour, detections match the fleet but cannot be pinned to one named vessel. |
| **Prince Rupert / Chatham Sound** | The false-alarm floor: weak (under 15 dB) single-pass returns that do not persist across same-orbit passes and are not corroborated by GFW, investigated and dismissed. |
| **Lancaster Sound (Arctic)** | An honest failure mode: over HH+HV sea ice (a polarisation the detector was never trained on), an ice ridge is flagged as a candidate, surfaced with its caveats rather than silently reported. |

The contrast between the quiet, fully-accounted-for Canadian coasts and the Patagonian hotspot is the thesis in one comparison.

## Honest limitations

These are deliberately surfaced, and they mirror the limitations the operational systems document too:

- **AIS is coarse.** GFW's public presence is hourly and roughly 1 km gridded, so matches are reachability-based, not pinpoint, and dark-vessel identity within a dense fleet is a best fit, not a certainty (the count is provable; the which is not).
- **Detector recall floor.** Small, low-radar-cross-section craft (wooden or fibreglass fishing boats, moored vessels against bright docks) fall below the detection threshold, visible in Prince Rupert.
- **Arctic domain gap.** Over sea ice the sensor switches to HH+HV, which the detector never saw in training, and ice ridges mimic vessels. The Arctic is a documented demonstration, not a validated capability.
- **AIS is not ground truth.** A flag can also be an AIS reception gap, a Class-B transponder, or a non-vessel bright target. Flags are leads to investigate.

## Future work

- Multi-date persistence (infrastructure mask) and a Canadian Ice Service pre-filter to make the Arctic trustworthy.
- HH+HV validation on labelled polar data.
- A retrieval-augmented brief layer grounded in a maritime knowledge base (NORDREG, DFO IUU reports) for richer, context-aware assessments.
- An interactive map viewer and scheduled runs.

## Operational context

The capability this project demonstrates is operated for real by Canada's Polar Epsilon (Department of National Defence: RADARSAT / RCM SAR + AIS ship detection feeding the Marine Security Operations Centres), Fisheries and Oceans Canada's Dark Vessel Detection program, and Global Fishing Watch. Those systems are classified or commercial and not reproducible. This is an open, on-device analog of the same idea, timely as Canada's commercial SAR constellation CHORUS (MDA Space, successor to the RADARSAT lineage) comes online.

## Reproducing the results

Setup (one-time, manual):

1. Python env: `pip install -r requirements.txt`.
2. An [Earth Engine](https://earthengine.google.com/) account, then `earthengine authenticate` (set `EE_PROJECT`).
3. A free [Global Fishing Watch API token](https://globalfishingwatch.org/our-apis/) in `GFW_API_TOKEN` (non-commercial; never commit it).
4. [Ollama](https://ollama.com/) with a local model: `ollama pull llama3.1`.
5. Coastline: download OSM [land-polygons-split-4326](https://osmdata.openstreetmap.de/data/land-polygons.html), then `python scripts/prep_coastline.py <path>/land_polygons.shp`.
6. The trained detector weights at `models/vessel_yolov8s_v1.pt` (see Releases).

Run the canonical scenes:

```bash
python scripts/main.py argentine_shelf  --date 2024-02-08 --save-scene
python scripts/main.py vancouver        --date 2024-06-03 --save-scene
python scripts/main.py halifax          --date 2024-06-03 --save-scene
python scripts/main.py prince_rupert    --date 2026-11-21 --save-scene
python scripts/main.py lancaster_sound  --date 2024-08-21 --save-scene
```

Outputs land in `data/runs/<aoi>/<scene_id>/` (detections, summary, brief). Generate a figure for any run with `python scripts/visual.py data/runs/<aoi>/<scene_id>`. Running `main.py` with no date processes the most recent AIS-safe pass for each AOI.

## Licenses and attribution

- **Source code:** MIT (see `LICENSE`).
- **Trained model and all figures/outputs:** CC BY-NC-SA 4.0, derived from xView3-SAR (Paolo et al., NeurIPS 2022); non-commercial use only.
- **Sentinel-1 imagery:** Contains modified Copernicus Sentinel data (ESA), used under the Copernicus open licence.
- **AIS:** Powered by Global Fishing Watch (CC BY-NC 4.0).
- **Coastline:** (c) OpenStreetMap contributors (ODbL).

This is a non-commercial research and portfolio project. It is a demonstrator, not an operational system; flagged detections are leads for investigation, not confirmed findings.
