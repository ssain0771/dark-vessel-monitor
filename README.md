# Dark Vessel GeoAI Monitor

**Finding ships that don't want to be found: an open, reproducible rebuild of an operational maritime-surveillance capability, detecting dark vessels from Sentinel-1 radar and AIS on a single machine, across Canada's three coasts and a known illegal-fishing hotspot.**

A "dark vessel" is a ship that shows up on satellite radar but is not broadcasting AIS (its Automatic Identification System transponder is off or absent). Finding them is the core of maritime domain awareness and illegal-fishing enforcement. This project rebuilds that capability end to end from open data: it detects vessels in Sentinel-1 radar imagery, correlates each detection against AIS, flags the ones with no AIS counterpart, and writes a short analyst brief, all on a single machine, with nothing leaving it.

That makes it a demonstrator rather than a system: an open rebuild of a capability that operationally runs on classified and commercial platforms, built to prove the core on data anyone can get and to be exact about where an open version has to stop short of the real thing. The Canadian defence framing is the motivation (why this matters, who does it for real); the open, reproducible build is the method (how it is done, and how a reviewer can check every claim); and the distance between the two is treated as the interesting part, not hidden.

![Validated dark vessel in the Patagonian squid fleet](figures/argentine_dark_vessel.png)

## Headline result

Over the Patagonian shelf (a documented illegal-fishing hotspot) on 8 Feb 2024, the pipeline found 9 radar targets among 8 vessels broadcasting AIS. Because a one-to-one assignment cannot pair every target with a reachable AIS position, at least one target is provably non-broadcasting: a dark vessel. The flagged target sits at 45.69S, 63.24W with a +23.5 dB radar contrast (a solid metal-hull signature).

Independently, Global Fishing Watch's own SAR product flags an unmatched detection at the same location on the same date, to within about 15 m. A from-scratch pipeline, built on free data, reaches the same conclusion as the authoritative system.

## What makes it different

What sets this apart is not the detector but how it is built. It stands on standard primitives (a YOLO detector, Sentinel-1, GFW's AIS) and does not try to out-detect the operational systems (Global Fishing Watch, Canada's Polar Epsilon); the distinctive part is the approach:

- **Open and reproducible.** Every input is free and open (Sentinel-1 via Earth Engine, GFW's non-commercial API, OpenStreetMap). A reviewer can clone the repo and regenerate every result and figure.
- **On-device and private.** Detection and the LLM brief both run locally (YOLO + Ollama). Vessel positions never leave the machine, the correct stance for a surveillance tool, and one the cloud systems do not offer.
- **Uncertainty-honest.** Matching is physics-aware (a moving ship is displaced from its last AIS fix) and the dark-vessel count is a provable minimum (via a maximum one-to-one assignment, Hall's theorem), not a guess. The figures surface the system's own doubt: which specific target is dark is shown as a best fit, and every flag is framed as a lead to investigate, rather than a confirmed dark vessel.

## How it works

```
Sentinel-1 GRD (Earth Engine)
  -> calibrate to sigma0 dB, build 3-channel [VV, VH, VV-VH] input
  -> tile + YOLOv8s detector -> CFAR contrast filter -> dedup -> geolocate (WGS84)
  -> land / static-clutter mask (OSM coastline)
  -> motion-aware one-to-one AIS match (GFW presence)
  -> context: maritime zone + distance to limits (Marine Regions), repeat detections, day/night
  -> deterministic facts + tag-retrieved sourced notes -> local LLM (Ollama), JSON schema
  -> code validates (citations, no copied numbers, no names) -> analyst brief
```

**Detection.** A YOLOv8s model trained on the [xView3-SAR](https://iuu.xview.us/) benchmark runs over the full scene in tiles. Inputs are a 3-channel false-colour composite: co-pol (VV or HH), cross-pol (VH or HV), and their dB ratio, matching the radiometric calibration used in training. The cross-pol channel and the ratio both lift hard targets like metal hulls above the sea background, which is what the detector keys on. That composite matches the VV+VH scenes the model was trained on; HH+HV scenes are run through the same channel layout as a stand-in, an honest weak point (see Limitations and Future work). A CFAR-style contrast check (peak vs. surrounding sea clutter) rejects sidelobes and speckle. Trained on 4,083 image chips (1,672 vessel instances) from the xView3-SAR scenes and evaluated on a held-out validation split of 732 chips (498 instances), the deployed weights reach 0.78 mAP@50. Full metrics and the precision-recall curve:

![Detector precision-recall curve, xView3 validation split](figures/detector/pr_curve.png)

| Metric (xView3 validation split, deployed weights) | Value |
|---|---|
| Precision | 0.74 |
| Recall | 0.77 |
| F1 | 0.75 |
| mAP@50 | 0.78 |
| mAP@50-95 | 0.35 |

Two caveats worth stating. The xView3 labels are incomplete, so a correct detection of an unlabelled vessel is scored as a false positive; the reported precision is therefore a conservative floor, not the true value. And the modest mAP@50-95 reflects loose box localization, which is expected for small targets at Sentinel-1's 10 m sampling.

Training was stable: the validation metrics level off well before the final epoch, so the deployed weights are taken from the best epoch rather than the last, with no sign of overfitting.

![Detector training and validation curves](figures/detector/training_curves.png)

F1 peaks at 0.75 at a confidence of 0.37, which is the detector's operating point.

![Detector F1 against confidence](figures/detector/f1_curve.png)

**Geolocation.** Pixel detections are reprojected from the scene's UTM grid to WGS84 lat/lon.

**Static-clutter mask.** Detections on land or shoreline are dropped using OpenStreetMap coastline polygons, so fixed structures are not mistaken for dark ships.

**Motion-aware AIS matching.** GFW's hourly AIS presence gives roughly 1 km resolution vessel positions. A moving ship is displaced from its last AIS fix by up to speed times time-offset, so each detection is matched to any AIS position within that reachable radius. Crucially, matching is one-to-one (a maximum-cardinality, minimum-distance assignment): when a group of targets has fewer reachable AIS positions than members, at least one is provably dark, independent of which specific one it is.

**Context.** Each target is placed in its maritime zone (internal waters, territorial sea, contiguous zone, EEZ or high seas) with the coastal state, its distance to the EEZ's 200 NM outer limit, to the nearest boundary with another state (Marine Regions) and to the nearest coast. The context also records whether it was seen at the same spot on earlier saved passes and whether the pass was in daylight. Code also sets flags for which non-vessel explanations are physically plausible: sea ice only where and when ice occurs, rocks only near land, an azimuth ghost only when a much brighter source is close enough, clutter only for weak returns. All of it is computed in code and phrased as jurisdiction, not intent.

**Analyst brief.** Every factual line (detections, correlations, dark vessels, context, caveats) is rendered deterministically in code so no number or caveat can be garbled. A local LLM (default `qwen2.5:14b`) writes only two things in its own words, the significance and the reason for its confidence. Everything else it *chooses* by id, through a JSON schema (Ollama `format`):
- a confidence level, capped by code from the evidence (a target that recurs on earlier passes cannot be rated above low);
- alternative explanations and follow-ups, from menus built for that pass, which code renders with a fixed check and citation for each;
- background claims from a small curated knowledge base (`kb/`), which is scoped claim by claim to the scene and quoted verbatim with its `[K#]`.

So the model never writes a citation: every citation in a brief is attached by code to the exact text it supports. Code rejects answers that:
- retype a number or name a vessel;
- call the target a "dark vessel" or insinuate wrongdoing;
- omit the zone, or assign an overlapping-claim area to one claimant;
- reuse a knowledge-base claim's wording without listing it.

It retries up to twice with specific feedback, and otherwise ships the brief facts-only. Depth scales with the evidence: full when a target is proven dark against a broadcasting fleet, short when it is unexplained only because no AIS was received or the return is weak, and one fixed line (no LLM) when everything is matched.

**Evaluating the brief.** `scripts/eval_brief.py` runs the assessment over the saved passes plus controlled variants (high seas, near an EEZ limit, an overlapping claim, a target that recurred on earlier passes) and scores each with scripted checks. Current result: `qwen2.5:14b` 9/9 and `llama3.1` 8/9, with the failure caught by validation. Scripts cannot judge whether the model's own sentences stay within the facts and the claims it selected, so the eval also writes an audit worksheet for checking that by hand. The last hand audit found 17 of 21 sentences supported, 2 awkward, and 2 slips: an invented "non-commercial", and a paraphrased claim that was not listed.

## Across three coasts (and one hotspot)

Five areas of interest, chosen to stress different regimes:

| AOI | What it shows |
|---|---|
| **Patagonian shelf (Argentina)** | The headline: a validated dark vessel in a dense squid-jigger fleet. |
| **Vancouver / Strait of Georgia** | Motion-aware matching: a tanker caught 6 km up-track from its AIS fix, correctly matched by its 8.8 kn speed. |
| **Halifax approaches** | The limit of coarse AIS: in an all-Canadian-flagged harbour, detections match the fleet but cannot be pinned to one named vessel. |
| **Prince Rupert / Chatham Sound** | The false-alarm floor: weak (under 15 dB) single-pass returns that do not persist across same-orbit passes and are not corroborated by GFW, investigated and dismissed. |
| **Lancaster Sound (Arctic)** | An honest failure mode: over HH+HV sea ice (a polarization the detector was never trained on), an ice ridge is flagged as a candidate, surfaced with its caveats rather than silently reported. |

The contrast between the quiet, fully-accounted-for Canadian coasts and the Patagonian hotspot is what the project is built to show.

## Honest limitations

These are deliberately surfaced, and they mirror the limitations the operational systems document too:

- **AIS is coarse.** GFW's public presence is hourly and roughly 1 km gridded, so matches are reachability-based, not pinpoint, and dark-vessel identity within a dense fleet is a best fit, not a certainty (the count is provable; the which is not).
- **Detector recall floor.** Small, low-radar-cross-section craft (wooden or fibreglass fishing boats, moored vessels against bright docks) fall below the detection threshold, visible in Prince Rupert.
- **Arctic domain gap.** Over sea ice Sentinel-1 switches to HH+HV polarization, which the detector never saw in training, so it is run through the VV+VH channel layout as a stand-in; HH and VV scatter differently off water and ice, ice ridges mimic vessels, and the Lancaster false positive is the result. The Arctic is a documented demonstration, not a validated capability.
- **AIS is not ground truth.** A flag can also be an AIS reception gap, a Class-B transponder, or a non-vessel bright target. Flags are leads to investigate.

## Future work

- A persistent-infrastructure mask built from many passes (today the brief reports repeat detections across saved passes, but nothing is masked), and a Canadian Ice Service pre-filter to make the Arctic trustworthy.
- A detector trained across both Sentinel-1 dual-polarization regimes. Sentinel-1 acquires either VV+VH (most of the world) or HH+HV (the poles and sea-ice zones, including the Canadian Arctic), never both at once, so there is no single VV+VH+HH scene to feed it; today the HH+HV case is handled by the stand-in composite above. Training or fine-tuning on labelled HH+HV polar data, with the model told which polarization pair it is seeing, would replace that workaround with a real capability, and would do so exactly where dark-vessel monitoring matters most: the Arctic, where Sentinel-1 is already in HH+HV and where the Northwest Passage and NORDREG reporting raise the stakes.
- The operational path runs on RADARSAT / RCM rather than Sentinel-1: the detector retrains on polarimetric input (RCM compact-pol, or RADARSAT-2 quad-pol, which records HH, HV, VH and VV and the relative phase between them, separating a metal hull's double-bounce return from ice and sea clutter in a way dual-pol cannot). This is the sensor Canada's Polar Epsilon already uses; what the open demonstrator cannot supply is labelled vessel data in these modes, since xView3 is Sentinel-1 dual-pol and the equivalent for RADARSAT would be held in-house.
- More context layers: nearest port (World Port Index), depth (GEBCO), and protected areas (WDPA); a larger knowledge base (NORDREG, DFO IUU reports).
- An interactive map viewer and scheduled runs.

## Operational context

The capability this project demonstrates is operated for real by Canada's Polar Epsilon (Department of National Defence: RADARSAT / RCM SAR + AIS ship detection feeding the Marine Security Operations Centres), Fisheries and Oceans Canada's Dark Vessel Detection program, and Global Fishing Watch. Those systems run on classified or commercial data and cannot be reproduced from the outside; this project rebuilds the core idea in the open instead, and treats the gap between the two as the point. What an operational Canadian version adds is less a better algorithm than better inputs: RADARSAT / RCM polarimetry in place of Sentinel-1's dual-pol, and labelled training data in those modes that is held in-house (see Future work). Knowing precisely what that step-up requires, and what it does not, is itself the deliverable. The timing is live, as Canada's commercial SAR constellation CHORUS (MDA Space, successor to the RADARSAT lineage) comes online.

## Reproducing the results

Setup (one-time, manual):

1. Python env: `pip install -r requirements.txt`.
2. An [Earth Engine](https://earthengine.google.com/) account, then `earthengine authenticate` (set `EE_PROJECT`).
3. A free [Global Fishing Watch API token](https://globalfishingwatch.org/our-apis/) in `GFW_API_TOKEN` (non-commercial; never commit it).
4. [Ollama](https://ollama.com/) with a local model: `ollama pull qwen2.5:14b` (or set `BRIEF_MODEL`).
5. Coastline: download OSM [land-polygons-split-4326](https://osmdata.openstreetmap.de/data/land-polygons.html), then `python scripts/prep_coastline.py <path>/land_polygons.shp`.
6. Maritime zones: `python scripts/prep_eez.py` (fetches Marine Regions layers around each AOI to `data/eez/`).
7. The trained detector weights at `models/vessel_yolov8s_v1.pt` (see Releases).

Run the canonical scenes:

```bash
python scripts/main.py argentine_shelf  --date 2024-02-08 --save-scene
python scripts/main.py vancouver        --date 2024-06-03 --save-scene
python scripts/main.py halifax          --date 2024-06-03 --save-scene
python scripts/main.py prince_rupert    --date 2026-11-21 --save-scene
python scripts/main.py lancaster_sound  --date 2024-08-21 --save-scene
```

Outputs land in `data/runs/<aoi>/<scene_id>/` (detections, summary, brief). Generate a figure for any run with `python scripts/visual.py data/runs/<aoi>/<scene_id>`. Refresh the context and brief of saved runs with `python scripts/enrich.py --all` and `python scripts/brief.py data/runs/<aoi>/<scene_id> --save`; evaluate the brief with `python scripts/eval_brief.py [--model ...]`. Running `main.py` with no date processes the most recent AIS-safe pass for each AOI.

## Licences and attribution

- **Source code:** MIT (see `LICENSE`).
- **Trained model and all figures/outputs:** CC BY-NC-SA 4.0, derived from xView3-SAR (Paolo et al., NeurIPS 2022); non-commercial use only.
- **Sentinel-1 imagery:** Contains modified Copernicus Sentinel data (ESA), used under the Copernicus open licence.
- **AIS:** Powered by Global Fishing Watch (CC BY-NC 4.0).
- **Coastline:** (c) OpenStreetMap contributors (ODbL).
- **Maritime zones:** Marine Regions, Flanders Marine Institute (CC BY 4.0).
- **Knowledge base (`kb/`):** original summaries; each note names its sources (UNCLOS, IMO SOLAS, cited papers).

This is a non-commercial research and portfolio project, and a demonstrator rather than an operational system; flagged detections are leads for investigation, not confirmed findings.
