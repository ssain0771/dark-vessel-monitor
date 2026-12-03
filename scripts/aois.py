"""
Areas of interest for the three-coast monitor.

Each AOI is a small lon/lat box (west, south, east, north). Keep boxes under ~20 x 20 km:
Earth Engine's getDownloadURL caps a download at 50 MB. fetch_scene casts to float32, so a
2-band clip at 10 m is 8 bytes/pixel and ~25 x 25 km (~6.25 M px) is the hard ceiling.

The Vancouver box is the validated original. The others are starter boxes, so check them
on a map before trusting a run.
"""
import math

AOIS = {
    # --- Pacific -------------------------------------------------------------------
    "vancouver": {
        "label": "English Bay / Strait of Georgia approaches, Vancouver",
        "coast": "Pacific",
        "bbox": (-123.40, 49.11, -123.22, 49.28),
    },
    "prince_rupert": {
        "label": "Chatham Sound approaches, Prince Rupert",
        "coast": "Pacific",
        "bbox": (-130.58, 54.26, -130.42, 54.40),
    },
    # --- Atlantic ------------------------------------------------------------------
    "halifax": {
        "label": "Halifax Harbour outer approaches",
        "coast": "Atlantic",
        "bbox": (-63.62, 44.40, -63.42, 44.58),
    },
    # --- Arctic --------------------------------------------------------------------
    # Ice-free shipping season is roughly Aug-Oct. Outside it the scene is mostly sea ice
    # and the detector is not validated there (see the ice-chart TODO in the roadmap).
    "lancaster_sound": {
        "label": "Lancaster Sound, eastern Northwest Passage entrance",
        "coast": "Arctic",
        "bbox": (-82.40, 74.05, -81.80, 74.25),
    },
    # --- Hotspot (non-Canada, for comparison / dark-vessel hunt) -------------------
    "argentine_shelf": {
        "label": "Patagonian shelf (San Jorge), Argentina",
        "coast": "SW Atlantic (dark-fishing hotspot)",
        "bbox": (-63.32, -45.80, -63.08, -45.60),   # on the GFW dark cluster, 2024-02-08
    },
}


def get_aoi(name):
    """AOI dict with derived fields: name, utm_epsg, geojson (FeatureCollection for GFW)."""
    a = dict(AOIS[name])
    a["name"] = name
    a["utm_epsg"] = utm_epsg(a["bbox"])
    a["geojson"] = bbox_geojson(a["bbox"])
    return a


def utm_epsg(bbox):
    """WGS84 UTM EPSG code for the bbox centre (north hemisphere 326xx, south 327xx)."""
    w, s, e, n = bbox
    lon, lat = (w + e) / 2, (s + n) / 2
    zone = int(math.floor((lon + 180) / 6)) + 1
    return (32600 if lat >= 0 else 32700) + zone


def bbox_geojson(bbox):
    w, s, e, n = bbox
    ring = [[w, s], [e, s], [e, n], [w, n], [w, s]]
    return {"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [ring]}}]}
