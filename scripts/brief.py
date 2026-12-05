"""
Turn a (enriched) scene_summary into an analyst brief.

Split by design:
  * Facts: every factual section, including the computed CONTEXT (maritime zone, distance to
    limits and land, persistence, light), is rendered here in code, so no number, name or
    caveat can be dropped or garbled. Distances also get fixed qualitative words ("close to
    the outer limit", "far offshore") so the model never has to invent them.
  * Judgment: the LLM writes two things in its own words, the significance and the reason
    for its confidence, and otherwise only chooses: a confidence level (capped by code from
    the evidence), background claims, alternative explanations and follow-ups, all by id
    from menus built for this pass. Output is JSON constrained by a schema (Ollama `format`).
  * Citations are never written by the model. Background claims it selects are quoted
    verbatim with their [K#]; alternatives and follow-ups carry their own fixed check and
    citation. Every citation in the brief is therefore attached by code to the exact text it
    supports. Menus offer only what is physically plausible for the pass (sea ice only where
    and when ice occurs, rocks only near land, ...; see enrich.flags), and the knowledge base
    is scoped claim by claim to the scene (kb.py).
  * Checks: code validates the JSON (no copied numbers, vessel names, citations or "dark
    vessel" in the model's text; zone and any overlapping claim stated; length within the
    tier), retries up to twice with the errors, and otherwise leaves the brief facts-only.
    What code cannot check is whether the model's own sentences go beyond the facts and the
    claims it selected; eval_brief.py writes an audit file for checking that by hand.
Depth scales with the evidence: "full" when a dark target is proven against a broadcasting
fleet, "short" when it is unexplained only because no AIS was received or the return is
weak, and a fixed sentence (no LLM) when nothing is unmatched.

Local by design: vessel positions never leave the machine (Ollama on localhost).
"""
import json
import os
import re
import sys
import textwrap
from pathlib import Path

from kb import claim, render_notes, retrieve
from net import session

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
MODEL = os.environ.get("BRIEF_MODEL", "qwen2.5:14b")
NOTHING_ANOMALOUS = "Nothing anomalous on this pass: every radar detection is explained by a broadcasting AIS vessel."
DATA_SOURCES = ["SAR: Copernicus Sentinel-1 (ESA), via Google Earth Engine",
                "AIS: Global Fishing Watch (4Wings presence API)"]

# Alternative explanations for an unmatched target.
# key: (label, check that separates it, notes that state it, flag that must be set on a dark
# target for it to be offered; None = always plausible)
ALTERNATIVES = {
    "ais_not_received": ("A vessel transmitting AIS that was not received",
                         "a wider AIS window or another AIS source", ["K1", "K12"], None),
    "no_ais_required": ("A small or domestic vessel not required to carry AIS",
                        "optical imagery or a resolved radar length (size)", ["K1"], None),
    "fixed_structure": ("A fixed structure (platform, buoy, aquaculture gear)",
                        "a repeat pass (a structure stays put) and a chart check", ["K2", "K3"], None),
    "rock_or_islet": ("A rock, islet or shoreline feature",
                      "a chart check at the position", ["K2"], "near_land"),
    "sea_ice": ("Sea ice or an iceberg",
                "an ice chart for the date and a repeat pass (ice drifts)", ["K2", "K18"], "sea_ice"),
    "azimuth_ambiguity": ("An azimuth ambiguity (a ghost of a brighter target)",
                          "a much brighter source along the satellite track", ["K2"], "ambiguity_source"),
    "sea_clutter": ("Sea clutter or speckle",
                    "a repeat pass; clutter does not recur at a fixed spot", ["K2"], "weak_return"),
}

# physically dominant where offered: forced into the alternatives rather than left to the model
FORCE_ALTERNATIVES = {"sea_ice"}

# key: (label, what it is, notes that motivate it, note that must be retrieved for it to be
# offered; None = always)
FOLLOW_UPS = {
    "repeat_pass": ("Repeat-pass persistence check",
                    "look for the target on the previous and next Sentinel-1 passes", ["K3"], None),
    "gfw_sar_crosscheck": ("GFW SAR cross-check",
                           "compare with Global Fishing Watch's independent SAR vessel detections",
                           [], None),
    "ais_wider_window": ("Wider AIS window",
                         "query AIS for the hours either side, for a vessel that stopped or "
                         "started transmitting nearby", ["K12", "K1"], None),
    "chart_check": ("Chart and structure check",
                    "check nautical charts and infrastructure layers for a fixed object at the position",
                    ["K2"], None),
    "viirs_night_lights": ("VIIRS night-lights check",
                           "check VIIRS boat detections for a lit vessel nearby on the nearest night overpass",
                           ["K13"], "K13"),                 # night pass or a light-luring fleet
    "optical_imagery": ("Optical imagery",
                        "search for or task contemporaneous optical imagery (e.g. Sentinel-2)",
                        ["K14"], "K14"),                    # daylight pass
}

TIERS = {"full": {"sentences": (2, 3), "alternatives": 3, "follow_up": 3, "background": 3},
         "short": {"sentences": (1, 2), "alternatives": 2, "follow_up": 2, "background": 2}}
LEVELS = ["low", "moderate", "high"]
NEAR_LIMIT_KM = 30        # "close to the outer limit" (matches kb.NEAR_LIMIT_KM)

ASSESSMENT_PROMPT = """You are a maritime domain awareness analyst assessing one satellite pass. FACTS were computed by code and are authoritative. BACKGROUND is a list of numbered claims, the only outside knowledge you may use.

Rules:
- Use only FACTS and BACKGROUND. Do not add vessels, names, flags, fleets, regulations, behaviour or intent from memory.
- If your judgment relies on a BACKGROUND claim, put its id in background_used; it is quoted to the reader with its source. Do not write citations or claim ids in your sentences.
- Write no digits: no coordinates, distances, dB values, counts or dates. Use the descriptive words the FACTS give for distances. The zone names "12 NM", "24 NM", "200 NM" and the satellite names "Sentinel-1" and "Sentinel-2" are the only exceptions.
- Do not name any vessel, and never attribute an unmatched target to a vessel.
- Call it "the unmatched target", never a "dark vessel": it is a real radar return whose nature is the open question.
- A maritime zone describes jurisdiction, not intent. For an overlapping claim, say the target is inside it as labelled and take no position.
- Do not imply wrongdoing or suspicion (no "legitimacy", "compliance", "raises questions"). Say what the facts make likely, what they cannot show, and what would change the judgment.
- Weigh what the AIS vessels present this hour (their flags and types, not names) suggest the unmatched target could be, and whether persistence was tested.
- Counts in GAPS AND CAVEATS are established; do not hedge or repeat them.

Return JSON with:
- significance: {sentences} sentences on what this pass means, stating the unmatched target's maritime zone.
- confidence: how likely the unmatched target(s) are a vessel not broadcasting AIS, one of: {levels}.{cap}
- confidence_reason: one sentence naming the facts that set that confidence.
- background_used: up to {n_bg} BACKGROUND claim ids your judgment relies on (may be empty).
- alternatives: one to {n_alt} ids from ALLOWED ALTERNATIVES, most consistent with the facts first.
- follow_up: one to {n_fu} ids from ALLOWED FOLLOW-UP, most useful first.

ALLOWED ALTERNATIVES (only these are physically plausible for this pass):
{alternatives}

ALLOWED FOLLOW-UP:
{actions}

BACKGROUND:
{notes}

FACTS:
{facts}
"""


def _pos(m):
    return f"{m['lat']:.5f}, {m['lon']:.5f}"


def _dark(s):
    return [m for m in s["matches"] if not m["matched_vessel"]]


def offshore_words(km):
    if km is None:
        return "no mapped coast in the regional land layer"
    word = ("close to shore" if km <= 5 else "near shore" if km <= 25
            else "offshore" if km <= 100 else "far offshore")
    return f"{word}, {km} km from the nearest mapped coast"


def _context_line(m, ctx):
    c = m.get("context") or {}
    parts = []
    if c.get("zone_key"):
        where = c["zone"] + (f" of {c['state']}" if c.get("state") else "")
        if c.get("disputed"):
            where += (f"; inside the Marine Regions overlapping-claim area \"{c['zone_name']}\" "
                      f"(claimants: {', '.join(c.get('claimants', []))})")
        elif c.get("zone_name"):
            where += f" ({c['zone_name']})"
        parts.append(where)
        km = c.get("km_to_eez_limit")
        if km is not None:
            parts.append(f"{'close to' if km <= NEAR_LIMIT_KM else 'well inside'} the 200 NM outer "
                         f"limit ({km} km inside it)")
        b = c.get("other_state_boundary")
        parts.append(f"nearest boundary with another state: {b['type']}, {b['name']}, {b['km']} km"
                     if b else "no boundary with another state within the cached extent")
    if "km_to_land" in c:
        parts.append(offshore_words(c["km_to_land"]))
    r = c.get("repeat")
    if r:
        parts.append("persistence untested (no earlier passes saved)" if not r["prior_passes"] else
                     f"detected within {ctx.get('repeat_radius_m', 200)} m of this spot on "
                     f"{r['seen']} of {r['prior_passes']} earlier passes ({r['seen_dark']} unmatched there)")
    return "; ".join(parts)


def render_context(s):
    ctx = s.get("context")
    if not ctx:
        return []
    lines = ["", "CONTEXT (computed)",
             f"  Light: {ctx['light']}, sun {ctx['sun_elevation_deg']} deg above the horizon at the AOI centre"
             " (SAR is unaffected; matters for optical and night-lights follow-up)."]
    if "sea_ice_possible" in ctx:
        lines.append(f"  Sea ice: {'possible here in this month (not observed: no ice data is used)' if ctx['sea_ice_possible'] else 'not expected'} "
                     f"({ctx['sea_ice_basis']}).")
    prior = ctx["prior_passes"]
    lines.append(f"  Earlier passes over this AOI saved in the last {ctx['history_days']} days: "
                 + ("; ".join(f"{p['acquired_utc'][:10]} ({p['n_detections']} detections, {p['n_dark']} unmatched)"
                              for p in prior) if prior else "none") + ".")
    if not ctx.get("zones_available"):
        lines.append("  Maritime zones: not available for this AOI (run prep_eez.py).")
    dark = _dark(s)
    if dark:
        lines.append("  Unmatched targets:")
        lines += [f"    - {_pos(m)}: {_context_line(m, ctx)}." for m in dark]
    matched = [m.get("context", {}).get("zone") for m in s["matches"] if m["matched_vessel"]]
    if matched and ctx.get("zones_available"):
        counts = {z: matched.count(z) for z in dict.fromkeys(matched)}
        lines.append("  Matched targets by zone: " + "; ".join(f"{n} in {z}" for z, n in counts.items()) + ".")
    return lines


def render_facts(s):
    dark = _dark(s)
    matched = [m for m in s["matches"] if m["matched_vessel"]]
    cov = s.get("aoi_coverage")
    lines = [
        "SITUATION",
        f"  {s['aoi']} ({s['coast']}), {s['acquired_utc']}, {s['sensor']}"
        + (f", {cov:.0%} of AOI imaged" if cov is not None else "") + ".",
        "",
        "DETECTIONS",
        f"  {s['n_detections']} radar detection(s) at sea"
        + (f" ({s['n_land_dropped']} on land/shoreline removed)" if s["n_land_dropped"] else "") + ".",
        "",
        "CORRELATION",
    ]
    lines += [f"  - {_pos(m)} (detector conf {m['detector_conf']:.2f}): {m['basis']}." for m in matched] \
        or ["  None."]
    lines += ["", "DARK VESSELS"]
    lines += [f"  - {_pos(m)} (detector conf {m['detector_conf']:.2f}, contrast {m['contrast_db']} dB"
              + (f", ~{m['length_m']} m" if m.get("length_m") else "") + f"): {m['basis']}."
              for m in dark] or ["  None: every radar detection is explained by a broadcasting AIS vessel."]
    lines += ["", "AIS PRESENT THIS HOUR"]
    lines += [f"  - {v['name']} ({v['flag']}, {v['type'] or 'type n/a'}, {v['speed_kn']} kn)"
              for v in s["ais_present"]] or ["  None."]
    lines += render_context(s)
    lines += ["", "GAPS AND CAVEATS", f"  {s['assessment']}", f"  {s['caveats']}"]
    return "\n".join(lines)


# --- what the model may choose -------------------------------------------------------------

def tier(s):
    """none: nothing unmatched. short: unmatched only because no AIS was received at all, or
    every unmatched return is weak. full: an unmatched target proven against a broadcasting
    fleet, or a strong return despite AIS in the area."""
    dark = _dark(s)
    if not dark:
        return "none"
    weak = all((m.get("context") or {}).get("flags", {}).get("weak_return") for m in dark)
    return "short" if (not s["ais_present"] or weak) else "full"


def confidence_cap(s):
    """(highest confidence the evidence allows, reason or None). Deterministic: the model
    cannot rate a target as likely a non-broadcasting vessel when the facts argue against it."""
    dark = _dark(s)
    ctx = [(m.get("context") or {}) for m in dark]
    if any(r["seen"] >= 2 and r["seen"] * 2 >= r["prior_passes"]
           for r in (c.get("repeat") or {"seen": 0, "prior_passes": 0} for c in ctx)):
        return "low", "the target recurs at the same spot on earlier passes"
    if not s["ais_present"]:
        return "moderate", "no AIS was received in the area, so a reception gap cannot be ruled out"
    if "HH+HV" in s["sensor"]:
        return "moderate", "the detector is not validated on HH+HV scenes"
    if all(c.get("flags", {}).get("weak_return") for c in ctx):
        return "moderate", "the return is close to the sea-clutter floor"
    return "high", None


def allowed_levels(s):
    return LEVELS[:LEVELS.index(confidence_cap(s)[0]) + 1]


def allowed_alternatives(s):
    flags = [(m.get("context") or {}).get("flags", {}) for m in _dark(s)]
    return [k for k, (_, _, _, need) in ALTERNATIVES.items()
            if need is None or any(f.get(need) for f in flags)]


def allowed_actions(s, notes=None):
    ids = {n["id"] for n in (retrieve(s) if notes is None else notes)}
    return [k for k, (_, _, _, need) in FOLLOW_UPS.items()
            if (need is None or need in ids) and (k != "gfw_sar_crosscheck" or "HH+HV" not in s["sensor"])]


def allowed_claims(notes):
    return [c["id"] for n in notes for c in n["claims"]]


def item_cites(menu, key, notes):
    """Citations attached by code to a menu item: its notes, if retrieved for this scene."""
    ids = {n["id"] for n in notes}
    return [k for k in menu[key][2] if k in ids]


def _enum_array(values, lo, hi):
    if not values:
        return {"type": "array", "maxItems": 0}
    return {"type": "array", "minItems": lo, "maxItems": hi, "items": {"type": "string", "enum": values}}


def schema(s, notes):
    t = TIERS[tier(s)]
    text = {"type": "string"}
    return {
        "type": "object",
        "properties": {
            "significance": text,
            "confidence": {"type": "string", "enum": allowed_levels(s)},
            "confidence_reason": text,
            "background_used": _enum_array(allowed_claims(notes), 0, t["background"]),
            "alternatives": _enum_array(allowed_alternatives(s), 1, t["alternatives"]),
            "follow_up": _enum_array(allowed_actions(s, notes), 1, t["follow_up"]),
        },
        "required": ["significance", "confidence", "confidence_reason", "background_used",
                     "alternatives", "follow_up"],
    }


# --- validation ----------------------------------------------------------------------------

# how the significance must name each zone (checked: a brief that omits jurisdiction is retried)
ZONE_WORDS = {"internal_waters": r"internal waters",
              "territorial_sea": r"territorial sea",
              "contiguous_zone": r"contiguous zone",
              "eez": r"\bEEZ\b|exclusive economic zone",
              "high_seas": r"high seas|beyond (?:any|the) EEZ"}
ZONE_NAMES = {"internal_waters": "internal waters", "territorial_sea": "territorial sea",
              "contiguous_zone": "contiguous zone", "eez": "EEZ", "high_seas": "high seas"}
CITE = re.compile(r"\[?\bK\d+(?:\.\d+)?\b\]?")            # any citation or claim id
# zone widths ("12 NM", "24-200 NM", "between 24 and 200 nautical miles") and satellite names
ALLOWED_NUMERIC = re.compile(r"\b(?:12|24|200)(?:\s*(?:-|to|and)\s*(?:12|24|200))?[\s-]?"
                             r"(?:NM|nm|nautical[\s-]miles?)|Sentinel-[12]")
SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
# suspicion without evidence: a zone or a missing AIS signal is not grounds for these
INSINUATION = re.compile(r"\b(illegal\w*|illicit|smuggl\w*|evad\w*|criminal|poach\w*|legitima\w*|"
                         r"compl(?:y|ie|ian)\w*|suspicio\w*|nefarious|covert\w*)\b", re.I)
MIN_NOVEL = 2
_STOP = set("a an the of to in on at by for and or with from as is are be was that this it its "
            "their there which not no than into".split())
FIELDS = ("significance", "confidence", "confidence_reason", "background_used", "alternatives", "follow_up")


def _texts(a):
    """The model's own words."""
    yield a.get("significance", "")
    yield a.get("confidence_reason", "")


def _words(text):
    return re.findall(r"[a-z]+", text.lower().replace("-", " ").replace("ised", "ized"))


def _content(w):
    return w not in _STOP and len(w) > 3


def _phrases(text):
    return set(zip(*(_words(text)[i:] for i in range(3))))


def unlisted_background(a, notes, known_text):
    """In-scope claims whose wording the model reuses without listing them in
    background_used. A claim counts as used when the model's text shares a 3-word phrase with
    it that carries a content word found nowhere in `known_text` (the facts and the menus the
    model was given), so words it could have taken from the facts never count. At least
    MIN_NOVEL such words must be shared, so one generic term ("transient") is not enough.
    Catches borrowed phrasing, not paraphrase; the audit covers the rest."""
    known = set(_words(known_text))
    own = _phrases(" ".join(_texts(a)))
    listed = set(a.get("background_used", []))
    out = []
    for n in notes:
        for c in n["claims"]:
            shared = own & _phrases(c["text"])
            novel = {w for g in shared for w in g if _content(w) and w not in known}
            if c["id"] not in listed and len(novel) >= MIN_NOVEL:
                out.append(c["id"])
    return out


def known_text(summary, notes):
    """Everything the model was given other than BACKGROUND: facts and menu wording."""
    menus = [ALTERNATIVES[k][0] for k in allowed_alternatives(summary)] + \
            [FOLLOW_UPS[k][1] for k in allowed_actions(summary, notes)]
    return render_facts(summary) + " " + " ".join(menus)


def n_sentences(text):
    return len(SENTENCE_END.findall(text.strip())) or (1 if text.strip() else 0)


def validate(a, summary, notes):
    """Errors in an assessment, as instructions the model can act on. [] means valid."""
    errs = [f"missing field '{f}'" for f in FIELDS if f not in a]
    if errs:
        return errs
    limits = TIERS[tier(summary)]
    sig = a["significance"]
    lo, hi = limits["sentences"]
    if not sig.strip():
        errs.append("significance is empty")
    elif not lo <= n_sentences(sig) <= hi:
        errs.append(f"significance must be {lo} to {hi} sentences")
    levels = allowed_levels(summary)
    if a["confidence"] not in levels:
        errs.append(f"confidence must be one of {', '.join(levels)}"
                    + (f" ({confidence_cap(summary)[1]})" if len(levels) < len(LEVELS) else ""))
    for t in _texts(a):
        if CITE.search(t):
            errs.append("do not write citations or claim ids in sentences; list claims in background_used")
            break
    for t in _texts(a):
        if re.search(r"dark vessel", t, re.I):
            errs.append('call it "the unmatched target", not a "dark vessel"')
            break
    for t in _texts(a):
        m = INSINUATION.search(t)
        if m:
            errs.append(f"'{m.group()}' implies wrongdoing the facts do not show; describe what is "
                        "known and what is not instead")
            break
    unlisted = unlisted_background(a, notes, known_text(summary, notes))
    if unlisted:
        errs.append(f"uses BACKGROUND claim(s) {', '.join(unlisted)} without listing them in "
                    "background_used; list them or drop that content")
    dark = _dark(summary)
    for key in dict.fromkeys((m.get("context") or {}).get("zone_key") for m in dark):
        if key and not re.search(ZONE_WORDS[key], sig, re.I):
            errs.append(f"significance must state that the unmatched target is in the {ZONE_NAMES[key]}")
    for m in dark:
        c = m.get("context") or {}
        if not c.get("disputed"):
            continue
        if not re.search(r"\b(?:inside|within|in)\s+(?:the\s+|an\s+|a\s+)?(?:[\w/,]+\s+){0,6}?overlapping[- ]claim", sig, re.I):
            errs.append("significance must say the target is inside the overlapping-claim area (not near it)")
        for st in c.get("claimants", []):
            hit = re.search(rf"{st.split()[0][:6]}\w*'?s?\s+(?:EEZ|exclusive economic zone|waters)", sig, re.I)
            if hit:
                errs.append(f"'{hit.group()}' assigns the overlapping-claim area to {st}; remove it and "
                            "say 'an exclusive economic zone inside an overlapping-claim area' instead")
                break
        break
    for t in _texts(a):
        m = re.search(r"\S*\d\S*", ALLOWED_NUMERIC.sub("", t))
        if m:
            errs.append(f"contains a number ('{m.group()}'); describe it in words instead")
            break
    names = {v["name"] for v in summary["ais_present"] if v.get("name") and len(str(v["name"])) >= 4}
    for t in _texts(a):
        hit = next((n for n in names if str(n).lower() in t.lower()), None)
        if hit:
            errs.append(f"names the vessel '{hit}'; refer to targets by description only")
            break
    for field, allowed, n_max in (("background_used", allowed_claims(notes), limits["background"]),
                                  ("alternatives", allowed_alternatives(summary), limits["alternatives"]),
                                  ("follow_up", allowed_actions(summary, notes), limits["follow_up"])):
        picked = a[field]
        bad = [x for x in picked if x not in allowed]
        if bad:
            errs.append(f"{field} has ids not offered for this pass: {', '.join(map(str, bad))}")
        if len(set(picked)) < len(picked):
            errs.append(f"{field} repeats an id")
        if len(picked) > n_max or (field != "background_used" and not picked):
            errs.append(f"{field}: give {'up to' if field == 'background_used' else 'one to'} {n_max}")
    return errs


# --- generation ----------------------------------------------------------------------------

def _generate(prompt, fmt, model, timeout):
    r = session().post(f"{OLLAMA}/api/generate", timeout=timeout, json={
        "model": model, "prompt": prompt, "format": fmt, "stream": False,
        "options": {"temperature": 0, "num_ctx": 8192},   # reproducible; facts + notes fit
    })
    r.raise_for_status()
    return r.json()["response"]


def build_prompt(summary, notes):
    t = TIERS[tier(summary)]
    lo, hi = t["sentences"]
    cap, why = confidence_cap(summary)
    return ASSESSMENT_PROMPT.format(
        sentences=f"{lo} to {hi}", levels=", ".join(allowed_levels(summary)),
        cap=f" (capped at {cap}: {why})" if why else "",
        n_bg=t["background"], n_alt=t["alternatives"], n_fu=t["follow_up"],
        alternatives="\n".join(f"- {k}: {ALTERNATIVES[k][0]}" for k in allowed_alternatives(summary)),
        actions="\n".join(f"- {k}: {FOLLOW_UPS[k][1]}" for k in allowed_actions(summary, notes)),
        notes=render_notes(notes) or "(none)", facts=render_facts(summary))


def assess(summary, model=MODEL, timeout=600, retries=2):
    """{"status": "ok" | "rejected" | "not_needed", "tier", "assessment", "notes", "errors",
    "attempts", "rejections": errors of each rejected attempt}. JSON-serializable."""
    level = tier(summary)
    if level == "none":
        return {"status": "not_needed", "tier": level, "assessment": None, "notes": [], "errors": [],
                "attempts": 0, "rejections": []}
    notes = retrieve(summary)
    prompt, fmt = build_prompt(summary, notes), schema(summary, notes)
    errs, a, rejections = [], None, []
    for attempt in range(1, retries + 2):
        raw = _generate(prompt, fmt, model, timeout)
        try:
            a = json.loads(raw)
            errs = validate(a, summary, notes)
        except json.JSONDecodeError as e:
            errs = [f"output is not valid JSON ({e.msg})"]
        if not errs:
            forced = [k for k in allowed_alternatives(summary)
                      if k in FORCE_ALTERNATIVES and k not in a["alternatives"]]
            if forced:
                cap = TIERS[level]["alternatives"]
                a["alternatives"] = (forced + a["alternatives"])[:max(cap, len(forced))]
            return {"status": "ok", "tier": level, "assessment": a, "notes": notes, "errors": [],
                    "attempts": attempt, "rejections": rejections}
        rejections.append(errs)
        prompt += (f"\nYOUR PREVIOUS ANSWER:\n{raw}\n\nIt was rejected because:\n"
                   + "\n".join(f"- {e}" for e in errs) + "\nReturn the corrected JSON.\n")
    return {"status": "rejected", "tier": level, "assessment": a, "notes": notes, "errors": errs,
            "attempts": retries + 1, "rejections": rejections}


# --- rendering -----------------------------------------------------------------------------

def _wrap(text, indent="  ", hang=0):
    """Fill to 92 columns; hang indents continuation lines (bullets)."""
    return textwrap.fill(text, 92, initial_indent=indent, subsequent_indent=indent + " " * hang)


def _cite(ids):
    return f" [{', '.join(ids)}]" if ids else ""


def render_assessment(res, model, summary=None):
    if res["status"] == "not_needed":
        return "ANALYST ASSESSMENT\n" + _wrap(NOTHING_ANOMALOUS)
    if res["status"] != "ok":
        return ("ANALYST ASSESSMENT\n  Not generated: the model's assessment failed validation "
                f"({'; '.join(res['errors'])}). The facts above stand on their own.")
    a, notes = res["assessment"], res["notes"]
    cap, why = confidence_cap(summary) if summary else ("high", None)
    binds = why and a["confidence"] == cap                    # say so only when the cap decided it
    out = [f"ANALYST ASSESSMENT (LLM: {model}; {res['tier']}; validated)",
           _wrap(a["significance"]),
           _wrap(f"Likelihood that the unmatched target is a vessel not broadcasting AIS: "
                 f"{a['confidence'].upper()}" + (f" (the most the evidence allows: {why})" if binds else "")
                 + f". {a['confidence_reason']}")]
    if a["background_used"]:
        out.append("  Background relied on:")
        for cid in a["background_used"]:
            n, c = claim(cid, notes)
            out.append(_wrap(f"- {c['text']} [{n['id']}]", "    ", 2))
    out.append("  Alternative explanations (and the check that separates each):")
    for k in a["alternatives"]:
        label, check = ALTERNATIVES[k][:2]
        out.append(_wrap(f"- {label}: {check}.{_cite(item_cites(ALTERNATIVES, k, notes))}", "    ", 2))
    out.append("  Recommended follow-up:")
    for k in a["follow_up"]:
        out.append(_wrap(f"- {FOLLOW_UPS[k][0]}: {FOLLOW_UPS[k][1]}.{_cite(item_cites(FOLLOW_UPS, k, notes))}",
                         "    ", 2))
    return "\n".join(out)


def used_notes(res):
    """Note ids cited in the rendered assessment (all attached by code)."""
    if res["status"] != "ok":
        return set()
    a, notes = res["assessment"], res["notes"]
    return ({claim(c, notes)[0]["id"] for c in a["background_used"]}
            | {k for x in a["alternatives"] for k in item_cites(ALTERNATIVES, x, notes)}
            | {k for x in a["follow_up"] for k in item_cites(FOLLOW_UPS, x, notes)})


def render_sources(summary, res):
    used = used_notes(res)
    lines = ["SOURCES"]
    lines += [f"  [{n['id']}] {n['title']}. {n['source']}." for n in res["notes"] if n["id"] in used]
    lines += [f"  {x}." for x in DATA_SOURCES + summary.get("context", {}).get("sources", [])]
    return "\n".join(lines)


def generate_brief(summary, model=MODEL):
    """(brief text, assessment result). The result is kept in the summary for evaluation."""
    res = assess(summary, model)
    text = "\n\n".join([render_facts(summary), render_assessment(res, model, summary),
                        render_sources(summary, res)])
    return text, res


if __name__ == "__main__":
    # python scripts/brief.py data/runs/<aoi>/<scene_id> [--facts-only] [--save]
    #   --save rewrites brief.txt and the brief fields of scene_summary.json (run enrich.py first)
    run = Path(sys.argv[1])
    path = run / "scene_summary.json" if run.is_dir() else run
    s = json.loads(path.read_text())
    if "--facts-only" in sys.argv:
        print(render_facts(s))
    else:
        s["brief"], s["brief_assessment"] = generate_brief(s)
        print(s["brief"])
        if "--save" in sys.argv:
            (path.parent / "brief.txt").write_text(s["brief"], encoding="utf-8")
            path.write_text(json.dumps(s, indent=2))
