"""
Turn a scene_summary into an analyst brief.

Split by design: every factual section (situation, detections, correlation, dark vessels,
gaps and caveats) is rendered here in code, so no number, name or caveat can be dropped
or garbled. A small local model proved unable to copy text verbatim reliably, so the LLM
writes only the ANALYST ASSESSMENT paragraph: significance and recommended follow-up,
reasoning over the same facts.

Local by design: vessel positions never leave the machine (Ollama on localhost).
"""
import json
import os
import sys
from pathlib import Path

from net import session

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
MODEL = os.environ.get("BRIEF_MODEL", "llama3.1")

ASSESSMENT_PROMPT = """You are a maritime domain awareness analyst. Below is the verified SAR + AIS correlation for one satellite pass, already summarized as facts. Write only the ANALYST ASSESSMENT: 2-4 sentences on what this pass means and what, if anything, should be followed up.

Rules:
- Use only the facts given. Do not invent vessels, names, behaviour or intent. Do not do arithmetic.
- Use calibrated intelligence probability language (e.g. "likely", "possible", "cannot be determined") and say what would raise or lower confidence.
- A radar detection with no AIS match marks a lead to investigate rather than a confirmed dark vessel; land, fixed structures, ice or AIS coarseness can explain it, and the caveats say which mitigations were or were not applied.
- An AIS vessel the radar missed is a detection gap, not a dark vessel.
- Never attribute a detection to one named vessel when its basis says "one of N"; that attribution is unknown.
- Counts in GAPS AND CAVEATS are established facts; do not hedge them, and do not repeat them.
- If nothing is anomalous, say so in one sentence.
- Do not speculate about detection gaps, completeness, or uncertainty unless the data explicitly reports undetected vessels greater than zero. State only what the data supports.
- Do not reproduce coordinates, distances, dB values, or any exact number in your assessment; refer to a target by description (e.g. "the unmatched target", "the strongest detection"), never by re-typing its numbers.
- A flagged detection is a real radar return. The uncertainty is only in interpretation (vessel vs. clutter, non-broadcaster vs. AIS coverage gap), never in whether the detection exists; never write that a detection's existence is unconfirmed.
- Name any recommended follow-up specifically (e.g. a GFW SAR cross-check, a repeat-pass persistence check); do not use generic filler like "further investigation is warranted".

FACTS:
{facts}
"""


def _pos(m):
    return f"{m['lat']:.5f}, {m['lon']:.5f}"


def render_facts(s):
    dark = [m for m in s["matches"] if not m["matched_vessel"]]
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
    lines += ["", "GAPS AND CAVEATS", f"  {s['assessment']}", f"  {s['caveats']}"]
    return "\n".join(lines)


def assess(facts, model=MODEL, timeout=300):
    r = session().post(f"{OLLAMA}/api/generate", timeout=timeout, json={
        "model": model,
        "prompt": ASSESSMENT_PROMPT.format(facts=facts),
        "stream": False,
        "options": {"temperature": 0},          # reproducible
    })
    r.raise_for_status()
    return r.json()["response"].strip()


def generate_brief(summary, model=MODEL):
    facts = render_facts(summary)
    return f"{facts}\n\nANALYST ASSESSMENT (LLM, {model})\n  {assess(facts, model)}"


if __name__ == "__main__":
    # python scripts/brief.py data/runs/<aoi>/<scene_id>/scene_summary.json [--facts-only]
    s = json.loads(Path(sys.argv[1]).read_text())
    print(render_facts(s) if "--facts-only" in sys.argv else generate_brief(s))
