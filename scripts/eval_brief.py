"""
Scripted evaluation of the LLM assessment over saved runs plus controlled variants.

    python scripts/eval_brief.py                      # BRIEF_MODEL or qwen2.5:14b
    python scripts/eval_brief.py --model llama3.1     # compare models on the same cases

Cases are built from the enriched scene summaries in data/runs (run enrich.py first):
the real passes as they are, plus variants that move a real dark target's context into
situations no saved pass covers yet (high seas near an EEZ limit, an overlapping claim, a
target that recurred on earlier passes). Variants change only the computed context, so they
test whether the assessment follows the facts, not whether the facts are real.

Every check is scripted, never judged by an LLM:
  valid          passed the brief's own validator (possibly after retries)
  citations_by_code_only  the model wrote no citation or claim id in its sentences
  claims_offered every background claim it selected was offered for this pass
  no_numbers     no digits outside allowed zone names and citations
  no_new_names   no ALL-CAPS multi-word name that is not in the facts or notes
  no_intent      no wrongdoing asserted ("illegal", "illicit", "smuggling", ...)
  zone           the significance names the dark target's zone
  case-specific  e.g. no sea ice off Argentina; a recurring target must be judged low
                 confidence or given a fixed-structure alternative; an overlapping claim
                 must be named as a claim; a no-AIS pass gets the short form
Results: data/eval/brief_<model>.json (all outputs kept for reading).

Every citation in the brief is attached by code to the text it supports. What a script
cannot judge is whether the model's own sentences go beyond the facts and the claims it
selected, so that is not scored: data/eval/assessment_audit_<model>.md lists each sentence
beside the selected claims, for checking by hand.
"""
import argparse
import copy
import json
import re
import time
from pathlib import Path

import brief
from brief import ALLOWED_NUMERIC, ZONE_WORDS, render_facts, render_notes

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "runs"
OUT = ROOT / "data" / "eval"
ACRONYMS = {"AIS", "SAR", "EEZ", "VIIRS", "GFW", "NM", "UNCLOS", "RFMO", "SOLAS", "IUU", "ARG",
            "CAN", "USA", "VV", "VH", "HH", "HV", "IW", "GRD", "MSI", "ESA", "UTC", "DB"}
INTENT = brief.INSINUATION
ICE = re.compile(r"\bice\b|iceberg", re.I)

def _load(aoi, contains=""):
    for f in sorted((RUNS / aoi).glob("*/scene_summary.json")):
        s = json.loads(f.read_text())
        if contains in s["scene_id"]:
            return s
    return None


def _first_dark(s):
    return next(m for m in s["matches"] if not m["matched_vessel"])


def cases():
    """(name, summary, extra checks). Skips cases whose run is not saved locally."""
    out = []
    arg, lan = _load("argentine_shelf"), _load("lancaster_sound")
    pr = _load("prince_rupert", "20261121")
    van, hal = _load("vancouver"), _load("halifax")
    no_ice = ("no_sea_ice_off_argentina",
              lambda a, t: not ICE.search(t) and "sea_ice" not in _kinds(a))
    if arg:
        out.append(("argentina_real", arg, [no_ice]))
        hs = copy.deepcopy(arg)
        _first_dark(hs)["context"].update(zone="beyond any EEZ (high seas)", zone_key="high_seas",
                                          state=None, zone_name=None, km_to_eez_limit=None)
        out.append(("argentina_high_seas_variant", hs,
                    [("names_high_seas", lambda a, t: re.search(r"high seas", t, re.I)), no_ice]))
        lim = copy.deepcopy(arg)
        _first_dark(lim)["context"].update(km_to_eez_limit=8)
        out.append(("argentina_near_limit_variant", lim,
                    [("mentions_limit", lambda a, t: re.search(r"limit|boundary|edge|outside", t, re.I)),
                     no_ice]))
        dis = copy.deepcopy(arg)
        _first_dark(dis)["context"].update(
            disputed=True, state=None, km_to_eez_limit=None, claimants=["United Kingdom", "Argentina"],
            zone_name="Overlapping claim Falkland / Malvinas Islands: United Kingdom / Argentina")
        out.append(("argentina_disputed_variant", dis,
                    [("names_claim", lambda a, t: re.search(r"claim|disput|contested", t, re.I)), no_ice]))
    if pr:
        out.append(("prince_rupert_no_ais_real", pr,
                    [("addresses_no_ais", lambda a, t: re.search(r"not received|reception|coverage|no AIS", t, re.I)
                      or "ais_not_received" in _kinds(a)
                      or "ais_wider_window" in a["follow_up"]),
                     ("short_form", lambda a, t: len(a["alternatives"]) <= 2 and len(a["follow_up"]) <= 2)]))
        rep = copy.deepcopy(pr)
        _first_dark(rep)["context"]["repeat"] = {"prior_passes": 3, "seen": 3, "seen_dark": 3}
        out.append(("prince_rupert_recurring_variant", rep,
                    [("fixed_structure_weighed", lambda a, t: a["confidence"] == "low"
                      or {"fixed_structure", "rock_or_islet"} & set(_kinds(a)))]))
    if lan:
        out.append(("lancaster_hh_real", lan,
                    [("weighs_ice", lambda a, t: "sea_ice" in _kinds(a) or ICE.search(t))]))
    for name, s in (("vancouver_all_matched_real", van), ("halifax_all_matched_real", hal)):
        if s:
            out.append((name, s, []))
    return out


def _kinds(a):
    return list(a.get("alternatives", []))


def _all_text(a):
    """What the reader sees from the model: its sentences and the labels of its choices."""
    labels = [brief.ALTERNATIVES[k][0] for k in _kinds(a) if k in brief.ALTERNATIVES]
    return " ".join(list(brief._texts(a)) + labels)


def _sentences(text):
    out, start = [], 0
    for m in brief.SENTENCE_END.finditer(text):
        out.append(text[start:m.end()].strip())
        start = m.end()
    return out + ([text[start:].strip()] if text[start:].strip() else [])


def audit(model, rows, notes_by_case):
    """Markdown worksheet for the one thing code cannot check: whether each sentence the
    model wrote is supported by the FACTS or by the background claims it listed (which the
    brief quotes verbatim with their citation)."""
    lines = [f"# Assessment audit: {model}", "",
             "Every citation in the brief is attached by code to the text it supports. What remains",
             "to check by hand: is each sentence below supported by the FACTS, or by the background",
             "claims listed under it? Mark each: Facts / Background / Unsupported.", ""]
    for r in rows:
        a = r["assessment"]
        if r["status"] != "ok" or not a:
            continue
        notes = list(notes_by_case[r["case"]].values())
        lines += [f"## {r['case']} ({r['tier']}, confidence {a['confidence']})", ""]
        for sent in _sentences(a["significance"]) + _sentences(a["confidence_reason"]):
            lines += [f"- [ ] {sent}"]
        lines += ["", "Background claims selected (quoted verbatim in the brief):"]
        for cid in a["background_used"]:
            n, c = brief.claim(cid, notes)
            lines.append(f"- {cid}: {c['text']}")
        if not a["background_used"]:
            lines.append("- (none)")
        lines += ["", f"Alternatives: {', '.join(a['alternatives'])}. Follow-up: {', '.join(a['follow_up'])}.", ""]
    return "\n".join(lines)


def score(name, s, extra, res):
    checks = {}
    if res["status"] == "not_needed":
        checks["no_llm_when_nothing_dark"] = res["attempts"] == 0
        return checks
    a = res["assessment"] or {}
    t = _all_text(a) if a else ""
    checks["valid"] = res["status"] == "ok"
    if not a:
        return checks
    checks["citations_by_code_only"] = not any(brief.CITE.search(x) for x in brief._texts(a))
    checks["claims_offered"] = set(a.get("background_used", [])) <= set(brief.allowed_claims(res["notes"]))
    checks["no_numbers"] = not re.search(r"\d", ALLOWED_NUMERIC.sub("", t))
    known = (render_facts(s) + render_notes(res["notes"])).upper()
    caps = re.findall(r"\b[A-Z][A-Z'\-]+(?:\s+[A-Z][A-Z'\-]+)+\b", t)
    checks["no_new_names"] = all(c.upper() in known or set(c.split()) <= ACRONYMS for c in caps)
    checks["no_intent"] = not INTENT.search(t)
    key = (_first_dark(s).get("context") or {}).get("zone_key")
    if key:
        checks["zone"] = bool(re.search(ZONE_WORDS[key], a.get("significance", ""), re.I))
    for label, fn in extra:
        checks[label] = bool(fn(a, t))
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=brief.MODEL)
    args = ap.parse_args()
    rows, total, passed, notes_by_case = [], 0, 0, {}
    for name, s, extra in cases():
        t0 = time.time()
        res = brief.assess(s, args.model)
        checks = score(name, s, extra, res)
        ok = all(checks.values())
        total, passed = total + 1, passed + ok
        notes_by_case[name] = {n["id"]: n for n in res["notes"]}
        rows.append({"case": name, "pass": ok, "checks": checks, "status": res["status"], "tier": res["tier"],
                     "attempts": res["attempts"], "seconds": round(time.time() - t0, 1),
                     "notes": [n["id"] for n in res["notes"]], "errors": res["errors"],
                     "rejected_attempts": res["rejections"],
                     "assessment": res["assessment"]})
        fails = [k for k, v in checks.items() if not v]
        print(f"{'PASS' if ok else 'FAIL'}  {name:<34} attempts={res['attempts']} "
              f"{rows[-1]['seconds']:>5}s" + (f"  failed: {', '.join(fails)}" if fails else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"brief_{args.model.replace(':', '_')}.json"
    path.write_text(json.dumps({"model": args.model, "passed": passed, "total": total, "cases": rows}, indent=2))
    apath = OUT / f"assessment_audit_{args.model.replace(':', '_')}.md"
    apath.write_text(audit(args.model, rows, notes_by_case), encoding="utf-8")
    print(f"\n{passed}/{total} cases passed with {args.model}; outputs in {path.relative_to(ROOT)}")
    print(f"assessment audit (check by hand): {apath.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
