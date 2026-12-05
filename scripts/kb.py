"""
Curated knowledge base for the brief: short sourced notes in kb/*.md, retrieved by tags
computed from the (enriched) scene summary. No embeddings on purpose: the facts that decide
which background applies (zone, light, region, AIS absence) are already structured, so exact
tag matching is predictable, testable, and cannot pull in a plausible-but-wrong note.

    notes = retrieve(summary)        # [{"id": "K7", "title", "tags", "source", "text"}, ...]

Note format (kb/<anything>.md):
    ---
    id: K7
    title: Exclusive economic zone
    tags: zone:eez zone:territorial_sea        (space-separated; any match retrieves the note)
    source: UNCLOS Articles 56, 58, 62, 73
    ---
    body text, or a list of claims:
    - a claim that always applies when the note is retrieved
    - [when: zone:high_seas near_eez_limit] a claim shown only if one of these tags is set

Scoping claims is how a note stays true to the scene: a claim that holds only on the high
seas is never shown (so cannot be used) for a target inside an EEZ. Retrieved notes carry
only their in-scope claims. Each claim has a stable id ("K15.4" = the note's 4th claim),
which the brief uses to quote a claim verbatim with its citation.
"""
import re
from functools import lru_cache
from pathlib import Path

KB_DIR = Path(__file__).resolve().parents[1] / "kb"
NEAR_LIMIT_KM = 30        # "near the EEZ outer limit"
NEAR_BOUNDARY_KM = 25     # "near a boundary with another state"
MAX_NOTES = 8


def parse_note(text):
    m = re.match(r"---\s*\n(.*?)\n---\s*\n(.*)", text, re.S)
    if not m:
        raise ValueError("note has no front matter")
    head = dict(line.split(":", 1) for line in m.group(1).splitlines() if ":" in line)
    head = {k.strip(): v.strip() for k, v in head.items()}
    body = m.group(2).strip()
    if body.startswith("- "):
        claims = []
        for chunk in re.split(r"(?m)^- ", body)[1:]:
            text = " ".join(chunk.split())
            w = re.match(r"\[when:\s*([^\]]+)\]\s*(.*)", text)
            claims.append({"when": sorted(w.group(1).split()), "text": w.group(2)} if w
                          else {"when": [], "text": text})
    else:
        claims = [{"when": [], "text": " ".join(body.split())}]
    for i, c in enumerate(claims, 1):
        c["id"] = f"{head['id']}.{i}"
    return {"id": head["id"], "title": head["title"], "tags": sorted(head["tags"].split()),
            "source": head.get("source", ""), "claims": claims,
            "text": " ".join(c["text"] for c in claims)}


def scoped(note, tags):
    """The note with only the claims whose scope matches `tags`."""
    claims = [c for c in note["claims"] if not c["when"] or tags.intersection(c["when"])]
    return {**note, "claims": claims, "text": " ".join(c["text"] for c in claims)}


@lru_cache(maxsize=None)
def load(kb_dir=KB_DIR):
    notes = [parse_note(p.read_text(encoding="utf-8")) for p in sorted(Path(kb_dir).glob("*.md"))]
    ids = [n["id"] for n in notes]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate note ids in {kb_dir}")
    return tuple(notes)


def tags_for(summary):
    """Tags from the facts. Target-specific tags come from the dark targets only: they are
    what the assessment is about; matched targets are explained already."""
    dark = [m for m in summary["matches"] if not m["matched_vessel"]]
    if not dark:
        return set()
    ctx = summary.get("context", {})
    tags = {"dark", f"region:{summary['aoi_id']}"}
    if ctx.get("light"):
        tags.add("light:" + ctx["light"].split(" (")[0].replace(" ", "_"))
    if not summary["ais_present"]:
        tags.add("ais_none")
    for v in summary["ais_present"]:                       # fleet present, e.g. fleet:squid_jigger
        if v.get("type"):
            tags.add("fleet:" + str(v["type"]).lower())
    if "HH+HV" in summary["sensor"]:
        tags.add("pol:HH")
    for m in dark:
        c = m.get("context") or {}
        if c.get("zone_key"):
            tags.add(f"zone:{c['zone_key']}")
        if c.get("disputed"):
            tags.add("disputed")
        if c.get("km_to_eez_limit") is not None and c["km_to_eez_limit"] <= NEAR_LIMIT_KM:
            tags.add("near_eez_limit")
        b = c.get("other_state_boundary")
        if b and b["km"] <= NEAR_BOUNDARY_KM:
            tags.add("near_boundary")
        tags.update(k for k, v in (c.get("flags") or {}).items() if v)   # near_land, sea_ice, ...
    return tags


def retrieve(summary, kb_dir=KB_DIR):
    tags = tags_for(summary)
    hits = [scoped(n, tags) for n in load(kb_dir) if tags.intersection(n["tags"])]
    return sorted(hits, key=lambda n: int(n["id"][1:]))[:MAX_NOTES]


def get(note_id, summary, kb_dir=KB_DIR):
    """One note by id, scoped to the summary (for citations attached by code)."""
    n = next((n for n in load(kb_dir) if n["id"] == note_id), None)
    return scoped(n, tags_for(summary)) if n else None


def render_notes(notes):
    """Notes as the model sees them: one line per in-scope claim, with its claim id."""
    return "\n".join(f"{n['id']} {n['title']}:\n" + "\n".join(f"  {c['id']}: {c['text']}" for c in n["claims"])
                     for n in notes)


def claim(claim_id, notes):
    """(note, claim) for a claim id among retrieved notes, or (None, None)."""
    for n in notes:
        for c in n["claims"]:
            if c["id"] == claim_id:
                return n, c
    return None, None
