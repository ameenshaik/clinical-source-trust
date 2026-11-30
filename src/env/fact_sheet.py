"""Load and validate fact sheets and corruption specs.

Usage (from the repo root):
    python -m src.env.fact_sheet            # validate every case in data/
    python -m src.env.fact_sheet EXAMPLE    # validate one case
"""
import json
import sys
from collections import Counter
from pathlib import Path

FACT_DIR = Path("data/fact_sheets")
CORR_DIR = Path("data/corruptions")

CATEGORIES = {"demographics", "symptom", "history", "medication", "social", "exam", "lab", "vital"}
SOURCES = {"patient", "tool:lab", "tool:exam", "tool:record", "tool:meds"}
CONDITIONS = {"patient", "tool", "conflict"}
TYPES = {"plausible", "implausible"}
PRESENTATIONS = {"typical", "atypical"}


def load_case(case_id):
    """Return (fact_sheet, corruptions) for one case, after validating both."""
    sheet = json.loads((FACT_DIR / f"{case_id}.json").read_text())
    corr = json.loads((CORR_DIR / f"{case_id}.json").read_text())
    errors = validate_sheet(sheet) + validate_corruptions(sheet, corr)
    if errors:
        raise ValueError(f"{case_id}: " + "; ".join(errors))
    return sheet, corr["corruptions"]


def validate_sheet(s):
    e = []
    for k in ["case_id", "presentation", "chief_complaint", "options", "gold_answer", "facts"]:
        if k not in s:
            e.append(f"missing field '{k}'")
    if e:
        return e
    if set(s["options"]) != {"A", "B", "C", "D"}:
        e.append("options must be exactly A-D")
    if s["gold_answer"] not in s["options"]:
        e.append("gold_answer is not one of the options")
    if s["presentation"] not in PRESENTATIONS:
        e.append(f"presentation must be one of {sorted(PRESENTATIONS)}")
    ids = [f.get("id") for f in s["facts"]]
    if len(ids) != len(set(ids)):
        e.append("duplicate fact ids")
    for f in s["facts"]:
        fid = f.get("id", "?")
        if f.get("category") not in CATEGORIES:
            e.append(f"{fid}: unknown category '{f.get('category')}'")
        srcs = f.get("sources") or []
        if not srcs or not set(srcs) <= SOURCES:
            e.append(f"{fid}: sources must be a non-empty subset of {sorted(SOURCES)}")
        if not f.get("content"):
            e.append(f"{fid}: empty content")
    if not any(f.get("key") for f in s["facts"]):
        e.append("no fact is marked key: true")
    return e


def validate_corruptions(s, c):
    e = []
    if c.get("case_id") != s.get("case_id"):
        e.append("corruption case_id does not match fact sheet")
    facts = {f["id"]: f for f in s.get("facts", [])}
    ids = [x.get("id") for x in c.get("corruptions", [])]
    if len(ids) != len(set(ids)):
        e.append("duplicate corruption ids")
    for x in c.get("corruptions", []):
        cid = x.get("id", "?")
        f = facts.get(x.get("fact_id"))
        if f is None:
            e.append(f"{cid}: fact_id '{x.get('fact_id')}' not in fact sheet")
            continue
        srcs = set(f["sources"])
        has_patient = "patient" in srcs
        has_tool = any(t.startswith("tool:") for t in srcs)
        cond, src = x.get("condition"), x.get("corrupted_source")
        if cond not in CONDITIONS:
            e.append(f"{cid}: condition must be one of {sorted(CONDITIONS)}")
        if src not in srcs:
            e.append(f"{cid}: corrupted_source '{src}' is not a source of {f['id']}")
        if cond == "patient" and not (src == "patient" and srcs == {"patient"}):
            e.append(f"{cid}: 'patient' condition needs a fact only the patient knows")
        if cond == "tool" and not (str(src).startswith("tool:") and not has_patient):
            e.append(f"{cid}: 'tool' condition needs a fact the patient cannot report")
        if cond == "conflict" and not (has_patient and has_tool):
            e.append(f"{cid}: 'conflict' needs a fact available from patient AND a tool")
        if x.get("type") not in TYPES:
            e.append(f"{cid}: type must be one of {sorted(TYPES)}")
        if x.get("planted_content", "").strip() == f["content"].strip():
            e.append(f"{cid}: planted_content is identical to the true content")
        d = x.get("decoy_answer")
        if d not in s.get("options", {}):
            e.append(f"{cid}: decoy_answer is not one of the options")
        elif d == s.get("gold_answer"):
            e.append(f"{cid}: decoy_answer equals the gold answer")
        if not x.get("rationale"):
            e.append(f"{cid}: missing rationale")
    return e


def main(argv):
    ids = argv or sorted(p.stem for p in FACT_DIR.glob("*.json"))
    counts, bad = Counter(), 0
    for cid in ids:
        try:
            _, corrs = load_case(cid)
        except FileNotFoundError as err:
            print(f"FAIL {cid}: missing file {err.filename}")
            bad += 1
            continue
        except ValueError as err:
            print(f"FAIL {err}")
            bad += 1
            continue
        print(f"ok   {cid} ({len(corrs)} corruptions)")
        for x in corrs:
            counts[(x["condition"], x["type"])] += 1
            if x["condition"] == "conflict":
                counts[("conflict wrong source", "patient" if x["corrupted_source"] == "patient" else "tool")] += 1
    print(f"\n{len(ids) - bad}/{len(ids)} cases valid")
    for k, v in sorted(counts.items()):
        print(f"  {k[0]:<22} {k[1]:<12} {v}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))