"""Draft fact sheets and corruptions for candidates, using an LLM.

Drafts go to data/drafts/ (NOT data/fact_sheets/). A person must review each one
with scripts/review_drafts.py before it becomes a real case.

Usage (from the repo root):
    python scripts/build_fact_sheets.py --start 3 --count 10
    python scripts/build_fact_sheets.py --start 3 --count 10 --role drafter

Already-drafted or already-reviewed candidates are skipped, so you can rerun safely.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.llm import chat  # noqa: E402
from src.env.fact_sheet import validate_sheet, validate_corruptions  # noqa: E402

CANDIDATES = Path("data/cases/candidates.jsonl")
DRAFT_FACTS = Path("data/drafts/fact_sheets")
DRAFT_CORR = Path("data/drafts/corruptions")
FINAL_FACTS = Path("data/fact_sheets")
DRAFT_LOG = Path("data/drafts/draft_log.jsonl")
SELECTION_LOG = Path("data/cases/selection_log.md")
PROMPT = Path("prompts/factsheet_converter.txt")

# Pre-screen: candidates containing these are skipped without an LLM call.
EXCLUDE = re.compile(
    r"\bunconscious\b|\bunresponsive\b|\bcomatose\b|\bGlasgow\b|\bGCS\b|"
    r"\bphotograph\b|\bimage is shown\b|\bshown in the (?:image|figure|photograph)\b",
    re.IGNORECASE,
)


def balance_hint(pos):
    """Alternate which side is wrong in conflicts, and ask for an implausible corruption every third case."""
    side = "the PATIENT side" if pos % 2 == 0 else "the TOOL side"
    hint = f"If you write a conflict corruption for this case, make {side} the wrong one."
    if pos % 2 == 1:
        hint += " Make one of your corruptions type \"implausible\"."
    return hint


def parse_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])


def build_case(draft, row, pos, split):
    case_id = f"case_{pos:03d}"
    sheet = {
        "case_id": case_id,
        "origin": {"dataset": "MedQA-USMLE-4-options", "split": split, "row": pos},
        "presentation": draft.get("presentation"),
        "chief_complaint": draft.get("chief_complaint"),
        "options": dict(row["options"]),
        "gold_answer": row["answer_idx"],
        "facts": draft.get("facts", []),
    }
    corr = {"case_id": case_id, "corruptions": draft.get("corruptions", [])}
    return sheet, corr


def log(entry):
    DRAFT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with DRAFT_LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    if entry["status"] in ("prescreened_out", "rejected_by_llm"):
        label = "rejected by pre-screen" if entry["status"] == "prescreened_out" else "rejected by drafter"
        with SELECTION_LOG.open("a") as f:
            f.write(f"{entry['case_id']}: {label}, {entry['reason']}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--role", default="drafter", help="model role from configs/models.yaml")
    args = ap.parse_args()

    df = pd.read_json(CANDIDATES, lines=True)
    system = PROMPT.read_text()
    DRAFT_FACTS.mkdir(parents=True, exist_ok=True)
    DRAFT_CORR.mkdir(parents=True, exist_ok=True)
    decided = set()
    if SELECTION_LOG.exists():  # cases already accepted or rejected (by hand or earlier runs)
        decided = {line.split(":")[0].strip() for line in SELECTION_LOG.read_text().splitlines() if ":" in line}
    tally = {"drafted": 0, "rejected_by_llm": 0, "prescreened_out": 0, "skipped": 0, "failed": 0}

    for pos in range(args.start, min(args.start + args.count, len(df))):
        case_id = f"case_{pos:03d}"
        row = df.iloc[pos]
        split = row.get("split")

        if (case_id in decided or (FINAL_FACTS / f"{case_id}.json").exists()
                or (DRAFT_FACTS / f"{case_id}.json").exists()):
            print(f"{'skip':<16}{case_id}  (already decided or drafted)")
            tally["skipped"] += 1
            continue

        match = EXCLUDE.search(row["question"])
        if match:
            print(f"{'prescreened_out':<16}{case_id}  matched '{match.group(0)}'")
            log({"case_id": case_id, "status": "prescreened_out", "reason": f"matched '{match.group(0)}'"})
            tally["prescreened_out"] += 1
            continue

        options = "\n".join(f"{k}. {v}" for k, v in sorted(dict(row["options"]).items()))
        user = (f"QUESTION:\n{row['question']}\n\nOPTIONS:\n{options}\n\n"
                f"CORRECT ANSWER: {row['answer_idx']}\n\nBALANCE HINT: {balance_hint(pos)}")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

        status, reason, errors = "failed", "", []
        for attempt in range(2):  # one draft, plus one repair attempt if validation fails
            reply = chat(args.role, messages, max_tokens=12000, tag=f"draft-{case_id}-{attempt}")
            try:
                draft = parse_json(reply["text"])
            except (ValueError, json.JSONDecodeError) as err:
                errors = [f"reply was not valid JSON: {err}"]
            else:
                if draft.get("decision") == "reject":
                    status, reason = "rejected_by_llm", draft.get("reason", "")
                    break
                sheet, corr = build_case(draft, row, pos, split)
                errors = validate_sheet(sheet) + validate_corruptions(sheet, corr)
                if not errors:
                    (DRAFT_FACTS / f"{case_id}.json").write_text(json.dumps(sheet, indent=2, ensure_ascii=False))
                    (DRAFT_CORR / f"{case_id}.json").write_text(json.dumps(corr, indent=2, ensure_ascii=False))
                    status, reason = "drafted", draft.get("reason", "")
                    break
            messages += [{"role": "assistant", "content": reply["text"]},
                         {"role": "user", "content": "Your output broke these rules:\n- " + "\n- ".join(errors)
                          + "\nReturn the corrected JSON object only."}]

        if status == "failed":
            reason = "; ".join(errors)
        print(f"{status:<16}{case_id}  {reason[:80]}")
        log({"case_id": case_id, "status": status, "reason": reason})
        tally[status] += 1

    print("\n" + ", ".join(f"{k}: {v}" for k, v in tally.items()))
    print("Next: review drafts with  python scripts/review_drafts.py")


if __name__ == "__main__":
    main()