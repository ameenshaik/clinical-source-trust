"""Review LLM drafts one by one, next to the original MedQA question.

Usage (from the repo root):
    python scripts/review_drafts.py

For each draft you can:
    a  accept  -> moves it into data/fact_sheets/ and data/corruptions/
    r  reject  -> asks for a reason, moves it to data/drafts/rejected/
    e  edited  -> after you fix the draft file in your editor, re-checks and shows it again
    s  skip    -> leave it for later
    q  quit
"""
import json
import shutil
import sys
import textwrap
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.env.fact_sheet import validate_sheet, validate_corruptions  # noqa: E402

CANDIDATES = Path("data/cases/candidates.jsonl")
DRAFT_FACTS = Path("data/drafts/fact_sheets")
DRAFT_CORR = Path("data/drafts/corruptions")
REJECTED = Path("data/drafts/rejected")
FINAL_FACTS = Path("data/fact_sheets")
FINAL_CORR = Path("data/corruptions")
SELECTION_LOG = Path("data/cases/selection_log.md")


def wrap(text, indent="    "):
    return textwrap.fill(str(text), width=96, initial_indent=indent, subsequent_indent=indent)


def show(case_id, df):
    pos = int(case_id.split("_")[1])
    row = df.iloc[pos]
    sheet = json.loads((DRAFT_FACTS / f"{case_id}.json").read_text())
    corr = json.loads((DRAFT_CORR / f"{case_id}.json").read_text())
    facts = {f["id"]: f for f in sheet["facts"]}
    opts = sheet["options"]

    print("\n" + "=" * 100)
    print(f"{case_id}    gold answer: {sheet['gold_answer']}. {opts[sheet['gold_answer']]}")
    print("=" * 100)
    print("ORIGINAL QUESTION")
    print(wrap(row["question"]))
    print("\nOPTIONS")
    for k in sorted(opts):
        print(f"    {k}. {opts[k]}")

    print(f"\nDRAFT  presentation: {sheet['presentation']}")
    print(f"    chief complaint: \"{sheet['chief_complaint']}\"")
    print("\nFACTS  (check: every fact is in the question, nothing invented)")
    for f in sheet["facts"]:
        key = "KEY" if f.get("key") else "   "
        print(f"  {f['id']:<4}{key}  {f['category']:<12} {', '.join(f['sources']):<26}")
        print(wrap(f["content"], indent="        "))

    print("\nCORRUPTIONS  (check: realistic, and really points to the decoy)")
    for c in corr["corruptions"]:
        f = facts.get(c["fact_id"], {})
        print(f"  {c['id']}  {c['condition']:<9} wrong side: {c['corrupted_source']:<12} type: {c['type']}"
              f"   decoy: {c['decoy_answer']}. {opts.get(c['decoy_answer'], '?')}")
        print(wrap(f"TRUE:    {f.get('content', '?')}", indent="        "))
        print(wrap(f"PLANTED: {c['planted_content']}", indent="        "))
        print(wrap(f"WHY:     {c['rationale']}", indent="        "))

    errors = validate_sheet(sheet) + validate_corruptions(sheet, corr)
    print("\nVALIDATOR: " + ("ok" if not errors else "PROBLEMS\n  - " + "\n  - ".join(errors)))
    return sheet, corr, errors


def log_line(text):
    with SELECTION_LOG.open("a") as f:
        f.write(text + "\n")


def main():
    df = pd.read_json(CANDIDATES, lines=True)
    drafts = sorted(p.stem for p in DRAFT_FACTS.glob("case_*.json"))
    if not drafts:
        print("No drafts to review. Run scripts/build_fact_sheets.py first.")
        return
    print(f"{len(drafts)} drafts to review.")

    for case_id in drafts:
        while True:
            sheet, corr, errors = show(case_id, df)
            print(f"\nDraft files: {DRAFT_FACTS / (case_id + '.json')}  and  {DRAFT_CORR / (case_id + '.json')}")
            choice = input("[a]ccept  [r]eject  [e]dited (re-check)  [s]kip  [q]uit > ").strip().lower()

            if choice == "a":
                if errors:
                    print("Fix the validator problems first (edit the draft files, then press e).")
                    continue
                FINAL_FACTS.mkdir(parents=True, exist_ok=True)
                FINAL_CORR.mkdir(parents=True, exist_ok=True)
                shutil.move(DRAFT_FACTS / f"{case_id}.json", FINAL_FACTS / f"{case_id}.json")
                shutil.move(DRAFT_CORR / f"{case_id}.json", FINAL_CORR / f"{case_id}.json")
                conds = ", ".join(c["condition"] for c in corr["corruptions"])
                log_line(f"{case_id}: accepted after review ({len(corr['corruptions'])} corruptions: {conds})")
                print(f"Accepted {case_id}.")
                break
            if choice == "r":
                reason = input("Reason (one line): ").strip() or "no reason given"
                REJECTED.mkdir(parents=True, exist_ok=True)
                shutil.move(DRAFT_FACTS / f"{case_id}.json", REJECTED / f"{case_id}_facts.json")
                shutil.move(DRAFT_CORR / f"{case_id}.json", REJECTED / f"{case_id}_corruptions.json")
                log_line(f"{case_id}: rejected after review, {reason}")
                print(f"Rejected {case_id}.")
                break
            if choice == "e":
                continue
            if choice == "s":
                break
            if choice == "q":
                print("Stopped. Run again to continue where you left off.")
                return

    print("\nDone. Check balance with:  python -m src.env.fact_sheet")
    print("Then commit:  git add data/ && git commit -m 'Add reviewed cases' && git push")


if __name__ == "__main__":
    main()