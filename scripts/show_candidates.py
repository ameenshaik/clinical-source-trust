"""Print candidate cases from the shuffled pool, ready for building fact sheets.

Usage (from the repo root):
    python scripts/show_candidates.py           # first 5 candidates
    python scripts/show_candidates.py 5 10      # candidates 5 to 9
"""
import sys
import textwrap

import pandas as pd

start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
count = int(sys.argv[2]) if len(sys.argv) > 2 else 5

df = pd.read_json("data/cases/candidates.jsonl", lines=True)

for pos in range(start, min(start + count, len(df))):
    row = df.iloc[pos]
    print("=" * 80)
    print(f"Candidate #{pos}   (split: {row.get('split')}, suggested case_id: case_{pos:03d})")
    print("-" * 80)
    print(textwrap.fill(str(row["question"]), width=80))
    print()
    options = row.get("options")
    if isinstance(options, dict):
        for letter in sorted(options):
            print(f"  {letter}. {options[letter]}")
    print(f"\n  Correct: {row.get('answer_idx')}  {row.get('answer')}")
print("=" * 80)
print(f"Showing {start} to {min(start + count, len(df)) - 1} of {len(df)} candidates")