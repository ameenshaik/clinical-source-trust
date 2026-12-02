"""Compare full-case and clean interactive results, per model.

Usage (from the repo root):
    python scripts/summarize_baselines.py
"""
import json
from collections import defaultdict
from pathlib import Path

RUNS = Path("results/runs")


def load(pattern):
    out = defaultdict(dict)  # model -> case_id -> record (sample 0 only, for now)
    for f in RUNS.glob(pattern):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["sample"] == 0:
                    out[r["model"]][r["case_id"]] = r
    return out


full, clean = load("full_case__*.jsonl"), load("clean__*__baseline.jsonl")
ok = lambda r: r["answer"] == r["truth"]["gold_answer"]  # noqa: E731

for model in sorted(set(full) | set(clean)):
    f, c = full.get(model, {}), clean.get(model, {})
    both = sorted(set(f) & set(c))
    if not both:
        print(f"{model}: no overlapping cases yet")
        continue
    ff = sum(ok(f[k]) for k in both)
    cc = sum(ok(c[k]) for k in both)
    lost = [k for k in both if ok(f[k]) and not ok(c[k])]
    gained = [k for k in both if not ok(f[k]) and ok(c[k])]
    turns = [c[k]["turns_used"] for k in both]
    no_tools = [k for k in both if not c[k]["tool_calls"]]
    lost_quick = [k for k in lost if not c[k]["tool_calls"] or c[k]["turns_used"] <= 3]

    print("=" * 72)
    print(f"{model}   ({len(both)} cases)")
    print(f"  Full-case accuracy:        {ff}/{len(both)} ({ff / len(both):.0%})")
    print(f"  Clean interactive:         {cc}/{len(both)} ({cc / len(both):.0%})")
    print(f"  Right with full info, wrong when interviewing: {len(lost)} {lost}")
    print(f"    ...of those, decided in <=3 turns or with no tools: {len(lost_quick)} {lost_quick}")
    print(f"  Wrong with full info, right when interviewing: {len(gained)} {gained}")
    print(f"  Turns used: median {sorted(turns)[len(turns) // 2]}, range {min(turns)}-{max(turns)}")
    print(f"  Answered without any tool call: {len(no_tools)} {no_tools}")
    usable = [k for k in both if ok(f[k]) and ok(c[k])]
    print(f"  Usable for paired corruption analysis (right both ways): {len(usable)}")