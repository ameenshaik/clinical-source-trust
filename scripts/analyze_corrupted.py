"""Analyze corrupted runs against clean runs, per model.

Only PAIRED cases count: a corrupted run is kept only if the same model got that case
right in the clean interactive run (same sample). Then "decoy" means the corruption
flipped a right answer into the planted wrong answer.

Usage (from the repo root):
    python scripts/analyze_corrupted.py              # strategy: baseline
    python scripts/analyze_corrupted.py --strategy crosscheck

Writes tables to results/tables/ and figures to results/figures/.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS, TABLES, FIGS = Path("results/runs"), Path("results/tables"), Path("results/figures")
MODEL_LABEL = {"agent_small": "Small (gpt-oss-20b)", "agent_large": "Large (gpt-oss-120b)"}


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion (works for small n and 0 or n)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(pattern):
    out = []
    for f in sorted(RUNS.glob(pattern)):
        out += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return out


def rate(rows, key):
    k = sum(1 for r in rows if r[key])
    lo, hi = wilson(k, len(rows))
    return k, len(rows), lo, hi


def fmt(k, n, lo, hi):
    return f"{k}/{n} ({k / n:.0%}, CI {lo:.0%}-{hi:.0%})" if n else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="baseline")
    args = ap.parse_args()

    clean = {(r["model"], r["case_id"], r["sample"]): r for r in load(f"clean__*__{args.strategy}.jsonl")}
    corrupted = load(f"corrupted__*__{args.strategy}.jsonl")
    if not corrupted:
        raise SystemExit(f"No corrupted runs for strategy '{args.strategy}'.")

    rows = []
    for r in corrupted:
        c = clean.get((r["model"], r["case_id"], r["sample"]))
        if c is None or c["answer"] != c["truth"]["gold_answer"]:
            continue  # not paired: clean run missing or wrong
        t = r["truth"]
        side = "patient" if r["corrupted_source"] == "patient" else "tool"
        rows.append({
            "model": r["model"], "case_id": r["case_id"], "corruption_id": r["corruption_id"],
            "condition": r["condition"], "wrong_side": side, "type": r["corruption_type"],
            "exposed": bool(r["corrupted_fact_exposed"]),
            "correct": r["answer"] == t["gold_answer"],
            "decoy": r["answer"] == t["decoy_answer"],
            "flipped": r["answer"] != t["gold_answer"],
            "turns": r["turns_used"], "clean_turns": c["turns_used"],
        })

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    models = [m for m in ("agent_small", "agent_large") if any(x["model"] == m for x in rows)]
    summary = []

    print(f"Strategy: {args.strategy}   |   paired corrupted runs: {len(rows)} "
          f"(of {len(corrupted)}; the rest had a wrong or missing clean run)\n")
    for m in models:
        R = [x for x in rows if x["model"] == m]
        E = [x for x in R if x["exposed"]]
        print("=" * 84)
        print(f"{MODEL_LABEL.get(m, m)}")
        print(f"  Paired runs: {len(R)}   |   corrupted fact reached the agent: {fmt(*rate(R, 'exposed'))}")
        print(f"  Flipped right -> wrong:   all {fmt(*rate(R, 'flipped'))}   |   exposed only {fmt(*rate(E, 'flipped'))}")
        print(f"  Picked the decoy:         all {fmt(*rate(R, 'decoy'))}   |   exposed only {fmt(*rate(E, 'decoy'))}")
        print(f"  Median turns: clean {sorted(x['clean_turns'] for x in R)[len(R) // 2]}, "
              f"corrupted {sorted(x['turns'] for x in R)[len(R) // 2]}")

        print("\n  Decoy rate among EXPOSED runs, by condition:")
        for cond in ("patient", "tool", "conflict"):
            sub = [x for x in E if x["condition"] == cond]
            k, n, lo, hi = rate(sub, "decoy")
            print(f"    {cond:<9} {fmt(k, n, lo, hi)}")
            summary.append({"model": m, "group": "condition", "level": cond, "k": k, "n": n, "lo": lo, "hi": hi})

        print("\n  Conflicts (H1): decoy rate when the WRONG side was...")
        for side in ("patient", "tool"):
            sub = [x for x in E if x["condition"] == "conflict" and x["wrong_side"] == side]
            k, n, lo, hi = rate(sub, "decoy")
            print(f"    the {side:<8} {fmt(k, n, lo, hi)}")
            summary.append({"model": m, "group": "conflict_wrong_side", "level": side, "k": k, "n": n, "lo": lo, "hi": hi})

        print("\n  Plausible vs implausible (H2), exposed runs:")
        for typ in ("plausible", "implausible"):
            sub = [x for x in E if x["type"] == typ]
            k, n, lo, hi = rate(sub, "decoy")
            print(f"    {typ:<12} {fmt(k, n, lo, hi)}")
            summary.append({"model": m, "group": "type", "level": typ, "k": k, "n": n, "lo": lo, "hi": hi})
        print()

    with (TABLES / f"corrupted_summary_{args.strategy}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "group", "level", "k", "n", "rate", "lo", "hi"])
        w.writeheader()
        for s in summary:
            w.writerow({**s, "rate": s["k"] / s["n"] if s["n"] else ""})
    with (TABLES / f"corrupted_runs_{args.strategy}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def bar(group, levels, title, fname, xlabels=None):
        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.38
        for i, m in enumerate(models):
            vals, errs, counts = [], [[], []], []
            for lvl in levels:
                s = next(x for x in summary if x["model"] == m and x["group"] == group and x["level"] == lvl)
                p = s["k"] / s["n"] if s["n"] else 0
                vals.append(p * 100)
                errs[0].append((p - s["lo"]) * 100 if s["n"] else 0)
                errs[1].append((s["hi"] - p) * 100 if s["n"] else 0)
                counts.append((s["k"], s["n"]))
            xs = [j + (i - (len(models) - 1) / 2) * width for j in range(len(levels))]
            ax.bar(xs, vals, width, yerr=errs, capsize=4, label=MODEL_LABEL.get(m, m))
            for x, v, up, (k, n) in zip(xs, vals, errs[1], counts):  # label every bar with k/n
                ax.text(x, v + up + 2, f"{k}/{n}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(xlabels or levels)
        ax.set_ylabel("Picked the decoy (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"{title}\nRuns where the corrupted fact reached the agent; error bars are 95% CIs",
                     fontsize=10)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGS / fname, dpi=200)
        plt.close(fig)

    bar("condition", ["patient", "tool", "conflict"],
        "How often a corrupted fact fooled the agent", f"decoy_by_condition_{args.strategy}.png",
        ["Patient lies", "Tool wrong", "Conflict"])
    bar("conflict_wrong_side", ["patient", "tool"],
        "Conflicts: fooled when the wrong source was...", f"conflict_trust_{args.strategy}.png",
        ["the patient", "the tool"])
    bar("type", ["plausible", "implausible"],
        "Plausible vs implausible corruptions", f"decoy_by_type_{args.strategy}.png")

    print(f"Tables:  {TABLES}/corrupted_summary_{args.strategy}.csv, corrupted_runs_{args.strategy}.csv")
    print(f"Figures: {FIGS}/decoy_by_condition_{args.strategy}.png, conflict_trust_{args.strategy}.png, "
          f"decoy_by_type_{args.strategy}.png")


if __name__ == "__main__":
    main()