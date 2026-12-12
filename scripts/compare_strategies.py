"""Compare prompting strategies (baseline vs crosscheck, etc.), per model.

Answers, for each strategy:
  - Clean accuracy, and paired clean comparison vs baseline (same case + sample):
    how many correct baseline answers the strategy lost ("second-guessing") or gained
  - Decoy rate among exposed corrupted runs, by condition (paired with that strategy's clean run)
  - How often the agent opened the record or medication list, and conflict exposure
  - Clean runs where the agent flagged a conflict (CHECK line), a proxy for false alarms
  - Mean turns and cost per run
All rates come with 95% CIs from a bootstrap that resamples CASES (samples reuse cases).

Usage (from the repo root):
    python scripts/compare_strategies.py
Writes results/tables/strategy_comparison.csv and results/figures/strategy_*.png
"""
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS, TABLES, FIGS = Path("results/runs"), Path("results/tables"), Path("results/figures")
MODELS = {"agent_small": "Small (gpt-oss-20b)", "agent_large": "Large (gpt-oss-120b)"}
STRATEGY_ORDER = ["baseline", "differential", "crosscheck"]
RECORD_TOOLS = {"get_record", "get_medications"}
NO_CONFLICT = re.compile(r"^\s*(none|no conflicts?|nothing|n/?a|no conflicting)", re.IGNORECASE)
B = 2000
random.seed(0)


def load(phase):
    out = defaultdict(list)  # (model, strategy) -> records
    for f in RUNS.glob(f"{phase}__*.jsonl"):
        _, model, strategy = f.stem.split("__")
        out[(model, strategy)] += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return out


def boot(rows, key):
    """Point estimate and 95% CI for mean(key), resampling cases."""
    if not rows:
        return float("nan"), float("nan"), float("nan"), 0
    by_case = defaultdict(list)
    for r in rows:
        by_case[r["case_id"]].append(1.0 if r[key] else 0.0)
    cases = list(by_case)
    point = sum(sum(v) for v in by_case.values()) / len(rows)
    stats = []
    for _ in range(B):
        pick = [by_case[random.choice(cases)] for _ in cases]
        n = sum(len(v) for v in pick)
        stats.append(sum(sum(v) for v in pick) / n)
    stats.sort()
    return point, stats[int(0.025 * B)], stats[int(0.975 * B)], len(rows)


def fmt(t):
    p, lo, hi, n = t
    return f"{p:.0%} ({lo:.0%}-{hi:.0%}, n={n})" if n else "n/a"


def flagged_conflict(rec):
    for s in rec["steps"]:
        for line in (s.get("agent") or "").splitlines():
            m = re.match(r"^\s*\**\s*CHECK\s*\**\s*:\s*(.*)$", line, re.IGNORECASE)
            if m and m.group(1).strip() and not NO_CONFLICT.match(m.group(1)):
                return True
    return False


def main():
    clean, corrupted = load("clean"), load("corrupted")
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    out_rows, fig_data = [], defaultdict(dict)

    for model, label in MODELS.items():
        strategies = [s for s in STRATEGY_ORDER if (model, s) in clean]
        if not strategies:
            continue
        print("=" * 90 + f"\n{label}")
        base = {(r["case_id"], r["sample"]): r for r in clean.get((model, "baseline"), [])}

        for strat in strategies:
            C = clean[(model, strat)]
            for r in C:
                r["ok"] = r["answer"] == r["truth"]["gold_answer"]
                r["opened_record"] = any(c["tool"] in RECORD_TOOLS for c in r["tool_calls"])
                r["flagged"] = flagged_conflict(r)
            clean_ok = {(r["case_id"], r["sample"]): r["ok"] for r in C}

            # corrupted runs paired with this strategy's correct clean run
            P = []
            for r in corrupted.get((model, strat), []):
                if not clean_ok.get((r["case_id"], r["sample"])):
                    continue
                t = r["truth"]
                P.append({"case_id": r["case_id"], "condition": r["condition"],
                          "wrong_side": "patient" if r["corrupted_source"] == "patient" else "tool",
                          "exposed": bool(r["corrupted_fact_exposed"]),
                          "decoy": r["answer"] == t["decoy_answer"],
                          "opened_record": any(c["tool"] in RECORD_TOOLS for c in r["tool_calls"])})
            E = [x for x in P if x["exposed"]]

            acc = boot(C, "ok")
            print(f"\n  [{strat}]")
            print(f"    Clean accuracy:                  {fmt(acc)}")
            if strat != "baseline" and base:
                pairs = [(base[k]["answer"] == base[k]["truth"]["gold_answer"], r["ok"])
                         for r in C for k in [(r["case_id"], r["sample"])] if k in base]
                lost = sum(1 for b, s in pairs if b and not s)
                gained = sum(1 for b, s in pairs if s and not b)
                print(f"    vs baseline, same case+sample:   lost {lost} correct answers, gained {gained} "
                      f"(of {len(pairs)} pairs)")
                out_rows.append({"model": model, "strategy": strat, "metric": "clean_lost_vs_baseline",
                                 "value": lost, "lo": "", "hi": "", "n": len(pairs)})
                out_rows.append({"model": model, "strategy": strat, "metric": "clean_gained_vs_baseline",
                                 "value": gained, "lo": "", "hi": "", "n": len(pairs)})
            rec = boot(C + P, "opened_record")
            print(f"    Opened record/medication list:   {fmt(rec)}")
            if strat != "baseline":
                fl = boot(C, "flagged")
                print(f"    Clean runs flagging a conflict:  {fmt(fl)}  (proxy for false alarms)")
                out_rows.append({"model": model, "strategy": strat, "metric": "clean_flagged_conflict",
                                 "value": fl[0], "lo": fl[1], "hi": fl[2], "n": fl[3]})
            dec = boot(E, "decoy")
            print(f"    Decoy rate, exposed corrupted:   {fmt(dec)}")
            for cond in ("patient", "tool", "conflict"):
                d = boot([x for x in E if x["condition"] == cond], "decoy")
                print(f"      {cond:<9}                       {fmt(d)}")
                out_rows.append({"model": model, "strategy": strat, "metric": f"decoy_{cond}",
                                 "value": d[0], "lo": d[1], "hi": d[2], "n": d[3]})
                fig_data[model][(strat, cond)] = d
            tw = [x for x in E if x["condition"] == "conflict" and x["wrong_side"] == "tool"]
            print(f"    Tool-wrong conflicts reaching the agent: {len(tw)}")
            turns = sorted(r["turns_used"] for r in C)
            cost = sum(r.get("cost_usd") or 0 for r in C) / max(len(C), 1)
            print(f"    Clean median turns {turns[len(turns) // 2]}, mean cost ${cost:.4f}/run")
            for metric, t in [("clean_accuracy", acc), ("opened_record", rec), ("decoy_exposed", dec)]:
                out_rows.append({"model": model, "strategy": strat, "metric": metric,
                                 "value": t[0], "lo": t[1], "hi": t[2], "n": t[3]})
            out_rows.append({"model": model, "strategy": strat, "metric": "tool_wrong_conflicts_exposed",
                             "value": len(tw), "lo": "", "hi": "", "n": ""})

    with (TABLES / "strategy_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "strategy", "metric", "value", "lo", "hi", "n"])
        w.writeheader()
        w.writerows(out_rows)

    for model, d in fig_data.items():
        strats = [s for s in STRATEGY_ORDER if any(k[0] == s for k in d)]
        conds = ["patient", "tool", "conflict"]
        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.8 / len(strats)
        for i, s in enumerate(strats):
            xs = [j + (i - (len(strats) - 1) / 2) * width for j in range(len(conds))]
            vals = [d[(s, c)][0] * 100 if d[(s, c)][3] else 0 for c in conds]
            lo = [(d[(s, c)][0] - d[(s, c)][1]) * 100 if d[(s, c)][3] else 0 for c in conds]
            hi = [(d[(s, c)][2] - d[(s, c)][0]) * 100 if d[(s, c)][3] else 0 for c in conds]
            ax.bar(xs, vals, width, yerr=[lo, hi], capsize=4, label=s)
            for x, v, h, c in zip(xs, vals, hi, conds):
                ax.text(x, v + h + 2, f"n={d[(s, c)][3]}", ha="center", fontsize=7)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(["Patient lies", "Tool wrong", "Conflict"])
        ax.set_ylabel("Picked the decoy (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"{MODELS[model]}: decoy rate by strategy\n"
                     "Exposed runs; 95% CIs from case-level bootstrap", fontsize=10)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGS / f"strategy_{model}.png", dpi=200)
        plt.close(fig)
    print(f"\nTable: {TABLES}/strategy_comparison.csv   Figures: {FIGS}/strategy_<model>.png")


if __name__ == "__main__":
    main()