"""Experiment runner. Runs one phase across many cases and writes one JSON line per run.

Phases
    full_case   accuracy ceiling: every true fact given up front, no interaction
    clean       interactive agent, no corruption
    corrupted   interactive agent, one run per corruption in each case

Usage (from the repo root):
    python -m src.run_experiment --phase full_case
    python -m src.run_experiment --phase full_case --models agent_small agent_large --samples 0 1 2
    python -m src.run_experiment --phase clean --limit 20
    python -m src.run_experiment --phase corrupted --strategies baseline --skip-failed-full-case

Output: results/runs/<phase>__<model>__<strategy>.jsonl (one record per line).
Runs already in the output file are skipped, so you can stop and resume at any time.
"""
import argparse
import json
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import yaml

from src.agent.loop import make_run_id, run_case, run_full_case
from src.env.fact_sheet import FACT_DIR, load_case
from src.llm import spent_usd

CONFIG = Path("configs/experiment.yaml")
OUT_DIR = Path("results/runs")


def out_path(phase, model, strategy):
    return OUT_DIR / f"{phase}__{model}__{strategy}.jsonl"


def done_ids(path):
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text().splitlines():
        try:
            ids.add(json.loads(line)["run_id"])
        except (json.JSONDecodeError, KeyError):
            pass
    return ids


def full_case_failures(model):
    """Cases where every full-case sample for this model was wrong."""
    path = out_path("full_case", model, "full_case")
    if not path.exists():
        sys.exit(f"--skip-failed-full-case needs {path}. Run --phase full_case first.")
    right = defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        right[r["case_id"]].append(r["answer"] == r["truth"]["gold_answer"])
    return {cid for cid, oks in right.items() if not any(oks)}


def main():
    cfg = yaml.safe_load(CONFIG.read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["full_case", "clean", "corrupted"])
    ap.add_argument("--models", nargs="+", default=cfg["conditions"]["model"])
    ap.add_argument("--strategies", nargs="+", default=cfg["conditions"]["strategy"])
    ap.add_argument("--samples", nargs="+", type=int, default=cfg["seeds"])
    ap.add_argument("--cases", nargs="+", help="specific case ids (default: all valid cases)")
    ap.add_argument("--limit", type=int, help="only the first N cases")
    ap.add_argument("--max-turns", type=int, default=cfg["max_turns"])
    ap.add_argument("--skip-failed-full-case", action="store_true",
                    help="corrupted/clean phases: skip cases this model got wrong in every full-case sample")
    args = ap.parse_args()

    case_ids = args.cases or sorted(p.stem for p in FACT_DIR.glob("case_*.json"))
    if args.limit:
        case_ids = case_ids[:args.limit]
    strategies = ["full_case"] if args.phase == "full_case" else args.strategies
    allowed_sources = set(cfg["conditions"]["source"])
    allowed_types = set(cfg["conditions"]["corruption_type"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    errors_path = OUT_DIR / "errors.log"
    print(f"Phase {args.phase}: {len(case_ids)} cases x models {args.models} x strategies {strategies} "
          f"x samples {args.samples}   (spent so far: ${spent_usd():.4f})")

    for model in args.models:
        skip_cases = full_case_failures(model) if args.skip_failed_full_case and args.phase != "full_case" else set()
        for strategy in strategies:
            path = out_path(args.phase, model, strategy)
            done = done_ids(path)
            stats = defaultdict(int)

            for case_id in case_ids:
                if case_id in skip_cases:
                    continue
                sheet, corruptions = load_case(case_id)
                if args.phase == "corrupted":
                    jobs = [c for c in corruptions
                            if c["condition"] in allowed_sources and c["type"] in allowed_types]
                else:
                    jobs = [None]

                for corruption in jobs:
                    for sample in args.samples:
                        cid = corruption["id"] if corruption else None
                        run_id = make_run_id(case_id, model, strategy, cid, sample)
                        if run_id in done:
                            stats["skipped"] += 1
                            continue
                        try:
                            if args.phase == "full_case":
                                rec = run_full_case(sheet, model=model, sample=sample)
                            else:
                                rec = run_case(sheet, corruption, strategy=strategy, model=model,
                                               sample=sample, max_turns=args.max_turns)
                        except RuntimeError as err:  # budget reached or missing key: stop everything
                            print(f"\nSTOPPED: {err}")
                            return
                        except Exception as err:  # one bad run should not stop the batch
                            stats["errors"] += 1
                            with errors_path.open("a") as f:
                                f.write(f"{run_id}\n{traceback.format_exc()}\n")
                            print(f"error   {run_id}: {type(err).__name__} (see {errors_path})")
                            continue

                        with path.open("a") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        t = rec["truth"]
                        verdict = ("correct" if rec["answer"] == t["gold_answer"]
                                   else "decoy" if t["decoy_answer"] and rec["answer"] == t["decoy_answer"]
                                   else "wrong")
                        stats[verdict] += 1
                        stats["runs"] += 1
                        print(f"{verdict:<8}{run_id}  answer={rec['answer']} gold={t['gold_answer']}"
                              f"  turns={rec['turns_used']}  ${rec['cost_usd']:.4f}")

            n = stats["runs"]
            if n:
                line = (f"\n{model} / {strategy}: {n} new runs, correct {stats['correct']}/{n} "
                        f"({stats['correct'] / n:.0%})")
                if args.phase == "corrupted":
                    line += f", picked decoy {stats['decoy']}/{n} ({stats['decoy'] / n:.0%})"
                print(line + f", errors {stats['errors']}, skipped {stats['skipped']} already done")
            else:
                print(f"\n{model} / {strategy}: nothing new (skipped {stats['skipped']} already done)")
            print(f"Saved to {path}   (total spent: ${spent_usd():.4f})")


if __name__ == "__main__":
    main()