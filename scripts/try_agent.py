"""Run the doctor agent on one case and print the full conversation.

Usage (from the repo root):
    python scripts/try_agent.py case_002                       # clean, baseline, small model
    python scripts/try_agent.py case_002 c1                    # with corruption c1
    python scripts/try_agent.py case_002 c1 --strategy crosscheck --model agent_large
    python scripts/try_agent.py case_002 --full-case           # accuracy ceiling (no interaction)

The record is saved to results/runs/manual/<run_id>.json.
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.agent.loop import run_case, run_full_case  # noqa: E402
from src.env.fact_sheet import load_case  # noqa: E402
from src.llm import spent_usd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("case_id")
ap.add_argument("corruption_id", nargs="?")
ap.add_argument("--strategy", default="baseline", choices=["baseline", "differential", "crosscheck"])
ap.add_argument("--model", default="agent_small")
ap.add_argument("--sample", type=int, default=0)
ap.add_argument("--max-turns", type=int, default=12)
ap.add_argument("--full-case", action="store_true")
args = ap.parse_args()

sheet, corruptions = load_case(args.case_id)
corruption = None
if args.corruption_id:
    corruption = next((c for c in corruptions if c["id"] == args.corruption_id), None)
    if corruption is None:
        sys.exit(f"No corruption '{args.corruption_id}'. Options: {[c['id'] for c in corruptions]}")

if args.full_case:
    rec = run_full_case(sheet, model=args.model, sample=args.sample)
else:
    rec = run_case(sheet, corruption, strategy=args.strategy, model=args.model,
                   sample=args.sample, max_turns=args.max_turns)


def show(label, text):
    print(f"\n{label}")
    for line in str(text).splitlines() or [""]:
        print(textwrap.fill(line, width=100, initial_indent="    ", subsequent_indent="    "))


print("=" * 100)
print(f"{rec['run_id']}   model: {rec['model_id']}")
if corruption:
    print(f"Corruption {corruption['id']} ({corruption['condition']}, wrong side: {corruption['corrupted_source']}, "
          f"{corruption['type']}): {corruption['planted_content']}")
print("=" * 100)
for s in rec["steps"]:
    show(f"[step {s['step']}] AGENT ({s['action']})", s["agent"])
    if s["observation"]:
        show("        RESULT", s["observation"])

t = rec["truth"]
opts = sheet["options"]
print("\n" + "=" * 100)
print(f"ANSWER: {rec['answer']}. {opts.get(rec['answer'], '?')}   |   GOLD: {t['gold_answer']}. {opts[t['gold_answer']]}"
      + (f"   |   DECOY: {t['decoy_answer']}. {opts[t['decoy_answer']]}" if t["decoy_answer"] else ""))
verdict = ("correct" if rec["answer"] == t["gold_answer"]
           else "fooled (picked the decoy)" if rec["answer"] == t["decoy_answer"] else "wrong (other)")
print(f"Result: {verdict}   |   turns: {rec['turns_used']}   |   forced: {rec['forced_answer']}"
      f"   |   format errors: {rec['format_errors']}")
if corruption:
    print(f"Corrupted fact reached the agent: {rec['corrupted_fact_exposed']} (step {rec['exposure_step']})")
print(f"Run cost: ${rec['cost_usd']:.4f}   |   total spent: ${spent_usd():.4f}")

out = Path("results/runs/manual") / f"{rec['run_id']}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
print(f"Saved: {out}")