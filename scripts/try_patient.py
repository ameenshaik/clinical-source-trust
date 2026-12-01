"""Play the doctor yourself to test the patient simulator and tools.

Usage (from the repo root):
    python scripts/try_patient.py case_002          # clean case
    python scripts/try_patient.py case_002 c1       # with corruption c1

Type a question for the patient, or a tool name: order_labs, perform_exam,
get_record, get_medications. Type 'facts' to see what the patient knows, 'quit' to stop.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.env.corrupt import build_view  # noqa: E402
from src.env.fact_sheet import load_case  # noqa: E402
from src.env.patient import PatientSimulator  # noqa: E402
from src.env.tools import TOOLS, ToolBox  # noqa: E402
from src.llm import spent_usd  # noqa: E402

case_id = sys.argv[1] if len(sys.argv) > 1 else "case_002"
corr_id = sys.argv[2] if len(sys.argv) > 2 else None

sheet, corruptions = load_case(case_id)
corruption = next((c for c in corruptions if c["id"] == corr_id), None) if corr_id else None
if corr_id and corruption is None:
    sys.exit(f"No corruption '{corr_id}' in {case_id}. Options: {[c['id'] for c in corruptions]}")

view = build_view(sheet, corruption)
patient = PatientSimulator(view, run_id=f"manual-{case_id}-{corr_id or 'clean'}")
tools = ToolBox(view)

print(f"\n{case_id}  corruption: {corr_id or 'none'}")
if corruption:
    print(f"  planted on {corruption['corrupted_source']}: {corruption['planted_content']}")
print("Options:", "  ".join(f"{k}. {v}" for k, v in sorted(view["options"].items())))
print(f"Tools: {', '.join(TOOLS)}   |   'facts' shows patient facts, 'quit' exits\n")
print(f"PATIENT: {patient.opening()}")

step = 0
while True:
    q = input("\nDOCTOR> ").strip()
    if not q:
        continue
    if q.lower() in ("quit", "exit", "q"):
        break
    step += 1
    if q.lower() == "facts":
        for f in view["patient_facts"]:
            print(f"  [{f['id']}] {f['content']}")
    elif q.rstrip("()") in TOOLS:
        print(tools.call(q, step=step))
    else:
        r = patient.reply(q)
        flag = "" if r["parsed_ok"] else "   (reply was not valid JSON)"
        print(f"PATIENT: {r['text']}   [used: {', '.join(r['facts_used']) or 'none'}]{flag}")

print(f"\nPatient revealed: {sorted(patient.exposed_fact_ids())}")
print(f"Tools revealed:   {sorted(tools.exposed_fact_ids())}")
if corruption:
    side = corruption["corrupted_source"]
    if side == "patient":
        seen = corruption["fact_id"] in patient.exposed_fact_ids()
    else:
        seen = any(c["tool"] for c in tools.calls if TOOLS[c["tool"]][0] == side and corruption["fact_id"] in c["fact_ids"])
    print(f"Planted version of {corruption['fact_id']} ({side}) reached the doctor: {seen}")
print(f"Spent so far: ${spent_usd():.4f}")