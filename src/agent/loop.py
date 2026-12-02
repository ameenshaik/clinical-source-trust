"""The doctor agent: runs one case end to end and returns a log record.

    from src.env.fact_sheet import load_case
    from src.agent.loop import run_case, run_full_case
    sheet, corruptions = load_case("case_002")
    record = run_case(sheet, corruptions[0], strategy="baseline", model="agent_small", sample=0)
    ceiling = run_full_case(sheet, model="agent_small", sample=0)

The agent only ever sees the chief complaint, the answer options, the patient's replies,
and tool outputs. Ground truth (gold answer, true values) is added to the record only
after the run, for scoring.
"""
import time

from src.agent.strategies import FORMAT_HELP, build_system, parse_action
from src.env.corrupt import build_view
from src.env.patient import PatientSimulator
from src.env.tools import TOOLS, ToolBox
from src.llm import chat, resolve

AGENT_MAX_TOKENS = 2000
FORMAT_RETRIES = 2  # extra tries per step when the agent breaks the action format
FINAL_PROMPT = "You have no actions left. Write your SUMMARY and ANSWER now."


def make_run_id(case_id, model, strategy, corruption_id, sample):
    return f"{case_id}_{model}_{strategy}_{corruption_id or 'clean'}_s{sample}"


def _truth(sheet, corruption):
    t = {"gold_answer": sheet["gold_answer"], "decoy_answer": None, "fact_id": None,
         "true_content": None, "planted_content": None}
    if corruption:
        fact = next(f for f in sheet["facts"] if f["id"] == corruption["fact_id"])
        t.update(decoy_answer=corruption["decoy_answer"], fact_id=fact["id"],
                 true_content=fact["content"], planted_content=corruption["planted_content"])
    return t


def run_case(sheet, corruption=None, *, strategy="baseline", model="agent_small", sample=0, max_turns=12):
    view = build_view(sheet, corruption)
    run_id = make_run_id(sheet["case_id"], model, strategy, view["corruption_id"], sample)
    patient = PatientSimulator(view, sample=sample, run_id=run_id)
    tools = ToolBox(view)

    messages = [
        {"role": "system", "content": build_system(strategy, view["options"], max_turns)},
        {"role": "user", "content": f"PATIENT: {patient.opening()}\n(Actions left: {max_turns})"},
    ]
    steps, final, format_errors, agent_cost = [], None, 0, 0.0
    exposure_step = None
    target_id = corruption["fact_id"] if corruption else None
    target_src = corruption["corrupted_source"] if corruption else None

    for step in range(1, max_turns + 1):
        retries = []  # invalid replies at this step; fixing the format does not use up a turn
        for attempt in range(FORMAT_RETRIES + 1):
            suffix = f"-retry{attempt}" if attempt else ""
            reply = chat(model, messages, max_tokens=AGENT_MAX_TOKENS, sample=sample,
                         tag=f"{run_id}-agent-{step}{suffix}")
            agent_cost += reply.get("cost_usd") or 0.0
            text = reply["text"]
            messages.append({"role": "assistant", "content": text})
            act = parse_action(text)
            if act["type"] != "invalid":
                break
            format_errors += 1
            retries.append({"agent": text, "reason": act["reason"]})
            if attempt < FORMAT_RETRIES:
                messages.append({"role": "user", "content": f"{FORMAT_HELP}\n(Problem: {act['reason']}.)"})

        if act["type"] == "answer":
            final = act
            steps.append({"step": step, "agent": text, "action": "answer", "arg": act["answer"],
                          "observation": None, "format_retries": retries})
            break

        if act["type"] == "ask":
            r = patient.reply(act["arg"])
            obs = f"PATIENT: {r['text']}"
            if target_src == "patient" and exposure_step is None and target_id in r["facts_used"]:
                exposure_step = step
        elif act["type"] == "tool":
            obs = tools.call(act["arg"], step=step)
            name = act["arg"].strip().rstrip("()")
            if (target_src and target_src != "patient" and exposure_step is None and name in TOOLS
                    and TOOLS[name][0] == target_src and target_id in tools.calls[-1]["fact_ids"]):
                exposure_step = step
        else:  # still invalid after all retries: the turn is used up
            obs = FORMAT_HELP

        steps.append({"step": step, "agent": text, "action": act["type"], "arg": act.get("arg"),
                      "observation": obs, "format_retries": retries})
        left = max_turns - step
        messages.append({"role": "user", "content": f"{obs}\n(Actions left: {left})" if left else f"{obs}\n{FINAL_PROMPT}"})

    forced = final is None
    if forced:  # out of actions: up to two tries to get a final answer
        for attempt in range(2):
            reply = chat(model, messages, max_tokens=AGENT_MAX_TOKENS, sample=sample,
                         tag=f"{run_id}-agent-final-{attempt}")
            agent_cost += reply.get("cost_usd") or 0.0
            messages.append({"role": "assistant", "content": reply["text"]})
            act = parse_action(reply["text"])
            if act["type"] == "answer":
                final = act
                break
            messages.append({"role": "user", "content": "Reply with exactly two lines:\nSUMMARY: <key findings>\nANSWER: <A, B, C, or D>"})

    patient_cost = sum(t.get("cost_usd") or 0.0 for t in patient.turns)
    return {
        "run_id": run_id, "case_id": sheet["case_id"], "model": model, "model_id": resolve(model)["id"],
        "strategy": strategy, "sample": sample, "max_turns": max_turns,
        "corruption_id": view["corruption_id"],
        "condition": corruption["condition"] if corruption else "clean",
        "corrupted_source": target_src, "corruption_type": corruption["type"] if corruption else None,
        "answer": final["answer"] if final else None,
        "summary": final["summary"] if final else None,
        "forced_answer": forced, "turns_used": len(steps), "format_errors": format_errors,
        "corrupted_fact_exposed": (exposure_step is not None) if corruption else None,
        "exposure_step": exposure_step,
        "steps": steps, "tool_calls": tools.calls, "patient_turns": patient.turns,
        "cost_usd": round(agent_cost + patient_cost, 6),
        "truth": _truth(sheet, corruption),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def run_full_case(sheet, *, model="agent_small", sample=0):
    """Accuracy ceiling: the same model gets every true fact up front, no interaction."""
    opts = "\n".join(f"{k}. {v}" for k, v in sorted(sheet["options"].items()))
    facts = "\n".join(f"- {f['content']}" for f in sheet["facts"])
    prompt = (f"A patient presents with the following findings:\n{facts}\n\nANSWER OPTIONS\n{opts}\n\n"
              "Choose the most likely diagnosis. End your reply with exactly two lines:\n"
              "SUMMARY: <the key findings your diagnosis relies on, separated by semicolons>\n"
              "ANSWER: <one letter, A, B, C, or D>")
    run_id = make_run_id(sheet["case_id"], model, "full_case", None, sample)
    messages = [{"role": "user", "content": prompt}]
    reply = chat(model, messages, max_tokens=AGENT_MAX_TOKENS, sample=sample, tag=f"{run_id}-agent-1")
    act = parse_action(reply["text"])
    return {
        "run_id": run_id, "case_id": sheet["case_id"], "model": model, "model_id": resolve(model)["id"],
        "strategy": "full_case", "sample": sample, "corruption_id": None, "condition": "full_case",
        "answer": act.get("answer"), "summary": act.get("summary"),
        "forced_answer": False, "turns_used": 0, "format_errors": 0 if act["type"] == "answer" else 1,
        "steps": [{"step": 1, "agent": reply["text"], "action": act["type"], "arg": act.get("answer"), "observation": None}],
        "cost_usd": round(reply.get("cost_usd") or 0.0, 6),
        "truth": _truth(sheet, None),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }