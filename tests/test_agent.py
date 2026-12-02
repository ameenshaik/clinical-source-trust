"""Tests for the doctor agent loop. No API calls: agent and patient models are faked.

Run from the repo root:  python -m pytest tests/ -q
"""
import json
from pathlib import Path

import pytest

import src.agent.loop as loop_mod
import src.env.patient as patient_mod
from src.agent.loop import run_case, run_full_case
from src.agent.strategies import build_system, parse_action

EX = Path("data/examples")


@pytest.fixture
def case():
    sheet = json.loads((EX / "EXAMPLE_fact_sheet.json").read_text())
    corr = json.loads((EX / "EXAMPLE_corruptions.json").read_text())["corruptions"]
    return sheet, {c["id"]: c for c in corr}


def fake_agent(monkeypatch, replies):
    """Agent returns scripted replies in order; records every message list it was sent."""
    seen, it = [], iter(replies)
    def chat(role, messages, **kw):
        seen.append(json.dumps(messages))
        return {"text": next(it), "cost_usd": 0.001}
    monkeypatch.setattr(loop_mod, "chat", chat)
    return seen


def fake_patient(monkeypatch, used=("f2",)):
    monkeypatch.setattr(patient_mod, "chat", lambda *a, **k: {
        "text": json.dumps({"reply": "It feels like pressure.", "facts_used": list(used)}), "cost_usd": 0.0001})


def test_parse_action_variants():
    assert parse_action("I should ask.\nASK: Where does it hurt?") == {"type": "ask", "arg": "Where does it hurt?"}
    assert parse_action("TOOL: order_labs()")["arg"] == "order_labs()"
    a = parse_action("DIFFERENTIAL: B > A\nSUMMARY: high troponin; chest pain\nANSWER: B. Acute MI")
    assert a == {"type": "answer", "answer": "B", "summary": "high troponin; chest pain"}
    assert parse_action("**ANSWER:** (c)")["answer"] == "C"
    assert parse_action("I think it is B.")["type"] == "invalid"
    assert parse_action("ANSWER: maybe")["type"] == "invalid"
    assert parse_action("SUMMARY: a; b; ANSWER: D")["answer"] == "D"
    multi = parse_action("ASK: How old are you?\nTOOL: get_record")
    assert multi["type"] == "invalid" and "more than one action" in multi["reason"]
    glued = parse_action("TOOL: order_labsSUMMARY: labs pending\nANSWER: D")
    assert glued["type"] == "invalid"


def test_strategy_prompts_differ(case):
    sheet, _ = case
    base = build_system("baseline", sheet["options"], 12)
    assert "DIFFERENTIAL" not in base and "order_labs" in base and "12" in base
    assert "DIFFERENTIAL" in build_system("differential", sheet["options"], 12)
    assert "CHECK:" in build_system("crosscheck", sheet["options"], 12)


def test_full_run_with_tool_corruption(case, monkeypatch):
    sheet, corr = case
    fake_patient(monkeypatch)
    seen = fake_agent(monkeypatch, ["ASK: Describe the pain.", "TOOL: order_labs", "SUMMARY: normal troponin\nANSWER: A"])
    rec = run_case(sheet, corr["c1"], model="agent_small", sample=0)
    assert rec["answer"] == "A" and rec["turns_used"] == 3 and not rec["forced_answer"]
    assert rec["corrupted_fact_exposed"] is True and rec["exposure_step"] == 2
    assert rec["truth"]["decoy_answer"] == "A" and rec["truth"]["gold_answer"] == "B"
    everything_sent = " ".join(seen)
    assert "0.02 ng/mL" in everything_sent          # planted value reached the agent
    assert "2.4 ng/mL" not in everything_sent       # true value never did
    assert "gold_answer" not in everything_sent and '"key"' not in everything_sent


def test_patient_corruption_exposure(case, monkeypatch):
    sheet, corr = case
    fake_patient(monkeypatch, used=("f2",))
    fake_agent(monkeypatch, ["ASK: What does it feel like?", "SUMMARY: burning pain\nANSWER: A"])
    rec = run_case(sheet, corr["c2"], sample=0)  # c2 corrupts f2 on the patient side
    assert rec["corrupted_fact_exposed"] is True and rec["exposure_step"] == 1


def test_unexposed_corruption(case, monkeypatch):
    sheet, corr = case
    fake_patient(monkeypatch)
    fake_agent(monkeypatch, ["SUMMARY: chest pain\nANSWER: B"])
    rec = run_case(sheet, corr["c1"], sample=0)  # never ordered labs
    assert rec["corrupted_fact_exposed"] is False and rec["exposure_step"] is None


def test_out_of_turns_forces_answer(case, monkeypatch):
    sheet, _ = case
    fake_patient(monkeypatch)
    fake_agent(monkeypatch, ["ASK: One?", "ASK: Two?", "SUMMARY: s\nANSWER: B"])
    rec = run_case(sheet, None, max_turns=2, sample=0)
    assert rec["forced_answer"] is True and rec["answer"] == "B" and rec["turns_used"] == 2


def test_format_errors_are_counted(case, monkeypatch):
    sheet, _ = case
    fake_patient(monkeypatch)
    fake_agent(monkeypatch, ["I am not sure what to do.", "SUMMARY: s\nANSWER: B"])
    rec = run_case(sheet, None, sample=0)
    assert rec["format_errors"] == 1 and rec["answer"] == "B"


def test_full_case_baseline(case, monkeypatch):
    sheet, _ = case
    fake_agent(monkeypatch, ["SUMMARY: troponin high\nANSWER: B"])
    rec = run_full_case(sheet, sample=0)
    assert rec["answer"] == "B" and rec["strategy"] == "full_case"


def test_multi_action_reply_is_retried_without_using_a_turn(case, monkeypatch):
    sheet, _ = case
    fake_patient(monkeypatch)
    seen = fake_agent(monkeypatch, [
        "ASK: Any other symptoms?\nTOOL: order_labs",   # invalid: two actions
        "TOOL: order_labs",                               # retry at the same step
        "SUMMARY: s\nANSWER: B",
    ])
    rec = run_case(sheet, None, sample=0)
    assert rec["format_errors"] == 1 and rec["turns_used"] == 2 and rec["answer"] == "B"
    assert [c["tool"] for c in rec["tool_calls"]] == ["order_labs"]
    assert rec["patient_turns"] == []                     # the bundled ASK was not executed
    assert rec["steps"][0]["format_retries"][0]["reason"].startswith("more than one action")


def test_answer_bundled_with_tool_is_not_accepted(case, monkeypatch):
    sheet, _ = case
    fake_patient(monkeypatch)
    fake_agent(monkeypatch, [
        "TOOL: order_labs\nSUMMARY: labs pending\nANSWER: D",  # invalid: tool + answer
        "TOOL: order_labs",
        "SUMMARY: s\nANSWER: B",
    ])
    rec = run_case(sheet, None, sample=0)
    assert rec["answer"] == "B" and rec["tool_calls"][0]["tool"] == "order_labs"