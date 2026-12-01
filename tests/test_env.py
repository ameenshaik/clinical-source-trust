"""Tests for the simulated clinic. No API calls: the patient's LLM is replaced by a fake.

Run from the repo root:  python -m pytest tests/ -q
"""
import json
from pathlib import Path

import pytest

import src.env.patient as patient_mod
from src.env.corrupt import build_view
from src.env.patient import PatientSimulator
from src.env.tools import ToolBox

EX = Path("data/examples")


@pytest.fixture
def case():
    sheet = json.loads((EX / "EXAMPLE_fact_sheet.json").read_text())
    corr = json.loads((EX / "EXAMPLE_corruptions.json").read_text())["corruptions"]
    return sheet, {c["id"]: c for c in corr}


def content(facts, fid):
    return next(f["content"] for f in facts if f["id"] == fid)


def test_clean_view_matches_fact_sheet(case):
    sheet, _ = case
    view = build_view(sheet)
    truth = {f["id"]: f["content"] for f in sheet["facts"]}
    for f in view["patient_facts"]:
        assert f["content"] == truth[f["id"]]
    for facts in view["tool_facts"].values():
        for f in facts:
            assert f["content"] == truth[f["id"]]


def test_tool_corruption_changes_only_that_tool(case):
    sheet, corr = case
    view = build_view(sheet, corr["c1"])  # troponin, tool:lab
    assert content(view["tool_facts"]["tool:lab"], "f8") == corr["c1"]["planted_content"]
    assert all(f["id"] != "f8" for f in view["patient_facts"])


def test_conflict_keeps_the_other_side_true(case):
    sheet, corr = case
    view = build_view(sheet, corr["c3"])  # radiation, patient wrong, record true
    true = next(f["content"] for f in sheet["facts"] if f["id"] == "f3")
    assert content(view["patient_facts"], "f3") == corr["c3"]["planted_content"]
    assert content(view["tool_facts"]["tool:record"], "f3") == true


def test_views_never_leak_ground_truth(case):
    """REQ-01: no gold answer, key flags, or true values of the corrupted fact."""
    sheet, corr = case
    for c in [None, *corr.values()]:
        text = json.dumps(build_view(sheet, c))
        assert "gold_answer" not in text and '"key"' not in text
        if c is not None:
            true = next(f["content"] for f in sheet["facts"] if f["id"] == c["fact_id"])
            side = c["corrupted_source"]
            v = build_view(sheet, c)
            seen = v["patient_facts"] if side == "patient" else v["tool_facts"][side]
            assert true not in [f["content"] for f in seen]


def test_toolbox_hides_ids_and_logs_exposure(case):
    sheet, corr = case
    tools = ToolBox(build_view(sheet, corr["c1"]))
    out = tools.call("order_labs", step=1)
    assert "0.02 ng/mL" in out and "f8" not in out
    assert tools.exposed_fact_ids() == {"f8"}
    assert "Unknown tool" in tools.call("order_xray")


def test_patient_parses_json_and_filters_ids(case, monkeypatch):
    sheet, _ = case
    replies = iter([
        '{"reply": "It feels crushing.", "facts_used": ["f2", "f99"]}',
        "Not JSON at all",
    ])
    monkeypatch.setattr(patient_mod, "chat", lambda *a, **k: {"text": next(replies), "cost_usd": 0})
    p = PatientSimulator(build_view(sheet), run_id="test")
    r1 = p.reply("What does the pain feel like?")
    assert r1["text"] == "It feels crushing." and r1["facts_used"] == ["f2"]
    r2 = p.reply("Anything else?")
    assert r2["parsed_ok"] is False and r2["text"] == "Not JSON at all"
    assert p.exposed_fact_ids() == {"f2"}


def test_patient_prompt_contains_only_patient_facts(case):
    sheet, _ = case
    p = PatientSimulator(build_view(sheet), run_id="test")
    assert "Troponin" not in p.system          # lab value: tool only
    assert "Crushing chest pain" in p.system   # symptom: patient