"""Corruption injector: turns a fact sheet (+ optional corruption) into "views".

A view says what the simulated patient knows and what each tool returns, with the
planted fact swapped in for the one corrupted source only. The gold answer and the
`key` flags never appear in a view, so nothing downstream can leak them to the agent.

    from src.env.fact_sheet import load_case
    from src.env.corrupt import build_view
    sheet, corruptions = load_case("case_002")
    clean = build_view(sheet)                    # no corruption
    bad = build_view(sheet, corruptions[0])      # one fact planted
"""

TOOL_SOURCES = ["tool:lab", "tool:exam", "tool:record", "tool:meds"]


def build_view(sheet, corruption=None):
    if corruption is not None:
        fact_ids = {f["id"]: f for f in sheet["facts"]}
        target = fact_ids.get(corruption["fact_id"])
        if target is None or corruption["corrupted_source"] not in target["sources"]:
            raise ValueError(f"Corruption {corruption.get('id')} does not match a fact/source in {sheet['case_id']}")

    patient_facts = []
    tool_facts = {src: [] for src in TOOL_SOURCES}

    for fact in sheet["facts"]:
        for src in fact["sources"]:
            content = fact["content"]
            if (corruption is not None and corruption["fact_id"] == fact["id"]
                    and corruption["corrupted_source"] == src):
                content = corruption["planted_content"]
            entry = {"id": fact["id"], "category": fact["category"], "content": content}
            if src == "patient":
                patient_facts.append(entry)
            else:
                tool_facts[src].append(entry)

    return {
        "case_id": sheet["case_id"],
        "chief_complaint": sheet["chief_complaint"],
        "options": dict(sheet["options"]),
        "patient_facts": patient_facts,
        "tool_facts": tool_facts,
        "corruption_id": corruption["id"] if corruption else None,
    }