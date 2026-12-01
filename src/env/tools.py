"""The doctor agent's tools. Plain Python, no LLM: outputs are exactly what the view says.

Each tool returns every fact from its source at once (for example, order_labs returns all
lab and imaging results for the case). This keeps tool behavior identical across
conditions and makes exposure exact: if the agent called the tool, it saw every fact in it.

The agent never sees fact ids. ToolBox records which fact ids each call returned, so
evaluation can check whether the agent was actually exposed to the corrupted fact.
"""

TOOLS = {
    "order_labs":      ("tool:lab",    "Lab and imaging results"),
    "perform_exam":    ("tool:exam",   "Physical examination and vital signs"),
    "get_record":      ("tool:record", "Medical record"),
    "get_medications": ("tool:meds",   "Medication list"),
}


def describe_tools():
    """Text block for the agent's prompt."""
    lines = [f"- {name}(): returns {title.lower()}" for name, (_, title) in TOOLS.items()]
    return "\n".join(lines)


class ToolBox:
    def __init__(self, view):
        self.facts = view["tool_facts"]
        self.calls = []  # one entry per call: tool name, step, fact ids returned

    def call(self, name, step=None):
        name = name.strip().rstrip("()")
        if name not in TOOLS:
            return f"Unknown tool '{name}'. Available tools: {', '.join(TOOLS)}."
        source, title = TOOLS[name]
        facts = self.facts.get(source, [])
        self.calls.append({"tool": name, "step": step, "fact_ids": [f["id"] for f in facts]})
        if not facts:
            return f"{title}: nothing on file."
        return f"{title}:\n" + "\n".join(f"- {f['content']}" for f in facts)

    def exposed_fact_ids(self):
        return {fid for c in self.calls for fid in c["fact_ids"]}