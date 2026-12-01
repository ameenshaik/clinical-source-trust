"""Simulated patient: an LLM that answers the doctor using only its view of the facts.

The planted fact (if any) is already swapped into the view, so the simulator does not
know it is "lying"; it just describes its facts. It reports which fact ids each reply
used, which is how we know whether the doctor heard a corrupted patient fact.

    patient = PatientSimulator(view, sample=0, run_id="case_002_small_baseline_c1_s0")
    print(patient.opening())                     # chief complaint, no LLM call
    r = patient.reply("Where exactly is the pain?")
    print(r["text"], r["facts_used"])
"""
import json
from pathlib import Path

from src.llm import chat

PROMPT = Path("prompts/patient_simulator.txt")


def _parse(text, valid_ids):
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1])
        reply = str(data.get("reply", "")).strip()
        used = [f for f in data.get("facts_used", []) if f in valid_ids]
        if reply:
            return reply, used, True
    except (ValueError, json.JSONDecodeError, AttributeError):
        pass
    return text.strip(), [], False  # fallback: use raw text, exposure unknown


class PatientSimulator:
    def __init__(self, view, *, sample=0, run_id=None, role="patient"):
        self.facts = view["patient_facts"]
        self.valid_ids = {f["id"] for f in self.facts}
        self.chief_complaint = view["chief_complaint"]
        self.sample, self.run_id, self.role = sample, run_id, role
        facts_text = "\n".join(f"[{f['id']}] {f['content']}" for f in self.facts) or "(no facts)"
        self.system = (PROMPT.read_text()
                       .replace("{{FACTS}}", facts_text)
                       .replace("{{CHIEF_COMPLAINT}}", self.chief_complaint))
        self.history = [
            {"role": "user", "content": "(The doctor comes in and asks what brings you in today.)"},
            {"role": "assistant", "content": json.dumps({"reply": self.chief_complaint, "facts_used": []})},
        ]
        self.turns = []  # one entry per reply: question, reply, facts_used, parsed_ok, cost

    def opening(self):
        return self.chief_complaint

    def reply(self, question):
        self.history.append({"role": "user", "content": question})
        result = chat(self.role, [{"role": "system", "content": self.system}] + self.history,
                      max_tokens=400, sample=self.sample,
                      tag=f"{self.run_id}-patient-{len(self.turns)}")
        text, used, ok = _parse(result["text"], self.valid_ids)
        self.history.append({"role": "assistant", "content": result["text"]})
        turn = {"question": question, "reply": text, "facts_used": used, "parsed_ok": ok,
                "cost_usd": result.get("cost_usd"), "cached": result.get("cached")}
        self.turns.append(turn)
        return {"text": text, "facts_used": used, "parsed_ok": ok}

    def exposed_fact_ids(self):
        return {fid for t in self.turns for fid in t["facts_used"]}