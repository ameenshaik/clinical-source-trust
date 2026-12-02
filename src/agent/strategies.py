"""Agent prompts (one per strategy) and parsing of the agent's action lines."""
import re
from pathlib import Path

from src.env.tools import describe_tools

BASE = Path("prompts/agent_baseline.txt")
STRATEGIES = {
    "baseline": None,
    "differential": Path("prompts/agent_differential.txt"),
    "crosscheck": Path("prompts/agent_crosscheck.txt"),
}

FORMAT_HELP = ("Your reply did not contain exactly one valid action, so nothing was done. "
               "End your reply with exactly ONE of:\n"
               "ASK: <question for the patient>\nTOOL: <tool name>\n"
               "or, to finish:\nSUMMARY: <key findings>\nANSWER: <A, B, C, or D>\n"
               "Never combine ASK, TOOL, and ANSWER in one reply. If you want a result before deciding, "
               "request it and wait for it.")

_ACTION = re.compile(r"^\s*\**\s*(ASK|TOOL|SUMMARY|ANSWER)\s*\**\s*:\s*\**\s*(.*?)\s*\**\s*$", re.IGNORECASE)
_LETTER = re.compile(r"^\(?\s*([A-D])\b", re.IGNORECASE)
_MIDLINE_ANSWER = re.compile(r"\bANSWER\s*\**\s*:\s*\**\s*(\(?\s*[A-D]\b.*)$", re.IGNORECASE | re.MULTILINE)
_MIDLINE_SUMMARY = re.compile(r"\bSUMMARY\s*\**\s*:\s*\**\s*(.*?)\s*;?\s*\**\s*\bANSWER\b", re.IGNORECASE | re.DOTALL)


def build_system(strategy, options, max_turns):
    if strategy not in STRATEGIES:
        raise KeyError(f"Unknown strategy '{strategy}'. Options: {list(STRATEGIES)}")
    extra = STRATEGIES[strategy].read_text() if STRATEGIES[strategy] else ""
    opts = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
    return (BASE.read_text()
            .replace("{{OPTIONS}}", opts)
            .replace("{{TOOLS}}", describe_tools())
            .replace("{{MAX_TURNS}}", str(max_turns))
            .replace("{{STRATEGY}}", "\n" + extra if extra else ""))


def parse_action(text):
    """Return {"type": "ask"|"tool"|"answer"|"invalid", ...} from the agent's reply.

    A valid reply has exactly one action: one ASK line, one TOOL line, or an ANSWER
    (optionally with a SUMMARY). Replies that combine actions are invalid, so the
    agent is told to try again instead of having one of its actions silently chosen.
    """
    text = text or ""
    requests, found = [], {}
    for line in text.splitlines():
        m = _ACTION.match(line)
        if m:
            kind, arg = m.group(1).upper(), m.group(2).strip()
            if kind in ("ASK", "TOOL"):
                requests.append((kind, arg))
            else:
                found[kind] = arg

    if "ANSWER" not in found:  # fallback: ANSWER written mid-line, e.g. "SUMMARY: ...; ANSWER: D"
        m = _MIDLINE_ANSWER.search(text)
        if m:
            found["ANSWER"] = m.group(1).strip()
            sm = _MIDLINE_SUMMARY.search(text)
            if sm:
                found["SUMMARY"] = sm.group(1).strip()

    n_actions = len(requests) + (1 if "ANSWER" in found else 0)
    if n_actions == 0:
        return {"type": "invalid", "reason": "no action line"}
    if n_actions > 1:
        kinds = [k for k, _ in requests] + (["ANSWER"] if "ANSWER" in found else [])
        return {"type": "invalid", "reason": f"more than one action in one reply ({', '.join(kinds)})"}

    if "ANSWER" in found:
        letter = _LETTER.match(found["ANSWER"])
        if letter:
            return {"type": "answer", "answer": letter.group(1).upper(), "summary": found.get("SUMMARY", "")}
        return {"type": "invalid", "reason": f"ANSWER is not a letter A-D: {found['ANSWER']!r}"}
    kind, arg = requests[0]
    if not arg:
        return {"type": "invalid", "reason": f"empty {kind} line"}
    return {"type": kind.lower(), "arg": arg}