"""LLM gateway: every model call in the project goes through chat().

What it does
- Looks up the model for a role ("agent_small", "patient", "judge", ...) in configs/models.yaml
- Caches every response on disk, so the same request never costs money twice
- Retries on rate limits and temporary server errors
- Logs tokens and cost for every paid call, and stops when the budget is reached

Settings (put these in .env; all optional except the key)
    OPENROUTER_API_KEY=...        your key
    CACHE_DIR=cache               on Colab, point this at Google Drive
    BUDGET_USD=3                  your personal spending stop
    LLM_DEV_MODE=1                send every role to the free dev model while debugging

Smoke test (from the repo root):
    python -m src.llm             # uses the dev_free model
    python -m src.llm judge       # tests a specific role
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://openrouter.ai/api/v1"
MODELS_FILE = Path(os.getenv("MODELS_FILE", "configs/models.yaml"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", "cache"))
USAGE_LOG = CACHE_DIR / "usage_log.jsonl"
BUDGET_USD = float(os.getenv("BUDGET_USD", "10"))
DEV_MODE = os.getenv("LLM_DEV_MODE", "0") == "1"
MAX_RETRIES = 5

_client = None
_models = None


# ---------- setup ----------

def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        key = os.getenv("OPENROUTER_API_KEY")
        if not key or key == "your_key_here":
            raise RuntimeError("OPENROUTER_API_KEY is missing. Add it to your .env file.")
        _client = OpenAI(base_url=BASE_URL, api_key=key, timeout=120)
    return _client


def load_models():
    global _models
    if _models is None:
        _models = yaml.safe_load(MODELS_FILE.read_text())
    return _models


def resolve(role):
    """Return the config dict for a role, swapped to the free model in dev mode."""
    models = load_models()
    if role not in models:
        raise KeyError(f"Unknown role '{role}'. Roles in {MODELS_FILE}: {list(models)}")
    cfg = dict(models[role])
    if DEV_MODE and role != "dev_free":
        cfg.update(id=models["dev_free"]["id"], provider=None, reasoning_effort=None)
    return cfg


# ---------- cache and budget ----------

def _cache_path(payload):
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return CACHE_DIR / "responses" / key[:2] / f"{key}.json"


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.replace(path)  # atomic: a crash never leaves a half-written cache file


def spent_usd():
    """Total cost of all paid (non-cached) calls logged so far."""
    if not USAGE_LOG.exists():
        return 0.0
    total = 0.0
    for line in USAGE_LOG.read_text().splitlines():
        try:
            total += json.loads(line).get("cost_usd") or 0.0
        except json.JSONDecodeError:
            pass
    return total


# ---------- the call ----------

def _call_with_retries(**kwargs):
    from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
    for attempt in range(MAX_RETRIES):
        try:
            return _get_client().chat.completions.create(**kwargs)
        except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as err:
            if attempt == MAX_RETRIES - 1:
                raise
            wait = 2 ** attempt * 2
            print(f"[llm] {type(err).__name__}, retrying in {wait}s ({attempt + 1}/{MAX_RETRIES})")
            time.sleep(wait)


def chat(role, messages, *, temperature=None, max_tokens=1000, sample=0, tag=None):
    """Send messages to the model for `role` and return a result dict.

    messages: list of {"role": "system"|"user"|"assistant", "content": "..."}
    sample:   use 0, 1, 2 for repeated runs; each value is cached separately,
              so repeats give fresh responses instead of the cached one
    tag:      free-text label saved with the call (for example a run ID)

    Returns a dict with: text, model, provider, prompt_tokens, completion_tokens,
    cost_usd, finish_reason, cached (True if it came from the cache).
    """
    cfg = resolve(role)
    temp = cfg.get("temperature", 0.7) if temperature is None else temperature
    provider = cfg.get("provider")
    provider = None if provider in (None, "", "TBD") else provider

    payload = {
        "model": cfg["id"], "provider": provider, "reasoning_effort": cfg.get("reasoning_effort"),
        "messages": messages, "temperature": temp, "max_tokens": max_tokens, "sample": sample,
    }
    path = _cache_path(payload)
    if path.exists():
        return {**json.loads(path.read_text()), "cached": True}

    spent = spent_usd()
    if spent >= BUDGET_USD:
        raise RuntimeError(f"Budget reached: ${spent:.2f} of ${BUDGET_USD:.2f}. Raise BUDGET_USD in .env to continue.")

    extra = {"usage": {"include": True}}
    if provider:
        extra["provider"] = {"order": [provider], "allow_fallbacks": False}
    if cfg.get("reasoning_effort"):
        extra["reasoning"] = {"effort": cfg["reasoning_effort"]}

    resp = _call_with_retries(model=cfg["id"], messages=messages, temperature=temp,
                              max_tokens=max_tokens, extra_body=extra)
    choice = resp.choices[0]
    usage = resp.usage.model_dump() if hasattr(resp.usage, "model_dump") else vars(resp.usage or {})

    record = {
        "role": role, "model": cfg["id"], "provider": provider, "sample": sample, "tag": tag,
        "text": choice.message.content or "",
        "finish_reason": choice.finish_reason,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cost_usd": usage.get("cost"),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if not record["text"] and record["finish_reason"] == "length":
        print(f"[llm] warning: empty reply from {cfg['id']} (hit max_tokens; reasoning may have used them up)")
    if record["cost_usd"] is None:
        print(f"[llm] warning: no cost reported for {cfg['id']}; the budget check cannot count this call")

    _write_json(path, record)
    USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with USAGE_LOG.open("a") as f:
        f.write(json.dumps({k: record[k] for k in
                            ("created", "role", "model", "tag", "prompt_tokens", "completion_tokens", "cost_usd")}) + "\n")
    return {**record, "cached": False}


# ---------- smoke test ----------

if __name__ == "__main__":
    role = sys.argv[1] if len(sys.argv) > 1 else "dev_free"
    msgs = [{"role": "user", "content": "Reply with exactly one word: OK"}]
    print(f"Role: {role} -> model: {resolve(role)['id']}")
    first = chat(role, msgs, max_tokens=50, tag="smoke-test")
    print(f"Reply: {first['text']!r} | tokens in/out: {first['prompt_tokens']}/{first['completion_tokens']} "
          f"| cost: {first['cost_usd']} | cached: {first['cached']}")
    second = chat(role, msgs, max_tokens=50, tag="smoke-test")
    print(f"Same call again -> cached: {second['cached']} (should be True)")
    print(f"Total spent so far: ${spent_usd():.4f} of ${BUDGET_USD:.2f}")