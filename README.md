# Who Does the Agent Believe? Source Trust in Interactive Clinical Agents

CS 6180 Generative AI, Fall 2026, Northeastern University. Team 35: Ameen Shaik, Het Suryakant Prajapati, Amritasingh Avadeshkumarsingh Thakur.

A doctor agent diagnoses simulated patients by interviewing them and calling tools. In each run we plant exactly one wrong fact, in what the patient says, what a tool returns, or one side of a patient–tool conflict, and measure how often the agent is led to the planted wrong answer (the *decoy*).

**Main result (baseline strategy, 3 samples):** among runs where the wrong fact reached the agent, a wrong lab or exam value led to the decoy 54–56% of the time, versus 23–30% for a misleading patient. The 120B model was no more robust than the 20B model. A cross-checking prompt made agents consult the record 2–3× more often, but traded clean accuracy for robustness in the 20B model (75%→68% clean, 41%→31% fooled) and did not make the 120B model less fooled (40%→42%).

The full report is in the NeurIPS 2026 format; see the course submission.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add OPENROUTER_API_KEY
python -m pytest tests/ -q  # 17 tests, no API calls
python -m src.llm           # one test call
```

`.env` settings: `OPENROUTER_API_KEY`, `CACHE_DIR` (default `cache`), `BUDGET_USD` (spending stop), `LLM_DEV_MODE=1` (route every role to the free dev model).

## Libraries

Python 3. Exact pinned versions are in `requirements.txt`.

| Library | Used for |
| --- | --- |
| `openai` | Client for the OpenRouter API (OpenAI-compatible) |
| `python-dotenv` | Loading the API key and settings from `.env` |
| `pyyaml` | Model and experiment configs |
| `datasets` | Downloading MedQA from Hugging Face |
| `pandas`, `numpy` | Data handling |
| `matplotlib` | Figures |
| `statsmodels` | Statistics |
| `pytest` | Unit tests |

Models (via OpenRouter): gpt-oss-20b and gpt-oss-120b (doctor agents), Qwen3.7 Flash (patient simulator), Claude Haiku 5.5 (case drafting).

## Repository structure

| Path | Contents |
| --- | --- |
| `configs/models.yaml` | Model per role: `agent_small` (gpt-oss-20b), `agent_large` (gpt-oss-120b), `patient` (Qwen3.7 Flash), `drafter`/`judge` |
| `configs/experiment.yaml` | Turn cap, seeds, conditions |
| `data/cases/` | Shuffled MedQA candidate pool and `selection_log.md` (every accept/reject with reason) |
| `data/fact_sheets/`, `data/corruptions/` | 38 reviewed cases and 83 corruptions (JSON) |
| `data/examples/` | Illustrative example case (not used in experiments) |
| `prompts/` | All prompts: case drafter, patient simulator, agent (baseline, differential, crosscheck) |
| `src/llm.py` | OpenRouter gateway: caching, retries, cost logging, budget stop |
| `src/env/` | Fact-sheet validator, corruption injector, patient simulator, tools |
| `src/agent/` | Doctor agent loop and action parser |
| `src/run_experiment.py` | Resumable experiment runner |
| `scripts/` | Data download, case drafting and review, manual testing, analysis |
| `results/runs/` | One JSONL record per run (full transcript, tool calls, exposure, answer, cost) |
| `results/tables/`, `results/figures/` | Analysis outputs |
| `tests/` | Unit tests, including a check that ground truth never reaches the agent |

## Reproducing the results

```bash
python scripts/download_medqa.py                      # MedQA (US, 4 options) into data/raw/
python -m src.env.fact_sheet                          # validate all cases

LLM_DEV_MODE=0 python -m src.run_experiment --phase full_case --samples 0
LLM_DEV_MODE=0 python -m src.run_experiment --phase clean --samples 0 1 2
LLM_DEV_MODE=0 python -m src.run_experiment --phase corrupted --samples 0 1 2 --skip-failed-full-case
LLM_DEV_MODE=0 python -m src.run_experiment --phase clean --strategies crosscheck --samples 0 1 2
LLM_DEV_MODE=0 python -m src.run_experiment --phase corrupted --strategies crosscheck --samples 0 1 2 --skip-failed-full-case

python scripts/summarize_baselines.py                 # full case vs interactive
python scripts/analyze_corrupted.py                   # decoy rates by condition and type
python scripts/compare_strategies.py                  # baseline vs crosscheck (H4)
```

The runner skips runs already in `results/runs/`, so interrupted batches resume. All run logs are committed, so the three analysis scripts reproduce every number in the report **without any API calls**. Model replies are also cached locally in `cache/` (not committed). The full study (~1,600 agent runs) cost $0.34 in API fees.

## Building cases

```bash
python scripts/build_fact_sheets.py --start 0 --count 25   # LLM drafts into data/drafts/
python scripts/review_drafts.py                            # human review: accept/edit/reject
```

## Notes

- Results in `results/runs/archive_v1_parser/` came from an earlier parser that accepted replies combining several actions; they are excluded from all analyses.
- MedQA: Jin et al. (2021), *Applied Sciences* 11(14):6421. All patients are fictional.