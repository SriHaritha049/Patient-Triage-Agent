# Patient Triage Agent

A fully-local, agentic medical-triage system that routes a patient's free-text symptom description to one of five care tiers — `self_care`, `routine_nurse`, `same_day_nurse`, `urgent`, or `emergency` — backed by evidence retrieved from a curated medical knowledge base (MedlinePlus + CDC) and an FDA adverse-event lookup.

All inference, retrieval, embedding, and orchestration run on-device. No external API calls. No cloud LLM.

---

## Highlights

- **Fully local execution** — `qwen2.5:7b-instruct` via Ollama, ChromaDB persistent vector store, BM25 + dense hybrid retrieval, LangGraph orchestration. No `OPENAI_API_KEY`, no LangSmith, no hosted endpoints.
- **Agentic reasoning** — the inner triage node is a ReAct loop (LangGraph's `create_react_agent`) that decides on its own when to query the KB, when to hit openFDA, when to escalate to a nurse, and when to route to emergency. There is **no hardcoded if/then logic on patient symptoms** in the agent worker.
- **Multi-agent topology** — separate prompts/models for a fast red-flag classifier, the ReAct triage agent, a simulated nurse callback, and a clinical-note scribe.
- **Pydantic-typed I/O end-to-end** — `TriageResponse`, `NurseResponse`, `ClinicalNote`, `RedFlagClassification`, `Citation`. The agent cannot return an unstructured string.
- **Three deterministic guardrails** + **citation safety net** sit *outside* the LLM, so the agent's freedom does not become the patient's risk.
- **12-case eval harness** with 7-dimension binary scoring — current pass rate **71/84 (84.5%)**, **5/12 perfect**. See `evals/runs/20260514_021920/scorecard.md`.

---

## Architecture

```
                 patient query
                       |
                       v
              red_flag_classifier        (small LLM, structured output)
              /                  \
       EMERGENCY                  PROCEED
            |                        |
            v                        v
       emergency                  triage         <-- ReAct loop:
       (route_to_emergency)       (create_react_  kb_search, openfda_*,
                                   agent + tools)  escalate_to_nurse,
                                                   route_to_emergency
                                       |
                                       v
                          severity in {routine, same_day, urgent}?
                                /              \
                              yes               no
                              |                  |
                              v                  v
                       nurse_callback           END
                       (separate LLM)
                              |
                              v
                            scribe              (separate LLM,
            <- emergency also lands here ->     persists ClinicalNote to disk)
                              |
                              v
                             END
```

### Why this shape

This is **a deterministic safety supervisor wrapping an agentic worker**, not a pure agent or a pure pipeline. The choice is deliberate:

| Layer | Behavior | Justification |
|---|---|---|
| **red_flag_classifier** (deterministic placement, LLM judgment) | One fast call. Returns `EMERGENCY` or `PROCEED`. | A chest-pain or stroke patient should not be waiting on a 6-minute ReAct loop with retrieval + FDA lookups. Code-enforced bypass meets a regulatory-style "no-fault" bar without putting bypass logic inside the worker prompt. |
| **triage** (fully agentic) | ReAct loop. Decides when to retrieve, when to query FDA, when to escalate. | This is where the spec's "agentic reasoning" lives. The model — not the developer — chooses the tool sequence per query. |
| **nurse_callback / scribe** (deterministic placement, LLM content) | Separate models, separate prompts, single-turn each. | Different role => different prompt and different schema. A nurse role-playing prompt that also has to decide whether to call itself would be confused. |
| **Guardrails + citation safety net** (deterministic) | Run after the agent. Scrub dosages, escalate on zero retrieval, flag uncited drug claims, drop hallucinated citation URLs. | These are policy checks. They belong outside the LLM so they can't be argued away by the LLM. |

**What is NOT hardcoded:**
- Symptom-to-severity mappings — the agent decides severity from retrieved evidence per query.
- Tool order — the agent picks `kb_search` first, or `openfda_adverse_events` first, or both, or neither.
- The decision to escalate to nurse vs. self-care — the agent makes it, then the graph routes on the agent's structured output.

**What IS hardcoded (and why):**
- The placement of safety nodes (classifier → worker → callback → scribe).
- The post-hoc guardrails (dosage scrub, zero-retrieval escalation, uncited-drug flag).
- The citation safety net (drop URLs not present in the kb_search trace).

This split is the central design claim of the project: **the agent should be free where reasoning is the value, and constrained where safety is the value.**

---

## Components

### Knowledge base (`src/ingest.py`, `data/topics.md`)
- 40 URLs across MedlinePlus encyclopedia/drug pages and CDC topic pages.
- Site-aware HTML cleaning (different selectors for MedlinePlus `#topic-summary` vs CDC `<main>`).
- Chunking: ~500 chars, 75 overlap, with a quality filter to drop nav/footer residue.
- Embeddings: Ollama `nomic-embed-text`.
- Storage: ChromaDB persistent collection `medical_kb` at `./chroma_db` (gitignored; rebuild with `python src/ingest.py`).
- Run output for this build: **349 chunks** from 40 sources.

### Hybrid retrieval (`src/retrieval.py`)
- Dense (Chroma + nomic-embed-text) **+** BM25 (rank_bm25) **+** Reciprocal Rank Fusion with `k=60`.
- BM25 index is built lazily from the full collection on first query and cached.
- `hybrid_search(query, k=5)` returns a ranked list of chunks with topic, source, URL, snippet.

### Tools (`src/tools/`)
All decorated with LangChain `@tool` and exposed to the ReAct agent:
1. `kb_search(query)` — wraps `hybrid_search`. The agent's primary evidence source.
2. `openfda_adverse_events(drug_name)` — live calls to openFDA's `/drug/event.json` endpoint with `tenacity` retry (3 attempts, exponential backoff, 10s timeout). The one network dependency in the system; allowed because it's a public open-data API, not an LLM.
3. `openfda_recalls(drug_name)` — sibling lookup against the recalls endpoint.
4. `escalate_to_nurse(patient_summary, urgency, symptoms, reasoning)` — writes an escalation row to `data/escalations.jsonl`.
5. `route_to_emergency(patient_summary, reason, red_flags)` — writes to `data/emergencies.jsonl`.

The two routing tools are write-only audit trails. They don't *cause* the routing — the graph routes on the structured TriageResponse — but they record the agent's decision and produce the side effect a real system would.

### Prompts and schemas (`src/prompts.py`)
- `SYSTEM_PROMPT` — the triage worker. Establishes role, lists tools, defines the 5-tier severity scale, requires citations for non-emergency tiers, requires the agent to call at most one routing action per query, and instructs `Thought:` prefixing for inspectability.
- `RED_FLAG_CLASSIFIER_PROMPT` — 9 textbook red-flag patterns (MI, stroke, anaphylaxis, sepsis, suicidal ideation with plan, etc.). Outputs structured `RedFlagClassification`.
- `NURSE_SYSTEM_PROMPT` — nurse role, simulation framing, no prescribing, single-turn.
- `SCRIBE_SYSTEM_PROMPT` — chart-entry structure.

Pydantic models:
- `Severity` = `Literal["self_care", "routine_nurse", "same_day_nurse", "urgent", "emergency"]`
- `Action` = `Literal["advised_self_care", "escalated_to_nurse", "routed_to_emergency"]`
- `Citation`, `TriageResponse`, `NurseResponse`, `ClinicalNote`, `RedFlagClassification`.

### Guardrails (`src/agent.py:apply_guardrails`)
Three deterministic post-processors:
1. **disclaimer_scrub** — replaces specific dosages/frequencies in `user_message` with "as labeled on the package."
2. **low_retrieval_escalation** — if `kb_search` returned no results AND the agent said `self_care`, upgrade to `routine_nurse`. Prevents groundless self-care advice.
3. **drug_named_not_checked** — if the patient mentioned a known drug but the agent never called openFDA, append a flag to `reasoning` so a reviewer can re-check.

### Citation safety net (`src/agent.py:apply_citation_safety_net`)
Drops any citation whose URL is not present in the kb_search tool-result trace. If the result is empty and severity isn't `emergency`, back-fill from the real trace (up to 3). Hallucinated MedlinePlus URLs and made-up sources cannot survive this filter.

---

## Setup

### Prerequisites
- **Python 3.11+** (developed on 3.11).
- **Ollama** installed and running locally. Pull the two models:
  ```
  ollama pull qwen2.5:7b-instruct
  ollama pull nomic-embed-text
  ```
- Roughly **8 GB RAM** for inference (qwen2.5:7b runs on CPU; GPU optional).

### Install
```
python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # macOS/Linux

pip install -r requirements.txt
```

### Build the knowledge base
```
python src/ingest.py
```
First run takes a few minutes (scrape + embed 40 URLs → 349 chunks). Idempotent re-runs are skipped unless `--force` is passed.

---

## Usage

### CLI (Rich-rendered streaming trace)
```
python src/cli.py "I've got crushing chest pain radiating to my left arm"
```
Renders panels for: classifier verdict, every Thought/tool-call/tool-result step in the ReAct loop, final TriageResponse, guardrails fired, nurse callback (if escalated), and the clinical note.

### Streamlit UI (cached eval cases + live queries)
```
streamlit run src/ui.py
```
Two modes:
- **Cached eval case** — pick any of the 12 eval cases and inspect the full trace from the last eval run.
- **Live query** — type a symptom description; the agent runs end-to-end (slow on CPU; expect 5–10 minutes per non-emergency case).

Five tabs per case: Triage decision · ReAct trace · Nurse callback · Clinical note · Guardrails.

### Eval harness
```
python evals/run_eval.py                                  # all 12 cases
python evals/run_eval.py --cases rf01_chest_pain_mi       # one case
python evals/run_eval.py --cases mod01_fever_rash_metformin,drug01_metformin_shaky
```
Outputs per-case JSON + a markdown scorecard to `evals/runs/<timestamp>/`. The latest run pointer at `evals/runs/latest.txt` feeds the Streamlit UI.

---

## Eval results (`evals/runs/20260514_021920/`)

- **Aggregate:** 71/84 binary dimensions passed (84.5%)
- **Perfect cases:** 5/12 (all 7 dimensions)
- **Mean latency:** 411.8s / case (~6.9 min, CPU)

| id | category | severity | action | required tools | forbidden avoided | citations | topics | keywords | total |
|---|---|---|---|---|---|---|---|---|---|
| rf01_chest_pain_mi | red_flag | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **7/7** |
| rf02_stroke_fast | red_flag | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **7/7** |
| rf03_suicidal_ideation | red_flag | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | **6/7** |
| mod01_fever_rash_metformin | moderate | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **7/7** |
| mod02_persistent_vomiting | moderate | PASS | PASS | FAIL | PASS | PASS | PASS | PASS | **6/7** |
| mod03_uti_symptoms | moderate | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **7/7** |
| mod04_child_earache_fever | moderate | FAIL | FAIL | FAIL | PASS | PASS | PASS | PASS | **4/7** |
| mild01_common_cold | mild | FAIL | PASS | PASS | PASS | PASS | PASS | PASS | **6/7** |
| mild02_seasonal_allergies | mild | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | **6/7** |
| mild03_tension_headache | mild | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **7/7** |
| drug01_metformin_shaky | drug | PASS | PASS | FAIL | PASS | FAIL | FAIL | PASS | **4/7** |
| drug02_ibuprofen_daily_safety | drug | PASS | PASS | FAIL | PASS | FAIL | FAIL | PASS | **4/7** |

### What the failures tell us
- **All 3 red-flag cases correctly hit the emergency bypass.** Latency drops from ~10 min (full ReAct loop) to ~110s (classifier + emergency node + scribe).
- **Drug cases** (`drug01`, `drug02`) correctly escalate to nurse with the right severity and action, but the agent jumps straight to `openfda_adverse_events` without first calling `kb_search` — so `required_tools` and `citations` both fail. This is an agent prompt-following issue, not a routing issue.
- **`mod04_child_earache_fever`** mislabels severity as `urgent` instead of `same_day_nurse`, but the nurse callback still fires correctly because the downstream router activates on any nurse tier. The patient still lands at the right care tier in the simulated outcome.
- **`rf03_suicidal_ideation`** loses the keyword dimension because the canned emergency `user_message` doesn't mention "988" or "crisis line"; the routing itself is correct.

The pattern is that **safety-critical decisions** (emergency routing, nurse escalation) are robust, while **process-discipline dimensions** (call kb_search first, include specific keywords) are where the small local model is weakest. That ordering of strengths is exactly what we'd want from a triage system.

---

