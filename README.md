# AgentCrew memory evaluation

This project runs [AgentCrew](https://github.com/saigontechnology/AgentCrew)'s SQLite long-term memory on conversational memory benchmarks. The memory engine is copied from AgentCrew, not reimplemented.

| | |
| --- | --- |
| Upstream | https://github.com/saigontechnology/AgentCrew (`agentcrew-ai` on PyPI) |
| Commit | `ab70078ea1cf9fd3c65122dd60b11815e283bc40` (2026-12-07). Includes memory fix `afd1b9c` (session context keyed by agent and session). |
| Ported on top | `847e19a695bd48c3b0fdaa74dfb35003e245cd2b` (2026-12-08), `fix(memory): hydrate explicit historical sources safely`. Touches the memory files `base_service`, `provenance`, `sqlite_repository`, `sqlite_service`, `tool` and `types` only. |
| License | Apache-2.0. AgentCrew is Copyright 2025 Saigon Technology. See `LICENSE` and `NOTICE`. |

The copied code is the SQLite/FTS5 path: turn extraction, session merge, consolidation, and retrieval. The ChromaDB adapter and embedding providers are not included. Optional document vectors in the SQLite repository stay unused unless a caller supplies a 1024-float query vector. This harness does not.

## How this maps to AgentCrew

AgentCrew stores one structured memory per turn, then merges it into the active record for that session:

1. A background worker calls the LLM with the upstream `MEMORY_EXTRACTION` prompt. The model returns JSON with a headline, a flow (`intent`, `exploration`, `outcome`), insights, entities, domains, notes, and optional memopad candidates.
2. The application turns that JSON into the canonical `<MEMORY>` XML, keeps prior session fields, and appends distinct flow, insights, and notes.
3. Every 5th store for a session (`CONSOLIDATION_EVERY_N`, counting from the first store) asks the LLM to `KEEP`, `MERGE`, or `DISCARD` related memories from other sessions. Discarded and merged sources are marked `superseded` and drop out of search.
4. Answering uses the upstream `search_memory` tool: **discover** (`detail=summary`, with the built-in query expansion when nothing matches), **select** 1–3 canonical memory ids, **hydrate** (`detail=full`), then **answer** from the hydrated records only. If nothing qualifies, the answer abstains.

Retrieval is scoped by agent name and excludes the active session id. Questions are asked under a session id that was never stored, so every ingested session is eligible. Ranking is the upstream FTS5 / exact-entity coordinator (RRF, lexical overlap gate of 0.35). There is no vector index in this run.

Notes in the extraction prompt are where decisions, corrections, preferences, workarounds, and unresolved items are supposed to land. Memopad candidates use those kinds (`decision`, `constraint`, `correction`, `workaround`, `unresolved`, `verified_fact`, `project_preference`). The SQLite service does not also write a single kind onto `memory_record.kinds`. Retrieval-unit kinds are structural (`headline`, `episode`, `fact`, `note`, `entity`, `tag`), and the search tool's `kinds` filter is only a ranking hint.

`DATE` inside the memory XML is the UTC clock time of extraction, as in AgentCrew. Adapters copy each dataset timestamp into the turn text (`[Session time: ...]`) so the extractor can see it.

Benchmark answers follow each dataset's expected shape (a short phrase, or an explicit abstention). They do not append `memory:` citations. The upstream tool asks the agent to cite, and those extra tokens would dominate token-F1.

## Setup

Python 3.12+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Grok is called through the OpenAI-compatible endpoint `https://api.x.ai/v1`. The key is `XAI_API_KEY` (a local `.env` file is loaded if present). The default model is `grok-4.1-fast-non-reasoning`. Override it with `--model` (for example `grok-4.7`).

```bash
export XAI_API_KEY=...
```

DeepInfra is also supported with `--provider deepinfra`. The key is `DEEPINFRA_API_KEY` (also read from `.env`), and the default model is `zai-org/GLM-5.3-Flash` through `https://api.deepinfra.com/v1/openai`, with GLM's thinking mode turned off so reasoning tokens are not billed. The same model extracts, answers, and judges, so scores from Grok and GLM runs are not comparable with each other.

```bash
export DEEPINFRA_API_KEY=...
memory-eval run --benchmark longmemeval --split oracle --sample 2 --provider deepinfra
```

`--provider` defaults to Grok when `XAI_API_KEY` is set. Pass `--provider deepinfra` explicitly otherwise.

Without the key, the CLI will not invent scores. `--provider mock` runs the real memory engine with an offline stand-in that copies each turn into the extraction schema and answers by extracting a span from the hydrated record.

## Datasets

Files are downloaded into `data/` and are not part of this repository. Respect each dataset's own terms.

```bash
memory-eval download --benchmark all --split oracle
memory-eval download --benchmark longmemeval --split s
```

| Benchmark | What it is | Default file | Scoring |
| --- | --- | --- | --- |
| `locomo` | [LoCoMo](https://github.com/snap-research/locomo) (ACL 2024), 10 long conversations | `data/locomo10.json` (~3 MB) | Official `task_eval/evaluation.py` token F1. Category ids: 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial (1 only if the answer says "no information available" or "not mentioned"). Category 3 gold is cut at the first `;`. Category 1 is comma-split partial F1. |
| `longmemeval` | [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (ICLR 2025) | `data/longmemeval_s_cleaned.json` (~277 MB) for `--split s` | Official `evaluate_qa.py` yes/no judge prompts, judged by the same model that ran the benchmark, aggregated like `print_qa_metrics.py`: per-type accuracy, unweighted task average, overall accuracy, abstention accuracy (`_abs` ids). `--split oracle` is the evidence-only file (~15 MB). `--split m` is the ~500-session file. |
| `dmr` | MemGPT Deep Memory Retrieval, [MSC-Self-Instruct](https://huggingface.co/datasets/MemGPT/MSC-Self-Instruct) | `data/msc_self_instruct.jsonl` (~9 MB) | LLM-judge accuracy with LongMemEval's single-session containment prompt (the metric MemGPT/Zep report as accuracy), plus token F1. |

LoCoMo turns are stored as AgentCrew would see a chat: `speaker_a` is the user, `speaker_b` is the assistant, image turns contribute their BLIP caption, and each `session_N` is one memory session. LongMemEval already has user/assistant sessions; each question has its own haystack and its own database. DMR ingests `previous_dialogs` and the current `dialog`, then asks `self_instruct.B`.

## Run

Smoke run, three questions per selected conversation, no API key:

```bash
memory-eval run \
  --benchmark all \
  --provider mock \
  --sample 1 \
  --max-questions 3 \
  --data-dir tests/fixtures \
  --output results/mock-smoke \
  --no-download
```

Grok, one LoCoMo conversation and two LongMemEval oracle questions:

```bash
memory-eval run --benchmark locomo --sample 1 --max-questions 5 --concurrency 1
memory-eval run --benchmark longmemeval --split oracle --sample 2 --concurrency 2
memory-eval run --benchmark dmr --sample 2
memory-eval run --benchmark all --split oracle --sample 1 --max-questions 5
```

Useful flags:

| Flag | Meaning |
| --- | --- |
| `--sample N` / `--limit N` | First N conversations (LoCoMo, DMR) or questions (LongMemEval). The report is labeled a small sample. |
| `--max-questions N` | Cap QA pairs inside each LoCoMo conversation. Also caps LongMemEval and DMR length. |
| `--concurrency N` | Conversations in parallel. Each has its own SQLite file and memory worker. |
| `--llm-concurrency N` | Simultaneous LLM HTTP calls. |
| `--provider` | `grok`, `deepinfra`, or `mock`. |
| `--ids-file` | Run only the instance ids listed in a file (see `samples/`). |
| `--resume` / `--no-resume` | Skip instances already written as `complete` under the output directory. Default is resume. A failed instance is retried. LLM replies are cached by request hash under the run's `cache/` directory, so a retry after a crash does not repay completed calls from the same day. |
| `--model` | Model id for the chosen provider. |
| `--output` | Run directory. Default `results/<UTC timestamp>/`. |
| `--data` / `--data-dir` | Use a local dataset instead of `data/`. |

A full LongMemEval-S run is hundreds of questions, each with a long haystack and several model calls (extract every turn, consolidate, answer, judge). Start with `--split oracle` or `--sample`.

## How to read the results

Each benchmark directory contains:

- `results.json` — instances, per-question hypotheses, scores, token usage, upstream commit
- `summary.md` — per-category table and cost
- `items/<id>.json` — one conversation or question, used for resume
- `work/<id>/memory.sqlite` — the memory database for that instance
- `cache/` — LLM response cache (not used by the mock)

`summary.md` starts with **Small sample** when `--sample`, `--limit`, or `--max-questions` was set. Do not compare those numbers to published full-benchmark tables.

LoCoMo `overall_f1` is the mean of the per-question official scores (token F1 for categories 1–4, 0/1 for adversarial). The category table is the mean inside each category.

LongMemEval `overall_accuracy` is the fraction of questions the judge marked correct. `task_averaged_accuracy` is the unweighted mean of the question types that appear in the run. A sample that misses a type does not pretend that type scored zero; the table only lists types that were run. `abstention_accuracy` is only the `_abs` questions.

DMR `accuracy` is the judge. `token_f1` is lexical overlap with the gold answer and is not the headline metric.

Token usage counts live API calls only. Cache hits are listed separately and are not billed again. Estimated USD uses published xAI list prices (checked 2026-12-07) and does **not** subtract prompt-cache discounts, so it is an upper bound. Unknown model ids fall back to the fast Grok rate unless `GROK_INPUT_USD_PER_MTOK` and `GROK_OUTPUT_USD_PER_MTOK` are set, and `price_known` is false in that fallback.

| Model | Input / 1M | Output / 1M |
| --- | ---: | ---: |
| `grok-4.1-fast-non-reasoning` (default) | $0.20 | $0.50 |
| `grok-4.1-fast-reasoning` | $0.20 | $0.50 |
| `grok-4.7` | $2.00 | $6.00 |
| `grok-4` | $3.00 | $15.00 |
| `zai-org/GLM-5.3-Flash` (DeepInfra, checked 2026-12-08) | $0.15 | $0.50 |

## Tests

```bash
pytest
```

The tests use the mock LLM. They check the LoCoMo and LongMemEval scoring rules, the adapters' session split, extraction plus FTS retrieval, consolidation supersede, and a CLI run of all three benchmarks on the fixtures in `tests/fixtures`.

## Fidelity notes

These are places the harness is thinner than a full AgentCrew process, or where the upstream behavior differs from a one-line description of it:

- One SQLite row per session, updated on every turn. The worker still extracts once per turn. It does not insert a new row per turn.
- Consolidation runs when the per-session store counter is divisible by 5, including the first store.
- `memory_record.kinds` is not filled by extraction. Kind labels in the prompt and memopad are not a single record-level enum.
- Action traces are not collected. Wiring them needs AgentCrew's tool runtime, which this copy does not include.
- The hook registry is the upstream no-op path for `memory.store` (no plugins). Resource capture on `tool.execute` is registered and unused here, because benchmark ingestion does not call tools.
- Semantic search code remains inside `sqlite_repository.py` and returns nothing unless a query vector and the optional vector table exist.
- DMR does not ship a single canonical judge prompt in the dataset repo. Accuracy here uses LongMemEval's single-session yes/no prompt. Token F1 is reported beside it.
- LoCoMo's paper table orders categories differently from the integer ids in `locomo10.json`. This project follows `task_eval/evaluation.py`.
