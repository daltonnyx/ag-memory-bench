# Memory fixes to apply upstream in AgentCrew

Written for the maintainer of AgentCrew. It lists the memory changes made in the
`memory-eval` benchmark harness that belong upstream, in priority order, with the
code, the benchmark evidence and a test for each one. You said you will fix the ID
retrieval issues upstream yourself, so they are not covered here.

- Harness commits: `git log c41cfd2..HEAD` in `/workspace/memory-eval`
  (`13467b8`, `25cee38`, `c886118`, `bba3f84`, `56986f1`, `aa5d0f3`).
- The vendored engine in the harness comes from AgentCrew commit
  `ab70078ea1cf9fd3c65122dd60b11815e283bc40`.

## Path mapping

| Harness copy | Upstream AgentCrew |
| --- | --- |
| `src/agentcrew_ltm/modules/memory/<file>.py` | `AgentCrew/modules/memory/<file>.py` |
| `src/agentcrew_ltm/modules/prompts/constants.py` | `AgentCrew/modules/prompts/constants.py` |
| `src/agentcrew_memory_eval/*` | harness only, no upstream counterpart |

- The only difference is the package root: the copy renames `AgentCrew` to
  `agentcrew_ltm` in imports.
- The file layout under `modules/` is the same. The vendored files carry a
  "Vendored from AgentCrew" header that names commit ab70078.
- `session_time.py` is new in the harness and has no upstream original.
- There is a local AgentCrew checkout at
  `/workspace/agentcrew-research/repo/AgentCrew`. It is at commit 42fe4cc
  (25 Nov 2026), and ab70078 is not in it, so I compared against that older
  checkout only. Every path above exists there. A few files differ from it
  (for example `memory_worker.py` and `tool.py`), so check the snippets against
  your current code.

Benchmark runs referred to below:

| Label | What it is |
| --- | --- |
| baseline | first Grok sample, before any fix (`results/baseline-grok-*`) |
| fixed | after fixes 1–3 (`results/fixed-grok-*`) |
| replay | select and answer re-run on the stored `fixed` memories, with the new selector and answerer (`results/replay2-grok-*`) |
| fresh | new end-to-end run with the new selector and answerer (`results/sel-ans-grok-*`) |

All runs used `grok-4.20-0309-non-reasoning`.

---

## 1. Session-time dating (priority 1)

### Why

Every stored record got its `<DATE>` and `created_at` from the wall clock at
ingest time. Conversations from May 2023 were stored with `DATE = 2026-12-07`,
and the extraction and consolidation prompts were told "today" is the run date.
Relative phrases such as "yesterday", "last Saturday" or "two months ago" could
then only be resolved against the run date.

In the baseline LoCoMo conv-30 run, the answer to "When Jon has lost his job as a
banker?" was "Jon lost his banking job on 2026-01-19" (gold: 19 January, 2023).
After this fix, the records carry the session date, and the answer became
"2023-01-19".

Be honest about scope:

- In live AgentCrew, conversations are stored as they happen, so session time
  equals now. For live use this change does nothing.
- It matters when conversations are imported, backdated or replayed (benchmarks,
  migrations, logs), and when relative dates should be resolved against the
  conversation date.
- When no session time is passed, behaviour is unchanged (wall clock). A test
  covers that.

### Files

- New: `AgentCrew/modules/memory/session_time.py`. Copy it unchanged from the
  harness file `src/agentcrew_ltm/modules/memory/session_time.py`. It provides:
  - `parse_session_time`: parses ISO, `2023/04/10 (Mon) 17:50` and
    `1:56 pm on 8 May, 2023`.
  - `session_date_label`, `prompt_current_date`.
  - `collect_session_times`, `ensure_session_time_notes`, `prefer_session_date`.
- `AgentCrew/modules/memory/sqlite_service.py`
- `AgentCrew/modules/memory/memory_record_builder.py`
- `AgentCrew/modules/memory/memory_worker.py`
- `AgentCrew/modules/prompts/constants.py`

### What to change

**1a. `sqlite_service.py`: accept and forward an optional session time**

```diff
     def store_conversation(
         self,
         user_message: str,
         assistant_messages: list[str],
         agent_name: str = "None",
         session_id: str | None = None,
         *,
         action_trace: ActionTrace | None = None,
+        session_time: str | None = None,
     ) -> list[str]:
...
             "timestamp": datetime.now(UTC).isoformat(),
+            "session_time": session_time,
```

- Existing callers (for example `modules/agents/memory_coordinator.py`) do not
  pass it, so they keep the current behaviour.
- Note: the older local checkout's `store_conversation` has no `action_trace`
  parameter. Keep whatever parameters your current code has and add
  `session_time` as a keyword-only argument.

**1b. `memory_record_builder.py`: DATE, created_at and the extraction prompt date**

```python
def _record_date(session_time: str | None) -> str:
    """Calendar date for the record: the conversation's session time when known."""
    return session_date_label(session_time) or datetime.now(UTC).strftime("%Y-%m-%d")
```

- In `build()`, read `session_time = operation_data.get("session_time") or None`.
- `_extracted_memory(...)` and `_fallback_memory(...)`: replace
  `"DATE": datetime.now(UTC).strftime("%Y-%m-%d")` with `"DATE": _record_date(session_time)`.
- The extraction prompt's `current_date` becomes
  `prompt_current_date(session_time, datetime.now(UTC).strftime("%Y-%m-%d"))`.
  This shows e.g. `2023-05-08 (conversation session time: 1:56 pm on 8 May, 2023)`.
- The record timestamp, which becomes `created_at`, becomes
  `parse_session_time(session_time).timestamp()` when a session time parses, else
  `datetime.now(UTC).timestamp()`.

  Caution: if you change `from_date`/`to_date` filtering, this changes what
  those filters match for imported records. They now compare against conversation
  time, which is the intended meaning, but it is a behaviour change for imports.

- Before returning the built record:

```python
if session_time:
    conversation_document = prefer_session_date(conversation_document, session_time)
    conversation_document = ensure_session_time_notes(conversation_document, [session_time])
```

  This adds a `<NOTE>Session time: …</NOTE>` so the original session wording
  survives later merges.

**1c. `memory_worker.py`: consolidation date and merged record**

- In `_merge_with_candidates`, the consolidation prompt's `{current_date}`
  becomes `prompt_current_date(operation_data.get("session_time"), <wall-clock date>)`.
- After `enforce_resources(...)` and before `apply_consolidation(...)`:

```python
source_documents = [built.document, *(c["document"] for c in candidates
                                      if c["id"] in ids_to_supersede)]
session_times = collect_session_times(*source_documents)
current_session_time = operation_data.get("session_time")
if current_session_time:
    session_times = [current_session_time, *session_times]
merged_document = ensure_session_time_notes(merged_document, session_times)
merged_document = prefer_session_date(merged_document, current_session_time)
```

- Known limitation: the merged `<DATE>` becomes the *current* conversation's
  session date. If the merged record also contains facts from older sessions,
  those dates are kept only as `Session time:` notes.

**1d. `constants.py`: relative-date rules in the prompts**

Add under `Date: {current_date}` in `PRE_ANALYZE_PROMPT`:

```text
This date is when the conversation happened. Resolve relative expressions such as
"yesterday", "last week", "last year" and "this month" against this date, not
against any other clock.
```

Add under `Current date: {current_date}` in `CONSOLIDATION_PROMPT`:

```text
This date is when the current conversation happened. Resolve relative expressions
such as "yesterday", "last week", "last year" and "this month" against the session
time recorded in the memory being resolved, and keep every existing
"Session time: ..." note. Do not replace a recorded session date with a later clock date.
```

### Evidence

- The LME webinar item: "previous Saturday" became 2023-05-27 (28 May 2023 was a
  Sunday), and "two months ago" became "March 2023". Both are resolved against the
  session time and correct.
- LoCoMo conv-30 temporal category: 0.0 at baseline, 0.5 after the fixes plus
  the answer guidance (replay).

### Tests to add

Based on `tests/test_fixes.py` in the harness:

- `test_parse_session_time` (format table)
- `test_prompt_current_date_prefers_session_time_and_falls_back`
- `test_session_time_notes_survive_a_merge_document`
- `test_collect_session_times_handles_bracket_and_note_forms`
- `test_record_date_created_at_and_prompt_use_the_session_time`
- `test_no_session_time_keeps_the_wall_clock_date`
- `test_consolidation_uses_session_time_and_the_merged_record_keeps_it`

---

## 2. Retrieval stopwords and relevance gate (priority 2) — test before merging

### Why

AgentCrew's lexical gate admits a record when the matched query words cover at
least 35% of the query's content words. Casual recall questions contain filler
("hey, remember that time we talked about … what was the thing you said"). The
filler inflates the denominator, so records with several real shared terms fall
below 0.35.

With the original stopwords, the DMR items scored 0.33 and 0.27. After adding
filler stopwords they scored 0.60 and 0.40.

### Files

- `AgentCrew/modules/memory/retrieval.py`

### What to change

Add to `STOP_WORDS`:

```text
hey hi hello remember talked talk talking mention mentions mentioned
thing things said say says told one ones yeah ok okay well really actually anyway
```

Add the gate helper and use it in place of the inline `>= 0.35` check:

```python
# Lexical admission. A record is admitted when its matched units cover at least
# LEXICAL_COVERAGE_MIN of the query's content words (unchanged upstream rule),
# or when it matches at least SOFT_OVERLAP_MIN distinct content words and covers
# at least SOFT_COVERAGE_MIN.
LEXICAL_COVERAGE_MIN = 0.35
SOFT_COVERAGE_MIN = 0.25
SOFT_OVERLAP_MIN = 3


def _lexical_coverage_ok(overlap: int, coverage: float) -> bool:
    if overlap <= 0:
        return False
    if coverage >= LEXICAL_COVERAGE_MIN:
        return True
    return overlap >= SOFT_OVERLAP_MIN and coverage >= SOFT_COVERAGE_MIN
```

```diff
             lexical_ok = bool(lexical) and (
                 exact_id
-                or bool(overlap and coverage * (1.1 if kind_match else 1) >= 0.35)
+                or _lexical_coverage_ok(
+                    overlap, coverage * (1.1 if kind_match else 1)
+                )
             )
```

The relative filter `coverage >= 0.7 * best_coverage` is unchanged.

### Evidence, including where it hurt

- The LME webinar item (gpt4_2487a7cb): with the question text alone, both the
  baseline and the fixed store return 2 hits. When the question date is appended
  to the query (the old harness behaviour), the baseline store returns 0 hits.
  The soft path admitted records with 4 and 5 shared terms.
- **The GPS item (gpt4_2655b836) got worse on the replay.** The fixed-run
  extraction phrased the stored note as "GPS system failure" rather than the
  question's "issue … first service". Only 2 of 6 query terms overlapped
  (coverage 0.33), so the record was rejected and the item abstained. The
  baseline store had 3 of 6 (0.50) and was admitted.

  So the gate is sensitive to extraction wording. This is why it is marked "test
  before merging".

### Before merging

- Run retrieval-quality checks on real AgentCrew conversations, not only the
  benchmark sample (4 LME/DMR items and 5 LoCoMo questions).
- Watch for extra low-relevance hits on short queries.
- Consider making the soft path configurable, e.g. `MEMORY_SOFT_COVERAGE`.

### Tests to add

Based on `tests/test_fixes.py`:

- `test_conversational_filler_is_stopworded`
- `test_gate_defaults_are_recorded`
- `test_gate_rule` (parametrized table)
- `test_long_question_with_several_shared_terms_is_admitted_but_one_shared_name_is_not`

---

## 3. Answer and recall prompt guidance (priority 3)

### Why

Upstream AgentCrew has no separate answer step. The agent calls `search_memory`
and writes the answer itself. The harness has an answerer prompt, and the
guidance below is what worked there. Suggested places upstream:

1. The `search_memory` tool description in `AgentCrew/modules/memory/tool.py`
   (`get_memory_retrieve_tool_definition`). It already has "Synthesize only
   successfully hydrated Record content … say so/abstain rather than infer."
2. Or the agent system prompt, next to the memory instructions
   (`memory_instruction_prompt()` in the same file).

### Suggested text (add, do not replace the existing rules)

```text
Using recalled memory to answer:
- If the records state the answer or clearly imply it, answer from them, even when
  the wording differs. Do not say the information is unavailable just because the
  match is imperfect.
- Facts about a different person, event, time or detail do not answer the question.
  If no record has the requested information, say it is not in memory.
- Every record has a session date (its Date / Session time). Relative phrases inside
  a record ("yesterday", "last Saturday", "two months ago", "last year") are relative
  to that record's session date, not to today. Convert them to absolute dates first,
  then compare, order or count.
- For ordering questions (first, last, earlier, later, before, after), first list each
  event with its absolute date, then answer with the earliest (first/earlier) or
  latest (last/later) event. Make sure the answer agrees with the dates you listed.
- When facts conflict, prefer the record with the later session date.
```

Leave out the harness's "speaker may be swapped" line. It was tuned to DMR's
role-play data and is not a general AgentCrew rule.

### Evidence

The webinar item on the *same stored records*:

- Replay pass 1 answer: "Effective Time Management workshop", wrong. Its own
  reasoning said the workshop was 2023-05-27 and the webinar was March 2023, and
  then concluded the workshop was first.
- After adding the ordering rule (replay pass 2): "Data Analysis using Python
  webinar", correct.

The abstention behaviour:

- LoCoMo conv-30 "How do Jon and Gina both like to destress?": replay pass 1
  abstained with "No information available". After the "answer from evidence"
  wording, replay pass 2 answered "dance" (F1 0.67).
- The same item shows the limit of this wording. On DMR dmr-1, two money-saving
  facts compete, and the answerer picks the wrong one ("couponing" instead of
  "fresh and raw diet").
- The LoCoMo "When Jon has lost his job as a banker?" answer is correct
  ("2023-01-19") but scores 0 on token F1 against "19 January, 2023" because of
  the date format. That is a scoring-format issue, not a memory issue.

### Tests to add

- The harness prompt tests are in `tests/test_answerer.py`:
  `test_answer_prompt_has_date_rules_question_date_and_records_in_session_order`
  and `test_answer_prompt_covers_speaker_looseness_and_ordering_questions`.
- Upstream: add a test that the tool description or system prompt contains the
  new paragraph.

---

## 4. Optional: best-matching facts in discovery output (priority 4)

### Why

Discovery (`detail="summary"`) shows one excerpt per record: the unit that the
ranking picked. In a long consolidated record, that unit can be unrelated to the
question. On DMR dmr-0, the discovery excerpt for the record containing "User
likes Taylor Swift a little bit" was "Assistant has been spending time working on
the two Mustangs". The selector then passed over that record.

The engine already stores every note, flow paragraph, insight and entity as a
`retrieval_unit` row. The fix is to show the units that best match the query,
not one arbitrary unit.

### Design sketch

1. **Collect units.** For each hit, take all entries in `grouped[hit.memory_id]`
   (the candidates per record already built in `MemorySearchCoordinator._search_snapshot`).
   If not all units of a record are loaded there, read them from `retrieval_unit`
   for that `memory_id`.
2. **Score each unit** by weighted overlap of query content words with the unit
   text, using `STOP_WORDS`. Rarer query words count more, measured across the
   candidate units. Damp long flow paragraphs (`score / (1 + len/600)`).
3. **Add neighbours.** Include the unit right after a top unit when it has the
   same `source_field` (notes are in conversation order; the answer often follows
   the question line). This is how "User likes Taylor Swift a little bit" was
   surfaced after "Assistant asked if the user likes country music".
4. **Return** the top 3–5 units per hit as a new list field. Keep the existing
   `excerpt` unchanged for compatibility.
5. **Gate:** put it behind `detail="evidence"` or a flag such as
   `MEMORY_BEST_FACTS=1`, so existing consumers of summary output do not change.

Reference implementation (harness only, XML-based, not unit-based):
`src/agentcrew_memory_eval/evidence.py` (`best_lines`, `selector_entry`).

### Proposed output shape (`_format_memory_hits`, summary or evidence detail)

```text
2. [memory:prev-1_bench_dmr_0#…]
   Memory ID: prev-1_bench_dmr_0
   Date: 2026-12-08
   Kind: note
   Headline: Casual conversation about volunteer work, pets, … vintage Mustangs …
   Excerpt: Assistant has been spending time working on the two Mustangs
   Best-matching facts:
   - Assistant asked if the user likes country music
   - User likes Taylor Swift a little bit
   Confidence: low
```

### Tests to add

Based on `tests/test_selector.py`:

- `test_selector_entry_shows_the_best_matching_fact_not_the_first_one`
- `test_entry_with_no_matching_words_says_so`
- `test_parse_record_keeps_facts_dates_and_session_time_but_not_the_time_note`

Upstream version: build a record with several note units, query a topic that
matches a later note, and assert that note appears in `Best-matching facts`.

---

## Not for upstream

These are benchmark-harness choices:

- **`--reuse-store` replay** (`cli.py`, `runner.py`): re-runs select and answer on
  stored SQLite memories.
- **Selector padding** (`answer.py`): up to 5 picks, and padding to 3 when the
  selector says "unsure". The harness's own LLM selector step has no upstream
  counterpart; the agent selects in AgentCrew.
- **JSON-confidence answerer** (`{"reasoning", "answer", "confidence"}` and the
  `confidence == "none"` → abstain mapping): a harness scoring convenience.
- **The harness answerer itself** (`answer.py`: `MEMORY_SELECT`/`MEMORY_ANSWER`
  prompts and the plain-text record view). Only the guidance text in section 3 is
  proposed for upstream.
- **Mock LLM changes** (`llm.py`) and the harness-only fix 1: the question date is
  no longer added to the search query.

## Known issues the fixes don't solve

- **Consolidation drops exact names and facts.** Example: the LME webinar title
  was present but the answer depended on dates written in different ways. The
  LoCoMo "sunrise" fact survived only in superseded records. Suggestions:
  - make consolidation append-only for notes (never delete a note unless it is a
    duplicate or contradicted);
  - keep exact quoted names and titles verbatim;
  - log what consolidation removed so it can be audited.
- **Superseded records are hidden from search.** Retrieval only sees
  `status='active' AND superseded_by IS NULL`. Suggestions:
  - let a hit on a superseded record resolve to its surviving record;
  - or let search include superseded records when the surviving record no longer
    contains the matched text.
- **Extraction and answer variance between runs.** Two runs of the same item
  produced different extraction wording (the GPS item), so scores on 2-item
  samples move a lot.
- **Two competing money-saving facts in DMR dmr-1**: the answerer picks
  "couponing" over the gold "fresh and raw diet".

These are suggestions only, not tested.

## Retest plan after upstream lands

1. **Re-sync the copy.** From the new AgentCrew commit, copy these upstream files
   over the harness copies (mapping `AgentCrew/` → `src/agentcrew_ltm/`):
   - `AgentCrew/modules/memory/session_time.py` (if upstream adds it)
   - `AgentCrew/modules/memory/sqlite_service.py`
   - `AgentCrew/modules/memory/memory_record_builder.py`
   - `AgentCrew/modules/memory/memory_worker.py`
   - `AgentCrew/modules/memory/retrieval.py`
   - `AgentCrew/modules/prompts/constants.py`
   - `AgentCrew/modules/memory/tool.py` (if the prompt guidance or the
     best-matching facts field lands there)

   If your ID-retrieval fixes touch other memory files (for example
   `sqlite_repository.py` or `types.py`), copy those too. Restore the
   "Vendored from AgentCrew" header and update the commit id in it and in
   `NOTICE`. Check the diff for import-root changes (`AgentCrew.` → `agentcrew_ltm.`).
   Commit the sync separately so it can be diffed against the harness fixes.
2. **Run the tests:** `source .venv/bin/activate && python -m pytest -q`
   (70 tests at the time of writing).
3. **Replay** select and answer on the stored `fixed` memories:

   ```bash
   for b in "dmr --sample 2" "longmemeval --split oracle --sample 2" "locomo --sample 2 --max-questions 5"; do
     set -- $b
     memory-eval run --benchmark $@ --provider grok --model grok-4.20-0309-non-reasoning \
       --concurrency 1 --reuse-store results/fixed-grok-$1 --output results/resync-replay-$1
   done
   ```

   - Cost: about $0.04 per full replay.
   - **Limit:** the replay uses memories built by the old ingestion code, so it
     does **not** test changes to ingestion, extraction, dating or consolidation.
     It only tests changes to retrieval and to the select and answer prompts.
4. **Fresh end-to-end** (covers ingestion and dating):
   - LongMemEval oracle `--sample 2` and DMR `--sample 2`, same model, concurrency 1,
     nohup, new output dirs. About $0.20 + $0.23 ≈ $0.45.
   - LoCoMo is about $2 or more for two conversations, so skip it unless the
     credit allows.

   About $1.5 of xAI credit is left.
