"""Tests for the three post-diagnosis fixes.

1. The question date is kept out of the search query.
2. The lexical coverage gate tolerates conversational filler.
3. Record dates and consolidation use the conversation's session time.
"""

import asyncio
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentcrew_ltm.modules.memory import retrieval
from agentcrew_ltm.modules.memory.session_time import (
    collect_session_times,
    ensure_session_time_notes,
    parse_session_time,
    prefer_session_date,
    prompt_current_date,
)
from agentcrew_ltm.modules.memory.sqlite_service import SQLiteMemoryService
from agentcrew_ltm.modules.memory.types import MemoryQuery
from agentcrew_memory_eval import answer as answer_module
from agentcrew_memory_eval.benchmarks.base import Question, Session, Turn
from agentcrew_memory_eval.ingest import ingest_sessions
from agentcrew_memory_eval.llm import MockLLM


def _service(tmp_path: Path, llm) -> SQLiteMemoryService:
    return SQLiteMemoryService(tmp_path / "memory.sqlite", llm)


# --- Fix 1: question date is not part of the search query -----------------


def test_question_date_is_not_in_the_search_query_but_stays_in_the_answer_prompt(
    tmp_path, monkeypatch
):
    queries = []
    real = answer_module.get_memory_retrieve_tool_handler

    def spy(context):
        handler = real(context)

        async def wrapped(**kwargs):
            queries.append(kwargs["query"])
            return await handler(**kwargs)

        return wrapped

    monkeypatch.setattr(answer_module, "get_memory_retrieve_tool_handler", spy)

    class Recording(MockLLM):
        prompts: list = []

        async def process_message(self, prompt, *a, **k):
            Recording.prompts.append(prompt)
            return await super().process_message(prompt, *a, **k)

    Recording.prompts = []
    llm = Recording()
    service = _service(tmp_path, llm)
    try:
        ingest_sessions(
            service,
            [Session("s1", (Turn("Caroline: I adopted a dog named Scout.", ()),))],
            "tester",
        )
        question = Question(
            "q1",
            "What dog did Caroline adopt?",
            "Scout",
            "single-hop",
            {"question_date": "2023/06/21 (Wed) 09:30"},
        )
        asyncio.run(
            answer_module.answer_question(
                service, llm, "tester", question, instructions="Answer.", abstain="None"
            )
        )
    finally:
        service.shutdown()
    assert queries, "search was never called"
    assert all(q == "What dog did Caroline adopt?" for q in queries)
    assert all("2023" not in q and "Question date" not in q for q in queries)
    answer_prompts = [p for p in Recording.prompts if p.startswith("MEMORY_ANSWER")]
    assert answer_prompts and "Question date: 2023/06/21 (Wed) 09:30" in answer_prompts[0]


# --- Fix 2: coverage gate --------------------------------------------------


def test_conversational_filler_is_stopworded():
    words = retrieval._words(
        "Hey, remember when we talked about the thing you said about hiking boots"
    )
    content = words - retrieval.STOP_WORDS
    assert content == {"hiking", "boot"}  # plural folded for the coverage check


def test_gate_defaults_are_recorded():
    assert retrieval.LEXICAL_COVERAGE_MIN == 0.35
    assert retrieval.SOFT_COVERAGE_MIN == 0.25
    assert retrieval.SOFT_OVERLAP_MIN == 3


@pytest.mark.parametrize(
    "overlap,coverage,expected",
    [
        (0, 1.0, False),  # no overlap never passes
        (1, 0.34, False),  # below original threshold, one term
        (1, 0.36, True),  # original rule unchanged
        (2, 0.30, False),  # two shared terms below the original rule is not enough
        (3, 0.25, True),  # three specific shared terms on a long question
        (3, 0.20, False),  # but still needs a minimum of coverage
        (4, 0.27, True),
        (1, 0.10, False),  # a lone shared name stays filtered
    ],
)
def test_gate_rule(overlap, coverage, expected):
    assert retrieval._lexical_coverage_ok(overlap, coverage) is expected


def test_long_question_with_several_shared_terms_is_admitted_but_one_shared_name_is_not(
    tmp_path,
):
    service = _service(tmp_path, MockLLM())
    try:
        ingest_sessions(
            service,
            [
                Session(
                    "s1",
                    (
                        Turn(
                            "I attended a webinar about retail analytics strategy "
                            "hosted by Contoso last week.",
                            (),
                        ),
                    ),
                ),
                Session("s2", (Turn("Melanie: I painted a lake.", ()),)),
            ],
            "tester",
        )
        coordinator = retrieval.MemorySearchCoordinator(service._repository)

        def hits(text):
            result = coordinator.search(
                MemoryQuery(
                    query=text,
                    agent_name="tester",
                    current_session_id="question",
                    limit=8,
                )
            )
            return {hit.memory_id.split("_tester")[0] for hit in result.hits}

        # 4 shared content terms out of many query terms (< 35% coverage).
        long_question = (
            "How did the webinar on retail analytics strategy that I attended "
            "compare with what happened after the other session on the schedule "
            "for the quarterly planning review"
        )
        assert "s1" in hits(long_question)
        # A single shared name among many unrelated words is still filtered.
        assert "s2" not in hits(
            "Where did Melanie go on her long summer holiday trip with the family "
            "when the weather was nice"
        )
    finally:
        service.shutdown()


# --- Fix 3: session time ----------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1:56 pm on 8 May, 2023", datetime(2023, 5, 8, 13, 56, tzinfo=UTC)),
        ("12:09 am on 13 September, 2023", datetime(2023, 9, 13, 0, 9, tzinfo=UTC)),
        ("12:30 pm on 1 January, 2024", datetime(2024, 1, 1, 12, 30, tzinfo=UTC)),
        ("2023/04/10 (Mon) 17:50", datetime(2023, 4, 10, 17, 50, tzinfo=UTC)),
        ("2023/05/07", datetime(2023, 5, 7, tzinfo=UTC)),
        ("2023-05-08T13:56:00", datetime(2023, 5, 8, 13, 56, tzinfo=UTC)),
        ("2023-05-08", datetime(2023, 5, 8, tzinfo=UTC)),
        (None, None),
        ("", None),
        ("not a date", None),
        ("31 February, 2023", None),
    ],
)
def test_parse_session_time(raw, expected):
    assert parse_session_time(raw) == expected


def test_prompt_current_date_prefers_session_time_and_falls_back():
    text = prompt_current_date("1:56 pm on 8 May, 2023", "2026-12-08")
    assert text.startswith("2023-05-08")
    assert "1:56 pm on 8 May, 2023" in text
    assert prompt_current_date(None, "2026-12-08") == "2026-12-08"
    assert prompt_current_date("garbage", "2026-12-08") == "2026-12-08"


def test_session_time_notes_survive_a_merge_document():
    doc = "<MEMORY><HEAD>h</HEAD><DATE>2026-12-08</DATE></MEMORY>"
    merged = ensure_session_time_notes(doc, ["1:56 pm on 8 May, 2023", "2023/04/10"])
    assert collect_session_times(merged) == ["1:56 pm on 8 May, 2023", "2023/04/10"]
    # idempotent
    again = ensure_session_time_notes(merged, ["1:56 pm on 8 May, 2023"])
    assert again.count("1:56 pm on 8 May, 2023") == 1
    assert "<DATE>2026-12-08</DATE>" in merged
    assert "<DATE>2023-05-08</DATE>" in prefer_session_date(merged, "1:56 pm on 8 May, 2023")


def test_collect_session_times_handles_bracket_and_note_forms():
    bracket = "<NOTE>[Session time: 2023/05/07] User: hi there</NOTE>"
    plain = "<NOTE>Session time: 3:00 pm on 2 June, 2023</NOTE>"
    assert collect_session_times(bracket, plain) == [
        "2023/05/07",
        "3:00 pm on 2 June, 2023",
    ]


class RecordingMock(MockLLM):
    def __init__(self):
        super().__init__()
        self.extraction_prompts = []
        self.consolidation_prompts = []

    async def process_message(self, prompt, *a, **k):
        if "Extract the current conversation turn" in prompt:
            self.extraction_prompts.append(prompt)
        if "<CONSOLIDATION_RESULT>" in prompt and "EXISTING_MEMORY" in prompt:
            self.consolidation_prompts.append(prompt)
        return await super().process_message(prompt, *a, **k)


def _rows(tmp_path):
    return sqlite3.connect(tmp_path / "memory.sqlite").execute(
        "SELECT id, status, document, created_at FROM memory_record ORDER BY created_at"
    ).fetchall()


def test_record_date_created_at_and_prompt_use_the_session_time(tmp_path):
    llm = RecordingMock()
    service = _service(tmp_path, llm)
    try:
        ingest_sessions(
            service,
            [
                Session(
                    "s1",
                    (Turn("Caroline: I went to a support group yesterday.", ()),),
                    when="1:56 pm on 8 May, 2023",
                )
            ],
            "tester",
        )
    finally:
        service.shutdown()
    rows = _rows(tmp_path)
    assert len(rows) == 1
    assert "<DATE>2023-05-08</DATE>" in rows[0][2]
    assert str(datetime.now(UTC).year) not in re.findall(r"<DATE>([^<]*)</DATE>", rows[0][2])[0]
    created = rows[0][3]
    stamp = (
        created
        if isinstance(created, (int, float))
        else datetime.fromisoformat(str(created)).timestamp()
        if not str(created).replace(".", "").isdigit()
        else float(created)
    )
    assert datetime.fromtimestamp(stamp, UTC).strftime("%Y-%m-%d") == "2023-05-08"
    assert llm.extraction_prompts, "extraction never ran"
    assert "Date: 2023-05-08" in llm.extraction_prompts[0]
    assert "Resolve relative expressions" in llm.extraction_prompts[0]


def test_no_session_time_keeps_the_wall_clock_date(tmp_path):
    service = _service(tmp_path, MockLLM())
    try:
        ingest_sessions(
            service, [Session("s1", (Turn("A fact without a date.", ()),))], "tester"
        )
    finally:
        service.shutdown()
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    assert f"<DATE>{today}</DATE>" in _rows(tmp_path)[0][2]


class MergingMock(RecordingMock):
    """Consolidation merges the older record into a document with no dates."""

    async def process_message(self, prompt, *a, **k):
        if "<CONSOLIDATION_RESULT>" in prompt and "EXISTING_MEMORY" in prompt:
            self.consolidation_prompts.append(prompt)
            ids = re.findall(r'<EXISTING_MEMORY id="([^"]+)">', prompt)
            self._usage.calls += 1
            return (
                "<CONSOLIDATION_RESULT>\n"
                f'<ACTION id="{ids[0]}" type="MERGE"/>\n'
                f'<MERGED_MEMORY for="{ids[0]}"><MEMORY><HEAD>merged head with '
                "scout dog fact</HEAD><DATE>2026-12-08</DATE></MEMORY></MERGED_MEMORY>\n"
                "</CONSOLIDATION_RESULT>"
            )
        return await super().process_message(prompt, *a, **k)


def test_consolidation_uses_session_time_and_the_merged_record_keeps_it(tmp_path):
    llm = MergingMock()
    service = _service(tmp_path, llm)
    try:
        ingest_sessions(
            service,
            [
                Session(
                    "s1",
                    (Turn("Caroline: Scout the dog is my new pet.", ()),),
                    when="1:56 pm on 8 May, 2023",
                ),
                Session(
                    "s2",
                    (Turn("Caroline: Scout the dog learned a new trick today.", ()),),
                    when="3:10 pm on 20 June, 2023",
                ),
            ],
            "tester",
        )
    finally:
        service.shutdown()
    assert llm.consolidation_prompts, "consolidation never ran"
    assert "Current date: 2023-06-20" in llm.consolidation_prompts[0]
    active = [row for row in _rows(tmp_path) if row[1] == "active"]
    assert len(active) == 1
    document = active[0][2]
    assert "<DATE>2023-06-20</DATE>" in document
    # Both session times survive even though the merged text carried none.
    times = collect_session_times(document)
    assert "3:10 pm on 20 June, 2023" in times
    assert "1:56 pm on 8 May, 2023" in times


def test_gate_folds_plurals_and_comparison_filler():
    q = retrieval._words("What is the other hobby you enjoy apart from grilling?")
    evidence = retrieval._words("User enjoys grilling and gambling. Their hobbies include cooking")
    assert {"hobby", "enjoy", "grilling"} <= q & evidence
    assert not ({"other", "apart"} & q)
    assert retrieval._fold_plural("hobbies") == "hobby"
    assert retrieval._fold_plural("class") == "class" and retrieval._fold_plural("status") == "status"
