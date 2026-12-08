"""Tests for the ported upstream hydration fix (AgentCrew 847e19a) and how the
benchmark's answerer consumes its explicit-selection output."""

import asyncio

import pytest

from agentcrew_ltm.modules.memory.memory_worker import MemoryWorker
from agentcrew_ltm.modules.memory.sqlite_service import SQLiteMemoryService
from agentcrew_ltm.modules.memory.tool import (
    MemoryToolContext,
    get_memory_retrieve_tool_handler,
)
from agentcrew_ltm.modules.memory.types import MemoryQuery, MemoryRecord
from agentcrew_memory_eval import answer as answer_module
from agentcrew_memory_eval.benchmarks.base import Question
from agentcrew_memory_eval.evidence import hydrated_entry, parse_record, query_stems, line_weights
from agentcrew_memory_eval.llm import MockLLM

AGENT = "tester"
STAMP = 1767312000


def _record(key, session="earlier", detail=None):
    detail = detail or f"Original detail {key}"
    doc = (
        f"<MEMORY><DATE>2023-05-01</DATE><HEAD>Hiking boots {key}</HEAD>"
        f"<CONVERSATION_NOTES><NOTE>{detail}</NOTE></CONVERSATION_NOTES></MEMORY>"
    )
    return MemoryRecord(key, AGENT, session, doc, STAMP, STAMP)


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(MemoryWorker, "start", lambda self: None)
    svc = SQLiteMemoryService(tmp_path / "m.sqlite", MockLLM())
    svc.session_id = "benchmark-question"
    yield svc
    svc.shutdown()


def _handler(service):
    return get_memory_retrieve_tool_handler(
        MemoryToolContext(agent_name=AGENT, memory_service=service)
    )


def test_explicit_ids_bypass_the_lexical_gate(service):
    """Hydration must return a selected record even when the query shares no terms."""
    service._repository.upsert_record(_record("a"))
    out = asyncio.run(
        _handler(service)(
            query="completely unrelated astronomy question",
            detail="full",
            limit=3,
            memory_ids=["a"],
        )
    )
    assert out.startswith("Explicit memory selections:")
    assert "Record:" in out and "Original detail a" in out


def test_superseded_source_is_hydrated_with_original_content_and_lifecycle(service):
    repo = service._repository
    repo.upsert_record(_record("source"))
    repo.upsert_record(_record("parent", "other", "Replacement detail"))
    repo.apply_consolidation("parent", AGENT, None, ["source"])
    # Discovery still only sees the active record.
    hits = service.search_structured(MemoryQuery("hiking boots", AGENT, "benchmark-question")).hits
    assert [h.memory_id for h in hits] == ["parent"]
    out = asyncio.run(
        _handler(service)(query="boots", detail="full", limit=3, memory_ids=["source"])
    )
    assert "Original detail source" in out and "Replacement detail" not in out
    blocks = answer_module._hydrated_blocks(out)
    assert blocks[0]["meta"]["lifecycle"] == "superseded"
    assert blocks[0]["meta"]["superseded_by"] == "parent"


def test_unavailable_ids_are_reported_not_parsed_as_records(service):
    service._repository.upsert_record(_record("a"))
    out = asyncio.run(
        _handler(service)(
            query="hiking boots", detail="full", limit=5, memory_ids=["a", "ghost"]
        )
    )
    blocks = answer_module._hydrated_blocks(out)
    assert [b["id"] for b in blocks] == ["a", "ghost"]
    assert blocks[0]["record"] and blocks[1]["record"] is None
    assert answer_module._hydrated_records(out) == [("a", blocks[0]["record"])]


def test_current_session_record_stays_excluded_even_when_selected(service):
    service._repository.upsert_record(_record("mine", session="benchmark-question"))
    out = asyncio.run(
        _handler(service)(query="boots", detail="full", limit=3, memory_ids=["mine"])
    )
    assert "Original detail mine" not in out


def test_legacy_output_without_selection_lines_still_parses():
    legacy = (
        "Found relevant memories:\n\n1. [memory:x#abc]\n   Memory ID: x\n"
        "   Citation: memory:x#abc\n   Date: 2023-05-01\n"
        "   Record: <MEMORY><HEAD>H</HEAD></MEMORY>\n   Confidence: high"
    )
    blocks = answer_module._hydrated_blocks(legacy)
    assert blocks[0]["id"] == "x" and blocks[0]["record"].startswith("<MEMORY>")
    assert blocks[0]["meta"] == {}


def test_record_view_flags_superseded_history():
    view = parse_record("s", "<MEMORY><DATE>2023-05-01</DATE><HEAD>H</HEAD>"
                             "<CONVERSATION_NOTES><NOTE>Weight was 80kg</NOTE></CONVERSATION_NOTES></MEMORY>")
    stems = query_stems("What was the weight?")
    entry = hydrated_entry(1, view, stems, line_weights([view], stems))
    assert "Status: superseded" not in entry
    view.lifecycle, view.superseded_by = "superseded", "parent"
    entry = hydrated_entry(1, view, stems, line_weights([view], stems))
    assert "Status: superseded historical record (replaced by parent)" in entry


def test_answer_pipeline_end_to_end_uses_explicit_selection(tmp_path):
    from agentcrew_memory_eval.ingest import ingest_sessions
    from agentcrew_memory_eval.benchmarks.base import Session, Turn

    llm = MockLLM()
    service = SQLiteMemoryService(tmp_path / "e2e.sqlite", llm)
    ingest_sessions(
        service, [Session("s1", (Turn("Caroline: I adopted a dog named Scout.", ()),))], AGENT
    )
    q = Question("q1", "What dog did Caroline adopt?", "Scout", "single-hop", {})
    try:
        answer, trace = asyncio.run(
            answer_module.answer_question_traced(
                service, llm, AGENT, q, instructions="Answer.", abstain="None"
            )
        )
    finally:
        service.shutdown()
    assert "Scout" in answer
    assert trace.unavailable == []


def test_numbered_paragraphs_inside_a_record_do_not_split_its_block(service):
    """A blank line then "2. " inside the record's XML used to cut the record short."""
    detail = "Trip plan:\n\n1. Book the cabin\n\n2. Caught 12 largemouth bass last time\n\n3. Pack lures"
    service._repository.upsert_record(_record("m1", detail=detail))
    service._repository.upsert_record(_record("m2"))
    out = asyncio.run(
        _handler(service)(query="bass", detail="full", limit=3, memory_ids=["m1", "m2"])
    )
    blocks = answer_module._hydrated_blocks(out)
    assert [b["id"] for b in blocks] == ["m1", "m2"]
    view = parse_record(blocks[0]["id"], blocks[0]["record"])
    assert any("12 largemouth bass" in text for _, text in view.lines)
    assert "Original detail m2" in blocks[1]["record"]
