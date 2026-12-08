import re
import sqlite3
from pathlib import Path

import pytest

from agentcrew_ltm.modules.memory.sqlite_service import SQLiteMemoryService
from agentcrew_ltm.modules.memory.tool import get_memory_retrieve_tool_handler
from agentcrew_ltm.modules.memory.tool import MemoryToolContext
from agentcrew_memory_eval.ingest import ingest_sessions, wait_for_memory
from agentcrew_memory_eval.benchmarks.base import Session, Turn
from agentcrew_memory_eval.llm import MockLLM


class DiscardingMock(MockLLM):
    async def process_message(self, prompt, temperature=0, model_id=None, max_tokens=4096):
        if "<CONSOLIDATION_RESULT>" in prompt and "EXISTING_MEMORY" in prompt:
            ids = re.findall(r'<EXISTING_MEMORY id="([^"]+)">', prompt)
            actions = "\n".join(f'<ACTION id="{memory_id}" type="DISCARD"/>' for memory_id in ids)
            self._usage.calls += 1
            return f"<CONSOLIDATION_RESULT>\n{actions}\n</CONSOLIDATION_RESULT>"
        return await super().process_message(
            prompt, temperature=temperature, model_id=model_id, max_tokens=max_tokens
        )


def _service(tmp_path: Path, llm) -> SQLiteMemoryService:
    return SQLiteMemoryService(tmp_path / "memory.sqlite", llm)


def test_vendored_memory_engine_does_not_import_chromadb():
    root = Path(__file__).parents[1] / "src" / "agentcrew_ltm" / "modules" / "memory"
    for path in root.rglob("*.py"):
        text = path.read_text().lower()
        assert "import chromadb" not in text
        assert "from chromadb" not in text


def test_extraction_is_stored_and_retrieved_with_the_upstream_tool(tmp_path):
    llm = MockLLM()
    service = _service(tmp_path, llm)
    try:
        stored = ingest_sessions(
            service,
            [
                Session(
                    "s1",
                    (
                        Turn(
                            "Caroline: I adopted a dog named Scout yesterday.",
                            ("Melanie: Scout is a lovely name.",),
                        ),
                    ),
                )
            ],
            "tester",
        )
        assert stored == 1
        handler = get_memory_retrieve_tool_handler(
            MemoryToolContext(agent_name="tester", memory_service=service)
        )
        import asyncio

        discovered = asyncio.run(handler(query="What dog did Caroline adopt?", detail="summary", limit=5))
        assert "Scout" in discovered
        memory_id = discovered.split("Memory ID:", 1)[1].split()[0]
        hydrated = asyncio.run(
            handler(
                query="What dog did Caroline adopt?",
                detail="full",
                limit=1,
                memory_ids=[memory_id],
            )
        )
        assert "Record:" in hydrated
        assert "Scout" in hydrated
    finally:
        service.shutdown()


def test_two_turns_in_one_session_merge_into_one_active_record(tmp_path):
    llm = MockLLM()
    service = _service(tmp_path, llm)
    try:
        ingest_sessions(
            service,
            [
                Session(
                    "s1",
                    (
                        Turn("The first fact is alpha-token.", ()),
                        Turn("The second fact is beta-token.", ()),
                    ),
                )
            ],
            "tester",
        )
        rows = sqlite3.connect(tmp_path / "memory.sqlite").execute(
            "SELECT id, status, document FROM memory_record"
        ).fetchall()
        active = [row for row in rows if row[1] == "active"]
        assert len(active) == 1
        assert "alpha-token" in active[0][2]
        assert "beta-token" in active[0][2]
    finally:
        service.shutdown()


def test_consolidation_discard_marks_the_older_record_superseded(tmp_path):
    llm = DiscardingMock()
    service = _service(tmp_path, llm)
    phrase = "violet-orchid alpha-token secret-code calibration"
    try:
        ingest_sessions(
            service,
            [
                Session("s1", (Turn(phrase, ()),)),
                Session("s2", (Turn(phrase + " confirmed", ()),)),
            ],
            "tester",
        )
        rows = dict(
            sqlite3.connect(tmp_path / "memory.sqlite").execute(
                "SELECT id, status FROM memory_record"
            )
        )
        assert rows["s1_tester"] == "superseded"
        assert rows["s2_tester"] == "active"
    finally:
        service.shutdown()


def test_worker_wait_times_out_when_nothing_is_queued(tmp_path):
    service = _service(tmp_path, MockLLM())
    try:
        wait_for_memory(service, timeout=1)
    finally:
        service.shutdown()


def test_memory_query_rejects_an_empty_lookup():
    from agentcrew_ltm.modules.memory.types import MemoryQuery

    with pytest.raises(ValueError):
        MemoryQuery(query="???", agent_name="tester", current_session_id="s")
