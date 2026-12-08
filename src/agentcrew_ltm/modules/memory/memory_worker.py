# Vendored from AgentCrew (Apache-2.0) https://github.com/saigontechnology/AgentCrew
# Upstream commit ab70078ea1cf9fd3c65122dd60b11815e283bc40 (2026-12-07).
# Copyright 2025 Saigon Technology. See LICENSE and NOTICE.
"""Queue-backed memory store worker with backend-neutral record building.

The builder owns extraction (MEM-501); a persistence backend owns storage;
this worker owns queue/thread lifecycle and the bounded consolidation flow.
"""

from __future__ import annotations

import asyncio
import queue
from datetime import UTC, datetime
from threading import Event, Thread
from typing import TYPE_CHECKING, Any

import xmltodict
from loguru import logger

from agentcrew_ltm.modules.prompts.constants import CONSOLIDATION_PROMPT

from . import provenance
from .memory_record_builder import (
    BuiltMemoryRecord,
    MemoryRecordBuilder,
    build_consolidation_query,
    parse_xml_block,
)
from .session_time import (
    collect_session_times,
    ensure_session_time_notes,
    prefer_session_date,
    prompt_current_date,
)

if TYPE_CHECKING:
    from agentcrew_ltm.modules.llm.base import BaseLLMService

DEFAULT_QUEUE_TIMEOUT = 5.0
MAX_QUEUE_SIZE = 1000
WORKER_THREAD_NAME = "ChromaMemoryWorker"
CONSOLIDATION_EVERY_N = 5
CONSOLIDATION_CANDIDATE_LIMIT = 5


# ChromaMemoryPersistence (vector storage and embedding hooks) is not part of
# this copy. MemoryWorker is unchanged and runs against SQLiteMemoryPersistence.


class MemoryWorker:
    def __init__(
        self,
        llm_service: BaseLLMService | None = None,
        persistence: Any | None = None,
        thread_name: str = WORKER_THREAD_NAME,
    ):
        self.llm_service = llm_service
        self._persistence = persistence
        self._builder = MemoryRecordBuilder(llm_service)
        self._thread_name = thread_name

        self.current_conversation_context: dict[tuple[str, str], Any] = {}
        self._store_count_by_session: dict[tuple[str, str], int] = {}

        self._conversation_queue: queue.Queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self._memory_thread: Thread | None = None
        self._memory_stop_event = Event()

    def clear_context(
        self, agent_name: str | None = None, session_id: str | None = None
    ) -> None:
        """Invalidate extraction state and counters within the requested scope."""
        for state in (self.current_conversation_context, self._store_count_by_session):
            for key in list(state):
                if (agent_name is None or key[0] == agent_name) and (
                    session_id is None or key[1] == session_id
                ):
                    state.pop(key, None)

    @property
    def context_embedding(self) -> list:
        return getattr(self._persistence, "context_embedding", [])

    @context_embedding.setter
    def context_embedding(self, value: list) -> None:
        if hasattr(self._persistence, "context_embedding"):
            self._persistence.context_embedding = value

    def start(self):
        if self._memory_thread is None or not self._memory_thread.is_alive():
            self._memory_stop_event.clear()
            self._memory_thread = Thread(
                target=self._worker_loop, name=self._thread_name, daemon=True
            )
            self._memory_thread.start()

    def stop(self):
        if self._memory_thread and self._memory_thread.is_alive():
            self._memory_stop_event.set()
            try:
                self._conversation_queue.put({"type": "shutdown"}, timeout=1.0)
            except queue.Full:
                logger.warning("Could not send shutdown signal to memory worker")
            self._memory_thread.join(timeout=10.0)

    def shutdown(self):
        self.stop()

    def queue_store(self, operation_data: dict) -> bool:
        try:
            if "action_trace" in operation_data:
                self._conversation_queue.put_nowait(operation_data)
            else:
                self._conversation_queue.put(operation_data, timeout=1.0)
            logger.debug(
                f"Queued conversation storage: {operation_data.get('operation_id', '')}"
            )
            return True
        except queue.Full:
            logger.warning("Memory queue full, dropping conversation storage")
            return False

    def get_queue_status(self) -> dict[str, Any]:
        return {
            "queue_size": self._conversation_queue.qsize(),
            "worker_alive": self._memory_thread.is_alive()
            if self._memory_thread
            else False,
            "max_queue_size": MAX_QUEUE_SIZE,
        }

    def _worker_loop(self):
        """Finalize worker-owned tasks and async generators before loop teardown."""
        with asyncio.Runner() as runner:
            while True:
                try:
                    operation_data = self._conversation_queue.get(
                        timeout=DEFAULT_QUEUE_TIMEOUT
                    )

                    if operation_data.get("type") == "shutdown":
                        break

                    runner.run(self._store_conversation_internal(operation_data))
                    self._conversation_queue.task_done()

                except queue.Empty:
                    if self._memory_stop_event.is_set():
                        break
                    continue
                except Exception as e:
                    logger.error(f"Memory worker error: {e}")

    async def _store_conversation_internal(self, operation_data: dict[str, Any]):
        receipt = operation_data.get("storage_receipt")
        if receipt is not None:
            receipt["status"] = "processing"
        try:
            if self._persistence is None:
                if receipt is not None:
                    receipt["status"] = "failed"
                logger.error("Memory worker: persistence backend not set")
                return
            readiness = self._persistence.readiness_error()
            if readiness:
                if receipt is not None:
                    receipt["status"] = "failed"
                logger.error(readiness)
                return

            context_key = (operation_data["agent_name"], operation_data["session_id"])
            built = await self._builder.build(
                operation_data,
                self.current_conversation_context.get(context_key, ""),
            )
            if built is None:
                if receipt is not None:
                    receipt["status"] = "skipped"
                return
            memory_id = self._persistence.persist(operation_data, built)
            if not isinstance(memory_id, str) or not memory_id.strip():
                raise provenance.MemoryFamilyError(
                    "Persistence returned no canonical identity"
                )
            if receipt is not None:
                receipt["status"] = "stored"
                receipt["memory_id"] = memory_id
            self.current_conversation_context[context_key] = built.document

            logger.debug(f"Stored conversation: {operation_data['operation_id']}")

            count = self._store_count_by_session.get(context_key, 0)
            if count % CONSOLIDATION_EVERY_N == 0:
                await self._consolidate_related_memories(
                    operation_data, built, memory_id
                )
            self._store_count_by_session[context_key] = count + 1

        except Exception as e:
            if receipt is not None:
                receipt["status"] = "failed"
            logger.error(
                f"Failed to store conversation {operation_data.get('operation_id')}: {e}"
            )

    async def _consolidate_related_memories(
        self,
        operation_data: dict[str, Any],
        built: BuiltMemoryRecord,
        memory_id: str,
    ):
        try:
            candidates = self._persistence.consolidation_candidates(
                operation_data, built, memory_id
            )
            if not candidates:
                return

            logger.info("Consolidation comparing {} candidates", len(candidates))

            merged_document, ids_to_supersede = await self._merge_with_candidates(
                operation_data, built, candidates, memory_id
            )
            if merged_document is not None or ids_to_supersede:
                from .resources import enforce_resources

                source_documents = [
                    built.document,
                    *(
                        candidate["document"]
                        for candidate in candidates
                        if candidate["id"] in ids_to_supersede
                    ),
                ]
                merged_document = enforce_resources(
                    merged_document or built.document,
                    (),
                    tuple(source_documents),
                )
                # Keep every source session time in the surviving document, and
                # stamp DATE with the current conversation's session time.
                session_times = collect_session_times(*source_documents)
                current_session_time = operation_data.get("session_time")
                if current_session_time:
                    session_times = [current_session_time, *session_times]
                merged_document = ensure_session_time_notes(
                    merged_document, session_times
                )
                merged_document = prefer_session_date(
                    merged_document, current_session_time
                )
                self._persistence.apply_consolidation(
                    operation_data, built, memory_id, merged_document, ids_to_supersede
                )
            if merged_document is not None:
                context_key = (
                    operation_data["agent_name"],
                    operation_data["session_id"],
                )
                self.current_conversation_context[context_key] = merged_document
        except Exception:
            logger.warning("Consolidation failed (non-fatal)")

    async def _merge_with_candidates(
        self,
        operation_data: dict[str, Any],
        built: BuiltMemoryRecord,
        candidates: list[dict[str, Any]],
        memory_id: str,
    ) -> tuple[str | None, list[str]]:
        if not self.llm_service:
            return None, []

        candidates_xml = "\n".join(
            f'<EXISTING_MEMORY id="{candidate["id"]}">\n{candidate["document"]}\n</EXISTING_MEMORY>'
            for candidate in candidates
        )

        prompt = (
            CONSOLIDATION_PROMPT.replace(
                "{current_date}",
                prompt_current_date(
                    operation_data.get("session_time"),
                    datetime.now(UTC).strftime("%Y-%m-%d"),
                ),
            )
            .replace("{current_memory}", built.document)
            .replace("{existing_memories}", candidates_xml)
            .replace("{agent_name}", operation_data["agent_name"])
        )

        result_text = None
        for attempt in range(3):
            try:
                result_text = await self.llm_service.process_message(prompt)
                if "<CONSOLIDATION_RESULT>" not in result_text:
                    raise ValueError("Missing <CONSOLIDATION_RESULT> block")
                break
            except Exception:
                logger.warning("Consolidation LLM attempt {}/3 failed", attempt + 1)
                continue

        if not result_text or "<CONSOLIDATION_RESULT>" not in result_text:
            return None, []

        return self._parse_consolidation_result(
            result_text, candidates, operation_data["agent_name"], memory_id
        )

    def _parse_consolidation_result(
        self,
        result_text: str,
        candidates: list[dict[str, Any]],
        agent_name: str,
        memory_id: str,
    ) -> tuple[str | None, list[str]]:
        try:
            parsed = parse_xml_block(result_text, "CONSOLIDATION_RESULT")
            if not parsed or not isinstance(parsed.get("CONSOLIDATION_RESULT"), dict):
                raise ValueError("Malformed consolidation result")
            result = parsed["CONSOLIDATION_RESULT"]
            if set(result) - {"ACTION", "MERGED_MEMORY"}:
                raise ValueError("Unexpected consolidation result fields")
            actions = result.get("ACTION") or []
            actions = [actions] if isinstance(actions, dict) else actions
            merged = result.get("MERGED_MEMORY") or []
            merged = [merged] if isinstance(merged, dict) else merged
            valid = {candidate["id"] for candidate in candidates}
            if (
                len(valid) != len(candidates)
                or memory_id in valid
                or not isinstance(actions, list)
                or not isinstance(merged, list)
            ):
                raise ValueError("Invalid consolidation candidates or actions")
            seen = set()
            supersede = []
            final_document = None
            merge_ids = set()
            documents = {}
            for item in merged:
                if (
                    not isinstance(item, dict)
                    or set(item) != {"@for", "MEMORY"}
                    or item.get("@for") not in valid
                    or item.get("@for") in documents
                ):
                    raise ValueError("Invalid merged memory identity")
                memory = item.get("MEMORY")
                if (
                    not isinstance(memory, dict)
                    or not isinstance(memory.get("HEAD"), str)
                    or not memory["HEAD"].strip()
                ):
                    raise ValueError("Invalid merged memory document")
                documents[item["@for"]] = xmltodict.unparse(
                    {"MEMORY": memory}, pretty=True, full_document=False
                )
            for action in actions:
                if not isinstance(action, dict):
                    raise TypeError("Malformed consolidation action")
                if set(action) != {"@id", "@type"}:
                    raise ValueError("Unexpected consolidation action fields")
                key, kind = action.get("@id"), action.get("@type")
                if (
                    key not in valid
                    or key in seen
                    or kind not in {"KEEP", "MERGE", "DISCARD"}
                ):
                    raise ValueError("Invalid or conflicting consolidation action")
                seen.add(key)
                if kind == "MERGE":
                    if merge_ids:
                        raise ValueError("Multiple merge actions are not supported")
                    if key not in documents:
                        raise ValueError("Merge action has no valid document")
                    merge_ids.add(key)
                    final_document = documents[key]
                if kind != "KEEP":
                    supersede.append(key)
            if set(documents) != merge_ids:
                raise ValueError("Unmatched merged memory document")
            return final_document, supersede
        except Exception:
            logger.warning("Invalid consolidation result skipped without mutation")
            return None, []
