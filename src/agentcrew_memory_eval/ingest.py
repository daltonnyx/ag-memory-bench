"""Feed benchmark sessions through the memory worker, one session at a time."""

from __future__ import annotations

import time

from agentcrew_ltm.modules.memory.sqlite_service import SQLiteMemoryService
from agentcrew_memory_eval.benchmarks.base import Session

QUESTION_SESSION = "benchmark-question"


def wait_for_memory(service: SQLiteMemoryService, timeout: float = 300) -> None:
    """Block until every queued store has been processed."""
    pending = service._worker._conversation_queue
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        thread = service._worker._memory_thread
        alive = thread is not None and thread.is_alive()
        if pending.unfinished_tasks == 0 and pending.qsize() == 0:
            return
        if not alive and pending.unfinished_tasks:
            raise RuntimeError("memory worker stopped with stores still queued")
        time.sleep(0.02)
    raise TimeoutError("memory worker did not finish queued stores")


def ingest_sessions(
    service: SQLiteMemoryService,
    sessions: tuple[Session, ...] | list[Session],
    agent_name: str,
) -> int:
    """Store each session's turns in order, then wait, then start the next.

    The worker merges turns that share a session id into one record and
    consolidates every fifth store. Waiting at session boundaries keeps that
    order even if several samples run in parallel, because each sample has
    its own service and database.
    """
    stored = 0
    for session in sessions:
        for turn in session.turns:
            user = turn.user_message.strip()
            assistants = [message.strip() for message in turn.assistant_messages if message.strip()]
            if not user and not assistants:
                continue
            if not user:
                user = assistants.pop(0)
            queued = service.store_conversation(
                user,
                assistants,
                agent_name=agent_name,
                session_id=session.session_id,
                session_time=session.when,
            )
            if not queued:
                raise RuntimeError(f"memory queue rejected a turn in {session.session_id}")
            stored += 1
        wait_for_memory(service)
    service.session_id = QUESTION_SESSION
    return stored
