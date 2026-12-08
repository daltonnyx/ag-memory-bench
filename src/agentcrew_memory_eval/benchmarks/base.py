"""Shared conversation shapes fed to AgentCrew's store_conversation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Turn:
    user_message: str
    assistant_messages: tuple[str, ...] = ()


@dataclass(frozen=True)
class Session:
    session_id: str
    turns: tuple[Turn, ...]
    when: str | None = None


@dataclass(frozen=True)
class Question:
    question_id: str
    question: str
    answer: str
    category: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Sample:
    sample_id: str
    sessions: tuple[Session, ...]
    questions: tuple[Question, ...]


def pair_utterances(utterances: list[tuple[str, str]]) -> tuple[Turn, ...]:
    """Group user/assistant lines the way a chat turn is stored.

    A user line followed by assistant lines is one AgentCrew turn. Leading
    assistant lines become their own user message so they are not dropped.
    """
    turns: list[Turn] = []
    pending_user: list[str] = []
    pending_assistant: list[str] = []

    def flush() -> None:
        if not pending_user and not pending_assistant:
            return
        if pending_user:
            user = "\n".join(pending_user)
            assistants = tuple(pending_assistant)
        else:
            user = "\n".join(pending_assistant)
            assistants = ()
        turns.append(Turn(user, assistants))
        pending_user.clear()
        pending_assistant.clear()

    for role, text in utterances:
        text = (text or "").strip()
        if not text:
            continue
        if role == "assistant":
            pending_assistant.append(text)
            continue
        if pending_assistant and not pending_user:
            flush()
        elif pending_user and pending_assistant:
            flush()
        pending_user.append(text)
    flush()
    return tuple(turns)


def with_session_time(sessions: list[Session]) -> tuple[Session, ...]:
    """Put the dataset timestamp in the first turn so extraction can see it.

    The memory engine stamps DATE with the clock time of extraction. The
    dialogue time has to be in the turn text or temporal questions lose it.
    """
    stamped: list[Session] = []
    for session in sessions:
        if not session.when or not session.turns:
            stamped.append(session)
            continue
        first, *rest = session.turns
        prefix = f"[Session time: {session.when}]\n{first.user_message}"
        stamped.append(
            Session(
                session.session_id,
                (Turn(prefix, first.assistant_messages), *rest),
                session.when,
            )
        )
    return tuple(stamped)


def read_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("<!") or stripped.lower().startswith("<html"):
        raise ValueError(f"{path} looks like HTML, not a dataset. Download it again.")
    return text
