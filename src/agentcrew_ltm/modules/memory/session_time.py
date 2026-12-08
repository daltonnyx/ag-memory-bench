# Vendored-adjacent helper for the AgentCrew SQLite memory engine.
"""Conversation/session time for memory DATE, prompts, and consolidation notes.

When a caller supplies the time the conversation actually happened (a benchmark
session timestamp, for example), extraction and consolidation should resolve
relative phrases such as "yesterday" against that time instead of the wall clock,
and the stored record should keep that time so later merges cannot lose it.
When no session time is supplied, callers keep the previous wall-clock behaviour.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

import xmltodict

SESSION_TIME_NOTE_PREFIX = "Session time: "

_MONTHS = {
    name: index
    for index, name in enumerate(
        (
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ),
        1,
    )
}
_MONTHS.update({name[:3]: index for name, index in list(_MONTHS.items())})

# LoCoMo: "1:56 pm on 8 May, 2023"
_LOCOMO = re.compile(
    r"(?:(?P<hour>\d{1,2}):(?P<minute>\d{2})\s*(?P<ampm>[ap]m)\s+on\s+)?"
    r"(?P<day>\d{1,2})\s+(?P<month>[A-Za-z]+),?\s+(?P<year>\d{4})",
    re.IGNORECASE,
)
# LongMemEval: "2023/04/10 (Mon) 17:50"
_SLASH = re.compile(
    r"(?P<year>\d{4})/(?P<month>\d{1,2})/(?P<day>\d{1,2})"
    r"(?:\s*\([^)]*\))?"
    r"(?:\s+(?P<hour>\d{1,2}):(?P<minute>\d{2}))?"
)
# ISO: "2023-05-08" or "2023-05-08T13:56:00"
_ISO = re.compile(
    r"(?P<year>\d{4})-(?P<month>\d{1,2})-(?P<day>\d{1,2})"
    r"(?:[T ](?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2}))?)?"
)

_NOTE_RE = re.compile(
    r"(?:^|>)\s*Session time:\s*(?P<value>[^\n<\]]+)",
    re.IGNORECASE | re.MULTILINE,
)
_BRACKET_RE = re.compile(
    r"\[Session time:\s*(?P<value>[^\]]+)\]",
    re.IGNORECASE,
)
_DATE_TAG_RE = re.compile(r"<DATE>(?P<value>[^<]*)</DATE>", re.IGNORECASE)


def parse_session_time(value: str | None) -> datetime | None:
    """Parse a dataset session timestamp. Returns an aware UTC datetime or None.

    Dataset clocks have no timezone. They are treated as UTC so the calendar
    date is not shifted.
    """
    if not value or not str(value).strip():
        return None
    text = " ".join(str(value).strip().split())

    match = _ISO.search(text)
    if match and text[:4].isdigit() and "-" in text[:10]:
        return _build(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
            _hour(match.group("hour"), None),
            int(match.group("minute") or 0),
        )

    match = _SLASH.search(text)
    if match and "/" in text[:10]:
        return _build(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
            int(match.group("hour") or 0),
            int(match.group("minute") or 0),
        )

    match = _LOCOMO.search(text)
    if match:
        month = _MONTHS.get(match.group("month").lower())
        if month is None:
            return None
        return _build(
            int(match.group("year")),
            month,
            int(match.group("day")),
            _hour(match.group("hour"), match.group("ampm")),
            int(match.group("minute") or 0),
        )
    return None


def _hour(hour: str | None, ampm: str | None) -> int:
    if not hour:
        return 0
    value = int(hour)
    if ampm:
        marker = ampm.lower()
        if marker == "pm" and value != 12:
            value += 12
        elif marker == "am" and value == 12:
            value = 0
    return value


def _build(year: int, month: int, day: int, hour: int, minute: int) -> datetime | None:
    try:
        return datetime(year, month, day, hour, minute, tzinfo=UTC)
    except ValueError:
        return None


def session_date_label(value: str | None) -> str | None:
    parsed = parse_session_time(value)
    if parsed is None:
        return None
    return parsed.strftime("%Y-%m-%d")


def prompt_current_date(session_time: str | None, fallback: str) -> str:
    """Date string shown to the extraction/consolidation model."""
    label = session_date_label(session_time)
    if label is None:
        return fallback
    original = " ".join(str(session_time).strip().split())
    if original and original != label:
        return f"{label} (conversation session time: {original})"
    return label


def session_time_note(session_time: str) -> str:
    return f"{SESSION_TIME_NOTE_PREFIX}{' '.join(session_time.strip().split())}"


def collect_session_times(*documents: str | None) -> list[str]:
    """Distinct session-time strings already recorded in memory documents."""
    found: list[str] = []
    seen: set[str] = set()
    for document in documents:
        if not document:
            continue
        for pattern in (_BRACKET_RE, _NOTE_RE):
            for match in pattern.finditer(document):
                value = " ".join(match.group("value").strip().split())
                key = value.lower()
                if value and key not in seen:
                    seen.add(key)
                    found.append(value)
    return found


def ensure_session_time_notes(document: str, session_times: list[str]) -> str:
    """Append missing 'Session time: ...' notes so merges cannot drop them."""
    wanted = []
    seen = set()
    for value in session_times:
        cleaned = " ".join((value or "").strip().split())
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            wanted.append(cleaned)
    if not wanted or not document:
        return document
    existing = {value.lower() for value in collect_session_times(document)}
    missing = [value for value in wanted if value.lower() not in existing]
    if not missing:
        return document
    try:
        parsed = xmltodict.parse(document)
    except Exception:
        return document
    memory = parsed.get("MEMORY")
    if not isinstance(memory, dict):
        return document
    notes_container = memory.get("CONVERSATION_NOTES")
    if not isinstance(notes_container, dict):
        notes_container = {}
        memory["CONVERSATION_NOTES"] = notes_container
    notes = notes_container.get("NOTE")
    if notes is None:
        items: list = []
    elif isinstance(notes, list):
        items = list(notes)
    else:
        items = [notes]
    for value in missing:
        items.append(session_time_note(value))
    notes_container["NOTE"] = items
    return xmltodict.unparse(parsed, pretty=True, full_document=False)


def prefer_session_date(document: str, session_time: str | None) -> str:
    """Set <DATE> to the session calendar date when a session time is known."""
    label = session_date_label(session_time)
    if label is None or not document:
        return document
    try:
        parsed = xmltodict.parse(document)
    except Exception:
        return document
    memory = parsed.get("MEMORY")
    if not isinstance(memory, dict):
        return document
    memory["DATE"] = label
    return xmltodict.unparse(parsed, pretty=True, full_document=False)
