"""Query-focused views of stored memory records for the select and answer steps.

AgentCrew's discovery output shows one engine-chosen unit per record, which can
be an unrelated line of a long consolidated record. These helpers read the same
canonical records the hydrate step returns and pick the lines that best match the
question, so the selector sees comparable evidence for each candidate and the
answerer sees a short, ordered fact list instead of raw XML.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from agentcrew_ltm.modules.memory.retrieval import STOP_WORDS
from agentcrew_ltm.modules.memory.session_time import collect_session_times

_TOKEN = re.compile(r"[A-Za-z0-9']+")
_SESSION_NOTE = re.compile(r"^\W*session time:", re.IGNORECASE)
_SUFFIXES = ("ingly", "ing", "edly", "ed", "es", "s")


def stem(word: str) -> str:
    word = word.lower().strip("'")
    for suffix in _SUFFIXES:
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def query_stems(query: str) -> list[str]:
    """Content-word stems of a question, using AgentCrew's own stop words."""
    seen: dict[str, None] = {}
    for token in _TOKEN.findall(query.lower()):
        if token in STOP_WORDS or len(token) < 2:
            continue
        seen[stem(token)] = None
    return list(seen)


@dataclass
class RecordView:
    memory_id: str
    head: str = ""
    date: str = ""
    session_times: list[str] = field(default_factory=list)
    # "" for an active record. "superseded" when explicit selection returned a
    # historical source (AgentCrew 847e19a); superseded_by names its replacement.
    lifecycle: str = ""
    superseded_by: str = ""
    # (kind, text) pairs in document order: note, insight, entity, flow
    lines: list[tuple[str, str]] = field(default_factory=list)


_SPEAKER = re.compile(r"^\W*(user|assistant|speaker\s*[12])\b", re.IGNORECASE)


def speaker_tag(text: str) -> str:
    """"[user]" or "[assistant]" for a fact the record attributes to one chat
    participant ("User likes...", "Assistant said..."), else "". Persona-chat
    records carry the speaker as the first word of each fact."""
    found = _SPEAKER.match(text)
    if not found:
        return ""
    name = found.group(1).lower().replace(" ", "")
    return {"speaker1": "[user]", "speaker2": "[assistant]"}.get(name, f"[{name}]")


def tagged(text: str) -> str:
    tag = speaker_tag(text)
    return f"{tag} {text}" if tag else text


def has_two_speakers(view: "RecordView") -> bool:
    tags = {speaker_tag(text) for _, text in view.lines}
    tags.discard("")
    return len(tags) >= 2


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def parse_record(memory_id: str, document: str) -> RecordView:
    view = RecordView(memory_id=memory_id)
    view.session_times = collect_session_times(document)
    try:
        root = ET.fromstring(document.strip())
    except ET.ParseError:
        view.head = _clean(re.sub(r"<[^>]+>", " ", document))[:300]
        return view
    view.head = _clean(root.findtext("HEAD"))
    view.date = _clean(root.findtext("DATE"))
    seen: set[str] = set()

    def add(kind: str, text: str) -> None:
        text = _clean(text)
        key = text.lower()
        if not text or key in seen or _SESSION_NOTE.match(text):
            return
        seen.add(key)
        view.lines.append((kind, text))

    for note in root.iter("NOTE"):
        add("note", note.text or "")
    for insight in root.iter("INSIGHT"):
        add("insight", insight.text or "")
    for entity in root.iter("ENTITY"):
        name = _clean(entity.findtext("NAME"))
        desc = _clean(entity.findtext("DESC"))
        add("entity", f"{name}: {desc}" if name and desc else name or desc)
    for tag in ("INTENT", "OUTCOME"):
        for node in root.iter(tag):
            for paragraph in re.split(r"\n\s*\n", node.text or ""):
                add("flow", paragraph)
    return view


def _line_stems(text: str) -> set[str]:
    return {stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOP_WORDS}


def line_weights(views: list[RecordView], stems: list[str]) -> dict[str, float]:
    """Rarer query words count more, measured across all candidate lines."""
    total = 0
    document_frequency = dict.fromkeys(stems, 0)
    for view in views:
        for _, text in view.lines:
            total += 1
            line = _line_stems(text)
            for item in stems:
                if item in line:
                    document_frequency[item] += 1
    return {
        item: math.log(2 + total / (1 + count))
        for item, count in document_frequency.items()
    }


def _window(text: str, stems: list[str], width: int) -> str:
    if len(text) <= width:
        return text
    lowered = text.lower()
    first = len(text)
    for token in _TOKEN.finditer(lowered):
        if stem(token.group(0)) in stems:
            first = token.start()
            break
    if first >= len(text):
        return text[: width - 1].rstrip() + "…"
    start = max(0, first - width // 3)
    end = min(len(text), start + width)
    piece = text[start:end].strip()
    return ("…" if start else "") + piece + ("…" if end < len(text) else "")


def best_lines(
    view: RecordView,
    stems: list[str],
    weights: dict[str, float],
    count: int,
    width: int,
    *,
    follow: int = 0,
) -> list[str]:
    """Top `count` lines by weighted word match, then up to `follow` neighbours.

    Notes are stored in conversation order, so the line after a matching question
    or topic line often holds the answer ("asked about country music" then
    "likes Taylor Swift"). The neighbour has no word in common with the question,
    so word matching alone would miss it.
    """
    scored = []
    for index, (kind, text) in enumerate(view.lines):
        line = _line_stems(text)
        score = sum(weights.get(item, 0.0) for item in stems if item in line)
        if score > 0:
            # damp long summary paragraphs so short fact lines are not outranked
            score /= 1 + len(text) / 600
            scored.append((-score, len(text), index))
    scored.sort()
    picked = [index for *_, index in scored[:count]]
    out: list[int] = list(picked)
    extra = 0
    for index in picked:
        nxt = index + 1
        if extra >= follow or nxt >= len(view.lines) or nxt in out:
            continue
        kind, text = view.lines[nxt]
        if kind == view.lines[index][0] and kind != "flow" and len(text) <= width:
            out.append(nxt)
            extra += 1
    return [_window(view.lines[index][1], stems, width) for index in out]


def _when(view: RecordView, fallback: str = "") -> str:
    date = view.date or fallback
    if view.session_times:
        return f"{date} (session time: {'; '.join(view.session_times[:3])})".strip()
    return date


def selector_entry(
    index: int,
    view: RecordView,
    stems: list[str],
    weights: dict[str, float],
    *,
    confidence: str = "",
    fallback_date: str = "",
    lines: int = 4,
    width: int = 230,
) -> str:
    out = [f"{index}. Memory ID: {view.memory_id}"]
    when = _when(view, fallback_date)
    if when:
        out.append(f"   Session date: {when}")
    if confidence:
        out.append(f"   Match confidence: {confidence}")
    if view.head:
        out.append(f"   Headline: {_window(view.head, stems, 200)}")
    matched = best_lines(view, stems, weights, lines, width, follow=2)
    if matched:
        out.append("   Best-matching facts:")
        out.extend(f"   - {tagged(item)}" for item in matched)
    else:
        out.append("   Best-matching facts: none of the stored facts share the question's words")
    return "\n".join(out)


def hydrated_entry(
    index: int,
    view: RecordView,
    stems: list[str],
    weights: dict[str, float],
    *,
    fallback_date: str = "",
    budget: int = 6000,
) -> str:
    out = [f"Record {index} (Memory ID: {view.memory_id})"]
    when = _when(view, fallback_date)
    if when:
        out.append(f"Session date: {when}")
    if view.lifecycle == "superseded":
        out.append(
            "Status: superseded historical record"
            + (f" (replaced by {view.superseded_by})" if view.superseded_by else "")
            + ". Its facts were true at its session date and may have changed since."
        )
    if view.head:
        out.append(f"Summary: {view.head}")
    if has_two_speakers(view):
        out.append(
            "Speakers: [user] and [assistant] mark which chat participant each fact is attributed to."
        )
    top = best_lines(view, stems, weights, 6, 420, follow=3)
    used = {text for text in top}
    if top:
        out.append("Facts most relevant to the question:")
        out.extend(f"- {tagged(item)}" for item in top)
    spent = sum(len(x) for x in out)
    others = []
    for kind, text in view.lines:
        if kind == "flow":
            continue
        if _window(text, stems, 420) in used:
            continue
        if spent + len(text) > budget:
            break
        others.append(f"- {tagged(text)}")
        spent += len(text)
    if others:
        out.append("Other recorded facts:")
        out.extend(others)
    return "\n".join(out)
