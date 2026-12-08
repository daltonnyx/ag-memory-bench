"""Selector step: query-focused candidate view, up to five picks, unsure padding."""

import asyncio
import json

from agentcrew_memory_eval import answer as answer_module
from agentcrew_memory_eval.answer import (
    MAX_SELECTED,
    _discovered_hits,
    _parse_selection,
    _pick,
    answer_question_traced,
)
from agentcrew_memory_eval.benchmarks.base import Question, Session, Turn
from agentcrew_memory_eval.evidence import (
    line_weights,
    parse_record,
    query_stems,
    selector_entry,
)
from agentcrew_memory_eval.ingest import ingest_sessions
from agentcrew_memory_eval.llm import MockLLM
from agentcrew_ltm.modules.memory.sqlite_service import SQLiteMemoryService

MUSIC_QUESTION = (
    "Hey, remember that time we talked about music? "
    "What was the artist you mentioned you could get into?"
)

CONSOLIDATED = """<MEMORY>
  <HEAD>Discussion of volunteering, wrestling and the Mustang project</HEAD>
  <DATE>2023-05-08</DATE>
  <CONVERSATION_NOTES>
    <NOTE>Assistant has been spending time working on the two Mustangs</NOTE>
    <NOTE>Session time: 1:56 pm on 8 May, 2023</NOTE>
    <NOTE>User can get into Taylor Swift music</NOTE>
    <NOTE>Assistant owns two dogs</NOTE>
  </CONVERSATION_NOTES>
</MEMORY>"""

OTHER = """<MEMORY>
  <HEAD>Chat about cars</HEAD>
  <DATE>2023-05-09</DATE>
  <CONVERSATION_NOTES>
    <NOTE>Assistant spends time restoring Mustangs on weekends</NOTE>
    <NOTE>User has no time for cars</NOTE>
  </CONVERSATION_NOTES>
</MEMORY>"""


def test_query_stems_drop_conversational_filler():
    stems = query_stems(MUSIC_QUESTION)
    assert "hey" not in stems and "remember" not in stems and "mention" not in stems
    assert "music" in stems and "artist" in stems


def test_parse_record_keeps_facts_dates_and_session_time_but_not_the_time_note():
    view = parse_record("r1", CONSOLIDATED)
    assert view.date == "2023-05-08"
    assert view.session_times == ["1:56 pm on 8 May, 2023"]
    texts = [text for _, text in view.lines]
    assert "User can get into Taylor Swift music" in texts
    assert not any(text.lower().startswith("session time") for text in texts)


def test_selector_entry_shows_the_best_matching_fact_not_the_first_one():
    views = [parse_record("a", CONSOLIDATED), parse_record("b", OTHER)]
    stems = query_stems(MUSIC_QUESTION)
    weights = line_weights(views, stems)
    entry = selector_entry(1, views[0], stems, weights, confidence="low")
    lines = entry.splitlines()
    first_fact = next(line for line in lines if line.startswith("   - "))
    assert "Taylor Swift" in first_fact
    assert "Session date: 2023-05-08 (session time: 1:56 pm on 8 May, 2023)" in entry
    assert "Match confidence: low" in entry
    # The record with only a weak, generic match shows the weak line, labelled by rank.
    other = selector_entry(2, views[1], stems, weights)
    assert "Taylor Swift" not in other


def test_entry_with_no_matching_words_says_so():
    view = parse_record("c", OTHER)
    entry = selector_entry(1, view, ["music"], {"music": 1.0})
    assert "none of the stored facts share the question's words" in entry


def test_parse_selection_caps_at_five_and_drops_unknown_ids():
    ids = [f"m{i}" for i in range(8)]
    raw = json.dumps({"memory_ids": ids + ["ghost"], "unsure": True})
    chosen, unsure = _parse_selection(raw, ids)
    assert chosen == ids[:MAX_SELECTED] and unsure is True
    assert _parse_selection("not json", ids) == ([], False)
    assert _parse_selection('```json\n{"memory_ids": ["m1"]}\n```', ids) == (["m1"], False)


def _hits(*confidences):
    return [
        {"id": f"m{i}", "confidence": c, "date": "2023-01-01"}
        for i, c in enumerate(confidences)
    ]


def test_unsure_selection_hydrates_more_than_one_candidate():
    hits = _hits("low", "low", "low", "low")
    assert _pick(["m2"], False, hits) == ["m2"]
    assert _pick(["m2"], True, hits) == ["m2", "m0", "m1"]
    assert _pick(["m2", "m3", "m1"], True, hits) == ["m2", "m3", "m1"]


def test_empty_selection_only_hydrates_strong_lexical_matches():
    assert _pick([], False, _hits("low", "low")) == []
    assert _pick([], False, _hits("low", "medium", "high", "high")) == ["m1", "m2"]


def test_discovered_hits_read_rank_order_confidence_and_date():
    text = (
        "Found relevant memories:\n\n1. [memory:a#u1]\n   Memory ID: a\n   Date: 2023-01-02\n"
        "   Confidence: low\n\n2. [memory:b#u2]\n   Memory ID: b\n   Date: 2023-01-03\n"
        "   Confidence: high"
    )
    hits = _discovered_hits(text)
    assert [(h["id"], h["confidence"], h["date"]) for h in hits] == [
        ("a", "low", "2023-01-02"),
        ("b", "high", "2023-01-03"),
    ]


class RecordingMock(MockLLM):
    def __init__(self):
        super().__init__()
        self.select_prompts = []

    async def process_message(self, prompt, *a, **k):
        if prompt.startswith("MEMORY_SELECT"):
            self.select_prompts.append(prompt)
        return await super().process_message(prompt, *a, **k)


def test_selector_prompt_contains_matching_fact_lines_from_the_stored_record(tmp_path):
    llm = RecordingMock()
    service = SQLiteMemoryService(tmp_path / "memory.sqlite", llm)
    try:
        ingest_sessions(
            service,
            [
                Session(
                    "s1",
                    (
                        Turn("User: I can get into Taylor Swift music.", ()),
                        Turn("User: The weather is nice and I walked the dogs.", ()),
                    ),
                    when="1:56 pm on 8 May, 2023",
                )
            ],
            "tester",
        )
        question = Question("q", "What music can I get into, which artist?", "Taylor Swift", "x", {})
        _, trace = asyncio.run(
            answer_question_traced(
                service, llm, "tester", question, instructions="Answer.", abstain="None"
            )
        )
    finally:
        service.shutdown()
    assert llm.select_prompts, "selector never ran"
    prompt = llm.select_prompts[0]
    assert "Best-matching facts:" in prompt
    assert "Taylor Swift" in prompt
    assert "Session date: 2023-05-08" in prompt
    assert trace.discovered and trace.selected


def test_record_view_tags_who_said_what_and_selector_prompt_mentions_participants():
    from agentcrew_memory_eval.evidence import has_two_speakers, hydrated_entry, parse_record, speaker_tag, line_weights, query_stems
    from agentcrew_memory_eval import answer as answer_module

    assert speaker_tag("User's dogs are mini Australian shepherds") == "[user]"
    assert speaker_tag("Assistant has a pug") == "[assistant]"
    assert speaker_tag("Speaker 2 likes rock") == "[assistant]"
    assert speaker_tag("Caroline adopted a dog") == ""
    view = parse_record(
        "r",
        "<MEMORY><HEAD>h</HEAD><DATE>2023-01-01</DATE><CONVERSATION_NOTES>"
        "<NOTE>User's dogs are mini Australian shepherds</NOTE>"
        "<NOTE>Assistant has a pug</NOTE></CONVERSATION_NOTES></MEMORY>",
    )
    assert has_two_speakers(view)
    stems = query_stems("What breed are your dogs?")
    entry = hydrated_entry(1, view, stems, line_weights([view], stems))
    assert "[user] User's dogs are mini Australian shepherds" in entry
    assert "[assistant] Assistant has a pug" in entry
    assert "Speakers: [user] and [assistant]" in entry
    assert "attributed to the other participant" not in answer_module._SELECT
