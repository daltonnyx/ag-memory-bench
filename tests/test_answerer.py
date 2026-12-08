"""Answerer step: clean evidence, confidence, abstention, date-aware prompt."""

import asyncio
import json

import pytest

from agentcrew_ltm.modules.memory.sqlite_service import SQLiteMemoryService
from agentcrew_memory_eval.answer import (
    _answer_payload,
    _chronological,
    _hydrated_records,
    answer_question_traced,
)
from agentcrew_memory_eval.benchmarks.base import Question, Session, Turn
from agentcrew_memory_eval.evidence import hydrated_entry, line_weights, parse_record
from agentcrew_memory_eval.ingest import ingest_sessions
from agentcrew_memory_eval.llm import MockLLM

RECORD = """<MEMORY>
  <HEAD>Learning and workshops</HEAD>
  <DATE>2023-05-28</DATE>
  <CONVERSATION_NOTES>
    <NOTE>Session time: 2023/05/28 (Sun) 21:04</NOTE>
    <NOTE>User likes gardening</NOTE>
    <NOTE>User attended the Time Management workshop last Saturday</NOTE>
  </CONVERSATION_NOTES>
  <FLOW><INTENT>User talks about workshops.</INTENT></FLOW>
</MEMORY>"""


class Scripted(MockLLM):
    """Mock whose answer step replies with a fixed string and records the prompt."""

    def __init__(self, reply=None):
        super().__init__()
        self.reply = reply
        self.answer_prompts = []

    async def process_message(self, prompt, *a, **k):
        if prompt.startswith("MEMORY_ANSWER"):
            self.answer_prompts.append(prompt)
            if self.reply is not None:
                self._usage.calls += 1
                return self.reply
        return await super().process_message(prompt, *a, **k)


def _service(tmp_path, llm):
    service = SQLiteMemoryService(tmp_path / "memory.sqlite", llm)
    ingest_sessions(
        service,
        [
            Session(
                "late",
                (Turn("User: I joined a pottery class and I love clay.", ()),),
                when="3:00 pm on 20 June, 2023",
            ),
            Session(
                "early",
                (Turn("User: I started a pottery club in the spring.", ()),),
                when="1:00 pm on 8 May, 2023",
            ),
        ],
        "tester",
    )
    return service


def _ask(service, llm, text, **meta):
    question = Question("q", text, "gold", "temporal", meta)
    return asyncio.run(
        answer_question_traced(
            service, llm, "tester", question, instructions="Answer briefly.", abstain="No information available"
        )
    )


def test_hydrated_entry_is_plain_text_with_the_session_date_and_relevant_facts_first():
    view = parse_record("r1", RECORD)
    stems = ["workshop", "time", "management"]
    text = hydrated_entry(1, view, stems, line_weights([view], stems))
    assert "<" not in text and "ActionTrace" not in text
    assert "Session date: 2023-05-28 (session time: 2023/05/28 (Sun) 21:04)" in text
    relevant = text.index("Facts most relevant to the question:")
    other = text.index("Other recorded facts:")
    assert relevant < text.index("Time Management workshop") < other
    assert text.index("User likes gardening") > other


def test_hydrated_records_are_read_from_the_tool_output_and_sorted_by_session_time():
    tool_output = (
        "Found relevant memories:\n\n"
        "1. [memory:b#u]\n   Memory ID: b\n   Date: 2023-06-20\n   Record: "
        + RECORD.replace("2023-05-28", "2023-06-20").replace("2023/05/28 (Sun) 21:04", "3:00 pm on 20 June, 2023")
        + "\n   ActionTrace: {}\n   Confidence: low\n\n"
        "2. [memory:a#u]\n   Memory ID: a\n   Date: 2023-05-08\n   Record: "
        + RECORD.replace("2023-05-28", "2023-05-08").replace("2023/05/28 (Sun) 21:04", "1:00 pm on 8 May, 2023")
        + "\n   ActionTrace: {}\n   Confidence: low"
    )
    records = _hydrated_records(tool_output)
    assert [mid for mid, _ in records] == ["b", "a"]
    assert all(text.startswith("<MEMORY>") and text.endswith("</MEMORY>") for _, text in records)
    ordered = _chronological([parse_record(mid, text) for mid, text in records])
    assert [view.memory_id for view in ordered] == ["a", "b"]


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"reasoning":"r","answer":"Scout","confidence":"HIGH"}', ("Scout", "high", "r")),
        ('```json\n{"answer":"Scout","confidence":"low"}\n```', ("Scout", "low", "")),
        ("Scout", ("Scout", "unparsed", "")),
        ('{"answer":"","confidence":"none"}', ("", "none", "")),
    ],
)
def test_answer_payload(raw, expected):
    assert _answer_payload(raw) == expected


def test_answer_prompt_has_date_rules_question_date_and_records_in_session_order(tmp_path):
    llm = Scripted(json.dumps({"reasoning": "x", "answer": "May", "confidence": "medium"}))
    service = _service(tmp_path, llm)
    try:
        text, trace = _ask(service, llm, "What pottery class and pottery club did I start?", question_date="2023/06/21 (Wed) 09:30")
    finally:
        service.shutdown()
    assert text == "May" and trace.confidence == "medium" and trace.stage_ended == "answered"
    prompt = llm.answer_prompts[0]
    assert "relative to that record's" in prompt and "session date" in prompt
    assert "Question date: 2023/06/21 (Wed) 09:30" in prompt
    assert "Session date: 2023-05-08" in prompt and "Session date: 2023-06-20" in prompt
    assert prompt.index("Session date: 2023-05-08") < prompt.index("Session date: 2023-06-20")
    assert "<MEMORY>" not in prompt and "ActionTrace" not in prompt


def test_answers_from_weakly_matching_memory_and_reports_low_confidence(tmp_path):
    llm = Scripted(json.dumps({"reasoning": "close", "answer": "a pottery club", "confidence": "low"}))
    service = _service(tmp_path, llm)
    try:
        text, trace = _ask(service, llm, "What did I start in the spring pottery?")
    finally:
        service.shutdown()
    assert text == "a pottery club"
    assert trace.confidence == "low" and trace.selected


def test_abstains_without_calling_the_answerer_when_nothing_relevant_was_retrieved(tmp_path):
    llm = Scripted()
    service = _service(tmp_path, llm)
    try:
        text, trace = _ask(service, llm, "What is my spaceship called?")
    finally:
        service.shutdown()
    assert text == "No information available"
    assert trace.stage_ended == "nothing_discovered" and trace.discovered == []
    assert llm.answer_prompts == []


def test_abstains_when_the_answerer_reports_no_relevant_fact_even_if_it_wrote_an_answer(tmp_path):
    llm = Scripted(json.dumps({"reasoning": "other person", "answer": "Maybe clay", "confidence": "none"}))
    service = _service(tmp_path, llm)
    try:
        text, trace = _ask(service, llm, "What pottery class did my sister join?")
    finally:
        service.shutdown()
    assert text == "No information available"
    assert trace.stage_ended == "answerer_found_nothing_relevant"
    assert trace.selected, "records were retrieved, so only the answerer decided to abstain"


def test_answer_prompt_covers_speaker_looseness_and_ordering_questions(tmp_path):
    llm = Scripted(json.dumps({"reasoning": "x", "answer": "club", "confidence": "high"}))
    service = _service(tmp_path, llm)
    try:
        _ask(service, llm, "What pottery class and pottery club did I start?")
    finally:
        service.shutdown()
    prompt = llm.answer_prompts[0]
    assert "recorded loosely or swapped" in prompt and "not on the speaker" in prompt
    assert "ordering questions" in prompt and "agree with the dates you wrote" in prompt


def test_a_stated_answer_wins_over_a_confidence_of_none(tmp_path):
    """Confidence 'none' with a substantive, unhedged answer is answered, not abstained."""
    llm = Scripted(json.dumps({"reasoning": "user fact", "answer": "pottery", "confidence": "none"}))
    service = _service(tmp_path, llm)
    try:
        text, trace = _ask(service, llm, "What class did I join?")
    finally:
        service.shutdown()
    assert text == "pottery"
    assert trace.stage_ended == "answered_despite_none"
    assert trace.raw_answer == "pottery"


@pytest.mark.parametrize(
    "reply",
    ["The information is not mentioned.", "No information available", "", "Unknown", "not specified in the records"],
)
def test_abstain_like_answers_abstain_whatever_the_confidence(tmp_path, reply):
    llm = Scripted(json.dumps({"reasoning": "r", "answer": reply, "confidence": "medium"}))
    service = _service(tmp_path, llm)
    try:
        text, trace = _ask(service, llm, "What class did I join?")
    finally:
        service.shutdown()
    assert text == "No information available"
    assert trace.stage_ended == "answerer_found_nothing_relevant"


def test_prompt_no_longer_has_the_either_participant_rule(tmp_path):
    """The a40c395 rule (answer with whichever participant, prefer the user) is gone."""
    llm = Scripted(json.dumps({"reasoning": "x", "answer": "club", "confidence": "high"}))
    service = _service(tmp_path, llm)
    try:
        _ask(service, llm, "What class did you say you joined?")
    finally:
        service.shutdown()
    prompt = llm.answer_prompts[0]
    for gone in ("whichever participant", "explicitly contrasts the two", "prefer the user", "may refer to either chat participant"):
        assert gone not in prompt
    assert "Speakers: " not in prompt or "[user]" in prompt  # speaker tags stay in the records


def test_empty_topic_facts_do_not_force_an_abstention(tmp_path):
    llm = Scripted(json.dumps({"topic_facts": [], "reasoning": "dates give 5 weeks", "answer": "pottery", "confidence": "medium"}))
    service = _service(tmp_path, llm)
    try:
        text, trace = _ask(service, llm, "What class did I join?")
    finally:
        service.shutdown()
    assert text == "pottery"
    assert trace.stage_ended == "answered"
    assert trace.topic_facts == []


def test_prompt_loosens_abstention_but_keeps_it_for_true_absence(tmp_path):
    llm = Scripted(json.dumps({"reasoning": "x", "answer": "club", "confidence": "high"}))
    service = _service(tmp_path, llm)
    try:
        _ask(service, llm, "What class did I join?")
    finally:
        service.shutdown()
    prompt = llm.answer_prompts[0]
    assert "Abstain only when no record mentions the thing asked for" in prompt
    assert "Counts, totals and durations may be worked out" in prompt
    assert "<ABSTAIN>" in prompt


def test_topic_facts_from_either_speaker_license_an_answer_despite_none(tmp_path):
    llm = Scripted(json.dumps({"topic_facts": ["[user] User joined a pottery class"], "reasoning": "r", "answer": "pottery", "confidence": "none"}))
    service = _service(tmp_path, llm)
    try:
        text, trace = _ask(service, llm, "What class did you join?")
    finally:
        service.shutdown()
    assert text == "pottery"
    assert trace.stage_ended == "answered_despite_none"
    assert trace.topic_facts == ["[user] User joined a pottery class"]


def test_prompt_asks_for_topic_facts_before_the_answer(tmp_path):
    llm = Scripted(json.dumps({"reasoning": "x", "answer": "club", "confidence": "high"}))
    service = _service(tmp_path, llm)
    try:
        _ask(service, llm, "What class did I join?")
    finally:
        service.shutdown()
    assert '"topic_facts"' in llm.answer_prompts[0]
