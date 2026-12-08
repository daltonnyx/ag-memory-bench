"""GLM-style extraction output that misses schema bounds is repaired, not retried."""

import json

import pytest

from agentcrew_ltm.modules.memory.memory_record_builder import (
    ExtractionFailure,
    ExtractionValidationError,
    normalize_extraction_payload,
    parse_extraction,
)


def _payload(**override):
    base = {
        "head": "User plans a Lake Michigan trip",
        "flow": {"intent": "plan", "exploration": "tips", "outcome": "done"},
        "notes": ["User caught 12 bass"],
    }
    base.update(override)
    return json.dumps({k: v for k, v in base.items() if v is not None})


def test_valid_payload_is_unchanged():
    result = parse_extraction(_payload())
    assert result.head == "User plans a Lake Michigan trip"
    assert result.flow.outcome == "done"
    assert result.notes == ["User caught 12 bass"]


def test_long_head_is_clipped_at_a_word_boundary():
    head = "User asks about " + "fishing spots and lures " * 30
    result = parse_extraction(_payload(head=head))
    assert len(result.head) <= 256
    assert head.startswith(result.head)
    assert not result.head.endswith(" ")


def test_missing_flow_is_filled_from_head_and_notes():
    result = parse_extraction(_payload(flow=None, notes=["first fact", "last fact"]))
    assert result.flow.intent == result.head
    assert result.flow.exploration == "first fact"
    assert result.flow.outcome == "last fact"


def test_partial_flow_keeps_what_the_model_wrote():
    result = parse_extraction(_payload(flow={"intent": "my intent"}))
    assert result.flow.intent == "my intent"
    assert result.flow.outcome == "User caught 12 bass"


def test_other_fields_are_never_touched():
    payload = json.loads(_payload(notes=["a", "b"], insights=["insight"]))
    fixed = normalize_extraction_payload(payload)
    assert fixed["notes"] == ["a", "b"] and fixed["insights"] == ["insight"]


def test_minimal_extraction_does_not_gain_a_flow():
    fixed = normalize_extraction_payload({"head": "h" * 400, "notes": ["n"]}, minimal=True)
    assert "flow" not in fixed and len(fixed["head"]) <= 256


def test_unknown_keys_and_bad_types_still_fail():
    with pytest.raises(ExtractionValidationError) as unknown:
        parse_extraction(_payload(surprise="x"))
    assert unknown.value.category == ExtractionFailure.SCHEMA_VALIDATION_FAILED
    with pytest.raises(ExtractionValidationError):
        parse_extraction(_payload(notes="not a list"))
    with pytest.raises(ExtractionValidationError) as malformed:
        parse_extraction("{not json")
    assert malformed.value.category == ExtractionFailure.MALFORMED_JSON
