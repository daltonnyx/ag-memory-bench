import json
from pathlib import Path

from agentcrew_memory_eval.benchmarks.base import pair_utterances
from agentcrew_memory_eval.benchmarks.dmr import DMRAdapter
from agentcrew_memory_eval.benchmarks.locomo import LoCoMoAdapter
from agentcrew_memory_eval.benchmarks.longmemeval import LongMemEvalAdapter

FIXTURES = Path(__file__).parent / "fixtures"


def test_pair_utterances_groups_a_user_turn_with_following_replies():
    turns = pair_utterances(
        [
            ("assistant", "hello"),
            ("user", "I adopted Scout"),
            ("assistant", "nice"),
            ("assistant", "what breed"),
            ("user", "a mutt"),
        ]
    )
    assert turns[0].user_message == "hello"
    assert turns[0].assistant_messages == ()
    assert turns[1].user_message == "I adopted Scout"
    assert turns[1].assistant_messages == ("nice", "what breed")
    assert turns[2].user_message == "a mutt"


def test_locomo_adapter_keeps_sessions_and_official_categories():
    adapter = LoCoMoAdapter(FIXTURES)
    samples = adapter.load(FIXTURES / "locomo_min.json", limit=1, max_questions=2)
    assert len(samples) == 1
    assert [session.session_id for session in samples[0].sessions] == ["session_1", "session_2"]
    assert "Session time:" in samples[0].sessions[0].turns[0].user_message
    assert len(samples[0].questions) == 2
    assert samples[0].questions[0].category == "single-hop"
    text = samples[0].sessions[0].turns[0].user_message
    assert "Caroline:" in text and "Scout" in text


def test_locomo_scores_predictions_with_the_official_metric():
    adapter = LoCoMoAdapter(FIXTURES)
    records = [
        {"hypothesis": "Scout", "answer": "Scout", "category_id": 4},
        {"hypothesis": "No information available", "answer": "", "category_id": 5},
        {"hypothesis": "Scout, June", "answer": "Scout, June", "category_id": 1},
    ]
    metrics = adapter.score(records)
    assert metrics["overall_f1"] == 1
    assert metrics["by_category"]["adversarial"]["score"] == 1
    assert metrics["by_category"]["multi-hop"]["n"] == 1


def test_longmemeval_adapter_is_one_memory_store_per_question():
    adapter = LongMemEvalAdapter(FIXTURES, split="s")
    samples = adapter.load(FIXTURES / "longmemeval_min.json", limit=2, max_questions=None)
    assert len(samples) == 2
    assert samples[0].questions[0].metadata["question_date"] == "2023/06/21"
    assert samples[1].questions[0].metadata["abstention"] is True
    assert len(samples[0].sessions) == 2
    records = [
        {
            "category": "single-session-user",
            "question": "q",
            "answer": "Scout",
            "hypothesis": "Scout",
            "judge_label": True,
            "abstention": False,
        },
        {
            "category": "temporal-reasoning",
            "question": "q",
            "answer": "June",
            "hypothesis": "May",
            "judge_label": False,
            "abstention": True,
        },
    ]
    metrics = adapter.score(records)
    assert metrics["overall_accuracy"] == 0.5
    assert metrics["abstention_accuracy"] == 0
    assert metrics["by_category"]["temporal-reasoning"]["n"] == 1
    assert "task_averaged_accuracy" in metrics


def test_dmr_adapter_reads_jsonl_sessions():
    adapter = DMRAdapter(FIXTURES)
    samples = adapter.load(FIXTURES / "dmr_min.jsonl", limit=1, max_questions=None)
    assert samples[0].questions[0].question.startswith("What dog")
    assert samples[0].questions[0].answer == "Scout"
    assert [session.session_id for session in samples[0].sessions] == ["prev-0", "current"]
    assert "Speaker 1:" in samples[0].sessions[0].turns[0].user_message


def test_round_trip_json_fixtures_are_documents():
    locomo = json.loads((FIXTURES / "locomo_min.json").read_text())
    assert locomo[0]["conversation"]["speaker_a"] == "Caroline"
