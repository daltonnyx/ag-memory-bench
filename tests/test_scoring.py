from agentcrew_memory_eval.benchmarks.longmemeval import get_anscheck_prompt
from agentcrew_memory_eval.scoring import (
    f1_score,
    judge_says_yes,
    locomo_question_score,
    multi_answer_f1,
)
from agentcrew_memory_eval.usage import estimate_cost


def test_locomo_f1_stems_and_drops_articles():
    assert f1_score("Scout", "Scout") == 1
    assert f1_score("the Scout", "Scout") == 1
    partial = f1_score("Scout and a friend", "Scout")
    assert 0 < partial < 1


def test_locomo_multi_hop_splits_on_commas():
    assert multi_answer_f1("Scout, June", "Scout, June") == 1


def test_locomo_category_rules():
    assert locomo_question_score("No information available", "Apollo", 5) == 1
    assert locomo_question_score("It is not mentioned", "", 5) == 1
    assert locomo_question_score("Apollo", "Apollo", 5) == 0
    assert locomo_question_score("June", "June; 2023", 3) == 1
    assert locomo_question_score("Scout", "Scout", 4) == 1


def test_longmemeval_prompts_follow_the_official_wording():
    temporal = get_anscheck_prompt("temporal-reasoning", "Q", "18", "19", abstention=False)
    assert "off-by-one" in temporal
    assert "Answer yes or no only." in temporal
    preference = get_anscheck_prompt("single-session-preference", "Q", "rubric", "answer")
    assert "Rubric:" in preference
    abstain = get_anscheck_prompt("single-session-user", "Q", "why", "I do not know", abstention=True)
    assert "unanswerable" in abstain
    assert judge_says_yes("Yes.")
    assert not judge_says_yes("No")


def test_cost_uses_the_fast_grok_list_price():
    cost, known = estimate_cost("grok-4.1-fast-non-reasoning", 1_000_000, 2_000_000)
    assert known
    assert cost == 0.20 + 1.0
