"""LoCoMo token F1, matching snap-research/locomo task_eval/evaluation.py.

Normalization lowercases, strips punctuation, and drops a/an/the/and.
Tokens are Porter-stemmed. Category 1 splits on commas and averages the
best partial F1. Category 5 is 1 when the prediction says the answer is
unavailable, and 0 otherwise. Categories 2, 3, and 4 use a single token F1;
category 3 gold is truncated at the first semicolon.
"""

from __future__ import annotations

import re
import string
from collections import Counter

from nltk.stem.porter import PorterStemmer

_STEMMER = PorterStemmer()
_ARTICLES = re.compile(r"\b(a|an|the|and)\b")

LOCOMO_CATEGORIES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}


def normalize_answer(text: str) -> str:
    lowered = text.lower()
    without_punc = "".join(ch for ch in lowered if ch not in set(string.punctuation))
    without_articles = _ARTICLES.sub(" ", without_punc.replace(",", ""))
    return " ".join(without_articles.split())


def _stem_tokens(text: str) -> list[str]:
    return [_STEMMER.stem(word) for word in normalize_answer(text).split()]


def f1_score(prediction: str, ground_truth: str) -> float:
    prediction_tokens = _stem_tokens(prediction)
    ground_truth_tokens = _stem_tokens(ground_truth)
    if not prediction_tokens or not ground_truth_tokens:
        return 0.0
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def multi_answer_f1(prediction: str, ground_truth: str) -> float:
    predictions = [part.strip() for part in prediction.split(",") if part.strip()]
    ground_truths = [part.strip() for part in ground_truth.split(",") if part.strip()]
    if not predictions or not ground_truths:
        return 0.0
    return sum(
        max(f1_score(pred, gold) for pred in predictions) for gold in ground_truths
    ) / len(ground_truths)


def locomo_question_score(prediction: str, answer: str, category: int) -> float:
    """One official per-question score. Category 5 is 0/1, not a token F1."""
    output = prediction or ""
    if category == 5:
        lowered = output.lower()
        if "no information available" in lowered or "not mentioned" in lowered:
            return 1.0
        return 0.0
    gold = str(answer)
    if category == 3:
        gold = gold.split(";")[0].strip()
    if category == 1:
        return float(multi_answer_f1(output, gold))
    if category in (2, 3, 4):
        return float(f1_score(output, gold))
    raise ValueError(f"Unknown LoCoMo category {category}")


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def judge_says_yes(text: str) -> bool:
    """LongMemEval labels a judge reply correct when it contains 'yes'."""
    return "yes" in (text or "").lower()
