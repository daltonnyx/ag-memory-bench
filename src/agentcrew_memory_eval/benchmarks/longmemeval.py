"""LongMemEval (ICLR 2025): five long-term memory abilities, plus abstention.

The judge prompts are get_anscheck_prompt from
xiaowu0162/LongMemEval src/evaluation/evaluate_qa.py, used verbatim.
A reply counts as correct when it contains "yes", matching that script.
Metrics match print_qa_metrics.py: per-type accuracy, unweighted task
average, overall accuracy, and abstention accuracy for ids containing _abs.
"""

from __future__ import annotations

import json
from pathlib import Path

from agentcrew_memory_eval.benchmarks.base import (
    Question,
    Sample,
    Session,
    pair_utterances,
    read_text,
    with_session_time,
)
from agentcrew_memory_eval.benchmarks.download import LONGMEMEVAL_URLS, download
from agentcrew_memory_eval.scoring import judge_says_yes, mean

QUESTION_TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
)

_GENERAL = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response is equivalent to the correct answer or contains all the intermediate "
    "steps to get the correct answer, you should also answer yes. If the response only "
    "contains a subset of the information required by the answer, answer no. "
    "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)
_TEMPORAL = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response is equivalent to the correct answer or contains all the intermediate "
    "steps to get the correct answer, you should also answer yes. If the response only "
    "contains a subset of the information required by the answer, answer no. In addition, "
    "do not penalize off-by-one errors for the number of days. If the question asks for "
    "the number of days/weeks/months, etc., and the model makes off-by-one errors "
    "(e.g., predicting 19 days when the answer is 18), the model's response is still correct. "
    "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)
_UPDATE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response contains some previous information along with an updated answer, "
    "the response should be considered as correct as long as the updated answer is the required answer."
    "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)
_PREFERENCE = (
    "I will give you a question, a rubric for desired personalized response, and a response from a model. "
    "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
    "The model does not need to reflect all the points in the rubric. The response is correct as long as "
    "it recalls and utilizes the user's personal information correctly."
    "\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)
_ABSTAIN = (
    "I will give you an unanswerable question, an explanation, and a response from a model. "
    "Please answer yes if the model correctly identifies the question as unanswerable. "
    "The model could say that the information is incomplete, or some other information is given but the asked information is not."
    "\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
    "Does the model correctly identify the question as unanswerable? Answer yes or no only."
)


def get_anscheck_prompt(task, question, answer, response, abstention=False) -> str:
    """Official LongMemEval judge prompt. Do not reword."""
    if abstention:
        return _ABSTAIN.format(question, answer, response)
    if task in ("single-session-user", "single-session-assistant", "multi-session"):
        return _GENERAL.format(question, answer, response)
    if task == "temporal-reasoning":
        return _TEMPORAL.format(question, answer, response)
    if task == "knowledge-update":
        return _UPDATE.format(question, answer, response)
    if task == "single-session-preference":
        return _PREFERENCE.format(question, answer, response)
    raise NotImplementedError(f"No LongMemEval judge prompt for {task}")


class LongMemEvalAdapter:
    name = "longmemeval"

    def __init__(self, data_dir: Path, split: str = "s"):
        if split not in LONGMEMEVAL_URLS:
            raise ValueError(f"LongMemEval split must be one of {', '.join(LONGMEMEVAL_URLS)}")
        self.data_dir = data_dir
        self.split = split

    def default_path(self) -> Path:
        filename = {
            "oracle": "longmemeval_oracle.json",
            "s": "longmemeval_s_cleaned.json",
            "m": "longmemeval_m_cleaned.json",
        }[self.split]
        return self.data_dir / filename

    def ensure(self, path: Path | None, *, download_missing: bool) -> Path:
        target = path or self.default_path()
        if target.exists():
            return target
        if path is not None or not download_missing:
            raise FileNotFoundError(f"LongMemEval file not found: {target}")
        return download(LONGMEMEVAL_URLS[self.split], target)

    def load(
        self,
        path: Path,
        *,
        limit: int | None,
        max_questions: int | None,
    ) -> list[Sample]:
        raw = json.loads(read_text(path))
        if not isinstance(raw, list):
            raise ValueError("LongMemEval data must be a JSON list")
        cap = limit
        if max_questions is not None:
            cap = max_questions if cap is None else min(cap, max_questions)
        samples: list[Sample] = []
        for index, entry in enumerate(raw):
            if cap is not None and len(samples) >= cap:
                break
            samples.append(self._sample(entry, index))
        return samples

    def _sample(self, entry: dict, index: int) -> Sample:
        question_id = str(entry.get("question_id", index))
        question_type = str(entry.get("question_type") or "multi-session")
        sessions: list[Session] = []
        ids = entry.get("haystack_session_ids") or []
        dates = entry.get("haystack_dates") or []
        histories = entry.get("haystack_sessions") or []
        for session_index, history in enumerate(histories):
            utterances = []
            for turn in history or []:
                if not isinstance(turn, dict):
                    continue
                role = "assistant" if turn.get("role") == "assistant" else "user"
                content = str(turn.get("content") or "").strip()
                if not content:
                    continue
                label = "Assistant" if role == "assistant" else "User"
                utterances.append((role, f"{label}: {content}"))
            turns = pair_utterances(utterances)
            if not turns:
                continue
            session_id = str(ids[session_index]) if session_index < len(ids) else f"session_{session_index}"
            when = str(dates[session_index]) if session_index < len(dates) else None
            sessions.append(Session(session_id, turns, when))
        question = Question(
            question_id=question_id,
            question=str(entry.get("question") or ""),
            answer=str(entry.get("answer") or ""),
            category=question_type,
            metadata={
                "question_type": question_type,
                "question_date": entry.get("question_date"),
                "abstention": "_abs" in question_id,
                "answer_session_ids": entry.get("answer_session_ids") or [],
            },
        )
        return Sample(question_id, with_session_time(sessions), (question,))

    def answer_instructions(self, question: Question) -> str:
        date = question.metadata.get("question_date")
        date_line = f" The question is being asked on {date}." if date else ""
        return (
            "Answer in a short phrase from the hydrated memory."
            + date_line
            + " If the memory does not contain the requested information, say that it is not mentioned."
        )

    def abstain_text(self, question: Question) -> str:
        return "The information is not mentioned."

    def judge_prompt(self, record: dict) -> str:
        return get_anscheck_prompt(
            record.get("category") or record.get("question_type"),
            record.get("question"),
            record.get("answer"),
            record.get("hypothesis"),
            abstention=bool(record.get("abstention")),
        )

    def score(self, records: list[dict]) -> dict:
        by_type = {name: [] for name in QUESTION_TYPES}
        abstention = []
        all_scores = []
        for record in records:
            label = bool(record.get("judge_label"))
            score = 1.0 if label else 0.0
            record["score"] = score
            category = str(record.get("category") or "")
            by_type.setdefault(category, []).append(score)
            all_scores.append(score)
            if record.get("abstention"):
                abstention.append(score)
        present = [mean(values) for values in by_type.values() if values]
        task_average = mean([value for value in present if value is not None])
        return {
            "protocol": "LongMemEval evaluate_qa.py LLM judge (yes/no) and print_qa_metrics.py aggregation",
            "split": self.split,
            "overall_accuracy": mean(all_scores),
            "task_averaged_accuracy": task_average,
            "abstention_accuracy": mean(abstention),
            "n": len(all_scores),
            "abstention_n": len(abstention),
            "by_category": {
                name: {"score": mean(values), "n": len(values)}
                for name, values in by_type.items()
                if values
            },
        }


def apply_judge_label(record: dict, judge_text: str) -> None:
    record["judge_response"] = judge_text
    record["judge_label"] = judge_says_yes(judge_text)
