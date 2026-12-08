"""LoCoMo (ACL 2024): very long-term conversational QA.

Official scoring is task_eval/evaluation.py from snap-research/locomo.
Category ids in the JSON are not the order in the paper:

  1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial.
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
from agentcrew_memory_eval.benchmarks.download import LOCOMO_URL, download
from agentcrew_memory_eval.scoring import LOCOMO_CATEGORIES, locomo_question_score, mean


class LoCoMoAdapter:
    name = "locomo"
    default_filename = "locomo10.json"

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir

    def default_path(self) -> Path:
        return self.data_dir / self.default_filename

    def ensure(self, path: Path | None, *, download_missing: bool) -> Path:
        target = path or self.default_path()
        if target.exists():
            return target
        if path is not None or not download_missing:
            raise FileNotFoundError(f"LoCoMo file not found: {target}")
        return download(LOCOMO_URL, target)

    def load(
        self,
        path: Path,
        *,
        limit: int | None,
        max_questions: int | None,
    ) -> list[Sample]:
        raw = json.loads(read_text(path))
        if not isinstance(raw, list):
            raise ValueError("LoCoMo data must be a JSON list of conversations")
        samples: list[Sample] = []
        for index, dialogue in enumerate(raw):
            if limit is not None and len(samples) >= limit:
                break
            samples.append(self._sample(dialogue, index, max_questions))
        return samples

    def _sample(self, dialogue: dict, index: int, max_questions: int | None) -> Sample:
        conversation = dialogue.get("conversation")
        if not isinstance(conversation, dict):
            raise ValueError(f"LoCoMo dialogue {index} is missing conversation")
        sample_id = str(dialogue.get("sample_id", index))
        speaker_a = str(conversation.get("speaker_a") or "speaker_a")
        speaker_b = str(conversation.get("speaker_b") or "speaker_b")
        session_keys = sorted(
            (
                key
                for key in conversation
                if key.startswith("session_") and not key.endswith("_date_time")
            ),
            key=lambda key: int(key.split("_", 1)[1]),
        )
        sessions: list[Session] = []
        for key in session_keys:
            rows = conversation.get(key) or []
            utterances = []
            for turn in rows:
                if not isinstance(turn, dict):
                    continue
                text = str(turn.get("text") or "").strip()
                caption = str(turn.get("blip_caption") or "").strip()
                if caption and caption not in text:
                    text = f"{text} {caption}".strip() if text else caption
                if not text:
                    continue
                speaker = str(turn.get("speaker") or "")
                role = "user" if speaker == speaker_a else "assistant"
                utterances.append((role, f"{speaker or role}: {text}"))
            turns = pair_utterances(utterances)
            if not turns:
                continue
            sessions.append(
                Session(
                    key,
                    turns,
                    str(conversation.get(f"{key}_date_time") or "") or None,
                )
            )
        questions: list[Question] = []
        for qa_index, qa in enumerate(dialogue.get("qa") or []):
            if max_questions is not None and len(questions) >= max_questions:
                break
            if not isinstance(qa, dict) or "question" not in qa:
                continue
            category = int(qa.get("category") or 0)
            if category not in LOCOMO_CATEGORIES:
                continue
            answer = qa.get("answer", qa.get("adversarial_answer", ""))
            if isinstance(answer, list):
                answer = ", ".join(str(part) for part in answer)
            questions.append(
                Question(
                    question_id=f"{sample_id}::qa{qa_index}",
                    question=str(qa["question"]),
                    answer=str(answer),
                    category=LOCOMO_CATEGORIES.get(category, str(category)),
                    metadata={
                        "category_id": category,
                        "evidence": qa.get("evidence") or [],
                        "adversarial_answer": qa.get("adversarial_answer"),
                    },
                )
            )
        return Sample(sample_id, with_session_time(sessions), tuple(questions))

    def answer_instructions(self, question: Question) -> str:
        return (
            "Reply with a short phrase. Use words from the hydrated memory when they "
            "answer the question. If the memory does not contain the answer, reply exactly: "
            "No information available"
        )

    def abstain_text(self, question: Question) -> str:
        return "No information available"

    def score(self, records: list[dict]) -> dict:
        by_category: dict[str, list[float]] = {name: [] for name in LOCOMO_CATEGORIES.values()}
        all_scores: list[float] = []
        for record in records:
            category_id = int(record.get("category_id") or 0)
            score = locomo_question_score(
                str(record.get("hypothesis") or ""),
                str(record.get("answer") or ""),
                category_id,
            )
            record["score"] = score
            name = LOCOMO_CATEGORIES.get(category_id, str(category_id))
            by_category.setdefault(name, []).append(score)
            all_scores.append(score)
        return {
            "protocol": "LoCoMo task_eval/evaluation.py token F1; category 5 is the official unavailable-phrase check",
            "overall_f1": mean(all_scores),
            "n": len(all_scores),
            "by_category": {
                name: {"score": mean(values), "n": len(values)}
                for name, values in by_category.items()
                if values
            },
        }
