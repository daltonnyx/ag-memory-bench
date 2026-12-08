"""Deep Memory Retrieval, the MSC-Self-Instruct set from MemGPT.

Each JSONL row is one conversation. ``previous_dialogs`` and ``dialog`` are
sessions. ``self_instruct.B`` is the question and ``self_instruct.A`` is the
gold answer. MemGPT and later memory papers report LLM-judge accuracy on this
set. This adapter uses LongMemEval's single-session yes/no judge prompt, which
asks whether the response contains the correct answer, and also reports token F1.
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
from agentcrew_memory_eval.benchmarks.download import DMR_URL, download
from agentcrew_memory_eval.benchmarks.longmemeval import get_anscheck_prompt
from agentcrew_memory_eval.scoring import f1_score, judge_says_yes, mean


class DMRAdapter:
    name = "dmr"
    default_filename = "msc_self_instruct.jsonl"

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir

    def default_path(self) -> Path:
        return self.data_dir / self.default_filename

    def ensure(self, path: Path | None, *, download_missing: bool) -> Path:
        target = path or self.default_path()
        if target.exists():
            return target
        if path is not None or not download_missing:
            raise FileNotFoundError(f"DMR file not found: {target}")
        return download(DMR_URL, target)

    def load(
        self,
        path: Path,
        *,
        limit: int | None,
        max_questions: int | None,
    ) -> list[Sample]:
        cap = limit
        if max_questions is not None:
            cap = max_questions if cap is None else min(cap, max_questions)
        samples: list[Sample] = []
        for index, line in enumerate(read_text(path).splitlines()):
            if cap is not None and len(samples) >= cap:
                break
            line = line.strip()
            if not line:
                continue
            samples.append(self._sample(json.loads(line), index))
        return samples

    def _sample(self, entry: dict, index: int) -> Sample:
        sessions: list[Session] = []
        previous = entry.get("previous_dialogs") or []
        for session_index, previous_dialog in enumerate(previous):
            dialog = previous_dialog.get("dialog") if isinstance(previous_dialog, dict) else previous_dialog
            session = self._session(f"prev-{session_index}", dialog or [])
            if session is not None:
                sessions.append(session)
        current = self._session("current", entry.get("dialog") or [])
        if current is not None:
            sessions.append(current)
        instruct = entry.get("self_instruct") or {}
        question_text = str(instruct.get("B") or "")
        answer = str(instruct.get("A") or "")
        sample_id = f"dmr-{index}"
        question = Question(
            question_id=sample_id,
            question=question_text,
            answer=answer,
            category="fact-recall",
            metadata={"abstention": False, "question_type": "single-session-user"},
        )
        return Sample(sample_id, with_session_time(sessions), (question,))

    def _session(self, session_id: str, dialog: list) -> Session | None:
        utterances = []
        for turn_index, turn in enumerate(dialog):
            if not isinstance(turn, dict):
                continue
            text = str(turn.get("text") or "").strip()
            if not text:
                continue
            speaker = str(turn.get("id") or "")
            role = "assistant" if speaker.endswith("2") or speaker.lower() == "assistant" else "user"
            if not speaker and turn_index % 2 == 1:
                role = "assistant"
            label = speaker or ("Assistant" if role == "assistant" else "User")
            utterances.append((role, f"{label}: {text}"))
        turns = pair_utterances(utterances)
        if not turns:
            return None
        return Session(session_id, turns, None)

    def answer_instructions(self, question: Question) -> str:
        return (
            "Answer with the short fact the question asks for, using the hydrated memory. "
            "These are persona chats between two participants (User and Assistant) and the "
            "question's \"you\" can refer to either of them: it was written about a personal "
            "fact one participant shared, often the User's. If any record has a fact on the "
            "asked topic, answer with it even when it is attributed to the other participant; "
            "do not abstain because the speaker differs. "
            "If no record covers the topic, say that it is not mentioned."
        )

    def abstain_text(self, question: Question) -> str:
        return "The information is not mentioned."

    def judge_prompt(self, record: dict) -> str:
        return get_anscheck_prompt(
            "single-session-user",
            record.get("question"),
            record.get("answer"),
            record.get("hypothesis"),
            abstention=False,
        )

    def score(self, records: list[dict]) -> dict:
        labels = []
        lexical = []
        for record in records:
            label = 1.0 if record.get("judge_label") else 0.0
            record["score"] = label
            token = f1_score(str(record.get("hypothesis") or ""), str(record.get("answer") or ""))
            record["token_f1"] = token
            labels.append(label)
            lexical.append(token)
        accuracy = mean(labels)
        return {
            "protocol": (
                "DMR / MSC-Self-Instruct LLM-judge accuracy using LongMemEval's "
                "single-session yes/no prompt, plus token F1"
            ),
            "accuracy": accuracy,
            "token_f1": mean(lexical),
            "n": len(labels),
            "by_category": {
                "fact-recall": {"score": accuracy, "n": len(labels)},
            }
            if labels
            else {},
        }


def apply_judge_label(record: dict, judge_text: str) -> None:
    record["judge_response"] = judge_text
    record["judge_label"] = judge_says_yes(judge_text)
