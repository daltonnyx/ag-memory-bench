"""Grok via the xAI OpenAI-compatible API, plus an offline mock LLM.

The memory engine calls ``process_message``. Extraction, consolidation,
retrieval expansion, answering, and judging all go through that method so
token usage and the on-disk cache cover the whole run.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from agentcrew_ltm.modules.llm.base import BaseLLMService, LLMResponseError
from agentcrew_memory_eval.usage import DEFAULT_MODEL, Usage, estimate_cost

XAI_BASE_URL = "https://api.x.ai/v1"
DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"
DEEPINFRA_DEFAULT_MODEL = "zai-org/GLM-5.3-Flash"

_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL | re.IGNORECASE)
_STOP = frozenset(
    "a an the and or of to in on for with from at by as is are was were be been being "
    "what when where who why how which that this those these did do does your you i me my "
    "it its".split()
)


def _xml_safe(text: str, limit: int) -> str:
    cleaned = []
    for char in text:
        value = ord(char)
        if char in "\t\n\r" or value >= 32:
            cleaned.append(char if value < 0xD800 or value > 0xDFFF else " ")
    flattened = " ".join("".join(cleaned).split())
    flattened = flattened[:limit].strip()
    return flattened or "noted"


class DiskCache:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        path = self.root / key[:2] / key
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, payload: dict) -> None:
        path = self.root / key[:2] / key
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload))
            temporary.replace(path)


def _cache_key(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class GrokLLM(BaseLLMService):
    """Chat client for https://api.x.ai/v1. The key is read from XAI_API_KEY."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        cache: DiskCache | None = None,
        max_concurrency: int = 4,
        timeout: float = 120.0,
        base_url: str = XAI_BASE_URL,
        provider_name: str = "xai",
        key_env: str = "XAI_API_KEY",
        extra_body: dict | None = None,
        ledger: Path | None = None,
    ):
        key = api_key if api_key is not None else os.environ.get(key_env, "")
        if not key:
            raise RuntimeError(
                f"{key_env} is not set. Export it, or pass --provider mock for an offline run."
            )
        self.provider_name = provider_name
        self._extra_body = dict(extra_body or {})
        # Exact spend of this process: every billed call is added here once, under
        # the lock, and written to ``ledger``. Per-sample usage (snapshot/delta)
        # double-counts when samples run concurrently; guards read the ledger.
        self._ledger = Path(ledger) if ledger else None
        self._ledger_base = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        if self._ledger is not None:
            self._ledger.parent.mkdir(parents=True, exist_ok=True)
            if self._ledger.exists():  # resumed run: keep what earlier processes spent
                try:
                    old = json.loads(self._ledger.read_text())
                    for name in self._ledger_base:
                        self._ledger_base[name] = old.get(name, 0)
                except (OSError, json.JSONDecodeError):
                    pass
        self.model = model
        self._service_family = provider_name
        self._api_key = key
        self._base_url = base_url.rstrip("/")
        self._cache = cache
        self._semaphore = threading.Semaphore(max(1, max_concurrency))
        self._timeout = timeout
        self._client = httpx.Client(timeout=timeout)
        self._usage = Usage()
        self._lock = threading.Lock()

    def snapshot(self) -> Usage:
        with self._lock:
            return Usage(
                calls=self._usage.calls,
                cache_hits=self._usage.cache_hits,
                input_tokens=self._usage.input_tokens,
                output_tokens=self._usage.output_tokens,
                estimated_cost_usd=self._usage.estimated_cost_usd,
                price_known=self._usage.price_known,
            )

    def delta(self, before: Usage) -> Usage:
        after = self.snapshot()
        return Usage(
            calls=after.calls - before.calls,
            cache_hits=after.cache_hits - before.cache_hits,
            input_tokens=after.input_tokens - before.input_tokens,
            output_tokens=after.output_tokens - before.output_tokens,
            estimated_cost_usd=after.estimated_cost_usd - before.estimated_cost_usd,
            price_known=after.price_known and before.price_known,
        )

    def _write_ledger(self) -> None:
        """Caller holds ``self._lock``."""
        if self._ledger is None:
            return
        total = self._usage
        base = self._ledger_base
        payload = {
            "calls": total.calls + base["calls"],
            "input_tokens": total.input_tokens + base["input_tokens"],
            "output_tokens": total.output_tokens + base["output_tokens"],
            "cost_usd": round(total.estimated_cost_usd + base["cost_usd"], 8),
            "model": self.model,
        }
        temporary = self._ledger.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload))
        temporary.replace(self._ledger)

    def close(self) -> None:
        self._client.close()

    async def process_message(
        self,
        prompt: str | list,
        temperature: float = 0,
        model_id: str | None = None,
        max_tokens: int = 4096,
    ) -> str:
        text, _usage = await asyncio.to_thread(
            self._complete,
            prompt,
            temperature,
            model_id or self.model,
            max_tokens,
        )
        return text

    def _complete(
        self,
        prompt: str | list,
        temperature: float,
        model: str,
        max_tokens: int,
    ) -> tuple[str, Usage]:
        if isinstance(prompt, list):
            messages = prompt
        else:
            messages = [{"role": "user", "content": prompt}]
        cache_payload = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": messages,
            "extra": self._extra_body,
        }
        key = _cache_key(cache_payload)
        if self._cache is not None:
            cached = self._cache.get(key)
            if cached and isinstance(cached.get("text"), str):
                with self._lock:
                    self._usage.cache_hits += 1
                return cached["text"], Usage(cache_hits=1)
        body = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **self._extra_body,
        }
        with self._semaphore:
            response = self._post_with_retries(body)
        payload = response.json()
        choice = (payload.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        if not isinstance(text, str):
            text = str(text)
        # Reasoning models may leave <think>...</think> in the content when it is
        # not split into reasoning_content; it would break JSON parsing.
        text = _THINK.sub("", text).strip()
        finish = choice.get("finish_reason")
        usage_block = payload.get("usage") or {}
        input_tokens = int(usage_block.get("prompt_tokens") or 0)
        output_tokens = int(usage_block.get("completion_tokens") or 0)
        cost, known = estimate_cost(model, input_tokens, output_tokens)
        call_usage = Usage(
            calls=1,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost,
            price_known=known,
        )
        with self._lock:
            self._usage = self._usage.add(call_usage)
            self._write_ledger()
        if self._cache is not None and finish != "length":
            self._cache.put(key, {"text": text, "usage": call_usage.to_dict()})
        if finish == "length":
            raise LLMResponseError("Grok stopped because the reply was truncated", output_truncated=True)
        return text, call_usage

    def _post_with_retries(self, body: dict) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                response = self._client.post(
                    f"{self._base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=body,
                )
            except httpx.HTTPError as exc:
                last_error = exc
                time.sleep(min(8.0, 0.5 * 2**attempt))
                continue
            if response.status_code in {429, 500, 502, 503, 504}:
                last_error = LLMResponseError(f"{self.provider_name} HTTP {response.status_code}")
                time.sleep(min(8.0, 0.5 * 2**attempt))
                continue
            if response.status_code >= 400:
                detail = response.text[:300]
                raise LLMResponseError(f"{self.provider_name} HTTP {response.status_code}: {detail}")
            return response
        raise LLMResponseError(f"{self.provider_name} request failed after retries: {last_error}")


_METADATA_LINE = re.compile(
    r"^(?:Memory ID|Citation|Date|Session date|Source working directory|Kind|Confidence|"
    r"Matched because|ActionTrace|Record|Found relevant memories|Treat these results)\b"
)


_STRUCTURAL = frozenset(
    "session note head flow intent exploration outcome insight insights entity "
    "entities domain memory date user assistant speaker record citation kind "
    "headline confidence".split()
)


def extractive_answer(question: str, evidence: str) -> str:
    """Pick a short span from hydrated memory. Used only by the mock LLM."""
    evidence = re.sub(r"<[^>]+>", " ", evidence)
    # Tool metadata lines (record id, citation, stored date, trace) are not
    # memory content; skip them so a question date in the prompt cannot make
    # the mock pick the record's "Date:" line.
    evidence = "\n".join(
        line
        for line in evidence.splitlines()
        if not _METADATA_LINE.match(line.strip())
    )
    question_words = {
        word
        for word in re.findall(r"[A-Za-z0-9']+", question.lower())
        if word not in _STOP and len(word) > 2
    }
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", evidence)
        if part.strip()
    ] or [evidence.strip()]
    scored: list[tuple[int, int, str]] = []
    for sentence in sentences:
        words = set(re.findall(r"[A-Za-z0-9']+", sentence.lower()))
        overlap = len(question_words & words)
        scored.append((overlap, -len(sentence), sentence))
    scored.sort(reverse=True)
    chosen = scored[0][2]
    extras = []
    for match in re.finditer(r"\b[A-Z][A-Za-z0-9'-]{2,}\b", chosen):
        token = match.group(0)
        lowered = token.lower()
        if lowered in question_words or lowered in _STOP or lowered in _STRUCTURAL:
            continue
        extras.append(token)
    unique = list(dict.fromkeys(extras))
    if unique:
        return unique[-1]
    words = chosen.split()
    return " ".join(words[:18])


class MockLLM(BaseLLMService):
    """Offline stand-in. It does not call xAI and it does not invent benchmark scores.

    Extraction echoes the turn into the real memory schema so SQLite, FTS,
    consolidation, and retrieval still run. Answering is extractive over the
    hydrated record the real search tool returned.
    """

    def __init__(self, model: str = "mock"):
        self.provider_name = "mock"
        self.model = model
        self._service_family = "mock"
        self._usage = Usage(price_known=True)
        self._lock = threading.Lock()

    def snapshot(self) -> Usage:
        with self._lock:
            return Usage(
                calls=self._usage.calls,
                cache_hits=self._usage.cache_hits,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                price_known=True,
            )

    def delta(self, before: Usage) -> Usage:
        after = self.snapshot()
        return Usage(calls=after.calls - before.calls, price_known=True)

    def close(self) -> None:
        return None

    async def process_message(
        self,
        prompt: str | list,
        temperature: float = 0,
        model_id: str | None = None,
        max_tokens: int = 4096,
    ) -> str:
        text = prompt if isinstance(prompt, str) else json.dumps(prompt)
        reply = self._reply(text)
        with self._lock:
            self._usage.calls += 1
        return reply

    def _reply(self, prompt: str) -> str:
        if "<MEMORY_EXTRACTION>" in prompt:
            return self._extraction(prompt)
        if "<CONSOLIDATION_RESULT>" in prompt and "EXISTING_MEMORY" in prompt:
            return self._consolidation(prompt)
        if '"purpose": "expand"' in prompt or '"purpose":"expand"' in prompt:
            return '{"queries": []}'
        if '"purpose": "rerank"' in prompt or '"purpose":"rerank"' in prompt:
            return '{"ranked_ids": [], "abstain": true}'
        if "MEMORY_SELECT" in prompt:
            return self._select(prompt)
        if "MEMORY_ANSWER" in prompt:
            return self._answer(prompt)
        if "unanswerable" in prompt.lower() and "Model Response:" in prompt:
            response = _section(prompt, "Model Response:", "Does the model")
            lowered = response.lower()
            identified = any(
                phrase in lowered
                for phrase in (
                    "not mentioned",
                    "no information",
                    "don't know",
                    "do not know",
                    "cannot answer",
                    "can't answer",
                    "unanswerable",
                    "not in the",
                )
            )
            return "yes" if identified else "no"
        if "Is the model response correct?" in prompt:
            gold = _section(prompt, "Correct Answer:", "Model Response:")
            if "Rubric:" in prompt:
                gold = _section(prompt, "Rubric:", "Model Response:")
            response = _section(prompt, "Model Response:", "Is the model response correct?")
            return "yes" if _contains_gold(gold, response) else "no"
        return "noted"

    def _extraction(self, prompt: str) -> str:
        minimal = "Use only head and notes" in prompt
        raw = _between(prompt, "<CONVERSATION_TURN>", "</CONVERSATION_TURN>")
        user = ""
        assistant = ""
        try:
            payload = json.loads(raw)
            user = str(payload.get("user") or "")
            assistant = str(payload.get("assistant") or "")
        except (json.JSONDecodeError, TypeError):
            user = raw
        combined = _xml_safe(f"{user} {assistant}", 1100)
        head = _xml_safe(combined, 200)
        if minimal:
            return json.dumps({"head": head, "notes": [combined]})
        return json.dumps(
            {
                "head": head,
                "notes": [combined],
                "flow": {
                    "intent": _xml_safe(user or combined, 400),
                    "exploration": _xml_safe(assistant or combined, 400),
                    "outcome": _xml_safe(combined, 400),
                },
                "insights": [],
                "entities": [],
                "domains": [],
                "resources": [],
                "memopad": [],
            }
        )

    def _consolidation(self, prompt: str) -> str:
        ids = re.findall(r'<EXISTING_MEMORY id="([^"]+)">', prompt)
        actions = "\n".join(
            f'  <ACTION id="{memory_id}" type="KEEP"/>' for memory_id in ids
        )
        return f"<CONSOLIDATION_RESULT>\n{actions}\n</CONSOLIDATION_RESULT>"

    def _select(self, prompt: str) -> str:
        ids = re.findall(r"Memory ID:\s*(\S+)", prompt)
        chosen = list(dict.fromkeys(ids))[:3]
        return json.dumps({"memory_ids": chosen})

    def _answer(self, prompt: str) -> str:
        question = _between(prompt, "<QUESTION>", "</QUESTION>")
        evidence = _between(prompt, "<MEMORY_RECORDS>", "</MEMORY_RECORDS>")
        abstain = _between(prompt, "<ABSTAIN>", "</ABSTAIN>").strip() or "No information available"
        if (
            not evidence.strip()
            or "No memories found" in evidence
            or "Record unavailable" in evidence
        ):
            return json.dumps(
                {"reasoning": "no records", "answer": abstain, "confidence": "none"}
            )
        return json.dumps(
            {
                "reasoning": "mock extractive answer",
                "answer": extractive_answer(question, evidence),
                "confidence": "medium",
            }
        )


def _between(text: str, start: str, end: str) -> str:
    if start not in text or end not in text:
        return ""
    return text.split(start, 1)[1].split(end, 1)[0].strip()


def _section(text: str, start: str, end: str) -> str:
    if start not in text:
        return ""
    rest = text.split(start, 1)[1]
    if end in rest:
        rest = rest.split(end, 1)[0]
    return rest.strip()


def _contains_gold(gold: str, response: str) -> bool:
    gold_tokens = [
        token
        for token in re.findall(r"[A-Za-z0-9']+", gold.lower())
        if token not in _STOP and len(token) > 2
    ]
    if not gold_tokens:
        return False
    response_tokens = set(re.findall(r"[A-Za-z0-9']+", response.lower()))
    return all(token in response_tokens for token in gold_tokens)


def build_llm(
    provider: str,
    model: str,
    *,
    cache_dir: Path | None,
    max_concurrency: int,
    ledger: Path | None = None,
) -> Any:
    if provider == "mock":
        return MockLLM(model=model)
    cache = DiskCache(cache_dir) if cache_dir is not None else None
    if provider == "deepinfra":
        return GrokLLM(
            model=model or DEEPINFRA_DEFAULT_MODEL,
            cache=cache,
            max_concurrency=max_concurrency,
            base_url=DEEPINFRA_BASE_URL,
            provider_name="deepinfra",
            key_env="DEEPINFRA_API_KEY",
            # GLM-5.3 thinks by default; reasoning tokens are billed as output.
            extra_body={"thinking": {"type": "disabled"}},
            ledger=ledger,
        )
    return GrokLLM(model=model, cache=cache, max_concurrency=max_concurrency, ledger=ledger)
