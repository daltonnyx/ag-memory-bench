# Glue for the vendored memory engine, not a verbatim AgentCrew copy.
# Minimal stand-in for AgentCrew's LLM base.
# The memory engine only needs process_message and LLMResponseError.
# Copyright 2025 Saigon Technology for the upstream types this mirrors.

from __future__ import annotations

from typing import Any


class LLMResponseError(RuntimeError):
    """Provider-neutral terminal failure with bounded, non-content metadata."""

    def __init__(self, message: str, *, output_truncated: bool = False):
        super().__init__(message)
        self.output_truncated = output_truncated


class BaseLLMService:
    """Duck-typed subset of AgentCrew's BaseLLMService used by memory."""

    _service_family: str | None = None

    @property
    def provider_name(self) -> str:
        return getattr(self, "_provider_name", "unknown")

    @provider_name.setter
    def provider_name(self, value: str):
        self._provider_name = value

    @property
    def model(self) -> str:
        return getattr(self, "_model", "unknown")

    @model.setter
    def model(self, value: str):
        self._model = value

    async def process_message(
        self,
        prompt: str | list,
        temperature: float = 0,
        model_id: str | None = None,
    ) -> str:
        raise NotImplementedError

    def calculate_cost(
        self, input_tokens: int, output_tokens: int, cached_tokens: int = 0
    ) -> float:
        return 0.0

    async def stream_assistant_response(self, messages: list[dict[str, Any]]) -> Any:
        raise NotImplementedError
