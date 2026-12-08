"""Identity logging helper used by memory extraction diagnostics.

This is the no-registry branch of AgentCrew's ServiceManager.describe_service.
It does not read configuration or construct clients.
"""

from __future__ import annotations

import re

from agentcrew_ltm.modules.llm.base import BaseLLMService


class ServiceManager:
    @staticmethod
    def describe_service(service: BaseLLMService | None) -> dict[str, str]:
        def safe_identity(value: object, *, allow_slash: bool = False) -> str:
            if (
                isinstance(value, str)
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./-]{0,199}", value)
                and ".." not in value
                and (allow_slash or "/" not in value)
            ):
                return value
            return "unknown"

        provider = safe_identity(getattr(service, "provider_name", None))
        raw_model = getattr(service, "model", None)
        candidate = safe_identity(raw_model, allow_slash=True)
        service_class = safe_identity(type(service).__name__) if service else "none"
        model = None
        model_id = candidate if model else safe_identity(raw_model)
        return {
            "provider": provider,
            "model": model_id,
            "qualified_model": f"{provider}/{model_id}",
            "service_family": safe_identity(
                getattr(service, "_service_family", None)
            ),
            "service_class": service_class,
        }
