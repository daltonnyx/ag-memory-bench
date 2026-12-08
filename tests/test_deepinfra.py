"""DeepInfra provider (OpenAI-compatible endpoint) wiring."""

import asyncio

from agentcrew_memory_eval.llm import DEEPINFRA_BASE_URL, build_llm
from agentcrew_memory_eval.usage import price_per_million


def test_deepinfra_provider_uses_its_endpoint_key_and_disables_thinking(monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test-key")
    llm = build_llm("deepinfra", "zai-org/GLM-5.3-Flash", cache_dir=None, max_concurrency=1)
    assert llm.provider_name == "deepinfra"
    assert llm._base_url == DEEPINFRA_BASE_URL
    assert llm._extra_body == {"thinking": {"type": "disabled"}}
    assert price_per_million("zai-org/GLM-5.3-Flash") == (0.15, 0.50, True)


def test_think_tags_are_stripped_from_the_reply(monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test-key")
    llm = build_llm("deepinfra", "zai-org/GLM-5.3-Flash", cache_dir=None, max_concurrency=1)

    class Response:
        status_code = 200

        def json(self):
            return {
                "choices": [{"message": {"content": '<think>hmm</think>{"answer": "ok"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

    sent = {}

    def fake_post(body):
        sent.update(body)
        return Response()

    monkeypatch.setattr(llm, "_post_with_retries", fake_post)
    text = asyncio.run(llm.process_message("hi"))
    assert text == '{"answer": "ok"}'
    assert sent["thinking"] == {"type": "disabled"}
