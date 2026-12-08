"""Exact spend accounting under concurrency, and the guard's ledger reader."""

import importlib.util
import json
import threading
from pathlib import Path

from agentcrew_memory_eval.llm import GrokLLM, build_llm

SPEC = importlib.util.spec_from_file_location(
    "spend_guard", Path(__file__).parent.parent / "scripts" / "spend_guard.py"
)
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


class _Response:
    status_code = 200

    def json(self):
        return {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
        }


def _llm(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test-key")
    llm = build_llm(
        "deepinfra", "zai-org/GLM-5.3-Flash", cache_dir=None, max_concurrency=8,
        ledger=tmp_path / "spend.json",
    )
    monkeypatch.setattr(llm, "_post_with_retries", lambda body: _Response())
    return llm


def test_ledger_counts_each_call_once_under_concurrency(tmp_path, monkeypatch):
    llm = _llm(tmp_path, monkeypatch)
    before = llm.snapshot()

    def work(n):
        for i in range(25):
            llm._complete(f"prompt {n}-{i}", 0, llm.model, 100)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ledger = json.loads((tmp_path / "spend.json").read_text())
    per_call = (1000 * 0.15 + 100 * 0.50) / 1_000_000
    assert ledger["calls"] == 200
    assert abs(ledger["cost_usd"] - 200 * per_call) < 1e-9
    assert abs(llm.delta(before).estimated_cost_usd - 200 * per_call) < 1e-9


def test_per_sample_snapshots_overlap_but_the_ledger_does_not(tmp_path, monkeypatch):
    """Two 'samples' whose snapshot windows overlap each see the other's calls."""
    llm = _llm(tmp_path, monkeypatch)
    a0 = llm.snapshot()
    llm._complete("a1", 0, llm.model, 100)
    b0 = llm.snapshot()
    llm._complete("b1", 0, llm.model, 100)
    llm._complete("a2", 0, llm.model, 100)
    a_total = llm.delta(a0).calls
    b_total = llm.delta(b0).calls
    assert a_total + b_total > 3  # per-sample deltas double-count the overlap
    assert json.loads((tmp_path / "spend.json").read_text())["calls"] == 3


def test_resumed_run_keeps_the_earlier_ledger_total(tmp_path, monkeypatch):
    llm = _llm(tmp_path, monkeypatch)
    llm._complete("x", 0, llm.model, 100)
    first = json.loads((tmp_path / "spend.json").read_text())["cost_usd"]
    again = _llm(tmp_path, monkeypatch)
    again._complete("y", 0, again.model, 100)
    assert abs(json.loads((tmp_path / "spend.json").read_text())["cost_usd"] - 2 * first) < 1e-9


def test_guard_sums_ledgers_once_and_ignores_symlinks(tmp_path):
    for name, cost in (("r7-a", 1.25), ("r7-b", 0.5)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "spend.json").write_text(json.dumps({"cost_usd": cost}))
    (tmp_path / "r7-link").symlink_to(tmp_path / "r7-a")
    assert guard.total_spend(str(tmp_path / "r7-*" / "spend.json")) == 1.75


def test_guard_flags_billing_errors(tmp_path):
    (tmp_path / "r7-x.log").write_text("ok\nLLMResponseError: deepinfra HTTP 402: insufficient funds\n")
    assert "402" in guard.billing_error(str(tmp_path / "r7-*.log"))
    (tmp_path / "r7-x.log").write_text("Memory extraction attempt failed: category=schema\n")
    assert guard.billing_error(str(tmp_path / "r7-*.log")) == ""
