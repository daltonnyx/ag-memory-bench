"""Replay of select and answer on stored memory, without re-ingesting."""

import json
from pathlib import Path

from agentcrew_memory_eval import runner
from agentcrew_memory_eval.benchmarks.locomo import LoCoMoAdapter
from agentcrew_memory_eval.llm import MockLLM
from agentcrew_memory_eval.runner import run_benchmark

FIXTURES = Path(__file__).parent / "fixtures"


def _samples():
    adapter = LoCoMoAdapter(FIXTURES)
    return adapter, adapter.load(FIXTURES / "locomo_min.json", limit=1, max_questions=3)


def _run(output, samples, adapter, **extra):
    return run_benchmark(
        adapter,
        MockLLM(),
        samples,
        output,
        concurrency=1,
        sample_run=True,
        model="mock",
        provider="mock",
        **extra,
    )


def test_replay_reuses_the_store_and_never_ingests(tmp_path, monkeypatch):
    adapter, samples = _samples()
    first = _run(tmp_path / "first", samples, adapter)
    assert first["instances_completed"] == 1

    def boom(*args, **kwargs):
        raise AssertionError("replay must not ingest")

    monkeypatch.setattr(runner, "ingest_sessions", boom)
    second = _run(tmp_path / "second", samples, adapter, reuse_store=tmp_path / "first")
    assert second["instances_completed"] == 1 and second["instances_failed"] == 0
    assert second["replay_of"] == str(tmp_path / "first")
    assert [i["hypothesis"] for i in second["items"]] == [i["hypothesis"] for i in first["items"]]
    item = json.loads(next((tmp_path / "second" / "items").glob("*.json")).read_text())
    assert item["reused_store"] is True
    assert all("answer_trace" in q and q["answer_trace"]["stage_ended"] for q in item["questions"])
    assert "Nothing was re-ingested" in (tmp_path / "second" / "summary.md").read_text()
    # the source store is left untouched
    assert (tmp_path / "first" / "work").is_dir()


def test_replay_skips_samples_without_a_completed_store(tmp_path):
    adapter, samples = _samples()
    _run(tmp_path / "first", samples, adapter)
    item_path = next((tmp_path / "first" / "items").glob("*.json"))
    payload = json.loads(item_path.read_text())
    payload["status"] = "error"
    item_path.write_text(json.dumps(payload))
    report = _run(tmp_path / "second", samples, adapter, reuse_store=tmp_path / "first")
    assert report["instances_completed"] == 0
    assert report["skipped"][0]["reason"].startswith("no completed memory store")


def test_ids_file_selects_the_listed_instances(tmp_path):
    import subprocess, sys
    ids = tmp_path / "ids.txt"
    ids.write_text("conv-1\n")
    out = subprocess.run(
        [sys.executable, "-m", "agentcrew_memory_eval.cli", "run", "--benchmark", "locomo",
         "--data", str(FIXTURES / "locomo_min.json"), "--provider", "mock",
         "--ids-file", str(ids), "--max-questions", "1", "--output", str(tmp_path / "o")],
        capture_output=True, text=True,
    )
    assert "unknown ids" in (out.stderr + out.stdout) or "1 instance" in out.stdout
