import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


def _run(args: list[str], output: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "agentcrew_memory_eval", *args],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )


def test_cli_mock_run_all_benchmarks_and_resume(tmp_path):
    output = tmp_path / "results"
    first = _run(
        [
            "run",
            "--benchmark",
            "all",
            "--provider",
            "mock",
            "--limit",
            "2",
            "--max-questions",
            "3",
            "--concurrency",
            "1",
            "--data-dir",
            str(FIXTURES),
            "--output",
            str(output),
            "--no-download",
        ],
        output,
    )
    assert first.returncode == 0, first.stderr + first.stdout
    combined = json.loads((output / "results.json").read_text())
    assert {item["benchmark"] for item in combined} == {"locomo", "longmemeval", "dmr"}
    locomo = json.loads((output / "locomo" / "results.json").read_text())
    assert locomo["sample_run"] is True
    assert locomo["llm"]["provider"] == "mock"
    assert locomo["upstream"]["commit"].startswith("ab70078")
    dog = next(item for item in locomo["items"] if item["answer"] == "Scout")
    assert dog["hypothesis"] == "Scout"
    assert dog["score"] == 1
    adversarial = next(item for item in locomo["items"] if item["category"] == "adversarial")
    assert adversarial["score"] == 1
    summary = (output / "locomo" / "summary.md").read_text()
    assert "Small sample" in summary
    assert "single-hop" in summary
    longmem = json.loads((output / "longmemeval" / "results.json").read_text())
    assert longmem["metrics"]["overall_accuracy"] == 1
    assert longmem["metrics"]["abstention_accuracy"] == 1
    dmr = json.loads((output / "dmr" / "results.json").read_text())
    assert dmr["metrics"]["accuracy"] == 1
    calls = locomo["usage"]["calls"]
    second = _run(
        [
            "run",
            "--benchmark",
            "locomo",
            "--provider",
            "mock",
            "--limit",
            "1",
            "--max-questions",
            "3",
            "--data-dir",
            str(FIXTURES),
            "--output",
            str(output / "locomo"),
            "--no-download",
        ],
        output,
    )
    assert second.returncode == 0, second.stderr + second.stdout
    resumed = json.loads((output / "locomo" / "results.json").read_text())
    assert resumed["usage"]["calls"] == calls
    assert "resum" in second.stdout.lower() or resumed["instances_completed"] == 1


def test_cli_refuses_a_grok_run_without_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentcrew_memory_eval",
            "run",
            "--benchmark",
            "locomo",
            "--limit",
            "1",
            "--data",
            str(FIXTURES / "locomo_min.json"),
            "--output",
            str(tmp_path / "out"),
            "--no-download",
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
        env={key: value for key, value in __import__("os").environ.items() if key != "XAI_API_KEY"},
    )
    assert completed.returncode != 0
    assert "XAI_API_KEY" in completed.stderr or "XAI_API_KEY" in completed.stdout
