"""Run one benchmark end to end and write JSON plus a markdown summary."""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from agentcrew_ltm import (
    UPSTREAM_COMMIT,
    UPSTREAM_COMMIT_DATE,
    UPSTREAM_COPYRIGHT,
    UPSTREAM_LICENSE,
    UPSTREAM_MEMORY_COMMIT,
    UPSTREAM_REPOSITORY,
)
from agentcrew_ltm.modules.memory.sqlite_service import SQLiteMemoryService
from agentcrew_memory_eval.answer import answer_question_traced
from agentcrew_memory_eval.benchmarks.base import Sample
from agentcrew_memory_eval.ingest import QUESTION_SESSION, ingest_sessions
from agentcrew_memory_eval.usage import Usage

UPSTREAM = {
    "repository": UPSTREAM_REPOSITORY,
    "commit": UPSTREAM_COMMIT,
    "commit_date": UPSTREAM_COMMIT_DATE,
    "memory_commit": UPSTREAM_MEMORY_COMMIT,
    "license": UPSTREAM_LICENSE,
    "copyright": UPSTREAM_COPYRIGHT,
}


def _agent_name(sample_id: str) -> str:
    cleaned = "".join(char if char.isalnum() else "_" for char in sample_id)
    return f"bench_{cleaned[:80] or 'sample'}"


def _safe(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "._-" else "_" for char in value)
    return cleaned[:120] or "sample"


def _question_records(
    sample: Sample, hypotheses: list[str], traces: list[dict] | None = None
) -> list[dict]:
    records = []
    traces = traces or [None] * len(hypotheses)
    for question, hypothesis, trace in zip(
        sample.questions, hypotheses, traces, strict=True
    ):
        records.append(
            {
                "sample_id": sample.sample_id,
                "question_id": question.question_id,
                "category": question.category,
                "category_id": question.metadata.get("category_id"),
                "question_type": question.metadata.get("question_type", question.category),
                "abstention": bool(question.metadata.get("abstention")),
                "question": question.question,
                "answer": question.answer,
                "hypothesis": hypothesis,
                "question_date": question.metadata.get("question_date"),
                "answer_trace": trace,
            }
        )
    return records


# 16 tokens truncated a GLM reply once; the judge only needs a yes/no, but a
# reasoning-prone model can spend a few tokens before it.
JUDGE_MAX_TOKENS = 64


def _judge_sample(adapter, llm, records: list[dict]) -> None:
    if not hasattr(adapter, "judge_prompt"):
        return
    for record in records:
        prompt = adapter.judge_prompt(record)
        reply = asyncio.run(llm.process_message(prompt, temperature=0, max_tokens=JUDGE_MAX_TOKENS))
        from agentcrew_memory_eval.scoring import judge_says_yes

        record["judge_response"] = reply
        record["judge_label"] = judge_says_yes(reply)


def copy_memory_store(source: Path, target: Path) -> None:
    """Consistent copy of a finished SQLite memory store (handles a WAL file)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    origin = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    try:
        destination = sqlite3.connect(target)
        try:
            origin.backup(destination)
        finally:
            destination.close()
    finally:
        origin.close()


def evaluate_sample(
    adapter,
    llm,
    sample: Sample,
    work_dir: Path,
    *,
    reuse_store: bool = False,
) -> dict:
    """Ingest (unless the store was copied in already), answer, judge and score.

    With reuse_store the SQLite store in work_dir is used as it is. Only the
    select and answer stages, then judging and scoring, run.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    database = work_dir / "memory.sqlite"
    agent = _agent_name(sample.sample_id)
    before = llm.snapshot()
    service = SQLiteMemoryService(database, llm)
    try:
        if reuse_store:
            stored = 0
            service.session_id = QUESTION_SESSION
        else:
            stored = ingest_sessions(service, sample.sessions, agent)

        async def _answers() -> tuple[list[str], list[dict]]:
            hypotheses = []
            traces = []
            for question in sample.questions:
                text, trace = await answer_question_traced(
                    service,
                    llm,
                    agent,
                    question,
                    instructions=adapter.answer_instructions(question),
                    abstain=adapter.abstain_text(question),
                )
                hypotheses.append(text)
                traces.append(trace.to_dict())
            return hypotheses, traces

        hypotheses, traces = asyncio.run(_answers())
    finally:
        service.shutdown()
    records = _question_records(sample, hypotheses, traces)
    _judge_sample(adapter, llm, records)
    if records:
        adapter.score(records)
    usage = llm.delta(before)
    return {
        "sample_id": sample.sample_id,
        "status": "complete",
        "agent_name": agent,
        "sessions": len(sample.sessions),
        "turns_stored": stored,
        "reused_store": reuse_store,
        "questions": records,
        "usage": usage.to_dict(),
    }


def _load_done(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if payload.get("status") == "complete":
        return payload
    return None


def _usage_from(payload: dict | None) -> Usage:
    raw = (payload or {}).get("usage") or {}
    return Usage(
        calls=int(raw.get("calls") or 0),
        cache_hits=int(raw.get("cache_hits") or 0),
        input_tokens=int(raw.get("input_tokens") or 0),
        output_tokens=int(raw.get("output_tokens") or 0),
        estimated_cost_usd=float(raw.get("estimated_cost_usd") or 0),
        price_known=bool(raw.get("price_known", True)),
    )


def render_summary(report: dict) -> str:
    lines = [f"# {report['benchmark']}"]
    if report.get("sample_run"):
        lines += [
            "",
            "**Small sample.** These numbers are not a full-benchmark result. "
            "They cover only the conversations or questions selected with `--limit`, `--sample`, or `--max-questions`.",
        ]
    lines += [
        "",
        f"LLM: `{report['llm']['provider']}` / `{report['llm']['model']}`",
        f"Memory source: AgentCrew `{report['upstream']['commit']}` ({report['upstream']['commit_date']})",
        f"Instances: {report['instances_completed']} completed, {report['instances_failed']} failed, {report['instances_total']} selected",
        "",
        "## Scores",
        "",
    ]
    metrics = report.get("metrics") or {}
    protocol = metrics.get("protocol")
    if protocol:
        lines.append(f"Protocol: {protocol}")
        lines.append("")
    for key, value in metrics.items():
        if key in {"protocol", "by_category", "split"}:
            continue
        if isinstance(value, float):
            lines.append(f"- **{key}**: {value:.4f}")
        elif value is None:
            lines.append(f"- **{key}**: n/a")
        else:
            lines.append(f"- **{key}**: {value}")
    categories = metrics.get("by_category") or {}
    if categories:
        lines += ["", "| Category | Score | N |", "| --- | ---: | ---: |"]
        for name, stats in categories.items():
            score = stats.get("score")
            shown = "n/a" if score is None else f"{score:.4f}"
            lines.append(f"| {name} | {shown} | {stats.get('n', 0)} |")
    usage = report.get("usage") or {}
    lines += [
        "",
        "## Token usage",
        "",
        f"- Calls: {usage.get('calls', 0)} (cache hits: {usage.get('cache_hits', 0)})",
        f"- Input tokens: {usage.get('input_tokens', 0)}",
        f"- Output tokens: {usage.get('output_tokens', 0)}",
        f"- Estimated cost (USD, list price, cache discounts not applied): {usage.get('estimated_cost_usd', 0)}",
        f"- Price table matched the model: {usage.get('price_known', True)}",
        "",
    ]
    if report.get("llm", {}).get("provider") == "mock":
        lines.append(
            "This run used the mock LLM. It exercises the real SQLite memory engine offline and does not call Grok. Do not compare these scores to published numbers."
        )
    if report.get("replay_of"):
        lines += [
            "",
            f"Replay: select and answer re-run on the memory stores of `{report['replay_of']}`. "
            "Nothing was re-ingested.",
        ]
        for item in report.get("skipped") or []:
            lines.append(f"- skipped `{item['sample_id']}`: {item['reason']}")
    if report.get("errors"):
        lines += ["", "## Errors", ""]
        for error in report["errors"]:
            lines.append(f"- `{error['sample_id']}`: {error['error']}")
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    adapter,
    llm,
    samples: list[Sample],
    output_dir: Path,
    *,
    concurrency: int,
    sample_run: bool,
    model: str,
    provider: str,
    reuse_store: Path | None = None,
) -> dict:
    """Run a benchmark. With reuse_store, replay select and answer on that run's stores."""
    run_start = llm.snapshot()
    output_dir.mkdir(parents=True, exist_ok=True)
    skipped: list[dict] = []
    if reuse_store is not None:
        usable = []
        for sample in samples:
            source_item = _load_done(
                reuse_store / "items" / f"{_safe(sample.sample_id)}.json"
            )
            source_db = reuse_store / "work" / _safe(sample.sample_id) / "memory.sqlite"
            if source_item is not None and source_db.exists():
                usable.append(sample)
            else:
                skipped.append(
                    {
                        "sample_id": sample.sample_id,
                        "reason": "no completed memory store in the source run",
                    }
                )
        samples = usable
    items_dir = output_dir / "items"
    work_root = output_dir / "work"
    items_dir.mkdir(parents=True, exist_ok=True)
    completed: list[dict] = []
    errors: list[dict] = []
    pending: list[Sample] = []
    for sample in samples:
        item_path = items_dir / f"{_safe(sample.sample_id)}.json"
        done = _load_done(item_path)
        if done is not None:
            completed.append(done)
        else:
            pending.append(sample)

    def _one(sample: Sample) -> dict:
        item_path = items_dir / f"{_safe(sample.sample_id)}.json"
        work_dir = work_root / _safe(sample.sample_id)
        if work_dir.exists():
            shutil.rmtree(work_dir)
        try:
            if reuse_store is not None:
                copy_memory_store(
                    reuse_store / "work" / _safe(sample.sample_id) / "memory.sqlite",
                    work_dir / "memory.sqlite",
                )
            payload = evaluate_sample(
                adapter, llm, sample, work_dir, reuse_store=reuse_store is not None
            )
        except Exception as exc:
            payload = {
                "sample_id": sample.sample_id,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=20),
                "questions": [],
                "usage": Usage().to_dict(),
            }
        item_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        return payload

    if pending:
        workers = max(1, min(concurrency, len(pending)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_one, sample): sample for sample in pending}
            for future in as_completed(futures):
                payload = future.result()
                if payload.get("status") == "complete":
                    completed.append(payload)
                else:
                    errors.append(
                        {"sample_id": payload.get("sample_id"), "error": payload.get("error")}
                    )

    question_rows = [
        question
        for item in completed
        for question in item.get("questions") or []
    ]
    metrics = adapter.score(question_rows) if question_rows else {
        "protocol": getattr(adapter, "name", ""),
        "by_category": {},
        "n": 0,
    }
    # Per-item usage is a snapshot/delta of one shared counter, so it double-counts
    # when items run concurrently. The run total comes from the LLM's own counter.
    items_sum = Usage()
    for item in completed:
        items_sum = items_sum.add(_usage_from(item))
    exact = llm.delta(run_start) if hasattr(llm, "delta") else None
    usage = exact if exact is not None and (exact.calls or exact.cache_hits) else items_sum
    report = {
        "benchmark": adapter.name,
        "split": getattr(adapter, "split", None),
        "sample_run": sample_run,
        "generated_at": datetime.now(UTC).isoformat(),
        "llm": {"provider": provider, "model": model},
        "upstream": UPSTREAM,
        "instances_total": len(samples),
        "instances_completed": len(completed),
        "instances_failed": len(errors),
        "questions": len(question_rows),
        "metrics": metrics,
        "usage": usage.to_dict(),
        "usage_items_sum_overcounts_when_concurrent": items_sum.to_dict(),
        "errors": errors,
        "replay_of": str(reuse_store) if reuse_store is not None else None,
        "skipped": skipped,
        "items": question_rows,
    }
    (output_dir / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (output_dir / "summary.md").write_text(render_summary(report))
    return report


def render_index(reports: list[dict]) -> str:
    lines = ["# Memory benchmark summary", ""]
    if any(report.get("sample_run") for report in reports):
        lines.append("**Small sample.** At least one benchmark below was limited.")
        lines.append("")
    lines += ["| Benchmark | Headline | N | Estimated USD |", "| --- | --- | ---: | ---: |"]
    for report in reports:
        metrics = report.get("metrics") or {}
        headline = next(
            (
                f"{key}={value:.4f}"
                for key, value in metrics.items()
                if isinstance(value, float)
            ),
            "n/a",
        )
        cost = (report.get("usage") or {}).get("estimated_cost_usd", 0)
        lines.append(
            f"| {report['benchmark']} | {headline} | {report.get('questions', 0)} | {cost} |"
        )
    lines.append("")
    return "\n".join(lines)
