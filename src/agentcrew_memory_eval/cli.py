"""Command line for memory benchmark runs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from agentcrew_memory_eval.benchmarks import ADAPTERS
from agentcrew_memory_eval.benchmarks.dmr import DMRAdapter
from agentcrew_memory_eval.benchmarks.download import DMR_URL, LOCOMO_URL, LONGMEMEVAL_URLS, download
from agentcrew_memory_eval.benchmarks.locomo import LoCoMoAdapter
from agentcrew_memory_eval.benchmarks.longmemeval import LongMemEvalAdapter
from agentcrew_memory_eval.llm import DEEPINFRA_DEFAULT_MODEL, build_llm
from agentcrew_memory_eval.runner import render_index, run_benchmark
from agentcrew_memory_eval.usage import DEFAULT_MODEL


def _load_env_file(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _silence_logs() -> None:
    logger.remove()
    logger.add(sys.stderr, level="WARNING")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memory-eval",
        description="Evaluate AgentCrew's SQLite long-term memory on LoCoMo, LongMemEval, and DMR.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Ingest conversations, answer from memory, and score")
    run.add_argument("--benchmark", required=True, choices=[*ADAPTERS, "all"])
    run.add_argument(
        "--split",
        default="s",
        choices=["oracle", "s", "m"],
        help="LongMemEval split. s is the paper's main ~115k-token setting; oracle keeps only evidence sessions.",
    )
    run.add_argument("--limit", type=int, default=None, help="Max conversations (LoCoMo, DMR) or questions (LongMemEval)")
    run.add_argument("--sample", type=int, default=None, help="Alias of --limit. Marks the report as a small sample.")
    run.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Cap questions inside each LoCoMo conversation. For LongMemEval and DMR this caps the number of questions.",
    )
    run.add_argument("--concurrency", type=int, default=2, help="Conversations evaluated in parallel")
    run.add_argument("--llm-concurrency", type=int, default=4, help="Simultaneous Grok requests")
    run.add_argument("--provider", choices=["grok", "deepinfra", "mock"], default=None)
    run.add_argument("--model", default=None, help=f"Grok model id (default {DEFAULT_MODEL})")
    run.add_argument("--output", type=Path, default=None)
    run.add_argument("--data", type=Path, default=None, help="Dataset file when running one benchmark")
    run.add_argument("--data-dir", type=Path, default=Path("data"))
    run.add_argument("--cache-dir", type=Path, default=None)
    run.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument(
        "--reuse-store",
        type=Path,
        default=None,
        help="Replay only the select and answer stages (then judge and score) on the "
        "SQLite memory stores of an earlier run's output directory. Nothing is re-ingested. "
        "Single benchmark only; use the same --sample/--max-questions as that run.",
    )
    run.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="Run only the instances whose sample id is listed (one per line). "
        "Lets two code versions evaluate the identical items. Single benchmark only.",
    )
    run.add_argument(
        "--categories",
        default=None,
        help="Comma-separated question categories to keep (e.g. adversarial). Marks the run as a sample.",
    )
    run.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download a missing dataset before running",
    )

    fetch = sub.add_parser("download", help="Download benchmark files into --data-dir")
    fetch.add_argument("--benchmark", required=True, choices=[*ADAPTERS, "all"])
    fetch.add_argument("--split", default="s", choices=["oracle", "s", "m"])
    fetch.add_argument("--data-dir", type=Path, default=Path("data"))
    fetch.add_argument("--force", action="store_true")
    return parser


def _limit(args: argparse.Namespace) -> int | None:
    if args.limit is not None and args.sample is not None and args.limit != args.sample:
        raise SystemExit("--limit and --sample disagree; pass one of them")
    value = args.sample if args.sample is not None else args.limit
    if value is not None and value < 1:
        raise SystemExit("--limit/--sample must be at least 1")
    if args.max_questions is not None and args.max_questions < 1:
        raise SystemExit("--max-questions must be at least 1")
    return value


def _provider(args: argparse.Namespace) -> str:
    if args.provider:
        return args.provider
    if os.environ.get("XAI_API_KEY"):
        return "grok"
    raise SystemExit(
        "XAI_API_KEY is not set, so a Grok run cannot start and no scores were invented. "
        "Export the key, or pass --provider mock to exercise the memory engine offline."
    )


def _names(benchmark: str, split: str) -> list[str]:
    if benchmark == "locomo":
        return ["locomo10.json", "locomo_min.json"]
    if benchmark == "dmr":
        return ["msc_self_instruct.jsonl", "dmr_min.jsonl"]
    official = {
        "oracle": "longmemeval_oracle.json",
        "s": "longmemeval_s_cleaned.json",
        "m": "longmemeval_m_cleaned.json",
    }[split]
    return [official, "longmemeval_min.json"]


def _resolve_data(benchmark: str, split: str, args: argparse.Namespace) -> Path | None:
    if args.data is not None:
        if args.benchmark == "all":
            raise SystemExit("--data is for one benchmark. Use --data-dir with --benchmark all.")
        return args.data
    for name in _names(benchmark, split):
        candidate = args.data_dir / name
        if candidate.exists():
            return candidate
    return None


def _adapter(benchmark: str, split: str, data_dir: Path):
    if benchmark == "locomo":
        return LoCoMoAdapter(data_dir)
    if benchmark == "longmemeval":
        return LongMemEvalAdapter(data_dir, split=split)
    if benchmark == "dmr":
        return DMRAdapter(data_dir)
    raise SystemExit(f"Unknown benchmark {benchmark}")


def _run_one(benchmark: str, args: argparse.Namespace, llm, output: Path, limit: int | None) -> dict:
    adapter = _adapter(benchmark, args.split, args.data_dir)
    path = adapter.ensure(
        _resolve_data(benchmark, args.split, args),
        download_missing=args.download,
    )
    samples = adapter.load(
        path, limit=None if args.ids_file else limit, max_questions=args.max_questions
    )
    if args.ids_file:
        wanted = [s for s in (line.split("#", 1)[0].strip() for line in args.ids_file.read_text().splitlines()) if s]
        by_id = {sample.sample_id: sample for sample in samples}
        missing = [item for item in wanted if item not in by_id]
        if missing:
            raise SystemExit(f"--ids-file lists unknown ids: {missing[:5]}")
        samples = [by_id[item] for item in wanted]
    if not samples:
        raise SystemExit(f"{benchmark}: dataset produced no instances ({path})")
    if args.categories:
        from dataclasses import replace as _replace

        keep = {item.strip() for item in args.categories.split(",") if item.strip()}
        samples = [
            _replace(sample, questions=tuple(q for q in sample.questions if q.category in keep))
            for sample in samples
        ]
        samples = [sample for sample in samples if sample.questions]
        if not samples:
            raise SystemExit(f"--categories {sorted(keep)} matched no questions")
    sample_run = bool(args.categories) or limit is not None or args.max_questions is not None or bool(args.ids_file)
    print(f"{benchmark}: {len(samples)} instance(s) from {path}")
    report = run_benchmark(
        adapter,
        llm,
        samples,
        output,
        concurrency=args.concurrency,
        sample_run=sample_run,
        model=llm.model,
        provider=llm.provider_name,
        reuse_store=args.reuse_store,
    )
    print(f"{benchmark}: wrote {output / 'summary.md'}")
    return report


def _cmd_run(args: argparse.Namespace) -> int:
    limit = _limit(args)
    if args.reuse_store is not None:
        if args.benchmark == "all":
            raise SystemExit("--reuse-store works with one --benchmark, not all.")
        if not (args.reuse_store / "work").is_dir():
            raise SystemExit(f"{args.reuse_store} has no work/ directory of memory stores.")
    provider = _provider(args)
    model = args.model or (
        DEFAULT_MODEL if provider == "grok"
        else DEEPINFRA_DEFAULT_MODEL if provider == "deepinfra"
        else "mock"
    )
    if args.concurrency < 1 or args.llm_concurrency < 1:
        raise SystemExit("concurrency must be at least 1")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or Path("results") / stamp
    if output.exists() and not args.resume and any(output.iterdir()):
        raise SystemExit(f"{output} already exists. Pass --resume or choose another --output.")
    output.mkdir(parents=True, exist_ok=True)
    cache = args.cache_dir or (output / "cache")
    llm = build_llm(
        provider,
        model,
        cache_dir=cache if provider in ("grok", "deepinfra") else None,
        max_concurrency=args.llm_concurrency,
        ledger=output / "spend.json",
    )
    names = list(ADAPTERS) if args.benchmark == "all" else [args.benchmark]
    reports = []
    try:
        for name in names:
            target = output if len(names) == 1 else output / name
            reports.append(_run_one(name, args, llm, target, limit))
    finally:
        close = getattr(llm, "close", None)
        if close:
            close()
    if len(reports) > 1:
        (output / "summary.md").write_text(render_index(reports))
        (output / "results.json").write_text(json.dumps(reports, indent=2))
        print(f"Combined summary: {output / 'summary.md'}")
    headline = reports[-1]
    metrics = headline.get("metrics") or {}
    print(json.dumps({"benchmark": headline["benchmark"], "metrics": metrics, "usage": headline.get("usage")}, indent=2))
    return 0 if all(report["instances_failed"] == 0 for report in reports) else 1


def _cmd_download(args: argparse.Namespace) -> int:
    args.data_dir.mkdir(parents=True, exist_ok=True)
    names = list(ADAPTERS) if args.benchmark == "all" else [args.benchmark]
    for name in names:
        if name == "locomo":
            download(LOCOMO_URL, args.data_dir / "locomo10.json", force=args.force)
        elif name == "dmr":
            download(DMR_URL, args.data_dir / "msc_self_instruct.jsonl", force=args.force)
        else:
            filename = _names("longmemeval", args.split)[0]
            download(LONGMEMEVAL_URLS[args.split], args.data_dir / filename, force=args.force)
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_env_file()
    _silence_logs()
    args = _parser().parse_args(argv)
    if args.command == "download":
        return _cmd_download(args)
    if args.command == "run":
        return _cmd_run(args)
    raise SystemExit(f"Unknown command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
