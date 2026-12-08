"""Pick a fixed, seeded, stratified set of benchmark items and write id files.

Both the baseline and the current code run with `--ids-file`, so they see the
same items. Usage: python scripts/select_ids.py [--seed N] [--out samples]
"""

import argparse
import json
import random
from pathlib import Path


def lme_ids(
    path: Path, rng: random.Random, per_type: int, abstention: int, exclude: set[str] = frozenset()
) -> list[str]:
    entries = [e for e in json.loads(path.read_text()) if str(e["question_id"]) not in exclude]
    by_type: dict[str, list[str]] = {}
    abstain: list[str] = []
    for entry in entries:
        qid = str(entry["question_id"])
        if "_abs" in qid:
            abstain.append(qid)
        else:
            by_type.setdefault(entry["question_type"], []).append(qid)
    chosen: list[str] = []
    for kind in sorted(by_type):
        chosen += rng.sample(by_type[kind], per_type)
    chosen += rng.sample(abstain, abstention)
    return chosen


def lme_s_ids(path: Path, rng: random.Random, per_type: int, abstention: int) -> list[str]:
    """longmemeval_s: ``per_type`` per answerable type plus ``abstention`` abstention ids
    spread over the abstention types, interleaved round-robin by type so that a run
    stopped early is still stratified."""
    by_type: dict[str, list[str]] = {}
    abstain: dict[str, list[str]] = {}
    for entry in json.loads(path.read_text()):
        qid = str(entry["question_id"])
        target = abstain if "_abs" in qid else by_type
        target.setdefault(entry["question_type"], []).append(qid)
    groups = [rng.sample(by_type[kind], per_type) for kind in sorted(by_type)]
    kinds = sorted(abstain)
    picks = [rng.sample(abstain[kind], 1) for kind in kinds]
    pool = [qid for kind in kinds for qid in abstain[kind] if qid not in sum(picks, [])]
    extra = rng.sample(pool, max(0, abstention - len(picks)))
    flat = sum(picks, []) + extra
    groups.append(flat[:abstention])
    ordered: list[str] = []
    for index in range(max(len(group) for group in groups)):
        for group in groups:
            if index < len(group):
                ordered.append(group[index])
    return ordered


def dmr_ids(path: Path, rng: random.Random, count: int) -> list[str]:
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    return [f"dmr-{index}" for index in sorted(rng.sample(range(len(lines)), count))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("samples"))
    parser.add_argument("--lme-per-type", type=int, default=2)
    parser.add_argument("--lme-abstention", type=int, default=3)
    parser.add_argument("--dmr", type=int, default=10)
    parser.add_argument("--exclude", type=Path, default=None, help="ids file whose LongMemEval ids must not be reused")
    parser.add_argument("--name", default="", help="suffix for a second LongMemEval batch, e.g. -b; skips DMR/LoCoMo")
    parser.add_argument("--lme-s", action="store_true", help="select from longmemeval_s_cleaned.json (use --lme-per-type/--lme-abstention)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    if args.lme_s:
        ids = lme_s_ids(args.data_dir / "longmemeval_s_cleaned.json", rng, args.lme_per_type, args.lme_abstention)
        name = args.name or f"-{len(ids)}"
        (args.out / f"longmemeval-s{name}.ids").write_text("\n".join(ids) + "\n")
        print(f"seed={args.seed} lme-s={len(ids)}")
        return
    exclude = set(args.exclude.read_text().split()) if args.exclude else set()
    lme = lme_ids(args.data_dir / "longmemeval_oracle.json", rng, args.lme_per_type, args.lme_abstention, exclude)
    if args.name:
        (args.out / f"longmemeval-oracle{args.name}.ids").write_text("\n".join(lme) + "\n")
        print(f"seed={args.seed} lme{args.name}={len(lme)}")
        return
    dmr = dmr_ids(args.data_dir / "msc_self_instruct.jsonl", rng, args.dmr)
    (args.out / "longmemeval-oracle.ids").write_text("\n".join(lme) + "\n")
    (args.out / "dmr.ids").write_text("\n".join(dmr) + "\n")
    (args.out / "locomo.ids").write_text("conv-30\n")
    print(f"seed={args.seed} lme={len(lme)} dmr={len(dmr)}")


if __name__ == "__main__":
    main()
