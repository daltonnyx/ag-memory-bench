"""Stop benchmark jobs when exact spend passes a limit, or on a billing error.

Spend is read from the ``spend.json`` ledger each run writes (one entry per billed
call, added once). Summing per-item ``usage`` instead double-counts when items run
concurrently, which is what the older guard did.

    python scripts/spend_guard.py --limit 24.5 --glob 'results/r7-*/spend.json' \
        --log-glob 'results/r7-*.log' --log results/r7/guard.log
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

BILLING = re.compile(r"insufficient|billing|out of credit|quota exceeded|HTTP 40[0-9]", re.IGNORECASE)


def total_spend(pattern: str) -> float:
    """Sum of ``cost_usd`` over distinct ledger files (symlinks counted once)."""
    seen: set[str] = set()
    total = 0.0
    for path in glob.glob(pattern):
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        try:
            total += float(json.loads(Path(real).read_text()).get("cost_usd", 0))
        except (OSError, ValueError):
            continue
    return round(total, 6)


def billing_error(log_pattern: str) -> str:
    for path in glob.glob(log_pattern):
        try:
            for line in Path(path).read_text(errors="replace").splitlines():
                if BILLING.search(line) and ("LLMResponseError" in line or "HTTP" in line):
                    return f"{path}: {line[:160]}"
        except OSError:
            continue
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=float, required=True)
    parser.add_argument("--glob", required=True, help="ledger files, e.g. 'results/r7-*/spend.json'")
    parser.add_argument("--log-glob", default="")
    parser.add_argument("--log", type=Path, default=Path("guard.log"))
    parser.add_argument("--interval", type=float, default=20)
    parser.add_argument("--kill", default="memory-eval run")
    args = parser.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    while True:
        spend = total_spend(args.glob)
        problem = billing_error(args.log_glob) if args.log_glob else ""
        with args.log.open("a") as handle:
            handle.write(f"{time.strftime('%H:%M:%S')} spend={spend} billing={problem!r}\n")
        if spend >= args.limit or problem:
            with args.log.open("a") as handle:
                handle.write(f"STOP spend={spend} limit={args.limit} billing={problem!r}\n")
            subprocess.run(["pkill", "-f", args.kill], check=False)
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
