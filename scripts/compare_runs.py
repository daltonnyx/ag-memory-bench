"""Paired comparison of LongMemEval runs: python scripts/compare_runs.py BASE CUR [-v]

A run may be several result dirs joined with '+' (later dirs override earlier ones),
e.g. glm-base-lme+glm-base-lme-fix.
"""
import collections
import glob
import json
import sys


def load(run):
    out = {}
    for name in run.split("+"):
        for path in glob.glob(f"results/{name}/items/*.json"):
            data = json.load(open(path))
            if data.get("status") != "complete":
                continue
            for index, q in enumerate(data["questions"]):
                out[(data["sample_id"], index)] = q
    return out


def label(q):
    return ("abstention/" if "_abs" in q["question_id"] else "") + (q.get("category") or "?")


def stage(q):
    return (q.get("answer_trace") or {}).get("stage_ended")


def main():
    base, cur = load(sys.argv[1]), load(sys.argv[2])
    keys = sorted(set(base) & set(cur))
    rows = collections.defaultdict(lambda: [0, 0, 0])
    wins, losses = [], []
    for key in keys:
        sb, sc = int(bool(base[key].get("judge_label"))), int(bool(cur[key].get("judge_label")))
        rows[label(base[key])][0] += sb
        rows[label(base[key])][1] += sc
        rows[label(base[key])][2] += 1
        if sc > sb:
            wins.append(key)
        if sc < sb:
            losses.append(key)
    tb, tc = sum(r[0] for r in rows.values()), sum(r[1] for r in rows.values())
    print(f"n={len(keys)} base={tb} ({tb/len(keys):.3f}) cur={tc} ({tc/len(keys):.3f}) wins={len(wins)} losses={len(losses)}")
    for name, (b, c, n) in sorted(rows.items()):
        print(f"  {name:36s} n={n:2d} base={b} cur={c}")
    stages = collections.Counter(stage(cur[k]) for k in keys if "_abs" not in cur[k]["question_id"])
    print("  cur stages (answerable):", dict(stages))
    print("  answerable questions answered 'no information':", sum(
        1 for k in keys if "_abs" not in cur[k]["question_id"] and "No information" in cur[k]["hypothesis"]))
    if "-v" in sys.argv:
        for title, group in (("WINS", wins), ("LOSSES", losses)):
            print(title)
            for key in group:
                print(f"- {key[0]} [{label(cur[key])}] gold={str(cur[key]['answer'])[:50]!r} base={base[key]['hypothesis'][:70]!r} cur={cur[key]['hypothesis'][:70]!r} [{stage(cur[key])}]")


main()
