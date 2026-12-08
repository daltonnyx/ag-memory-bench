# Run a small Grok sample

Python 3.12 or newer. From the unpacked tree (or a clone of `memory-eval.bundle`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
export XAI_API_KEY=your-key
```

The client calls `https://api.x.ai/v1`. The default model is `grok-4.1-fast-non-reasoning`. Pass `--model` to change it.

## Download each dataset

```bash
memory-eval download --benchmark locomo
memory-eval download --benchmark longmemeval --split oracle
memory-eval download --benchmark longmemeval --split s
memory-eval download --benchmark dmr
```

Files land in `data/`:

- `data/locomo10.json`
- `data/longmemeval_oracle.json` (evidence sessions only; use this for the small sample)
- `data/longmemeval_s_cleaned.json` (LongMemEval-S, the paper's main haystack, about 277 MB)
- `data/msc_self_instruct.jsonl` (DMR)

`--split m` downloads the much larger LongMemEval-M file. Skip it for a sample.

## Small Grok sample: two instances per benchmark

LoCoMo `--sample 2` is two conversations. Each one has on the order of 200 questions, so `--max-questions 5` keeps the sample small. LongMemEval `--sample 2` is two questions, each with its own history. DMR `--sample 2` is two conversations. Reports are marked as a small sample.

```bash
memory-eval run --benchmark locomo --provider grok --sample 2 --max-questions 5 --concurrency 1 --output results/grok-locomo
memory-eval run --benchmark longmemeval --provider grok --split oracle --sample 2 --concurrency 1 --output results/grok-longmemeval
memory-eval run --benchmark dmr --provider grok --sample 2 --concurrency 1 --output results/grok-dmr
```

Read `results/grok-*/summary.md` and `results.json`. Per-category scores, token counts, and estimated list-price cost are in the summary. These are not full-benchmark numbers.

To score the same two LongMemEval questions against the full S haystack instead of oracle, rerun the second command with `--split s`.
