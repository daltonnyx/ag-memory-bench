"""Benchmark adapters. Each one turns a dataset into sessions and questions."""

from agentcrew_memory_eval.benchmarks.dmr import DMRAdapter
from agentcrew_memory_eval.benchmarks.locomo import LoCoMoAdapter
from agentcrew_memory_eval.benchmarks.longmemeval import LongMemEvalAdapter

ADAPTERS = {
    "locomo": LoCoMoAdapter,
    "longmemeval": LongMemEvalAdapter,
    "dmr": DMRAdapter,
}

__all__ = ["ADAPTERS", "LoCoMoAdapter", "LongMemEvalAdapter", "DMRAdapter"]
