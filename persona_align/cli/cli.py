#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
CLI argument parser for ``python -m persona_align.cli.run``.
"""
import argparse


def _positive_int(value: str) -> int:
    """argparse type for an integer that must be at least 1."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be an integer >= 1, got {number}")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Build and return the CLI argument parser for ``persona_align.cli.run``."""
    parser = argparse.ArgumentParser(
        description="3-phase baseline evaluation: zero-shot -> training -> post-training eval"
    )

    # General args
    parser.add_argument(
        "--agents", nargs="+", default=None,
        help="Agent names to evaluate (default: all baselines)",
    )
    parser.add_argument(
        "--max-turns", type=int, default=6,
        help="Maximum conversation turns per interaction (default: 6)",
    )
    parser.add_argument(
        "--num-tasks", type=int, default=5,
        help="Number of training tasks per persona in phase 2 (default: 5)",
    )
    parser.add_argument(
        "--personas-file",
        default="data/personas.json",
        help="Path to personas JSON file",
    )
    parser.add_argument(
        "--num-personas", type=int, default=None,
        help="Limit to N personas, starting at --persona-offset (default: use all)",
    )
    parser.add_argument(
        "--persona-offset", type=int, default=0,
        help="Start index into the persona list before taking --num-personas "
             "(default: 0). Use 0, N, 2N, ... across runs to select disjoint, "
             "non-overlapping sets of personas.",
    )
    parser.add_argument(
        "--tasks-file", default=None,
        help="Path to per-user tasks JSON (persona-keyed or task-keyed format).",
    )
    parser.add_argument(
        "--output-dir", default="output/baselines",
        help="Base directory for output files (default: output/baselines)",
    )
    parser.add_argument(
        "--list-agents", action="store_true",
        help="List all available agents and exit",
    )
    parser.add_argument(
        "--hf-model", default=None,
        help="HuggingFace model name/path for learning-based agents (LoRA, DPO)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for task splitting (default: 42)",
    )
    parser.add_argument(
        "--num-eval-tasks", type=int, default=5,
        help="Number of held-out evaluation tasks per persona (default: 5)",
    )
    parser.add_argument(
        "--eval-every", type=_positive_int, default=1,
        help=(
            "Run the held-out eval every N training rounds instead of every round. "
            "Round 1 and the final round are always evaluated. Held-out eval dominates "
            "wall clock, so --eval-every 2 roughly halves it (default: 1)"
        ),
    )

    parser.add_argument(
        "--tqdm", action="store_true",
        help="Show tqdm progress bars for batch API calls",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Show per-turn batch runner progress and timing",
    )

    # Agent backend group
    agent_group = parser.add_argument_group("agent backend")
    agent_group.add_argument(
        "--agent-backend", choices=["openai", "vllm"], default="openai",
        help="Agent LLM backend: openai or vllm (default: openai)",
    )
    agent_group.add_argument(
        "--agent-model", default="gpt-4o-mini",
        help="Agent model name (default: gpt-4o-mini)",
    )

    # Proxy backend group (defaults to None; falls back to agent values at runtime)
    proxy_group = parser.add_argument_group("proxy backend")
    proxy_group.add_argument(
        "--proxy-backend", choices=["openai", "vllm"], default=None,
        help="Proxy LLM backend: openai or vllm (default: same as --agent-backend)",
    )
    proxy_group.add_argument(
        "--proxy-model", default=None,
        help="Proxy model name (default: same as --agent-model)",
    )
    proxy_group.add_argument(
        "--proxy-base-url", default=None,
        help=(
            "Base URL of an OpenAI-compatible server for the proxy, e.g. a `vllm serve` "
            "endpoint at http://localhost:8001/v1. Requires --proxy-backend openai."
        ),
    )

    # vLLM args group (shared across whichever role uses vLLM)
    vllm_group = parser.add_argument_group("vLLM")
    vllm_group.add_argument(
        "--gpu-memory-utilization", type=float, default=0.9,
        help="vLLM GPU memory utilization (default: 0.9)",
    )
    vllm_group.add_argument(
        "--max-model-len", type=int, default=None,
        help="vLLM max sequence length (default: model's max)",
    )
    vllm_group.add_argument(
        "--dtype", default="auto",
        help="vLLM dtype: auto, bfloat16, float16, float32 (default: auto)",
    )
    vllm_group.add_argument(
        "--tensor-parallel-size", type=int, default=1,
        help="vLLM tensor parallelism across GPUs (default: 1)",
    )
    vllm_group.add_argument(
        "--enforce-eager", action="store_true",
        help="Disable CUDA graph capture for vLLM (more stable with TP, slightly slower)",
    )
    vllm_group.add_argument(
        "--max-num-seqs", type=int, default=None,
        help="Max sequences per vLLM generate() call. Chunks large batches to avoid OOM.",
    )

    return parser
