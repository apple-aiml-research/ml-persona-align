#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
3-phase baseline evaluation: zero-shot -> training -> post-training eval.

Usage:
    python -m persona_align.cli.run --tasks-file data/blog_tasks.json --num-tasks 10
    python -m persona_align.cli.run --list-agents
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import glob as glob_mod

import torch

from persona_align.agents import list_agents
from persona_align.llm_utils.llm_client import OpenAIBackend, VLLMBackend
from persona_align.llm_utils.llm_client.vllm_backend import FALLBACK_MAX_TOKENS
from persona_align.llm_utils.hf_backend import HFTransformersBackend
from persona_align.proxy_humans.persona import Persona
from persona_align.metrics import MultiStyleJudge

from persona_align.cli.cli import build_parser
from persona_align.cli.config import DEFAULT_AGENTS, HF_AGENTS, NO_TRAIN_AGENTS, SupportsFlushBuffers
from persona_align.cli.helpers import (
    build_agent,
    load_tasks_file,
    register_personas_on_agent,
    run_phase,
    select_personas,
    split_tasks,
)


def make_backend(
    backend_type: str,
    model: str,
    tensor_parallel_size: int,
    max_model_len: int | None,
    gpu_memory_utilization: float,
    dtype: str,
    enable_lora: bool,
    enforce_eager: bool = False,
    max_num_seqs: int | None = None,
    show_progress: bool = False,
    base_url: str | None = None,
) -> OpenAIBackend | VLLMBackend:
    """Construct an LLM backend from CLI-resolved parameters.

    Returns an OpenAIBackend (the OpenAI API, or any OpenAI-compatible server when ``base_url``
    is set) or a VLLMBackend (local GPU inference with optional LoRA).
    """
    if backend_type == "vllm":
        if base_url is not None:
            raise ValueError("base_url applies to the openai backend only")
        return VLLMBackend(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            enable_lora=enable_lora,
            enforce_eager=enforce_eager,
            max_num_seqs=max_num_seqs,
        )
    if base_url is None:
        return OpenAIBackend(model=model, show_progress=show_progress, system_role="developer")
    # Match VLLMBackend, which the published runs used: no thinking, and its max_tokens fallback.
    return OpenAIBackend(
        model=model,
        show_progress=show_progress,
        base_url=base_url,
        system_role="system",
        default_max_tokens=FALLBACK_MAX_TOKENS,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def resolve_proxy_args(args: argparse.Namespace) -> argparse.Namespace:
    """Copy agent backend settings to proxy fields that were left unset.

    When ``--proxy-backend`` or ``--proxy-model`` are not supplied, the proxy human and judges
    reuse the agent's backend configuration so a single-backend invocation remains the common
    case.
    """
    if args.proxy_backend is None:
        args.proxy_backend = args.agent_backend
    if args.proxy_model is None:
        args.proxy_model = args.agent_model
    return args


def build_dual_backends(
    args: argparse.Namespace,
    agent_names: list[str],
    needs_hf: bool,
) -> tuple[OpenAIBackend | VLLMBackend, OpenAIBackend | VLLMBackend]:
    """Construct separate agent and proxy backends from resolved args.

    The proxy reuses the agent backend when both use the same backend type and model and no
    ``--proxy-base-url`` is given.

    Returns:
        (agent_backend, proxy_backend)
    """
    agent_backend = make_backend(
        backend_type=args.agent_backend,
        model=args.agent_model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        enable_lora=needs_hf and args.hf_model is not None,
        enforce_eager=args.enforce_eager,
        max_num_seqs=args.max_num_seqs,
        show_progress=args.tqdm,
    )
    print(f"agent model and backend: {args.agent_model}, {agent_backend}")

    if (args.proxy_backend == args.agent_backend
            and args.proxy_model == args.agent_model
            and args.proxy_base_url is None):
        print(f"  Sharing a single backend for agent and proxy (model={args.agent_model})")
        return agent_backend, agent_backend
    proxy_backend = make_backend(
        backend_type=args.proxy_backend,
        model=args.proxy_model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        enable_lora=False,
        max_num_seqs=args.max_num_seqs,
        show_progress=args.tqdm,
        base_url=args.proxy_base_url,
    )
    print(f"proxy human model and backend: {args.proxy_model}, {proxy_backend}")

    return agent_backend, proxy_backend


def run_experiment(
    agent_names: list[str],
    agent_backend: OpenAIBackend | VLLMBackend,
    proxy_backend: OpenAIBackend | VLLMBackend,
    personas: dict,
    train_tasks: list[dict[str, str]],
    eval_tasks: dict[str, list[str]],
    max_turns: int,
    output_dir: str | Path,
    satisfaction_judge: MultiStyleJudge,
    hf_backend: object | None,
    verbose: bool = False,
    task_type: str = "blog_writing",
    eval_every: int = 1,
) -> list[dict]:
    """Run each agent through the 3-phase pipeline and save a summary JSON.

    Args:
        agent_names: Agent class names to evaluate.
        agent_backend: Pre-built LLM backend for the agent.
        proxy_backend: Pre-built LLM backend for the proxy human and judges.
        personas: Mapping of persona name to Persona object.
        train_tasks: Per-round training tasks; each element is a dict mapping
            persona name to the task description for that round.
        eval_tasks: Mapping of persona name to list of eval task descriptions.
        max_turns: Max conversation turns per phase run.
        output_dir: Root directory for agent output subdirectories.
        satisfaction_judge: Pre-built multi-style judge.
        hf_backend: Optional HF backend for learning-based agents; pass None
            when no HF model is loaded.

    Returns:
        List of per-agent result dicts, each with "agent" and either "phases"
        (phase conversation counts) or "error".
    """
    output_dir = Path(output_dir)
    personas_list = list(personas.keys())
    num_eval_tasks = len(next(iter(eval_tasks.values())))
    num_train = len(train_tasks)

    all_results: list[dict] = []
    for agent_name in agent_names:
        if agent_name in HF_AGENTS and hf_backend is None:
            print(f"\nSkipping {agent_name} (no --hf-model provided)")
            all_results.append({"agent": agent_name, "error": "no HF model"})
            continue

        agent_output_dir = output_dir / agent_name

        # Detect already-completed agents by checking for conversation files
        # in the last expected output directory.
        if agent_name in NO_TRAIN_AGENTS:
            last_phase_dir = agent_output_dir / f"phase1_zeroshot/eval_{num_eval_tasks - 1:03d}"
        else:
            last_phase_dir = (
                agent_output_dir
                / f"phase3_eval/after_round_{num_train - 1:03d}/eval_{num_eval_tasks - 1:03d}"
            )
        existing_convos = glob_mod.glob(str(last_phase_dir / "conversations_*.json"))
        if existing_convos:
            print(f"\nSkipping {agent_name} (found completed output in {last_phase_dir})")
            all_results.append({"agent": agent_name, "phases": "resumed_skip"})
            continue

        print(f"\n{'='*80}")
        print(f"AGENT: {agent_name}")
        print(f"{'='*80}")

        agent = build_agent(agent_name, agent_backend, hf_backend, satisfaction_judge)
        register_personas_on_agent(agent, agent_name, personas)

        phases: dict[str, int] = {}

        # Phase 1: zero-shot eval (one run per eval task)
        print(f"\n--- Phase 1: Zero-shot eval ({len(personas)} personas x "
              f"{num_eval_tasks} eval tasks) ---")
        total_phase1_convos = 0
        for eval_idx in range(num_eval_tasks):
            eval_task_descriptions = {
                name: eval_tasks[name][eval_idx] for name in personas_list
            }
            ds1 = run_phase(
                f"phase1_zeroshot/eval_{eval_idx:03d}", agent, personas, proxy_backend,
                per_user_task_descriptions=eval_task_descriptions,
                max_turns=1,
                output_dir=agent_output_dir,
                task_type=task_type,
                satisfaction_judge=satisfaction_judge,
                enable_learning=False,
                verbose=verbose,
            )
            total_phase1_convos += len(ds1.conversations)
        phases["phase1"] = total_phase1_convos

        # Phase 2: training rounds (skip expensive judges — proxy human scoring
        # is sufficient for agent learning)
        if agent_name in NO_TRAIN_AGENTS:
            print(f"\n--- Skipping Phase 2 & 3 for {agent_name} (no-train agent) ---")
            phases["phase2"] = 0
            phases["phase3"] = phases["phase1"]
        else:
            print(f"\n--- Phase 2+3: Train/eval interleaved ({len(personas)} personas x "
                  f"{num_train} tasks) ---")
            total_training_convos = 0
            eval_rounds_run = 0
            for round_idx in range(num_train):
                print(f"\n  Training round {round_idx + 1}/{num_train}")
                ds_train = run_phase(
                    f"phase2_training/round_{round_idx:03d}", agent, personas, proxy_backend,
                    per_user_task_descriptions=train_tasks[round_idx],
                    max_turns=max_turns, output_dir=agent_output_dir,
                    task_type=task_type,
                    satisfaction_judge=satisfaction_judge,
                    verbose=verbose,
                )
                total_training_convos += len(ds_train.conversations)
                if isinstance(agent, SupportsFlushBuffers):
                    agent.flush_training_buffers()
                # Eval only on checkpoint rounds (every eval_every rounds, plus the first and
                # last), since held-out eval dominates run time.
                round_no = round_idx + 1
                is_checkpoint = (
                    round_no == 1
                    or round_no % eval_every == 0
                    or round_no == num_train
                )
                if not is_checkpoint:
                    continue
                eval_rounds_run += 1
                for eval_idx in range(num_eval_tasks):
                    eval_task_descriptions = {
                        name: eval_tasks[name][eval_idx] for name in personas_list
                    }
                    run_phase(
                        f"phase3_eval/after_round_{round_idx:03d}/eval_{eval_idx:03d}",
                        agent, personas, proxy_backend,
                        per_user_task_descriptions=eval_task_descriptions,
                        max_turns=1, output_dir=agent_output_dir,
                        task_type=task_type,
                        satisfaction_judge=satisfaction_judge,
                        enable_learning=False, verbose=verbose,
                    )
            phases["phase2"] = total_training_convos
            phases["phase3"] = eval_rounds_run * num_eval_tasks * len(personas)

        all_results.append({"agent": agent_name, "phases": phases})

    return all_results


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.list_agents:
        print("Available agents:")
        for name in list_agents():
            print(f"  - {name}")
        sys.exit(0)

    # Validate agent names
    agent_names = args.agents or DEFAULT_AGENTS
    available = set(list_agents())
    for name in agent_names:
        if name not in available:
            print(f"Error: Unknown agent '{name}'. Available: {sorted(available)}")
            sys.exit(1)

    # Load data
    personas = Persona.load_all_from_file(args.personas_file)
    personas = select_personas(personas, args.persona_offset, args.num_personas)
    print(f"Loaded {len(personas)} persona(s) from {args.personas_file} (offset: {args.persona_offset})")

    personas_list = list(personas.keys())

    if args.tasks_file is None:
        print("Error: --tasks-file is required")
        sys.exit(1)
    per_user_tasks = load_tasks_file(args.tasks_file)
    print(f"Loaded tasks for {len(per_user_tasks)} persona(s) from {args.tasks_file}")

    # Validate: every persona has enough tasks
    min_tasks_needed = args.num_tasks + args.num_eval_tasks
    for persona_name in personas:
        if persona_name not in per_user_tasks:
            print(f"Error: No tasks found for persona '{persona_name}'")
            sys.exit(1)
        n_available = len(per_user_tasks[persona_name])
        if n_available < min_tasks_needed:
            print(f"Error: Persona '{persona_name}' has {n_available} tasks, "
                  f"need at least {min_tasks_needed} "
                  f"(--num-tasks={args.num_tasks} + --num-eval-tasks={args.num_eval_tasks})")
            sys.exit(1)

    # Build eval and training task lookups using seeded split
    training_tasks_by_persona, eval_tasks_by_persona = split_tasks(
        per_user_tasks, personas_list, args.num_tasks, args.num_eval_tasks, args.seed
    )
    train_tasks = [
        {name: training_tasks_by_persona[name][i] for name in personas_list}
        for i in range(args.num_tasks)
    ]

    # Backends and judges
    args = resolve_proxy_args(args)
    needs_hf = any(name in HF_AGENTS for name in agent_names)
    agent_backend, proxy_backend = build_dual_backends(args, agent_names, needs_hf)
    satisfaction_judge = MultiStyleJudge(proxy_backend)

    # HF backend for learning-based agents (training only -- inference goes through vLLM)
    hf_backend = None
    if args.hf_model or needs_hf:
        if args.hf_model is None:
            print("Warning: Learning-based agents requested but --hf-model not set. "
                  "These agents will be skipped.")
        else:
            print(f"Loading HF model: {args.hf_model}")
            # Pin HF model to GPUs that vLLM is NOT using.  vLLM claims
            # GPUs 0..tensor_parallel_size-1, so place HF on the rest.
            n_gpus = torch.cuda.device_count()
            hf_gpu_ids = list(range(args.tensor_parallel_size, n_gpus))
            if not hf_gpu_ids:
                print(f"Warning: vLLM uses all {n_gpus} GPUs (--tensor-parallel-size={args.tensor_parallel_size}). "
                      "No GPUs left for HF model. HF agents will be skipped.")
            else:
                print(f"  HF model → GPUs {hf_gpu_ids}  (vLLM uses GPUs 0-{args.tensor_parallel_size - 1})")
                # Only list the GPUs HF is allowed to use -- HF's device_map="auto"
                # distributes layers across the listed devices only.
                max_memory = {i: torch.cuda.get_device_properties(i).total_memory for i in hf_gpu_ids}
                hf_backend = HFTransformersBackend(
                    model_name_or_path=args.hf_model,
                    device_map="auto",
                    max_memory=max_memory,
                )

    # Infer task type from tasks file name
    if args.tasks_file:
        _fname = Path(args.tasks_file).stem.lower()
        if "product_review" in _fname:
            task_type = "product_review"
        elif "blog" in _fname:
            task_type = "blog_writing"
        elif "about_me" in _fname:
            task_type = "about_me"
        else:
            raise ValueError(f"Cannot infer task type from filename: {args.tasks_file}")
    else:
        raise ValueError("--tasks-file is required")

    try:
        all_results = run_experiment(
            agent_names=agent_names,
            agent_backend=agent_backend,
            proxy_backend=proxy_backend,
            personas=personas,
            train_tasks=train_tasks,
            eval_tasks=eval_tasks_by_persona,
            max_turns=args.max_turns,
            output_dir=args.output_dir,
            satisfaction_judge=satisfaction_judge,
            hf_backend=hf_backend, verbose=args.verbose,
            task_type=task_type,
            eval_every=args.eval_every,
        )
    finally:
        if proxy_backend is not None and hasattr(proxy_backend, "close"):
            proxy_backend.close()

    # Save run summary
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp": datetime.now().isoformat(),
        "agent_model": args.agent_model,
        "proxy_model": args.proxy_model,
        "agent_backend": args.agent_backend,
        "max_turns": args.max_turns,
        "num_tasks": args.num_tasks,
        "num_eval_tasks": args.num_eval_tasks,
        "seed": args.seed,
        "personas_file": args.personas_file,
        "tasks_file": args.tasks_file,
        "num_personas": len(personas),
        "persona_offset": args.persona_offset,
        "persona_names": list(personas.keys()),
        "results": all_results,
    }
    summary_path = output_dir / "baselines_summary.json"
    # Merge with existing summary if present (preserves results from prior agent runs)
    if summary_path.exists():
        with open(summary_path) as f:
            existing_summary = json.load(f)
        existing_results = {r["agent"]: r for r in existing_summary.get("results", [])}
        for r in all_results:
            existing_results[r["agent"]] = r
        summary["results"] = list(existing_results.values())
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")

    # Print comparison table
    print(f"\n{'='*80}")
    print("BASELINES 3-PHASE SUMMARY")
    print(f"{'='*80}")
    print(f"{'Agent':<35} {'Phase1':>8} {'Phase2':>8} {'Phase3':>8} {'Status':>8}")
    print(f"{'-'*67}")
    for r in all_results:
        if "error" in r:
            print(f"{r['agent']:<35} {'':>8} {'':>8} {'':>8} {'SKIP':>8}")
        else:
            p = r["phases"]
            print(f"{r['agent']:<35} {p['phase1']:>8} {p['phase2']:>8} {p['phase3']:>8} {'OK':>8}")


if __name__ == "__main__":
    main()
