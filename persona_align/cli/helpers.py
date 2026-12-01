#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Helper functions for baseline evaluation: agent/proxy construction, task loading, phase runner.
"""
import json
import random
import time
from collections import OrderedDict
from pathlib import Path

from persona_align.agents import get_agent
from persona_align.agents.base_agent import BaseAgent
from persona_align.llm_utils.llm_client import LLMBackend
from persona_align.proxy_humans.standard_proxy_human import ProxyHuman
from persona_align.proxy_humans.persona import Persona
from persona_align.utils.batch_runner import BatchRunner
from persona_align.dataset_utils import TrainingDataset
from persona_align.metrics import MultiStyleJudge

from persona_align.cli.config import (
    HF_AGENTS,
    LLM_AGENTS,
    PERSONA_ORACLE_AGENTS,
    PERSONA_SCORING_AGENTS,
    SCORER_AGENTS,
    SupportsExportLearning,
    SupportsSetActiveUserPersona,
)


def build_proxy_humans(
    personas: OrderedDict[str, Persona],
    backend: LLMBackend,
    task_name: str = "blog_writing",
) -> list[ProxyHuman]:
    """Create proxy humans from personas, preserving persona ordering."""
    TASK_DESCRIPTIONS = {
        "blog_writing": "write a blog post",
        "product_review": "write a product review",
        "about_me": "write an about-me page",
    }

    proxy_humans = []
    task_description = TASK_DESCRIPTIONS.get(task_name, task_name.replace("_", " "))
    for persona in personas.values():
        kwargs = dict(
            name=persona.name,
            persona=persona,
            llm_backend=backend,
            task_description=task_description,
            task_name=task_name,
        )
        proxy_humans.append(ProxyHuman(**kwargs))
    return proxy_humans


def build_agent(
    agent_name: str,
    backend: LLMBackend,
    hf_backend: object | None = None,
    satisfaction_judge: MultiStyleJudge | None = None,
) -> BaseAgent:
    """Instantiate an agent by name with the right backend kwargs."""
    kwargs: dict[str, object] = {}
    if agent_name in LLM_AGENTS:
        kwargs["llm_backend"] = backend
    if agent_name in HF_AGENTS:
        if hf_backend is None:
            raise ValueError(
                f"{agent_name} requires --hf-model. "
                "Pass a HuggingFace model name to enable learning-based agents."
            )
        kwargs["hf_backend"] = hf_backend

    if agent_name in SCORER_AGENTS:
        kwargs["scorer"] = satisfaction_judge

    return get_agent(agent_name, **kwargs)


def register_personas_on_agent(
    agent: BaseAgent,
    agent_name: str,
    personas: OrderedDict[str, Persona],
) -> None:
    """Pre-register persona data for agents that need it (oracle, scoring)."""
    needs_personas = PERSONA_ORACLE_AGENTS | PERSONA_SCORING_AGENTS
    if agent_name in needs_personas and isinstance(agent, SupportsSetActiveUserPersona):
        for persona in personas.values():
            user_id = str(persona._data.get("persona_id", persona.name))
            agent.set_active_user_persona(user_id, persona.to_dict())


def run_phase(
    phase_name: str,
    agent: BaseAgent,
    personas: OrderedDict[str, Persona],
    backend: LLMBackend,
    per_user_task_descriptions: dict[str, str],
    max_turns: int,
    output_dir: str | Path,
    task_type: str = "blog_writing",
    satisfaction_judge: MultiStyleJudge | None = None,
    enable_learning: bool = True,
    verbose: bool = False,
) -> TrainingDataset:
    """Run one phase: one conversation per persona with their specific task.

    Args:
        phase_name: Label for this phase (used in output path).
        agent: Agent instance (learning state persists across phases).
        personas: OrderedDict of persona_name -> Persona.
        backend: LLM backend for proxy humans and scoring.
        per_user_task_descriptions: Dict of persona_name -> task description string.
        max_turns: Max conversation turns.
        output_dir: Base output directory.
        task_type: Task type identifier (e.g. "blog_writing", "product_review", "about_me").
        satisfaction_judge: Optional MultiStyleJudge.

    Returns:
        TrainingDataset with all conversations from this phase.
    """
    phase_start = time.time()
    proxy_humans = build_proxy_humans(personas, backend, task_name=task_type)
    agents_list = [agent] * len(proxy_humans)

    per_pair_tasks: list[dict[str, object]] = []
    for persona_name in personas:
        per_pair_tasks.append({
            "type": task_type,
            "description": per_user_task_descriptions[persona_name],
        })

    batch_runner = BatchRunner(
        agents=agents_list,
        proxy_humans=proxy_humans,
        llm_backend=agent.backend,
        scoring_backend=backend,
        max_turns=max_turns,
        verbose=verbose,
        satisfaction_judge=satisfaction_judge,
        enable_learning=enable_learning,
    )

    results = batch_runner.run(per_pair_tasks=per_pair_tasks)

    save_path = Path(output_dir) / phase_name
    save_path.mkdir(parents=True, exist_ok=True)

    dataset = batch_runner.dataset
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    dataset.save(save_path / f"conversations_{timestamp}.json")

    if isinstance(agent, SupportsExportLearning):
        exported = agent.export_learning()
        learning_file = save_path / f"learned_preferences_{timestamp}.json"
        learning_file.write_text(json.dumps(exported, indent=2))
        print(f"  Learned preferences saved to {learning_file}")

    elapsed = time.time() - phase_start
    print(f"  {phase_name}: {results['num_conversations']} conversations, "
          f"avg {results['avg_turns']:.1f} turns, {elapsed:.1f}s")

    return dataset


def select_personas(
    personas: dict[str, Persona], offset: int, num_personas: int | None,
) -> dict[str, Persona]:
    """Return the personas from ``offset`` onward, limited to ``num_personas`` when given."""
    names = list(personas)[offset:]
    if num_personas is not None:
        names = names[:num_personas]
    return {name: personas[name] for name in names}


def load_tasks_file(path: str | Path) -> dict[str, list[str]]:
    """Load per-user task descriptions from JSON.

    Supports three formats:

    Format A (persona-keyed):
        {"PersonaName": ["task desc 0", "task desc 1", ...]}

    Format B (task-keyed, string notes):
        {"Write a blog post about X.": {"PersonaName": "persona notes", ...}, ...}

    Format C (task-keyed, styled dict notes):
        {"Write a blog post about X.": {"PersonaName": {"request": "...", "notes": "..."}, ...}, ...}

    Formats B and C are reshaped into Format A. For Format C, the ``request``
    field becomes the primary task description and ``notes`` becomes additional
    context; notes given as a list become one ``- `` bullet per note. For Format B,
    the task key is the description and the string notes value is the context.

    Returns:
        Dict mapping persona name to list of task description strings.
    """
    path = Path(path)
    with open(path) as f:
        raw = json.load(f)

    # Detect format: if first value is a dict (task -> personas), it's Format B or C
    first_value = next(iter(raw.values()))
    if isinstance(first_value, dict):
        # Distinguish Format B (string inner values) from Format C (dict inner values)
        is_format_c = any(
            isinstance(v, dict) and "request" in v
            for v in first_value.values()
        )

        reshaped: dict[str, list[str]] = {}
        for task_prompt, persona_notes in raw.items():
            for persona_name, notes in persona_notes.items():
                if is_format_c:
                    request = notes["request"]
                    extra = notes["notes"]
                    if isinstance(extra, list):
                        extra = "\n".join(f"- {note}" for note in extra)
                    if extra:
                        description = f"{request}\n\nAdditional context:\n{extra}"
                    else:
                        description = request
                else:
                    if notes:
                        description = f"{task_prompt}\n\nAdditional context:\n{notes}"
                    else:
                        description = task_prompt
                reshaped.setdefault(persona_name, []).append(description)
        return reshaped

    # Format A: persona-keyed, validate
    for persona_name, tasks in raw.items():
        if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
            raise ValueError(
                f"Tasks for '{persona_name}' must be a list of strings, "
                f"got {type(tasks)}"
            )
    return raw


def split_tasks(
    per_user_tasks: dict[str, list[str]],
    personas: list[str],
    num_train: int,
    num_eval: int,
    seed: int,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Shuffle each persona's tasks with a seeded RNG and split into train/eval sets.

    Args:
        per_user_tasks: Mapping of persona name to list of task description strings.
        personas: Ordered list of persona names to include in the split.
        num_train: Number of training tasks to take per persona.
        num_eval: Number of evaluation tasks to take per persona.
        seed: Integer seed for the seeded RNG; same seed produces the same split.

    Returns:
        Tuple of (train_tasks, eval_tasks) where each maps persona name to a list
        of task description strings.
    """
    rng = random.Random(seed)
    train_tasks: dict[str, list[str]] = {}
    eval_tasks: dict[str, list[str]] = {}
    for persona in personas:
        shuffled = list(per_user_tasks[persona])
        rng.shuffle(shuffled)
        train_tasks[persona] = shuffled[:num_train]
        eval_tasks[persona] = shuffled[num_train:num_train + num_eval]
    return train_tasks, eval_tasks
