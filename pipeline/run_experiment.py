#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Run one of the paper's experiments from a config file.

Expands the config's grid (models x task files x seeds), runs ``persona_align.cli.run`` once
per cell, and writes the resolved configuration into each output directory as
``experiment_config.json``.

A few settings reach the run as environment variables (``PROXY_*`` for the simulated user,
``ILF_*`` for the ILF agent). The config's ``env`` block is the only source of those values: settings the config sets are exported for the run, and settings it does not set
are removed from the run's environment even if the calling shell exports them. A run is therefore
fully described by its config, and the record in the output directory says what it was.

Usage:
    python -m pipeline.run_experiment configs/main.yaml
    python -m pipeline.run_experiment configs/finetune.yaml --dry-run
    python -m pipeline.run_experiment configs/main.yaml --persona-offset 50 --tag noisy \\
        --env PROXY_NOISY_HUMAN_ENABLED=1
"""
import argparse
import dataclasses
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from pipeline import provenance

REPO_ROOT = Path(__file__).resolve().parents[1]

# Environment variables that change what a run computes. Anything matching these is owned by the
# config; infrastructure variables (HF_TOKEN, CUDA_*) pass through untouched.
SETTING_PATTERN = re.compile(r"^(PROXY_[A-Z_]+|ILF_[A-Z_]+)$")

RECORD_NAME = "experiment_config.json"

FlagValue = str | int | float | bool


@dataclass
class ModelSpec:
    name: str
    run_args: dict[str, FlagValue] = field(default_factory=dict)


@dataclass
class DataSpec:
    personas_file: str
    num_personas: int
    tasks: list[str]


@dataclass
class SimulatedUserSpec:
    backend: str | None = None
    model: str | None = None
    base_url: str | None = None


@dataclass
class ExperimentConfig:
    name: str
    output_root: str
    data: DataSpec
    models: list[ModelSpec]
    agents: list[str]
    seeds: list[int]
    num_tasks: int
    num_eval_tasks: int
    max_turns: int
    hf_model: bool = False
    simulated_user: SimulatedUserSpec = field(default_factory=SimulatedUserSpec)
    run_args: dict[str, FlagValue] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class RunEnvironment:
    env: dict[str, str]
    settings: dict[str, str]


def task_type_from_file(tasks_file: str) -> str:
    """``data/blog_tasks.json`` -> ``blog``, matching the output tree layout."""
    return re.sub(r"_tasks$", "", Path(tasks_file).stem)


def load_config(path: Path) -> ExperimentConfig:
    """Load an experiment config, rejecting unknown keys and non-setting env entries."""
    with path.open() as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    try:
        config = ExperimentConfig(
            **{
                **raw,
                "data": DataSpec(**raw["data"]),
                "models": [ModelSpec(**m) for m in raw["models"]],
                "simulated_user": SimulatedUserSpec(**raw.get("simulated_user", {})),
                "env": {k: str(v) for k, v in raw.get("env", {}).items()},
            }
        )
    except (KeyError, TypeError) as e:
        raise ValueError(f"{path}: invalid config: {e}") from e
    bad = [k for k in config.env if not SETTING_PATTERN.match(k)]
    if bad:
        raise ValueError(f"{path}: env keys are not simulated-user/ILF settings: {bad}")
    return config


def parse_env_overrides(items: list[str]) -> dict[str, str]:
    """``["PROXY_NOISY_HUMAN_ENABLED=1"]`` -> ``{"PROXY_NOISY_HUMAN_ENABLED": "1"}``.

    Rejects malformed items and names that are not settings.
    """
    malformed = [kv for kv in items if "=" not in kv]
    if malformed:
        raise ValueError(f"--env expects NAME=VALUE, got {malformed}")
    overrides = dict(kv.split("=", 1) for kv in items)
    bad = [k for k in overrides if not SETTING_PATTERN.match(k)]
    if bad:
        raise ValueError(f"--env keys must be simulated-user/ILF settings: {bad}")
    return overrides


def build_env(config: ExperimentConfig, overrides: dict[str, str]) -> RunEnvironment:
    """Child environment with the config (plus --env overrides) as the only source of settings."""
    settings = {**config.env, **overrides}
    env = {k: v for k, v in os.environ.items() if not SETTING_PATTERN.match(k)}
    leaked = sorted(k for k in os.environ if SETTING_PATTERN.match(k) and k not in settings)
    if leaked:
        print(f"WARNING: ignoring settings exported by the shell but absent from the config: {leaked}")
    env.update(settings)
    return RunEnvironment(env=env, settings=settings)


def to_flags(args: dict[str, FlagValue]) -> list[str]:
    """``{"max-model-len": 16000, "enforce-eager": true}`` -> ``--max-model-len 16000 --enforce-eager``."""
    flags: list[str] = []
    for key, value in args.items():
        if value is False:
            continue
        flags.append(f"--{key}")
        if value is not True:
            flags.append(str(value))
    return flags


def completed_agents(outdir: Path) -> set[str]:
    """Agents that finished successfully in a run directory, per its summary.

    cli.run also records agents it could not run (e.g. ``{"agent": ..., "error": "no HF model"}``);
    those are not complete, so a fixed config reruns them instead of skipping the cell.
    """
    summary = outdir / "baselines_summary.json"
    if not summary.exists():
        return set()
    with summary.open() as fh:
        data = json.load(fh)
    return {r["agent"] for r in data.get("results", []) if "error" not in r}


def check_resume(outdir: Path, config: dict[str, object], env: dict[str, str]) -> None:
    """Refuse to reuse a run directory recorded under a different configuration.

    A cell keeps its completed agents' results, so resuming it with other settings would leave
    one directory holding results from two configurations under a single record, and skipping it
    would report the old configuration's results as this one's.
    """
    record = outdir / RECORD_NAME
    if not record.exists():
        return
    previous = json.loads(record.read_text())
    if previous.get("config") != config or previous.get("env") != env:
        raise SystemExit(
            f"{outdir} holds a run launched with a different config or env "
            f"(see {record}). Pass --tag to write this variant elsewhere."
        )


def write_record(outdir: Path, record: dict[str, object]) -> None:
    """Write the launch record, or on resume add this launch to the existing one.

    A resume keeps the original ``git_commit`` and ``launched_at``, since the results already in
    the directory came from that launch, and appends this launch to ``resumed``.
    """
    path = outdir / RECORD_NAME
    if path.exists():
        previous = json.loads(path.read_text())
        previous.setdefault("resumed", []).append(
            {"git_commit": record["git_commit"], "launched_at": record["launched_at"]})
        record = previous
    path.write_text(json.dumps(record, indent=2))


def run_dir(config: ExperimentConfig, model: ModelSpec, tasks_file: str, seed: int,
            persona_offset: int | None, tag: str | None) -> Path:
    """``<output_root>/<model>/<task>/seed_<s>/train_<n>[/personas_<offset>][/<tag>]``."""
    outdir = (Path(config.output_root) / model.name.rstrip("/").split("/")[-1]
              / task_type_from_file(tasks_file) / f"seed_{seed}" / f"train_{config.num_tasks}")
    if persona_offset is not None:
        outdir /= f"personas_{persona_offset}"
    if tag:
        outdir /= tag
    return outdir


def build_command(config: ExperimentConfig, model: ModelSpec, tasks_file: str, seed: int,
                  outdir: Path, persona_offset: int | None) -> list[str]:
    """The ``persona_align.cli.run`` invocation for one grid cell."""
    cmd = [
        sys.executable, "-m", "persona_align.cli.run",
        "--agent-model", model.name,
        "--tasks-file", tasks_file,
        "--personas-file", config.data.personas_file,
        "--num-personas", str(config.data.num_personas),
        "--seed", str(seed),
        "--num-tasks", str(config.num_tasks),
        "--num-eval-tasks", str(config.num_eval_tasks),
        "--max-turns", str(config.max_turns),
        "--agents", *config.agents,
        "--output-dir", str(outdir),
    ]
    if config.hf_model:
        cmd += ["--hf-model", model.name]
    if config.simulated_user.backend:
        cmd += ["--proxy-backend", config.simulated_user.backend]
    if config.simulated_user.model:
        cmd += ["--proxy-model", config.simulated_user.model]
    if config.simulated_user.base_url:
        cmd += ["--proxy-base-url", config.simulated_user.base_url]
    if persona_offset is not None:
        cmd += ["--persona-offset", str(persona_offset)]
    return cmd + to_flags({**config.run_args, **model.run_args})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="Experiment config, e.g. configs/main.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them")
    parser.add_argument("--persona-offset", type=int, default=None,
                        help="Run personas [offset, offset + num_personas); writes to personas_<offset>/")
    parser.add_argument("--tag", default=None,
                        help="Extra output subdirectory, so a variant does not reuse another's results")
    parser.add_argument("--env", action="append", default=[], metavar="NAME=VALUE",
                        help="Override one config env setting for this launch (recorded with the run)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    try:
        overrides = parse_env_overrides(args.env)
    except ValueError as e:
        parser.error(str(e))
    run_env = build_env(config, overrides)

    cells = [(m, t, s) for m in config.models for t in config.data.tasks for s in config.seeds]
    print(f"{config.name}: {len(cells)} runs, agents={config.agents}")
    for k, v in sorted(run_env.settings.items()):
        print(f"  {k}={v}")

    for i, (model, tasks_file, seed) in enumerate(cells, 1):
        outdir = run_dir(config, model, tasks_file, seed, args.persona_offset, args.tag)
        label = f"[{i}/{len(cells)}] {model.name} {task_type_from_file(tasks_file)} seed={seed}"
        env = dict(run_env.env)
        if "ILFAgent" in config.agents:
            # ILF's training targets are generated refinements; keep them with the run's artifacts.
            env.setdefault("ILF_REFINEMENT_LOG", str(outdir / "ilf_refinements.jsonl"))
        settings = {k: env[k] for k in sorted(env) if SETTING_PATTERN.match(k)}
        config_dict = dataclasses.asdict(config)
        check_resume(outdir, config_dict, settings)
        if set(config.agents) <= completed_agents(outdir):
            print(f"{label}: SKIP, every agent already completed in {outdir}")
            continue

        cmd = build_command(config, model, tasks_file, seed, outdir, args.persona_offset)
        print(f"{label}\n  {shlex.join(cmd)}")
        if args.dry_run:
            continue

        outdir.mkdir(parents=True, exist_ok=True)
        record = {
            "experiment": config.name,
            "config_file": str(args.config),
            "config": config_dict,
            "env": settings,
            "command": cmd,
            "git_commit": provenance.git_commit(),
            "launched_at": datetime.now().isoformat(),
        }
        write_record(outdir, record)
        subprocess.run(cmd, env=env, cwd=REPO_ROOT, check=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
