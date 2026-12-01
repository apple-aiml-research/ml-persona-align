#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for pipeline/run_experiment.py: config validation, setting ownership, and resume.
"""
import json
from pathlib import Path

import pytest

from persona_align.agents import list_agents
from pipeline import run_experiment as rx

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").rglob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shipped_configs_load_and_name_real_agents(path: Path) -> None:
    config = rx.load_config(path)
    assert set(config.agents) <= set(list_agents())
    assert config.simulated_user.model == "Qwen/Qwen3.5-122B-A10B"


def test_shipped_configs_exist() -> None:
    assert {p.stem for p in CONFIGS} >= {"main", "noise", "finetune"}

_MINIMAL = """
name: t
output_root: out
data: {personas_file: p.json, num_personas: 2, tasks: [data/blog_tasks.json]}
models: [{name: org/Model-7B}]
agents: [ZeroShotAgent]
seeds: [1]
num_tasks: 3
num_eval_tasks: 3
max_turns: 5
"""


def _write_config(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "c.yaml"
    path.write_text(_MINIMAL + extra)
    return path


def test_build_env_config_is_the_only_source_of_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ILF_REFINEMENT_LOG", "x")          # setting the config does not set: dropped
    monkeypatch.setenv("PROXY_NOISY_HUMAN_ENABLED", "0")   # setting the config sets: config wins
    config = rx.load_config(_write_config(tmp_path, "env: {PROXY_NOISY_HUMAN_ENABLED: 1}\n"))

    result = rx.build_env(config, overrides={"ILF_REFINEMENT_LOG": "log.jsonl"})

    assert result.env["PROXY_NOISY_HUMAN_ENABLED"] == "1"
    assert result.env["ILF_REFINEMENT_LOG"] == "log.jsonl"
    assert result.settings == {"PROXY_NOISY_HUMAN_ENABLED": "1", "ILF_REFINEMENT_LOG": "log.jsonl"}

def test_load_config_rejects_non_setting_env(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not simulated-user/ILF settings"):
        rx.load_config(_write_config(tmp_path, "env: {VLLM_USE_V1: 0}\n"))


def test_load_config_rejects_unknown_key(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid config"):
        rx.load_config(_write_config(tmp_path, "max_turn: 5\n"))


def test_to_flags_renders_booleans_and_values() -> None:
    flags = rx.to_flags({"enforce-eager": True, "verbose": False, "max-model-len": 16000})
    assert flags == ["--enforce-eager", "--max-model-len", "16000"]


@pytest.mark.parametrize(
    ("tasks_file", "expected"),
    [
        ("data/blog_tasks.json", "blog"),
        ("data/about_me_tasks.json", "about_me"),
        ("data/product_review_tasks.json", "product_review"),
    ],
)
def test_task_type_from_file(tasks_file: str, expected: str) -> None:
    assert rx.task_type_from_file(tasks_file) == expected


def test_completed_agents_ignores_failed_entries(tmp_path: Path) -> None:
    (tmp_path / "baselines_summary.json").write_text(json.dumps({"results": [
        {"agent": "ZeroShotAgent"},
        {"agent": "DPOPersonalizationAgent", "error": "no HF model"},
    ]}))
    assert rx.completed_agents(tmp_path) == {"ZeroShotAgent"}
    assert rx.completed_agents(tmp_path / "missing") == set()


@pytest.mark.parametrize(
    ("items", "message"),
    [(["PROXY_NOISY_HUMAN_ENABLED"], "NAME=VALUE"), (["HF_TOKEN=x"], "settings")],
)
def test_parse_env_overrides_rejects_bad_items(items: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        rx.parse_env_overrides(items)


def test_parse_env_overrides_keeps_equals_in_value() -> None:
    assert rx.parse_env_overrides(["ILF_REFINEMENT_LOG=a=b"]) == {"ILF_REFINEMENT_LOG": "a=b"}


@pytest.mark.parametrize(
    ("offset", "tag", "suffix"),
    [(None, None, ""), (50, None, "/personas_50"), (50, "lr1e-4", "/personas_50/lr1e-4")],
)
def test_run_dir_layout(tmp_path: Path, offset: int | None, tag: str | None, suffix: str) -> None:
    config = rx.load_config(_write_config(tmp_path))
    outdir = rx.run_dir(config, config.models[0], config.data.tasks[0], 1, offset, tag)
    assert outdir.as_posix() == f"out/Model-7B/blog/seed_1/train_3{suffix}"


def test_check_resume_refuses_a_different_config(tmp_path: Path) -> None:
    previous = {"config": {"a": 1}, "env": {"PROXY_NOISY_HUMAN_ENABLED": "0"}}
    (tmp_path / rx.RECORD_NAME).write_text(json.dumps(previous))
    rx.check_resume(tmp_path, {"a": 1}, {"PROXY_NOISY_HUMAN_ENABLED": "0"})  # same launch: resumes
    with pytest.raises(SystemExit, match="--tag"):
        rx.check_resume(tmp_path, {"a": 1}, {"PROXY_NOISY_HUMAN_ENABLED": "1"})


@pytest.mark.parametrize("hf_model", [True, False])
def test_build_command_adds_hf_model_only_when_requested(tmp_path: Path, hf_model: bool) -> None:
    config = rx.load_config(_write_config(tmp_path, f"hf_model: {str(hf_model).lower()}\n"))
    cmd = rx.build_command(config, config.models[0], config.data.tasks[0], 1, tmp_path, None)
    if hf_model:
        assert cmd[cmd.index("--hf-model") + 1] == "org/Model-7B"
    else:
        assert "--hf-model" not in cmd


def test_build_command_model_run_args_override_global(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(_MINIMAL.replace(
        "models: [{name: org/Model-7B}]",
        "models: [{name: org/Model-7B, run_args: {max-model-len: 16000}}]",
    ) + "run_args: {max-model-len: 8000, enforce-eager: true}\n")
    config = rx.load_config(path)
    cmd = rx.build_command(config, config.models[0], config.data.tasks[0], 1, tmp_path, 50)
    assert cmd[cmd.index("--max-model-len") + 1] == "16000"
    assert "--enforce-eager" in cmd
    assert cmd[cmd.index("--persona-offset") + 1] == "50"


def _completed_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A config plus an output cell whose every agent finished, recorded with no env settings."""
    for name in list(__import__("os").environ):
        if rx.SETTING_PATTERN.match(name):
            monkeypatch.delenv(name)
    path = tmp_path / "c.yaml"
    path.write_text(_MINIMAL.replace("output_root: out", f"output_root: {tmp_path / 'out'}"))
    config = rx.load_config(path)
    outdir = rx.run_dir(config, config.models[0], config.data.tasks[0], 1, None, None)
    outdir.mkdir(parents=True)
    (outdir / "baselines_summary.json").write_text(json.dumps({"results": [{"agent": "ZeroShotAgent"}]}))
    (outdir / rx.RECORD_NAME).write_text(json.dumps(
        {"config": rx.dataclasses.asdict(config), "env": {}}))
    return path, outdir


def test_completed_cell_is_skipped_only_under_the_same_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path, _ = _completed_cell(tmp_path, monkeypatch)

    assert rx.main([str(config_path)]) == 0
    assert "SKIP" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="--tag"):
        rx.main([str(config_path), "--env", "PROXY_NOISY_HUMAN_ENABLED=1"])
    with pytest.raises(SystemExit, match="--tag"):
        rx.main([str(config_path), "--dry-run", "--env", "PROXY_NOISY_HUMAN_ENABLED=1"])


def test_write_record_on_resume_keeps_the_original_launch(tmp_path: Path) -> None:
    first = {"config": {"a": 1}, "env": {}, "command": ["x"],
             "git_commit": "aaa", "launched_at": "2026-01-01T00:00:00"}
    rx.write_record(tmp_path, first)
    rx.write_record(tmp_path, {**first, "git_commit": "bbb", "launched_at": "2026-01-02T00:00:00"})
    rx.write_record(tmp_path, {**first, "git_commit": "ccc", "launched_at": "2026-01-03T00:00:00"})

    record = json.loads((tmp_path / rx.RECORD_NAME).read_text())
    assert (record["git_commit"], record["launched_at"]) == ("aaa", "2026-01-01T00:00:00")
    assert record["resumed"] == [
        {"git_commit": "bbb", "launched_at": "2026-01-02T00:00:00"},
        {"git_commit": "ccc", "launched_at": "2026-01-03T00:00:00"},
    ]
