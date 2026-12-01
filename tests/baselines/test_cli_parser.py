#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for the CLI argument parser in persona_align/cli/run.py.

Verifies that role-prefixed flags (--agent-*, --proxy-*) are parsed correctly,
that proxy args default to None when omitted, and that argument groups are
defined for agent, proxy, and vLLM arguments.
"""
import argparse

import pytest

from persona_align.cli import run as run_baselines


def _make_parser() -> argparse.ArgumentParser:
    """Return a fresh parser by calling the CLI builder."""
    return run_baselines.build_parser()


class TestAgentArgs:
    """Tests for --agent-* argument group."""

    def test_agent_backend_default_is_openai(self) -> None:
        parser = _make_parser()
        args = parser.parse_args(["--tasks-file", "tasks.json"])
        assert args.agent_backend == "openai"

    def test_agent_model_default(self) -> None:
        parser = _make_parser()
        args = parser.parse_args(["--tasks-file", "tasks.json"])
        assert args.agent_model == "gpt-4o-mini"

    def test_agent_backend_accepts_vllm(self) -> None:
        parser = _make_parser()
        args = parser.parse_args([
            "--tasks-file", "tasks.json",
            "--agent-backend", "vllm",
        ])
        assert args.agent_backend == "vllm"

    def test_agent_model_can_be_set(self) -> None:
        parser = _make_parser()
        args = parser.parse_args([
            "--tasks-file", "tasks.json",
            "--agent-model", "claude-3-5-sonnet-20241022",
        ])
        assert args.agent_model == "claude-3-5-sonnet-20241022"

    def test_agent_backend_rejects_invalid_choice(self) -> None:
        parser = _make_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([
                "--tasks-file", "tasks.json",
                "--agent-backend", "invalid_backend",
            ])


class TestProxyArgs:
    """Tests for --proxy-* argument group; defaults to None for fallback resolution."""

    def test_proxy_backend_defaults_to_none(self) -> None:
        parser = _make_parser()
        args = parser.parse_args(["--tasks-file", "tasks.json"])
        assert args.proxy_backend is None

    def test_proxy_model_defaults_to_none(self) -> None:
        parser = _make_parser()
        args = parser.parse_args(["--tasks-file", "tasks.json"])
        assert args.proxy_model is None

    def test_proxy_base_url_defaults_to_none(self) -> None:
        parser = _make_parser()
        args = parser.parse_args(["--tasks-file", "tasks.json"])
        assert args.proxy_base_url is None

    def test_proxy_backend_can_be_set(self) -> None:
        parser = _make_parser()
        args = parser.parse_args([
            "--tasks-file", "tasks.json",
            "--proxy-backend", "vllm",
        ])
        assert args.proxy_backend == "vllm"

    def test_proxy_model_can_be_set(self) -> None:
        parser = _make_parser()
        args = parser.parse_args([
            "--tasks-file", "tasks.json",
            "--proxy-model", "gpt-4o",
        ])
        assert args.proxy_model == "gpt-4o"

    def test_proxy_base_url_can_be_set(self) -> None:
        parser = _make_parser()
        args = parser.parse_args([
            "--tasks-file", "tasks.json",
            "--proxy-base-url", "http://localhost:8001/v1",
        ])
        assert args.proxy_base_url == "http://localhost:8001/v1"

    def test_proxy_backend_rejects_invalid_choice(self) -> None:
        parser = _make_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([
                "--tasks-file", "tasks.json",
                "--proxy-backend", "invalid_backend",
            ])


class TestOldArgsRemoved:
    """Tests that removed flags --backend and --model are no longer accepted."""

    def test_old_backend_flag_is_rejected(self) -> None:
        parser = _make_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([
                "--tasks-file", "tasks.json",
                "--backend", "openai",
            ])

    def test_old_model_flag_is_rejected(self) -> None:
        parser = _make_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([
                "--tasks-file", "tasks.json",
                "--model", "gpt-4o",
            ])


class TestSeedAndNumEvalTasks:
    """Tests for --seed and --num-eval-tasks arguments."""

    def test_parser_seed_default(self) -> None:
        parser = _make_parser()
        args = parser.parse_args(["--tasks-file", "tasks.json"])
        assert args.seed == 42

    def test_parser_num_eval_tasks_default(self) -> None:
        parser = _make_parser()
        args = parser.parse_args(["--tasks-file", "tasks.json"])
        assert args.num_eval_tasks == 5

    def test_seed_can_be_set(self) -> None:
        parser = _make_parser()
        args = parser.parse_args(["--tasks-file", "tasks.json", "--seed", "123"])
        assert args.seed == 123

    def test_num_eval_tasks_can_be_set(self) -> None:
        parser = _make_parser()
        args = parser.parse_args(["--tasks-file", "tasks.json", "--num-eval-tasks", "10"])
        assert args.num_eval_tasks == 10


class TestFullFlagNamespace:
    """Integration test: full set of new flags populates namespace correctly."""

    def test_full_split_backend_invocation(self) -> None:
        parser = _make_parser()
        args = parser.parse_args([
            "--tasks-file", "tasks.json",
            "--agent-backend", "vllm",
            "--agent-model", "Qwen/Qwen2.5-7B-Instruct",
            "--proxy-backend", "openai",
            "--proxy-model", "Qwen/Qwen3.5-122B-A10B",
            "--proxy-base-url", "http://localhost:8001/v1",
        ])
        assert args.agent_backend == "vllm"
        assert args.agent_model == "Qwen/Qwen2.5-7B-Instruct"
        assert args.proxy_backend == "openai"
        assert args.proxy_model == "Qwen/Qwen3.5-122B-A10B"
        assert args.proxy_base_url == "http://localhost:8001/v1"


class TestEvalEvery:
    """--eval-every is a modulus in the training loop, so it must be >= 1."""

    def test_eval_every_default(self) -> None:
        args = _make_parser().parse_args(["--tasks-file", "tasks.json"])
        assert args.eval_every == 1

    def test_eval_every_can_be_set(self) -> None:
        args = _make_parser().parse_args(["--tasks-file", "tasks.json", "--eval-every", "3"])
        assert args.eval_every == 3

    @pytest.mark.parametrize("value", ["0", "-2", "1.5", "two"])
    def test_eval_every_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(SystemExit):
            _make_parser().parse_args(["--tasks-file", "tasks.json", "--eval-every", value])


class TestSelectPersonas:
    """--persona-offset applies whether or not --num-personas is given."""

    PERSONAS = {f"p{i}": object() for i in range(5)}

    def test_offset_without_num_personas(self) -> None:
        selected = run_baselines.select_personas(self.PERSONAS, 2, None)
        assert list(selected) == ["p2", "p3", "p4"]

    def test_offset_with_num_personas(self) -> None:
        selected = run_baselines.select_personas(self.PERSONAS, 1, 2)
        assert list(selected) == ["p1", "p2"]

    def test_defaults_select_everything(self) -> None:
        selected = run_baselines.select_personas(self.PERSONAS, 0, None)
        assert list(selected) == list(self.PERSONAS)
        assert all(selected[name] is self.PERSONAS[name] for name in selected)
