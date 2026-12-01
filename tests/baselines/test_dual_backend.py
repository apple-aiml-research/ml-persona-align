#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for fallback resolution, dual backend construction, and enable_lora
differentiation in persona_align/cli/run.py.

Covers:
- resolve_proxy_args(): proxy args fall back to agent args when None
- main(): two distinct make_backend() calls -- one for agent, one for proxy
- enable_lora is True only for agent make_backend() when HF agents are requested
- main() wires agent_backend to build_agent and proxy_backend to run_phase
- summary JSON records both agent_model and proxy_model
"""
import argparse
import json
from collections import OrderedDict
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from persona_align.cli import run as run_baselines


def _make_args(**overrides: object) -> argparse.Namespace:
    """Build a minimal Namespace mimicking parse_args() output."""
    defaults: dict[str, object] = {
        "agent_backend": "openai",
        "agent_model": "gpt-4o-mini",
        "proxy_backend": None,
        "proxy_model": None,
        "proxy_base_url": None,
        "tensor_parallel_size": 1,
        "max_model_len": None,
        "gpu_memory_utilization": 0.9,
        "dtype": "auto",
        "hf_model": None,
        "enforce_eager": False,
        "max_num_seqs": None,
        "tqdm": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestResolveProxyArgs:
    """Tests for resolve_proxy_args() fallback logic."""

    def test_proxy_none_falls_back_to_agent_backend(self) -> None:
        args = _make_args(proxy_backend=None, agent_backend="vllm")
        resolved = run_baselines.resolve_proxy_args(args)
        assert resolved.proxy_backend == "vllm"

    def test_proxy_none_falls_back_to_agent_model(self) -> None:
        args = _make_args(proxy_model=None, agent_model="gpt-4o")
        resolved = run_baselines.resolve_proxy_args(args)
        assert resolved.proxy_model == "gpt-4o"

    def test_proxy_none_falls_back_to_agent_base_url(self) -> None:
        args = _make_args(proxy_base_url=None, agent_backend="openai")
        resolved = run_baselines.resolve_proxy_args(args)
        assert resolved.proxy_base_url is None

    def test_proxy_explicitly_set_backend_is_used(self) -> None:
        args = _make_args(
            agent_backend="openai",
            proxy_backend="vllm",
        )
        resolved = run_baselines.resolve_proxy_args(args)
        assert resolved.proxy_backend == "vllm"

    def test_proxy_explicitly_set_model_is_used(self) -> None:
        args = _make_args(
            agent_model="gpt-4o-mini",
            proxy_model="claude-3-5-sonnet-20241022",
        )
        resolved = run_baselines.resolve_proxy_args(args)
        assert resolved.proxy_model == "claude-3-5-sonnet-20241022"

    def test_proxy_explicitly_set_base_url_is_used(self) -> None:
        args = _make_args(
            proxy_base_url="http://localhost:8001/v1",
        )
        resolved = run_baselines.resolve_proxy_args(args)
        assert resolved.proxy_base_url == "http://localhost:8001/v1"

    def test_all_proxy_none_resolve_to_agent_values(self) -> None:
        args = _make_args(
            agent_backend="vllm",
            agent_model="meta-llama/Llama-3-8B",
            proxy_backend=None,
            proxy_model=None,
        )
        resolved = run_baselines.resolve_proxy_args(args)
        assert resolved.proxy_backend == "vllm"
        assert resolved.proxy_model == "meta-llama/Llama-3-8B"

    def test_all_proxy_set_independently(self) -> None:
        args = _make_args(
            agent_backend="openai",
            agent_model="gpt-4o-mini",
            proxy_backend="vllm",
            proxy_model="claude-3-5-sonnet-20241022",
        )
        resolved = run_baselines.resolve_proxy_args(args)
        assert resolved.proxy_backend == "vllm"
        assert resolved.proxy_model == "claude-3-5-sonnet-20241022"


class TestEnableLoraOnlyForAgent:
    """Tests for enable_lora differentiation between agent and proxy backends."""

    def test_agent_make_backend_called_with_enable_lora_true_for_hf_agents(self) -> None:
        """When HF agents are requested and --hf-model is set, agent backend gets enable_lora=True."""
        call_kwargs: list[dict[str, object]] = []

        def fake_make_backend(**kwargs: object) -> MagicMock:
            call_kwargs.append(dict(kwargs))
            return MagicMock()

        args = _make_args(
            agent_backend="vllm",
            agent_model="meta-llama/Llama-3-8B",
            hf_model="meta-llama/Llama-3-8B",
        )
        agent_names = ["LoRAPersonalizationAgent"]

        with patch.object(run_baselines, "make_backend", side_effect=fake_make_backend):
            run_baselines.build_dual_backends(args, agent_names, needs_hf=True)

        # First call is agent backend
        assert call_kwargs[0]["enable_lora"] is True

    def test_proxy_make_backend_called_with_enable_lora_false(self) -> None:
        """Proxy backend never gets enable_lora=True regardless of HF agents."""
        call_kwargs: list[dict[str, object]] = []

        def fake_make_backend(**kwargs: object) -> MagicMock:
            call_kwargs.append(dict(kwargs))
            return MagicMock()

        args = _make_args(
            agent_backend="vllm",
            agent_model="meta-llama/Llama-3-8B",
            hf_model="meta-llama/Llama-3-8B",
        )
        agent_names = ["LoRAPersonalizationAgent"]

        with patch.object(run_baselines, "make_backend", side_effect=fake_make_backend):
            run_baselines.build_dual_backends(args, agent_names, needs_hf=True)

        # Second call is proxy backend
        assert call_kwargs[1]["enable_lora"] is False

    def test_agent_enable_lora_false_when_no_hf_agents(self) -> None:
        """enable_lora is False for agent backend when no HF agents are requested."""
        call_kwargs: list[dict[str, object]] = []

        def fake_make_backend(**kwargs: object) -> MagicMock:
            call_kwargs.append(dict(kwargs))
            return MagicMock()

        args = _make_args(
            agent_backend="vllm",
            agent_model="meta-llama/Llama-3-8B",
            hf_model=None,
        )
        agent_names = ["LLMAgent"]

        with patch.object(run_baselines, "make_backend", side_effect=fake_make_backend):
            run_baselines.build_dual_backends(args, agent_names, needs_hf=False)

        assert call_kwargs[0]["enable_lora"] is False

    def test_build_dual_backends_returns_two_distinct_backends(self) -> None:
        """build_dual_backends returns (agent_backend, proxy_backend) tuple."""
        mock_agent_backend = MagicMock(name="agent_backend")
        mock_proxy_backend = MagicMock(name="proxy_backend")
        side_effects = [mock_agent_backend, mock_proxy_backend]

        def fake_make_backend(**kwargs: object) -> MagicMock:
            return side_effects.pop(0)

        args = _make_args()
        agent_names = ["LLMAgent"]

        with patch.object(run_baselines, "make_backend", side_effect=fake_make_backend):
            agent_be, proxy_be = run_baselines.build_dual_backends(args, agent_names, needs_hf=False)

        assert agent_be is mock_agent_backend
        assert proxy_be is mock_proxy_backend


# ---------------------------------------------------------------------------
# Integration tests for main(): verify backend routing and summary JSON
# ---------------------------------------------------------------------------

def _make_full_args(**overrides: object) -> argparse.Namespace:
    """Build a full Namespace mimicking parse_args() output for main()."""
    defaults: dict[str, object] = {
        "agents": ["LLMAgent"],
        "list_agents": False,
        "agent_backend": "openai",
        "agent_model": "agent-model",
        "proxy_backend": "openai",
        "proxy_model": "proxy-model",
        "proxy_base_url": None,
        "tensor_parallel_size": 1,
        "max_model_len": None,
        "gpu_memory_utilization": 0.9,
        "dtype": "auto",
        "hf_model": None,
        "tqdm": False,
        "personas_file": "personas.json",
        "tasks_file": "data/blog_tasks.json",
        "output_dir": "/tmp/test_baselines_output",
        "max_turns": 1,
        "num_tasks": 1,
        "num_eval_tasks": 1,
        "seed": 42,
        "persona_offset": 0,
        "num_personas": None,
        "enforce_eager": False,
        "max_num_seqs": None,
        "eval_every": 1,
        "verbose": False,
        "proxy_base_url": None,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestMainBackendWiring:
    """Integration tests verifying backend routing within main()."""

    def _run_main_with_patches(
        self,
        args: argparse.Namespace,
        mock_agent_backend: MagicMock,
        mock_proxy_backend: MagicMock,
        tmp_path: Path,
    ) -> tuple[list[object], list[object]]:
        """Run main() with heavy mocking; return build_agent_calls and run_phase_calls."""
        build_agent_calls: list[object] = []
        run_phase_calls: list[object] = []

        def fake_build_agent(agent_name: str, backend: object, *a: object, **kw: object) -> MagicMock:
            build_agent_calls.append({"agent_name": agent_name, "backend": backend})
            return MagicMock(name="agent", backend=mock_agent_backend)

        def fake_run_phase(
            phase_name: str,
            agent: object,
            personas: object,
            backend: object,
            **kw: object,
        ) -> MagicMock:
            run_phase_calls.append({"phase_name": phase_name, "backend": backend})
            ds = MagicMock()
            ds.conversations = []
            return ds

        args.output_dir = str(tmp_path)
        fake_persona = MagicMock()
        fake_persona.name = "Alice"
        fake_personas = OrderedDict([("Alice", fake_persona)])

        side_effects = [mock_agent_backend, mock_proxy_backend]

        def fake_make_backend(**kwargs: object) -> MagicMock:
            return side_effects.pop(0)

        with (
            patch.object(run_baselines, "make_backend", side_effect=fake_make_backend),
            patch("persona_align.cli.run.build_parser") as mock_parser,
            patch("persona_align.cli.run.list_agents", return_value=["LLMAgent"]),
            patch("persona_align.cli.run.Persona") as mock_persona_cls,
            patch("persona_align.cli.run.load_tasks_file") as mock_load_tasks,
            patch("persona_align.cli.run.MultiStyleJudge", return_value=MagicMock()),
            patch("persona_align.cli.run.build_agent", side_effect=fake_build_agent),
            patch("persona_align.cli.run.register_personas_on_agent"),
            patch("persona_align.cli.run.run_phase", side_effect=fake_run_phase),
        ):
            mock_parser.return_value.parse_args.return_value = args
            mock_persona_cls.load_all_from_file.return_value = fake_personas
            mock_load_tasks.return_value = {
                "Alice": ["training task 0", "eval task 0"],
            }
            run_baselines.main()

        return build_agent_calls, run_phase_calls

    def test_build_agent_receives_agent_backend(self, tmp_path: Path) -> None:
        """build_agent must be called with the agent backend, not the proxy backend."""
        args = _make_full_args(
            agent_model="agent-model",
            proxy_model="proxy-model",
        )
        mock_agent_backend = MagicMock(name="agent_backend")
        mock_proxy_backend = MagicMock(name="proxy_backend")

        build_agent_calls, _ = self._run_main_with_patches(
            args, mock_agent_backend, mock_proxy_backend, tmp_path
        )

        assert len(build_agent_calls) == 1
        assert build_agent_calls[0]["backend"] is mock_agent_backend

    def test_run_phase_receives_proxy_backend(self, tmp_path: Path) -> None:
        """run_phase must be called with the proxy backend for all phases."""
        args = _make_full_args(
            agent_model="agent-model",
            proxy_model="proxy-model",
        )
        mock_agent_backend = MagicMock(name="agent_backend")
        mock_proxy_backend = MagicMock(name="proxy_backend")

        _, run_phase_calls = self._run_main_with_patches(
            args, mock_agent_backend, mock_proxy_backend, tmp_path
        )

        assert len(run_phase_calls) >= 1
        for call_record in run_phase_calls:
            assert call_record["backend"] is mock_proxy_backend, (
                f"Phase '{call_record['phase_name']}' received wrong backend"
            )

    def test_summary_json_records_agent_and_proxy_model(self, tmp_path: Path) -> None:
        """Summary JSON must record both agent_model and proxy_model fields."""
        args = _make_full_args(
            agent_model="agent-model",
            proxy_model="proxy-model",
        )
        mock_agent_backend = MagicMock(name="agent_backend")
        mock_proxy_backend = MagicMock(name="proxy_backend")

        self._run_main_with_patches(
            args, mock_agent_backend, mock_proxy_backend, tmp_path
        )

        summary_path = tmp_path / "baselines_summary.json"
        assert summary_path.exists()
        summary = json.loads(summary_path.read_text())
        assert summary["agent_model"] == "agent-model"
        assert summary["proxy_model"] == "proxy-model"
