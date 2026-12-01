#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
End-to-end integration tests for split-backend wiring in persona_align/cli/run.py.

Verifies:
- When two distinct backends are constructed, the agent receives the agent
  backend and proxy humans/judges receive the proxy backend.
- When no proxy-backend args are given, resolve_proxy_args() falls back to
  agent config so both roles share the same backend.
- MultiStyleJudge is always constructed with the proxy backend, not the
  agent backend.
"""
import argparse
import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from persona_align.cli import run as run_baselines


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_full_args(**overrides: object) -> argparse.Namespace:
    """Build a Namespace that mimics parse_args() output for main()."""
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
        "personas_file": "personas.json",
        "tasks_file": "data/blog_tasks.json",
        "output_dir": "/tmp/test_split_backend_output",
        "max_turns": 1,
        "num_tasks": 1,
        "persona_offset": 0,
        "num_personas": None,
        "enforce_eager": False,
        "max_num_seqs": None,
        "tqdm": False,
        "eval_every": 1,
        "verbose": False,
        "seed": 42,
        "num_eval_tasks": 1,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _run_main_capturing_calls(
    args: argparse.Namespace,
    mock_agent_backend: MagicMock,
    mock_proxy_backend: MagicMock,
    tmp_path: Path,
) -> dict[str, list[object]]:
    """Run main() under heavy mocking and return recorded call data.

    Returns a dict with keys:
        build_agent_calls: list of {"agent_name", "backend"} dicts.
        run_phase_calls:   list of {"phase_name", "backend"} dicts.
        judge_backends:    list of backend objects passed to judge constructors.
    """
    build_agent_calls: list[dict[str, object]] = []
    run_phase_calls: list[dict[str, object]] = []
    judge_backends: list[object] = []

    def fake_build_agent(
        agent_name: str, backend: object, *a: object, **kw: object
    ) -> MagicMock:
        build_agent_calls.append({"agent_name": agent_name, "backend": backend})
        return MagicMock(name="agent", backend=backend)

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

    def fake_satisfaction_judge(backend: object, **kw: object) -> MagicMock:
        judge_backends.append(backend)
        return MagicMock(name="satisfaction_judge")

    args.output_dir = str(tmp_path)
    fake_persona = MagicMock()
    fake_persona.name = "Alice"
    fake_personas = OrderedDict([("Alice", fake_persona)])

    backends = [mock_agent_backend, mock_proxy_backend]

    def fake_make_backend(**kw: object) -> MagicMock:
        return backends.pop(0)

    with (
        patch.object(run_baselines, "make_backend", side_effect=fake_make_backend),
        patch("persona_align.cli.run.build_parser") as mock_parser,
        patch("persona_align.cli.run.list_agents", return_value=["LLMAgent"]),
        patch("persona_align.cli.run.Persona") as mock_persona_cls,
        patch("persona_align.cli.run.load_tasks_file") as mock_load_tasks,
        patch("persona_align.cli.run.MultiStyleJudge", side_effect=fake_satisfaction_judge),
        patch("persona_align.cli.run.build_agent", side_effect=fake_build_agent),
        patch("persona_align.cli.run.register_personas_on_agent"),
        patch("persona_align.cli.run.run_phase", side_effect=fake_run_phase),
    ):
        mock_parser.return_value.parse_args.return_value = args
        mock_persona_cls.load_all_from_file.return_value = fake_personas
        mock_load_tasks.return_value = {
            "Alice": ["training task 0", "eval task"],
        }
        run_baselines.main()

    return {
        "build_agent_calls": build_agent_calls,
        "run_phase_calls": run_phase_calls,
        "judge_backends": judge_backends,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSplitBackendIntegration:
    """Integration tests verifying split-backend wiring end-to-end."""

    def test_agent_and_proxy_use_different_backends(self, tmp_path: Path) -> None:
        """When two distinct backends are constructed, agent uses agent backend
        and all run_phase calls receive the proxy backend."""
        mock_agent_backend = MagicMock(name="agent_backend")
        mock_proxy_backend = MagicMock(name="proxy_backend")
        args = _make_full_args(
            agent_model="agent-model",
            proxy_model="proxy-model",
        )

        calls = _run_main_capturing_calls(args, mock_agent_backend, mock_proxy_backend, tmp_path)

        # Agent backend goes to build_agent
        assert len(calls["build_agent_calls"]) == 1
        assert calls["build_agent_calls"][0]["backend"] is mock_agent_backend

        # Proxy backend goes to all run_phase calls (phases 1, 2-training, 3)
        assert len(calls["run_phase_calls"]) >= 1
        for call_record in calls["run_phase_calls"]:
            assert call_record["backend"] is mock_proxy_backend, (
                f"Phase '{call_record['phase_name']}' received wrong backend; "
                f"expected proxy backend"
            )

    def test_fallback_uses_same_backend_for_both(self, tmp_path: Path) -> None:
        """When only agent args are given (proxy_* all None), resolve_proxy_args()
        falls back so both agent and proxy end up with the same config — making
        make_backend construct two identically-configured backends."""
        # resolve_proxy_args() copies agent values to proxy fields; the test
        # verifies build_agent and run_phase are both called (no crash) and
        # that the summary records the same model for both roles.
        args = _make_full_args(
            agent_model="shared-model",
            proxy_backend=None,
            proxy_model=None,
            proxy_provider=None,
        )
        # After resolve, proxy_model == agent_model, so _build_dual_backends
        # creates two backends from the same config.  We supply distinct mock
        # objects so the identity assertions still work.
        mock_agent_backend = MagicMock(name="agent_backend")
        mock_proxy_backend = MagicMock(name="proxy_backend")

        calls = _run_main_capturing_calls(args, mock_agent_backend, mock_proxy_backend, tmp_path)

        # Wiring is intact: build_agent got one call, run_phase got calls
        assert len(calls["build_agent_calls"]) == 1
        assert len(calls["run_phase_calls"]) >= 1

        # Summary should record agent_model == proxy_model (both resolved to "shared-model")
        summary_path = tmp_path / "baselines_summary.json"
        assert summary_path.exists()
        summary = json.loads(summary_path.read_text())
        assert summary["agent_model"] == "shared-model"
        assert summary["proxy_model"] == "shared-model"

    def test_judges_use_proxy_backend(self, tmp_path: Path) -> None:
        """MultiStyleJudge is always constructed with the proxy backend,
        never the agent backend."""
        mock_agent_backend = MagicMock(name="agent_backend")
        mock_proxy_backend = MagicMock(name="proxy_backend")
        args = _make_full_args(
            agent_model="agent-model",
            proxy_model="proxy-model",
        )

        calls = _run_main_capturing_calls(args, mock_agent_backend, mock_proxy_backend, tmp_path)

        # Judge should have received the proxy backend
        assert len(calls["judge_backends"]) == 1, (
            f"Expected 1 judge constructor call (MultiStyleJudge), "
            f"got {len(calls['judge_backends'])}"
        )
        for backend in calls["judge_backends"]:
            assert backend is mock_proxy_backend, (
                "A judge was constructed with the agent backend instead of the proxy backend"
            )


# ---------------------------------------------------------------------------
# Backend contract used by BatchRunner scoring
# ---------------------------------------------------------------------------

class _Score(BaseModel):
    score: int


def _fake_async_openai_client() -> MagicMock:
    """AsyncOpenAI stand-in that echoes the last message content back."""
    async def _create(**params: object) -> SimpleNamespace:
        text = f"echo:{params['messages'][-1]['content']}"
        message = SimpleNamespace(content=text, role="assistant")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    async def _parse(**params: object) -> SimpleNamespace:
        parsed = params["response_format"](score=len(params["messages"][-1]["content"]))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])

    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=_create)
    client.beta.chat.completions.parse = AsyncMock(side_effect=_parse)
    client.__aenter__.return_value = client
    return client


class TestSendMixedBatchDefault:
    """LLMBackend.send_mixed_batch runs one send_batch per group on non-vLLM backends."""

    def test_openai_backend_returns_per_group_results_in_order(self) -> None:
        from persona_align.llm_utils import OpenAIBackend

        backend = OpenAIBackend(api_key="test-key", model="test-model")
        client = _fake_async_openai_client()
        groups = [
            {
                "batch_messages": [
                    [{"role": "user", "content": "a"}],
                    [{"role": "user", "content": "b"}],
                ],
                "temperature": 0.3,
            },
            {
                "batch_messages": [[{"role": "user", "content": "ccc"}]],
                "max_tokens": 7,
                "response_format": _Score,
            },
        ]

        with patch(
            "persona_align.llm_utils.llm_client.openai_backend.openai.AsyncOpenAI",
            return_value=client,
        ):
            results = backend.send_mixed_batch(groups)

        assert results == [
            [
                {"content": "echo:a", "role": "assistant"},
                {"content": "echo:b", "role": "assistant"},
            ],
            [{"score": 3}],
        ]
        create_calls = client.chat.completions.create.await_args_list
        assert [c.kwargs["temperature"] for c in create_calls] == [0.3, 0.3]
        assert all("max_tokens" not in c.kwargs for c in create_calls)
        parse_call = client.beta.chat.completions.parse.await_args
        assert parse_call.kwargs["response_format"] is _Score
        assert parse_call.kwargs["max_tokens"] == 7
        assert parse_call.kwargs["temperature"] == 1.0


def _vllm_backend_with_tokenizer(tokenizer: object) -> object:
    """Build a VLLMBackend without __init__ (which needs vllm) to test prompt building."""
    from persona_align.llm_utils.llm_client.vllm_backend import VLLMBackend

    backend = object.__new__(VLLMBackend)
    backend.llm = MagicMock()
    backend.llm.get_tokenizer.return_value = tokenizer
    backend.enable_thinking = False
    return backend


def _offline_hf_tokenizer() -> object:
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    vocab = {"[UNK]": 0}
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    )


class TestVLLMPromptConversion:
    """VLLMBackend uses the chat template only when the tokenizer defines one."""

    MESSAGES = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Bye"},
    ]

    def test_tokenizer_without_chat_template_uses_concatenation(self) -> None:
        tokenizer = _offline_hf_tokenizer()
        assert tokenizer.chat_template is None
        backend = _vllm_backend_with_tokenizer(tokenizer)

        prompt = backend._convert_messages_to_prompt(self.MESSAGES)

        assert prompt == (
            "System: Be brief.\n\nUser: Hi\n\nAssistant: Hello\n\nUser: Bye\n\nAssistant:"
        )

    def test_tokenizer_with_chat_template_uses_template(self) -> None:
        tokenizer = _offline_hf_tokenizer()
        tokenizer.chat_template = (
            "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}{% endfor %}"
            "{% if add_generation_prompt %}<assistant>{% endif %}"
        )
        backend = _vllm_backend_with_tokenizer(tokenizer)

        prompt = backend._convert_messages_to_prompt(self.MESSAGES)

        assert prompt == "<system>Be brief.<user>Hi<assistant>Hello<user>Bye<assistant>"
