#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for make_backend() factory in persona_align/cli/run.py.

Verifies that the correct backend class is constructed and receives the
expected arguments for each backend type: openai and vllm.
"""
from unittest.mock import MagicMock, patch

from persona_align.cli import run as run_baselines


class TestMakeBackend:
    """Test make_backend() returns the correct backend with the correct args."""

    def test_make_backend_returns_openai_backend(self) -> None:
        mock_cls = MagicMock()
        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance

        with patch("persona_align.cli.run.OpenAIBackend", mock_cls):
            result = run_baselines.make_backend(
                backend_type="openai",
                model="gpt-4o-mini",
                tensor_parallel_size=1,
                max_model_len=None,
                gpu_memory_utilization=0.9,
                dtype="auto",
                enable_lora=False,
            )

        mock_cls.assert_called_once_with(
            model="gpt-4o-mini", show_progress=False, system_role="developer"
        )
        assert result is mock_instance

    def test_make_backend_with_base_url_matches_vllm_backend_defaults(self) -> None:
        mock_cls = MagicMock()

        with patch("persona_align.cli.run.OpenAIBackend", mock_cls):
            run_baselines.make_backend(
                backend_type="openai",
                model="Qwen/Qwen3.5-122B-A10B",
                tensor_parallel_size=1,
                max_model_len=None,
                gpu_memory_utilization=0.9,
                dtype="auto",
                enable_lora=False,
                base_url="http://localhost:8001/v1",
            )

        mock_cls.assert_called_once_with(
            model="Qwen/Qwen3.5-122B-A10B",
            show_progress=False,
            base_url="http://localhost:8001/v1",
            system_role="system",
            default_max_tokens=2048,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

    def test_make_backend_returns_vllm_backend(self) -> None:
        mock_cls = MagicMock()
        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance

        with patch("persona_align.cli.run.VLLMBackend", mock_cls):
            result = run_baselines.make_backend(
                backend_type="vllm",
                model="meta-llama/Llama-3-8B",
                tensor_parallel_size=2,
                max_model_len=4096,
                gpu_memory_utilization=0.85,
                dtype="bfloat16",
                enable_lora=True,
            )

        mock_cls.assert_called_once_with(
            model="meta-llama/Llama-3-8B",
            tensor_parallel_size=2,
            max_model_len=4096,
            gpu_memory_utilization=0.85,
            dtype="bfloat16",
            enable_lora=True,
            enforce_eager=False,
            max_num_seqs=None,
        )
        assert result is mock_instance
