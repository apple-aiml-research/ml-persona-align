#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
vLLM backend using direct in-process inference.
"""

import json
import warnings
from typing import Protocol, Type, runtime_checkable

import pydantic
from pydantic import BaseModel

from persona_align.llm_utils.llm_client.base import LLMBackend
from persona_align.llm_utils.structured_output import default_populate_failed_fields

# vLLM is Linux-only; the package still imports without it, and VLLMBackend raises on use.
try:
    import msgspec
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    _HAS_VLLM = True
except ImportError:
    _HAS_VLLM = False

# Generation length when neither the call nor the backend sets max_tokens.
FALLBACK_MAX_TOKENS = 2048


@runtime_checkable
class ChatTemplateTokenizer(Protocol):
    chat_template: str | None

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str: ...


class VLLMBackend(LLMBackend):
    """vLLM backend using direct in-process inference.

    Uses vLLM's native LLM class for efficient batched inference without
    server overhead. Supports tensor parallelism, structured outputs, and
    per-request LoRA adapters.
    """

    def __init__(
        self,
        model: str,
        tensor_parallel_size: int = 1,
        max_model_len: int | None = None,
        max_tokens: int | None = None,
        max_num_seqs: int | None = None,
        gpu_memory_utilization: float = 0.9,
        dtype: str = "auto",
        enable_thinking: bool = False,
        enable_lora: bool = False,
        max_loras: int = 16,
        max_lora_rank: int = 64,
        **kwargs: object,
    ):
        if not _HAS_VLLM:
            raise ImportError("VLLMBackend requires vllm, which is only available on Linux")

        self.model_name = model
        self.tensor_parallel_size = tensor_parallel_size
        self.enable_thinking = enable_thinking
        self.default_max_tokens = max_tokens
        self.max_num_seqs = max_num_seqs

        init_params: dict[str, object] = {  # Any required: mixed vLLM init param types
            "model": model,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "dtype": dtype,
            "disable_log_stats": True,
        }

        if max_model_len is not None:
            init_params["max_model_len"] = max_model_len

        if max_num_seqs is not None:
            init_params["max_num_seqs"] = max_num_seqs

        if enable_lora:
            init_params["enable_lora"] = True
            init_params["max_loras"] = max_loras
            init_params["max_lora_rank"] = max_lora_rank

        init_params.update(kwargs)

        self._sampling_param_keys = {f.name for f in msgspec.structs.fields(SamplingParams)}

        self.llm = LLM(**init_params)

    def _convert_messages_to_prompt(
        self,
        messages: list[dict[str, str]],
        response_format: Type[BaseModel] | None = None,
    ) -> str:
        """Convert OpenAI-style messages to a single prompt string."""
        tokenizer = self.llm.get_tokenizer()

        if isinstance(tokenizer, ChatTemplateTokenizer) and tokenizer.chat_template:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        else:
            prompt_parts = []
            for msg in messages:
                role = msg["role"]
                content = msg["content"]
                if role == "system":
                    prompt_parts.append(f"System: {content}")
                elif role == "user":
                    prompt_parts.append(f"User: {content}")
                elif role == "assistant":
                    prompt_parts.append(f"Assistant: {content}")

            prompt_parts.append("Assistant:")
            prompt = "\n\n".join(prompt_parts)

        if response_format is not None:
            schema = response_format.model_json_schema()
            schema_str = json.dumps(schema, indent=2)
            prompt += f"\n\nRespond with valid JSON matching this schema:\n{schema_str}"

        return prompt

    def _build_sampling_params(
        self,
        temperature: float,
        max_tokens: int | None,
        response_format: Type[BaseModel] | None,
        **kwargs: object,
    ) -> "SamplingParams":
        """Build vLLM SamplingParams from arguments."""
        sampling_params = {k: v for k, v in kwargs.items() if k in self._sampling_param_keys}
        sampling_params["temperature"] = temperature

        if max_tokens is not None:
            effective_max_tokens = max_tokens
        elif self.default_max_tokens is not None:
            effective_max_tokens = self.default_max_tokens
        else:
            effective_max_tokens = FALLBACK_MAX_TOKENS
        sampling_params["max_tokens"] = effective_max_tokens

        if response_format is not None:
            schema = response_format.model_json_schema()
            sampling_params["structured_outputs"] = StructuredOutputsParams(json=schema)

        return SamplingParams(**sampling_params)

    def _parse_output(
        self,
        content: str,
        response_format: Type[BaseModel] | None,
    ) -> dict[str, object]:  # Any required: response dict values vary (str, parsed model dicts)
        """Parse raw vLLM output text into a response dict."""
        if response_format is not None:
            try:
                parsed = json.loads(content)
                validated = response_format(**parsed)
            except (json.JSONDecodeError, pydantic.ValidationError) as e:
                warnings.warn(
                    f"Structured output parsing failed for {response_format.__name__}: {e}. "
                    "Returning default values with FAILED=True."
                )
                return default_populate_failed_fields(response_format)
            return validated.model_dump()

        return {"content": content, "role": "assistant"}

    def send_message(
        self,
        messages: list[dict[str, str]],
        temperature: float = 1.0,
        max_tokens: int | None = None,
        response_format: Type[BaseModel] | None = None,
        **kwargs: object,
    ) -> dict[str, object]:  # Any required: response dict values vary
        """Send messages to vLLM for inference."""
        prompt = self._convert_messages_to_prompt(messages, response_format)
        params = self._build_sampling_params(temperature, max_tokens, response_format, **kwargs)

        generate_kwargs: dict[str, object] = {"use_tqdm": False}
        if "lora_request" in kwargs:
            generate_kwargs["lora_request"] = kwargs["lora_request"]

        outputs = self.llm.generate([prompt], params, **generate_kwargs)

        if len(outputs) == 0 or len(outputs[0].outputs) == 0:
            raise RuntimeError("vLLM generation failed: no outputs returned")

        return self._parse_output(outputs[0].outputs[0].text, response_format)

    def send_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        temperature: float = 1.0,
        max_tokens: int | None = None,
        response_format: Type[BaseModel] | None = None,
        **kwargs: object,
    ) -> list[dict[str, object]]:  # Any required: response dict values vary
        """Send multiple message sequences in a single batch."""
        prompts = [
            self._convert_messages_to_prompt(msgs, response_format) for msgs in batch_messages
        ]
        params = self._build_sampling_params(temperature, max_tokens, response_format, **kwargs)

        generate_kwargs: dict[str, object] = {"use_tqdm": False}
        if "lora_request" in kwargs:
            generate_kwargs["lora_request"] = kwargs["lora_request"]

        chunk = self.max_num_seqs
        if chunk and len(prompts) > chunk:
            outputs = []
            for i in range(0, len(prompts), chunk):
                gkw = dict(generate_kwargs)
                if isinstance(gkw.get("lora_request"), list):
                    gkw["lora_request"] = gkw["lora_request"][i:i + chunk]
                outputs.extend(self.llm.generate(prompts[i:i + chunk], params, **gkw))
        else:
            outputs = self.llm.generate(prompts, params, **generate_kwargs)

        if len(outputs) != len(batch_messages):
            raise RuntimeError(
                f"vLLM batch generation failed: expected {len(batch_messages)} "
                f"outputs, got {len(outputs)}"
            )

        results = []
        for output in outputs:
            if len(output.outputs) == 0:
                raise RuntimeError("vLLM generation failed: output has no completions")
            results.append(self._parse_output(output.outputs[0].text, response_format))

        return results

    def send_mixed_batch(
        self,
        groups: list[dict],
        **kwargs: object,
    ) -> list[list[dict[str, object]]]:  # Any required: response dict values vary
        """Run sub-batches with per-group sampling params in one scheduling pass.

        Each group supplies its own ``batch_messages`` plus optional
        ``temperature``, ``max_tokens``, and ``response_format``. vLLM accepts a
        per-prompt ``SamplingParams`` list, so groups with different decoding
        configs share a single GPU pass. Returns one result list per group, in
        input order.
        """
        all_prompts: list[str] = []
        all_params: list[object] = []
        group_sizes: list[int] = []

        for group in groups:
            resp_fmt = group.get("response_format")
            params = self._build_sampling_params(
                group.get("temperature", 1.0), group.get("max_tokens"), resp_fmt, **kwargs
            )
            for msgs in group["batch_messages"]:
                all_prompts.append(self._convert_messages_to_prompt(msgs, resp_fmt))
                all_params.append(params)
            group_sizes.append(len(group["batch_messages"]))

        if not all_prompts:
            return [[] for _ in groups]

        chunk = self.max_num_seqs
        if chunk and len(all_prompts) > chunk:
            outputs = []
            for i in range(0, len(all_prompts), chunk):
                outputs.extend(
                    self.llm.generate(all_prompts[i:i + chunk], all_params[i:i + chunk], use_tqdm=False)
                )
        else:
            outputs = self.llm.generate(all_prompts, all_params, use_tqdm=False)

        results: list[list[dict[str, object]]] = []
        offset = 0
        for size, group in zip(group_sizes, groups):
            resp_fmt = group.get("response_format")
            group_results = []
            for i in range(size):
                output = outputs[offset + i]
                if len(output.outputs) == 0:
                    raise RuntimeError("vLLM generation failed: output has no completions")
                group_results.append(self._parse_output(output.outputs[0].text, resp_fmt))
            results.append(group_results)
            offset += size

        return results
