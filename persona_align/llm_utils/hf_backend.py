#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Hugging Face Transformers backend with PEFT/LoRA support.

Implements the LLMBackend ABC using HF transformers for both inference and
training. Provides direct PyTorch model access needed for gradient-based
learning (LoRA SFT, DPO).
"""
import warnings
from typing import Any, Dict, List, Optional, Type

import torch
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .llm_client import LLMBackend

try:
    from peft import PeftModel
    _HAS_PEFT = True
except ImportError:
    _HAS_PEFT = False


class HFTransformersBackend(LLMBackend):
    """Hugging Face Transformers backend with LoRA adapter support.

    Uses HF transformers + PEFT for inference and provides direct model
    access for training. Implements the same ``LLMBackend`` ABC as
    ``VLLMBackend`` and ``OpenAIBackend``.

    Args:
        model_name_or_path: HF model identifier or local path.
        device_map: Device placement strategy (default ``"auto"``).
        torch_dtype: Tensor dtype (default ``torch.bfloat16``).
        lora_path: Optional path to a pre-trained LoRA adapter to load.
        max_new_tokens: Default max new tokens for generation.
    """

    def __init__(
        self,
        model_name_or_path: str,
        device_map: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        lora_path: str | None = None,
        max_new_tokens: int = 1024,
        max_memory: dict[int, str] | None = None,
    ):
        self.model_name_or_path = model_name_or_path
        self._max_new_tokens = max_new_tokens

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=True,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        model_kwargs: dict[str, Any] = {
            "device_map": device_map,
            "torch_dtype": torch_dtype,
            "trust_remote_code": True,
        }
        if max_memory is not None:
            model_kwargs["max_memory"] = max_memory

        self._model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, **model_kwargs,
        )

        self._lora_loaded = False
        if lora_path:
            self.load_lora(lora_path)

    # --- Properties for direct access (training) ---

    @property
    def model(self) -> AutoModelForCausalLM:
        """Direct access to the PyTorch model (base or PEFT-wrapped)."""
        return self._model

    @model.setter
    def model(self, value: AutoModelForCausalLM) -> None:
        self._model = value

    @property
    def tokenizer(self) -> AutoTokenizer:
        """Direct access to the tokenizer."""
        return self._tokenizer

    # --- LoRA adapter management ---

    def load_lora(self, path: str) -> None:
        """Load a LoRA adapter on top of the base model.

        If a LoRA adapter is already loaded, it is unloaded first.

        Args:
            path: Path to the PEFT adapter directory.
        """
        if not _HAS_PEFT:
            raise ImportError("peft is required for LoRA support. Install with: pip install peft")
        if self._lora_loaded:
            self.unload_lora()
        self._model = PeftModel.from_pretrained(self._model, path)
        self._lora_loaded = True

    def unload_lora(self) -> None:
        """Remove the active LoRA adapter, reverting to base weights."""
        if not self._lora_loaded:
            return
        if _HAS_PEFT and isinstance(self._model, PeftModel):
            # unload() strips LoRA layers and returns the unwrapped base model.
            # We must also unwrap the PeftModel container so that subsequent
            # get_peft_model / PeftModel.from_pretrained calls see a clean model.
            self._model = self._model.unload()
            # BaseTuner.__init__ copies peft_config onto the inner model;
            # remove it so the next PEFT wrap starts clean.
            if hasattr(self._model, "peft_config"):
                del self._model.peft_config
        self._lora_loaded = False

    def merge_and_unload(self) -> None:
        """Merge the LoRA adapter into base weights and unload PEFT wrapper."""
        if not self._lora_loaded:
            return
        if _HAS_PEFT and isinstance(self._model, PeftModel):
            self._model = self._model.merge_and_unload()
            if hasattr(self._model, "peft_config"):
                del self._model.peft_config
        self._lora_loaded = False

    @property
    def has_lora(self) -> bool:
        """Whether a LoRA adapter is currently loaded."""
        return self._lora_loaded

    # --- LLMBackend interface ---

    def _apply_chat_template(self, messages: List[Dict[str, str]]) -> str:
        """Convert messages to a prompt string using the tokenizer's chat template."""
        if hasattr(self._tokenizer, "apply_chat_template"):
            return self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        # Fallback for models without a chat template
        parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                parts.append(f"System: {content}")
            elif role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
        parts.append("Assistant:")
        return "\n\n".join(parts)

    @torch.inference_mode()
    def send_message(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate a response from the model.

        Args:
            messages: OpenAI-style message list.
            temperature: Sampling temperature.
            max_tokens: Max new tokens (overrides default).
            response_format: Not supported — ignored with a warning.
            **kwargs: Ignored.

        Returns:
            Dict with ``content`` and ``role`` keys.
        """
        if response_format is not None:
            warnings.warn(
                "HFTransformersBackend does not support structured output "
                "(response_format). Ignoring.",
                stacklevel=2,
            )

        prompt = self._apply_chat_template(messages)
        inputs = self._tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self._model.device)
        attention_mask = inputs["attention_mask"].to(self._model.device)

        effective_max_tokens = max_tokens or self._max_new_tokens

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": effective_max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature

        output_ids = self._model.generate(
            input_ids, attention_mask=attention_mask, **gen_kwargs,
        )

        # Decode only the new tokens
        new_tokens = output_ids[0, input_ids.shape[1]:]
        content = self._tokenizer.decode(new_tokens, skip_special_tokens=True)

        return {"content": content, "role": "assistant"}

    @torch.inference_mode()
    def send_batch(
        self,
        batch_messages: List[List[Dict[str, str]]],
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        response_format: Optional[Type[BaseModel]] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Generate responses for a batch of message sequences.

        Tokenizes all prompts, left-pads to equal length, and runs a single
        batched ``model.generate()`` call.

        Args:
            batch_messages: List of OpenAI-style message lists.
            temperature: Sampling temperature.
            max_tokens: Max new tokens.
            response_format: Not supported — ignored.
            **kwargs: Ignored.

        Returns:
            List of dicts with ``content`` and ``role`` keys.
        """
        if not batch_messages:
            return []

        if response_format is not None:
            warnings.warn(
                "HFTransformersBackend does not support structured output. Ignoring.",
                stacklevel=2,
            )

        prompts = [self._apply_chat_template(msgs) for msgs in batch_messages]

        # Tokenize with left-padding for batched generation (restore after)
        original_padding_side = self._tokenizer.padding_side
        try:
            self._tokenizer.padding_side = "left"
            inputs = self._tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True,
            )
        finally:
            self._tokenizer.padding_side = original_padding_side
        input_ids = inputs["input_ids"].to(self._model.device)
        attention_mask = inputs["attention_mask"].to(self._model.device)

        effective_max_tokens = max_tokens or self._max_new_tokens

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": effective_max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature

        output_ids = self._model.generate(
            input_ids, attention_mask=attention_mask, **gen_kwargs,
        )

        results = []
        for i in range(len(batch_messages)):
            new_tokens = output_ids[i, input_ids.shape[1]:]
            content = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
            results.append({"content": content, "role": "assistant"})

        return results
