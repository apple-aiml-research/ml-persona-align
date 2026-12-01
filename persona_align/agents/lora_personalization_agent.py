#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Per-user LoRA fine-tuning personalization agent.

Accumulates (prompt, completion) pairs per user, periodically runs SFT with
a per-user LoRA adapter. Inference goes through the main LLM backend (vLLM
with per-request LoRA), training goes through HFTransformersBackend.

Training samples mirror the shape of the evaluation prompt: a system message
plus the initial task request. Evaluation is single-turn, so conditioning on
intermediate feedback turns would train the model on context it never sees at
evaluation time.
"""
import itertools
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base_agent import BaseAgent
from .registry import register_agent
from ..llm_utils import LLMBackend
from ..llm_utils.hf_backend import HFTransformersBackend
from ..prompts import ADAPTIVE_AGENT_DEFAULT, agent_task_prompt
from ..training.data_utils import SFTExample
from ..training.lora_trainer import LoRATrainerConfig, run_lora_training

try:
    from vllm.lora.request import LoRARequest
    _HAS_VLLM_LORA = True
except ImportError:
    _HAS_VLLM_LORA = False

logger = logging.getLogger(__name__)

# vLLM caches loaded adapters by lora_int_id, so each id must name exactly one
# adapter for the lifetime of the process.
_ADAPTER_INT_IDS = itertools.count(1)


@register_agent
class LoRAPersonalizationAgent(BaseAgent):
    """Agent that fine-tunes per-user LoRA adapters for personalization.

    Uses a dual-backend architecture:
    - ``llm_backend`` (e.g. VLLMBackend): fast batched inference, with
      per-request LoRA adapters via vLLM's native LoRA support.
    - ``hf_backend`` (HFTransformersBackend): gradient-based LoRA SFT
      training. Only used when ``_train_lora()`` fires.
    """

    def __init__(
        self,
        name: str = "LoRAPersonalizationAgent",
        llm_backend: LLMBackend | None = None,
        hf_backend: HFTransformersBackend | None = None,
        trainer_config: LoRATrainerConfig | None = None,
        online_update_interval: int = 10,
        min_score_for_training: float = 5.0,
        temperature: float = 0.7,
        max_tokens: int | None = 1000,
        default_system_prompt: str | None = None,
        **kwargs,
    ):
        """
        Args:
            llm_backend: Fast inference backend (e.g. VLLMBackend) for generation.
            hf_backend: HFTransformersBackend for gradient-based LoRA training.
            trainer_config: LoRA SFT hyper-parameters.
            online_update_interval: Number of examples collected since the last
                training run that trigger the next one.
            min_score_for_training: Minimum reward score for an example to be
                included in training data, on the 0-10 judge scale used by
                MultiStyleJudge.
        """
        if llm_backend is None:
            raise ValueError("llm_backend is required for LoRAPersonalizationAgent")
        if hf_backend is None:
            raise ValueError("hf_backend (HFTransformersBackend) is required for training")

        super().__init__(name=name, config=kwargs)
        self.backend = llm_backend              # inference (vLLM)
        self.training_backend = hf_backend      # training (HF)
        # Adapters live under a per-agent directory. Agents run sequentially in
        # one process against one adapter root, so an unscoped path would let a
        # later agent overwrite an earlier agent's adapter for the same user.
        base_config = trainer_config or LoRATrainerConfig()
        self.trainer_config = replace(
            base_config, output_dir=str(Path(base_config.output_dir) / name),
        )
        self.online_update_interval = online_update_interval
        self.min_score_for_training = min_score_for_training
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.base_system_prompt = default_system_prompt or ADAPTIVE_AGENT_DEFAULT

        # Per-user state. Training examples accumulate for the lifetime of the
        # agent: every training run re-fits a fresh adapter on the user's full
        # history, so a later round never discards what earlier rounds taught.
        self._active_user_id: str | None = None
        self._user_buffers: dict[str, list[SFTExample]] = {}
        self._user_untrained_counts: dict[str, int] = {}
        self._user_adapter_paths: dict[str, str] = {}
        self._user_adapter_versions: dict[str, int] = {}
        # (user key, adapter version, adapter path) -> vLLM lora_int_id.
        self._adapter_int_ids: dict[tuple[str, int, str], int] = {}

    @property
    def _active_key(self) -> str:
        return self._active_user_id if self._active_user_id is not None else "__global__"

    def set_active_user(self, user_id: str) -> None:
        """Switch active user context."""
        self._active_user_id = str(user_id)
        self._user_buffers.setdefault(self._active_key, [])

    def get_lora_request(self) -> object | None:
        """Return a vLLM LoRARequest for the active user's adapter, or None."""
        adapter_path = self._user_adapter_paths.get(self._active_key)
        if adapter_path and Path(adapter_path).exists() and _HAS_VLLM_LORA:
            # Each (user, version, path) gets its own id from the process-wide
            # counter, so vLLM reloads a retrained adapter and never serves one
            # agent's or user's cached adapter for another.
            version = self._user_adapter_versions.get(self._active_key, 0)
            adapter_key = (self._active_key, version, adapter_path)
            if adapter_key not in self._adapter_int_ids:
                self._adapter_int_ids[adapter_key] = next(_ADAPTER_INT_IDS)
            adapter_id = self._adapter_int_ids[adapter_key]
            lora_name = f"{self.name}_{self._active_key}_v{version}"
            return LoRARequest(lora_name, adapter_id, adapter_path)
        return None

    def prepare_messages(self, conversation_history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Build messages with system prompt."""
        messages = [{"role": "system", "content": self.base_system_prompt}]
        messages.extend(conversation_history)
        return messages

    def act(self, conversation_history: List[Dict[str, str]]) -> str:
        """Generate a response using the (possibly LoRA-adapted) model."""
        messages = self.prepare_messages(conversation_history)
        response = self.backend.send_message(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        content = response["content"]
        self._last_agent_output = content
        return content

    def act_batch(self, conversation_histories: List[List[Dict[str, str]]]) -> List[str]:
        """Batch generation."""
        all_messages = [self.prepare_messages(h) for h in conversation_histories]
        responses = self.backend.send_batch(
            batch_messages=all_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        results = [r["content"] for r in responses]
        if results:
            self._last_agent_output = results[-1]
        return results

    @staticmethod
    def build_training_prompt(
        conversation_history: List[Dict[str, str]],
        system_prompt: Optional[str],
    ) -> List[Dict[str, str]]:
        """Build a training prompt shaped like the evaluation prompt.

        Evaluation is single-turn, so the model is conditioned on the system
        prompt and the initial task request only. Training samples use the same
        two messages: intermediate feedback turns are dropped, and the system
        prompt is restored because ``prepare_messages`` adds one at inference
        time but the raw conversation history does not carry it.

        Args:
            conversation_history: Messages the completion was generated from.
            system_prompt: System prompt used for that generation. When None,
                a system message inside ``conversation_history`` is used.

        Returns:
            A two-message prompt: system message then initial task request.
        """
        if system_prompt is None:
            system_prompt = next(
                (m["content"] for m in conversation_history if m["role"] == "system"),
                None,
            )
        if system_prompt is None:
            raise ValueError(
                "Cannot build a training prompt without a system prompt. Pass it as "
                "metadata['system_prompt'] or include a system message in the "
                "conversation history."
            )
        initial_request = next(
            (m["content"] for m in conversation_history if m["role"] == "user"), None,
        )
        if initial_request is None:
            raise ValueError(
                "Cannot build a training prompt without an initial user request in "
                "the conversation history."
            )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": initial_request},
        ]

    def update(
        self,
        feedback: str,
        reward: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Buffer a training example from feedback."""
        agent_output = ""
        if metadata and "agent_output" in metadata:
            agent_output = metadata["agent_output"]
        elif self._last_agent_output:
            agent_output = self._last_agent_output

        if not agent_output:
            return

        prompt_messages = self.build_training_prompt(
            (metadata or {})["conversation_history"],
            (metadata or {}).get("system_prompt"),
        )
        example = SFTExample(
            prompt=prompt_messages,
            completion=agent_output,
            user_id=self._active_key,
            score=reward,
        )

        self._user_buffers.setdefault(self._active_key, []).append(example)
        self._user_untrained_counts[self._active_key] = (
            self._user_untrained_counts.get(self._active_key, 0) + 1
        )

        # Check if we should trigger training
        if self._user_untrained_counts[self._active_key] >= self.online_update_interval:
            self._train_lora(self._active_key)

    def update_batch(self, inputs: List[Dict[str, Any]]) -> None:
        """Batch update: buffer examples and trigger training when ready."""
        for item in inputs:
            if item.get("user_id") is not None:
                self.set_active_user(item["user_id"])
            self.update(
                feedback=item["feedback"],
                reward=item.get("reward"),
                metadata={
                    "agent_output": item.get("agent_output", ""),
                    "conversation_history": item["conversation_history"],
                    "system_prompt": item.get("system_prompt"),
                },
            )

    def _train_lora(self, user_key: str) -> None:
        """Run LoRA SFT training on all examples accumulated for a user.

        Each run fits a fresh adapter on the user's full accumulated history,
        so learning from earlier rounds is retained rather than overwritten by
        an adapter that only saw the most recent round.

        Args:
            user_key: User identifier key.
        """
        examples = self._user_buffers.get(user_key, [])
        if not examples:
            return

        # Filter by score if available
        scored = [e for e in examples if e.score is not None and e.score >= self.min_score_for_training]
        if not scored:
            logger.info(
                f"No examples meet min_score={self.min_score_for_training} for user '{user_key}', skipping training"
            )
            return

        logger.info(
            f"Training LoRA for user '{user_key}' with {len(scored)} of "
            f"{len(examples)} accumulated examples"
        )

        # Unload any existing adapter before training
        self.training_backend.unload_lora()

        adapter_path = run_lora_training(
            model=self.training_backend.model,
            tokenizer=self.training_backend.tokenizer,
            examples=scored,
            config=self.trainer_config,
            user_id=user_key,
        )

        self._user_adapter_paths[user_key] = adapter_path
        # Bump version so get_lora_request() produces a new adapter_id,
        # forcing vLLM to reload the updated adapter from disk instead of
        # serving a stale cached version.
        self._user_adapter_versions[user_key] = self._user_adapter_versions.get(user_key, 0) + 1
        logger.info(
            f"Adapter for '{user_key}' saved to {adapter_path} "
            f"(version {self._user_adapter_versions[user_key]})"
        )

        # Examples stay buffered for the next run; only the trigger counter
        # resets so the next training run waits for new data.
        self._user_untrained_counts[user_key] = 0

    def set_task_prompt(self, task_description: str) -> None:
        """Set base system prompt from task description."""
        self.base_system_prompt = agent_task_prompt(task_description)

    def reset(self) -> None:
        """Reset conversation state but keep adapters and buffers."""
        super().reset()
        self._last_agent_output = None

    def flush_training_buffers(self) -> None:
        """Train on any examples collected since the last training run.

        Call at end-of-round so examples are never left untrained when the
        count has not reached online_update_interval. Users with no new
        examples are skipped: re-fitting them on unchanged data would only
        repeat the previous run.
        """
        for user_key in list(self._user_buffers.keys()):
            untrained = self._user_untrained_counts.get(user_key, 0)
            if untrained:
                logger.info(
                    f"Flushing {untrained} new example(s) for user '{user_key}' "
                    f"({len(self._user_buffers[user_key])} accumulated in total)"
                )
                self._train_lora(user_key)

    def __repr__(self) -> str:
        n_adapters = len(self._user_adapter_paths)
        n_examples = sum(len(b) for b in self._user_buffers.values())
        n_untrained = sum(self._user_untrained_counts.values())
        return (
            f"LoRAPersonalizationAgent(name='{self.name}', "
            f"adapters={n_adapters}, examples={n_examples}, "
            f"untrained={n_untrained}, active_user='{self._active_user_id}')"
        )
