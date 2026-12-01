#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
DPO personalization agent baseline.

Inherits from LoRAPersonalizationAgent, sharing the HF backend, per-user
state management, and LoRA hot-swap logic. Overrides the training method
to use DPO loss instead of SFT.
"""
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from .registry import register_agent
from .lora_personalization_agent import LoRAPersonalizationAgent
from ..llm_utils import LLMBackend
from ..llm_utils.hf_backend import HFTransformersBackend
from ..training.data_utils import DPOPair, select_dpo_pair
from ..training.dpo_trainer import DPOTrainerConfig, run_dpo_training
from ..training.lora_trainer import LoRATrainerConfig

logger = logging.getLogger(__name__)


@register_agent
class DPOPersonalizationAgent(LoRAPersonalizationAgent):
    """Agent that trains per-user LoRA adapters using DPO.

    Collects scored (prompt, completion) pairs per user. Within each task, the
    best- and worst-scoring attempts become a preference pair (chosen and
    rejected). Pairs never cross task boundaries, so chosen and rejected always
    answer the same prompt.

    Inherits from LoRAPersonalizationAgent:
    - HF backend management
    - Per-user LoRA adapter hot-swap
    - ``act()`` / ``prepare_messages()`` / ``set_active_user()``
    - One-shot training prompt construction

    Only overrides ``update()`` / ``update_batch()`` (to accumulate scored
    completions) and replaces ``_train_lora()`` with ``_train_dpo()``.

    Args:
        name: Agent identifier.
        hf_backend: HFTransformersBackend instance.
        dpo_config: DPO training configuration.
        trainer_config: LoRA trainer config (used only for adapter output dir).
        online_update_interval: Trigger training every N new examples.
        min_score_gap: Minimum score difference to form a DPO pair, on the
            0-10 judge scale.
        min_chosen_mean_fraction: The chosen attempt must be at least this
            fraction of the task's mean attempt length.
        temperature: Sampling temperature for generation.
        max_tokens: Max new tokens for generation.
        default_system_prompt: Base system prompt.
    """

    def __init__(
        self,
        name: str = "DPOPersonalizationAgent",
        llm_backend: LLMBackend | None = None,
        hf_backend: HFTransformersBackend | None = None,
        dpo_config: DPOTrainerConfig | None = None,
        trainer_config: LoRATrainerConfig | None = None,
        online_update_interval: int = 10,
        min_score_gap: float = 1.0,
        min_chosen_mean_fraction: float = 0.5,
        temperature: float = 0.7,
        max_tokens: int | None = 1000,
        default_system_prompt: str | None = None,
        **kwargs,
    ):
        super().__init__(
            name=name,
            llm_backend=llm_backend,
            hf_backend=hf_backend,
            trainer_config=trainer_config,
            online_update_interval=online_update_interval,
            temperature=temperature,
            max_tokens=max_tokens,
            default_system_prompt=default_system_prompt,
            **kwargs,
        )
        if dpo_config is None:
            self.dpo_config = DPOTrainerConfig(output_dir=self.trainer_config.output_dir)
        else:
            self.dpo_config = replace(
                dpo_config, output_dir=str(Path(dpo_config.output_dir) / name),
            )
        self.min_score_gap = min_score_gap
        self.min_chosen_mean_fraction = min_chosen_mean_fraction

        # DPO needs scored completions to form preference pairs. Entries
        # accumulate for the lifetime of the agent so each training run sees
        # every pair the user has produced so far.
        # Buffer format: list of (prompt_messages, completion, score) per user.
        self._user_scored_buffer: Dict[str, List[tuple]] = {}

    def update(
        self,
        feedback: str,
        reward: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Buffer a scored completion for DPO pair extraction."""
        agent_output = ""
        if metadata and "agent_output" in metadata:
            agent_output = metadata["agent_output"]
        elif hasattr(self, "_last_agent_output") and self._last_agent_output:
            agent_output = self._last_agent_output

        if not agent_output or reward is None:
            return

        prompt_messages = self.build_training_prompt(
            (metadata or {})["conversation_history"],
            (metadata or {}).get("system_prompt"),
        )

        self._user_scored_buffer.setdefault(self._active_key, []).append(
            (prompt_messages, agent_output, float(reward))
        )
        self._user_untrained_counts[self._active_key] = (
            self._user_untrained_counts.get(self._active_key, 0) + 1
        )

        # Check if we should trigger training
        if self._user_untrained_counts[self._active_key] >= self.online_update_interval:
            self._train_dpo(self._active_key)

    def update_batch(self, inputs: List[Dict[str, Any]]) -> None:
        """Batch update: accumulate scored completions, trigger DPO when ready."""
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

    def _extract_pairs_from_buffer(self, user_key: str) -> list[DPOPair]:
        """Extract DPO preference pairs from the scored buffer.

        Entries are grouped by prompt, so a group holds every attempt the agent
        made at one task; each group contributes at most one pair (see
        ``select_dpo_pair``). Grouping keeps chosen and rejected conditioned on
        the same prompt even though the buffer spans many tasks and rounds.

        Args:
            user_key: User identifier key.

        Returns:
            list of DPOPair instances.
        """
        buffer = self._user_scored_buffer.get(user_key, [])
        pairs: list[DPOPair] = []

        grouped: dict[tuple, list[tuple]] = {}
        for prompt_messages, content, score in buffer:
            key = tuple((m["role"], m["content"]) for m in prompt_messages)
            grouped.setdefault(key, []).append((prompt_messages, content, score))

        for attempts in grouped.values():
            if len(attempts) < 2:
                continue
            task_prompt = attempts[0][0]
            for content_a, score_a, content_b, score_b in select_dpo_pair(
                attempts, self.min_score_gap, self.min_chosen_mean_fraction,
            ):
                    chosen, rejected = content_b, content_a
                    chosen_score, rejected_score = score_b, score_a

                    pairs.append(DPOPair(
                        prompt=task_prompt,
                        chosen=chosen,
                        rejected=rejected,
                        user_id=user_key,
                        chosen_score=chosen_score,
                        rejected_score=rejected_score,
                    ))

        return pairs

    def _train_dpo(self, user_key: str) -> None:
        """Run DPO training on all preference pairs accumulated for a user.

        Each run fits a fresh adapter on the user's full pair history, so
        preferences learned in earlier rounds survive later rounds.
        """
        pairs = self._extract_pairs_from_buffer(user_key)
        if not pairs:
            logger.info(f"No DPO pairs extracted for user '{user_key}', skipping training")
            return

        logger.info(
            f"Training DPO for user '{user_key}' with {len(pairs)} pairs from "
            f"{len(self._user_scored_buffer[user_key])} accumulated completions"
        )

        # Unload any existing adapter before training
        self.training_backend.unload_lora()

        adapter_path = run_dpo_training(
            model=self.training_backend.model,
            tokenizer=self.training_backend.tokenizer,
            pairs=pairs,
            config=self.dpo_config,
            user_id=user_key,
        )

        self._user_adapter_paths[user_key] = adapter_path
        self._user_adapter_versions[user_key] = self._user_adapter_versions.get(user_key, 0) + 1

        # Completions stay buffered for the next run; only the trigger counter
        # resets so the next training run waits for new data.
        self._user_untrained_counts[user_key] = 0

    # Override the parent's _train_lora to use DPO instead
    def _train_lora(self, user_key: str) -> None:
        """Redirect to DPO training."""
        self._train_dpo(user_key)

    def flush_training_buffers(self) -> None:
        """Train on any completions collected since the last training run.

        The parent implementation walks ``_user_buffers`` (SFT), but this agent
        accumulates into ``_user_scored_buffer`` instead. Without this override
        the DPO buffer is never flushed between training rounds.
        """
        for user_key in list(self._user_scored_buffer.keys()):
            untrained = self._user_untrained_counts.get(user_key, 0)
            if untrained:
                logger.info(
                    f"Flushing {untrained} new DPO completion(s) for user "
                    f"'{user_key}' ({len(self._user_scored_buffer[user_key])} "
                    f"accumulated in total)"
                )
                self._train_dpo(user_key)

    def __repr__(self) -> str:
        n_adapters = len(self._user_adapter_paths)
        n_completions = sum(len(b) for b in self._user_scored_buffer.values())
        n_untrained = sum(self._user_untrained_counts.values())
        return (
            f"DPOPersonalizationAgent(name='{self.name}', "
            f"adapters={n_adapters}, completions={n_completions}, "
            f"untrained={n_untrained}, active_user='{self._active_user_id}')"
        )
