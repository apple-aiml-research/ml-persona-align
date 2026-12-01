#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
SFT-then-DPO personalization agent baseline.

Trains each user's LoRA adapter in two stages per training run: supervised
fine-tuning on the user's high-scoring completions, then DPO starting from that
adapter. The warm start gives DPO a policy that already matches the user's style
before preference optimization begins, and it makes the SFT policy the DPO
reference so the preference stage measures improvement over SFT rather than over
the base model.

Both stages refit from the user's full accumulated history on every run, matching
the single-stage agents.
"""
import logging
from dataclasses import replace
from pathlib import Path
from typing import List

from .registry import register_agent
from .dpo_personalization_agent import DPOPersonalizationAgent
from ..training.data_utils import SFTExample
from ..training.lora_trainer import run_lora_training
from ..training.dpo_trainer import run_dpo_training

logger = logging.getLogger(__name__)


@register_agent
class SFTThenDPOPersonalizationAgent(DPOPersonalizationAgent):
    """Agent that warm-starts each user's DPO adapter with SFT.

    Inherits everything from DPOPersonalizationAgent — buffering, one-shot
    training prompts, within-task pair extraction, adapter hot-swap — and only
    replaces the training step with a two-stage version.

    The SFT stage reuses the DPO buffer: each entry already holds the prompt,
    the completion and its score, which is exactly an ``SFTExample``. Entries
    scoring at least ``min_score_for_training`` form the SFT set, so no second
    buffer is needed.
    """

    def __init__(self, name: str = "SFTThenDPOPersonalizationAgent", **kwargs):
        super().__init__(name=name, **kwargs)
        # The SFT stage writes to a sibling directory so the two stages never
        # overwrite each other's adapter for the same user.
        self.sft_stage_config = replace(
            self.trainer_config,
            output_dir=str(Path(self.trainer_config.output_dir) / "sft_stage"),
        )

    def _sft_examples(self, user_key: str) -> List[SFTExample]:
        """Build the SFT set for a user from the accumulated scored buffer."""
        return [
            SFTExample(prompt=prompt, completion=completion,
                       user_id=user_key, score=score)
            for prompt, completion, score in self._user_scored_buffer.get(user_key, [])
            if score >= self.min_score_for_training
        ]

    def _train_dpo(self, user_key: str) -> None:
        """Run the SFT warm start, then DPO from the resulting adapter."""
        pairs = self._extract_pairs_from_buffer(user_key)
        if not pairs:
            logger.info(f"No DPO pairs extracted for user '{user_key}', skipping training")
            return

        examples = self._sft_examples(user_key)
        self.training_backend.unload_lora()

        sft_adapter_path = None
        if examples:
            logger.info(
                f"SFT warm start for user '{user_key}' with {len(examples)} of "
                f"{len(self._user_scored_buffer[user_key])} accumulated completions"
            )
            sft_adapter_path = run_lora_training(
                model=self.training_backend.model,
                tokenizer=self.training_backend.tokenizer,
                examples=examples,
                config=self.sft_stage_config,
                user_id=user_key,
            )
        else:
            logger.info(
                f"No completion meets min_score={self.min_score_for_training} for "
                f"user '{user_key}'; running DPO from the base model instead"
            )

        logger.info(
            f"DPO stage for user '{user_key}' with {len(pairs)} pairs "
            f"(warm start: {sft_adapter_path is not None})"
        )
        adapter_path = run_dpo_training(
            model=self.training_backend.model,
            tokenizer=self.training_backend.tokenizer,
            pairs=pairs,
            config=self.dpo_config,
            user_id=user_key,
            init_adapter_path=sft_adapter_path,
        )

        self._user_adapter_paths[user_key] = adapter_path
        self._user_adapter_versions[user_key] = self._user_adapter_versions.get(user_key, 0) + 1
        self._user_untrained_counts[user_key] = 0

    def __repr__(self) -> str:
        n_adapters = len(self._user_adapter_paths)
        n_completions = sum(len(b) for b in self._user_scored_buffer.values())
        n_untrained = sum(self._user_untrained_counts.values())
        return (
            f"SFTThenDPOPersonalizationAgent(name='{self.name}', "
            f"adapters={n_adapters}, completions={n_completions}, "
            f"untrained={n_untrained}, active_user='{self._active_user_id}')"
        )
