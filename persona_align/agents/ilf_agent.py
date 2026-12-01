#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
ILF (Imitation Learning from Language Feedback) with per-persona LoRA adapters.

Standard SFT here is self-distillation: the target is the agent's own generation, so training
can sharpen what the model already produces but cannot introduce anything it does not. The
proxy human's natural-language critique names what to change, yet that text is discarded --
only its effect on the score survives, roughly one bit per turn.

ILF closes that gap. On each turn the critique is used to *construct* the target: the model
rewrites its output to address the feedback, and that refinement becomes the supervised
completion. Training and evaluation both condition on the bare task, so the feedback shapes
what the model learns without ever appearing at inference. This is context distillation of the
critique rather than imitation of the agent's own first draft.

Everything except the choice of completion is inherited from LoRAPersonalizationAgent:
per-user adapters, accumulating buffers, refit-on-full-history, and the vLLM per-request LoRA
plumbing.

One example per task, not per turn
----------------------------------
``build_training_prompt`` reduces every turn of a conversation to the same two messages
(system prompt plus the initial request), because evaluation is single-turn. Buffering one
example per turn therefore produces several examples that share an identical prompt but carry
different completions -- a one-to-many mapping under a maximum-likelihood loss, which the model
can only resolve by hedging across all of them. With refit-on-full-history and multiple epochs
that conflict is reinforced every round, and averaging over several long, similar documents is
a known route to bland and repetitive text.

So examples are keyed by their prompt and superseded in place: each later turn replaces the
earlier example for that task, leaving exactly one target per (persona, task) -- the most
refined one, since it has the most feedback applied.
"""
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .registry import register_agent
from .lora_personalization_agent import LoRAPersonalizationAgent
from ..prompts import ilf_refinement_prompt
from ..training.data_utils import SFTExample

logger = logging.getLogger(__name__)



@register_agent
class ILFAgent(LoRAPersonalizationAgent):
    """Fine-tune per-persona LoRA adapters on feedback-derived refinements.

    Differs from :class:`LoRAPersonalizationAgent` in one respect: the SFT completion is a
    refinement generated from the user's critique, not the agent's own output.

    Args:
        name: Agent identifier.
        min_refinement_words: A refinement shorter than this is treated as a failed rewrite and
            the original output is used instead. 20 suits the current benchmark tasks (blog
            posts, product reviews, About Me pages); lower it for short-form tasks such as
            tweets or text messages.
        **kwargs: Forwarded to LoRAPersonalizationAgent.
    """

    # Sampling temperature for refinements. Set equal to the default generation temperature.
    REFINEMENT_TEMPERATURE = 0.7

    def __init__(
        self,
        name: str = "ILFAgent",
        min_refinement_words: int = 20,
        **kwargs: Any,
    ):
        # Every refinement is used: its score is the original draft's, so a score filter would
        # drop the turns where the critique carried the most information.
        kwargs.setdefault("min_score_for_training", -1.0)
        super().__init__(name=name, **kwargs)
        self.min_refinement_words = min_refinement_words
        # Counters so a run can be audited without re-reading the conversation logs.
        self.n_refined = 0
        self.n_refinement_fallbacks = 0
        self.n_superseded = 0
        # user key -> prompt fingerprint -> position in that user's buffer, so a later turn
        # replaces the earlier example for the same task instead of appending beside it.
        self._example_index: Dict[str, Dict[str, int]] = {}
        raw_log = os.environ.get("ILF_REFINEMENT_LOG", "").strip()
        self.refinement_log = Path(raw_log) if raw_log else None

    @staticmethod
    def _dup5(text: str) -> float:
        """Fraction of duplicate 5-grams, a measure of repetition."""
        words = text.split()
        if len(words) < 6:
            return 0.0
        grams = [tuple(words[i:i + 5]) for i in range(len(words) - 4)]
        return 1.0 - len(set(grams)) / len(grams)

    @staticmethod
    def _prompt_key(prompt_messages: List[Dict[str, str]]) -> str:
        """Fingerprint of a training prompt, identifying the (persona, task) it belongs to.

        Every turn of one conversation reduces to the same prompt, so equal fingerprints mean
        the same task. Hashed rather than kept verbatim to keep the index small.
        """
        blob = "\x00".join(
            f"{m.get('role', '')}\x01{m.get('content', '')}" for m in prompt_messages
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _log_refinements(
        self, items: List[Dict[str, Any]], results: List[Tuple[str, bool]]
    ) -> None:
        """Append one JSONL record per refinement. Never raises.

        Without this the training targets are invisible: they go from generation straight into
        the buffer, so a finished run can only be judged by its eval outputs.
        """
        if self.refinement_log is None:
            return
        try:
            self.refinement_log.parent.mkdir(parents=True, exist_ok=True)
            with self.refinement_log.open("a", encoding="utf-8") as fh:
                for item, (refinement, fell_back) in zip(items, results):
                    original = item.get("agent_output", "") or ""
                    fh.write(json.dumps({
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "user_id": item.get("user_id"),
                        "reward": item.get("reward"),
                        "fallback": fell_back,
                        "feedback": item.get("feedback", "") or "",
                        "original": original,
                        "refinement": refinement,
                        "words_original": len(original.split()),
                        "words_refinement": len(refinement.split()),
                        "dup5_original": round(self._dup5(original), 4),
                        "dup5_refinement": round(self._dup5(refinement), 4),
                    }, ensure_ascii=False) + "\n")
        except Exception:
            # Auditing must never be able to interrupt training.
            logger.exception("Could not write the ILF refinement log; continuing")

    def _task_description(self, conversation_history: List[Dict[str, str]]) -> str:
        """The initial user request, which is what the refinement must answer."""
        for msg in conversation_history or []:
            if msg.get("role") == "user":
                return str(msg.get("content", ""))
        return ""

    @staticmethod
    def _prior_feedback(
        conversation_history: List[Dict[str, str]] | None, latest: str
    ) -> List[str]:
        """Earlier critiques from this conversation, oldest first, excluding the latest.

        Every user turn after the opening request is a critique. Whether the runner has already
        appended the latest one to the history varies by call path, so it is de-duplicated off
        the end rather than assumed absent; passing it twice would tell the model the newest
        feedback is also old news.
        """
        user_turns = [
            str(m.get("content", ""))
            for m in (conversation_history or [])
            if m.get("role") == "user"
        ]
        priors = user_turns[1:]
        if priors and priors[-1].strip() == (latest or "").strip():
            priors = priors[:-1]
        return [p for p in priors if p.strip()]

    def _usable(self, refinement: str) -> bool:
        """Whether a refinement looks like a rewritten artifact rather than a failure."""
        return bool(refinement) and len(refinement.split()) >= self.min_refinement_words

    def _generate_refinements(
        self, items: List[Dict[str, Any]]
    ) -> List[Tuple[str, bool]]:
        """Batch-generate one refinement per item, falling back to the original output.

        Returns (text, fell_back) per item so the log can tell a real refinement apart from the
        original draft passed through unchanged.

        Batched in a single send_batch because the runner calls update_batch with every persona
        at once; refining them one at a time would serialise 100 generations per turn.
        """
        prompts: List[List[Dict[str, str]]] = []
        for item in items:
            history = item.get("conversation_history")
            latest = item.get("feedback", "") or ""
            prompts.append([{
                "role": "user",
                "content": ilf_refinement_prompt(
                    task_description=self._task_description(history),
                    current_draft=item.get("agent_output", "") or "",
                    latest_feedback=latest,
                    prior_feedback=self._prior_feedback(history, latest),
                ),
            }])

        if not prompts:
            return []
        try:
            responses = self.backend.send_batch(
                batch_messages=prompts,
                temperature=self.REFINEMENT_TEMPERATURE,
                max_tokens=self.max_tokens,
            )
        except Exception:
            # A refinement failure must not lose the round's training data, so fall back to
            # plain SFT on the original outputs for this batch.
            logger.exception("ILF refinement batch failed; falling back to original outputs")
            self.n_refinement_fallbacks += len(items)
            return [((item.get("agent_output", "") or ""), True) for item in items]

        out: List[Tuple[str, bool]] = []
        for item, resp in zip(items, responses):
            refinement = (resp or {}).get("content", "") or ""
            if self._usable(refinement):
                out.append((refinement, False))
                self.n_refined += 1
            else:
                logger.debug("Unusable refinement (%d words); keeping the original output",
                             len(refinement.split()))
                self.n_refinement_fallbacks += 1
                out.append(((item.get("agent_output", "") or ""), True))
        return out

    def update_batch(self, inputs: List[Dict[str, Any]]) -> None:
        """Buffer one refinement-targeted SFT example per item, then train when due.

        Overrides the parent so the completion is the refinement. The prompt still comes from
        the parent's build_training_prompt, which emits the two-message form matching the
        single-turn evaluation prompt, so the critique never reaches the trained model directly.
        """
        usable = [
            item for item in inputs
            if (item.get("agent_output") or "") and item.get("conversation_history")
        ]
        if not usable:
            return

        results = self._generate_refinements(usable)
        self._log_refinements(usable, results)

        for item, (refinement, _fell_back) in zip(usable, results):
            if item.get("user_id") is not None:
                self.set_active_user(item["user_id"])
            prompt_messages = self.build_training_prompt(
                item["conversation_history"], item.get("system_prompt")
            )
            key = self._active_key
            example = SFTExample(
                prompt=prompt_messages,
                completion=refinement,
                user_id=key,
                score=item.get("reward"),
            )
            # Supersede rather than append: this turn's refinement targets the same task as the
            # previous turn's, with more of the feedback applied. See the module docstring.
            buffer = self._user_buffers.setdefault(key, [])
            index = self._example_index.setdefault(key, {})
            prompt_key = self._prompt_key(prompt_messages)
            position = index.get(prompt_key)
            if position is None:
                index[prompt_key] = len(buffer)
                buffer.append(example)
            else:
                buffer[position] = example
                self.n_superseded += 1
            # Counted even when superseding, because the target changed and the adapter is now
            # stale: flush_training_buffers skips any user whose untrained count is zero.
            self._user_untrained_counts[key] = self._user_untrained_counts.get(key, 0) + 1
            if self._user_untrained_counts[key] >= self.online_update_interval:
                self._train_lora(key)

    def update(
        self,
        feedback: str,
        reward: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Single-item update, routed through the batch path so both share one code path."""
        meta = metadata or {}
        self.update_batch([{
            "feedback": feedback,
            "reward": reward,
            "agent_output": meta.get("agent_output", "") or self._last_agent_output or "",
            "conversation_history": meta.get("conversation_history"),
            "system_prompt": meta.get("system_prompt"),
            "user_id": self._active_user_id,
        }])

    def __repr__(self) -> str:
        return (
            f"ILFAgent(name='{self.name}', adapters={len(self._user_adapter_paths)}, "
            f"refined={self.n_refined}, fallbacks={self.n_refinement_fallbacks}, "
            f"superseded={self.n_superseded})"
        )
