#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
LLM-as-Judge utilities for scoring outputs.
"""
import re
import typing as t
from typing import Dict, Any, Optional, Tuple

from .llm_client import LLMBackend
from .structured_output import ScoringResponse
from ..prompts import (
    judge_scoring_prompt,
)


class LLMJudge:
    """LLM-as-Judge for scoring outputs.

    All methods route through send_batch so every LLM call is batched.
    Single-item convenience methods (score, compare, etc.) delegate to
    their *_batch counterparts with a one-element list.
    """

    def __init__(self, backend: LLMBackend):
        self.backend = backend

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score(
        self,
        target_text: str,
        criteria: str,
        context: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
        max_score: float = 10.0,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """Score target_text against criteria."""
        return self.score_batch(
            [{"target_text": target_text, "criteria": criteria, "context": context,
              "min_score": min_score, "max_score": max_score}],
            temperature=temperature,
        )[0]

    def score_batch(
        self,
        inputs: t.List[Dict[str, Any]],
        temperature: float = 0.7,
    ) -> t.List[Dict[str, Any]]:
        """Batch-score multiple texts.

        Args:
            inputs: List of dicts with keys ``target_text``, ``criteria``,
                ``context`` (optional), ``min_score`` (optional, default 0.0),
                ``max_score`` (optional, default 10.0).
            temperature: Sampling temperature.

        Returns:
            List of dicts with ``score``, ``reasoning``, ``justification``,
            ``confidence``.
        """
        messages_batch = [
            [{"role": "user", "content": judge_scoring_prompt(
                item["target_text"], item["criteria"], item.get("context"),
                item.get("min_score", 0.0), item.get("max_score", 10.0),
            )}]
            for item in inputs
        ]
        return self.backend.send_batch(
            batch_messages=messages_batch,
            temperature=temperature,
            response_format=ScoringResponse,
        )
