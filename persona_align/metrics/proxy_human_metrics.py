#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Metrics for evaluating how human-like proxy human responses are.
"""
import math
import re
from typing import Any

from ..llm_utils import LLMBackend
from ..prompts import multi_style_scoring_prompt
from ..style_taxonomy import ALL_STYLES, NO_DEGREE_STYLES, STYLE_OPTIONS

_InputDict = dict[str, Any]
_ResultDict = dict[str, Any]


def parse_multi_scores(text: str) -> dict[str, float]:
    """Parse per-style scores from a multi-style judge response.

    Scans `text` for lines ``StyleName: <score>`` and returns a dict mapping
    each style name to its score. Only styles in `style_taxonomy.ALL_STYLES`
    will be returned, missing styles default to 0.

    Args:
        text: Raw LLM response expected to contain one score line per style.

    Returns:
        Mapping of style name to score in the range ``[0.0, 10.0]``.
    """
    scores: dict[str, float] = {}
    for _, name, _ in ALL_STYLES:
        pattern = rf'{re.escape(name)}[:\s]+(\d+(?:\.\d+)?)'
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            scores[name] = min(10.0, max(0.0, float(match.group(1))))
    return scores


class MultiStyleJudge:
    """LLM judge that scores agent responses across all 20 writing style dimensions.

    Uses :func:`~persona_align.prompts.multi_style_scoring_prompt` and plain
    text output (no structured-output schema) to rate every style defined in
    :data:`~persona_align.style_taxonomy.STYLE_OPTIONS`.

    The aggregate ``score`` per input is the satisfaction score (paper Appendix I.3): each target
    style's detected prevalence is compared with the persona's preferred degree, with an
    exponential penalty when a competing style on the same axis scores higher.

    Example::

        judge = MultiStyleJudge(backend)
        results = judge.evaluate_response_batch([
            {
                "response": "Here is your summary...",
                "persona": persona_dict,
            }
        ])
        print(results[0]["score"], results[0]["style_scores"])
    """

    # Strength of the penalty when a competing style on the same axis outscores the target.
    DOMINANCE_LAMBDA = 0.3

    def __init__(self, backend: LLMBackend, temperature: float = 0.3) -> None:
        """Initialise the judge.

        Args:
            backend: LLM backend to use for evaluation.
            temperature: Sampling temperature (lower = more deterministic).
        """
        self.backend = backend
        self.temperature = temperature

    def _apply_dominance_penalty(
        self, base: float, axis: str, name: str, raw_score: float, style_scores: dict[str, float]
    ) -> float:
        """Apply exponential dominance penalty when a competitor style scores higher."""
        other_styles = [s for s in STYLE_OPTIONS.get(axis, {}) if s != name]
        other_scores = [style_scores.get(s, 0.0) for s in other_styles]
        max_competitor = max(other_scores) if other_scores else 0.0
        gap = max(0.0, max_competitor - raw_score)
        return base * math.exp(-self.DOMINANCE_LAMBDA * gap)

    def _aggregate_score(
        self,
        style_scores: dict[str, float],
        target_style_values: dict[str, str],
        style_degrees: dict[str, str],
    ) -> float:
        """Aggregate the per-style scores into the 0-10 satisfaction score."""
        return self._score_degree_only_updated(style_scores, target_style_values, style_degrees)

    # Degree scoring: bucket each style score, then look up how well it matches the target degree
    _UPDATED_PREVALENCE_MAP: dict[str, float] = {
        "not_present": 0.0,
        "moderate": 0.5,
        "extreme": 2.0,
    }

    _UPDATED_DEGREE_LOOKUP: dict[tuple[float, float], float] = {
        (0.0, 0.0): 1.0,   (0.0, 0.5): 0.5,   (0.0, 2.0): 0.0,
        (0.5, 0.0): 0.5,   (0.5, 0.5): 1.0,    (0.5, 2.0): 0.75,
        (2.0, 0.0): 0.0,   (2.0, 0.5): 0.75,   (2.0, 2.0): 1.0,
    }

    @staticmethod
    def _bucket_score_updated(raw_score: float) -> str:
        """Bucket a raw style score: 0=not_present, 1-4=moderate, 5-10=extreme."""
        if raw_score < 0.5:
            return "not_present"
        elif raw_score <= 4.0:
            return "moderate"
        else:
            return "extreme"

    def _score_degree_only_updated(
        self,
        style_scores: dict[str, float],
        target_style_values: dict[str, str],
        style_degrees: dict[str, str],
    ) -> float:
        """Degree matching with a prevalence lookup, times a dominance penalty.

        The penalty is exp(-DOMINANCE_LAMBDA * max(0, max_competitor - target_score)) over the
        competing styles on the target's axis.
        """

        score_parts: list[float] = []
        for axis, name in target_style_values.items():
            raw_score = style_scores.get(name, 0.0)
            degree = style_degrees.get(name)
            if degree is None or name in NO_DEGREE_STYLES:
                observed_bucket = self._bucket_score_updated(raw_score)
                base = 1.0 if observed_bucket in ("moderate", "extreme") else 0.0
            else:
                observed_bucket = self._bucket_score_updated(raw_score)
                observed_prev = self._UPDATED_PREVALENCE_MAP[observed_bucket]
                target_prev = self._UPDATED_PREVALENCE_MAP.get(degree, 0.0)
                base = self._UPDATED_DEGREE_LOOKUP.get((target_prev, observed_prev), 0.0)

            base = self._apply_dominance_penalty(base, axis, name, raw_score, style_scores)

            score_parts.append(base)
        if not score_parts:
            return 0.0
        return (sum(score_parts) / len(score_parts)) * 10.0

    def evaluate_response_batch(
        self,
        inputs: list[_InputDict],
    ) -> list[_ResultDict]:
        """Batch score agent responses for multi-style fit.

        Args:
            inputs: List of dicts with keys:
                - ``response``: Agent response text.
                - ``persona``: Persona dict containing
                  ``_metadata.writing_style_values`` (axis → style name map).

        Returns:
            List of result dicts with:
                - ``score`` (float): Satisfaction score (0–10).
                - ``style_scores`` (dict[str, float]): Full per-style score map.
        """
        messages_batch = [
            [{"role": "user", "content": multi_style_scoring_prompt(item["response"])}]
            for item in inputs
        ]
        raw_responses = self.backend.send_batch(
            batch_messages=messages_batch,
            temperature=self.temperature,
        )

        results: list[_ResultDict] = []
        for item, raw in zip(inputs, raw_responses):
            text = raw["content"]
            style_scores = parse_multi_scores(text)

            target_style_values: dict[str, str] = (
                item["persona"]["_metadata"]["writing_style_values"]
            )
            style_degrees: dict[str, str] = (
                item["persona"]["_metadata"].get("style_degrees") or {}
            )

            aggregate_score = self._aggregate_score(
                style_scores, target_style_values, style_degrees
            )

            results.append({
                "score": aggregate_score,
                "style_scores": style_scores,
                "reasoning": "",
                "confidence": 0.0,
                "justification": "",
            })

        return results
