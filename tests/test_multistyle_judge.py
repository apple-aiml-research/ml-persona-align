#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for parse_multi_scores utility, MultiStyleJudge, and BestOfNAgent persona passthrough.
"""
from typing import Any
from unittest.mock import MagicMock, call

import pytest

from persona_align.metrics.proxy_human_metrics import MultiStyleJudge, parse_multi_scores
from persona_align.style_taxonomy import ALL_STYLES, bucket_score, DEGREE_SCORE_MATRIX
from persona_align.agents.best_of_n_agent import BestOfNAgent


def _make_output(scores: dict[str, float]) -> str:
    """Build a fake LLM response string with style lines."""
    lines = []
    for _, name, _ in ALL_STYLES:
        score = scores.get(name, 0)
        lines.append(f"{name}: {score}")
    return "\n".join(lines)


def test_parse_multi_scores_all_styles() -> None:
    """Well-formed output with scores returns all styles present in ALL_STYLES."""
    expected = {name: float(i % 11) for i, (_, name, _) in enumerate(ALL_STYLES)}
    text = _make_output(expected)
    result = parse_multi_scores(text)
    assert len(result) == len(ALL_STYLES)
    for _, name, _ in ALL_STYLES:
        assert name in result
        assert result[name] == expected[name]


def test_parse_multi_scores_partial_output() -> None:
    """When some styles are missing from the output, only present styles appear in result."""
    partial_scores = {"Informational": 7.0, "Casual": 3.0}
    text = "Informational: 7\nCasual: 3\n"
    result = parse_multi_scores(text)
    assert "Informational" in result
    assert result["Informational"] == 7.0
    assert "Casual" in result
    assert result["Casual"] == 3.0
    # Missing styles should not appear
    assert "Narrative" not in result
    assert "Analytical" not in result


def test_parse_multi_scores_handles_decimal_scores() -> None:
    """Decimal score values like 7.5 are parsed and preserved correctly."""
    text = "Informational: 7.5\nCasual: 3.2\n"
    result = parse_multi_scores(text)
    assert result["Informational"] == pytest.approx(7.5)
    assert result["Casual"] == pytest.approx(3.2)


def test_parse_multi_scores_clamps_to_0_10() -> None:
    """Scores above 10 are clamped to 10.0; scores of 0 map to 0.0."""
    text = "Informational: 15\nCasual: 0\n"
    result = parse_multi_scores(text)
    assert result["Informational"] == 10.0
    assert result["Casual"] == 0.0


# ── MultiStyleJudge tests ─────────────────────────────────────────────────────

# Persona fixture: 4 target axes map to specific style names.
_TARGET_STYLES: dict[str, str] = {
    "Linguistic": "Informational",
    "Psycholinguistic": "Analytical",
    "Stylometric": "Casual",
    "Emotional Valence": "Neutral",
}

_STYLE_DEGREES: dict[str, str] = {
    "Informational": "extreme",
    "Analytical": "moderate",
    "Casual": "extreme",
    # Neutral has no degree
}

_PERSONA: dict[str, Any] = {
    "name": "test_user",
    "_metadata": {
        "writing_style_values": _TARGET_STYLES,
        "style_degrees": _STYLE_DEGREES,
    },
}


def _make_mock_backend(raw_responses: list[str]) -> MagicMock:
    """Return a mock LLMBackend whose send_batch returns the given texts as plain-text results."""
    backend = MagicMock()
    backend.send_batch.return_value = [
        {"role": "assistant", "content": text} for text in raw_responses
    ]
    return backend


def _canned_llm_response(style_scores: dict[str, float]) -> str:
    """Build a canned LLM response string containing StyleName: <score> lines."""
    return "\n".join(f"{name}: {score}" for name, score in style_scores.items())


def test_multistyle_judge_returns_aggregate_score() -> None:
    """evaluate_response_batch returns degree-aware aggregate score."""
    style_scores = {
        "Informational": 8.0,  # extreme target, very_present -> 1.0
        "Analytical": 5.0,     # moderate target, semi_present -> 1.0
        "Casual": 4.0,         # extreme target, semi_present -> 0.5
        "Neutral": 2.0,        # no degree, raw / 10 -> 0.2
    }
    raw = _canned_llm_response(style_scores)
    backend = _make_mock_backend([raw])

    judge = MultiStyleJudge(backend=backend, temperature=0.3)
    inputs = [{"response": "some text", "persona": _PERSONA}]
    results = judge.evaluate_response_batch(inputs)

    # (1.0 + 0.75 + 0.75 + 1.0) / 4 * 10 = 8.75
    expected_score = (1.0 + 0.75 + 0.75 + 1.0) / 4 * 10.0
    assert len(results) == 1
    assert results[0]["score"] == pytest.approx(expected_score)


def test_multistyle_judge_stores_all_style_scores() -> None:
    """evaluate_response_batch stores the full per-style dict in 'style_scores'."""
    style_scores = {
        "Informational": 7.0,
        "Analytical": 5.0,
        "Casual": 3.0,
        "Neutral": 9.0,
    }
    raw = _canned_llm_response(style_scores)
    backend = _make_mock_backend([raw])

    judge = MultiStyleJudge(backend=backend, temperature=0.3)
    inputs = [{"response": "some text", "persona": _PERSONA}]
    results = judge.evaluate_response_batch(inputs)

    stored = results[0]["style_scores"]
    for name, expected in style_scores.items():
        assert stored[name] == pytest.approx(expected)


def test_multistyle_judge_handles_missing_target_styles() -> None:
    """When LLM omits a target style, its contribution is 0.0."""
    # Only two of the four target styles appear in the response.
    partial_raw = "Informational: 8.0\nAnalytical: 4.0\n"
    backend = _make_mock_backend([partial_raw])

    judge = MultiStyleJudge(backend=backend, temperature=0.3)
    inputs = [{"response": "some text", "persona": _PERSONA}]
    results = judge.evaluate_response_batch(inputs)

    # Informational=8 (extreme, very_present->1.0), Analytical=4 (moderate, semi_present->1.0)
    # Casual=0 (extreme, not_present->0.0), Neutral=0 (no degree, 0/10->0.0)
    expected_score = (1.0 + 1.0 + 0.0 + 0.0) / 4 * 10.0
    assert results[0]["score"] == pytest.approx(expected_score)


def test_multistyle_judge_no_structured_output() -> None:
    """send_batch must be called WITHOUT a response_format argument."""
    raw = _canned_llm_response({"Informational": 5.0})
    backend = _make_mock_backend([raw])

    judge = MultiStyleJudge(backend=backend, temperature=0.0)
    inputs = [{"response": "hello", "persona": _PERSONA}]
    judge.evaluate_response_batch(inputs)

    # Verify send_batch was called exactly once with no response_format kwarg.
    assert backend.send_batch.call_count == 1
    _, kwargs = backend.send_batch.call_args
    assert "response_format" not in kwargs


# ── bucket_score and degree scoring tests ────────────────────────────────────

def test_bucket_score_not_present() -> None:
    assert bucket_score(0.0) == "not_present"
    assert bucket_score(3.0) == "not_present"

def test_bucket_score_semi_present() -> None:
    assert bucket_score(3.1) == "semi_present"
    assert bucket_score(6.0) == "semi_present"

def test_bucket_score_very_present() -> None:
    assert bucket_score(6.1) == "very_present"
    assert bucket_score(10.0) == "very_present"

def test_moderate_penalizes_very_present() -> None:
    """A moderate target should score lower when the style is very present vs semi present."""
    assert DEGREE_SCORE_MATRIX[("moderate", "semi_present")] > DEGREE_SCORE_MATRIX[("moderate", "very_present")]

def test_extreme_penalizes_semi_present() -> None:
    """An extreme target should score lower when the style is only semi present vs very present."""
    assert DEGREE_SCORE_MATRIX[("extreme", "very_present")] > DEGREE_SCORE_MATRIX[("extreme", "semi_present")]


# ── BestOfNAgent persona passthrough tests ────────────────────────────────────

def test_best_of_n_passes_persona_to_scorer() -> None:
    """scoring_inputs passed to evaluate_response_batch contain 'persona' key
    with the full persona dict including _metadata.writing_style_values."""

    persona: dict[str, Any] = {
        "name": "test_user",
        "_metadata": {
            "writing_style_values": _TARGET_STYLES,
            "style_degrees": _STYLE_DEGREES,
        },
    }

    # Mock backend returns two candidates (n_candidates=2)
    gen_backend = MagicMock()
    gen_backend.send_batch.return_value = [
        {"content": "candidate A"},
        {"content": "candidate B"},
    ]

    scorer = MagicMock(spec=MultiStyleJudge)
    scorer.evaluate_response_batch.return_value = [
        {"score": 7.0},
        {"score": 5.0},
    ]

    agent = BestOfNAgent(
        llm_backend=gen_backend,
        scorer=scorer,
        n_candidates=2,
    )
    agent.set_active_user_persona("u1", persona)

    agent.act([{"role": "user", "content": "Write something."}])

    assert scorer.evaluate_response_batch.call_count == 1
    scoring_inputs = scorer.evaluate_response_batch.call_args[0][0]

    # Each scoring input must carry the full persona dict
    for inp in scoring_inputs:
        assert "persona" in inp
        assert inp["persona"]["_metadata"]["writing_style_values"] == _TARGET_STYLES
