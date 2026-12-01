#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for BestOfNAgent candidate generation, scoring, and selection.
"""
import pytest

from persona_align.agents import BestOfNAgent
from tests.baselines.conftest import MockLLMBackend, MockMultiStyleJudge, history


class TestBestOfNAgent:
    """Test candidate generation, scoring, and selection."""

    def test_selects_best_candidate(self) -> None:
        backend = MockLLMBackend(send_batch_responses=[
            {"role": "assistant", "content": "candidate A"},
            {"role": "assistant", "content": "candidate B"},
            {"role": "assistant", "content": "candidate C"},
        ])
        scorer = MockMultiStyleJudge(scores=[0.3, 0.9, 0.5])

        agent = BestOfNAgent(name="bon", llm_backend=backend, scorer=scorer, n_candidates=3)
        result = agent.act(history(("user", "write something")))
        assert result == "candidate B"
        assert agent._last_agent_output == "candidate B"

    def test_generates_n_candidates(self) -> None:
        backend = MockLLMBackend()
        scorer = MockMultiStyleJudge(scores=[0.5])
        agent = BestOfNAgent(name="bon", llm_backend=backend, scorer=scorer, n_candidates=5)
        agent.act(history(("user", "hi")))

        assert len(backend.send_batch_calls) == 1
        assert len(backend.send_batch_calls[0]["batch_messages"]) == 5

    def test_persona_style_preferences_passed_to_scorer(self) -> None:
        backend = MockLLMBackend()
        scorer = MockMultiStyleJudge(scores=[0.5])
        agent = BestOfNAgent(name="bon", llm_backend=backend, scorer=scorer, n_candidates=1)
        persona = {"human_to_human_writing_styles": ["formal", "verbose"]}
        agent.set_active_user_persona("alice", persona)

        agent.act(history(("user", "write")))

        inputs = scorer.evaluate_calls[0]["inputs"]
        assert inputs[0]["persona"] == persona

    def test_feedback_accumulation(self) -> None:
        backend = MockLLMBackend()
        scorer = MockMultiStyleJudge()
        agent = BestOfNAgent(name="bon", llm_backend=backend, scorer=scorer, n_candidates=1)
        agent.set_active_user("u1")

        agent.update("too formal")
        agent.update("much better")
        assert len(agent._user_feedback["u1"]) == 2

    def test_feedback_capped_at_20(self) -> None:
        backend = MockLLMBackend()
        scorer = MockMultiStyleJudge()
        agent = BestOfNAgent(name="bon", llm_backend=backend, scorer=scorer, n_candidates=1)
        agent.set_active_user("u1")

        for i in range(25):
            agent.update(f"feedback {i}")
        assert len(agent._user_feedback["u1"]) == 20

    def test_requires_backend(self) -> None:
        with pytest.raises(ValueError, match="llm_backend is required"):
            BestOfNAgent(name="bon", scorer=MockMultiStyleJudge())

    def test_requires_scorer(self) -> None:
        with pytest.raises(ValueError, match="scorer"):
            BestOfNAgent(name="bon", llm_backend=MockLLMBackend())
