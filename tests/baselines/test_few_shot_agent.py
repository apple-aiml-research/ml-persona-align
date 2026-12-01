#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for FewShotExemplarAgent exemplar storage, filtering, and prompt inclusion.
"""
from persona_align.agents import FewShotExemplarAgent
from tests.baselines.conftest import MockLLMBackend, history


class TestFewShotExemplarAgent:
    """Test exemplar storage, threshold filtering, and prompt inclusion."""

    def test_stores_exemplar_above_threshold(self) -> None:
        backend = MockLLMBackend()
        agent = FewShotExemplarAgent(name="fs", llm_backend=backend, success_threshold=7.0)
        agent.set_active_user("u1")

        agent.update("good job", reward=8.0, metadata={"agent_output": "great text"})
        assert len(agent.exemplars) == 1
        assert agent.exemplars[0].agent_output == "great text"

    def test_rejects_exemplar_below_threshold(self) -> None:
        backend = MockLLMBackend()
        agent = FewShotExemplarAgent(name="fs", llm_backend=backend, success_threshold=7.0)
        agent.set_active_user("u1")

        agent.update("needs work", reward=5.0, metadata={"agent_output": "bad text"})
        assert len(agent.exemplars) == 0

    def test_rejects_when_no_reward(self) -> None:
        backend = MockLLMBackend()
        agent = FewShotExemplarAgent(name="fs", llm_backend=backend)
        agent.set_active_user("u1")

        agent.update("feedback", reward=None, metadata={"agent_output": "text"})
        assert len(agent.exemplars) == 0

    def test_exemplars_in_prompt(self) -> None:
        backend = MockLLMBackend()
        agent = FewShotExemplarAgent(name="fs", llm_backend=backend, success_threshold=0.5)
        agent.set_active_user("u1")
        agent.update("nice", reward=9.0, metadata={
            "agent_output": "Dear colleague, ...",
            "task_description": "write email",
        })

        msgs = agent.prepare_messages(history(("user", "write")))
        assert "EXAMPLES OF RESPONSES THIS USER LIKED" in msgs[0]["content"]
        assert "Dear colleague" in msgs[0]["content"]

    def test_exemplar_pruning_at_max(self) -> None:
        backend = MockLLMBackend()
        agent = FewShotExemplarAgent(
            name="fs", llm_backend=backend, success_threshold=0.0, max_exemplars=2,
        )
        agent.set_active_user("u1")

        for i in range(5):
            agent.update(f"fb{i}", reward=9.0, metadata={"agent_output": f"out{i}"})

        assert len(agent.exemplars) == 2
        assert agent.exemplars[-1].agent_output == "out4"

    def test_exemplar_truncation(self) -> None:
        backend = MockLLMBackend()
        agent = FewShotExemplarAgent(
            name="fs", llm_backend=backend, success_threshold=0.0, max_exemplar_length=10,
        )
        agent.set_active_user("u1")
        agent.update("fb", reward=9.0, metadata={"agent_output": "a" * 100})
        assert len(agent.exemplars[0].agent_output) == 10

    def test_per_user_exemplar_isolation(self) -> None:
        backend = MockLLMBackend()
        agent = FewShotExemplarAgent(name="fs", llm_backend=backend, success_threshold=0.0)

        agent.set_active_user("u1")
        agent.update("fb", reward=9.0, metadata={"agent_output": "u1 output"})

        agent.set_active_user("u2")
        assert len(agent.exemplars) == 0

    def test_act_tracks_last_output(self) -> None:
        backend = MockLLMBackend(response_content="generated text")
        agent = FewShotExemplarAgent(name="fs", llm_backend=backend)
        result = agent.act(history(("user", "hi")))
        assert result == "generated text"
        assert agent._last_agent_output == "generated text"

    def test_batch_update_stores_per_user(self) -> None:
        backend = MockLLMBackend()
        agent = FewShotExemplarAgent(name="fs", llm_backend=backend, success_threshold=0.5)

        agent.update_batch([
            {"feedback": "nice", "reward": 8.0, "agent_output": "u1 output",
             "user_id": "u1", "task_description": "task1"},
            {"feedback": "great", "reward": 9.0, "agent_output": "u2 output",
             "user_id": "u2", "task_description": "task2"},
        ])

        agent.set_active_user("u1")
        assert len(agent.exemplars) == 1

        agent.set_active_user("u2")
        assert len(agent.exemplars) == 1
