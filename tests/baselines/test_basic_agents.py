#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for ZeroShotAgent, InstructionFollowingAgent, SummarizedFeedbackAgent,
BaseAgent, and LLMAgent shared behaviour.
"""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from persona_align.agents import (
    ZeroShotAgent,
    InstructionFollowingAgent,
    SummarizedFeedbackAgent,
)
from tests.baselines.conftest import MockLLMBackend, history
from persona_align.agents import RAGPersonalizationAgent

_DIM = 16


def _fake_embed(texts: list[str] | str, **kwargs: object) -> np.ndarray:
    if isinstance(texts, str):
        texts = [texts]
    rng = np.random.default_rng(abs(hash(texts[0])) % (2**31))
    vecs = np.array([rng.standard_normal(_DIM).astype(np.float32) for _ in texts])
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / norms
    return vecs[0] if len(texts) == 1 else vecs


@pytest.fixture(autouse=True)
def mock_sentence_transformer() -> MagicMock:
    """Patch SentenceTransformer so no model download occurs during tests."""
    fake_model = MagicMock()
    fake_model.encode.side_effect = _fake_embed
    with patch(
        "persona_align.agents.rag_personalization_agent.SentenceTransformer",
        return_value=fake_model,
    ):
        yield fake_model


class TestZeroShotAgent:
    """Test ZeroShotAgent prompt construction and feedback isolation."""

    def test_strips_all_feedback(self) -> None:
        backend = MockLLMBackend()
        agent = ZeroShotAgent(name="zs", llm_backend=backend)
        agent.set_system_prompt("You are helpful.")

        msgs = agent.prepare_messages(history(
            ("user", "Write me an email"),
            ("assistant", "Dear Sir, ..."),
            ("user", "Make it shorter"),
            ("assistant", "Hi, ..."),
            ("user", "Add a greeting"),
        ))

        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        assert msgs[1]["content"] == "Write me an email"

    def test_strips_assistant_turns(self) -> None:
        backend = MockLLMBackend()
        agent = ZeroShotAgent(name="zs", llm_backend=backend)

        msgs = agent.prepare_messages(history(
            ("user", "task description"),
            ("assistant", "attempt 1"),
            ("user", "feedback 1"),
        ))
        roles = [m["role"] for m in msgs]
        assert "assistant" not in roles

    def test_no_system_prompt(self) -> None:
        backend = MockLLMBackend()
        agent = ZeroShotAgent(name="zs", llm_backend=backend)
        agent.system_prompt = None

        msgs = agent.prepare_messages(history(("user", "hello")))
        assert len(msgs) == 1
        assert msgs[0]["content"] == "hello"

    def test_update_is_noop(self) -> None:
        backend = MockLLMBackend()
        agent = ZeroShotAgent(name="zs", llm_backend=backend)
        agent.update("feedback", reward=0.8, metadata={"agent_output": "x"})


class TestInstructionFollowingAgent:
    """Test persona prompt construction, per-user personas, task interplay."""

    def test_persona_prompt_includes_styles(self) -> None:
        backend = MockLLMBackend()
        agent = InstructionFollowingAgent(name="if", llm_backend=backend)
        agent.set_active_user_persona("alice", {
            "persona_background": "Alice is a writer",
            "human_to_human_writing_styles": ["formal", "verbose"],
        })

        msgs = agent.prepare_messages(history(("user", "write a letter")))
        system = msgs[0]["content"]
        assert "Alice is a writer" in system
        assert "formal" in system
        assert "verbose" in system

    def test_multi_user_persona_isolation(self) -> None:
        backend = MockLLMBackend()
        agent = InstructionFollowingAgent(name="if", llm_backend=backend)
        agent.set_active_user_persona("alice", {
            "persona_background": "Alice is formal",
            "human_to_human_writing_styles": ["formal"],
        })
        agent.set_active_user_persona("bob", {
            "persona_background": "Bob is casual",
            "human_to_human_writing_styles": ["casual"],
        })

        agent.set_active_user("alice")
        msgs = agent.prepare_messages(history(("user", "hi")))
        assert "Alice is formal" in msgs[0]["content"]

        agent.set_active_user("bob")
        msgs = agent.prepare_messages(history(("user", "hi")))
        assert "Bob is casual" in msgs[0]["content"]

    def test_task_prompt_preserved_across_user_switch(self) -> None:
        backend = MockLLMBackend()
        agent = InstructionFollowingAgent(name="if", llm_backend=backend)
        agent.set_active_user_persona("alice", {
            "persona_background": "Alice",
            "human_to_human_writing_styles": ["formal"],
        })
        agent.set_task_prompt("Write an email")

        msgs = agent.prepare_messages(history(("user", "go")))
        assert "Write an email" in msgs[0]["content"]

        agent.set_active_user("alice")
        msgs = agent.prepare_messages(history(("user", "go")))
        assert "Write an email" in msgs[0]["content"]

    def test_update_is_noop(self) -> None:
        backend = MockLLMBackend()
        agent = InstructionFollowingAgent(name="if", llm_backend=backend)
        agent.update("do better", reward=0.3)


class TestSummarizedFeedbackAgent:
    """Test feedback accumulation and summarization triggering."""

    def test_accumulates_feedback(self) -> None:
        backend = MockLLMBackend(response_content="user likes concise")
        agent = SummarizedFeedbackAgent(
            name="sf", llm_backend=backend, summarize_every_k=3
        )
        agent.set_active_user("u1")

        agent.update("too verbose")
        agent.update("use bullet points")
        assert len(agent._user_feedbacks["u1"]) == 2
        assert agent._user_summaries["u1"] == ""

    def test_triggers_summarization_at_k(self) -> None:
        backend = MockLLMBackend(response_content="User prefers concise bullet points")
        agent = SummarizedFeedbackAgent(
            name="sf", llm_backend=backend, summarize_every_k=2
        )
        agent.set_active_user("u1")

        agent.update("too verbose")
        agent.update("use bullets")

        assert agent._user_summaries["u1"] == "User prefers concise bullet points"
        assert len(backend.send_message_calls) == 1

    def test_summary_included_in_prompt(self) -> None:
        backend = MockLLMBackend(response_content="summary text")
        agent = SummarizedFeedbackAgent(
            name="sf", llm_backend=backend, summarize_every_k=1
        )
        agent.set_active_user("u1")
        agent.update("be concise")

        msgs = agent.prepare_messages(history(("user", "write something")))
        system_prompt = msgs[0]["content"]
        assert "USER PREFERENCE PROFILE" in system_prompt
        assert "summary text" in system_prompt

    def test_no_summary_clean_prompt(self) -> None:
        backend = MockLLMBackend()
        agent = SummarizedFeedbackAgent(
            name="sf", llm_backend=backend, summarize_every_k=5
        )
        agent.set_active_user("u1")

        msgs = agent.prepare_messages(history(("user", "hi")))
        assert "USER PREFERENCE PROFILE" not in msgs[0]["content"]

    def test_per_user_isolation(self) -> None:
        backend = MockLLMBackend(response_content="summary")
        agent = SummarizedFeedbackAgent(
            name="sf", llm_backend=backend, summarize_every_k=1
        )

        agent.set_active_user("u1")
        agent.update("formal tone")

        agent.set_active_user("u2")
        assert agent._user_feedbacks.get("u2", []) == []
        assert agent._user_summaries.get("u2", "") == ""

    def test_reset_keeps_summaries(self) -> None:
        backend = MockLLMBackend(response_content="saved summary")
        agent = SummarizedFeedbackAgent(
            name="sf", llm_backend=backend, summarize_every_k=1
        )
        agent.set_active_user("u1")
        agent.update("be concise")

        agent.reset()
        assert agent._user_summaries["u1"] == "saved summary"
        assert agent._last_agent_output is None

    def test_act_tracks_last_output(self) -> None:
        backend = MockLLMBackend(response_content="hello world")
        agent = SummarizedFeedbackAgent(name="sf", llm_backend=backend)
        result = agent.act(history(("user", "hi")))
        assert result == "hello world"
        assert agent._last_agent_output == "hello world"

    def test_act_batch_tracks_last_output(self) -> None:
        backend = MockLLMBackend(send_batch_responses=[
            {"role": "assistant", "content": "resp1"},
            {"role": "assistant", "content": "resp2"},
        ])
        agent = SummarizedFeedbackAgent(name="sf", llm_backend=backend)
        results = agent.act_batch([
            history(("user", "a")),
            history(("user", "b")),
        ])
        assert results == ["resp1", "resp2"]
        assert agent._last_agent_output == "resp2"


class TestBaseAgentBehavior:
    """Test shared base agent functionality."""

    def test_reset_clears_history_and_done(self) -> None:
        backend = MockLLMBackend()
        agent = ZeroShotAgent(name="zs", llm_backend=backend)
        agent.conversation_history = [{"role": "user", "content": "hi"}]
        agent._is_done = True

        agent.reset()
        assert agent.conversation_history == []
        assert not agent._is_done

    def test_mark_done(self) -> None:
        backend = MockLLMBackend()
        agent = ZeroShotAgent(name="zs", llm_backend=backend)
        assert not agent.is_done()
        agent.mark_done()
        assert agent.is_done()

    def test_set_system_prompt(self) -> None:
        backend = MockLLMBackend()
        agent = ZeroShotAgent(name="zs", llm_backend=backend)
        agent.set_system_prompt("custom prompt")
        assert agent.system_prompt == "custom prompt"

    def test_set_task_prompt(self) -> None:
        backend = MockLLMBackend()
        agent = ZeroShotAgent(name="zs", llm_backend=backend)
        agent.set_task_prompt("Write a story")
        assert "Write a story" in agent.system_prompt

    def test_add_to_history(self) -> None:
        backend = MockLLMBackend()
        agent = ZeroShotAgent(name="zs", llm_backend=backend)
        agent.add_to_history("user", "hello")
        assert len(agent.conversation_history) == 1
        assert agent.conversation_history[0] == {"role": "user", "content": "hello"}

    def test_to_dict(self) -> None:
        backend = MockLLMBackend()
        agent = ZeroShotAgent(name="zs", llm_backend=backend)
        d = agent.to_dict()
        assert d["name"] == "zs"
        assert d["type"] == "ZeroShotAgent"


class TestLLMAgentAct:
    """Test LLMAgent act and act_batch."""

    def test_act_sends_system_plus_history(self) -> None:
        backend = MockLLMBackend(response_content="response")
        agent = ZeroShotAgent(name="zs", llm_backend=backend)
        agent.set_system_prompt("sys")

        result = agent.act(history(("user", "task")))
        assert result == "response"
        assert len(backend.send_message_calls) == 1
        sent = backend.send_message_calls[0]["messages"]
        assert sent[0]["role"] == "system"

    def test_act_batch(self) -> None:
        backend = MockLLMBackend(send_batch_responses=[
            {"content": "r1"}, {"content": "r2"},
        ])
        agent = ZeroShotAgent(name="zs", llm_backend=backend)
        results = agent.act_batch([
            history(("user", "a")),
            history(("user", "b")),
        ])
        assert results == ["r1", "r2"]


class TestActiveKeyPattern:
    """Test _active_key defaults and set_active_user."""

    def test_default_global_key(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend)
        assert agent._active_key == "__global__"

    def test_set_active_user_changes_key(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend)
        agent.set_active_user("alice")
        assert agent._active_key == "alice"

    def test_set_active_user_initializes_state(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend)
        agent.set_active_user("newuser")
        assert "newuser" in agent._user_memories
        assert agent._user_memories["newuser"] == []
