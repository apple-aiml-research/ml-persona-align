#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for RAGPersonalizationAgent memory, retrieval, and prompt construction.
"""
import hashlib
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from persona_align.agents import RAGPersonalizationAgent
from tests.baselines.conftest import MockLLMBackend, history

_DIM = 32


def _deterministic_embed(texts: list[str] | str, **kwargs: object) -> np.ndarray:
    """Return L2-normalised embeddings derived from text content.

    Mirrors SentenceTransformer.encode() shape conventions:
    - single string -> shape (dim,)
    - list of strings -> shape (N, dim)

    Each text is hashed to a deterministic seed so embeddings are stable
    across runs.  Token-set hashing gives related texts correlated vectors,
    making the retrieval-relevance test meaningful.
    """
    scalar_input = isinstance(texts, str)
    if scalar_input:
        texts = [texts]
    vecs = []
    for text in texts:
        tokens = text.lower().split()
        seed_str = " ".join(sorted(set(tokens)))
        seed = int(hashlib.md5(seed_str.encode()).hexdigest(), 16) % (2**31)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(_DIM).astype(np.float32)
        v /= np.linalg.norm(v)
        vecs.append(v)
    result = np.array(vecs)  # shape (N, dim)
    if scalar_input:
        return result[0]  # shape (dim,) — matches SentenceTransformer behaviour
    return result


@pytest.fixture(autouse=True)
def mock_sentence_transformer() -> MagicMock:
    """Patch SentenceTransformer so no model download occurs during tests."""
    fake_model = MagicMock()
    fake_model.encode.side_effect = _deterministic_embed
    with patch(
        "persona_align.agents.rag_personalization_agent.SentenceTransformer",
        return_value=fake_model,
    ):
        yield fake_model


class TestRAGPersonalizationAgent:
    """Test memory storage, sentence-transformer retrieval, and prompt construction."""

    def test_stores_interactions(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend)
        agent.set_active_user("u1")

        agent.update("too verbose", metadata={"agent_output": "long text"})
        agent.update("good tone", metadata={"agent_output": "nice text"})

        assert len(agent.memory) == 2
        assert agent.memory[0]["feedback"] == "too verbose"
        assert agent._embedding_cache["u1"].shape[0] == 2

    def test_embedding_cache_grows_with_updates(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend)
        agent.set_active_user("u1")

        for i in range(4):
            agent.update(f"feedback {i}", metadata={"agent_output": f"output {i}"})

        assert agent._embedding_cache["u1"].shape[0] == 4

    def test_retrieval_returns_all_when_under_topk(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend, top_k=5)
        agent.set_active_user("u1")
        agent.update("fb1", metadata={"agent_output": "out1"})
        agent.update("fb2", metadata={"agent_output": "out2"})

        retrieved = agent._retrieve("anything")
        assert len(retrieved) == 2

    def test_retrieval_respects_topk(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend, top_k=2)
        agent.set_active_user("u1")
        for i in range(10):
            agent.update(f"feedback {i}", metadata={"agent_output": f"output {i}"})

        retrieved = agent._retrieve("feedback 5 output 5")
        assert len(retrieved) == 2

    def test_retrieval_relevance(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend, top_k=1)
        agent.set_active_user("u1")
        agent.update("use formal language", metadata={"agent_output": "formal draft"})
        agent.update("add bullet points to the list", metadata={"agent_output": "bullet list"})
        agent.update("include code examples in python", metadata={"agent_output": "python code sample"})

        retrieved = agent._retrieve("python code example")
        assert len(retrieved) == 1
        assert "python" in retrieved[0]["agent_output"].lower()

    def test_rag_context_in_system_prompt(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend)
        agent.set_active_user("u1")
        agent.update("be concise", metadata={"agent_output": "short text"})

        msgs = agent.prepare_messages(history(("user", "be concise please")))
        assert "RELEVANT PAST INTERACTIONS" in msgs[0]["content"]

    def test_empty_memory_no_rag_section(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend)
        agent.set_active_user("u1")

        msgs = agent.prepare_messages(history(("user", "hi")))
        assert "RELEVANT PAST INTERACTIONS" not in msgs[0]["content"]

    def test_memory_pruning_at_max_size(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend, max_memory_size=3)
        agent.set_active_user("u1")
        for i in range(5):
            agent.update(f"fb{i}", metadata={"agent_output": f"out{i}"})

        assert len(agent.memory) == 3
        assert agent.memory[0]["feedback"] == "fb2"

    def test_per_user_memory_isolation(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend)

        agent.set_active_user("u1")
        agent.update("u1 feedback", metadata={"agent_output": "u1 output"})

        agent.set_active_user("u2")
        assert len(agent.memory) == 0

    def test_reset_keeps_memory(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend)
        agent.set_active_user("u1")
        agent.update("fb", metadata={"agent_output": "out"})
        agent.reset()
        assert len(agent._user_memories["u1"]) == 1
        assert agent._last_agent_output is None
