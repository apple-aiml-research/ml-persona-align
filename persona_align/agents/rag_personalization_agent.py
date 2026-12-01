#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
RAG-based personalization agent using sentence-transformer retrieval.

Stores all past (feedback, agent_output) pairs per user and retrieves
the top-K most relevant past interactions at generation time using
cosine similarity over sentence embeddings.
"""
import numpy as np

from .base_agent import BaseAgent
from .registry import register_agent
from ..llm_utils import LLMBackend
from ..prompts import ADAPTIVE_AGENT_DEFAULT, agent_task_prompt, rag_context_prompt

try:
    from sentence_transformers import SentenceTransformer
    _HAS_SENTENCE_TRANSFORMERS = True
except Exception:
    # ImportError if the package is missing; also RuntimeError/OSError when
    # transitive torchcodec cannot load (e.g. libnvrtc.so.13 vs torch+cu128).
    _HAS_SENTENCE_TRANSFORMERS = False


@register_agent
class RAGPersonalizationAgent(BaseAgent):
    """Agent that retrieves relevant past interactions for personalization.

    Maintains a per-user memory of (feedback, agent_output) pairs and a
    parallel cache of sentence embeddings. At generation time, retrieves
    the top-K most relevant past interactions using cosine similarity over
    embeddings from a SentenceTransformer model.
    """

    def __init__(
        self,
        name: str = "RAGPersonalizationAgent",
        llm_backend: LLMBackend | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = 1000,
        default_system_prompt: str | None = None,
        top_k: int = 3,
        max_memory_size: int = 50,
        query_window: int = 3,
        **kwargs,
    ):
        """Initialize RAG personalization agent.

        Args:
            name: Agent identifier
            llm_backend: LLM backend instance
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            default_system_prompt: Base system prompt
            top_k: Number of past interactions to retrieve
            max_memory_size: Maximum stored interactions per user
            **kwargs: Additional config forwarded to BaseAgent
        """
        if llm_backend is None:
            raise ValueError("llm_backend is required for RAGPersonalizationAgent")
        if not _HAS_SENTENCE_TRANSFORMERS:
            raise ImportError(
                "sentence-transformers is required for RAGPersonalizationAgent. "
                "Install it with: pip install sentence-transformers"
            )

        super().__init__(name=name, config=kwargs)
        self.backend = llm_backend
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.max_memory_size = max_memory_size
        self.query_window = query_window
        self.base_system_prompt = default_system_prompt or ADAPTIVE_AGENT_DEFAULT

        self._encoder: SentenceTransformer = SentenceTransformer("all-mpnet-base-v2")
        self._user_memories: dict[str, list[dict[str, str]]] = {}
        self._embedding_cache: dict[str, np.ndarray] = {}
        self._active_user_id: str | None = None
        self._last_agent_output: str | None = None

    @property
    def _active_key(self) -> str:
        return self._active_user_id if self._active_user_id is not None else "__global__"

    @property
    def memory(self) -> list[dict[str, str]]:
        return self._user_memories.get(self._active_key, [])

    def set_active_user(self, user_id: str) -> None:
        """Switch active user context."""
        self._active_user_id = str(user_id)
        self._user_memories.setdefault(self._active_key, [])

    def _memory_text(self, memory: dict[str, str]) -> str:
        return f"{memory['feedback']} {memory['agent_output']}"

    def _retrieve(self, query: str) -> list[dict[str, str]]:
        """Retrieve the top-K most relevant past interactions.

        Args:
            query: Current conversation context to match against

        Returns:
            List of relevant (feedback, agent_output) dicts
        """
        memories = self.memory
        if not memories:
            return []

        if len(memories) <= self.top_k:
            return list(memories)

        cache = self._embedding_cache.get(self._active_key)
        if cache is None or cache.shape[0] != len(memories):
            texts = [self._memory_text(m) for m in memories]
            cache = self._encoder.encode(texts, convert_to_numpy=True)
            self._embedding_cache[self._active_key] = cache

        query_emb = self._encoder.encode(query, convert_to_numpy=True)

        # Cosine similarity: dot product of L2-normalized vectors
        cache_norms = np.linalg.norm(cache, axis=1, keepdims=True)
        query_norm = np.linalg.norm(query_emb)
        similarities = np.dot(cache / cache_norms, query_emb / query_norm)

        top_indices = similarities.argsort()[-self.top_k:][::-1]
        return [memories[i] for i in top_indices]

    def prepare_messages(
        self, conversation_history: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        """Build messages with retrieved past interactions in the system prompt."""
        prompt = self.base_system_prompt

        query_parts = [msg.get("content", "") for msg in conversation_history[-self.query_window:]]
        query = " ".join(query_parts)

        retrieved = self._retrieve(query)
        rag_addition = rag_context_prompt(retrieved)
        if rag_addition:
            prompt += rag_addition

        messages: list[dict[str, str]] = [{"role": "system", "content": prompt}]
        messages.extend(conversation_history)
        return messages

    def act(self, conversation_history: list[dict[str, str]]) -> str:
        """Generate response using LLM with retrieved context."""
        messages = self.prepare_messages(conversation_history)
        response = self.backend.send_message(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        content = response["content"]
        self._last_agent_output = content
        return content

    def act_batch(self, conversation_histories: list[list[dict[str, str]]]) -> list[str]:
        """Batch generation with per-conversation retrieval."""
        all_messages = [self.prepare_messages(h) for h in conversation_histories]
        responses = self.backend.send_batch(
            batch_messages=all_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        results = [r["content"] for r in responses]
        if results:
            self._last_agent_output = results[-1]
        return results

    def update(
        self,
        feedback: str,
        reward: float | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        """Store feedback-output pair in memory and encode into embedding cache."""
        agent_output = ""
        if metadata and "agent_output" in metadata:
            agent_output = str(metadata["agent_output"])
        elif self._last_agent_output:
            agent_output = self._last_agent_output

        memory_entry: dict[str, str] = {"feedback": feedback, "agent_output": agent_output}
        self._user_memories.setdefault(self._active_key, []).append(memory_entry)

        # Encode and append to cache
        new_emb: np.ndarray = self._encoder.encode(
            self._memory_text(memory_entry), convert_to_numpy=True
        )
        new_emb = new_emb[np.newaxis, :]  # shape (1, dim)
        if self._active_key in self._embedding_cache:
            self._embedding_cache[self._active_key] = np.concatenate(
                [self._embedding_cache[self._active_key], new_emb], axis=0
            )
        else:
            self._embedding_cache[self._active_key] = new_emb

        # Prune memory and cache in sync
        if len(self._user_memories[self._active_key]) > self.max_memory_size:
            self._user_memories[self._active_key] = (
                self._user_memories[self._active_key][-self.max_memory_size:]
            )
            self._embedding_cache[self._active_key] = (
                self._embedding_cache[self._active_key][-self.max_memory_size:]
            )

    def update_batch(self, inputs: list[dict[str, object]]) -> None:
        """Batch update: store all feedback-output pairs with encoded embeddings."""
        for item in inputs:
            if item.get("user_id") is not None:
                self.set_active_user(str(item["user_id"]))
            self.update(
                feedback=str(item["feedback"]),
                reward=float(item["reward"]) if item.get("reward") is not None else None,
                metadata={"agent_output": item["agent_output"]},
            )

    def set_task_prompt(self, task_description: str) -> None:
        """Set base system prompt from task description."""
        self.base_system_prompt = agent_task_prompt(task_description)

    def reset(self) -> None:
        """Reset conversation state but keep memory."""
        super().reset()
        self._last_agent_output = None

    def __repr__(self) -> str:
        backend_type = self.backend.__class__.__name__
        mem_size = len(self.memory)
        return (
            f"RAGPersonalizationAgent(name='{self.name}', "
            f"backend={backend_type}, "
            f"memory_size={mem_size}, top_k={self.top_k})"
        )
