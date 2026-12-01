#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Context-compacting agent: accumulates raw conversation history across
conversations and periodically compacts it into a concise memory summary.
"""
import logging

from .registry import register_agent
from .llm_agent import LLMAgent
from ..llm_utils import LLMBackend
from ..prompts import (
    MEMORY_COMPACTION_SYSTEM,
    memory_compaction_prompt,
)

logger = logging.getLogger(__name__)


@register_agent
class ContextCompactingAgent(LLMAgent):
    """LLMAgent that remembers past conversations via compaction.

    Stores raw conversation histories per user. After every ``compact_every``
    conversations, calls the LLM to distill accumulated history into a compact
    memory summary. Both compacted memory and any pending raw conversations
    are included in the system prompt for future interactions.
    """

    def __init__(
        self,
        name: str = "ContextCompactingAgent",
        llm_backend: LLMBackend | None = None,
        compact_every: int = 2,
        temperature: float = 0.7,
        max_tokens: int | None = 1000,
        default_system_prompt: str | None = None,
        **kwargs,
    ):
        super().__init__(
            name=name,
            llm_backend=llm_backend,
            temperature=temperature,
            max_tokens=max_tokens,
            default_system_prompt=default_system_prompt,
            **kwargs,
        )
        self.compact_every = compact_every
        self._user_memories: dict[str, str] = {}
        self._user_raw_histories: dict[str, list[list[dict[str, str]]]] = {}
        self._active_user_id: str | None = None

    @property
    def _active_key(self) -> str:
        return self._active_user_id if self._active_user_id is not None else "__global__"

    def set_active_user(self, user_id: str) -> None:
        self._active_user_id = str(user_id)

    def prepare_messages(self, conversation_history: list[dict[str, str]]) -> list[dict[str, str]]:
        prompt = self._build_system_prompt()
        messages = [{"role": "system", "content": prompt}]
        messages.extend(conversation_history)
        return messages

    def _build_system_prompt(self) -> str:
        memory = self._user_memories.get(self._active_key, "")
        raw = self._user_raw_histories.get(self._active_key, [])
        parts = [self.system_prompt]
        if memory:
            parts.append(f"\nMEMORY OF PAST INTERACTIONS WITH THIS USER:\n{memory}")
        if raw:
            formatted = self._format_raw_histories(raw)
            parts.append(f"\nRECENT CONVERSATIONS WITH THIS USER:\n{formatted}")
        return "\n".join(parts)

    def _format_raw_histories(self, histories: list[list[dict[str, str]]]) -> str:
        sections = []
        for i, convo in enumerate(histories, 1):
            turns = []
            for msg in convo:
                if msg["role"] == "system":
                    continue
                label = "User" if msg["role"] == "user" else "Assistant"
                turns.append(f"  {label}: {msg['content']}")
            sections.append(f"Conversation {i}:\n" + "\n".join(turns))
        return "\n\n".join(sections)

    def act(self, conversation_history: list[dict[str, str]]) -> str:
        messages = self.prepare_messages(conversation_history)

        kwargs = {}
        if self.response_format is not None:
            kwargs["response_format"] = self.response_format

        response = self.backend.send_message(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **kwargs,
        )

        if isinstance(response, dict):
            return response["content"]
        return str(response)

    def act_batch(self, conversation_histories: list[list[dict[str, str]]]) -> list[str]:
        all_messages = [self.prepare_messages(h) for h in conversation_histories]
        responses = self.backend.send_batch(
            batch_messages=all_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return [r["content"] if isinstance(r, dict) else str(r) for r in responses]

    def update(
        self,
        feedback: str,
        reward: float | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        conversation_history = (metadata or {}).get("conversation_history")
        if not conversation_history:
            return

        key = self._active_key
        self._user_raw_histories.setdefault(key, []).append(
            list(conversation_history)
        )

        if len(self._user_raw_histories[key]) >= self.compact_every:
            self._compact(key)

    def update_batch(self, inputs: list[dict[str, object]]) -> None:
        for item in inputs:
            if item.get("user_id") is not None:
                self.set_active_user(item["user_id"])
            self.update(
                feedback=item["feedback"],
                reward=item.get("reward"),
                metadata={
                    "agent_output": item.get("agent_output", ""),
                    "conversation_history": item.get("conversation_history"),
                },
            )

    def _compact(self, user_key: str) -> None:
        raw = self._user_raw_histories.get(user_key, [])
        if not raw:
            return

        existing_memory = self._user_memories.get(user_key, "")
        text_to_compact = ""
        if existing_memory:
            text_to_compact += f"PREVIOUS MEMORY:\n{existing_memory}\n\n"
        text_to_compact += self._format_raw_histories(raw)

        messages = [
            {"role": "system", "content": MEMORY_COMPACTION_SYSTEM},
            {"role": "user", "content": memory_compaction_prompt(text_to_compact)},
        ]

        response = self.backend.send_message(
            messages=messages, temperature=0.3, max_tokens=500,
        )

        compacted = response["content"] if isinstance(response, dict) else str(response)
        self._user_memories[user_key] = compacted
        self._user_raw_histories[user_key] = []

        logger.info(
            f"Compacted memory for user '{user_key}': "
            f"{len(raw)} conversations -> {len(compacted)} chars"
        )

    def __repr__(self) -> str:
        backend_type = self.backend.__class__.__name__
        n_users = len(self._user_memories)
        n_raw = sum(len(v) for v in self._user_raw_histories.values())
        return (
            f"ContextCompactingAgent(name='{self.name}', "
            f"backend={backend_type}, "
            f"users_with_memory={n_users}, "
            f"pending_raw={n_raw})"
        )
