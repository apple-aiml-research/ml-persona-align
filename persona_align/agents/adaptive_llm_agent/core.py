#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
AdaptiveLLMAgent: learns from feedback via LLM-based preference extraction and consolidation.
"""
import json
from typing import Any  # Any required: heterogeneous dicts for LLM messages and batch inputs

from .consolidation import AdaptiveConsolidation
from .persistence import AdaptiveLearningPersistence
from .types import ExtractedPreferences, LearnedPreference
from ..base_agent import BaseAgent
from ..registry import register_agent
from ...llm_utils import LLMBackend
from ...prompts import (
    ADAPTIVE_AGENT_DEFAULT,
    PREFERENCE_EXTRACTION_SYSTEM,
    preference_extraction_prompt,
    agent_task_prompt,
)


@register_agent
class AdaptiveLLMAgent(AdaptiveConsolidation, AdaptiveLearningPersistence, BaseAgent):
    """LLM agent that learns from feedback using LLM-based preference extraction.

    This agent:
    - Uses an LLM to extract structured preferences from user feedback
    - Categorizes preferences (style, format, content, tone, things to avoid)
    - Consolidates preferences every ``consolidate_every_k`` updates to merge
      duplicates, resolve contradictions, and generalize task-specific items
    - Incorporates learned preferences into its system prompt

    Example:
        >>> from persona_align.llm_utils import OpenAIBackend
        >>>
        >>> backend = OpenAIBackend(model="gpt-4o-mini")
        >>> agent = AdaptiveLLMAgent("adaptive", backend)
        >>>
        >>> response = agent.act(conversation_history)
        >>> agent.update("Please be more concise and casual")
        >>> response2 = agent.act(next_history)
    """

    def __init__(
        self,
        name: str = "AdaptiveLLMAgent",
        llm_backend: LLMBackend | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = 1000,
        default_system_prompt: str | None = None,
        max_preferences_per_category: int = 3,
        consolidate_every_k: int = 3,
        **kwargs: Any,  # Any required: forwarded to BaseAgent config
    ):
        """Initialize adaptive LLM agent.

        Args:
            name: Agent identifier
            llm_backend: LLM backend instance (OpenAIBackend or VLLMBackend)
            temperature: Sampling temperature for generation
            max_tokens: Maximum tokens in response
            default_system_prompt: Base system prompt (before learned additions)
            max_preferences_per_category: Max preferences per category hint for consolidation
            consolidate_every_k: Trigger LLM consolidation every k updates per user
            **kwargs: Additional config
        """
        if llm_backend is None:
            raise ValueError("llm_backend is required for AdaptiveLLMAgent")

        super().__init__(name=name, config=kwargs)

        self.backend = llm_backend
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_preferences_per_category = max_preferences_per_category
        self.consolidate_every_k = consolidate_every_k
        self.response_format: type[ExtractedPreferences] | None = None

        self._user_preferences: dict[str, list[LearnedPreference]] = {}
        self._user_update_counts: dict[str, int] = {}
        self._active_user_id: str | None = None
        self._last_agent_output: str | None = None

        if default_system_prompt:
            self.base_system_prompt = default_system_prompt
        else:
            self.base_system_prompt = ADAPTIVE_AGENT_DEFAULT

    @property
    def _active_key(self) -> str:
        """Key used to look up the active user's state in the per-user dicts."""
        return self._active_user_id if self._active_user_id is not None else "__global__"

    @property
    def learned_preferences(self) -> list[LearnedPreference]:
        return self._user_preferences.get(self._active_key, [])

    @learned_preferences.setter
    def learned_preferences(self, value: list[LearnedPreference]) -> None:
        self._user_preferences[self._active_key] = value

    @property
    def _update_count(self) -> int:
        return self._user_update_counts.get(self._active_key, 0)

    @_update_count.setter
    def _update_count(self, value: int) -> None:
        self._user_update_counts[self._active_key] = value

    def set_active_user(self, user_id: str) -> None:
        """Switch the agent's active user context.

        Args:
            user_id: Identifier for the user (e.g. persona_id or name).
        """
        self._active_user_id = str(user_id)
        self._user_preferences.setdefault(self._active_key, [])
        self._user_update_counts.setdefault(self._active_key, 0)

    def prepare_messages(self, conversation_history: list[dict[str, str]]) -> list[dict[str, str]]:
        """Build messages with learned preferences included in system prompt."""
        system_prompt = self.base_system_prompt
        preference_addition = self._format_preferences_for_prompt()
        if preference_addition:
            system_prompt += preference_addition
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        messages.extend(conversation_history)
        return messages

    # Any required: metadata values vary (str, list, conversation history, etc.)
    def update(
        self,
        feedback: str,
        reward: float | None = None,
        metadata: "dict[str, Any] | None" = None,
    ) -> None:
        """Update agent with feedback (single-item convenience wrapper)."""
        agent_output = ""
        if metadata is not None and "agent_output" in metadata:
            agent_output = metadata["agent_output"]
        elif self._last_agent_output is not None:
            agent_output = self._last_agent_output

        item: dict[str, Any] = {  # Any required: batch item values vary (str, float, list, None)
            "feedback": feedback,
            "agent_output": agent_output,
            "reward": reward,
        }
        if metadata:
            for key in ("conversation_history", "user_id"):
                if key in metadata:
                    item[key] = metadata[key]

        self.update_batch([item])

    # Any required: batch item values vary (str, float, list, None)
    def update_batch(self, inputs: "list[dict[str, Any]]") -> None:
        """Batch update learning from multiple feedback items.

        Args:
            inputs: List of dicts with keys:
                - ``feedback``: User feedback text.
                - ``agent_output``: Agent response that triggered the feedback.
                - ``user_id``: User identifier for per-user learning (optional).
                - ``reward``: Reward signal.
        """
        if not inputs:
            return

        messages_batch = [
            [
                {"role": "system", "content": PREFERENCE_EXTRACTION_SYSTEM},
                {"role": "user", "content": preference_extraction_prompt(
                    item["agent_output"], item["feedback"]
                )},
            ]
            for item in inputs
        ]

        responses = self.backend.send_batch(
            batch_messages=messages_batch,
            temperature=0.3,
            max_tokens=1024,
            response_format=ExtractedPreferences,
        )

        users_needing_consolidation: set[str] = set()
        for item, response in zip(inputs, responses):
            if item.get("user_id") is not None:
                self.set_active_user(item["user_id"])
            self._update_count += 1
            if self._update_count % self.consolidate_every_k == 0:
                users_needing_consolidation.add(self._active_key)
            extracted = ExtractedPreferences(**response)
            self._add_preferences(extracted, item["feedback"], item["reward"])

        self._run_consolidation(users_needing_consolidation)

    def act(self, conversation_history: list[dict[str, str]]) -> str:
        """Generate response using LLM with learned preferences."""
        messages = self.prepare_messages(conversation_history)

        kwargs: dict[str, Any] = {}  # Any required: send_message kwargs vary by backend
        if self.response_format is not None:
            kwargs["response_format"] = self.response_format

        response = self.backend.send_message(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **kwargs,
        )

        if self.response_format is not None:
            content = json.dumps(response)
            self._last_agent_output = content
            return content

        content = response["content"]
        self._last_agent_output = content
        return content

    def act_batch(self, conversation_histories: list[list[dict[str, str]]]) -> list[str]:
        """Generate responses for multiple conversations (batch mode)."""
        all_messages = [self.prepare_messages(history) for history in conversation_histories]
        responses = self.backend.send_batch(
            batch_messages=all_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        results = [r["content"] for r in responses]
        if results:
            self._last_agent_output = results[-1]
        return results

    def set_task_prompt(self, task_description: str) -> None:
        """Set system prompt based on task description."""
        self.base_system_prompt = agent_task_prompt(task_description)

    def reset(self) -> None:
        """Reset agent state for a new conversation."""
        super().reset()
        self._last_agent_output = None
        # Note: learned_preferences are NOT reset — they persist across conversations

    def __repr__(self) -> str:
        backend_type = self.backend.__class__.__name__
        num_users = len(self._user_preferences)
        active_prefs = len(self.learned_preferences)
        return (
            f"AdaptiveLLMAgent(name='{self.name}', "
            f"backend={backend_type}, "
            f"users={num_users}, "
            f"active_user='{self._active_user_id}', "
            f"active_preferences={active_prefs})"
        )
