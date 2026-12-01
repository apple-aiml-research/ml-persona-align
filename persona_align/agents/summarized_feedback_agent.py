#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Summarized feedback agent that builds a running user profile from feedback.

Uses the LLM to periodically summarize all feedback received into a concise
natural-language user profile appended to the system prompt. A simpler,
unstructured alternative to AdaptiveLLMAgent's categorical extraction.
"""
from .base_agent import BaseAgent
from .registry import register_agent
from ..llm_utils import LLMBackend
from ..prompts import (
    ADAPTIVE_AGENT_DEFAULT,
    INCREMENTAL_SUMMARIZATION_SYSTEM,
    incremental_summarization_prompt,
    agent_task_prompt,
)


@register_agent
class SummarizedFeedbackAgent(BaseAgent):
    """Agent that summarizes feedback into a natural-language user profile.

    Periodically uses the LLM to condense accumulated feedback into
    a concise paragraph describing the user's preferences. This summary
    is appended to the system prompt for generation. Summarization is
    incremental: only new feedback since the last summary is passed to
    the LLM, along with the existing summary, preventing signal dilution.
    """

    def __init__(
        self,
        name: str = "SummarizedFeedbackAgent",
        llm_backend: LLMBackend | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = 1000,
        default_system_prompt: str | None = None,
        summarize_every_k: int = 3,
        **kwargs,
    ):
        """Initialize summarized feedback agent.

        Args:
            name: Agent identifier
            llm_backend: LLM backend instance
            temperature: Sampling temperature for generation
            max_tokens: Maximum tokens in response
            default_system_prompt: Base system prompt
            summarize_every_k: Re-summarize after every K new feedback items
            **kwargs: Additional config
        """
        if llm_backend is None:
            raise ValueError("llm_backend is required for SummarizedFeedbackAgent")

        super().__init__(name=name, config=kwargs)
        self.backend = llm_backend
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.summarize_every_k = summarize_every_k
        self.base_system_prompt = default_system_prompt or ADAPTIVE_AGENT_DEFAULT

        self._user_feedbacks: dict[str, list[str]] = {}
        self._user_summaries: dict[str, str] = {}
        self._user_feedback_counts_at_last_summary: dict[str, int] = {}
        self._active_user_id: str | None = None
        self._last_agent_output: str | None = None

    @property
    def _active_key(self) -> str:
        return self._active_user_id if self._active_user_id is not None else "__global__"

    def set_active_user(self, user_id: str) -> None:
        """Switch active user context."""
        self._active_user_id = str(user_id)
        self._user_feedbacks.setdefault(self._active_key, [])
        self._user_summaries.setdefault(self._active_key, "")
        self._user_feedback_counts_at_last_summary.setdefault(self._active_key, 0)

    def _needs_resummarize(self) -> bool:
        """Check whether accumulated feedback warrants a new summary."""
        key = self._active_key
        total = len(self._user_feedbacks.get(key, []))
        last = self._user_feedback_counts_at_last_summary.get(key, 0)
        return (total - last) >= self.summarize_every_k

    def _summarize_feedback(self, existing_summary: str, new_feedbacks: list[str]) -> str:
        """Use LLM to incrementally update the preference summary with new feedback."""
        messages = [
            {"role": "system", "content": INCREMENTAL_SUMMARIZATION_SYSTEM},
            {"role": "user", "content": incremental_summarization_prompt(existing_summary, new_feedbacks)},
        ]
        response = self.backend.send_message(
            messages=messages,
            temperature=0.3,
            max_tokens=300,
        )
        return response["content"]

    def prepare_messages(self, conversation_history: list[dict[str, str]]) -> list[dict[str, str]]:
        """Build messages with the feedback summary in the system prompt."""
        prompt = self.base_system_prompt
        summary = self._user_summaries.get(self._active_key, "")
        if summary:
            prompt += (
                f"\n\nUSER PREFERENCE PROFILE (learned from feedback):\n"
                f"{summary}\n\n"
                f"Incorporate these preferences into your response."
            )

        messages = [{"role": "system", "content": prompt}]
        messages.extend(conversation_history)
        return messages

    def act(self, conversation_history: list[dict[str, str]]) -> str:
        """Generate response using LLM with feedback summary."""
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
        """Batch generation."""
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
        metadata: dict | None = None,
    ) -> None:
        """Accumulate feedback and re-summarize incrementally when threshold is reached."""
        self._user_feedbacks.setdefault(self._active_key, []).append(feedback)
        if self._needs_resummarize():
            last_count = self._user_feedback_counts_at_last_summary[self._active_key]
            new_fbs = self._user_feedbacks[self._active_key][last_count:]
            existing_summary = self._user_summaries[self._active_key]
            all_fb = self._user_feedbacks[self._active_key]
            self._user_summaries[self._active_key] = self._summarize_feedback(existing_summary, new_fbs)
            self._user_feedback_counts_at_last_summary[self._active_key] = len(all_fb)

    def update_batch(self, inputs: list[dict]) -> None:
        """Batch update: accumulate all feedback, then summarize incrementally where needed."""
        users_needing_summary: set = set()
        for item in inputs:
            if item.get("user_id") is not None:
                self.set_active_user(item["user_id"])
            self._user_feedbacks.setdefault(self._active_key, []).append(item["feedback"])
            if self._needs_resummarize():
                users_needing_summary.add(self._active_key)

        if not users_needing_summary:
            return

        # Batch summarize all users that need it using incremental prompts
        messages_batch = []
        user_keys = []
        for key in users_needing_summary:
            last_count = self._user_feedback_counts_at_last_summary[key]
            new_fbs = self._user_feedbacks[key][last_count:]
            existing_summary = self._user_summaries[key]
            messages_batch.append([
                {"role": "system", "content": INCREMENTAL_SUMMARIZATION_SYSTEM},
                {"role": "user", "content": incremental_summarization_prompt(existing_summary, new_fbs)},
            ])
            user_keys.append(key)

        responses = self.backend.send_batch(
            batch_messages=messages_batch,
            temperature=0.3,
            max_tokens=300,
        )

        for key, response in zip(user_keys, responses):
            self._user_summaries[key] = response["content"]
            self._user_feedback_counts_at_last_summary[key] = len(self._user_feedbacks[key])

    def set_task_prompt(self, task_description: str) -> None:
        """Set base system prompt from task description."""
        self.base_system_prompt = agent_task_prompt(task_description)

    def reset(self) -> None:
        """Reset conversation state but keep learned summaries."""
        super().reset()
        self._last_agent_output = None

    def __repr__(self) -> str:
        backend_type = self.backend.__class__.__name__
        summary_len = len(self._user_summaries.get(self._active_key, ""))
        return (
            f"SummarizedFeedbackAgent(name='{self.name}', "
            f"backend={backend_type}, "
            f"summary_chars={summary_len})"
        )
