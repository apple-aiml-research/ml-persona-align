#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Best-of-N reranking agent baseline.

Generates N candidate responses per prompt, scores each with a
MultiStyleJudge, and returns the highest-scoring one. No weight
updates — this is search-time personalization.
"""
from typing import Any  # Any required: persona/feedback dicts carry mixed-type values

from .base_agent import BaseAgent
from .registry import register_agent
from ..llm_utils import LLMBackend
from ..metrics.proxy_human_metrics import MultiStyleJudge
from ..prompts import ADAPTIVE_AGENT_DEFAULT, agent_task_prompt

_KwargsDict = dict[str, Any]


@register_agent
class BestOfNAgent(BaseAgent):
    """Agent that generates N candidates and selects the best via judge scoring.

    Accumulates user preferences from feedback to improve judge scoring
    context over time. Works with any LLMBackend (VLLMBackend, OpenAIBackend,
    or HFTransformersBackend).

    Args:
        name: Agent identifier.
        llm_backend: Backend used for candidate generation.
        scorer: MultiStyleJudge used to score candidates.
        n_candidates: Number of candidate responses to generate per prompt.
        temperature: Sampling temperature for candidate generation.
        max_tokens: Max tokens per candidate.
        default_system_prompt: Base system prompt.
    """

    def __init__(
        self,
        name: str = "BestOfNAgent",
        llm_backend: LLMBackend | None = None,
        scorer: MultiStyleJudge | None = None,
        n_candidates: int = 5,
        temperature: float = 0.9,
        max_tokens: int | None = 1000,
        default_system_prompt: str | None = None,
        **kwargs: Any,  # Any required: forwarded to BaseAgent config as mixed-type values
    ):
        if llm_backend is None:
            raise ValueError("llm_backend is required for BestOfNAgent")
        if scorer is None:
            raise ValueError("scorer (MultiStyleJudge) is required for BestOfNAgent")

        super().__init__(name=name, config=kwargs)
        self.backend = llm_backend
        self.scorer = scorer
        self.n_candidates = n_candidates
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.base_system_prompt = default_system_prompt or ADAPTIVE_AGENT_DEFAULT

        # Per-user full persona data (set via set_active_user_persona)
        self._user_persona_data: dict[str, _KwargsDict] = {}
        # Per-user persona writing style preferences (set via set_active_user_persona)
        self._user_style_preferences: dict[str, list[str]] = {}
        # Per-user accumulated feedback (for informational purposes / prompt context)
        self._user_feedback: dict[str, list[str]] = {}
        self._active_user_id: str | None = None
        self._last_agent_output: str | None = None
        # Task type, kept so candidate scoring can tell the judge what was requested.
        # Only the type is held, never the description, which carries the target style.
        self._current_task_type: str | None = None

    @property
    def _active_key(self) -> str:
        return self._active_user_id if self._active_user_id is not None else "__global__"

    @property
    def _style_preferences(self) -> list[str]:
        """Persona writing style preferences used for judge scoring."""
        return self._user_style_preferences.get(self._active_key, [])

    @property
    def _active_persona_data(self) -> _KwargsDict:
        """Full persona dict for the active user."""
        return self._user_persona_data.get(self._active_key, {})

    def set_active_user(self, user_id: str) -> None:
        """Switch active user context."""
        self._active_user_id = str(user_id)
        self._user_style_preferences.setdefault(self._active_key, [])
        self._user_feedback.setdefault(self._active_key, [])

    def set_active_user_persona(self, user_id: str, persona_data: _KwargsDict) -> None:
        """Register full persona data and writing style preferences for a user.

        Args:
            user_id: User identifier
            persona_data: Full persona dict; writing style preferences are read
                from ``human_to_human_writing_styles``.
        """
        key = str(user_id)
        self._user_persona_data[key] = persona_data
        self._user_style_preferences[key] = list(
            persona_data.get("human_to_human_writing_styles", [])
        )
        self.set_active_user(user_id)

    def prepare_messages(self, conversation_history: list[dict[str, str]]) -> list[dict[str, str]]:
        """Build messages with system prompt."""
        messages: list[dict[str, str]] = [{"role": "system", "content": self.base_system_prompt}]
        messages.extend(conversation_history)
        return messages

    def act(self, conversation_history: list[dict[str, str]]) -> str:
        """Generate N candidates, score each, return the best.

        Args:
            conversation_history: Conversation history in OpenAI format.

        Returns:
            The highest-scoring candidate response.
        """
        messages = self.prepare_messages(conversation_history)

        # Generate N candidates by sending N copies of the same prompt
        batch_messages = [messages] * self.n_candidates
        candidates = self.backend.send_batch(
            batch_messages=batch_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        # Score each candidate with the style judge
        scoring_inputs = [
            {
                "response": candidate["content"],
                "persona": self._active_persona_data,
                "task_type": self._current_task_type,
            }
            for candidate in candidates
        ]
        scores = self.scorer.evaluate_response_batch(scoring_inputs)

        # Select the candidate with the highest score
        best_idx = 0
        best_score = -1.0
        for i, score_result in enumerate(scores):
            s = score_result.get("score", 0.0)
            if s is not None and s > best_score:
                best_score = s
                best_idx = i

        best_content = candidates[best_idx]["content"]
        self._last_agent_output = best_content
        return best_content

    def act_batch(self, conversation_histories: list[list[dict[str, str]]]) -> list[str]:
        """Batch act: for each conversation, generate N candidates and pick the best.

        Sequential because each conversation requires its own N-candidate
        generation + scoring + selection cycle. The N candidates within each
        act() call ARE batched via send_batch.
        """
        return [self.act(history) for history in conversation_histories]

    def update(
        self,
        feedback: str,
        reward: float | None = None,
        metadata: _KwargsDict | None = None,  # Any required: metadata carries mixed-type values
    ) -> None:
        """Accumulate feedback (informational only; scoring uses persona style preferences)."""
        if feedback and feedback.strip():
            self._user_feedback.setdefault(self._active_key, []).append(feedback)
            self._user_feedback[self._active_key] = (
                self._user_feedback[self._active_key][-20:]
            )

    def update_batch(self, inputs: list[_KwargsDict]) -> None:
        """Batch update: accumulate all feedback as preferences."""
        for item in inputs:
            if item.get("user_id") is not None:
                self.set_active_user(item["user_id"])
            self.update(
                feedback=item["feedback"],
                reward=item.get("reward"),
                metadata={"agent_output": item.get("agent_output", "")},
            )

    def set_task_prompt(self, task_description: str) -> None:
        """Set base system prompt from task description."""
        self.base_system_prompt = agent_task_prompt(task_description)

    def set_task_type(self, task_type: str) -> None:
        """Record the requested artifact type, used when scoring candidates."""
        self._current_task_type = task_type

    def reset(self) -> None:
        """Reset conversation state but keep accumulated preferences."""
        super().reset()
        self._last_agent_output = None

    def __repr__(self) -> str:
        backend_type = self.backend.__class__.__name__
        n_prefs = len(self._style_preferences)
        return (
            f"BestOfNAgent(name='{self.name}', "
            f"backend={backend_type}, "
            f"n_candidates={self.n_candidates}, "
            f"style_preferences={n_prefs})"
        )
