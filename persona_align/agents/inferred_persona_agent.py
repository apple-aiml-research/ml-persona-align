#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Agent that infers a free-text user persona from observed feedback and tailors responses to it.

Builds and refines a natural-language persona sketch after each feedback turn, then
conditions generation on that sketch. Unlike SummarizedFeedbackAgent (which tracks
explicit preferences), this agent focuses on inferring WHO the user is: personality,
communication style, values, and expertise level.
"""
from .base_agent import BaseAgent
from .registry import register_agent
from ..llm_utils import LLMBackend
from ..prompts import (
    ADAPTIVE_AGENT_DEFAULT,
    PERSONA_INFERENCE_SYSTEM,
    persona_inference_prompt,
    agent_task_prompt,
)


@register_agent
class InferredPersonaAgent(BaseAgent):
    """Agent that infers and maintains a free-text persona profile per user.

    After each feedback turn the agent calls the LLM to update a paragraph-length
    persona sketch for the active user. During generation the sketch is appended to
    the system prompt so responses are tailored to the inferred personality and
    communication style rather than just explicit preferences.
    """

    def __init__(
        self,
        name: str = "InferredPersonaAgent",
        llm_backend: LLMBackend | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = 1000,
        default_system_prompt: str | None = None,
        **kwargs,
    ):
        """Initialize inferred persona agent.

        Args:
            name: Agent identifier
            llm_backend: LLM backend instance
            temperature: Sampling temperature for generation
            max_tokens: Maximum tokens in response
            default_system_prompt: Base system prompt override
            **kwargs: Additional config forwarded to BaseAgent
        """
        if llm_backend is None:
            raise ValueError("llm_backend is required for InferredPersonaAgent")

        super().__init__(name=name, config=kwargs)
        self.backend = llm_backend
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.base_system_prompt = default_system_prompt or ADAPTIVE_AGENT_DEFAULT

        self._user_profiles: dict[str, str] = {}
        self._active_user_id: str | None = None
        self._last_agent_output: str | None = None

    @property
    def _active_key(self) -> str:
        return self._active_user_id if self._active_user_id is not None else "__global__"

    def set_active_user(self, user_id: str) -> None:
        """Switch active user context, initialising a blank profile if needed."""
        self._active_user_id = str(user_id)
        self._user_profiles.setdefault(self._active_key, "")

    def prepare_messages(self, conversation_history: list[dict[str, str]]) -> list[dict[str, str]]:
        """Build messages, injecting the inferred persona into the system prompt."""
        prompt = self.base_system_prompt
        profile = self._user_profiles.get(self._active_key, "")
        if profile:
            prompt += (
                f"\n\nINFERRED USER PERSONA:\n{profile}\n\n"
                "Tailor your response to match this user's personality and communication style."
            )

        system_message = {"role": "system", "content": prompt}
        return [system_message] + conversation_history

    def act(self, conversation_history: list[dict[str, str]]) -> str:
        """Generate response conditioned on the inferred persona."""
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
        """Batch generation conditioned on the inferred persona."""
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
        """Infer or refine the persona profile from the latest feedback.

        Args:
            feedback: Textual feedback from the proxy human
            reward: Optional numerical reward (not used for persona inference)
            metadata: Optional context dict; ``agent_output`` key is read directly
                if metadata is not None, otherwise falls back to ``_last_agent_output``
        """
        if metadata is not None:
            agent_output = metadata["agent_output"]
        else:
            agent_output = self._last_agent_output or ""

        existing_profile = self._user_profiles.setdefault(self._active_key, "")
        messages = [
            {"role": "system", "content": PERSONA_INFERENCE_SYSTEM},
            {"role": "user", "content": persona_inference_prompt(existing_profile, feedback, agent_output)},
        ]
        response = self.backend.send_message(
            messages=messages,
            temperature=0.3,
            max_tokens=300,
        )
        self._user_profiles[self._active_key] = response["content"]

    def update_batch(self, inputs: list[dict]) -> None:
        """Batch persona inference: update all users' profiles in a single batch call."""
        user_keys: list[str] = []
        messages_batch: list[list[dict[str, str]]] = []

        for item in inputs:
            if item.get("user_id") is not None:
                self.set_active_user(item["user_id"])
            key = self._active_key
            existing_profile = self._user_profiles.setdefault(key, "")
            messages_batch.append([
                {"role": "system", "content": PERSONA_INFERENCE_SYSTEM},
                {"role": "user", "content": persona_inference_prompt(
                    existing_profile, item["feedback"], item["agent_output"]
                )},
            ])
            user_keys.append(key)

        responses = self.backend.send_batch(
            batch_messages=messages_batch,
            temperature=0.3,
            max_tokens=300,
        )

        for key, response in zip(user_keys, responses):
            self._user_profiles[key] = response["content"]

    def set_task_prompt(self, task_description: str) -> None:
        """Set base system prompt from task description."""
        self.base_system_prompt = agent_task_prompt(task_description)

    def reset(self) -> None:
        """Reset conversation state but keep inferred persona profiles."""
        super().reset()
        self._last_agent_output = None

    def __repr__(self) -> str:
        backend_type = self.backend.__class__.__name__
        profile_len = len(self._user_profiles.get(self._active_key, ""))
        return (
            f"InferredPersonaAgent(name='{self.name}', "
            f"backend={backend_type}, "
            f"profile_chars={profile_len})"
        )
