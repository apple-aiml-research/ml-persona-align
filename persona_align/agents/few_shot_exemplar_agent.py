#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Few-shot exemplar agent that uses successful past outputs as examples.

Stores agent outputs that received positive feedback and includes the
most recent successful outputs as few-shot examples in future prompts.
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from .llm_agent import LLMAgent
from .registry import register_agent
from ..prompts import AGENT_DEFAULT, agent_task_prompt, few_shot_exemplar_prompt


@dataclass
class Exemplar:
    """A successful past output with context."""
    task_snippet: str
    agent_output: str
    reward: float
    turn_number: int


@register_agent
class FewShotExemplarAgent(LLMAgent):
    """Agent that uses successful past outputs as few-shot examples.

    When the agent receives positive feedback (reward above threshold),
    it stores the (task, output) pair. Future responses include the K
    most recent successes as few-shot examples in the system prompt.
    """

    def __init__(
        self,
        name: str = "FewShotExemplarAgent",
        success_threshold: float = 6.0,
        max_exemplars: int = 3,
        max_exemplar_length: int = 400,
        **kwargs,
    ):
        """Initialize few-shot exemplar agent.

        Args:
            name: Agent identifier
            success_threshold: Minimum reward to store as exemplar (0-10 scale)
            max_exemplars: Maximum exemplars to include in prompt
            max_exemplar_length: Truncation length for stored outputs
            **kwargs: Passed to LLMAgent (llm_backend, temperature, etc.)
        """
        super().__init__(name=name, **kwargs)
        self.success_threshold = success_threshold
        self.max_exemplars = max_exemplars
        self.max_exemplar_length = max_exemplar_length

        self._user_exemplars: Dict[str, List[Exemplar]] = {}
        self._user_update_counts: Dict[str, int] = {}
        self._active_user_id: Optional[str] = None
        self._last_agent_output: Optional[str] = None

    @property
    def _active_key(self) -> str:
        return self._active_user_id if self._active_user_id is not None else "__global__"

    @property
    def exemplars(self) -> List[Exemplar]:
        return self._user_exemplars.get(self._active_key, [])

    def set_active_user(self, user_id: str) -> None:
        """Switch active user context."""
        self._active_user_id = str(user_id)
        self._user_exemplars.setdefault(self._active_key, [])
        self._user_update_counts.setdefault(self._active_key, 0)

    def prepare_messages(self, conversation_history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Build messages with few-shot exemplars in the system prompt."""
        prompt = self.system_prompt or AGENT_DEFAULT
        exemplar_addition = few_shot_exemplar_prompt([
            {"task_snippet": ex.task_snippet, "agent_output": ex.agent_output}
            for ex in self.exemplars[-self.max_exemplars:]
        ])
        if exemplar_addition:
            prompt += exemplar_addition

        messages = [{"role": "system", "content": prompt}]
        messages.extend(conversation_history)
        return messages

    def update(
        self,
        feedback: str,
        reward: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store successful outputs as exemplars."""
        if reward is None:
            return

        self._user_update_counts[self._active_key] = (
            self._user_update_counts.get(self._active_key, 0) + 1
        )

        if reward >= self.success_threshold:
            agent_output = ""
            if metadata and "agent_output" in metadata:
                agent_output = metadata["agent_output"]
            elif self._last_agent_output:
                agent_output = self._last_agent_output

            if not agent_output:
                return

            task_snippet = ""
            if metadata and "task_description" in metadata:
                task_snippet = metadata["task_description"]

            self._user_exemplars.setdefault(self._active_key, []).append(
                Exemplar(
                    task_snippet=task_snippet,
                    agent_output=agent_output[:self.max_exemplar_length],
                    reward=reward,
                    turn_number=self._user_update_counts.get(self._active_key, 0),
                )
            )
            self._user_exemplars[self._active_key] = (
                self._user_exemplars[self._active_key][-self.max_exemplars:]
            )

    def update_batch(self, inputs: List[Dict[str, Any]]) -> None:
        """Batch update from multiple feedback items."""
        for item in inputs:
            if item.get("user_id") is not None:
                self.set_active_user(item["user_id"])
            self.update(
                feedback=item["feedback"],
                reward=item.get("reward"),
                metadata={
                    "agent_output": item.get("agent_output", ""),
                    "task_description": item.get("task_description", ""),
                },
            )

    def act(self, conversation_history: List[Dict[str, str]]) -> str:
        """Generate response and track last output."""
        response = super().act(conversation_history)
        self._last_agent_output = response
        return response

    def act_batch(self, conversation_histories: List[List[Dict[str, str]]]) -> List[str]:
        """Batch generation with exemplar context."""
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

    def reset(self) -> None:
        """Reset conversation state but keep exemplar memory."""
        super().reset()
        self._last_agent_output = None

    def __repr__(self) -> str:
        backend_type = self.backend.__class__.__name__
        num_exemplars = len(self.exemplars)
        return (
            f"FewShotExemplarAgent(name='{self.name}', "
            f"backend={backend_type}, "
            f"exemplars={num_exemplars})"
        )
