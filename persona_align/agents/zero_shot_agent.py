#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Zero-shot agent baseline that ignores all user feedback.

This agent strips user messages (except the initial task prompt) from the
conversation history, isolating the effect of the LLM with zero
personalization signal.
"""
from typing import List, Dict

from .llm_agent import LLMAgent
from .registry import register_agent


@register_agent
class ZeroShotAgent(LLMAgent):
    """LLM agent that deliberately ignores user feedback.

    Filters the conversation history to keep only the first user message
    (the task prompt) and the agent's own prior responses. This establishes
    a lower bound: every personalization method should beat this.
    """

    def prepare_messages(self, conversation_history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Build messages with only the system prompt and initial task.

        Keeps:
        - The system prompt
        - The first user message (the task description)

        Strips:
        - All user messages after the first one (feedback)
        - All assistant messages (prior attempts)

        This isolates the LLM from all personalization signal — it sees only the
        task description each turn, establishing a true lower bound.
        """
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        for msg in conversation_history:
            if msg["role"] == "user":
                messages.append({"role": "user", "content": msg["content"]})
                break  # Only the first user message

        return messages
