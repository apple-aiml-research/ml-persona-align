#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Chain-of-thought adaptive agent that reasons about preferences before responding.

Extends AdaptiveLLMAgent with explicit chain-of-thought reasoning about
user preferences before generating each response. The agent reasons about
which preferences apply and how to satisfy them.
"""
import re
from typing import List, Dict, Any, Optional

from .adaptive_llm_agent import AdaptiveLLMAgent
from .registry import register_agent
from ..prompts import cot_preference_prompt


@register_agent
class ChainOfThoughtAdaptiveAgent(AdaptiveLLMAgent):
    """Adaptive agent with chain-of-thought preference reasoning.

    Before generating a response, the agent explicitly reasons about
    which learned preferences apply and how to satisfy them. Only the
    content inside <response> tags is returned to the user.
    """

    def _format_preferences_for_prompt(self) -> str:
        """Format preferences with CoT reasoning instructions."""
        base_prefs = super()._format_preferences_for_prompt()
        if not base_prefs:
            return ""
        return cot_preference_prompt(base_prefs)

    def _parse_response(self, raw_output: str) -> str:
        """Extract content from <response> tags.

        Falls back to the full output if tags are not found.
        """
        match = re.search(r"<response>(.*?)(?:</response>|$)", raw_output, re.DOTALL)
        if match:
            return match.group(1).strip()
        return raw_output.strip()

    def act(self, conversation_history: List[Dict[str, str]]) -> str:
        """Generate response with CoT reasoning, return only the response portion."""
        messages = self.prepare_messages(conversation_history)
        response = self.backend.send_message(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        raw_content = response["content"]
        parsed = self._parse_response(raw_content)
        self._last_agent_output = parsed
        return parsed

    def act_batch(self, conversation_histories: List[List[Dict[str, str]]]) -> List[str]:
        """Batch generation with CoT parsing."""
        all_messages = [self.prepare_messages(h) for h in conversation_histories]
        responses = self.backend.send_batch(
            batch_messages=all_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        results = [self._parse_response(r["content"]) for r in responses]
        if results:
            self._last_agent_output = results[-1]
        return results

    def postprocess_response(self, raw_content: str) -> str:
        """Strip <thinking> block, return only <response> content."""
        return self._parse_response(raw_content)

    def __repr__(self) -> str:
        backend_type = self.backend.__class__.__name__
        active_prefs = len(self.learned_preferences)
        return (
            f"ChainOfThoughtAdaptiveAgent(name='{self.name}', "
            f"backend={backend_type}, "
            f"preferences={active_prefs})"
        )
