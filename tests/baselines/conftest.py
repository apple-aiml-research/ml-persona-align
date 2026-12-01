#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Shared fixtures, mocks, and helpers for baseline agent tests.
"""
import copy
from typing import Callable, Type

from pydantic import BaseModel

from persona_align.agents.adaptive_llm_agent import ExtractedPreferences

# LLMBackend send_message/send_batch return dicts whose shape varies by
# response_format (structured vs plain text). dict[str, object] covers both.
_Msg = dict[str, str]
_Response = dict[str, object]
_BatchFn = Callable[..., list[_Response]]


class MockLLMBackend:
    """Minimal mock implementing the LLMBackend interface.

    Parameters:
        response_content: Fixed string returned by send_message.
        structured_response: If set, returned for structured output calls.
        send_batch_responses: If set, controls individual batch item responses.
        batch_fn: Optional override for send_batch logic.
    """

    def __init__(
        self,
        response_content: str = "mock response",
        structured_response: _Response | None = None,
        send_batch_responses: list[_Response] | None = None,
        batch_fn: _BatchFn | None = None,
    ) -> None:
        self.response_content = response_content
        self.structured_response = structured_response
        self.send_batch_responses = send_batch_responses
        self._batch_fn = batch_fn
        self.send_message_calls: list[dict[str, object]] = []
        self.send_batch_calls: list[dict[str, object]] = []

    def send_message(
        self,
        messages: list[_Msg],
        temperature: float = 1.0,
        max_tokens: int | None = None,
        response_format: Type[BaseModel] | None = None,
        **kwargs: object,
    ) -> _Response:
        self.send_message_calls.append({
            "messages": copy.deepcopy(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": response_format,
            **kwargs,
        })
        if response_format is not None and self.structured_response is not None:
            return self.structured_response
        return {"role": "assistant", "content": self.response_content}

    def send_batch(
        self,
        batch_messages: list[list[_Msg]],
        **kwargs: object,
    ) -> list[_Response]:
        self.send_batch_calls.append({
            "batch_messages": copy.deepcopy(batch_messages),
            **kwargs,
        })
        if self._batch_fn is not None:
            return self._batch_fn(batch_messages, **kwargs)
        if self.send_batch_responses is not None:
            return self.send_batch_responses[:len(batch_messages)]
        return [
            {"role": "assistant", "content": self.response_content}
            for _ in batch_messages
        ]


class MockMultiStyleJudge:
    """Mock MultiStyleJudge that returns configurable scores."""

    def __init__(self, scores: list[float] | None = None) -> None:
        self._scores = scores or [0.5]
        self._call_count = 0
        self.evaluate_calls: list[dict[str, object]] = []

    def evaluate_response_batch(
        self,
        inputs: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        self.evaluate_calls.append({"inputs": copy.deepcopy(inputs)})
        results: list[dict[str, object]] = []
        for i, _inp in enumerate(inputs):
            idx = min(i, len(self._scores) - 1)
            results.append({
                "score": self._scores[idx],
                "reasoning": "mock reasoning",
                "justification": "mock justification",
                "confidence": "high",
                "style_scores": {},
            })
        return results


def history(*pairs: tuple[str, str]) -> list[_Msg]:
    """Build a conversation history from (role, content) tuples."""
    return [{"role": r, "content": c} for r, c in pairs]


def adaptive_backend_with_extraction(prefs_dict: dict[str, object]) -> MockLLMBackend:
    """Create a backend returning ExtractedPreferences on extraction calls."""

    def batch_fn(
        batch_messages: list[list[_Msg]], **kwargs: object
    ) -> list[_Response]:
        if kwargs.get("response_format") == ExtractedPreferences:
            return [prefs_dict for _ in batch_messages]
        return [
            {"role": "assistant", "content": "adapted output"}
            for _ in batch_messages
        ]

    return MockLLMBackend(response_content="adapted output", batch_fn=batch_fn)
