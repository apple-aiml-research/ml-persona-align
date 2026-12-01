#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Abstract base class for LLM backends.
"""

from abc import ABC, abstractmethod
from typing import Type

from pydantic import BaseModel


class LLMBackend(ABC):
    """Abstract base class for LLM backends."""

    @abstractmethod
    def send_message(
        self,
        messages: list[dict[str, str]],
        temperature: float = 1.0,
        max_tokens: int | None = None,
        response_format: Type[BaseModel] | None = None,
        **kwargs: object,
    ) -> dict[str, object]:  # Any required: response dict values vary (str, parsed model dicts)
        pass

    def send_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        **kwargs: object,
    ) -> list[dict[str, object]]:  # Any required: response dict values vary
        return [self.send_message(msgs, **kwargs) for msgs in batch_messages]

    def send_mixed_batch(
        self,
        groups: list[dict],
        **kwargs: object,
    ) -> list[list[dict[str, object]]]:  # Any required: response dict values vary
        """Send sub-batches with per-group sampling params.

        Each group supplies its own ``batch_messages`` plus optional
        ``temperature``, ``max_tokens``, and ``response_format``. The default
        runs one ``send_batch`` per group in sequence; VLLMBackend overrides
        this to share a single GPU pass. Returns one result list per group, in
        input order.
        """
        return [
            self.send_batch(
                group["batch_messages"],
                temperature=group.get("temperature", 1.0),
                max_tokens=group.get("max_tokens"),
                response_format=group.get("response_format"),
                **kwargs,
            )
            for group in groups
        ]
