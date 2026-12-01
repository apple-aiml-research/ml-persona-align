#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
LLM utilities for backend-agnostic LLM interactions.
"""
from .hf_backend import HFTransformersBackend
from .llm_client import LLMBackend, OpenAIBackend, VLLMBackend
from .llm_judge import LLMJudge
from .structured_output import (
    ScoringResponse, StructuredCotFeedbackResponse,
)

__all__ = [
    # Backends
    "LLMBackend",
    "OpenAIBackend",
    "VLLMBackend",
    "HFTransformersBackend",
    # Judge
    "LLMJudge",
    # Structured outputs
    "ScoringResponse",
    "StructuredCotFeedbackResponse",
]
