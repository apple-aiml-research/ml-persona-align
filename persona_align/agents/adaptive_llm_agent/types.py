#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Type definitions for AdaptiveLLMAgent: structured output schema and preference dataclass.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ExtractedPreferences(BaseModel):
    """Structured output for preference extraction from feedback."""

    style_preferences: list[str] = Field(
        default_factory=list,
        description="Writing style preferences (e.g., 'casual tone', 'formal language', 'concise')"
    )
    format_preferences: list[str] = Field(
        default_factory=list,
        description="Format/structure preferences (e.g., 'use bullet points', 'short paragraphs')"
    )
    content_preferences: list[str] = Field(
        default_factory=list,
        description="Content preferences (e.g., 'include examples', 'avoid jargon')"
    )
    tone_preferences: list[str] = Field(
        default_factory=list,
        description="Tone preferences (e.g., 'friendly', 'professional', 'empathetic')"
    )
    things_to_avoid: list[str] = Field(
        default_factory=list,
        description="Things the user wants to avoid (e.g., 'no emojis', 'avoid clichés')"
    )


@dataclass
class LearnedPreference:
    """A single learned preference with metadata."""
    category: str  # style, format, content, tone, avoid
    text: str
    source_feedback: str
    turn_number: int
    reward: float | None = None  # Reward signal when this preference was learned
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:  # Any required: heterogeneous dict with str/int/float/None values
        return {
            "category": self.category,
            "text": self.text,
            "source_feedback": self.source_feedback,
            "turn_number": self.turn_number,
            "reward": self.reward,
            "timestamp": self.timestamp.isoformat()
        }
