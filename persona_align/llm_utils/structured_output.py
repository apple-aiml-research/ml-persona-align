#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Structured output models for LLM responses using Pydantic.
"""
from pydantic import BaseModel, Field
from typing import Any, Optional, Type


class ScoringResponse(BaseModel):
    """Response model for LLM-as-Judge scoring."""
    reasoning: str = Field(description="Internal analysis")
    score: float = Field(description="Numerical score")
    justification: str = Field(description="Explanation of the score")
    confidence: float = Field(description="Confidence level (0.0 to 1.0)", ge=0.0, le=1.0)


class StructuredCotFeedbackResponse(BaseModel):
    """Response model for the structured chain-of-thought feedback prompt.

    Used with ``feedback_structured_cot_updated_prompt`` to separate the model's
    internal reasoning from the user-facing message.
    """
    thought: str = Field(
        description=(
            "Analysis of the current document state, how well it aligns "
            "with the user profile, and what to communicate next"
        )
    )
    message: str = Field(
        description=(
            "The next message to the AI writing assistant, or "
            "'terminate conversation' if satisfied or unproductive"
        )
    )


def get_default_value(data_type: type) -> Any:
    """Get a default value for a given data type."""
    try:
        return data_type()
    except TypeError:
        return None


def default_populate_failed_fields(dataclass: Type[BaseModel]) -> dict:
    """Populate any missing fields with default values to ensure all fields are filled.

    Args:
        dataclass: The Pydantic BaseModel class to populate

    Returns:
        A dict with all fields populated with defaults, and a FAILED flag set to True.
    """
    dataclass_inputs = {}
    for field_name, field_info in dataclass.model_fields.items():
        if field_info.is_required():
            # Set a type-appropriate default for each required field
            dataclass_inputs[field_name] = get_default_value(field_info.annotation)
    instance = dataclass(**dataclass_inputs)
    result = instance.model_dump()
    # Add a flag to indicate this is a default-filled failure instance
    result["FAILED"] = True
    return result
