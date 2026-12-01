#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Centralized prompt templates for persona-align.
"""
from .agent_prompts import (
    AGENT_DEFAULT,
    ADAPTIVE_AGENT_DEFAULT,
    PREFERENCE_EXTRACTION_SYSTEM,
    MEMORY_COMPACTION_SYSTEM,
    INCREMENTAL_SUMMARIZATION_SYSTEM,
    PREFERENCE_CONSOLIDATION_SYSTEM,
    PERSONA_INFERENCE_SYSTEM,
    agent_task_prompt,
    ilf_refinement_prompt,
    preference_extraction_prompt,
    format_learned_preferences,
    persona_conditioned_prompt,
    feedback_summarization_prompt,
    rag_context_prompt,
    few_shot_exemplar_prompt,
    cot_preference_prompt,
    memory_compaction_prompt,
    incremental_summarization_prompt,
    preference_consolidation_prompt,
    persona_inference_prompt,
)
from .feedback_prompts import (
    feedback_structured_cot_updated_prompt,
)
from .judge_prompts import (
    judge_scoring_prompt,
    multi_style_scoring_prompt,
)
