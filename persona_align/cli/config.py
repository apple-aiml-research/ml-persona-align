#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Agent category sets and default ordering for baseline evaluation.
"""
from typing import Protocol, runtime_checkable


@runtime_checkable
class SupportsSetActiveUserPersona(Protocol):
    def set_active_user_persona(self, user_id: str, persona_data: dict) -> None: ...


@runtime_checkable
class SupportsExportLearning(Protocol):
    def export_learning(self) -> dict: ...


@runtime_checkable
class SupportsFlushBuffers(Protocol):
    def flush_training_buffers(self) -> None: ...


# Agents that require persona data passed at init
PERSONA_ORACLE_AGENTS = {"InstructionFollowingAgent"}
# Agents that benefit from persona style preferences for scoring
PERSONA_SCORING_AGENTS = {"BestOfNAgent"}

# Agents that need an llm_backend kwarg
LLM_AGENTS = {
    "AdaptiveLLMAgent", "ZeroShotAgent",
    "InstructionFollowingAgent", "FewShotExemplarAgent",
    "SummarizedFeedbackAgent", "RAGPersonalizationAgent",
    "ChainOfThoughtAdaptiveAgent",
    "BestOfNAgent", "ContextCompactingAgent",
    "LoRAPersonalizationAgent", "DPOPersonalizationAgent",
    "SFTThenDPOPersonalizationAgent", "ILFAgent",
    "InferredPersonaAgent",
}

# Agents that require an HFTransformersBackend (--hf-model)
HF_AGENTS = {
    "LoRAPersonalizationAgent",
    "ILFAgent",
    "DPOPersonalizationAgent",
    "SFTThenDPOPersonalizationAgent",
}

# Agents that do not learn across conversations — skip Phase 2 and Phase 3
NO_TRAIN_AGENTS = {"ZeroShotAgent", "InstructionFollowingAgent", "BestOfNAgent"}

# Agents that require a MultiStyleJudge scorer
SCORER_AGENTS = {"BestOfNAgent"}

# Default agent order (from simplest to most complex)
DEFAULT_AGENTS = [
    "ZeroShotAgent",
    "InstructionFollowingAgent",
    "ContextCompactingAgent",
    "SummarizedFeedbackAgent",
    "InferredPersonaAgent",
    "AdaptiveLLMAgent",
    "RAGPersonalizationAgent",
    "FewShotExemplarAgent",
    "ChainOfThoughtAdaptiveAgent",
    "BestOfNAgent",
    "LoRAPersonalizationAgent",
    "DPOPersonalizationAgent",
    "SFTThenDPOPersonalizationAgent",
    "ILFAgent",
]
