#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Personalization agents. Each benchmark method registers itself; look one up with get_agent.
"""
from .base_agent import BaseAgent
from .registry import AGENT_REGISTRY, get_agent, list_agents, register_agent
# Importing each agent module registers its class.
from .llm_agent import LLMAgent
from .adaptive_llm_agent import AdaptiveLLMAgent
from .zero_shot_agent import ZeroShotAgent
from .instruction_following_agent import InstructionFollowingAgent
from .few_shot_exemplar_agent import FewShotExemplarAgent
from .summarized_feedback_agent import SummarizedFeedbackAgent
from .rag_personalization_agent import RAGPersonalizationAgent
from .cot_adaptive_agent import ChainOfThoughtAdaptiveAgent
from .best_of_n_agent import BestOfNAgent
from .context_compacting_agent import ContextCompactingAgent
from .lora_personalization_agent import LoRAPersonalizationAgent
from .ilf_agent import ILFAgent
from .dpo_personalization_agent import DPOPersonalizationAgent
from .sft_then_dpo_agent import SFTThenDPOPersonalizationAgent
from .inferred_persona_agent import InferredPersonaAgent


__all__ = [
    'BaseAgent',
    'AGENT_REGISTRY',
    'register_agent',
    'get_agent',
    'list_agents',
    # Concrete agents
    'LLMAgent',
    'AdaptiveLLMAgent',
    # Baselines
    'ZeroShotAgent',
    'InstructionFollowingAgent',
    'FewShotExemplarAgent',
    'SummarizedFeedbackAgent',
    'RAGPersonalizationAgent',
    'ChainOfThoughtAdaptiveAgent',
    # Learning-based baselines
    'BestOfNAgent',
    'ContextCompactingAgent',
    'LoRAPersonalizationAgent',
    'ILFAgent',
    'DPOPersonalizationAgent',
    'SFTThenDPOPersonalizationAgent',
    'InferredPersonaAgent',
]
