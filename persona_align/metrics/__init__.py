#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Metrics for evaluating conversations and datasets.

This module provides:
- Fast deterministic metrics (Levenshtein distance, turn efficiency, etc.)
- The multi-style satisfaction judge
"""

# Conversation metrics (deterministic, fast)
from .conversation_metrics import (
    ConversationMetrics,
    calculate_levenshtein_distance,
    calculate_preference_coverage,
    calculate_turn_efficiency,
    extract_final_satisfaction,
    extract_preference_satisfaction,
    compute_conversation_metrics,
    aggregate_metrics,
    compute_dataset_metrics
)

# Human-likeness and multi-style judges
from .proxy_human_metrics import MultiStyleJudge, parse_multi_scores

__all__ = [
    # Data structures
    "ConversationMetrics",

    # Individual metric functions
    "calculate_levenshtein_distance",
    "calculate_preference_coverage",
    "calculate_turn_efficiency",
    "extract_final_satisfaction",
    "extract_preference_satisfaction",

    # High-level evaluation functions
    "compute_conversation_metrics",
    "aggregate_metrics",
    "compute_dataset_metrics",

    # Human-likeness and multi-style evaluation
    "MultiStyleJudge",
    "parse_multi_scores",
]