#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Conversation-level metrics for evaluating agent-proxy human interactions.

This module provides metrics that work with ConversationCache and TrainingDataset
to evaluate conversation quality, preference satisfaction, and efficiency.
"""
import typing as t
from dataclasses import dataclass

import textdistance


@dataclass
class ConversationMetrics:
    """Container for conversation-level metrics.

    Attributes:
        turn_efficiency: Number of turns taken (lower is better)
        total_turns: Total number of conversation turns
        preference_coverage: Fraction of preferences satisfied (0.0-1.0)
        num_preferences_satisfied: Number of preferences satisfied
        num_preferences_total: Total number of preferences
        final_satisfaction: Final satisfaction score (if available)
        levenshtein_distance: Edit distance from ground truth (if available)
        normalized_levenshtein: Normalized edit distance (0.0-1.0)
    """
    turn_efficiency: int
    total_turns: int
    preference_coverage: t.Optional[float] = None
    num_preferences_satisfied: t.Optional[int] = None
    num_preferences_total: t.Optional[int] = None
    final_satisfaction: t.Optional[float] = None
    levenshtein_distance: t.Optional[int] = None
    normalized_levenshtein: t.Optional[float] = None

    def to_dict(self) -> t.Dict[str, t.Any]:
        """Convert to dictionary."""
        return {
            "turn_efficiency": self.turn_efficiency,
            "total_turns": self.total_turns,
            "preference_coverage": self.preference_coverage,
            "num_preferences_satisfied": self.num_preferences_satisfied,
            "num_preferences_total": self.num_preferences_total,
            "final_satisfaction": self.final_satisfaction,
            "levenshtein_distance": self.levenshtein_distance,
            "normalized_levenshtein": self.normalized_levenshtein
        }


def calculate_levenshtein_distance(
    agent_output: str,
    ground_truth: str
) -> t.Tuple[int, float]:
    """Calculate word-level Levenshtein distance between agent output and ground truth.

    This metric measures how many word-level edits (insertions, deletions, substitutions)
    are needed to transform the agent's output into the ground truth.

    Uses simple whitespace tokenization which works well for LLM-generated text
    that typically has proper spacing.

    Args:
        agent_output: Agent's generated text
        ground_truth: Reference/target text

    Returns:
        Tuple of (raw_distance, normalized_distance)
        - raw_distance: Number of word-level edits needed
        - normalized_distance: Distance normalized by max sequence length (0.0-1.0)
    """
    # Word-level comparison using simple split
    words_output = agent_output.split()
    words_gt = ground_truth.split()

    distance = textdistance.levenshtein(words_output, words_gt)
    normalized_distance = textdistance.levenshtein.normalized_distance(
        words_output, words_gt
    )

    return distance, normalized_distance


def calculate_preference_coverage(
    satisfied_preferences: t.List[str],
    all_preferences: t.List[str]
) -> float:
    """Calculate fraction of preferences satisfied.

    Args:
        satisfied_preferences: List of preferences that are satisfied
        all_preferences: List of all user preferences

    Returns:
        Coverage ratio (0.0 to 1.0)
    """
    if len(all_preferences) == 0:
        return 1.0  # No preferences means full coverage

    num_satisfied = len(satisfied_preferences)
    num_total = len(all_preferences)

    return num_satisfied / num_total


def calculate_turn_efficiency(
    conversation: t.List[t.Dict[str, t.Any]],
    satisfaction_threshold: float = 0.9
) -> int:
    """Calculate number of turns needed to reach satisfaction threshold.

    Looks through conversation for 'scores' field with 'satisfaction' key.
    Returns the turn number when satisfaction >= threshold, or total turns if never reached.

    Args:
        conversation: List of conversation messages with optional 'scores' field
        satisfaction_threshold: Satisfaction level to consider "done" (default: 0.9)

    Returns:
        Number of turns to reach threshold (or total turns if not reached)
    """
    for turn_idx, message in enumerate(conversation, 1):
        scores = message.get("scores", {})
        satisfaction = scores.get("satisfaction")

        if satisfaction is not None and satisfaction >= satisfaction_threshold:
            return turn_idx

    # Never reached threshold
    return len(conversation)


def extract_final_satisfaction(
    conversation: t.List[t.Dict[str, t.Any]]
) -> t.Optional[float]:
    """Extract final satisfaction score from conversation.

    Looks backwards through conversation for the last message with a satisfaction score.

    Args:
        conversation: List of conversation messages

    Returns:
        Final satisfaction score, or None if not found
    """
    for message in reversed(conversation):
        scores = message.get("scores", {})
        satisfaction = scores.get("satisfaction")

        if satisfaction is not None:
            return satisfaction

    return None


def extract_preference_satisfaction(
    conversation: t.List[t.Dict[str, t.Any]]
) -> t.Tuple[t.Optional[int], t.Optional[int]]:
    """Extract preference satisfaction counts from conversation.

    Looks backwards through conversation for preference satisfaction data.

    Args:
        conversation: List of conversation messages

    Returns:
        Tuple of (num_satisfied, num_total), or (None, None) if not found
    """
    for message in reversed(conversation):
        scores = message.get("scores", {})
        metadata = message.get("metadata", {})

        # Try scores first
        num_satisfied = scores.get("num_satisfied") or scores.get("num_preferences_satisfied")
        num_unsatisfied = scores.get("num_unsatisfied")

        # Try metadata
        if num_satisfied is None:
            num_satisfied = metadata.get("num_satisfied")
        if num_unsatisfied is None:
            num_unsatisfied = metadata.get("num_unsatisfied")

        if num_satisfied is not None:
            if num_unsatisfied is not None:
                num_total = num_satisfied + num_unsatisfied
            else:
                num_total = num_satisfied
            return num_satisfied, num_total

    return None, None


def compute_conversation_metrics(
    conversation: t.List[t.Dict[str, t.Any]],
    ground_truth: t.Optional[str] = None,
    all_preferences: t.Optional[t.List[str]] = None,
    satisfied_preferences: t.Optional[t.List[str]] = None
) -> ConversationMetrics:
    """Compute comprehensive metrics for a conversation.

    Args:
        conversation: List of conversation messages
        ground_truth: Optional ground truth text for Levenshtein distance
        all_preferences: Optional list of all user preferences
        satisfied_preferences: Optional list of satisfied preferences

    Returns:
        ConversationMetrics object with all computed metrics
    """
    total_turns = len(conversation)
    turn_efficiency = calculate_turn_efficiency(conversation)
    final_satisfaction = extract_final_satisfaction(conversation)

    # Preference coverage
    preference_coverage = None
    num_satisfied = None
    num_total = None

    if satisfied_preferences is not None and all_preferences is not None:
        preference_coverage = calculate_preference_coverage(
            satisfied_preferences, all_preferences
        )
        num_satisfied = len(satisfied_preferences)
        num_total = len(all_preferences)
    else:
        # Try to extract from conversation
        num_satisfied, num_total = extract_preference_satisfaction(conversation)
        if num_satisfied is not None and num_total is not None:
            preference_coverage = num_satisfied / num_total if num_total > 0 else 1.0

    # Levenshtein distance
    levenshtein_dist = None
    normalized_levenshtein = None

    if ground_truth is not None:
        # Find the last agent response
        agent_output = None
        for message in reversed(conversation):
            if message["role"] == "assistant":
                agent_output = message["content"]
                break

        if agent_output is not None and len(agent_output) > 0:
            levenshtein_dist, normalized_levenshtein = calculate_levenshtein_distance(
                agent_output, ground_truth
            )

    return ConversationMetrics(
        turn_efficiency=turn_efficiency,
        total_turns=total_turns,
        preference_coverage=preference_coverage,
        num_preferences_satisfied=num_satisfied,
        num_preferences_total=num_total,
        final_satisfaction=final_satisfaction,
        levenshtein_distance=levenshtein_dist,
        normalized_levenshtein=normalized_levenshtein
    )


def aggregate_metrics(
    metrics_list: t.List[ConversationMetrics]
) -> t.Dict[str, float]:
    """Aggregate metrics across multiple conversations.

    Computes mean values for each metric field.

    Args:
        metrics_list: List of ConversationMetrics from different conversations

    Returns:
        Dict with mean values for each metric
    """
    if not metrics_list:
        return {}

    # Collect values for each metric
    turn_efficiencies = [m.turn_efficiency for m in metrics_list]
    total_turns_list = [m.total_turns for m in metrics_list]
    preference_coverages = [m.preference_coverage for m in metrics_list if m.preference_coverage is not None]
    final_satisfactions = [m.final_satisfaction for m in metrics_list if m.final_satisfaction is not None]
    normalized_levenshteins = [m.normalized_levenshtein for m in metrics_list if m.normalized_levenshtein is not None]

    # Compute means
    result = {
        "mean_turn_efficiency": sum(turn_efficiencies) / len(turn_efficiencies),
        "mean_total_turns": sum(total_turns_list) / len(total_turns_list),
        "num_conversations": len(metrics_list)
    }

    if len(preference_coverages) > 0:
        result["mean_preference_coverage"] = sum(preference_coverages) / len(preference_coverages)

    if len(final_satisfactions) > 0:
        result["mean_final_satisfaction"] = sum(final_satisfactions) / len(final_satisfactions)

    if len(normalized_levenshteins) > 0:
        result["mean_normalized_levenshtein"] = sum(normalized_levenshteins) / len(normalized_levenshteins)

    return result


def compute_dataset_metrics(
    dataset,  # TrainingDataset type
    include_ground_truth: bool = False
) -> t.Dict[str, t.Any]:
    """Compute metrics for an entire TrainingDataset.

    Args:
        dataset: TrainingDataset instance
        include_ground_truth: Whether to compute Levenshtein distance (requires ground truth)

    Returns:
        Dict with aggregated metrics and per-conversation metrics
    """
    per_conversation_metrics = []

    for identifier, cache in dataset:
        # Extract preferences from cache
        all_prefs = cache.preferences if hasattr(cache, 'preferences') else None

        # Compute metrics for this conversation
        metrics = compute_conversation_metrics(
            conversation=cache.conversation,
            ground_truth=None,  # Could be added to cache if needed
            all_preferences=all_prefs
        )

        per_conversation_metrics.append({
            "identifier": identifier,
            "metrics": metrics.to_dict()
        })

    # Aggregate across all conversations
    metrics_objects = [
        ConversationMetrics(**item["metrics"])
        for item in per_conversation_metrics
    ]
    aggregated = aggregate_metrics(metrics_objects)

    return {
        "aggregated": aggregated,
        "per_conversation": per_conversation_metrics
    }
