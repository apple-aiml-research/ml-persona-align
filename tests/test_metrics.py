#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for deterministic metrics functions.
"""
from persona_align.dataset_utils import ConversationCache, TrainingDataset
from persona_align.metrics import (
    calculate_levenshtein_distance,
    calculate_preference_coverage,
    calculate_turn_efficiency,
    compute_conversation_metrics,
    compute_dataset_metrics,
)


def test_levenshtein_distance_similar_strings():
    agent_output = "Dear Sir, I would like to cancel my subscription effective immediately"
    ground_truth = "Dear Sir, I would like to cancel my subscription. Please process this immediately"
    distance, normalized = calculate_levenshtein_distance(agent_output, ground_truth)
    assert isinstance(distance, int)
    assert distance > 0
    assert 0.0 <= normalized <= 1.0


def test_levenshtein_distance_identical_strings():
    text = "Hello world"
    distance, normalized = calculate_levenshtein_distance(text, text)
    assert distance == 0
    assert normalized == 0.0


def test_preference_coverage_partial():
    all_preferences = [
        "Use formal tone",
        "Keep it concise",
        "Include action items",
        "Use bullet points",
        "End with a call to action",
    ]
    satisfied = ["Use formal tone", "Keep it concise", "Include action items"]
    coverage = calculate_preference_coverage(satisfied, all_preferences)
    assert coverage == 3 / 5


def test_preference_coverage_all_satisfied():
    prefs = ["pref1", "pref2", "pref3"]
    coverage = calculate_preference_coverage(prefs, prefs)
    assert coverage == 1.0


def test_preference_coverage_none_satisfied():
    all_prefs = ["pref1", "pref2"]
    coverage = calculate_preference_coverage([], all_prefs)
    assert coverage == 0.0


def test_preference_coverage_empty_preferences():
    coverage = calculate_preference_coverage([], [])
    assert coverage == 1.0


def test_turn_efficiency_reaches_threshold():
    conversation = [
        {"role": "assistant", "content": "Here's a draft...", "scores": {"satisfaction": 0.5}},
        {"role": "user", "content": "Please make it more formal"},
        {"role": "assistant", "content": "Here's a formal version...", "scores": {"satisfaction": 0.7}},
        {"role": "user", "content": "Better, but add action items"},
        {"role": "assistant", "content": "Here's the final version...", "scores": {"satisfaction": 0.95}},
        {"role": "user", "content": "Perfect!"},
    ]
    turns = calculate_turn_efficiency(conversation, satisfaction_threshold=0.9)
    assert turns == 5  # first turn with satisfaction >= 0.9 is index 4 (turn 5)


def test_turn_efficiency_never_reaches_threshold():
    conversation = [
        {"role": "assistant", "content": "Draft", "scores": {"satisfaction": 0.5}},
        {"role": "user", "content": "Feedback"},
    ]
    turns = calculate_turn_efficiency(conversation, satisfaction_threshold=0.9)
    assert turns == len(conversation)


def test_compute_conversation_metrics_all_fields():
    conversation = [
        {"role": "assistant", "content": "I'll help you.", "scores": {"satisfaction": 0.4}},
        {"role": "user", "content": "More formal.", "scores": {"num_satisfied": 2, "num_unsatisfied": 3}},
        {"role": "assistant", "content": "Here's a formal version with proper structure...", "scores": {"satisfaction": 0.8}},
        {"role": "user", "content": "Much better!", "scores": {"satisfaction": 1.0, "num_satisfied": 5, "num_unsatisfied": 0}},
    ]
    all_prefs = ["Use formal tone", "Keep it concise", "Include action items", "Professional structure", "Clear subject line"]
    ground_truth = "Here's a formal version with proper structure and clear action items"

    metrics = compute_conversation_metrics(
        conversation=conversation,
        ground_truth=ground_truth,
        all_preferences=all_prefs,
        satisfied_preferences=all_prefs,
    )

    assert metrics.total_turns == len(conversation)
    assert metrics.preference_coverage == 1.0
    assert metrics.num_preferences_satisfied == 5
    assert metrics.num_preferences_total == 5
    assert metrics.final_satisfaction == 1.0
    assert isinstance(metrics.levenshtein_distance, int)
    assert 0.0 <= metrics.normalized_levenshtein <= 1.0


def test_compute_dataset_metrics():
    dataset = TrainingDataset()

    cache1 = ConversationCache(task_name="email_writing", task_description="Write email", agent_name="FastAgent")
    cache1.add_agent_response("Draft 1", scores={"satisfaction": 0.6})
    cache1.add_user_feedback("Refine", scores={"num_satisfied": 3, "num_unsatisfied": 2})
    cache1.add_agent_response("Draft 2", scores={"satisfaction": 1.0})
    cache1.add_user_feedback("Perfect!", scores={"num_satisfied": 5, "num_unsatisfied": 0})
    cache1.preferences = ["pref1", "pref2", "pref3", "pref4", "pref5"]

    cache2 = ConversationCache(task_name="email_writing", task_description="Write email", agent_name="SlowAgent")
    for i in range(5):
        satisfaction = 0.2 * (i + 1)
        cache2.add_agent_response(f"Draft {i+1}", scores={"satisfaction": satisfaction})
        if satisfaction < 0.9:
            cache2.add_user_feedback("Keep trying", scores={"num_satisfied": i + 1, "num_unsatisfied": 5 - i - 1})
    cache2.preferences = ["pref1", "pref2", "pref3", "pref4", "pref5"]

    cache3 = ConversationCache(task_name="email_writing", task_description="Write email", agent_name="MediumAgent")
    cache3.add_agent_response("Draft", scores={"satisfaction": 0.7})
    cache3.add_user_feedback("Good enough", scores={"num_satisfied": 4, "num_unsatisfied": 1})
    cache3.preferences = ["pref1", "pref2", "pref3", "pref4", "pref5"]

    dataset.add_conversation(cache1, "conv1_fast")
    dataset.add_conversation(cache2, "conv2_slow")
    dataset.add_conversation(cache3, "conv3_medium")

    results = compute_dataset_metrics(dataset)

    assert results["aggregated"]["num_conversations"] == 3
    assert "mean_turn_efficiency" in results["aggregated"]
    assert len(results["per_conversation"]) == 3

    identifiers = {item["identifier"] for item in results["per_conversation"]}
    assert identifiers == {"conv1_fast", "conv2_slow", "conv3_medium"}
