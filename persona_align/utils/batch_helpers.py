#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Batch runner helper functions for result computation and message flattening.
"""
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@runtime_checkable
class SupportsActiveUser(Protocol):
    def set_active_user(self, user_id: str) -> None: ...


@runtime_checkable
class SupportsActiveUserPersona(Protocol):
    def set_active_user_persona(self, user_id: str, persona_data: dict) -> None: ...


@runtime_checkable
class SupportsTaskPrompt(Protocol):
    def set_task_prompt(self, task_description: str) -> None: ...


@runtime_checkable
class SupportsTaskType(Protocol):
    def set_task_type(self, task_type: str) -> None: ...


@runtime_checkable
class HasGenerationParams(Protocol):
    max_tokens: int | None
    temperature: float


@runtime_checkable
class SupportsLoRA(Protocol):
    def get_lora_request(self) -> object | None: ...


def set_active_user_if_supported(agent: object, user_id: str | None) -> None:
    """Set active user on agent if it supports per-user learning."""
    if user_id and isinstance(agent, SupportsActiveUser):
        agent.set_active_user(user_id)


@dataclass
class FlattenedMessages:
    """Result of flattening per-conversation message lists."""
    flat: list[list[dict[str, object]]] = field(default_factory=list)  # Any required: message dicts
    slices: dict[int, tuple[int, int]] = field(default_factory=dict)


def flatten_msg_lists(
    indices: list[int],
    msgs_per_conv: dict[int, list[list[dict[str, object]]]],  # Any required: message dicts
) -> FlattenedMessages:
    """Flatten per-conversation message lists into one flat list.

    Returns:
        FlattenedMessages with flat list and slices[idx] = (start, end).
    """
    result = FlattenedMessages()
    for idx in indices:
        conv_msgs = msgs_per_conv.get(idx, [])
        if not conv_msgs:
            result.slices[idx] = (len(result.flat), len(result.flat))
            continue
        start = len(result.flat)
        result.flat.extend(conv_msgs)
        result.slices[idx] = (start, len(result.flat))
    return result


def compute_results(
    conversation_states: list[object],  # Any required: ConversationState instances
    total_time: float,
    dataset: object | None,  # Any required: TrainingDataset or None
    verbose: bool,
) -> dict[str, object]:  # Any required: mixed result dict
    """Compute final statistics and package results."""
    num_conversations = len(conversation_states)
    num_completed = sum(1 for state in conversation_states if state.is_done or state.turn > 0)
    num_failed = num_conversations - num_completed

    avg_turns = sum(state.turn for state in conversation_states) / num_conversations if num_conversations > 0 else 0.0

    satisfactions = [
        state.final_satisfaction
        for state in conversation_states
        if state.final_satisfaction is not None
    ]
    avg_satisfaction = sum(satisfactions) / len(satisfactions) if satisfactions else None

    conversations = []
    if dataset is not None:
        for state in conversation_states:
            if state.logger:
                dataset.add_conversation(state.logger)
                conversations.append(state.logger)

    return {
        'num_conversations': num_conversations,
        'num_completed': num_completed,
        'num_failed': num_failed,
        'avg_turns': avg_turns,
        'avg_satisfaction': avg_satisfaction,
        'total_time': total_time,
        'conversations': conversations
    }
