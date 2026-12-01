#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Conversation state for batch processing.
"""
from dataclasses import dataclass, field

from ..agents import BaseAgent
from ..proxy_humans import BaseProxyHuman
from ..dataset_utils import ConversationCache


@dataclass
class ConversationState:
    """State for a single conversation in the batch.

    Attributes:
        task: Task dictionary
        proxy_human: ProxyHuman instance
        agent: Agent instance for this conversation (for independent learning)
        user_id: Identifier used to key per-user learning on a shared agent
        conversation_history: List of messages including initial prompt
        system_prompt: System prompt the agent actually generated under. A
            shared agent rebuilds this per task, so training must read it from
            here rather than from the agent, which holds the most recent task.
        turn: Current turn number
        is_done: Whether conversation is complete
        final_satisfaction: Final satisfaction score (if available)
        logger: Optional ConversationCache for logging
    """
    task: dict[str, object]  # Any required: task dict has mixed value types
    proxy_human: BaseProxyHuman
    agent: BaseAgent
    user_id: str | None = None
    conversation_history: list[dict[str, object]] = field(default_factory=list)  # Any required: message dicts
    system_prompt: str | None = None
    turn: int = 0
    is_done: bool = False
    final_satisfaction: float | None = None
    style_reward: float | None = None
    logger: ConversationCache | None = None
