#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Base agent class for PersonaAlign.

This module provides an abstraction that works with standard OpenAI-style conversation histories.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from datetime import datetime


class BaseAgent(ABC):
    """Abstract base class for agents.

    Agents interact with proxy humans through a conversation interface,
    generating responses and optionally learning from feedback.
    """

    def __init__(
        self,
        name: str,
        config: Optional[Dict[str, Any]] = None
    ):
        """Initialize agent.

        Args:
            name: Agent identifier
            config: Optional configuration dictionary
        """
        self.name = name
        self.config = config or {}
        self.conversation_history: List[Dict[str, str]] = []
        self.system_prompt: Optional[str] = None
        self._is_done = False

    @abstractmethod
    def act(self, conversation_history: List[Dict[str, str]]) -> str:
        """Generate a response based on conversation history.

        Args:
            conversation_history: List of messages in OpenAI format
                Each message is a dict with 'role' (system/user/assistant)
                and 'content' (message text)

        Returns:
            Agent's response as a string

        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        pass

    def prepare_messages(self, conversation_history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Build messages ready for LLM inference.

        Prepends system prompt to the conversation.
        Used by BatchRunner for multi-agent batching - each agent prepares its
        messages, then all are sent to a shared backend in one batch.

        Args:
            conversation_history: List of messages in OpenAI format

        Returns:
            Complete message list ready for LLM (system prompt + history)
        """
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(conversation_history)
        return messages

    def act_batch(self, conversation_histories: List[List[Dict[str, str]]]) -> List[str]:
        """Generate responses for multiple conversation histories at once.

        Default implementation: loop through and call act() for each.
        Subclasses can override for true batched processing (e.g., LLMAgent with vLLM).

        Args:
            conversation_histories: List of conversation histories, where each
                history is a list of messages in OpenAI format

        Returns:
            List of agent responses (one per conversation history)

        Note:
            For optimal performance with vLLM backend, subclasses should override
            this method to use the backend's native batch processing.
        """
        return [self.act(history) for history in conversation_histories]

    def update(
        self,
        feedback: str,
        reward: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Update agent based on feedback and reward.

        This method enables online learning. Default implementation
        is a no-op stub. Override in subclasses for learning agents.

        Args:
            feedback: Textual feedback from proxy human
            reward: Optional numerical reward signal
            metadata: Optional additional context
        """
        pass

    def update_batch(self, inputs: List[Dict[str, Any]]) -> None:
        """Batch update agent from multiple feedback items.

        Default implementation calls update() sequentially.
        Override in subclasses to parallelise with send_batch.

        Args:
            inputs: List of dicts with keys ``feedback``, ``agent_output``
                (optional), ``user_id`` (optional), ``reward`` (optional),
                ``conversation_history`` (optional).
        """
        for item in inputs:
            if item.get("user_id") is not None and hasattr(self, "set_active_user"):
                self.set_active_user(item["user_id"])
            # Forward all metadata keys (everything except feedback/reward/user_id)
            metadata = {k: v for k, v in item.items()
                        if k not in ("feedback", "reward", "user_id")}
            self.update(
                feedback=item["feedback"],
                reward=item.get("reward"),
                metadata=metadata,
            )

    def postprocess_response(self, raw_content: str) -> str:
        """Post-process raw LLM output before it enters conversation history.

        Called by BatchRunner after send_batch. Override in subclasses that
        need to strip wrapper tags (e.g. <thinking>/<response>).

        Default: identity (return content unchanged).
        """
        return raw_content

    def reset(self) -> None:
        """Reset agent state for a new conversation."""
        self.conversation_history = []
        self._is_done = False

    def set_system_prompt(self, prompt: str) -> None:
        """Set or update the agent's system prompt.

        Args:
            prompt: System prompt string
        """
        self.system_prompt = prompt

    def is_done(self) -> bool:
        """Check if agent has finished its task.

        Returns:
            True if agent is done, False otherwise
        """
        return self._is_done

    def mark_done(self) -> None:
        """Mark agent as done with current task."""
        self._is_done = True

    def add_to_history(self, role: str, content: str) -> None:
        """Add a message to conversation history.

        Args:
            role: Message role (system/user/assistant)
            content: Message content
        """
        self.conversation_history.append({
            "role": role,
            "content": content
        })

    def get_full_history(self) -> List[Dict[str, str]]:
        """Get full conversation history including system prompt.

        Returns:
            Complete conversation history
        """
        history = []
        if self.system_prompt:
            history.append({"role": "system", "content": self.system_prompt})
        history.extend(self.conversation_history)
        return history

    def to_dict(self) -> Dict[str, Any]:
        """Serialize agent state to dictionary.

        Returns:
            Dictionary containing agent state
        """
        return {
            "name": self.name,
            "type": self.__class__.__name__,
            "config": self.config,
            "system_prompt": self.system_prompt,
            "conversation_history": self.conversation_history,
            "is_done": self._is_done,
            "timestamp": datetime.now().isoformat()
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
