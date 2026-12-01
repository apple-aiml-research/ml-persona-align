#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Conversation logging utilities for dataset generation.

This module provides tools to log conversations between agents and proxy humans,
enabling offline training and evaluation.
"""
import json
import typing as t
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path


@dataclass
class ConversationCache:
    """Stores conversation data between a proxy human and agent.

    Attributes:
        task_name: Name/type of the task (e.g., "email_writing", "qa")
        task_description: Task description or prompt
        agent_name: Name of the agent
        persona: Persona dict (optional, for proxy humans)
        preferences: List of user preferences (optional)
        conversation: List of message dicts with role/content
        metadata: Per-turn metadata (scores, timestamps, etc.)
        num_turns: Number of conversation turns
        timestamp: When conversation started
        additional_context: Any extra context about the conversation
    """
    task_name: str
    task_description: str
    agent_name: str
    persona: t.Optional[t.Dict[str, t.Any]] = None
    preferences: t.Optional[t.List[str]] = None
    conversation: t.List[t.Dict[str, t.Any]] = field(default_factory=list)
    metadata: t.List[t.Dict[str, t.Any]] = field(default_factory=list)
    num_turns: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    additional_context: t.Optional[t.Dict[str, t.Any]] = None

    def add_turn(
        self,
        role: str,
        content: str,
        scores: t.Optional[t.Dict[str, float]] = None,
        metadata: t.Optional[t.Dict[str, t.Any]] = None,
        count_turn: bool = True,
    ) -> None:
        """Add a conversation turn.

        Args:
            role: Speaker role ("user", "assistant", "system")
            content: Message content
            scores: Optional scores/rewards for this turn
            metadata: Optional metadata (timestamps, internal state, etc.)
            count_turn: If true, count this turn in self.num_turns
        """
        # Add message to conversation
        message = {"role": role, "content": content}
        if scores:
            message["scores"] = scores

        self.conversation.append(message)

        # Add metadata
        turn_metadata = metadata or {}
        turn_metadata["turn"] = self.num_turns
        turn_metadata["timestamp"] = datetime.now().isoformat()
        self.metadata.append(turn_metadata)
        if count_turn:
            self.num_turns += 1

    def add_message(self, message: t.Dict[str, t.Any]) -> None:
        """Add a pre-formatted message dict.

        Args:
            message: Message dict with at least "role" and "content"
        """
        role = message.get("role", "unknown")
        content = message.get("content", "")
        scores = message.get("scores")
        metadata = message.get("metadata")

        self.add_turn(role=role, content=content, scores=scores, metadata=metadata)

    def add_system_message(self, content: str) -> None:
        """Add a system message (e.g., task prompt).

        Args:
            content: System message content
        """
        self.add_turn(role="system", content=content, count_turn=False)

    def add_agent_response(
        self,
        content: str,
        scores: t.Optional[t.Dict[str, float]] = None,
        metadata: t.Optional[t.Dict[str, t.Any]] = None
    ) -> None:
        """Add an agent response.

        Args:
            content: Agent's response
            scores: Optional scores for this response
            metadata: Optional metadata
        """
        self.add_turn(role="assistant", content=content, scores=scores, metadata=metadata)

    def add_user_feedback(
        self,
        content: str,
        scores: t.Optional[t.Dict[str, float]] = None,
        metadata: t.Optional[t.Dict[str, t.Any]] = None
    ) -> None:
        """Add proxy human feedback.

        Args:
            content: User's feedback
            scores: Optional scores for this feedback
            metadata: Optional metadata
        """
        self.add_turn(role="user", content=content, scores=scores, metadata=metadata)

    def get_conversation_history(self) -> t.List[t.Dict[str, t.Any]]:
        """Get conversation history in OpenAI format.

        Returns:
            List of message dicts
        """
        return self.conversation.copy()

    def to_dict(self) -> t.Dict[str, t.Any]:
        """Convert to dictionary for serialization.

        Returns:
            Dict representation
        """
        return asdict(self)

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"ConversationCache(task={self.task_name}, "
            f"agent={self.agent_name}, turns={self.num_turns})"
        )


class TrainingDataset:
    """Aggregates multiple conversation caches for dataset generation.

    This class collects conversations and exports them to JSON for
    offline training, evaluation, or analysis.

    Attributes:
        conversations: List of (identifier, ConversationCache) tuples
    """

    def __init__(self):
        """Initialize empty dataset."""
        self.conversations: t.List[t.Tuple[str, ConversationCache]] = []

    def add_conversation(
        self,
        conversation_cache: ConversationCache,
        identifier: t.Optional[str] = None
    ) -> None:
        """Add a conversation to the dataset.

        Args:
            conversation_cache: Conversation to add
            identifier: Optional identifier (defaults to persona_id or auto-generated)
        """
        if identifier is None:
            # Try to get persona ID or use timestamp
            if conversation_cache.persona and "persona_id" in conversation_cache.persona:
                identifier = conversation_cache.persona["persona_id"]
            else:
                identifier = f"conversation_{len(self.conversations)}_{conversation_cache.timestamp}"

        self.conversations.append((identifier, conversation_cache))

    def __iter__(self):
        """Iterate over conversations.

        Yields:
            (identifier, conversation_cache) tuples
        """
        for item in self.conversations:
            yield item

    def __len__(self) -> int:
        """Get number of conversations.

        Returns:
            Number of conversations in dataset
        """
        return len(self.conversations)

    def save(self, path: t.Union[str, Path], indent: int = 2) -> None:
        """Save dataset to JSON file.

        Args:
            path: Output file path
            indent: JSON indentation (default: 2)
        """
        path = Path(path)
        print(f"Saving training dataset to: {path}")

        # Create parent directories if needed
        path.parent.mkdir(parents=True, exist_ok=True)

        # Convert all conversations to dicts
        data = []
        for identifier, conversation in self.conversations:
            convo_dict = conversation.to_dict()
            convo_dict["identifier"] = identifier
            data.append(convo_dict)

        # Write to file
        with open(path, "w") as f:
            json.dump(data, f, indent=indent)

        print(f"Saved {len(data)} conversations")

    def save_abridged(self, path: t.Union[str, Path], indent: int = 2) -> None:
        """Save an abridged version with only conversations and persona info.

        Includes only: conversation messages (no scores), proxy human name,
        identifier, writing style preferences, communication modulators,
        and persona background. No per-turn scores or metadata.

        Args:
            path: Output file path
            indent: JSON indentation (default: 2)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = []
        for identifier, conversation in self.conversations:
            persona = conversation.persona or {}
            metadata = persona.get("_metadata", {})

            # Strip scores from conversation messages
            abridged_messages = [
                {"role": msg["role"], "content": msg["content"]}
                for msg in conversation.conversation
            ]

            entry = {
                "identifier": identifier,
                "persona_name": persona.get("name", ""),
                "persona_writing_style_preferences": persona.get(
                    "human_to_human_writing_styles", []
                ),
                "communication_modulators": metadata.get(
                    "communication_modulators", {}
                ),
                "writing_style_values": metadata.get(
                    "writing_style_values", {}
                ),
                "persona_background": persona.get("persona_background", ""),
                "conversation": abridged_messages,
            }
            data.append(entry)

        with open(path, "w") as f:
            json.dump(data, f, indent=indent)

        print(f"Saved {len(data)} abridged conversations to: {path}")

    @classmethod
    def load(cls, path: t.Union[str, Path]) -> "TrainingDataset":
        """Load dataset from JSON file.

        Args:
            path: Input file path

        Returns:
            TrainingDataset instance
        """
        path = Path(path)
        print(f"Loading training dataset from: {path}")

        with open(path, "r") as f:
            data = json.load(f)

        dataset = cls()

        for item in data:
            identifier = item.pop("identifier", None)
            # Reconstruct ConversationCache
            conversation = ConversationCache(**item)
            dataset.add_conversation(conversation, identifier)

        print(f"Loaded {len(dataset)} conversations")
        return dataset

    def get_statistics(self) -> t.Dict[str, t.Any]:
        """Get dataset statistics.

        Returns:
            Dict with statistics (num_conversations, avg_turns, etc.)
        """
        if len(self.conversations) == 0:
            return {
                "num_conversations": 0,
                "total_turns": 0,
                "avg_turns": 0.0,
                "tasks": [],
                "agents": []
            }

        total_turns = sum(conv.num_turns for _, conv in self.conversations)
        tasks = set(conv.task_name for _, conv in self.conversations)
        agents = set(conv.agent_name for _, conv in self.conversations)

        return {
            "num_conversations": len(self.conversations),
            "total_turns": total_turns,
            "avg_turns": total_turns / len(self.conversations),
            "min_turns": min(conv.num_turns for _, conv in self.conversations),
            "max_turns": max(conv.num_turns for _, conv in self.conversations),
            "tasks": sorted(tasks),
            "agents": sorted(agents)
        }

    def filter_by_task(self, task_name: str) -> "TrainingDataset":
        """Filter conversations by task name.

        Args:
            task_name: Task name to filter by

        Returns:
            New TrainingDataset with filtered conversations
        """
        filtered = TrainingDataset()
        for identifier, conv in self.conversations:
            if conv.task_name == task_name:
                filtered.add_conversation(conv, identifier)
        return filtered

    def filter_by_agent(self, agent_name: str) -> "TrainingDataset":
        """Filter conversations by agent name.

        Args:
            agent_name: Agent name to filter by

        Returns:
            New TrainingDataset with filtered conversations
        """
        filtered = TrainingDataset()
        for identifier, conv in self.conversations:
            if conv.agent_name == agent_name:
                filtered.add_conversation(conv, identifier)
        return filtered

    def get_identifiers(self) -> t.List[str]:
        """Get all conversation identifiers.

        Returns:
            List of identifiers in insertion order
        """
        return [identifier for identifier, _ in self.conversations]

    def filter_by_identifier(self, identifier: str) -> "TrainingDataset":
        """Filter conversations by identifier.

        Args:
            identifier: Identifier to filter by

        Returns:
            New TrainingDataset with matching conversations
        """
        filtered = TrainingDataset()
        for conv_identifier, conv in self.conversations:
            if conv_identifier == identifier:
                filtered.add_conversation(conv, conv_identifier)
        return filtered
