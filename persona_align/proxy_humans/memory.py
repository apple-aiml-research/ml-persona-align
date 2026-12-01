#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Memory systems for proxy humans.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Any, List, Optional, Dict


@dataclass
class MemoryItem:
    """Single memory item in a proxy human's episodic memory.

    Attributes:
        source: Who produced this memory — "proxy_human" for the proxy human's
                own thoughts/actions, "external" for incoming messages from
                the agent or other sources.
        content: Content (can be string or dict)
        type: Category of memory — "stimulus" (incoming message),
              "internal_thought" (proxy human reasoning), "action" (proxy
              human output), "feedback" (proxy human feedback on agent),
              or "consolidated" (summarized memories).
        timestamp: ISO-format timestamp
    """
    source: str  # "proxy_human" or "external"
    content: Any
    type: str  # "stimulus", "internal_thought", "action", "feedback", "consolidated"
    timestamp: str

    def __post_init__(self):
        """Ensure timestamp is set."""
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()


class EpisodicMemory:
    """Recent event memory with sliding window.

    Maintains a fixed prefix of important memories and a lookback window
    of recent memories.
    """

    def __init__(self, fixed_prefix_length: int = 20, lookback_length: int = 100):
        """Initialize episodic memory.

        Args:
            fixed_prefix_length: Number of early memories to always keep
            lookback_length: Number of recent memories to retrieve
        """
        self.memory: List[MemoryItem] = []  # All committed memories
        self.current_episode: List[MemoryItem] = []  # Temporary buffer
        self.fixed_prefix_length = fixed_prefix_length
        self.lookback_length = lookback_length

    def store(self, item: MemoryItem):
        """Add to current episode.

        Args:
            item: Memory item to store
        """
        self.current_episode.append(item)

    def commit_episode(self):
        """Move current_episode to permanent memory."""
        self.memory.extend(self.current_episode)
        self.current_episode = []

    def retrieve_recent(
        self,
        item_type: Optional[str] = None
    ) -> List[MemoryItem]:
        """Get fixed_prefix + last lookback_length items.

        Args:
            item_type: Optional filter by type

        Returns:
            List of memory items
        """
        all_memories = self.memory + self.current_episode

        # Filter by type if specified
        if item_type:
            all_memories = [m for m in all_memories if m.type == item_type]

        # Return fixed prefix + recent lookback
        if len(all_memories) <= self.fixed_prefix_length + self.lookback_length:
            return all_memories

        prefix = all_memories[:self.fixed_prefix_length]
        recent = all_memories[-self.lookback_length:]

        return prefix + recent

    def retrieve_all(self, item_type: Optional[str] = None) -> List[MemoryItem]:
        """Get all memories.

        Args:
            item_type: Optional filter by type

        Returns:
            List of all memory items
        """
        all_memories = self.memory + self.current_episode

        if item_type:
            return [m for m in all_memories if m.type == item_type]

        return all_memories

    def clear(self):
        """Clear all memories."""
        self.memory = []
        self.current_episode = []


class SemanticMemory:
    """Long-term knowledge with retrieval.

    Uses simple keyword matching initially. Can be enhanced with
    embedding-based retrieval later.
    """

    def __init__(self):
        """Initialize semantic memory."""
        self.memories: List[Dict[str, Any]] = []

    def store(self, value: Dict[str, Any]):
        """Add to semantic memory.

        Args:
            value: Memory dict (should contain 'content' and optionally 'tags')
        """
        memory = {
            "content": value.get("content", ""),
            "tags": value.get("tags", []),
            "timestamp": datetime.now().isoformat(),
            **{k: v for k, v in value.items() if k not in ["content", "tags"]}
        }
        self.memories.append(memory)

    def retrieve_relevant(
        self,
        query: str,
        top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """Retrieve memories relevant to query.

        Uses simple keyword matching. Can be enhanced with embeddings.

        Args:
            query: Search query
            top_k: Maximum number of results

        Returns:
            List of relevant memories
        """
        query_lower = query.lower()
        query_words = set(query_lower.split())

        # Score memories by keyword overlap
        scored_memories = []
        for memory in self.memories:
            content = str(memory.get("content", "")).lower()
            tags = memory.get("tags", [])

            # Count matching words
            content_words = set(content.split())
            overlap = len(query_words & content_words)

            # Boost score if query matches tags
            tag_boost = sum(1 for tag in tags if tag.lower() in query_lower)
            score = overlap + (tag_boost * 2)

            if score > 0:
                scored_memories.append((score, memory))

        # Sort by score and return top_k
        scored_memories.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored_memories[:top_k]]

    def retrieve_all(self) -> List[Dict[str, Any]]:
        """Get all semantic memories.

        Returns:
            List of all memories
        """
        return self.memories.copy()

    def clear(self):
        """Clear all semantic memories."""
        self.memories = []
