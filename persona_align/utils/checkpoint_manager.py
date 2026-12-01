#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Checkpoint Manager - Save and resume batch processing progress.

This module provides checkpointing functionality for BatchRunner to enable
resumption after interruptions.
"""
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional
from pathlib import Path
from datetime import datetime


@dataclass
class Checkpoint:
    """Checkpoint data for batch processing.

    Attributes:
        timestamp: When checkpoint was created
        turn: Current turn number
        num_conversations: Total number of conversations
        num_completed: Number of completed conversations
        conversation_states: Serialized conversation states
        config: Serialized batch config
        metadata: Additional metadata
    """
    timestamp: str
    turn: int
    num_conversations: int
    num_completed: int
    conversation_states: List[Dict[str, Any]]
    config: Dict[str, Any]
    metadata: Dict[str, Any]


class CheckpointManager:
    """Manages checkpointing for batch processing.

    Handles saving and loading checkpoint data to/from disk.
    """

    def __init__(self, checkpoint_dir: Path):
        """Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to save checkpoints
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        turn: int,
        conversation_states: List[Any],
        config: Any,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Path:
        """Save checkpoint to disk.

        Args:
            turn: Current turn number
            conversation_states: List of ConversationState objects
            config: BatchConfig object
            metadata: Optional additional metadata

        Returns:
            Path to saved checkpoint file
        """
        # Serialize conversation states
        serialized_states = []
        for state in conversation_states:
            serialized_state = {
                "persona_name": state.proxy_human.persona.name,
                "task_type": state.task["type"],
                "conversation_history": state.conversation_history,
                "turn": state.turn,
                "is_done": state.is_done,
                "final_satisfaction": state.final_satisfaction,
            }
            serialized_states.append(serialized_state)

        # Serialize config (minimal - just what's needed for resume)
        serialized_config = {
            "max_turns": config.get("max_turns"),
            "num_agents": config.get("num_agents"),
            "satisfaction_threshold": config.get("satisfaction_threshold"),
        }

        # Create checkpoint
        checkpoint = Checkpoint(
            timestamp=datetime.now().isoformat(),
            turn=turn,
            num_conversations=len(conversation_states),
            num_completed=sum(1 for s in conversation_states if s.is_done),
            conversation_states=serialized_states,
            config=serialized_config,
            metadata=metadata or {}
        )

        # Save to file
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_path = self.checkpoint_dir / f"checkpoint_turn_{turn}_{timestamp_str}.json"

        with open(checkpoint_path, 'w') as f:
            json.dump(asdict(checkpoint), f, indent=2)

        return checkpoint_path

    def load_checkpoint(self, checkpoint_path: Path) -> Checkpoint:
        """Load checkpoint from disk.

        Args:
            checkpoint_path: Path to checkpoint file

        Returns:
            Checkpoint object

        Raises:
            FileNotFoundError: If checkpoint file doesn't exist
            json.JSONDecodeError: If checkpoint file is malformed
        """
        with open(checkpoint_path, 'r') as f:
            data = json.load(f)

        return Checkpoint(**data)

    def list_checkpoints(self) -> List[Path]:
        """List all checkpoint files in directory.

        Returns:
            List of checkpoint file paths, sorted by modification time (newest first)
        """
        checkpoints = list(self.checkpoint_dir.glob("checkpoint_*.json"))
        return sorted(checkpoints, key=lambda p: p.stat().st_mtime, reverse=True)

    def get_latest_checkpoint(self) -> Optional[Path]:
        """Get the most recent checkpoint file.

        Returns:
            Path to latest checkpoint, or None if no checkpoints exist
        """
        checkpoints = self.list_checkpoints()
        return checkpoints[0] if checkpoints else None

    def delete_checkpoint(self, checkpoint_path: Path) -> None:
        """Delete a checkpoint file.

        Args:
            checkpoint_path: Path to checkpoint to delete
        """
        checkpoint_path.unlink()

    def cleanup_old_checkpoints(self, keep_last_n: int = 5) -> None:
        """Delete old checkpoints, keeping only the most recent N.

        Args:
            keep_last_n: Number of recent checkpoints to keep
        """
        checkpoints = self.list_checkpoints()

        for checkpoint in checkpoints[keep_last_n:]:
            checkpoint.unlink()
