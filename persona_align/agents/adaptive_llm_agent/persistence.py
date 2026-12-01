#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Persistence mixin for AdaptiveLLMAgent: export, import, save, load, and reset learning state.
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .types import LearnedPreference


class AdaptiveLearningPersistence:
    """Mixin providing persistence operations for AdaptiveLLMAgent.

    Requires the mixing class to expose:
    - ``_active_key`` property
    - ``_active_user_id`` attribute
    - ``_user_preferences`` dict
    - ``_user_update_counts`` dict
    """

    def reset_learning(self, user_id: str | None = None) -> None:
        """Reset learned preferences for one user or all users.

        Args:
            user_id: If provided, reset only that user's preferences.
                     If None, reset the currently active user's preferences.
                     Pass '__all__' to wipe every user's state.
        """
        if user_id == '__all__':
            self._user_preferences.clear()
            self._user_update_counts.clear()
        else:
            key = str(user_id) if user_id is not None else self._active_key
            self._user_preferences[key] = []
            self._user_update_counts[key] = 0

    def get_update_count(self) -> int:
        """Get number of learning updates received for the active user."""
        return self._update_count

    def get_learned_preferences(self, user_id: str | None = None) -> list[dict[str, Any]]:  # Any required: heterogeneous preference dict
        """Get learned preferences as dicts.

        Args:
            user_id: User to query. Defaults to the active user.
        """
        key = str(user_id) if user_id is not None else self._active_key
        return [p.to_dict() for p in self._user_preferences.get(key, [])]

    def export_learning(self) -> dict[str, Any]:  # Any required: nested heterogeneous export dict
        """Export all per-user learned state for persistence.

        Returns:
            Dictionary with preferences for every known user.
        """
        return {
            "agent_name": self.name,
            "active_user_id": self._active_user_id,
            "users": {
                uid: {
                    "update_count": self._user_update_counts.get(uid, 0),
                    "preferences": [p.to_dict() for p in prefs],
                }
                for uid, prefs in self._user_preferences.items()
            },
            "exported_at": datetime.now().isoformat(),
        }

    def save_learning(self, path: str | Path) -> None:
        """Save all per-user learned preferences to a JSON file.

        Args:
            path: Destination file path (.json).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            json.dump(self.export_learning(), f, indent=2)

    def import_learning(self, data: dict[str, Any]) -> None:  # Any required: heterogeneous import dict
        """Import learned state produced by export_learning().

        Args:
            data: Dictionary from export_learning()
        """
        self._active_user_id = data.get("active_user_id")
        self._user_preferences = {}
        self._user_update_counts = {}
        for uid, state in data.get("users", {}).items():
            self._user_update_counts[uid] = state["update_count"]
            self._user_preferences[uid] = [
                LearnedPreference(
                    category=p["category"],
                    text=p["text"],
                    source_feedback=p["source_feedback"],
                    turn_number=p["turn_number"],
                    reward=p["reward"],
                    timestamp=datetime.fromisoformat(p["timestamp"]),
                )
                for p in state["preferences"]
            ]
