#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Preference manipulation and consolidation mixin for AdaptiveLLMAgent.
"""
from typing import Any  # Any required: heterogeneous dicts for LLM messages

from .types import ExtractedPreferences, LearnedPreference
from ...prompts import (
    PREFERENCE_CONSOLIDATION_SYSTEM,
    preference_consolidation_prompt,
    format_learned_preferences,
)


class AdaptiveConsolidation:
    """Mixin providing preference manipulation and LLM consolidation.

    Requires the mixing class to expose:
    - ``learned_preferences`` property (list[LearnedPreference], get/set)
    - ``_active_key`` property (str)
    - ``_active_user_id`` attribute (str | None)
    - ``_update_count`` property (int)
    - ``backend`` attribute with ``send_message`` / ``send_batch`` methods
    """

    def _set_active_key(self, key: str) -> None:
        """Set _active_user_id from a raw key string (maps __global__ back to None)."""
        self._active_user_id = None if key == "__global__" else key

    def _add_preferences(
        self,
        extracted: ExtractedPreferences,
        source_feedback: str,
        reward: float | None = None,
    ) -> None:
        """Append non-duplicate preferences from an extraction result."""
        turn = self._update_count
        category_mapping = {
            "style": extracted.style_preferences,
            "format": extracted.format_preferences,
            "content": extracted.content_preferences,
            "tone": extracted.tone_preferences,
            "avoid": extracted.things_to_avoid,
        }
        for category, prefs in category_mapping.items():
            for pref_text in prefs:
                if not pref_text.strip():
                    continue
                if self._is_duplicate(category, pref_text):
                    continue
                self.learned_preferences.append(LearnedPreference(
                    category=category,
                    text=pref_text.strip(),
                    source_feedback=source_feedback,
                    turn_number=turn,
                    reward=reward,
                ))

    def _is_duplicate(self, category: str, new_text: str) -> bool:
        """Return True if new_text is a substring match of an existing preference."""
        new_lower = new_text.lower().strip()
        for pref in self.learned_preferences:
            if pref.category != category:
                continue
            existing_lower = pref.text.lower()
            if new_lower in existing_lower or existing_lower in new_lower:
                return True
        return False

    def _build_prefs_from_extracted(
        self,
        extracted: ExtractedPreferences,
        source_feedback: str,
        reward: float | None,
    ) -> list[LearnedPreference]:
        """Build a LearnedPreference list from an ExtractedPreferences result."""
        turn = self._update_count
        category_mapping = {
            "style": extracted.style_preferences,
            "format": extracted.format_preferences,
            "content": extracted.content_preferences,
            "tone": extracted.tone_preferences,
            "avoid": extracted.things_to_avoid,
        }
        prefs: list[LearnedPreference] = []
        for category, pref_texts in category_mapping.items():
            for text in pref_texts:
                if not text.strip():
                    continue
                prefs.append(LearnedPreference(
                    category=category,
                    text=text.strip(),
                    source_feedback=source_feedback,
                    turn_number=turn,
                    reward=reward,
                ))
        return prefs

    def _format_preferences_for_prompt(self) -> str:
        """Format learned preferences as a system prompt addition."""
        if not self.learned_preferences:
            return ""
        by_category: dict[str, list[str]] = {}
        for pref in self.learned_preferences:
            if pref.category not in by_category:
                by_category[pref.category] = []
            by_category[pref.category].append(pref.text)
        return format_learned_preferences(by_category)

    def _consolidate_preferences(self) -> None:
        """Consolidate preferences via LLM for the active user.

        Merges duplicates, resolves contradictions (newer wins), and generalises
        task-specific items. Replaces the current preference list.
        """
        current_prefs_text = self._format_preferences_for_prompt()
        if not current_prefs_text:
            return

        messages = [
            {"role": "system", "content": PREFERENCE_CONSOLIDATION_SYSTEM},
            {"role": "user", "content": preference_consolidation_prompt(current_prefs_text)},
        ]
        response = self.backend.send_message(
            messages=messages,
            response_format=ExtractedPreferences,
            temperature=0.3,
            max_tokens=1024,
        )
        self.learned_preferences = self._build_prefs_from_extracted(
            ExtractedPreferences(**response), source_feedback="consolidated", reward=None
        )

    def _run_consolidation(self, users_needing_consolidation: set[str]) -> None:
        """Run consolidation for all triggered users, batching LLM calls when possible."""
        if not users_needing_consolidation:
            return

        saved_user_id = self._active_user_id

        if len(users_needing_consolidation) == 1:
            user_key = next(iter(users_needing_consolidation))
            self._set_active_key(user_key)
            self._consolidate_preferences()
            self._active_user_id = saved_user_id
            return

        consolidation_keys: list[str] = []
        consolidation_messages: list[list[dict[str, str]]] = []
        for user_key in users_needing_consolidation:
            self._set_active_key(user_key)
            current_prefs_text = self._format_preferences_for_prompt()
            if not current_prefs_text:
                continue
            consolidation_keys.append(user_key)
            consolidation_messages.append([
                {"role": "system", "content": PREFERENCE_CONSOLIDATION_SYSTEM},
                {"role": "user", "content": preference_consolidation_prompt(current_prefs_text)},
            ])

        self._active_user_id = saved_user_id

        if not consolidation_messages:
            return

        consolidation_responses = self.backend.send_batch(
            batch_messages=consolidation_messages,
            temperature=0.3,
            max_tokens=1024,
            response_format=ExtractedPreferences,
        )
        for user_key, resp in zip(consolidation_keys, consolidation_responses):
            self._set_active_key(user_key)
            self.learned_preferences = self._build_prefs_from_extracted(
                ExtractedPreferences(**resp), source_feedback="consolidated", reward=None
            )
        self._active_user_id = saved_user_id
