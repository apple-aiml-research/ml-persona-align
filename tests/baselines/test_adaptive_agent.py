#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for AdaptiveLLMAgent preference extraction, storage, and prompt formatting.
"""
from persona_align.agents import AdaptiveLLMAgent
from persona_align.agents.adaptive_llm_agent import LearnedPreference
from tests.baselines.conftest import adaptive_backend_with_extraction, history


class TestAdaptiveLLMAgent:
    """Test preference extraction, storage, dedup, consolidation, prompt formatting."""

    def _make_agent(self, prefs_dict: dict | None = None) -> AdaptiveLLMAgent:
        if prefs_dict is None:
            prefs_dict = {
                "style_preferences": ["be concise"],
                "format_preferences": [],
                "content_preferences": [],
                "tone_preferences": [],
                "things_to_avoid": [],
            }
        backend = adaptive_backend_with_extraction(prefs_dict)
        return AdaptiveLLMAgent(
            name="adaptive", llm_backend=backend, max_preferences_per_category=3
        )

    def test_preferences_added_after_update(self) -> None:
        agent = self._make_agent()
        agent.set_active_user("u1")
        agent.update("be concise", reward=0.5, metadata={"agent_output": "verbose text"})
        assert len(agent.learned_preferences) == 1
        assert agent.learned_preferences[0].text == "be concise"
        assert agent.learned_preferences[0].category == "style"

    def test_preferences_in_system_prompt(self) -> None:
        agent = self._make_agent()
        agent.set_active_user("u1")
        agent.update("be concise", reward=0.5, metadata={"agent_output": "verbose"})

        msgs = agent.prepare_messages(history(("user", "write")))
        system = msgs[0]["content"]
        assert "LEARNED USER PREFERENCES" in system
        assert "be concise" in system

    def test_duplicate_detection_substring(self) -> None:
        agent = self._make_agent()
        agent.set_active_user("u1")

        agent.learned_preferences.append(LearnedPreference(
            category="style", text="be concise", source_feedback="fb1",
            turn_number=0,
        ))
        assert agent._is_duplicate("style", "please be concise")
        assert not agent._is_duplicate("tone", "be concise and friendly")

    def test_preferences_accumulate_without_pruning(self) -> None:
        agent = self._make_agent()
        agent.set_active_user("u1")
        for i in range(5):
            agent.learned_preferences.append(LearnedPreference(
                category="style", text=f"pref_{i}", source_feedback=f"fb_{i}",
                turn_number=i,
            ))

        # All 5 preferences should remain — no pruning happens between consolidations
        style_prefs = [p for p in agent.learned_preferences if p.category == "style"]
        assert len(style_prefs) == 5

    def test_per_user_preference_isolation(self) -> None:
        agent = self._make_agent()

        agent.set_active_user("alice")
        agent.update("use formal tone", reward=0.5, metadata={"agent_output": "x"})

        agent.set_active_user("bob")
        assert len(agent.learned_preferences) == 0

        agent.set_active_user("alice")
        assert len(agent.learned_preferences) == 1

    def test_reset_clears_conversation_not_preferences(self) -> None:
        agent = self._make_agent()
        agent.set_active_user("u1")
        agent.update("be concise", reward=0.5, metadata={"agent_output": "x"})
        agent.conversation_history = [{"role": "user", "content": "hi"}]

        agent.reset()
        assert agent.conversation_history == []
        assert agent._last_agent_output is None
        assert len(agent.learned_preferences) == 1

    def test_reset_learning_single_user(self) -> None:
        agent = self._make_agent()
        agent.set_active_user("u1")
        agent.update("be concise", reward=0.5, metadata={"agent_output": "x"})
        agent.reset_learning()
        assert len(agent.learned_preferences) == 0

    def test_reset_learning_all_users(self) -> None:
        agent = self._make_agent()
        agent.set_active_user("u1")
        agent.update("formal", reward=0.5, metadata={"agent_output": "x"})
        agent.set_active_user("u2")
        agent.update("casual", reward=0.5, metadata={"agent_output": "y"})

        agent.reset_learning("__all__")
        assert agent._user_preferences == {}

    def test_export_import_roundtrip(self) -> None:
        agent = self._make_agent()
        agent.set_active_user("u1")
        agent.update("be concise", reward=0.7, metadata={"agent_output": "x"})

        exported = agent.export_learning()
        assert "u1" in exported["users"]
        assert len(exported["users"]["u1"]["preferences"]) == 1

        agent2 = self._make_agent()
        agent2.import_learning(exported)
        assert len(agent2._user_preferences.get("u1", [])) == 1

    def test_update_uses_metadata_agent_output(self) -> None:
        agent = self._make_agent()
        agent.set_active_user("u1")
        agent.update("feedback", reward=0.5, metadata={"agent_output": "from metadata"})
        assert agent.learned_preferences[0].source_feedback == "feedback"

    def test_update_falls_back_to_last_agent_output(self) -> None:
        agent = self._make_agent()
        agent.set_active_user("u1")
        agent._last_agent_output = "fallback output"
        agent.update("feedback", reward=0.5)
        assert len(agent.learned_preferences) == 1

    def test_set_task_prompt(self) -> None:
        agent = self._make_agent()
        agent.set_task_prompt("Write a poem")
        assert "Write a poem" in agent.base_system_prompt

    def test_active_key_defaults_to_global(self) -> None:
        agent = self._make_agent()
        assert agent._active_key == "__global__"
