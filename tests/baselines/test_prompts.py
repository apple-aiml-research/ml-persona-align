#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for prompt templates and agent registry.
"""
import pytest

from persona_align.agents import (
    AGENT_REGISTRY,
    get_agent,
    list_agents,
)
from persona_align.prompts import (
    agent_task_prompt,
    persona_conditioned_prompt,
    feedback_summarization_prompt,
    preference_extraction_prompt,
    rag_context_prompt,
    few_shot_exemplar_prompt,
    cot_preference_prompt,
    format_learned_preferences,
)
from tests.baselines.conftest import MockLLMBackend
from persona_align.agents import ZeroShotAgent


class TestPromptTemplates:
    """Test all prompt formatting functions."""

    def test_agent_task_prompt_includes_task(self) -> None:
        prompt = agent_task_prompt("Write a formal email")
        assert "Write a formal email" in prompt
        assert "Task:" in prompt

    def test_persona_conditioned_prompt_includes_all_info(self) -> None:
        prompt = persona_conditioned_prompt(
            "A software engineer who values precision",
            ["concise", "technical", "no emojis"],
        )
        assert "software engineer" in prompt
        assert "concise" in prompt
        assert "technical" in prompt
        assert "no emojis" in prompt

    def test_feedback_summarization_prompt_numbers_items(self) -> None:
        prompt = feedback_summarization_prompt(["too verbose", "needs more detail"])
        assert "1. too verbose" in prompt
        assert "2. needs more detail" in prompt

    def test_preference_extraction_prompt_includes_both(self) -> None:
        prompt = preference_extraction_prompt("Here's my draft", "Make it shorter")
        assert "Here's my draft" in prompt
        assert "Make it shorter" in prompt

    def test_rag_context_prompt_empty(self) -> None:
        assert rag_context_prompt([]) == ""

    def test_rag_context_prompt_formats_interactions(self) -> None:
        interactions = [
            {"feedback": "too long", "agent_output": "long text here"},
            {"feedback": "good tone", "agent_output": "nice text"},
        ]
        result = rag_context_prompt(interactions)
        assert "RELEVANT PAST INTERACTIONS" in result
        assert "too long" in result
        assert "long text here" in result
        assert "Example 1" in result
        assert "Example 2" in result

    def test_few_shot_exemplar_prompt_empty(self) -> None:
        assert few_shot_exemplar_prompt([]) == ""

    def test_few_shot_exemplar_prompt_formats_examples(self) -> None:
        exemplars = [
            {"task_snippet": "email task", "agent_output": "Dear Sir..."},
        ]
        result = few_shot_exemplar_prompt(exemplars)
        assert "EXAMPLES OF RESPONSES THIS USER LIKED" in result
        assert "email task" in result
        assert "Dear Sir" in result

    def test_cot_preference_prompt_includes_tags(self) -> None:
        result = cot_preference_prompt("Style: concise")
        assert "<thinking>" in result
        assert "<response>" in result
        assert "Style: concise" in result

    def test_format_learned_preferences_empty(self) -> None:
        assert format_learned_preferences({}) == ""

    def test_format_learned_preferences_by_category(self) -> None:
        prefs = {
            "style": ["be concise", "use bullet points"],
            "tone": ["friendly"],
            "avoid": ["no jargon"],
        }
        result = format_learned_preferences(prefs)
        assert "LEARNED USER PREFERENCES" in result
        assert "Writing Style" in result
        assert "be concise" in result
        assert "Tone" in result
        assert "friendly" in result
        assert "Things to Avoid" in result
        assert "no jargon" in result


class TestAgentRegistry:
    """Test agent registration and factory."""

    def test_all_agents_registered(self) -> None:
        expected = {
            "ZeroShotAgent",
            "InstructionFollowingAgent",
            "SummarizedFeedbackAgent",
            "AdaptiveLLMAgent",
            "RAGPersonalizationAgent",
            "FewShotExemplarAgent",
            "ChainOfThoughtAdaptiveAgent",
            "BestOfNAgent",
            "LoRAPersonalizationAgent",
            "DPOPersonalizationAgent",
            "ContextCompactingAgent",
            "InferredPersonaAgent",
            "ILFAgent",
            "SFTThenDPOPersonalizationAgent",
        }
        registered = set(AGENT_REGISTRY.keys())
        for name in expected:
            assert name in registered, f"{name} not registered"

    def test_list_agents_returns_sorted(self) -> None:
        names = list_agents()
        assert names == sorted(names)

    def test_get_agent_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown agent"):
            get_agent("NonExistentAgent", config={"name": "x"})

    def test_get_agent_instantiates(self) -> None:
        backend = MockLLMBackend()
        agent = get_agent("ZeroShotAgent", name="test", llm_backend=backend)
        assert isinstance(agent, ZeroShotAgent)
