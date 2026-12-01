#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for ChainOfThoughtAdaptiveAgent.
"""
from persona_align.agents import ChainOfThoughtAdaptiveAgent
from persona_align.agents.adaptive_llm_agent import ExtractedPreferences
from tests.baselines.conftest import MockLLMBackend, adaptive_backend_with_extraction, history

_EMPTY_PREFS: dict[str, object] = {
    "style_preferences": [],
    "format_preferences": [],
    "content_preferences": [],
    "tone_preferences": [],
    "things_to_avoid": [],
}


class TestChainOfThoughtAdaptiveAgent:
    """Test CoT response parsing and preference prompt wrapping."""

    def test_parse_response_extracts_tags(self) -> None:
        backend = adaptive_backend_with_extraction(_EMPTY_PREFS)
        agent = ChainOfThoughtAdaptiveAgent(name="cot", llm_backend=backend)

        parsed = agent._parse_response(
            "<thinking>I should be concise</thinking><response>Here is your email</response>"
        )
        assert parsed == "Here is your email"

    def test_parse_response_fallback(self) -> None:
        backend = MockLLMBackend()
        agent = ChainOfThoughtAdaptiveAgent(name="cot", llm_backend=backend)
        parsed = agent._parse_response("Just a plain response without tags")
        assert parsed == "Just a plain response without tags"

    def test_parse_response_unclosed_tag(self) -> None:
        backend = MockLLMBackend()
        agent = ChainOfThoughtAdaptiveAgent(name="cot", llm_backend=backend)
        parsed = agent._parse_response("<response>Partial content without closing")
        assert parsed == "Partial content without closing"

    def test_cot_preferences_in_prompt(self) -> None:
        prefs_dict: dict[str, object] = {
            "style_preferences": ["concise"],
            "format_preferences": [],
            "content_preferences": [],
            "tone_preferences": [],
            "things_to_avoid": [],
        }
        backend = adaptive_backend_with_extraction(prefs_dict)
        agent = ChainOfThoughtAdaptiveAgent(name="cot", llm_backend=backend)
        agent.set_active_user("u1")
        agent.update("be concise", reward=0.5, metadata={"agent_output": "verbose"})

        msgs = agent.prepare_messages(history(("user", "write")))
        assert "<thinking>" in msgs[0]["content"]
        assert "<response>" in msgs[0]["content"]

    def test_act_returns_parsed_content(self) -> None:
        backend = MockLLMBackend(
            response_content="<thinking>plan</thinking><response>final answer</response>",
            batch_fn=lambda msgs, **kw: (
                [_EMPTY_PREFS for _ in msgs]
                if kw.get("response_format") == ExtractedPreferences
                else [{"role": "assistant", "content": "final answer"} for _ in msgs]
            ),
        )
        agent = ChainOfThoughtAdaptiveAgent(name="cot", llm_backend=backend)
        result = agent.act(history(("user", "hi")))
        assert result == "final answer"
        assert agent._last_agent_output == "final answer"
