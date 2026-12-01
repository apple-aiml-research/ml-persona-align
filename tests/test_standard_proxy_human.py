#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for the simulated user's decision logic: feedback parsing and termination.
"""
import json
from typing import Type

import pytest
from pydantic import BaseModel

from persona_align.agents import get_agent
from persona_align.llm_utils import LLMBackend, StructuredCotFeedbackResponse
from persona_align.metrics.proxy_human_metrics import MultiStyleJudge
from persona_align.proxy_humans import Persona, ProxyHuman
from persona_align.style_taxonomy import ALL_STYLES
from persona_align.utils.batch_runner import BatchRunner
from tests.baselines.conftest import MockLLMBackend

_Msg = dict[str, str]
_Response = dict[str, object]

_TASK = {"type": "blog_writing", "description": "Write a blog post about hiking."}


def judge_reply(style_scores: dict[str, float]) -> str:
    """Build a multi-style judge reply with one line per style (0 for unlisted styles)."""
    return "\n".join(f"{name}: {style_scores.get(name, 0)}" for _, name, _ in ALL_STYLES)


class ScriptedBackend(LLMBackend):
    """Fake backend that answers judge, feedback, and agent prompts like the real backends.

    Judge prompts get ``{"content": ...}`` text, batched feedback prompts get the feedback as
    JSON text, StructuredCotFeedbackResponse requests get the parsed dict, and other prompts
    get an agent draft.
    """

    def __init__(
        self,
        judge_text: str = judge_reply({"Casual": 8}),
        feedback: _Response | None = None,
    ) -> None:
        self.judge_text = judge_text
        self.feedback = feedback or {"thought": "Needs a warmer tone.", "message": "Make it more casual."}
        self.mixed_groups: list[list[dict[str, object]]] = []

    def send_message(
        self,
        messages: list[_Msg],
        temperature: float = 1.0,
        max_tokens: int | None = None,
        response_format: Type[BaseModel] | None = None,
        **kwargs: object,
    ) -> _Response:
        if response_format is StructuredCotFeedbackResponse:
            return dict(self.feedback)
        assert response_format is None
        if messages[-1]["content"].startswith("You are a writing style analyst"):
            return {"role": "assistant", "content": self.judge_text}
        if messages[-1]["content"].startswith("You are an AI assistant tasked with role-playing"):
            return {"role": "assistant", "content": json.dumps(self.feedback)}
        return {"role": "assistant", "content": "Here is a draft."}

    def send_batch(
        self,
        batch_messages: list[list[_Msg]],
        temperature: float = 1.0,
        max_tokens: int | None = None,
        response_format: Type[BaseModel] | None = None,
        **kwargs: object,
    ) -> list[_Response]:
        return [
            self.send_message(m, temperature=temperature, max_tokens=max_tokens,
                              response_format=response_format)
            for m in batch_messages
        ]

    def send_mixed_batch(self, groups: list[dict], **kwargs: object) -> list[list[_Response]]:
        self.mixed_groups.append(groups)
        return [
            self.send_batch(g["batch_messages"], temperature=g.get("temperature", 1.0),
                            response_format=g.get("response_format"))
            for g in groups
        ]


def make_persona(name: str) -> Persona:
    return Persona({
        "name": name,
        "_metadata": {
            "writing_style_values": {"Stylometric": "Casual"},
            "style_degrees": {"Casual": "extreme"},
        },
    })


def make_runner(backend: LLMBackend, proxies: list[ProxyHuman], max_turns: int) -> tuple[BatchRunner, list]:
    """Build a BatchRunner over ZeroShotAgents and record every update_batch call."""
    updates: list[list[dict[str, object]]] = []
    agents = []
    for _ in proxies:
        agent = get_agent("ZeroShotAgent", llm_backend=backend)
        agent.update_batch = updates.append
        agents.append(agent)
    runner = BatchRunner(
        agents, proxies, backend, max_turns=max_turns,
        satisfaction_judge=MultiStyleJudge(backend), verbose=False, enable_logging=True,
    )
    return runner, updates


@pytest.fixture
def proxy(monkeypatch: pytest.MonkeyPatch) -> ProxyHuman:
    monkeypatch.delenv("PROXY_NOISY_HUMAN_ENABLED", raising=False)
    persona = Persona({"name": "Abiel Tjoa", "_metadata": {"writing_style_values": {"Stylometric": "Casual"}}})
    return ProxyHuman("Abiel Tjoa", persona, MockLLMBackend(), satisfaction_threshold=7.5)


@pytest.fixture
def noisy_proxy(monkeypatch: pytest.MonkeyPatch) -> ProxyHuman:
    monkeypatch.setenv("PROXY_NOISY_HUMAN_ENABLED", "1")
    proxy = ProxyHuman("Abiel Tjoa", make_persona("Abiel Tjoa"), ScriptedBackend(), task_description="t")
    # Quit on the first stalled turn so the test is deterministic.
    proxy._noisy_frustration_threshold = 1.0
    return proxy


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (json.dumps({"thought": "t", "message": "more casual"}), "more casual"),
        ('```json\n{"thought": "t", "message": "shorter please"}\n```', "shorter please"),
        ('{"thought": "t", "message": "add a \\"hook\\"\\nat the top", ', 'add a "hook"\nat the top'),
        ("just make it shorter", "just make it shorter"),
        ('["no message field"]', '["no message field"]'),
    ],
    ids=["json", "fenced", "truncated-regex", "plain-text", "json-list"],
)
def test_parse_feedback_response(proxy: ProxyHuman, raw: str, expected: str) -> None:
    assert proxy.parse_feedback_response(raw) == expected


def test_satisfied_in_thought_does_not_end_conversation(proxy: ProxyHuman) -> None:
    feedback = proxy.parse_feedback_response(json.dumps({
        "thought": "I am not yet satisfied; SATISFIED only when it is casual.",
        "message": "Make it more casual.",
    }))
    assert feedback == "Make it more casual."
    assert proxy.is_done() is False


@pytest.mark.parametrize(
    ("message", "ends"),
    [("SATISFIED", True), ("terminate conversation", True), ("make it more casual", False)],
)
def test_feedback_message_ends_conversation(proxy: ProxyHuman, message: str, ends: bool) -> None:
    proxy.parse_feedback_response(json.dumps({"thought": "", "message": message}))
    assert proxy.is_done() is ends


@pytest.mark.xfail(strict=True, reason="Known issue: 'satisfied' anywhere in the feedback ends the "
                   "conversation; kept to match the published runs (see README.md, Known issues).")
def test_negated_satisfied_does_not_end_conversation(proxy: ProxyHuman) -> None:
    proxy.parse_feedback_response(json.dumps({"thought": "", "message": "I'm not satisfied with the tone"}))
    assert proxy.is_done() is False


@pytest.mark.parametrize(("score", "done"), [(7.4, False), (7.5, True)])
def test_external_score_against_threshold(proxy: ProxyHuman, score: float, done: bool) -> None:
    proxy.apply_external_score(score)
    assert proxy.is_done() is done


def test_sequential_feedback_uses_structured_schema() -> None:
    backend = MockLLMBackend(structured_response={"thought": "satisfied soon", "message": "Shorter, please."})
    proxy = ProxyHuman("A", make_persona("A"), backend, task_description="t")
    proxy._last_score_result = {"score": 3.0}
    proxy.listen("Here is a draft.", source="agent")
    assert proxy.generate_response("feedback", _TASK) == "Shorter, please."
    assert backend.send_message_calls[-1]["response_format"] is StructuredCotFeedbackResponse
    assert proxy.is_done() is False


def test_external_scores_drive_frustration(noisy_proxy: ProxyHuman) -> None:
    noisy_proxy.apply_external_score(4.0)
    assert noisy_proxy._check_frustration_quit() is False
    noisy_proxy.apply_external_score(6.0)
    assert noisy_proxy._check_frustration_quit() is False
    assert noisy_proxy._noisy_turns_without_improvement == 0
    noisy_proxy.apply_external_score(6.0)
    assert noisy_proxy._check_frustration_quit() is True


def test_quit_survives_low_external_score(noisy_proxy: ProxyHuman) -> None:
    noisy_proxy._noisy_prev_score = 5.0
    assert noisy_proxy.prepare_feedback_messages(_TASK) is None
    noisy_proxy.apply_external_score(0.0)
    assert noisy_proxy.has_quit() and noisy_proxy.is_done()
    noisy_proxy.reset_conversation()
    assert not noisy_proxy.has_quit() and not noisy_proxy.is_done()


def test_batch_quit_ends_conversation_without_feedback(noisy_proxy: ProxyHuman) -> None:
    backend = ScriptedBackend(judge_text=judge_reply({"Casual": 0}))
    noisy_proxy.backend = backend
    runner, updates = make_runner(backend, [noisy_proxy], max_turns=3)
    states = runner._initialize_conversations(per_pair_tasks=[_TASK])
    runner._run_agent_generation(states, [0])
    noisy_proxy._noisy_prev_score = 5.0

    runner._step_batch(states, [0])

    assert states[0].is_done
    assert noisy_proxy.is_done()
    assert [m["role"] for m in states[0].conversation_history] == ["user", "assistant"]
    assert updates == []


def test_batch_runner_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROXY_NOISY_HUMAN_ENABLED", raising=False)
    backend = ScriptedBackend(judge_text=judge_reply({"Casual": 3}))
    proxies = [ProxyHuman(n, make_persona(n), backend, task_description=_TASK["description"],
                          satisfaction_threshold=9.0)
               for n in ("Abiel Tjoa", "Odette Nguyen")]
    runner, updates = make_runner(backend, proxies, max_turns=3)

    result = runner.run(per_pair_tasks=[_TASK, _TASK])

    assert result["num_conversations"] == 2
    assert result["avg_turns"] == 2
    assert len(updates) == 4
    for batch in updates:
        assert batch[0]["feedback"] == "Make it more casual."
        assert batch[0]["reward"] == pytest.approx(7.5)
    assert len(backend.mixed_groups) == 2
    for groups in backend.mixed_groups:
        assert "response_format" not in groups[-1]
