#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Standard proxy human implementation with configurable feedback.
"""
from datetime import datetime
from typing import Dict, Any, Optional, List
import json
import os
import random
import re

from .base_proxy_human import BaseProxyHuman
from .memory import MemoryItem
from ..llm_utils import StructuredCotFeedbackResponse
from ..prompts import feedback_structured_cot_updated_prompt


class ProxyHuman(BaseProxyHuman):
    """Simulated user: scores each draft and gives structured chain-of-thought feedback (Fig. 17)."""

    def __init__(
        self,
        *args,
        satisfaction_threshold: float = 7.5,
        task_name: str = "blog_writing",
        **kwargs
    ):
        """Initialize standard proxy human.

        Args:
            *args: Arguments for BaseProxyHuman
            satisfaction_threshold: Score threshold for satisfaction (0-10)
            task_name: Short task name (e.g. "blog_writing") used in the feedback prompt.
            **kwargs: Keyword arguments for BaseProxyHuman
        """
        super().__init__(*args, **kwargs)
        self.satisfaction_threshold = satisfaction_threshold
        self.task_name = task_name

        # Satisfaction tracking state
        self._satisfaction_rate = 0.0
        self._is_satisfied_flag = False
        self._last_score_result = None

        # The noisy user quit from frustration. Kept apart from _is_satisfied_flag so that a
        # later score cannot undo the quit.
        self._has_quit = False
        self._noise_rng = random.Random(hash(self.persona.name))

        # Style steering: stores previous turn's style assessment for feedback steering
        self._style_assessment: dict | None = None

        # Noisy user state
        self._noisy_human_enabled = os.environ.get("PROXY_NOISY_HUMAN_ENABLED") == "1"
        self._noisy_visible_axes: set | None = None
        self._noisy_frustration_threshold: float = float("inf")
        self._noisy_turns_without_improvement: int = 0
        self._noisy_prev_score: float | None = None

        if self._noisy_human_enabled:
            rng = self._noise_rng
            # (1) Feedback breadth: how many of the 4 axes are visible
            # Normal distribution, mu=3, sigma=0.7, clipped to [2, 4], rounded
            n_visible = int(round(max(2, min(4, rng.gauss(3, 0.7)))))
            # Pick which axes are visible (random subset)
            all_axes = list(
                self.persona._data.get("_metadata", {}).get("writing_style_values", {}).keys()
            )
            if len(all_axes) > n_visible:
                self._noisy_visible_axes = set(rng.sample(all_axes, n_visible))
            else:
                self._noisy_visible_axes = set(all_axes)

            # (2) Frustration: per-stalled-turn quit probability ~ Beta(2, 5). Higher means more
            # easily frustrated; most users fall between about 0.1 and 0.5, and a long tail toward 1 quits fast.
            self._noisy_frustration_threshold = rng.betavariate(2, 5)

            # (3) Satisfaction threshold: uniform [4, 8]
            self.satisfaction_threshold = rng.uniform(4.0, 8.0)

    def _detect_satisfied(self, text: str) -> bool:
        """Check if text signals satisfaction and set the flag if so."""
        if (re.search(r'\bSATISFIED\b', text, re.IGNORECASE)
                or text.strip().lower() == "terminate conversation"):
            self._is_satisfied_flag = True
            return True
        return False

    def generate_feedback(
        self,
        agent_output: str,
        task: dict[str, object],
        attempt_number: int = 1
    ) -> str:
        """Generate feedback on agent output."""
        if self._last_score_result is not None:
            score_result = self._last_score_result
        else:
            score_result = self.score_output(
                agent_output,
                criteria="adherence to user preferences and persona"
            )

        prompt = self._build_structured_cot_prompt()
        feedback_messages = [{"role": "user", "content": prompt}]
        response = self.backend.send_message(
            feedback_messages, response_format=StructuredCotFeedbackResponse,
            temperature=0.8,
        )
        feedback = response["message"]
        self.think(response["thought"])
        score_val = score_result.get('score', 0.0) if isinstance(score_result, dict) else 0.0
        self.episodic_memory.store(MemoryItem(
            source="proxy_human",
            content={"feedback": feedback, "thought": response["thought"], "suggestions": None, "score": score_val},
            type="feedback",
            timestamp=datetime.now().isoformat(),
        ))
        self._detect_satisfied(feedback)
        return feedback

    def prepare_feedback_messages(
        self, task_context: Optional[Dict[str, Any]] = None
    ) -> Optional[List[Dict[str, str]]]:
        """Build feedback messages for batched LLM inference.

        Returns None when the noisy user quits instead. The quit ends the conversation
        (see ``has_quit``) and produces no feedback message.
        """
        if self._noisy_human_enabled and self._check_frustration_quit():
            self._has_quit = True
            return None

        return [{"role": "user", "content": self._build_structured_cot_prompt()}]

    def parse_feedback_response(self, response: str) -> str:
        """Extract feedback text from a raw batched LLM response."""
        # Ensure response is a string
        if not isinstance(response, str):
            response = str(response) if response is not None else ""

        # The raw response is JSON — extract the message field
        raw = response.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            # Remove opening fence (with optional language tag) and closing fence
            lines = raw.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw = "\n".join(lines).strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                thought = parsed.get("thought", "")
                feedback = parsed.get("message", response)
                self.think(f"Thought: {thought}")
            else:
                raise ValueError("Parsed JSON is not a dict")
        except (json.JSONDecodeError, TypeError, ValueError):
            # Last resort: try to extract message field with regex
            msg_match = re.search(r'"message"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
            if msg_match:
                feedback = msg_match.group(1).replace('\\"', '"').replace('\\n', '\n')
            else:
                feedback = response
        self.think(f"Feedback generated: {feedback}")
        feedback = str(feedback) if not isinstance(feedback, str) else feedback
        self._detect_satisfied(feedback)
        return feedback

    def _check_frustration_quit(self) -> bool:
        """Check if the noisy human should quit due to frustration.

        Tracks whether the satisfaction score is improving. If it stalls or
        drops for consecutive turns, the persona may quit based on their
        frustration threshold (sampled from Beta(2,5) — most are patient,
        a few quit fast).
        """
        current_score = self._satisfaction_rate * 10.0  # 0-10 scale

        if self._noisy_prev_score is not None:
            improved = current_score > self._noisy_prev_score + 0.1
            if not improved:
                self._noisy_turns_without_improvement += 1
            else:
                self._noisy_turns_without_improvement = 0

        self._noisy_prev_score = current_score

        # Probability of quitting increases with stalled turns
        # P(quit) = frustration_threshold * turns_without_improvement
        if self._noisy_turns_without_improvement > 0:
            quit_prob = self._noisy_frustration_threshold * self._noisy_turns_without_improvement
            if self._noise_rng.random() < quit_prob:
                return True
        return False

    def set_style_assessment(self, assessment: dict | None) -> None:
        """Set the previous turn's style assessment for feedback steering.

        Args:
            assessment: Dict with keys 'weak' and 'strong', each a list of
                dicts with 'axis', 'style', 'degree', 'score', 'competitor',
                'competitor_score', 'reason'.
        """
        self._style_assessment = assessment

    def _build_structured_cot_prompt(self) -> str:
        """Build the structured chain-of-thought feedback prompt.

        Strips system messages from conversation history and pulls
        writing_style_values / communication_modulators from persona metadata.
        """
        history = [m for m in self.current_messages if m["role"] != "system"]
        metadata = self.persona._data.get("_metadata", {})
        writing_style_values = metadata.get("writing_style_values", {})
        communication_modulators = metadata.get("communication_modulators", {})
        style_degrees = metadata.get("style_degrees") or {}

        # Noisy human: only show visible axes in the prompt
        if self._noisy_human_enabled and self._noisy_visible_axes is not None:
            writing_style_values = {
                k: v for k, v in writing_style_values.items()
                if k in self._noisy_visible_axes
            }
            style_degrees = {
                k: v for k, v in style_degrees.items()
                if k in writing_style_values.values()
            }

        return feedback_structured_cot_updated_prompt(
            task_description=self.task_description or "provide feedback on a document",
            task_name=self.task_name,
            persona_name=self.persona.name,
            writing_style_values=writing_style_values,
            communication_modulators=communication_modulators,
            conversation_history=history,
            style_degrees=style_degrees,
            style_assessment=self._style_assessment,
        )

    def generate_response(
        self,
        response_type: str = "feedback",
        task_context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate a response (implements BaseProxyHuman interface)."""
        if response_type == "feedback":
            agent_output = None
            for msg in reversed(self.current_messages):
                if msg["role"] == "assistant":
                    agent_output = msg["content"]
                    break
            if agent_output is None:
                return "Please provide some output for me to give feedback on."
            if task_context is None:
                task_context = {"description": "the task", "type": "general"}
            attempt_number = 1
            for item in self.episodic_memory.retrieve_recent():
                if item.type == "feedback":
                    attempt_number += 1
            return self.generate_feedback(agent_output, task_context, attempt_number)
        else:
            return f"Unknown response type: {response_type}"

    def reset_conversation(self) -> None:
        """Reset conversation state."""
        super().reset_conversation()
        self._satisfaction_rate = 0.0
        self._is_satisfied_flag = False
        self._last_score_result = None
        self._has_quit = False
        self._noisy_turns_without_improvement = 0
        self._noisy_prev_score = None
        self._style_assessment = None

    def update_from_agent_output(self, agent_output: str) -> Dict[str, Any]:
        """Update satisfaction state based on agent output."""
        score_result = self.score_output(agent_output)
        score = score_result.get('score', 0.0)
        self._last_score_result = score_result
        self._satisfaction_rate = score / 10.0
        self._is_satisfied_flag = score >= self.satisfaction_threshold

        result = {
            "satisfaction_rate": self._satisfaction_rate,
            "satisfied": [],
            "unsatisfied": [],
            "all_satisfied": self._is_satisfied_flag,
            "score": score,
            "justification": score_result.get('justification', '')
        }

        return result

    def apply_external_score(self, score: float) -> None:
        """Apply an externally computed 0-10 satisfaction score against the threshold."""
        self._satisfaction_rate = score / 10.0
        self._is_satisfied_flag = score >= self.satisfaction_threshold

    def has_quit(self) -> bool:
        """Return True once the noisy user quit from frustration."""
        return self._has_quit

    def is_done(self) -> bool:
        """Check if proxy human is satisfied.

        Returns:
            True once the last score met the satisfaction threshold, once a feedback message
            signalled SATISFIED (see ``_detect_satisfied``), or once the noisy user quit.
        """
        return self._is_satisfied_flag or self._has_quit
