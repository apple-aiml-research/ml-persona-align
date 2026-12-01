#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Instruction-following agent that uses oracle persona information.

This agent is given the user's full persona description (background and
writing style preferences) in the system prompt. It does NOT learn from
feedback -- it tests what static persona knowledge alone can achieve.
"""
from typing import List, Dict, Any, Optional

from .llm_agent import LLMAgent
from .registry import register_agent
from ..prompts import persona_conditioned_prompt, agent_task_prompt
from ..style_taxonomy import DEGREE_DESCRIPTIONS, NO_DEGREE_STYLES


@register_agent
class InstructionFollowingAgent(LLMAgent):
    """Oracle baseline that uses full persona info in the system prompt.

    Uses privileged persona information (background + writing styles)
    to condition generation, without iterative adaptation from feedback.
    Establishes an upper bound for static prompting approaches.
    """

    def __init__(
        self,
        name: str = "InstructionFollowingAgent",
        persona_data: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        """Initialize instruction-following agent.

        Args:
            name: Agent identifier
            persona_data: Dict with 'persona_background' and
                'human_to_human_writing_styles' keys. Can also be set
                per-user via set_active_user_persona().
            **kwargs: Passed to LLMAgent (llm_backend, temperature, etc.)
        """
        super().__init__(name=name, **kwargs)
        self._user_personas: Dict[str, Dict[str, Any]] = {}
        self._active_user_id: Optional[str] = None
        self._current_task_description: Optional[str] = None

        if persona_data:
            self._build_persona_prompt(persona_data)

    def _build_persona_prompt(self, persona_data: Dict[str, Any]) -> None:
        """Build and set the system prompt from persona data and current task."""
        background = persona_data.get("persona_background", "")
        styles = list(persona_data.get("human_to_human_writing_styles", []))

        # Override with degree-aware descriptions when available
        metadata = persona_data.get("_metadata", {})
        style_values = metadata.get("writing_style_values", {})
        style_degrees = metadata.get("style_degrees", {})
        if style_values and style_degrees:
            styles = []
            for _cat, style_name in style_values.items():
                degree = style_degrees.get(style_name)
                if degree and style_name not in NO_DEGREE_STYLES:
                    if style_name in DEGREE_DESCRIPTIONS and degree in DEGREE_DESCRIPTIONS.get(style_name, {}):
                        styles.append(DEGREE_DESCRIPTIONS[style_name][degree])
                    else:
                        static = persona_data.get("human_to_human_writing_styles", [])
                        idx = len(styles)
                        if idx < len(static):
                            styles.append(static[idx])
                else:
                    static = persona_data.get("human_to_human_writing_styles", [])
                    idx = len(styles)
                    if idx < len(static):
                        styles.append(static[idx])

        self.system_prompt = persona_conditioned_prompt(background, styles)
        if self._current_task_description:
            self.system_prompt += f"\n\nTask: {self._current_task_description}"

    def set_active_user(self, user_id: str) -> None:
        """Switch active user and load their persona prompt.

        Args:
            user_id: User identifier
        """
        self._active_user_id = str(user_id)
        if self._active_user_id in self._user_personas:
            self._build_persona_prompt(self._user_personas[self._active_user_id])

    def set_active_user_persona(self, user_id: str, persona_data: Dict[str, Any]) -> None:
        """Register persona data for a user and switch to them.

        Args:
            user_id: User identifier
            persona_data: Persona dict with background and writing styles
        """
        self._user_personas[str(user_id)] = persona_data
        self.set_active_user(user_id)

    def set_task_prompt(self, task_description: str) -> None:
        """Set task prompt while preserving persona conditioning.

        Stores the task description so that it can be re-applied when
        switching users (via set_active_user) after this call.
        """
        self._current_task_description = task_description
        key = self._active_user_id
        if key and key in self._user_personas:
            self._build_persona_prompt(self._user_personas[key])
        else:
            self.system_prompt = agent_task_prompt(task_description)

    def update(
        self,
        feedback: str,
        reward: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """No-op -- this agent does not learn from feedback."""
        pass

    def __repr__(self) -> str:
        backend_type = self.backend.__class__.__name__
        num_users = len(self._user_personas)
        return (
            f"InstructionFollowingAgent(name='{self.name}', "
            f"backend={backend_type}, "
            f"users={num_users})"
        )
