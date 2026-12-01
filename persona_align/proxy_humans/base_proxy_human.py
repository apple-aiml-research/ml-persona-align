#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Base proxy human class for LLM-simulated users.
"""
import warnings
from datetime import datetime
from typing import Any

from .persona import Persona
from .memory import EpisodicMemory, MemoryItem
from ..llm_utils import LLMBackend, LLMJudge

# Any required: task context and score results are JSON-shaped dicts read by the batch runner.
JsonDict = dict[str, Any]


class BaseProxyHuman:
    """Base class for LLM-simulated users.

    Holds the persona, the episodic memory of the current conversation, and the conversation
    messages. The simulated user has no system prompt: each feedback request is one
    self-contained user message (paper Fig. 17), built by the subclass.
    """

    def __init__(
        self,
        name: str,
        persona: Persona,
        llm_backend: LLMBackend,
        task_description: str | None = None,
        use_memory: bool = True,
    ):
        """Initialize base proxy human.

        Args:
            name: name
            persona: Persona instance
            llm_backend: LLM backend for interactions
            task_description: Task description/scenario
            use_memory: Whether to record thoughts and stimuli in episodic memory (default True)
        """
        self.name = name
        self.persona = persona
        self.backend = llm_backend
        self.task_description = task_description
        self.use_memory = use_memory

        self.episodic_memory = EpisodicMemory()
        self.current_messages: list[dict[str, str]] = []

    def reset_conversation(self) -> None:
        """Reset conversation state."""
        self.current_messages = []

    def think(self, thought: str) -> None:
        """Internal reasoning (not visible to agent).

        Args:
            thought: Internal thought content
        """
        if not self.use_memory:
            return
        self.episodic_memory.store(MemoryItem(
            source="proxy_human",
            content={"thought": thought},
            type="internal_thought",
            timestamp=datetime.now().isoformat()
        ))

    def listen(self, message: str, source: str = "agent") -> None:
        """Receive message from external source.

        Args:
            message: Message content
            source: Who sent the message ("agent" or "user")
        """
        if self.use_memory:
            self.episodic_memory.store(MemoryItem(
                source="external",
                content={"message": message, "sender": source},
                type="stimulus",
                timestamp=datetime.now().isoformat()
            ))

        # From the proxy human's perspective:
        # - Agent messages are "assistant" role (the other party)
        # - User/human messages are "user" role (self)
        role = "assistant" if source == "agent" else "user"
        self.current_messages.append({
            "role": role,
            "content": message
        })

    def generate_response(
        self,
        response_type: str = "feedback",
        task_context: JsonDict | None = None
    ) -> str:
        """Generate a response (feedback).

        Override in subclasses for specific implementations.
        """
        raise NotImplementedError("Subclasses must implement generate_response")

    def prepare_feedback_messages(
        self, task_context: JsonDict | None = None
    ) -> list[dict[str, str]] | None:
        """Return the LLM messages needed to generate feedback, without sending them.

        Used by BatchRunner to collect all feedback prompts and send them in one
        batched LLM call. Return None if feedback is deterministic (no LLM needed).

        Args:
            task_context: Optional task context.

        Returns:
            List of messages in OpenAI format, or None for deterministic feedback.
        """
        return None

    def parse_feedback_response(self, response: str) -> str:
        """Parse a raw LLM response string into a feedback string.

        Called by BatchRunner after receiving a batched response for the messages
        returned by prepare_feedback_messages().

        Args:
            response: Raw LLM response content string.

        Returns:
            Feedback string to add to conversation history.
        """
        return response

    def has_quit(self) -> bool:
        """Return True if the simulated user left the conversation without feedback.

        BatchRunner ends a conversation whose user has quit and does not pass a
        feedback message to the agent for that turn.
        """
        return False

    def score_output(
        self,
        agent_output: str,
        criteria: str = "preference_adherence"
    ) -> JsonDict:
        """Score an agent output.

        Args:
            agent_output: Output to score
            criteria: Scoring criteria

        Returns:
            Score dict with score, justification, confidence
        """
        judge = LLMJudge(self.backend)
        return judge.score(
            target_text=agent_output,
            criteria=criteria,
            context={
                "persona": self.persona.to_dict(),
            }
        )

    def update_from_agent_output(self, agent_output: str) -> JsonDict:
        """Update internal state based on agent output.

        Subclasses can override to implement satisfaction scoring or other stateful updates.

        Args:
            agent_output: Agent's output text

        Returns:
            Dict with tracking results. Common keys:
            - satisfaction_rate: float (0.0-1.0)
            - satisfied: list of satisfied preferences
            - unsatisfied: list of unsatisfied preferences
            - all_satisfied: bool
        """
        warnings.warn(
            f"{self.__class__.__name__}.update_from_agent_output() is not implemented. "
            "Override in a subclass for preference tracking.",
            stacklevel=2,
        )
        return {
            "satisfaction_rate": 0.0,
            "satisfied": [],
            "unsatisfied": [],
            "all_satisfied": False
        }

    def is_done(self) -> bool:
        """Check if the proxy human is satisfied and conversation can end.

        Base implementation always returns False (never satisfied).
        Subclasses should override with actual satisfaction logic.

        Returns:
            True if satisfied, False otherwise
        """
        return False

    def commit_episode(self) -> None:
        """Consolidate current episode to memory."""
        if not self.use_memory:
            return
        self.episodic_memory.commit_episode()
