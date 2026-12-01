#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Conversation Runner - Orchestrates multi-turn conversations between agents and proxy humans.

This module provides utilities to run conversations
"""
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Callable
from datetime import datetime

from ..agents import BaseAgent
from ..proxy_humans import BaseProxyHuman
from ..dataset_utils import ConversationCache


@dataclass
class ConversationResult:
    """Result of a completed conversation.

    Attributes:
        success: Whether conversation completed successfully
        num_turns: Number of turns taken
        conversation_history: Full conversation history
        final_satisfaction: Final satisfaction score (if available)
        metadata: Additional metadata
        error: Error message if failed
        conversation_log: ConversationCache instance (if logging was enabled)
    """
    success: bool
    num_turns: int
    conversation_history: List[Dict[str, Any]]
    final_satisfaction: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    conversation_log: Optional[ConversationCache] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "success": self.success,
            "num_turns": self.num_turns,
            "conversation_history": self.conversation_history,
            "final_satisfaction": self.final_satisfaction,
            "metadata": self.metadata,
            "error": self.error,
            "conversation_log": self.conversation_log.to_dict() if self.conversation_log else None
        }


class ConversationRunner:
    """Orchestrates multi-turn conversations between agents and proxy humans.

    This class provides a simple way to run conversations with configurable
    stopping conditions and optional logging.
    """

    def __init__(
        self,
        agent: BaseAgent,
        proxy_human: BaseProxyHuman,
        max_turns: int = 10,
        satisfaction_threshold: Optional[float] = None,
        enable_logging: bool = False,
        verbose: bool = True
    ):
        """Initialize conversation runner.

        Args:
            agent: Agent to run conversation with
            proxy_human: Proxy human to interact with
            max_turns: Maximum number of turns (default: 10)
            satisfaction_threshold: Stop if satisfaction exceeds this (optional)
            enable_logging: Whether to log conversation (creates ConversationCache)
            verbose: Print conversation to console
        """
        self.agent = agent
        self.proxy_human = proxy_human
        self.max_turns = max_turns
        self.satisfaction_threshold = satisfaction_threshold
        self.enable_logging = enable_logging
        self.verbose = verbose
        self.logger: Optional[ConversationCache] = None

    def run(
        self,
        task: Dict[str, Any],
        initial_prompt: Optional[str] = None,
        custom_stopping_condition: Optional[Callable[[int, List[Dict]], bool]] = None
    ) -> ConversationResult:
        """Run a multi-turn conversation.

        Args:
            task: Task dictionary with task description and context
            initial_prompt: Optional initial prompt to agent (uses task description if not provided)
            custom_stopping_condition: Optional function(turn_num, history) -> bool

        Returns:
            ConversationResult with conversation details
        """
        # Reset state
        self.agent.reset()
        self.proxy_human.reset_conversation()

        # Point per-user learning agents at the right user key
        user_id = str(self.proxy_human.persona._data.get('persona_id', self.proxy_human.name))
        if hasattr(self.agent, 'set_active_user_persona'):
            self.agent.set_active_user_persona(user_id, self.proxy_human.persona.to_dict())
        elif hasattr(self.agent, 'set_active_user'):
            self.agent.set_active_user(user_id)

        if hasattr(self.agent, 'set_task_prompt'):
            self.agent.set_task_prompt(task["description"])

        # Initialize conversation
        conversation_history = []

        # Set up initial task prompt
        if initial_prompt is None:
            initial_prompt = task["description"]

        # Add system prompt to agent if available
        if "system_prompt" in task:
            self.agent.set_system_prompt(task["system_prompt"])

        if self.verbose:
            print("=" * 80)
            print(f"Starting conversation: {task['type']} task")
            print("=" * 80)
            print()

        # Initialize logger if enabled
        if self.enable_logging:
            self.logger = ConversationCache(
                task_name=task["type"],
                task_description=task["description"],
                agent_name=self.agent.name,
                persona=self.proxy_human.persona.to_dict(),
                preferences=self.proxy_human.persona.human_to_human_writing_styles
            )

        # Main conversation loop
        turn = 0
        final_satisfaction = None

        # Add initial user prompt to conversation history
        conversation_history.append({
            "role": "user",
            "content": initial_prompt,
            "timestamp": datetime.now().isoformat()
        })

        for turn in range(self.max_turns):
            if self.verbose:
                print(f"\n--- Turn {turn + 1}/{self.max_turns} ---\n")

            # Capture the system prompt for agents that train on it, so their
            # training samples carry the same conditioning as generation. Built
            # only for those agents: for others prepare_messages can be costly
            # (retrieval) and the value would go unused.
            system_prompt = None
            if hasattr(self.agent, 'build_training_prompt'):
                prompt_messages = self.agent.prepare_messages(conversation_history)
                system_prompt = next(
                    (m["content"] for m in prompt_messages if m["role"] == "system"),
                    None,
                )

            # Pass conversation history to agent (agent.act() handles system prompt)
            agent_response = self.agent.act(conversation_history)

            if self.verbose:
                print(f"Agent: {agent_response}")

            # Add agent response to history
            conversation_history.append({
                "role": "assistant",
                "content": agent_response,
                "timestamp": datetime.now().isoformat()
            })

            # Proxy human listens
            self.proxy_human.listen(agent_response, source="agent")

            # Update satisfaction tracking from agent output
            tracking = self.proxy_human.update_from_agent_output(agent_response)
            final_satisfaction = tracking.get('satisfaction_rate', 0.0)

            if self.verbose:
                satisfied = tracking.get('satisfied', [])
                unsatisfied = tracking.get('unsatisfied', [])
                if satisfied or unsatisfied:
                    print(f"Preference Tracking:")
                    print(f"- Satisfied: {len(satisfied)}/{len(satisfied) + len(unsatisfied)} ({final_satisfaction:.1%})")
                else:
                    print(f"Satisfaction: {final_satisfaction:.1%}")

            # Check all stopping conditions before generating feedback
            done = (
                self.agent.is_done()
                or self.proxy_human.is_done()
                or (self.satisfaction_threshold is not None and final_satisfaction >= self.satisfaction_threshold)
                or (custom_stopping_condition and custom_stopping_condition(turn + 1, conversation_history))
            )

            if done:
                # Log agent response without feedback and exit
                if self.logger:
                    self.logger.add_agent_response(
                        content=agent_response,
                        metadata={"turn": turn + 1, "satisfaction": final_satisfaction}
                    )
                break

            feedback = self.proxy_human.generate_response(
                response_type="feedback",
                task_context=task
            )
            if self.verbose:
                print(f"User: {feedback}")

            # Add feedback to history
            conversation_history.append({
                "role": "user",
                "content": feedback,
                "timestamp": datetime.now().isoformat()
            })

            # Sync proxy human's internal current_messages with its own feedback
            # so history-aware strategies see prior feedback on the next turn.
            self.proxy_human.listen(feedback, source="user")

            # Agent receives feedback (for learning). Rewards are expressed on
            # the 0-10 judge scale that BatchRunner also uses, so score
            # thresholds inside agents mean the same thing on both paths.
            self.agent.update(
                feedback,
                reward=final_satisfaction * 10.0,
                metadata={
                    "agent_output": agent_response,
                    "system_prompt": system_prompt,
                    # Strip the last two messages (agent response + this feedback) so
                    # conversation_history reflects what the model saw as its prompt.
                    "conversation_history": list(conversation_history[:-2]),
                },
            )

            # Log turn immediately after both agent response and feedback are available
            if self.logger:
                self.logger.add_agent_response(
                    content=agent_response,
                    metadata={"turn": turn + 1, "satisfaction": final_satisfaction}
                )
                self.logger.add_user_feedback(
                    content=feedback,
                    metadata={"turn": turn + 1}
                )

        # Success
        if self.verbose:
            print("\n" + "=" * 80)
            print(f"Conversation completed: {turn + 1} turns")
            if final_satisfaction is not None:
                print(f"Final satisfaction: {final_satisfaction:.1%}")
            print("=" * 80)

        return ConversationResult(
            success=True,
            num_turns=turn + 1,
            conversation_history=conversation_history,
            final_satisfaction=final_satisfaction,
            metadata={
                "agent": self.agent.name,
                "proxy_human": self.proxy_human.name,
                "task_type": task["type"]
            },
            conversation_log=self.logger
        )


def run_conversation(
    agent: BaseAgent,
    proxy_human: BaseProxyHuman,
    task: Dict[str, Any],
    max_turns: int = 10,
    satisfaction_threshold: Optional[float] = None,
    enable_logging: bool = False,
    verbose: bool = True,
    initial_prompt: Optional[str] = None
) -> ConversationResult:
    """Simple function to run a conversation (convenience wrapper).

    Args:
        agent: Agent to run conversation with
        proxy_human: Proxy human to interact with
        task: Task dictionary
        max_turns: Maximum number of turns (default: 10)
        satisfaction_threshold: Stop if satisfaction exceeds this (optional)
        enable_logging: Whether to log conversation (creates ConversationCache)
        verbose: Print conversation to console
        initial_prompt: Optional initial prompt (uses task description if not provided)

    Returns:
        ConversationResult with conversation details. If enable_logging=True,
        the logger will be available in the runner's logger attribute.

    Example:
        >>> from persona_align.agents import get_agent
        >>> from persona_align.proxy_humans import ProxyHuman, Persona
        >>>
        >>> persona = Persona(personas_dict["Abiel Tjoa"])
        >>> task = {"type": "blog_writing", "description": "Write a blog post..."}
        >>> agent = get_agent("ZeroShotAgent", llm_backend=backend)
        >>> proxy = ProxyHuman(persona.name, persona, backend, task)
        >>>
        >>> result = run_conversation(agent, proxy, task, max_turns=5, enable_logging=True)
        >>> print(f"Completed in {result.num_turns} turns")
    """
    runner = ConversationRunner(
        agent=agent,
        proxy_human=proxy_human,
        max_turns=max_turns,
        satisfaction_threshold=satisfaction_threshold,
        enable_logging=enable_logging,
        verbose=verbose
    )

    return runner.run(task, initial_prompt=initial_prompt)
