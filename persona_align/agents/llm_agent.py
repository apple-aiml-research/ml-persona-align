#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
LLM-powered agent using LLM backend infrastructure.
"""
import json
from typing import List, Dict, Any, Optional, Type

from pydantic import BaseModel

from .base_agent import BaseAgent
from ..llm_utils import LLMBackend
from ..prompts import AGENT_DEFAULT, agent_task_prompt


class LLMAgent(BaseAgent):
    """Base class for agents that generate from the conversation history and a system prompt.

    Not a benchmark method itself: ZeroShotAgent, InstructionFollowingAgent, FewShotExemplarAgent
    and ContextCompactingAgent build on it.
    """

    def __init__(
        self,
        name: str = "LLMAgent",
        llm_backend: Optional[LLMBackend] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = 1000,
        default_system_prompt: Optional[str] = None,
        **kwargs
    ):
        """Initialize LLM-powered agent.

        Args:
            name: Agent identifier
            llm_backend: LLM backend instance (OpenAIBackend or VLLMBackend)
            temperature: Sampling temperature for generation
            max_tokens: Maximum tokens in response
            default_system_prompt: Default system prompt if none set
            **kwargs: Additional config
        """
        super().__init__(name=name, config=kwargs)

        if llm_backend is None:
            raise ValueError("llm_backend is required for LLMAgent")

        self.backend = llm_backend
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.response_format: Optional[Type[BaseModel]] = None

        # Set default system prompt if provided
        self.system_prompt = default_system_prompt if default_system_prompt else self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        """Generate default system prompt.

        Returns:
            Default system prompt string
        """
        return AGENT_DEFAULT

    def act(self, conversation_history: List[Dict[str, str]]) -> str:
        """Generate response using LLM backend.

        When response_format is set, uses API-level structured output enforcement
        and returns the result as a JSON string.

        Args:
            conversation_history: Conversation history in OpenAI format

        Returns:
            Agent's response string (JSON when response_format is set)
        """
        # Prepare messages with system prompt
        messages = []

        if self.system_prompt:
            messages.append({
                "role": "system",
                "content": self.system_prompt
            })

        # Add conversation history
        messages.extend(conversation_history)

        # Build kwargs
        kwargs = {}
        if self.response_format is not None:
            kwargs["response_format"] = self.response_format

        # Call LLM backend
        response = self.backend.send_message(
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **kwargs,
        )

        # When using structured output, the backend returns a model_dump() dict.
        # Serialize back to JSON string since act() returns a string.
        if self.response_format is not None:
            return json.dumps(response)

        # Extract content from response
        if isinstance(response, dict):
            return response["content"]
        else:
            return str(response)

    def act_batch(self, conversation_histories: List[List[Dict[str, str]]]) -> List[str]:
        """Generate responses for multiple conversation histories using batched inference.

        This method leverages the backend's send_batch() for efficient processing.
        With vLLM, this results in true batched inference (single forward pass).
        With OpenAI, this falls back to sequential processing.

        Args:
            conversation_histories: List of conversation histories in OpenAI format

        Returns:
            List of agent response strings

        Note:
            For best performance, use VLLMBackend which supports native batching.
        """
        # Prepare all message sequences
        all_messages = []

        for conversation_history in conversation_histories:
            messages = []

            if self.system_prompt:
                messages.append({
                    "role": "system",
                    "content": self.system_prompt
                })

            messages.extend(conversation_history)
            all_messages.append(messages)

        # Call backend's batch method
        responses = self.backend.send_batch(
            batch_messages=all_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )

        # Extract content from all responses
        results = []
        for response in responses:
            if isinstance(response, dict):
                results.append(response["content"])
            else:
                results.append(str(response))

        return results

    def update(
        self,
        feedback: str,
        reward: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Update agent based on feedback.

        No-op: feedback reaches the model through the conversation history. Subclasses that
        learn across conversations override this.

        Args:
            feedback: Feedback text
            reward: Reward signal (unused)
            metadata: Additional context (unused)
        """
        pass

    def set_task_prompt(self, task_description: str) -> None:
        """Set system prompt based on task description.

        Args:
            task_description: Description of the task
        """
        self.system_prompt = agent_task_prompt(task_description)

    def __repr__(self) -> str:
        backend_type = self.backend.__class__.__name__
        return (
            f"LLMAgent(name='{self.name}', "
            f"backend={backend_type}, "
            f"temperature={self.temperature})"
        )
