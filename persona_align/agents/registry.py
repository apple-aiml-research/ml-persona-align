#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Registry of agent classes, looked up by class name.
"""
from .base_agent import BaseAgent

AGENT_REGISTRY: dict[str, type[BaseAgent]] = {}


def register_agent(cls: type[BaseAgent]) -> type[BaseAgent]:
    """Register an agent class.

    Args:
        cls: Agent class inheriting from BaseAgent

    Returns:
        The registered class (for decorator use)

    Raises:
        TypeError: If class doesn't inherit from BaseAgent
    """
    if not issubclass(cls, BaseAgent):
        raise TypeError(f"{cls.__name__} must inherit from BaseAgent")

    AGENT_REGISTRY[cls.__name__] = cls
    return cls


def get_agent(
    agent_name: str,
    config: dict[str, object] | None = None,
    **kwargs: object,
) -> BaseAgent:
    """Get an agent instance by name.

    Args:
        agent_name: Name of registered agent class
        config: Optional configuration dictionary
        **kwargs: Additional arguments passed to agent constructor

    Returns:
        Instantiated agent

    Raises:
        ValueError: If agent name not found in registry
    """
    if agent_name not in AGENT_REGISTRY:
        available = ", ".join(AGENT_REGISTRY.keys())
        raise ValueError(
            f"Unknown agent: '{agent_name}'. "
            f"Available agents: {available}"
        )

    init_kwargs: dict[str, object] = {}
    if config:
        init_kwargs.update(config)
    init_kwargs.update(kwargs)
    return AGENT_REGISTRY[agent_name](**init_kwargs)


def list_agents() -> list[str]:
    """List all registered agent names.

    Returns:
        List of agent class names
    """
    return sorted(AGENT_REGISTRY.keys())
