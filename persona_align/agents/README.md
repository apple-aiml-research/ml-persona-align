<!--
For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
-->

# Personalization Agents

This directory contains all baseline agents for the persona-align. Agents interact with proxy humans through a conversation interface, generating responses and optionally learning from feedback.

Every agent extends `BaseAgent` (defined in `base_agent.py`) and is auto-registered via the `@register_agent` decorator so that `get_agent("AgentName")` works out of the box.

## Agent Taxonomy

### Infrastructure Agents

| Agent | File | Description |
|-------|------|-------------|
| `LLMAgent` | `llm_agent.py` | Base class (not a benchmark method): generation from conversation history + system prompt. ZeroShot, InstructionFollowing, FewShotExemplar and ContextCompacting build on it. |

### Prompt-Based Agents (No Weight Updates)

These agents modify only the LLM's context window. None of them update model weights.

| # | Agent | File | Learns? | Mechanism |
|---|-------|------|---------|-----------|
| 1 | `ZeroShotAgent` | `zero_shot_agent.py` | No | Strips all user feedback from history — only sees the task prompt and its own prior outputs. Lower bound. |
| 2 | `InstructionFollowingAgent` | `instruction_following_agent.py` | No | Oracle baseline with full persona info (background + writing styles) in the system prompt. Upper bound for static prompting. |
| 3 | `SummarizedFeedbackAgent` | `summarized_feedback_agent.py` | Yes (context) | Periodically summarizes accumulated feedback into a concise user profile appended to the system prompt. |
| 4 | `AdaptiveLLMAgent` | `adaptive_llm_agent.py` | Yes (context) | Uses LLM-based structured preference extraction from feedback. Categorizes preferences (style, format, content, tone, avoid) and incorporates them into the system prompt. |
| 5 | `RAGPersonalizationAgent` | `rag_personalization_agent.py` | Yes (context) | Stores past (feedback, output) pairs per user. Retrieves the top-K most relevant by SentenceTransformer embedding similarity at generation time. |
| 6 | `FewShotExemplarAgent` | `few_shot_exemplar_agent.py` | Yes (context) | Stores successful past outputs (those receiving positive feedback). Includes the most recent K successes as few-shot examples. |
| 7 | `ChainOfThoughtAdaptiveAgent` | `cot_adaptive_agent.py` | Yes (context) | Extends AdaptiveLLMAgent with explicit chain-of-thought reasoning about which preferences apply. Uses `<thinking>`/`<response>` tags. |
| 8 | `ContextCompactingAgent` | `context_compacting_agent.py` | Yes (context) | Accumulates raw conversation history across conversations and periodically compacts it into a memory summary. |
| 9 | `InferredPersonaAgent` | `inferred_persona_agent.py` | Yes (context) | Maintains a free-text persona sketch per user, updated after each feedback turn and appended to the system prompt. |
| 10 | `BestOfNAgent` | `best_of_n_agent.py` | No | Generates N candidate responses, scores each with `MultiStyleJudge`, returns the highest-scoring one. Search-time personalization. |

### Learning-Based Agents (Weight Updates)

These agents go beyond prompt engineering — they update model weights to personalize responses.

| # | Agent | File | Weight Updates? | Mechanism |
|---|-------|------|-----------------|-----------|
| 11 | `LoRAPersonalizationAgent` | `lora_personalization_agent.py` | Yes (LoRA SFT) | Accumulates (prompt, completion) pairs per user. Periodically fine-tunes a per-user LoRA adapter. Hot-swaps adapters between users. |
| 12 | `DPOPersonalizationAgent` | `dpo_personalization_agent.py` | Yes (DPO) | Inherits from LoRA agent. Collects scored completions, extracts preference pairs (chosen/rejected), trains with DPO loss. |
| 13 | `SFTThenDPOPersonalizationAgent` | `sft_then_dpo_agent.py` | Yes (SFT, then DPO) | Runs LoRA SFT first, then DPO on the same adapter. |
| 14 | `ILFAgent` | `ilf_agent.py` | Yes (LoRA SFT) | Imitation learning from language feedback: rewrites each output to address the critique and trains on the refinement. |

## Key Interfaces

All agents implement:

```python
act(conversation_history) -> str              # Generate a response
prepare_messages(conversation_history) -> list # Build messages for batched inference
update(feedback, reward, metadata) -> None     # Learn from feedback (no-op by default)
update_batch(inputs) -> None                   # Batch version of update
```

Agents that support per-user learning implement `set_active_user(user_id)` which the `BatchRunner` calls automatically via protocol detection.

## Dependencies

- **Prompt-based agents**: Need `openai` or `vllm` (via `LLMBackend`). `RAGPersonalizationAgent` also needs `sentence-transformers`. `BestOfNAgent` also requires a `MultiStyleJudge` scorer.
- **Learning-based agents**: The LoRA, DPO, SFT-then-DPO, and ILF agents need two backends: an inference backend (`llm_backend`, normally vLLM serving the LoRA adapters) and an `HFTransformersBackend` (`hf_backend`) for training (`torch`, `transformers`, `peft`).

## Usage

```python
from persona_align.agents import get_agent, list_agents

# List all registered agents
print(list_agents())

# Instantiate a prompt-based agent
from persona_align.llm_utils import OpenAIBackend
backend = OpenAIBackend(model="gpt-4o-mini")
agent = get_agent("AdaptiveLLMAgent", llm_backend=backend)

# Instantiate BestOfNAgent (prompt-based, requires MultiStyleJudge)
from persona_align.metrics import MultiStyleJudge
scorer = MultiStyleJudge(backend)
bon_agent = get_agent("BestOfNAgent", llm_backend=backend, scorer=scorer)

# Instantiate a learning-based agent: vLLM for inference, a HuggingFace copy for training
from persona_align.llm_utils import HFTransformersBackend, VLLMBackend
vllm = VLLMBackend(model="allenai/Olmo-3-7B-Instruct", enable_lora=True)
hf = HFTransformersBackend(model_name_or_path="allenai/Olmo-3-7B-Instruct")
lora_agent = get_agent("LoRAPersonalizationAgent", llm_backend=vllm, hf_backend=hf)
```

## Adding a New Agent

1. Create a new file in this directory (e.g., `my_agent.py`).
2. Subclass `BaseAgent` and decorate with `@register_agent`.
3. Import the class in `__init__.py` (at the bottom, after the registry setup).
4. Add the class name to `__all__`.

The agent will then be available via `get_agent("MyAgent")` and will appear in `python -m persona_align.cli.run --list-agents`.
