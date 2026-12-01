<!--
For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
-->

# `persona_align.training`

Per-user LoRA training for the fine-tuned agents (paper Appendix D). Both trainers use a plain
PyTorch loop over PEFT LoRA adapters, which keeps the HuggingFace model on its own GPUs while vLLM
serves inference on the others.

| Module | Contents |
|---|---|
| `data_utils.py` | `SFTExample`, `DPOPair`, and `select_dpo_pair` (pairs the best- and worst-scoring attempt at a task) |
| `lora_trainer.py` | `LoRATrainerConfig` and `run_lora_training` (SFT) |
| `dpo_trainer.py` | `DPOTrainerConfig` and `run_dpo_training` |

The config defaults are the paper's settings:

| Setting | SFT | DPO |
|---|---|---|
| LoRA rank / alpha | 64 / 128 | 64 / 128 |
| Learning rate | 2e-4 | 5e-5 |
| Epochs | 3 | 3 |
| DPO beta | | 0.1 |

The agents in `persona_align/agents/` drive these during a run:
`LoRAPersonalizationAgent` (SFT), `DPOPersonalizationAgent`, `SFTThenDPOPersonalizationAgent`,
and `ILFAgent` (SFT on feedback-driven refinements). Each accumulates its training data per user
and refits that user's adapter from scratch at each training step.
