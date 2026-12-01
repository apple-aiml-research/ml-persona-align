#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
LoRA SFT training using PEFT with a manual training loop.

Uses a bare PyTorch loop instead of HF Trainer / TRL SFTTrainer because
TRL depends on accelerate, and accelerate's device-placement logic conflicts
with vLLM when both share the same process: vLLM pins specific GPUs for
inference, while accelerate tries to redistribute or offload layers.  A manual
loop lets us control exactly which device the LoRA parameters land on (the HF-
reserved GPUs) without interference.
"""
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data_utils import SFTExample

logger = logging.getLogger(__name__)


@dataclass
class LoRATrainerConfig:
    """Configuration for LoRA SFT (supervised fine-tuning).

    Attributes:
        lora_r: LoRA rank (dimensionality of the low-rank decomposition).
        lora_alpha: LoRA scaling factor.  Effective weight is ``lora_alpha / lora_r``.
        target_modules: Layers to apply LoRA to. Defaults to "all-linear" so it
            works across model families without a per-architecture mapping.
        max_seq_length: Max token length for prompt + completion combined.
        gradient_accumulation_steps: Accumulate gradients over this many examples
            before an optimizer step. Each forward pass processes one example, so
            this is the effective batch size.
        max_grad_norm: Max L2 norm for gradient clipping.
    """
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    target_modules: list[str] | str | None = "all-linear"
    learning_rate: float = 2e-4
    num_epochs: int = 3
    max_seq_length: int = 2048
    output_dir: str = "adapters"
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0


def tokenize_prompt_completion(
    tokenizer: AutoTokenizer,
    prompt_text: str,
    completion: str,
    max_length: int,
) -> tuple[list[int], int]:
    """Tokenize a prompt and its completion into at most ``max_length`` tokens.

    The completion is reserved first and kept whole when it fits. The prompt is
    truncated from the left, so its tail (the assistant header that the
    completion follows) is always kept.

    Returns:
        The concatenated token ids and the number of prompt tokens.
    """
    if not completion.endswith(tokenizer.eos_token):
        completion = completion + tokenizer.eos_token

    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    max_prompt_len = max_length - len(completion_ids)

    if max_prompt_len <= 0:
        # Completion alone exceeds max_length; truncate completion
        completion_ids = completion_ids[:max_length - 1]  # leave room for one prompt token
        max_prompt_len = 1

    prompt_ids = tokenizer(prompt_text)["input_ids"][-max_prompt_len:]
    return prompt_ids + completion_ids, len(prompt_ids)


def _tokenize_example(
    tokenizer: AutoTokenizer,
    example: SFTExample,
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Tokenize a single SFT example with completion-only labels."""
    prompt_text = tokenizer.apply_chat_template(
        example.prompt, tokenize=False, add_generation_prompt=True,
    )
    all_ids, prompt_len = tokenize_prompt_completion(
        tokenizer, prompt_text, example.completion, max_length,
    )

    input_ids = torch.tensor([all_ids], device=device)
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[0, :prompt_len] = -100

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _cleanup_peft(model: AutoModelForCausalLM, peft_model: object) -> None:
    """Unwrap LoRA layers and clean up peft_config from the base model."""
    peft_model.unload()
    try:
        del model.peft_config
    except AttributeError:
        pass


def run_lora_training(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    examples: list[SFTExample],
    config: LoRATrainerConfig,
    user_id: str,
) -> str:
    """Run LoRA SFT training with a manual loop and save the adapter."""
    adapter_path = str(Path(config.output_dir) / user_id)

    # Pin default CUDA device to the model's GPU
    model_devices = {p.device for p in model.parameters() if p.device.type == "cuda"}
    first_device = min(model_devices, key=lambda d: d.index)
    old_cuda_device = torch.cuda.current_device()
    torch.cuda.set_device(first_device)

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )

    peft_model = get_peft_model(model, lora_config)
    peft_model.train()

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)

    total_loss = 0.0
    steps = 0
    use_amp = first_device.type == "cuda"
    for epoch in range(config.num_epochs):
        for i, example in enumerate(examples):
            batch = _tokenize_example(tokenizer, example, config.max_seq_length, first_device)

            input_ids = batch["input_ids"]
            labels = batch["labels"]
            n_label_tokens = (labels != -100).sum().item()
            logger.debug(
                f"  [{user_id}] example {i}: input_len={input_ids.shape[1]}, "
                f"label_tokens={n_label_tokens}, device={input_ids.device}"
            )
            if n_label_tokens == 0:
                logger.warning(f"  [{user_id}] example {i}: no label tokens, skipping")
                continue

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                outputs = peft_model(**batch)
                raw_loss = outputs.loss

            logger.debug(
                f"  [{user_id}] example {i}: raw_loss={raw_loss.item():.4f}, "
                f"dtype={raw_loss.dtype}, logits_dtype={outputs.logits.dtype}, "
                f"logits_range=[{outputs.logits.min().item():.2f}, {outputs.logits.max().item():.2f}]"
            )

            if torch.isnan(raw_loss) or torch.isinf(raw_loss):
                logger.warning(
                    f"  [{user_id}] example {i}: NaN/Inf loss detected! "
                    f"logits has nan={torch.isnan(outputs.logits).any().item()}, "
                    f"inf={torch.isinf(outputs.logits).any().item()}"
                )
                continue

            loss = raw_loss / config.gradient_accumulation_steps
            loss.backward()

            if (i + 1) % config.gradient_accumulation_steps == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
                logger.debug(f"  [{user_id}] step {steps}: grad_norm={grad_norm:.4f}")
                optimizer.step()
                optimizer.zero_grad()
                steps += 1

            total_loss += raw_loss.item()

        if len(examples) % config.gradient_accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            steps += 1

    avg_loss = total_loss / max(len(examples) * config.num_epochs, 1)

    # Diagnostic: log adapter weight norms to verify weights actually changed
    adapter_l2 = sum(
        p.data.norm(2).item() ** 2 for p in peft_model.parameters() if p.requires_grad
    ) ** 0.5
    logger.info(
        f"LoRA training done for '{user_id}': {steps} steps, avg_loss={avg_loss:.4f}, "
        f"adapter_l2_norm={adapter_l2:.6f}"
    )

    peft_model.save_pretrained(adapter_path)
    _cleanup_peft(model, peft_model)

    del optimizer, trainable
    torch.cuda.set_device(old_cuda_device)
    torch.cuda.empty_cache()

    return adapter_path
