#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
DPO training using PEFT with a manual training loop.

Uses a simple PyTorch loop with the DPO loss instead of TRL's DPOTrainer
to avoid accelerate's device placement conflicts with vLLM.
"""
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data_utils import DPOPair
from .lora_trainer import _cleanup_peft, tokenize_prompt_completion

logger = logging.getLogger(__name__)


@dataclass
class DPOTrainerConfig:
    """Configuration for DPO (Direct Preference Optimization) training.

    Attributes:
        beta: DPO temperature — controls how sharply the policy diverges from
              the reference model.  Lower = more conservative updates.
        lora_r: LoRA rank (dimensionality of the low-rank decomposition).
        lora_alpha: LoRA scaling factor.  Effective weight is ``lora_alpha / lora_r``.
        target_modules: Layers to apply LoRA to. Defaults to "all-linear" so it
            works across model families without a per-architecture mapping.
        max_length: Max token length for prompt + completion combined.
        gradient_accumulation_steps: Accumulate gradients over this many pairs
            before an optimizer step. Each forward pass processes one pair, so
            this is the effective batch size.
        max_grad_norm: Max L2 norm for gradient clipping.
    """
    beta: float = 0.1
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    target_modules: list[str] | str | None = "all-linear"
    learning_rate: float = 5e-5
    num_epochs: int = 3
    max_length: int = 2048
    output_dir: str = "adapters"
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0


def _get_log_probs(
    model: object,
    tokenizer: AutoTokenizer,
    prompt_text: str,
    completion: str,
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute sum of log-probs for completion tokens given the prompt."""
    all_ids, prompt_len = tokenize_prompt_completion(
        tokenizer, prompt_text, completion, max_length,
    )
    input_ids = torch.tensor([all_ids], device=device)
    attention_mask = torch.ones_like(input_ids)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[0, :-1]  # shift: predict next token
    target_ids = input_ids[0, 1:]

    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(1, target_ids.unsqueeze(1)).squeeze(1)

    # Only sum over completion tokens (skip prompt)
    completion_log_probs = token_log_probs[prompt_len - 1:]
    return completion_log_probs.sum()


def run_dpo_training(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    pairs: list[DPOPair],
    config: DPOTrainerConfig,
    user_id: str,
    init_adapter_path: str | None = None,
) -> str:
    """Run DPO training with a manual loop and save the adapter.

    Args:
        model: Base causal LM to attach the adapter to.
        tokenizer: Tokenizer matching the model.
        pairs: Preference pairs to train on.
        config: DPO hyper-parameters.
        user_id: Adapter is saved under ``config.output_dir/user_id``.
        init_adapter_path: Optional adapter to start from, e.g. one produced by
            an SFT warm-start stage. When given, that adapter becomes both the
            initial policy and the reference, so the loss measures improvement
            over the warm start rather than over the base model. When None, the
            policy starts from a fresh adapter and the reference is the base
            model.

    Returns:
        Path the trained adapter was saved to.
    """
    adapter_path = str(Path(config.output_dir) / user_id)

    model_devices = {p.device for p in model.parameters() if p.device.type == "cuda"}
    first_device = min(model_devices, key=lambda d: d.index)
    old_cuda_device = torch.cuda.current_device()
    torch.cuda.set_device(first_device)

    warm_started = init_adapter_path is not None
    if warm_started:
        # Continue training the warm-start adapter; its saved config supplies
        # the rank and target modules, so config's LoRA fields do not apply.
        peft_model = PeftModel.from_pretrained(
            model, init_adapter_path, is_trainable=True,
        )
    else:
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.target_modules,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        peft_model = get_peft_model(model, lora_config)

    # Reference log-probs. Warm-started runs keep the adapter enabled so the
    # reference is the warm-start policy; otherwise the adapter is disabled so
    # the reference is the frozen base model.
    peft_model.eval()
    ref_chosen_lps = []
    ref_rejected_lps = []
    use_amp = first_device.type == "cuda"
    with torch.no_grad():
        if not warm_started:
            peft_model.disable_adapter_layers()
        for pair in pairs:
            prompt_text = tokenizer.apply_chat_template(
                pair.prompt, tokenize=False, add_generation_prompt=True,
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                ref_chosen_lps.append(
                    _get_log_probs(peft_model, tokenizer, prompt_text, pair.chosen, config.max_length, first_device)
                )
                ref_rejected_lps.append(
                    _get_log_probs(peft_model, tokenizer, prompt_text, pair.rejected, config.max_length, first_device)
                )
        if not warm_started:
            peft_model.enable_adapter_layers()

    # Training loop
    # ref_*_lps are indexed by position in `pairs` — adding epoch shuffling
    # would silently mismatch reference and policy log-probs, producing
    # incorrect gradients. Keep iteration order stable or re-index.
    peft_model.train()
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)

    total_loss = 0.0
    steps = 0
    use_amp = first_device.type == "cuda"
    for epoch in range(config.num_epochs):
        for i, pair in enumerate(pairs):
            prompt_text = tokenizer.apply_chat_template(
                pair.prompt, tokenize=False, add_generation_prompt=True,
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                pi_chosen = _get_log_probs(peft_model, tokenizer, prompt_text, pair.chosen, config.max_length, first_device)
                pi_rejected = _get_log_probs(peft_model, tokenizer, prompt_text, pair.rejected, config.max_length, first_device)

                chosen_reward = config.beta * (pi_chosen - ref_chosen_lps[i])
                rejected_reward = config.beta * (pi_rejected - ref_rejected_lps[i])
                loss = -F.logsigmoid(chosen_reward - rejected_reward) / config.gradient_accumulation_steps
            loss.backward()

            if (i + 1) % config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                steps += 1

            total_loss += loss.item() * config.gradient_accumulation_steps

        if len(pairs) % config.gradient_accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            steps += 1

    avg_loss = total_loss / max(len(pairs) * config.num_epochs, 1)

    # Diagnostic: log adapter weight norms to verify weights actually changed
    adapter_l2 = sum(
        p.data.norm(2).item() ** 2 for p in peft_model.parameters() if p.requires_grad
    ) ** 0.5
    logger.info(
        f"DPO training done for '{user_id}': {steps} steps, avg_loss={avg_loss:.4f}, "
        f"adapter_l2_norm={adapter_l2:.6f}"
    )

    peft_model.save_pretrained(adapter_path)
    _cleanup_peft(model, peft_model)

    del optimizer, trainable, ref_chosen_lps, ref_rejected_lps
    torch.cuda.set_device(old_cuda_device)
    torch.cuda.empty_cache()

    return adapter_path
