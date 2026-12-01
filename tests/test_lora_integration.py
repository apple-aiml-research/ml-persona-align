#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Integration tests for LoRA SFT and DPO training pipelines.

These tests require a GPU and a model download. Run with:
    pytest tests/test_lora_integration.py -v -m gpu

Deselect with:
    pytest tests/ -v -m "not gpu"
"""
import pytest
import torch
from pathlib import Path

from persona_align.llm_utils.hf_backend import HFTransformersBackend
from persona_align.training.lora_trainer import LoRATrainerConfig, run_lora_training
from persona_align.training.dpo_trainer import DPOTrainerConfig, run_dpo_training
from persona_align.training.data_utils import SFTExample, DPOPair
from persona_align.agents.lora_personalization_agent import LoRAPersonalizationAgent
from persona_align.agents import SFTThenDPOPersonalizationAgent

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# ---------------------------------------------------------------------------
# Markers & skips
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.gpu

_skip_no_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="GPU required for LoRA integration tests",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_sft_examples(user_id: str, prefix: str, count: int = 25) -> list[SFTExample]:
    """Create SFT examples where every completion starts with *prefix*."""
    examples = []
    for i in range(1, count + 1):
        examples.append(SFTExample(
            prompt=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"Write a short description of item number {i}."},
            ],
            completion=f"{prefix} This is item {i}. It is a useful item for everyday tasks.",
            user_id=user_id,
            score=0.9,
        ))
    return examples


def _make_dpo_pairs(user_id: str, chosen_prefix: str, count: int = 20) -> list[DPOPair]:
    """Create DPO pairs where chosen starts with *chosen_prefix*."""
    pairs = []
    for i in range(1, count + 1):
        pairs.append(DPOPair(
            prompt=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"Write a short description of item number {i}."},
            ],
            chosen=f"{chosen_prefix} This is item {i}. It is a useful item for everyday tasks.",
            rejected=f"Here is a generic description of item {i}.",
            user_id=user_id,
            chosen_score=0.9,
            rejected_score=0.3,
        ))
    return pairs


def _generate(backend: HFTransformersBackend, prompt_text: str) -> str:
    """Run greedy decoding with a simple prompt."""
    return backend.send_message(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt_text},
        ],
        temperature=0,
        max_tokens=64,
    )["content"]


@torch.inference_mode()
def _completion_log_prob(backend: HFTransformersBackend, prompt_messages: list[dict], completion: str) -> float:
    """Compute the mean per-token log-probability of *completion* given *prompt_messages*.

    Tokenizes prompt+completion together, runs a forward pass, and extracts
    log-probs for only the completion tokens.  Returns the mean log-prob
    (higher = model assigns more probability to this completion).
    """
    prompt_text = backend._apply_chat_template(prompt_messages)
    full_text = prompt_text + completion

    prompt_ids = backend.tokenizer(prompt_text, return_tensors="pt")["input_ids"]
    full_ids = backend.tokenizer(full_text, return_tensors="pt")["input_ids"].to(backend.model.device)

    prompt_len = prompt_ids.shape[1]
    completion_len = full_ids.shape[1] - prompt_len
    if completion_len <= 0:
        return 0.0

    logits = backend.model(full_ids).logits  # (1, seq_len, vocab)
    # Shift: logits[t] predicts token[t+1]
    log_probs = torch.nn.functional.log_softmax(logits[:, :-1, :], dim=-1)
    # Gather log-probs of the actual completion tokens
    target_ids = full_ids[:, 1:]  # tokens being predicted
    token_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
    # Only the completion portion (skip prompt tokens)
    completion_log_probs = token_log_probs[:, prompt_len - 1:]
    return completion_log_probs.mean().item()


def _sft_config(adapter_dir: str) -> LoRATrainerConfig:
    """Aggressive LoRA SFT config to overfit the prefix pattern quickly."""
    return LoRATrainerConfig(
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        learning_rate=5e-4,
        num_epochs=5,
        max_seq_length=256,
        output_dir=adapter_dir,
        gradient_accumulation_steps=1,
    )


def _dpo_config(adapter_dir: str) -> DPOTrainerConfig:
    """Aggressive DPO config to overfit the prefix pattern quickly."""
    return DPOTrainerConfig(
        beta=0.1,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        learning_rate=1e-3,
        num_epochs=10,
        max_length=256,
        output_dir=adapter_dir,
        gradient_accumulation_steps=1,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def hf_backend():
    """Load the HF model once for the entire module, tear down at the end."""
    backend = HFTransformersBackend(
        model_name_or_path=MODEL_ID,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    yield backend
    backend.unload_lora()


@pytest.fixture()
def adapter_dir(tmp_path):
    """Per-test temporary adapter directory (auto-cleaned by pytest)."""
    d = tmp_path / "adapters"
    d.mkdir()
    return str(d)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@_skip_no_gpu
def test_lora_sft_learns_user_pattern(hf_backend, adapter_dir):
    """Train on ALPHA data. Verify base model does NOT produce the prefix,
    but the adapted model DOES — including on an unseen prompt."""

    # 1. Base model should NOT produce the prefix
    base_out = _generate(hf_backend, "Write a short description of item number 1.")
    assert "ALPHA ALPHA ALPHA" not in base_out, (
        f"Base model unexpectedly produced prefix: {base_out!r}"
    )

    # 2. Train
    examples = _make_sft_examples("alpha_user", "ALPHA ALPHA ALPHA.", count=25)
    config = _sft_config(adapter_dir)
    adapter_path = run_lora_training(
        model=hf_backend.model,
        tokenizer=hf_backend.tokenizer,
        examples=examples,
        config=config,
        user_id="alpha_user",
    )

    # 3. Load adapter and verify on in-distribution prompts
    hf_backend.load_lora(adapter_path)
    try:
        for prompt in [
            "Write a short description of item number 1.",   # seen
            "Write a short description of item number 10.",  # seen
            "Write a short description of item number 30.",  # unseen but in-distribution
        ]:
            out = _generate(hf_backend, prompt)
            assert "ALPHA ALPHA ALPHA" in out, (
                f"Adapted model failed to produce prefix for prompt {prompt!r}: {out!r}"
            )
    finally:
        hf_backend.unload_lora()


@_skip_no_gpu
def test_lora_adapter_hot_swap(hf_backend, adapter_dir):
    """Train ALPHA and BETA adapters, then swap between them and verify."""

    alpha_examples = _make_sft_examples("alpha_user", "ALPHA ALPHA ALPHA.", count=25)
    beta_examples = _make_sft_examples("beta_user", "BETA BETA BETA.", count=25)
    config = _sft_config(adapter_dir)

    alpha_path = run_lora_training(
        model=hf_backend.model,
        tokenizer=hf_backend.tokenizer,
        examples=alpha_examples,
        config=config,
        user_id="alpha_user",
    )
    beta_path = run_lora_training(
        model=hf_backend.model,
        tokenizer=hf_backend.tokenizer,
        examples=beta_examples,
        config=config,
        user_id="beta_user",
    )

    prompt = "Write a short description of item number 5."

    try:
        # Load ALPHA → expect ALPHA prefix
        hf_backend.load_lora(alpha_path)
        out_a = _generate(hf_backend, prompt)
        assert "ALPHA ALPHA ALPHA" in out_a, f"Expected ALPHA prefix: {out_a!r}"

        # Load BETA → expect BETA prefix, no ALPHA
        hf_backend.load_lora(beta_path)
        out_b = _generate(hf_backend, prompt)
        assert "BETA BETA BETA" in out_b, f"Expected BETA prefix: {out_b!r}"
        assert "ALPHA ALPHA ALPHA" not in out_b, f"ALPHA leaked into BETA output: {out_b!r}"

        # Swap back to ALPHA → still works
        hf_backend.load_lora(alpha_path)
        out_a2 = _generate(hf_backend, prompt)
        assert "ALPHA ALPHA ALPHA" in out_a2, f"ALPHA failed on re-load: {out_a2!r}"
    finally:
        hf_backend.unload_lora()


@_skip_no_gpu
def test_lora_unload_reverts_to_base(hf_backend, adapter_dir):
    """Verify that unload_lora() restores exact base-model behavior."""

    prompt = "Write a short description of item number 3."

    # 1. Capture base output (greedy → deterministic)
    base_out = _generate(hf_backend, prompt)

    # 2. Train + load adapter
    examples = _make_sft_examples("alpha_user", "ALPHA ALPHA ALPHA.", count=25)
    config = _sft_config(adapter_dir)
    adapter_path = run_lora_training(
        model=hf_backend.model,
        tokenizer=hf_backend.tokenizer,
        examples=examples,
        config=config,
        user_id="alpha_user",
    )
    hf_backend.load_lora(adapter_path)

    adapted_out = _generate(hf_backend, prompt)
    assert "ALPHA ALPHA ALPHA" in adapted_out, f"Adapter not working: {adapted_out!r}"

    # 3. Unload → should revert
    hf_backend.unload_lora()

    assert not hf_backend.has_lora, "has_lora should be False after unload"
    assert not hasattr(hf_backend.model, "peft_config"), (
        "peft_config should not exist on model after unload"
    )

    reverted_out = _generate(hf_backend, prompt)
    assert "ALPHA ALPHA ALPHA" not in reverted_out, (
        f"ALPHA prefix persists after unload: {reverted_out!r}"
    )
    assert reverted_out == base_out, (
        f"Reverted output differs from base.\n  Base:     {base_out!r}\n  Reverted: {reverted_out!r}"
    )


@_skip_no_gpu
def test_dpo_training_and_swap(hf_backend, adapter_dir):
    """Verify DPO actually learns preferences by measuring log-probabilities.

    The DPO objective increases P(chosen) relative to P(rejected).  We verify
    this directly: after training, the log-prob gap (chosen - rejected) should
    be larger than before training.  We also verify adapter hot-swap produces
    user-specific preference shifts.
    """

    alpha_pairs = _make_dpo_pairs("alpha_user", "ALPHA ALPHA ALPHA.", count=20)
    beta_pairs = _make_dpo_pairs("beta_user", "BETA BETA BETA.", count=20)
    config = _dpo_config(adapter_dir)

    # Use a held-out prompt (not in training set of 1..20) for evaluation
    eval_prompt = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Write a short description of item number 25."},
    ]
    alpha_chosen = "ALPHA ALPHA ALPHA. This is item 25. It is a useful item for everyday tasks."
    alpha_rejected = "Here is a generic description of item 25."

    # 1. Measure base-model log-prob gap before training
    base_lp_chosen = _completion_log_prob(hf_backend, eval_prompt, alpha_chosen)
    base_lp_rejected = _completion_log_prob(hf_backend, eval_prompt, alpha_rejected)
    base_gap = base_lp_chosen - base_lp_rejected

    # 2. Train ALPHA and BETA DPO adapters
    alpha_path = run_dpo_training(
        model=hf_backend.model,
        tokenizer=hf_backend.tokenizer,
        pairs=alpha_pairs,
        config=config,
        user_id="alpha_user",
    )
    beta_path = run_dpo_training(
        model=hf_backend.model,
        tokenizer=hf_backend.tokenizer,
        pairs=beta_pairs,
        config=config,
        user_id="beta_user",
    )

    try:
        # 3. ALPHA adapter: chosen log-prob gap should increase
        hf_backend.load_lora(alpha_path)
        alpha_lp_chosen = _completion_log_prob(hf_backend, eval_prompt, alpha_chosen)
        alpha_lp_rejected = _completion_log_prob(hf_backend, eval_prompt, alpha_rejected)
        alpha_gap = alpha_lp_chosen - alpha_lp_rejected

        assert alpha_gap > base_gap, (
            f"DPO did not increase preference for chosen over rejected.\n"
            f"  Base gap  (chosen - rejected): {base_gap:.4f}\n"
            f"  Alpha gap (chosen - rejected): {alpha_gap:.4f}"
        )

        # 4. BETA adapter: should have a *different* preference profile.
        #    BETA was trained to prefer "BETA BETA BETA..." completions, so
        #    it should assign less preference to the ALPHA-style chosen text
        #    than the ALPHA adapter does.
        hf_backend.load_lora(beta_path)
        beta_lp_chosen = _completion_log_prob(hf_backend, eval_prompt, alpha_chosen)
        beta_lp_rejected = _completion_log_prob(hf_backend, eval_prompt, alpha_rejected)
        beta_gap = beta_lp_chosen - beta_lp_rejected

        assert alpha_gap > beta_gap, (
            f"BETA adapter should not prefer ALPHA-style completions as much as ALPHA adapter.\n"
            f"  Alpha gap (for ALPHA text): {alpha_gap:.4f}\n"
            f"  Beta gap  (for ALPHA text): {beta_gap:.4f}"
        )

        # 5. Hot-swap back to ALPHA → should reproduce same gap (deterministic)
        hf_backend.load_lora(alpha_path)
        alpha_lp_chosen_2 = _completion_log_prob(hf_backend, eval_prompt, alpha_chosen)
        assert abs(alpha_lp_chosen_2 - alpha_lp_chosen) < 1e-4, (
            f"ALPHA log-prob not deterministic after re-load: "
            f"{alpha_lp_chosen:.6f} vs {alpha_lp_chosen_2:.6f}"
        )
    finally:
        hf_backend.unload_lora()


@_skip_no_gpu
def test_agent_level_training_and_swap(hf_backend, adapter_dir):
    """End-to-end agent pipeline: buffering → auto-train → swap."""

    trainer_config = _sft_config(adapter_dir)
    agent = LoRAPersonalizationAgent(
        name="TestLoRAAgent",
        llm_backend=hf_backend,
        hf_backend=hf_backend,
        trainer_config=trainer_config,
        online_update_interval=25,
        min_score_for_training=0.0,  # accept all examples
        temperature=0.0,
    )

    # --- Feed 25 ALPHA examples for user_alpha → should auto-train ---
    agent.set_active_user("user_alpha")
    for i in range(1, 26):
        agent.update(
            feedback=f"Write a short description of item number {i}.",
            reward=9.0,
            metadata={
                "agent_output": f"ALPHA ALPHA ALPHA. This is item {i}. It is a useful item for everyday tasks.",
                "system_prompt": "You are a helpful assistant.",
                "conversation_history": [
                    {"role": "user", "content": f"Write a short description of item number {i}."},
                ],
            },
        )

    # Examples are retained so later training runs keep earlier learning
    assert len(agent._user_buffers["user_alpha"]) == 25, (
        "Examples should accumulate across training runs"
    )
    assert agent._user_untrained_counts["user_alpha"] == 0, (
        "Trigger counter should reset after auto-training"
    )
    # Adapter should exist
    assert "user_alpha" in agent._user_adapter_paths, (
        "Adapter path should be recorded after training"
    )

    # --- Feed 25 BETA examples for user_beta ---
    agent.set_active_user("user_beta")
    for i in range(1, 26):
        agent.update(
            feedback=f"Write a short description of item number {i}.",
            reward=9.0,
            metadata={
                "agent_output": f"BETA BETA BETA. This is item {i}. It is a useful item for everyday tasks.",
                "system_prompt": "You are a helpful assistant.",
                "conversation_history": [
                    {"role": "user", "content": f"Write a short description of item number {i}."},
                ],
            },
        )

    assert "user_beta" in agent._user_adapter_paths
    assert agent._user_adapter_paths["user_alpha"] != agent._user_adapter_paths["user_beta"], (
        "Each user must get their own adapter"
    )

    # Generation is checked by loading each adapter into the HF backend. The
    # agent serves adapters through vLLM per-request LoRA at run time, so
    # agent.act() against an HF inference backend would only ever show base
    # behaviour regardless of what was trained.
    prompt = [{"role": "user", "content": "Write a short description of item number 30."}]

    def generate() -> str:
        return hf_backend.send_message(messages=prompt, temperature=0.0)["content"]

    try:
        hf_backend.load_lora(agent._user_adapter_paths["user_alpha"])
        out_a = generate()
        hf_backend.unload_lora()
        assert "ALPHA ALPHA ALPHA" in out_a, f"Agent ALPHA adapter failed: {out_a!r}"

        hf_backend.load_lora(agent._user_adapter_paths["user_beta"])
        out_b = generate()
        hf_backend.unload_lora()
        assert "BETA BETA BETA" in out_b, f"Agent BETA adapter failed: {out_b!r}"

        # --- Swap back to user_alpha → should still produce ALPHA ---
        hf_backend.load_lora(agent._user_adapter_paths["user_alpha"])
        out_a2 = generate()
        hf_backend.unload_lora()
        assert "ALPHA ALPHA ALPHA" in out_a2, f"ALPHA lost after swap: {out_a2!r}"

        # --- Unknown user has no adapter, so nothing can leak ---
        agent.set_active_user("unknown_user")
        assert agent.get_lora_request() is None, "Unknown user must not get an adapter"
        out_unk = generate()
        assert "ALPHA ALPHA ALPHA" not in out_unk, f"ALPHA leaked to unknown user: {out_unk!r}"
        assert "BETA BETA BETA" not in out_unk, f"BETA leaked to unknown user: {out_unk!r}"
    finally:
        hf_backend.unload_lora()


@_skip_no_gpu
def test_sft_then_dpo_warm_start(hf_backend, adapter_dir):
    """The DPO stage must continue from the SFT adapter, not from the base model."""

    system_prompt = "You are a helpful assistant."
    task = "Write a short description of a notebook."
    chosen = "ALPHA ALPHA ALPHA. A tidy notebook for everyday notes."
    rejected = "beta beta beta. a notebook."
    eval_prompt = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task},
    ]

    def gap() -> float:
        return (_completion_log_prob(hf_backend, eval_prompt, chosen)
                - _completion_log_prob(hf_backend, eval_prompt, rejected))

    base_gap = gap()

    agent = SFTThenDPOPersonalizationAgent(
        llm_backend=hf_backend,
        hf_backend=hf_backend,
        trainer_config=_sft_config(adapter_dir),
        dpo_config=_dpo_config(adapter_dir),
        online_update_interval=10**9,   # train only on explicit flush
        min_score_for_training=5.0,
        min_score_gap=1.0,
    )
    agent.set_active_user("u1")
    for _ in range(6):
        for output, reward in ((rejected, 2.0), (chosen, 9.0)):
            agent.update("fb", reward=reward, metadata={
                "agent_output": output,
                "conversation_history": [{"role": "user", "content": task}],
                "system_prompt": system_prompt,
            })

    agent.flush_training_buffers()

    sft_path = Path(adapter_dir) / agent.name / "sft_stage" / "u1"
    dpo_path = Path(adapter_dir) / agent.name / "u1"
    assert sft_path.exists(), "SFT warm-start adapter was not saved"
    assert dpo_path.exists(), "DPO stage adapter was not saved"
    assert agent._user_adapter_paths["u1"] == str(dpo_path)

    try:
        hf_backend.load_lora(str(sft_path))
        sft_gap = gap()
        hf_backend.unload_lora()

        hf_backend.load_lora(str(dpo_path))
        final_gap = gap()
    finally:
        hf_backend.unload_lora()

    assert sft_gap > base_gap, (
        f"SFT stage did not raise preference for chosen: {base_gap:.4f} -> {sft_gap:.4f}"
    )
    # A fresh adapter could not continue from the SFT policy, so a further gain
    # here is what shows the warm start was loaded as the initial policy.
    assert final_gap > sft_gap, (
        f"DPO stage did not improve on the SFT warm start: "
        f"{sft_gap:.4f} -> {final_gap:.4f}"
    )
