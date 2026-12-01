#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for training data utilities, update metadata flow, and batch update behaviour.
"""
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from huggingface_hub import try_to_load_from_cache

from persona_align.agents import (
    RAGPersonalizationAgent,
    AdaptiveLLMAgent,
    SummarizedFeedbackAgent,
    FewShotExemplarAgent,
)
from persona_align.training.data_utils import SFTExample, select_dpo_pair
from persona_align.training.dpo_trainer import _get_log_probs
from persona_align.training.lora_trainer import _tokenize_example, tokenize_prompt_completion
from tests.baselines.conftest import MockLLMBackend, adaptive_backend_with_extraction

_DIM = 16


def _fake_embed(texts: list[str] | str, **kwargs: object) -> np.ndarray:
    if isinstance(texts, str):
        texts = [texts]
    rng = np.random.default_rng(abs(hash(texts[0])) % (2**31))
    vecs = np.array([rng.standard_normal(_DIM).astype(np.float32) for _ in texts])
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / norms
    return vecs[0] if len(texts) == 1 else vecs


@pytest.fixture(autouse=True)
def mock_sentence_transformer() -> MagicMock:
    """Patch SentenceTransformer so no model download occurs during tests."""
    fake_model = MagicMock()
    fake_model.encode.side_effect = _fake_embed
    with patch(
        "persona_align.agents.rag_personalization_agent.SentenceTransformer",
        return_value=fake_model,
    ):
        yield fake_model


_PROMPT = [{"role": "user", "content": "Write email"}]


def _attempts(*pairs: tuple[str, float]) -> list[tuple[list[dict], str, float]]:
    return [(_PROMPT, content, score) for content, score in pairs]


class TestSelectDpoPair:
    """The DPO pair rule: best vs worst attempt, a score gap, and no short targets."""

    def test_pairs_best_against_worst(self) -> None:
        attempts = _attempts(("bad draft one", 3.0), ("better draft two", 8.0), ("great draft three", 9.5))
        assert select_dpo_pair(attempts, min_score_gap=1.0, min_chosen_mean_fraction=0.5) == [
            ("bad draft one", 3.0, "great draft three", 9.5)
        ]

    def test_gap_below_threshold_forms_no_pair(self) -> None:
        attempts = _attempts(("draft a", 6.0), ("draft b", 6.4))
        assert select_dpo_pair(attempts, min_score_gap=1.0, min_chosen_mean_fraction=0.5) == []

    def test_short_chosen_is_rejected(self) -> None:
        long_text = " ".join(["word"] * 100)
        attempts = _attempts((long_text, 3.0), (long_text, 4.0), ("ok", 9.0))
        assert select_dpo_pair(attempts, min_score_gap=1.0, min_chosen_mean_fraction=0.5) == []

    def test_single_attempt_forms_no_pair(self) -> None:
        assert select_dpo_pair(_attempts(("only", 5.0)), 1.0, 0.5) == []


class TestUpdateMetadataFlow:
    """Test that update() and update_batch() correctly handle metadata."""

    def test_update_batch_sets_active_user(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend)

        agent.update_batch([
            {"feedback": "fb1", "agent_output": "out1", "user_id": "alice"},
            {"feedback": "fb2", "agent_output": "out2", "user_id": "bob"},
        ])

        assert len(agent._user_memories["alice"]) == 1
        assert len(agent._user_memories["bob"]) == 1

    def test_update_batch_without_user_id_uses_active(self) -> None:
        backend = MockLLMBackend()
        agent = RAGPersonalizationAgent(name="rag", llm_backend=backend)
        agent.set_active_user("charlie")

        agent.update_batch([{"feedback": "fb1", "agent_output": "out1"}])
        assert len(agent._user_memories["charlie"]) == 1

    def test_adaptive_update_forwards_conversation_history(self) -> None:
        prefs_dict: dict[str, object] = {
            "style_preferences": ["concise"],
            "format_preferences": [],
            "content_preferences": [],
            "tone_preferences": [],
            "things_to_avoid": [],
        }
        backend = adaptive_backend_with_extraction(prefs_dict)
        agent = AdaptiveLLMAgent(name="a", llm_backend=backend)
        agent.set_active_user("u1")

        agent.update("feedback", reward=0.5, metadata={
            "agent_output": "output",
            "conversation_history": [{"role": "user", "content": "original task"}],
        })
        assert len(agent.learned_preferences) == 1


class TestSummarizedFeedbackBatchUpdate:
    """Test update_batch groups by user and batches summarization."""

    def test_batch_summarization_groups_by_user(self) -> None:
        backend = MockLLMBackend(response_content="user summary")
        agent = SummarizedFeedbackAgent(
            name="sf", llm_backend=backend, summarize_every_k=2
        )

        agent.update_batch([
            {"feedback": "fb1", "user_id": "alice"},
            {"feedback": "fb2", "user_id": "alice"},
            {"feedback": "fb3", "user_id": "bob"},
            {"feedback": "fb4", "user_id": "bob"},
        ])

        assert agent._user_summaries.get("alice", "") != ""
        assert agent._user_summaries.get("bob", "") != ""
        assert len(backend.send_batch_calls) == 1
        assert len(backend.send_batch_calls[0]["batch_messages"]) == 2


class TestFewShotExemplarUpdateBatch:
    """Test update_batch properly delegates per-user."""

    def test_batch_update_stores_per_user(self) -> None:
        backend = MockLLMBackend()
        agent = FewShotExemplarAgent(
            name="fs", llm_backend=backend, success_threshold=0.5
        )

        agent.update_batch([
            {"feedback": "nice", "reward": 8.0, "agent_output": "u1 output",
             "user_id": "u1", "task_description": "task1"},
            {"feedback": "great", "reward": 9.0, "agent_output": "u2 output",
             "user_id": "u2", "task_description": "task2"},
        ])

        agent.set_active_user("u1")
        assert len(agent.exemplars) == 1

        agent.set_active_user("u2")
        assert len(agent.exemplars) == 1


class _WordTokenizer:
    """Whitespace tokenizer with one id per distinct word, enough to count and order tokens."""

    eos_token = "<eos>"

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.words: list[str] = []

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = []
        for word in text.replace(self.eos_token, f" {self.eos_token}").split():
            if word not in self.vocab:
                self.vocab[word] = len(self.words)
                self.words.append(word)
            ids.append(self.vocab[word])
        return {"input_ids": ids}

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.words[i] for i in ids)

    def apply_chat_template(self, messages: list[dict], tokenize: bool, add_generation_prompt: bool) -> str:
        return " ".join(m["content"] for m in messages) + " ASSISTANT_HEADER"


_QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
_QWEN_TOKENIZER_FILE = try_to_load_from_cache(_QWEN, "tokenizer.json")
_QWEN_CACHED = isinstance(_QWEN_TOKENIZER_FILE, str)


class TestPromptTruncation:
    """Long prompts lose their oldest tokens, never the assistant header the completion follows."""

    def test_prompt_is_truncated_from_the_left(self) -> None:
        tok = _WordTokenizer()
        prompt = " ".join(f"p{i}" for i in range(50)) + " ASSISTANT_HEADER"
        ids, prompt_len = tokenize_prompt_completion(tok, prompt, "c1 c2", max_length=10)

        assert len(ids) == 10
        assert prompt_len == 7
        assert tok.decode(ids[:prompt_len]) == "p44 p45 p46 p47 p48 p49 ASSISTANT_HEADER"
        assert tok.decode(ids[prompt_len:]) == "c1 c2 <eos>"

    def test_short_prompt_is_kept_whole(self) -> None:
        tok = _WordTokenizer()
        ids, prompt_len = tokenize_prompt_completion(tok, "p0 p1 ASSISTANT_HEADER", "c1<eos>", max_length=10)
        assert tok.decode(ids) == "p0 p1 ASSISTANT_HEADER c1 <eos>"
        assert prompt_len == 3

    def test_sft_labels_cover_only_the_completion(self) -> None:
        tok = _WordTokenizer()
        example = SFTExample(
            prompt=[{"role": "user", "content": " ".join(f"p{i}" for i in range(50))}],
            completion="c1 c2",
            user_id="u1",
        )
        batch = _tokenize_example(tok, example, max_length=8, device=torch.device("cpu"))
        ids = batch["input_ids"][0].tolist()
        assert tok.decode(ids[:5]).endswith("ASSISTANT_HEADER")
        assert batch["labels"][0].tolist() == [-100] * 5 + ids[5:]

    def test_dpo_log_probs_sum_over_the_whole_completion(self) -> None:
        tok = _WordTokenizer()
        vocab_size = 100

        def uniform_model(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> MagicMock:
            return MagicMock(logits=torch.zeros(1, input_ids.shape[1], vocab_size))

        prompt = " ".join(f"p{i}" for i in range(50)) + " ASSISTANT_HEADER"
        log_prob = _get_log_probs(uniform_model, tok, prompt, "c1 c2", 10, torch.device("cpu"))
        # Three completion tokens (c1, c2, eos), each with probability 1 / vocab_size.
        assert log_prob.item() == pytest.approx(-3 * np.log(vocab_size), rel=1e-5)

    @pytest.mark.skipif(not _QWEN_CACHED, reason=f"{_QWEN} tokenizer not in the local HF cache")
    def test_real_chat_template_keeps_assistant_header(self) -> None:
        from transformers import AutoTokenizer

        # Load from the snapshot directory so no Hub request is made.
        tok = AutoTokenizer.from_pretrained(str(Path(_QWEN_TOKENIZER_FILE).parent))
        assert tok.truncation_side == "right"
        messages = [
            {"role": "system", "content": "You are helpful. " * 200},
            {"role": "user", "content": "Write a blog post."},
        ]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids, prompt_len = tokenize_prompt_completion(tok, prompt, "Here is the post.", max_length=64)

        assert len(ids) == 64
        assert tok.decode(ids[:prompt_len]).endswith(
            "Write a blog post.<|im_end|>\n<|im_start|>assistant\n"
        )
        assert tok.decode(ids[prompt_len:]) == "Here is the post." + tok.eos_token
