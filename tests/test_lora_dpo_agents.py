#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for LoRA and DPO agents with dual-backend architecture.

Replaces the LoRA/DPO test sections in test_baselines.py which used the
old single-backend (hf_backend only) interface.
"""
import pytest
from unittest.mock import MagicMock, patch

from persona_align.agents import (
    LoRAPersonalizationAgent,
    DPOPersonalizationAgent,
    SFTThenDPOPersonalizationAgent,
)
from persona_align.training.dpo_trainer import DPOTrainerConfig
from persona_align.training.lora_trainer import LoRATrainerConfig


@pytest.fixture
def stub_lora_training():
    """Replace the SFT trainer so buffer logic is tested without a real model."""
    with patch(
        "persona_align.agents.lora_personalization_agent.run_lora_training",
        return_value="adapters/stub",
    ) as stub:
        yield stub


def _make_mock_hf_backend():
    mock = MagicMock(spec=["send_message", "send_batch", "load_lora",
                           "unload_lora", "has_lora", "model", "tokenizer"])
    mock.send_message.return_value = {"content": "mock response"}
    mock.send_batch.return_value = [{"content": "mock response"}]
    mock.has_lora = False
    return mock


def _make_mock_llm_backend():
    mock = MagicMock(spec=["send_message", "send_batch"])
    mock.send_message.return_value = {"content": "mock response"}
    mock.send_batch.return_value = [{"content": "mock response"}]
    return mock


def _make_lora_agent(**overrides):
    defaults = dict(
        name="lora",
        llm_backend=overrides.pop("llm_backend", _make_mock_llm_backend()),
        hf_backend=overrides.pop("hf_backend", _make_mock_hf_backend()),
        online_update_interval=100,
        min_score_for_training=5.0,
    )
    defaults.update(overrides)
    return LoRAPersonalizationAgent(**defaults)


def _make_dpo_agent(**overrides):
    defaults = dict(
        name="dpo",
        llm_backend=overrides.pop("llm_backend", _make_mock_llm_backend()),
        hf_backend=overrides.pop("hf_backend", _make_mock_hf_backend()),
        online_update_interval=100,
    )
    defaults.update(overrides)
    return DPOPersonalizationAgent(**defaults)


def _update_metadata(agent_output, task="task", system_prompt="sys prompt", turns=()):
    """Build update() metadata shaped like the runners produce it."""
    history = [{"role": "user", "content": task}]
    history.extend(turns)
    return {
        "agent_output": agent_output,
        "conversation_history": history,
        "system_prompt": system_prompt,
    }


class TestLoRADualBackend:
    """Test that LoRA agent uses separate backends for inference vs training."""

    def test_backend_is_llm_not_hf(self):
        llm = _make_mock_llm_backend()
        hf = _make_mock_hf_backend()
        agent = _make_lora_agent(llm_backend=llm, hf_backend=hf)
        assert agent.backend is llm
        assert agent.training_backend is hf

    def test_act_uses_llm_backend(self):
        llm = _make_mock_llm_backend()
        agent = _make_lora_agent(llm_backend=llm)
        agent.act([{"role": "user", "content": "hello"}])
        llm.send_message.assert_called_once()

    def test_get_lora_request_none_without_adapter(self):
        agent = _make_lora_agent()
        agent.set_active_user("u1")
        assert agent.get_lora_request() is None

    def test_get_lora_request_returns_request_with_adapter(self, tmp_path):
        agent = _make_lora_agent()
        agent.set_active_user("u1")
        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        agent._user_adapter_paths["u1"] = str(adapter_dir)
        req = agent.get_lora_request()
        if req is not None:  # vLLM may not be installed
            # The name carries the agent and a version suffix: the version makes
            # vLLM reload a retrained adapter, and the agent name keeps
            # sequentially-run agents from sharing a cached adapter.
            assert req.lora_name == "lora_u1_v0"
            assert req.lora_path == str(adapter_dir)

    def test_adapter_state_is_namespaced_per_agent(self, tmp_path):
        """Agents run sequentially against one adapter root; they must not collide."""
        sft = _make_lora_agent(name="LoRAPersonalizationAgent")
        dpo = _make_dpo_agent(name="DPOPersonalizationAgent")

        assert sft.trainer_config.output_dir != dpo.dpo_config.output_dir

        requests = []
        for agent in (sft, dpo):
            agent.set_active_user("u1")
            agent._user_adapter_paths["u1"] = str(tmp_path)
            agent._user_adapter_versions["u1"] = 1
            req = agent.get_lora_request()
            if req is None:  # vLLM not installed
                return
            requests.append((req.lora_int_id, req.lora_name))

        assert requests[0] != requests[1]


    def test_explicit_configs_are_namespaced_per_agent(self, tmp_path):
        root = str(tmp_path)
        dpo = _make_dpo_agent(
            name="DPOPersonalizationAgent",
            trainer_config=LoRATrainerConfig(output_dir=root),
            dpo_config=DPOTrainerConfig(output_dir=root),
        )
        staged = _make_staged_agent(
            trainer_config=LoRATrainerConfig(output_dir=root),
            dpo_config=DPOTrainerConfig(output_dir=root),
        )
        assert dpo.trainer_config.output_dir == str(tmp_path / "DPOPersonalizationAgent")
        assert dpo.dpo_config.output_dir == str(tmp_path / "DPOPersonalizationAgent")
        assert staged.dpo_config.output_dir == str(tmp_path / "SFTThenDPOPersonalizationAgent")
        assert staged.sft_stage_config.output_dir == str(
            tmp_path / "SFTThenDPOPersonalizationAgent" / "sft_stage"
        )


class TestAdapterIntIds:
    """vLLM caches adapters by lora_int_id, so ids must be unique per adapter."""

    @staticmethod
    def _request(agent, user, version, path):
        agent.set_active_user(user)
        agent._user_adapter_paths[user] = str(path)
        agent._user_adapter_versions[user] = version
        req = agent.get_lora_request()
        if req is None:
            pytest.skip("vLLM not installed")
        return req

    def test_ids_are_distinct_across_agents_users_and_versions(self, tmp_path):
        lora = _make_lora_agent(name="LoRAPersonalizationAgent")
        dpo = _make_dpo_agent(name="DPOPersonalizationAgent")
        ids = [
            self._request(agent, user, version, tmp_path).lora_int_id
            for agent in (lora, dpo)
            for user in (f"u{i}" for i in range(100))
            for version in (1, 2)
        ]
        assert all(i >= 1 for i in ids)
        assert len(set(ids)) == len(ids)

    def test_id_is_stable_for_the_same_adapter(self, tmp_path):
        agent = _make_lora_agent()
        first = self._request(agent, "u1", 1, tmp_path)
        again = self._request(agent, "u1", 1, tmp_path)
        assert first.lora_int_id == again.lora_int_id
        assert first.lora_name == again.lora_name == "lora_u1_v1"

    def test_recreated_agent_never_reuses_an_id(self, tmp_path):
        first = self._request(_make_lora_agent(), "u1", 1, tmp_path)
        second = self._request(_make_lora_agent(), "u1", 1, tmp_path)
        assert first.lora_int_id != second.lora_int_id

    def test_retraining_gives_a_new_id(self, tmp_path, stub_lora_training):
        stub_lora_training.return_value = str(tmp_path)
        agent = _make_lora_agent(online_update_interval=1)
        agent.set_active_user("u1")
        agent.update("fb", reward=8.0, metadata=_update_metadata("out1", task="t1"))
        first = agent.get_lora_request()
        agent.update("fb", reward=8.0, metadata=_update_metadata("out2", task="t2"))
        second = agent.get_lora_request()
        if first is None:
            pytest.skip("vLLM not installed")
        assert (first.lora_name, second.lora_name) == ("lora_u1_v1", "lora_u1_v2")
        assert first.lora_int_id != second.lora_int_id


class TestLoRABufferLogic:
    """Test buffer management with dual backend."""

    def test_buffers_examples(self):
        agent = _make_lora_agent()
        agent.set_active_user("u1")
        agent.update("fb", reward=8.0, metadata=_update_metadata("good output"))
        assert len(agent._user_buffers["u1"]) == 1
        ex = agent._user_buffers["u1"][0]
        assert ex.completion == "good output"
        assert ex.score == 8.0

    def test_training_prompt_matches_one_shot_eval_prompt(self):
        agent = _make_lora_agent()
        agent.set_active_user("u1")
        agent.update("fb", reward=8.0, metadata=_update_metadata(
            "good output",
            task="write a blog post",
            system_prompt="task system prompt",
            turns=[
                {"role": "assistant", "content": "first attempt"},
                {"role": "user", "content": "too verbose"},
            ],
        ))
        # System prompt is restored and the feedback turns are dropped, so the
        # training prompt has the same shape as the single-turn eval prompt.
        assert agent._user_buffers["u1"][0].prompt == [
            {"role": "system", "content": "task system prompt"},
            {"role": "user", "content": "write a blog post"},
        ]

    def test_training_prompt_requires_a_system_prompt(self):
        agent = _make_lora_agent()
        agent.set_active_user("u1")
        with pytest.raises(ValueError, match="system prompt"):
            agent.update("fb", reward=8.0, metadata={
                "agent_output": "out",
                "conversation_history": [{"role": "user", "content": "task"}],
            })

    def test_training_prompt_falls_back_to_history_system_message(self):
        agent = _make_lora_agent()
        agent.set_active_user("u1")
        agent.update("fb", reward=8.0, metadata={
            "agent_output": "out",
            "conversation_history": [
                {"role": "system", "content": "inline sys"},
                {"role": "user", "content": "task"},
            ],
        })
        assert agent._user_buffers["u1"][0].prompt[0]["content"] == "inline sys"

    def test_skips_update_without_agent_output(self):
        agent = _make_lora_agent()
        agent.set_active_user("u1")
        agent.update("fb", reward=8.0, metadata={"agent_output": ""})
        assert len(agent._user_buffers.get("u1", [])) == 0

    def test_per_user_buffer_isolation(self):
        agent = _make_lora_agent()
        agent.set_active_user("u1")
        agent.update("fb", reward=8.0, metadata=_update_metadata("out1"))
        agent.set_active_user("u2")
        assert len(agent._user_buffers.get("u2", [])) == 0

    def test_examples_accumulate_across_training_runs(self, stub_lora_training):
        agent = _make_lora_agent(online_update_interval=2)
        agent.set_active_user("u1")
        for i in range(4):
            agent.update("fb", reward=8.0, metadata=_update_metadata(
                f"out{i}", task=f"task{i}",
            ))
        # Training fired twice, but no example was discarded: the second run
        # re-fits the adapter on everything the user has produced.
        assert len(agent._user_buffers["u1"]) == 4
        assert agent._user_untrained_counts["u1"] == 0
        assert stub_lora_training.call_count == 2
        assert len(stub_lora_training.call_args_list[0].kwargs["examples"]) == 2
        assert len(stub_lora_training.call_args_list[1].kwargs["examples"]) == 4

    def test_flush_skips_users_without_new_examples(self, stub_lora_training):
        agent = _make_lora_agent(online_update_interval=1)
        agent.set_active_user("u1")
        agent.update("fb", reward=8.0, metadata=_update_metadata("out"))
        assert stub_lora_training.call_count == 1

        # Nothing new arrived, so flushing must not re-run identical training.
        agent.flush_training_buffers()
        assert stub_lora_training.call_count == 1

    def test_examples_below_min_score_are_excluded(self, stub_lora_training):
        agent = _make_lora_agent(online_update_interval=1)
        agent.set_active_user("u1")
        agent.update("fb", reward=4.9, metadata=_update_metadata("weak output"))
        # Buffered for the record, but too weak to train on.
        assert len(agent._user_buffers["u1"]) == 1
        assert stub_lora_training.call_count == 0


class TestDPODualBackend:
    """Test DPO agent with dual backends."""

    def test_inherits_dual_backend(self):
        llm = _make_mock_llm_backend()
        hf = _make_mock_hf_backend()
        agent = _make_dpo_agent(llm_backend=llm, hf_backend=hf)
        assert agent.backend is llm
        assert agent.training_backend is hf

    def test_buffers_scored_completions(self):
        agent = _make_dpo_agent()
        agent.set_active_user("u1")
        agent.update("fb", reward=3.0, metadata=_update_metadata("bad"))
        agent.update("fb", reward=8.0, metadata=_update_metadata("good"))
        assert len(agent._user_scored_buffer["u1"]) == 2

    def test_skips_when_no_reward(self):
        agent = _make_dpo_agent()
        agent.set_active_user("u1")
        agent.update("fb", reward=None, metadata={"agent_output": "out"})
        assert len(agent._user_scored_buffer.get("u1", [])) == 0

    def test_pair_extraction_chooses_higher_score(self):
        agent = _make_dpo_agent()
        agent.set_active_user("u1")
        # Two attempts at the same task: the later one scored higher.
        agent.update("fb", reward=3.0, metadata=_update_metadata("bad output"))
        agent.update("fb", reward=8.0, metadata=_update_metadata(
            "good output",
            turns=[
                {"role": "assistant", "content": "bad output"},
                {"role": "user", "content": "feedback"},
            ],
        ))
        pairs = agent._extract_pairs_from_buffer("u1")
        assert len(pairs) == 1
        assert pairs[0].chosen == "good output"
        assert pairs[0].rejected == "bad output"
        assert pairs[0].prompt == [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "task"},
        ]

    def test_pairs_never_cross_task_boundaries(self):
        agent = _make_dpo_agent()
        agent.set_active_user("u1")
        # One attempt per task across two rounds: no pair is possible, because
        # pairing them would compare answers to different prompts.
        agent.update("fb", reward=3.0, metadata=_update_metadata(
            "round 1 output", task="task A", system_prompt="sys A",
        ))
        agent.update("fb", reward=8.0, metadata=_update_metadata(
            "round 2 output", task="task B", system_prompt="sys B",
        ))
        assert agent._extract_pairs_from_buffer("u1") == []

    def test_pairs_accumulate_across_tasks(self):
        agent = _make_dpo_agent()
        agent.set_active_user("u1")
        for task in ("task A", "task B"):
            agent.update("fb", reward=3.0, metadata=_update_metadata(
                f"{task} bad", task=task, system_prompt=f"sys {task}",
            ))
            agent.update("fb", reward=8.0, metadata=_update_metadata(
                f"{task} good", task=task, system_prompt=f"sys {task}",
            ))
        pairs = agent._extract_pairs_from_buffer("u1")
        assert len(pairs) == 2
        assert {p.chosen for p in pairs} == {"task A good", "task B good"}

    def test_default_gap_rejects_sub_point_score_differences(self):
        """The judge aggregate is quantized, so tiny gaps are rounding noise."""
        agent = _make_dpo_agent()
        agent.set_active_user("u1")
        agent.update("fb", reward=6.0, metadata=_update_metadata("draft a"))
        agent.update("fb", reward=6.4, metadata=_update_metadata("draft b"))
        assert agent._extract_pairs_from_buffer("u1") == []

        # A full point apart is a real quality difference; the default pairs best against worst.
        agent.update("fb", reward=7.5, metadata=_update_metadata("draft c"))
        pairs = agent._extract_pairs_from_buffer("u1")
        assert len(pairs) == 1
        assert pairs[0].chosen == "draft c"
        assert pairs[0].rejected == "draft a"


def _make_staged_agent(**overrides):
    defaults = dict(
        llm_backend=overrides.pop("llm_backend", _make_mock_llm_backend()),
        hf_backend=overrides.pop("hf_backend", _make_mock_hf_backend()),
        online_update_interval=100,
    )
    defaults.update(overrides)
    return SFTThenDPOPersonalizationAgent(**defaults)


@pytest.fixture
def stub_staged_training():
    """Stub both stages of the SFT->DPO trainer."""
    with patch(
        "persona_align.agents.sft_then_dpo_agent.run_lora_training",
        return_value="adapters/sft_stage/u1",
    ) as sft, patch(
        "persona_align.agents.sft_then_dpo_agent.run_dpo_training",
        return_value="adapters/u1",
    ) as dpo:
        yield sft, dpo


class TestSFTThenDPO:
    """Test the two-stage SFT warm start followed by DPO."""

    def test_sft_stage_writes_to_its_own_directory(self):
        agent = _make_staged_agent()
        assert agent.sft_stage_config.output_dir != agent.dpo_config.output_dir
        assert agent.sft_stage_config.output_dir.endswith("sft_stage")

    def test_dpo_stage_warm_starts_from_the_sft_adapter(self, stub_staged_training):
        sft, dpo = stub_staged_training
        agent = _make_staged_agent()
        agent.set_active_user("u1")
        agent.update("fb", reward=2.0, metadata=_update_metadata("weak"))
        agent.update("fb", reward=9.0, metadata=_update_metadata("strong"))
        agent.flush_training_buffers()

        assert sft.call_count == 1
        assert dpo.call_count == 1
        # The preference stage continues from the adapter the SFT stage saved.
        assert dpo.call_args.kwargs["init_adapter_path"] == "adapters/sft_stage/u1"
        # Only completions at or above the score threshold seed the warm start.
        assert [e.completion for e in sft.call_args.kwargs["examples"]] == ["strong"]
        assert agent._user_adapter_paths["u1"] == "adapters/u1"

    def test_falls_back_to_base_when_no_completion_is_good_enough(self, stub_staged_training):
        sft, dpo = stub_staged_training
        agent = _make_staged_agent()
        agent.set_active_user("u1")
        # Both below min_score_for_training, but far enough apart to pair.
        agent.update("fb", reward=1.0, metadata=_update_metadata("bad"))
        agent.update("fb", reward=4.0, metadata=_update_metadata("less bad"))
        agent.flush_training_buffers()

        assert sft.call_count == 0
        assert dpo.call_args.kwargs["init_adapter_path"] is None

    def test_no_training_without_pairs(self, stub_staged_training):
        sft, dpo = stub_staged_training
        agent = _make_staged_agent()
        agent.set_active_user("u1")
        agent.update("fb", reward=9.0, metadata=_update_metadata("only attempt"))
        agent.flush_training_buffers()

        assert sft.call_count == 0
        assert dpo.call_count == 0
