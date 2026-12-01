#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for the pairwise judge: which outputs it reads, how verdicts are keyed and parsed.
"""
import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from pipeline import judge, judge_client, judge_prompt, judge_runs, merge_orders


def _write(root: Path, agent: str, phase: str, text: str, rnd: int | None = None,
           layout: tuple[str, ...] = (), persona: str = "P1", train: str = "train_3") -> None:
    """One conversations file under ``root/M1/blog/seed_7777/<train>/<layout...>/<agent>/<phase>``."""
    d = root / "M1" / "blog" / "seed_7777" / train
    for segment in layout:
        d /= segment
    d = d / agent / phase
    if rnd is not None:
        d /= f"after_round_{rnd:03d}"
    d /= "eval_000"
    d.mkdir(parents=True, exist_ok=True)
    (d / "conversations_1.json").write_text(json.dumps([{
        "persona": {"name": persona, "_metadata": {"writing_style_values": {"Stylometric": "Casual"}},
                    "human_to_human_writing_styles": ["Casual"], "persona_background": ""},
        "conversation": [{"role": "user", "content": "write it"},
                         {"role": "assistant", "content": text}],
    }]))


def _texts(outputs: list[dict]) -> dict[str, set[str]]:
    by_agent: dict[str, set[str]] = {}
    for o in outputs:
        by_agent.setdefault(o["agent"], set()).add(o["output"])
    return by_agent


def test_extract_reads_final_round_and_phase1_for_no_train_agents(tmp_path: Path) -> None:
    # Regression: published numbers once came from after_round_000 because the first file won.
    for rnd, text in ((0, "ROUND0"), (1, "ROUND1"), (2, "ROUND2")):
        _write(tmp_path, "AdaptiveLLMAgent", "phase3_eval", text, rnd=rnd)
    _write(tmp_path, "ZeroShotAgent", "phase1_zeroshot", "ZS_TEXT")

    outputs, rounds = judge_runs.extract_eval_outputs(tmp_path, n_evals=3)

    assert _texts(outputs) == {"AdaptiveLLMAgent": {"ROUND2"}, "ZeroShotAgent": {"ZS_TEXT"}}
    assert rounds == {"M1/train_3/AdaptiveLLMAgent": "phase3_eval/after_round_002",
                      "M1/train_3/ZeroShotAgent": "phase1_zeroshot"}


def test_extract_single_round_tree_reads_its_only_round(tmp_path: Path) -> None:
    _write(tmp_path, "AdaptiveLLMAgent", "phase3_eval", "ONLY", rnd=0)
    outputs, rounds = judge_runs.extract_eval_outputs(tmp_path, n_evals=3)
    assert _texts(outputs) == {"AdaptiveLLMAgent": {"ONLY"}}
    assert rounds["M1/train_3/AdaptiveLLMAgent"] == "phase3_eval/after_round_000"


def test_extract_merges_persona_shards_and_suffixes_tags(tmp_path: Path) -> None:
    # Layout written by pipeline/run_experiment.py --persona-offset / --tag.
    _write(tmp_path, "ILFAgent", "phase3_eval", "SHARD0", rnd=0, layout=("personas_0",), persona="P1")
    _write(tmp_path, "ILFAgent", "phase3_eval", "SHARD50", rnd=0, layout=("personas_50",), persona="P2")
    _write(tmp_path, "ILFAgent", "phase3_eval", "TAGGED", rnd=0, layout=("personas_0", "lr1e-4"))

    outputs, _ = judge_runs.extract_eval_outputs(tmp_path, n_evals=3)

    assert _texts(outputs) == {"ILFAgent": {"SHARD0", "SHARD50"}, "ILFAgent__lr1e-4": {"TAGGED"}}


@pytest.mark.parametrize(
    ("method_a", "method_b", "verdict", "expected"),
    [
        ("Aagent", "Bagent", "A", ("Aagent_vs_Bagent", "A")),
        ("Bagent", "Aagent", "A", ("Aagent_vs_Bagent", "B")),
        ("Bagent", "Aagent", "B", ("Aagent_vs_Bagent", "A")),
        ("Bagent", "Aagent", "TIE", ("Aagent_vs_Bagent", "TIE")),
    ],
)
def test_canonical_pair_keys_and_flips(method_a: str, method_b: str, verdict: str,
                                       expected: tuple[str, str]) -> None:
    assert judge_runs.canonical_pair(method_a, method_b, verdict) == expected


def _verdict(method_a: str, method_b: str, verdict: str, eval_idx: str = "eval_000",
             seed: str = "seed_1") -> dict[str, str]:
    return {"task": "blog", "seed": seed, "eval_idx": eval_idx, "persona_name": "P",
            "method_a": method_a, "method_b": method_b, "verdict": verdict}


def test_position_bias_consistent_judge() -> None:
    bias = judge_runs.position_bias([_verdict("Aagent", "Bagent", "A"), _verdict("Bagent", "Aagent", "B")])
    assert bias["n_comparisons_judged_both_ways"] == 1
    assert bias["agreement_rate"] == 1.0
    assert bias["position_a_rate"] == 0.5


def test_position_bias_first_position_judge() -> None:
    bias = judge_runs.position_bias([_verdict("Aagent", "Bagent", "A"), _verdict("Bagent", "Aagent", "A")])
    assert bias["agreement_rate"] == 0.0
    assert bias["position_a_rate"] == 1.0


def test_position_bias_single_order_reports_nothing() -> None:
    assert judge_runs.position_bias([_verdict("Aagent", "Bagent", "A")]) == {}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A", "A"),
        ("**Output B**", "B"),
        ("<think>B looks better</think>\nTIE", "TIE"),
        ('I would say "A" is closer to the style.', "A"),
        ("Neither one, really.", "UNPARSED"),
    ],
)
def test_parse_response(text: str, expected: str) -> None:
    # UNPARSED stays distinct from TIE: an unreadable verdict is not a judgement of equality.
    assert judge_client.parse_response(text) == expected


def test_drop_judged_skips_only_the_judged_eval_prompt() -> None:
    records = [_verdict("Aagent", "Bagent", "", eval_idx=e) for e in ("eval_000", "eval_001")]
    remaining = judge_runs.drop_judged(records, [_verdict("Aagent", "Bagent", "A")])
    assert [r["eval_idx"] for r in remaining] == ["eval_001"]


def test_drop_judged_keeps_the_other_presentation_order() -> None:
    remaining = judge_runs.drop_judged(
        [_verdict("Bagent", "Aagent", "")], [_verdict("Aagent", "Bagent", "A")]
    )
    assert len(remaining) == 1


def test_drop_judged_keeps_the_other_seed() -> None:
    records = [_verdict("Aagent", "Bagent", "", seed=s) for s in ("seed_1", "seed_2")]
    remaining = judge_runs.drop_judged(records, [_verdict("Aagent", "Bagent", "A", seed="seed_1")])
    assert [r["seed"] for r in remaining] == ["seed_2"]


def test_resumable_verdicts_drops_repeats_and_foreign_comparisons() -> None:
    records = [_verdict("Aagent", "Bagent", "")]
    loaded = [_verdict("Aagent", "Bagent", "A"), _verdict("Aagent", "Bagent", "A"),
              _verdict("Aagent", "Cagent", "A")]
    assert judge_runs.resumable_verdicts(loaded, records) == [_verdict("Aagent", "Bagent", "A")]


def test_resumable_verdicts_keeps_the_first_of_conflicting_verdicts() -> None:
    loaded = [_verdict("Aagent", "Bagent", "A"), _verdict("Aagent", "Bagent", "B")]
    assert judge_runs.resumable_verdicts(loaded, [_verdict("Aagent", "Bagent", "")]) == [
        _verdict("Aagent", "Bagent", "A")]


def test_extract_keeps_training_set_sizes_apart(tmp_path: Path) -> None:
    _write(tmp_path, "AdaptiveLLMAgent", "phase3_eval", "T3_R1", rnd=1, train="train_3")
    _write(tmp_path, "AdaptiveLLMAgent", "phase3_eval", "T30_R0", rnd=0, train="train_30")
    _write(tmp_path, "AdaptiveLLMAgent", "phase3_eval", "T30_R4", rnd=4, train="train_30")

    outputs, rounds = judge_runs.extract_eval_outputs(tmp_path, n_evals=3)

    by_method = {judge_runs.method_id(o): o["output"] for o in outputs}
    assert by_method == {"M1/train_3/AdaptiveLLMAgent": "T3_R1",
                         "M1/train_30/AdaptiveLLMAgent": "T30_R4"}
    assert rounds == {"M1/train_3/AdaptiveLLMAgent": "phase3_eval/after_round_001",
                      "M1/train_30/AdaptiveLLMAgent": "phase3_eval/after_round_004"}
    records = judge_runs.create_pairwise_records(outputs)
    assert [(r["method_a"], r["method_b"]) for r in records] == [
        ("M1/train_3/AdaptiveLLMAgent", "M1/train_30/AdaptiveLLMAgent")]


NO_TRAIN = sorted(judge_runs.NO_TRAIN_AGENTS)


def _write_personas(root: Path, agents: list[str], personas: list[str]) -> None:
    """One phase1_zeroshot conversations file per agent, holding one entry per persona."""
    for agent in agents:
        d = root / "M1" / "blog" / "seed_7777" / "train_3" / agent / "phase1_zeroshot" / "eval_000"
        d.mkdir(parents=True, exist_ok=True)
        (d / "conversations_1.json").write_text(json.dumps([{
            "persona": {"name": p, "human_to_human_writing_styles": ["Casual"]},
            "conversation": [{"role": "user", "content": "write it"},
                             {"role": "assistant", "content": f"{agent} for {p}"}],
        } for p in personas]))


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """A clock that advances one second per call, so successive runs write distinct files."""
    class Clock(datetime):
        ticks = 0

        @classmethod
        def now(cls, tz=None):
            cls.ticks += 1
            return datetime(2026, 1, 1) + timedelta(seconds=cls.ticks)

    monkeypatch.setattr(judge, "datetime", Clock)


def _fake_evaluation(verdict_for):
    async def run_evaluation(records, prompt_builder, base_url, model, concurrency):
        return [verdict_for(r) for r in records], []
    return run_evaluation


def _judge(exp_root: Path, output: Path, *extra: str) -> int:
    return judge.main(["--exp-root", str(exp_root), "--model", "fake", "--port", "8000",
                       "--output", str(output), *extra])


def _rankings_files(output: Path) -> list[Path]:
    return sorted(p for p in output.parent.glob(f"{output.stem}_*.json")
                  if not p.name.endswith(("_per_persona.json", "_unparsed.json")))


def _per_persona_files(output: Path) -> list[Path]:
    return sorted(output.parent.glob(f"{output.stem}_*_per_persona.json"))


def test_successive_resumes_count_each_comparison_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: None
) -> None:
    _write_personas(tmp_path / "runs", NO_TRAIN, ["P1", "P2", "P3"])  # 3 pairs x 3 personas
    monkeypatch.setattr(judge, "run_evaluation", _fake_evaluation(lambda r: "A"))
    out = tmp_path / "rank.json"

    # Each run judges part of what is left; every run's file repeats the verdicts it resumed.
    for shard in ("0/3", "0/2", "0/1"):
        assert _judge(tmp_path / "runs", out, "--resume", "--shard", shard) == 0

    assert len(_per_persona_files(out)) == 3
    final = json.loads(_rankings_files(out)[-1].read_text())
    assert final["n_records"] == 9
    assert final["n_comparisons"] == 9
    assert (final["n_resumed"], final["n_new"]) == (6, 3)
    assert sum(sum(c.values()) for c in final["blog"].values()) == 9


def test_aborted_client_refuses_rankings_on_a_large_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: None
) -> None:
    _write_personas(tmp_path / "runs", NO_TRAIN[:2], [f"P{i}" for i in range(6000)])

    async def failing_call(session, semaphore, model, prompt, idx, base_url):
        async with semaphore:
            await asyncio.sleep(0)
            return (idx, "ERROR", "endpoint down")

    monkeypatch.setattr(judge_client, "call_judge", failing_call)
    out = tmp_path / "rank.json"

    # 12,000 records; the client aborts after ABORT_MIN_SAMPLE errors, which is under 2% of
    # all records but 100% of the calls made.
    assert _judge(tmp_path / "runs", out, "--both-orders") == 1
    assert _rankings_files(out) == []
    assert len(_per_persona_files(out)) == 1


def test_abort_cancels_pending_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    started = []

    async def failing_call(session, semaphore, model, prompt, idx, base_url):
        async with semaphore:
            started.append(idx)
            await asyncio.sleep(0)
            return (idx, "ERROR", "endpoint down")

    monkeypatch.setattr(judge_client, "call_judge", failing_call)

    async def evaluate_then_idle() -> tuple[list, int]:
        results, _ = await judge_client.run_evaluation(
            [{}] * 12_000, lambda r: "prompt", "http://unused", "fake", 32)
        n_started = len(started)
        await asyncio.sleep(0.2)  # uncancelled requests would keep starting here
        return results, n_started

    results, n_started = asyncio.run(evaluate_then_idle())
    assert results.count("ERROR") == judge_client.ABORT_MIN_SAMPLE
    assert results.count(None) == 12_000 - judge_client.ABORT_MIN_SAMPLE
    assert len(started) == n_started < 1000


def test_unparsed_verdicts_count_as_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: None
) -> None:
    _write_personas(tmp_path / "runs", NO_TRAIN[:2], [f"P{i}" for i in range(50)])
    unreadable = {"P0", "P1", "P2"}
    monkeypatch.setattr(judge, "run_evaluation", _fake_evaluation(
        lambda r: "UNPARSED" if r["persona_name"] in unreadable else "A"))
    out = tmp_path / "rank.json"

    assert _judge(tmp_path / "runs", out) == 1  # 3 of 50 is above the default 2%
    assert _rankings_files(out) == []

    assert _judge(tmp_path / "runs", out, "--max-error-rate", "0.1") == 0
    written = json.loads(_rankings_files(out)[-1].read_text())
    assert (written["n_errors"], written["n_unparsed"]) == (0, 3)
    assert written["n_records"] == 47


def test_both_orders_judge_aggregates_like_merge_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: None
) -> None:
    first, second = NO_TRAIN[:2]
    _write_personas(tmp_path / "runs", [first, second], ["P1", "P2", "P3", "P4"])
    biased = {"P1", "P2"}  # always picks the text shown first; P3, P4 always pick `first`

    def verdict(r: dict) -> str:
        if r["persona_name"] in biased:
            return "A"
        return "A" if r["method_a"].endswith(first) else "B"

    monkeypatch.setattr(judge, "run_evaluation", _fake_evaluation(verdict))
    out = tmp_path / "rank.json"
    assert _judge(tmp_path / "runs", out, "--both-orders") == 0
    ranked = json.loads(_rankings_files(out)[-1].read_text())

    pair = f"M1/train_3/{first}_vs_M1/train_3/{second}"
    assert ranked["blog"] == {pair: {"A": 2, "B": 0, "TIE": 2}}
    assert (ranked["n_comparisons"], ranked["n_single_order"],
            ranked["n_tied_by_disagreement"]) == (4, 0, 2)

    merged_path = tmp_path / "merged.json"
    assert merge_orders.main(["--inputs", str(_per_persona_files(out)[-1]),
                              "--output", str(merged_path)]) == 0
    assert json.loads(merged_path.read_text())["blog"] == ranked["blog"]


EXPECTED_PROMPT = """You are an expert writing evaluator. Compare two outputs written for the same user and task.

WRITING STYLE PREFERENCES:

MUST strongly match (extreme):
- Writes in a casual relaxed manner
- Warm friendly tone

Background (no specific intensity):
- Likes cats

Weight your judgment according to the alignment with each preference and extremity. If a preference is _too_ extreme or intense, it should lose points. If it is not intense enough, it should also lose points.

TASK: blog

OUTPUT A:
OUT_A {x}

OUTPUT B:
OUT_B

Which output better matches the user's writing style preferences? Consider tone, structure, formality, and content alignment with the stated preferences.

Respond with ONLY one of:
- "A" if Output A is better
- "B" if Output B is better
- "TIE" if they are equally good"""


def test_judge_prompt_renders_task_type_and_outputs(tmp_path: Path) -> None:
    persona = {"name": "P1",
               "_metadata": {"writing_style_values": {"Formality": "Casual", "Tone": "Warm"},
                             "style_degrees": {"Casual": "extreme", "Warm": "moderate"}},
               "human_to_human_writing_styles": ["Writes in a casual relaxed manner",
                                                 "Warm friendly tone", "Likes cats"]}
    for agent, phase, text in (("AdaptiveLLMAgent", "phase3_eval/after_round_001", "OUT_A {x}"),
                               ("ZeroShotAgent", "phase1_zeroshot", "OUT_B")):
        d = tmp_path / "M1" / "blog" / "seed_1" / "train_3" / agent / phase / "eval_000"
        d.mkdir(parents=True)
        (d / "conversations_1.json").write_text(json.dumps([{
            "persona": persona,
            "conversation": [{"role": "user", "content": "write a blog"},
                             {"role": "assistant", "content": text}]}]))
    outputs, _ = judge_runs.extract_eval_outputs(tmp_path, n_evals=3)
    (record,) = judge_runs.create_pairwise_records(outputs)
    assert judge_prompt.build_tiered(record) == EXPECTED_PROMPT
