#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for pipeline/merge_orders.py: canonical keys, tie-on-disagreement, duplicate refusal.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from pipeline import merge_orders


@dataclass
class TwoOrders:
    canonical: Path
    reversed: Path


def _verdict(method_a: str, method_b: str, verdict: str, persona: str = "P1",
             eval_idx: str = "eval_000", seed: str = "seed_1") -> dict[str, str]:
    return {"task": "blog", "seed": seed, "eval_idx": eval_idx, "persona_name": persona,
            "method_a": method_a, "method_b": method_b, "verdict": verdict}


@pytest.fixture
def two_orders(tmp_path: Path) -> TwoOrders:
    """P1 judged consistently in both orders; P2 position-biased (always picks the first text)."""
    orders = TwoOrders(canonical=tmp_path / "a.json", reversed=tmp_path / "b.json")
    orders.canonical.write_text(json.dumps([_verdict("Aagent", "Bagent", "A"),
                                            _verdict("Aagent", "Bagent", "A", persona="P2")]))
    orders.reversed.write_text(json.dumps([_verdict("Bagent", "Aagent", "B"),
                                           _verdict("Bagent", "Aagent", "A", persona="P2")]))
    return orders


def _merge(out: Path, *inputs: Path, extra: tuple[str, ...] = ()) -> int:
    return merge_orders.main(["--inputs", *map(str, inputs), "--output", str(out), *extra])


def test_tie_mode_counts_disagreement_as_tie(tmp_path: Path, two_orders: TwoOrders) -> None:
    out = tmp_path / "m.json"
    assert _merge(out, two_orders.canonical, two_orders.reversed) == 0
    merged = json.loads(out.read_text())

    assert merged["blog"] == {"Aagent_vs_Bagent": {"A": 1, "B": 0, "TIE": 1}}
    assert merged["n_comparisons"] == 2
    assert merged["n_tied_by_disagreement"] == 1
    assert merged["position_bias"]["agreement_rate"] == 0.5


def test_different_eval_prompts_are_separate_comparisons(tmp_path: Path, two_orders: TwoOrders) -> None:
    other = tmp_path / "c.json"
    other.write_text(json.dumps([_verdict("Bagent", "Aagent", "B", eval_idx="eval_001")]))
    out = tmp_path / "e.json"
    assert _merge(out, two_orders.canonical, other) == 0
    merged = json.loads(out.read_text())
    assert merged["n_comparisons"] == 3
    assert merged["n_single_order"] == 3
    assert merged["n_tied_by_disagreement"] == 0


def test_refuses_same_orientation_duplicates(tmp_path: Path, two_orders: TwoOrders) -> None:
    out = tmp_path / "x.json"
    assert _merge(out, two_orders.canonical, two_orders.canonical) == 1
    assert not out.exists()


def test_single_order_comparisons_count_with_a_warning(
    tmp_path: Path, two_orders: TwoOrders, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "s.json"
    assert _merge(out, two_orders.canonical) == 0
    assert "WARNING: 2 of 2 comparisons were judged in only one order" in capsys.readouterr().out
    merged = json.loads(out.read_text())
    assert merged["n_single_order"] == 2
    assert merged["blog"] == {"Aagent_vs_Bagent": {"A": 2, "B": 0, "TIE": 0}}


def test_two_seeds_in_both_orders_merge_without_false_duplicates(tmp_path: Path) -> None:
    # seed_1: consistent judge (Aagent wins both ways); seed_2: always picks the first text.
    canonical, reversed_ = tmp_path / "a.json", tmp_path / "b.json"
    canonical.write_text(json.dumps([_verdict("Aagent", "Bagent", "A", seed="seed_1"),
                                     _verdict("Aagent", "Bagent", "A", seed="seed_2")]))
    reversed_.write_text(json.dumps([_verdict("Bagent", "Aagent", "B", seed="seed_1"),
                                     _verdict("Bagent", "Aagent", "A", seed="seed_2")]))
    out = tmp_path / "m.json"

    assert _merge(out, canonical, reversed_) == 0

    merged = json.loads(out.read_text())
    assert merged["blog"] == {"Aagent_vs_Bagent": {"A": 1, "B": 0, "TIE": 1}}
    assert (merged["n_comparisons"], merged["n_single_order"],
            merged["n_tied_by_disagreement"]) == (2, 0, 1)
    assert merged["position_bias"]["n_comparisons_judged_both_ways"] == 2
    assert merged["position_bias"]["agreement_rate"] == 0.5


def _pretty_with_braces() -> list[dict[str, str]]:
    """Verdicts whose string fields hold braces, which a brace-counting splitter mis-reads."""
    return [
        _verdict("Aagent", "Bagent", "A", persona="P1 {open"),
        _verdict("Aagent", "Bagent", "B", persona="P2 }} close"),
        _verdict("Aagent", "Bagent", "TIE", persona='P3 "{\\"x\\": 1}"'),
    ]


@pytest.mark.parametrize("chunk_chars", [1, 7, 4096])
def test_streamed_load_reads_braces_inside_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunk_chars: int
) -> None:
    path = tmp_path / "big_per_persona.json"
    records = _pretty_with_braces()
    path.write_text(json.dumps(records, indent=2))
    monkeypatch.setattr(merge_orders, "STREAM_ABOVE_BYTES", 16)
    monkeypatch.setattr(merge_orders, "STREAM_CHUNK_CHARS", chunk_chars)
    assert merge_orders.load(path) == records


@pytest.mark.parametrize("text", [
    '[{"task": "blog"}, {"task": ',     # truncated
    '[{"task": "blog"} {"task": "x"}]',  # missing comma
    '[{"task": "blog"}] trailing',
    '{"task": "blog"}',                  # not a list
])
def test_streamed_load_raises_on_malformed_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    path = tmp_path / "bad_per_persona.json"
    path.write_text(text)
    monkeypatch.setattr(merge_orders, "STREAM_ABOVE_BYTES", 1)
    monkeypatch.setattr(merge_orders, "STREAM_CHUNK_CHARS", 5)
    with pytest.raises(ValueError):
        merge_orders.load(path)
