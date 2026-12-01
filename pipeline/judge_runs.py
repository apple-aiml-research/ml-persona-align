#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Reading finished runs and turning them into pairwise comparisons and aggregates.
"""
import importlib.util
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from types import ModuleType

# The no-training agent set comes from the package's cli/config.py, loaded by file path so the
# judge runs without the package's GPU dependencies (persona_align/__init__ imports torch).
# cli/config.py imports only the standard library.
_PKG = Path(__file__).resolve().parents[1] / "persona_align"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NO_TRAIN_AGENTS = _load("cli_config", _PKG / "cli" / "config.py").NO_TRAIN_AGENTS

ROUND_RE = re.compile(r"after_round_(\d+)$")


def parse_run_path(parts: tuple[str, ...]) -> tuple[str, str, str, str, str] | None:
    """(task, seed, train, method, phase) for a conversations file, or None if not under a phase.

    Layout: ``<task>/seed_<s>/train_<n>/[personas_<o>/][<tag>/]<Agent>/<phase>/...``. The phase
    directory is found by name rather than position, so the optional segments written by
    ``pipeline/run_experiment.py --persona-offset/--tag`` do not shift it. Persona shards are
    merged into one method (they are disjoint personas of the same run); any other segment is a
    variant and becomes a ``__<tag>`` suffix, so two variants are never judged as one method.
    """
    phase_idx = next((i for i, p in enumerate(parts) if p.startswith("phase")), None)
    if phase_idx is None or phase_idx < 4:
        return None
    variant = [p for p in parts[3:phase_idx - 1] if not p.startswith("personas_")]
    method = parts[phase_idx - 1] + ("__" + "_".join(variant) if variant else "")
    return parts[0], parts[1], parts[2], method, parts[phase_idx]


def method_id(output: dict) -> str:
    """Name of the method that produced an output: ``<model>/<train_n>/<agent>``.

    The training-set size is part of it, so the same agent trained on 3 and on 30 tasks are two
    methods rather than one.
    """
    return f"{output['model']}/{output['train']}/{output['agent']}"


def _final_rounds(model_dir: Path) -> dict[tuple[str, str, str, str], int]:
    """Highest ``after_round_NNN`` present per (task, seed, train, agent) under one model.

    The eval directory holds one checkpoint per training round, and only the last one reflects
    a fully trained agent. Without this, paths walked in sorted order would select
    ``after_round_000``.

    Selecting the max explicitly rather than reverse-sorting means a layout change surfaces as
    a missing group instead of silently selecting a different round.
    """
    best: dict[tuple[str, str, str, str], int] = {}
    for convo_file in model_dir.rglob("conversations_*.json"):
        parts = convo_file.relative_to(model_dir).parts
        parsed = parse_run_path(parts)
        if parsed is None or parsed[4] != "phase3_eval":
            continue
        task, seed, train, method, _ = parsed
        for part in parts:
            match = ROUND_RE.match(part)
            if match:
                key = (task, seed, train, method)
                best[key] = max(best.get(key, -1), int(match.group(1)))
    return best


def position_bias(per_persona: list[dict]) -> dict:
    """Quantify judge position bias from verdicts collected in both orders.

    Needs each comparison judged twice with the sides swapped. For one comparison the judge is
    *consistent* if it names the same text the winner both times, and *position-biased* if it
    picks whichever text was shown first (or second) regardless of content. A judge with no
    position effect has position_a_rate near 0.500 and high agreement.

    Returns an empty dict when nothing was judged twice, so single-order runs report nothing
    rather than a misleading zero.
    """
    seen: dict[tuple, list[tuple[str, str]]] = {}
    for v in per_persona:
        _, verdict = canonical_methods(v["method_a"], v["method_b"], v["verdict"])
        seen.setdefault(comparison_key(v), []).append((orientation(v), verdict))

    both = {k: o for k, o in seen.items()
            if len({side for side, _ in o}) == 2}
    if not both:
        return {}
    agree = sum(1 for o in both.values() if len({verdict for _, verdict in o}) == 1)
    raw_a = sum(1 for v in per_persona if v["verdict"] == "A")
    n_raw = sum(1 for v in per_persona if v["verdict"] in ("A", "B"))
    return {
        "n_comparisons_judged_both_ways": len(both),
        "agreement_rate": round(agree / len(both), 4),
        "position_a_rate": round(raw_a / n_raw, 4) if n_raw else None,
        "note": "agreement_rate is the fraction naming the same winner in both orders; "
                "position_a_rate near 0.5 means no first-position preference",
    }


def canonical_methods(method_a: str, method_b: str,
                      verdict: str) -> tuple[tuple[str, str], str]:
    """Re-express a verdict against the pair sorted by method name.

    The same comparison then lands in the same cell regardless of which side the judge happened
    to see first, so --swap-order and normal runs merge into the same cells.
    """
    if method_a <= method_b:
        return (method_a, method_b), verdict
    flipped = {"A": "B", "B": "A"}.get(verdict, verdict)
    return (method_b, method_a), flipped


def pair_key(pair: tuple[str, str]) -> str:
    """The "<first>_vs_<second>" cell key of a canonical pair."""
    return "_vs_".join(pair)


def canonical_pair(method_a: str, method_b: str, verdict: str) -> tuple[str, str]:
    """Like canonical_methods, with the pair as its "<first>_vs_<second>" cell key."""
    pair, verdict = canonical_methods(method_a, method_b, verdict)
    return pair_key(pair), verdict


def orientation(v: dict) -> str:
    """Which side of the canonical pair the judge saw first."""
    return "canonical" if v["method_a"] <= v["method_b"] else "reversed"


def comparison_key(v: dict) -> tuple:
    """Identity of one comparison regardless of presentation order.

    Task, seed, eval prompt, persona, and the canonical method pair. Seed and eval_idx are part
    of it because each names different texts: without them, verdicts on different outputs
    would be counted as one comparison judged several times.
    """
    pair, _ = canonical_methods(v["method_a"], v["method_b"], v["verdict"])
    return (v["task"], v.get("seed"), v["eval_idx"], v["persona_name"], pair)


@dataclass
class Aggregate:
    rankings: dict[str, dict[tuple[str, str], dict[str, int]]]
    n_comparisons: int
    n_single_order: int
    n_tied_by_disagreement: int


def aggregate(verdicts: list[dict]) -> Aggregate:
    """Count one result per comparison into task -> canonical pair -> {A, B, TIE}.

    A comparison judged once counts its verdict. A comparison judged more than once (both
    presentation orders) counts a win only when every verdict names the same winner, and a TIE
    otherwise, so a position-biased judge cannot manufacture wins.
    """
    by_comparison: dict[tuple, list[str]] = defaultdict(list)
    orientations: dict[tuple, set[str]] = defaultdict(set)
    for v in verdicts:
        key = comparison_key(v)
        _, verdict = canonical_methods(v["method_a"], v["method_b"], v["verdict"])
        by_comparison[key].append(verdict)
        orientations[key].add(orientation(v))

    rankings: dict[str, dict] = defaultdict(lambda: defaultdict(
        lambda: {"A": 0, "B": 0, "TIE": 0}))
    n_tied_by_disagreement = 0
    for (task, _seed, _eval, _persona, pair), found in by_comparison.items():
        if len(set(found)) == 1:
            if found[0] in ("A", "B", "TIE"):
                rankings[task][pair][found[0]] += 1
        else:
            rankings[task][pair]["TIE"] += 1
            n_tied_by_disagreement += 1
    return Aggregate(
        rankings={task: dict(cells) for task, cells in rankings.items()},
        n_comparisons=len(by_comparison),
        n_single_order=sum(1 for sides in orientations.values() if len(sides) == 1),
        n_tied_by_disagreement=n_tied_by_disagreement,
    )


def extract_eval_outputs(
    exp_root: Path, n_evals: int = 3
) -> tuple[list[dict], dict[str, str]]:
    """Extract each method's final eval outputs from a runs directory.

    Returns the outputs plus a provenance map of agent -> which eval phase/round was read, so a
    run records what it actually judged instead of leaving it to be reconstructed later.
    """
    outputs = []
    seen = set()
    rounds_by_agent: dict[str, str] = {}

    for model_dir in sorted(exp_root.iterdir()):
        if not model_dir.is_dir():
            continue
        model_name = model_dir.name
        final_round = _final_rounds(model_dir)

        for convo_file in sorted(model_dir.rglob("conversations_*.json")):
            parts = convo_file.relative_to(model_dir).parts
            parsed = parse_run_path(parts)
            if parsed is None:
                continue
            task, seed, train, agent, phase = parsed

            # Staged agents carry a __<suffix>; match on the base name.
            base_agent = agent.split("__")[0]
            if base_agent in NO_TRAIN_AGENTS:
                if phase != "phase1_zeroshot":
                    continue
                phase_read = "phase1_zeroshot"
            else:
                if phase != "phase3_eval":
                    continue
                # Keep only the final checkpoint; see _final_rounds.
                want = final_round.get((task, seed, train, agent))
                if want is None:
                    continue
                this_round = next(
                    (int(m.group(1)) for m in (ROUND_RE.match(x) for x in parts) if m), None
                )
                if this_round != want:
                    continue
                phase_read = f"phase3_eval/after_round_{want:03d}"
            rounds_by_agent[f"{model_name}/{train}/{agent}"] = phase_read

            # Extract eval index from path
            eval_dir = [p for p in parts if p.startswith("eval_")]
            eval_idx = eval_dir[-1] if eval_dir else "eval_000"

            # Filter to n_evals
            eval_num = int(eval_idx.split('_')[1])
            if eval_num >= n_evals:
                continue

            with open(convo_file) as f:
                data = json.load(f)

            for entry in data:
                conversation = entry.get("conversation", [])
                if not conversation:
                    continue

                persona_name = entry["persona"]["name"]
                key = (model_name, seed, train, task, persona_name, agent, eval_idx)

                if key in seen:
                    continue
                seen.add(key)

                # Get last assistant turn
                last_asst = None
                for msg in reversed(conversation):
                    if msg["role"] == "assistant":
                        last_asst = msg["content"]
                        break
                if not last_asst:
                    continue

                outputs.append({
                    "model": model_name,
                    "seed": seed,
                    "train": train,
                    "task": task,
                    "eval_idx": eval_idx,
                    "persona_name": persona_name,
                    "persona": entry["persona"],
                    "agent": agent,
                    "output": last_asst,
                })

    return outputs, rounds_by_agent


def restrict_to_common_personas(outputs: list[dict]) -> list[dict]:
    """Keep only personas that every method covers, per task.

    Coverage can be uneven -- a missing persona in one eval file leaves that method with fewer
    items -- so methods would otherwise be ranked over slightly different populations.
    Intersects per task rather than globally, since the task sets differ.
    """
    by_task: dict[str, dict[str, set]] = {}
    for o in outputs:
        by_task.setdefault(o["task"], {}).setdefault(method_id(o), set()).add(o["persona_name"])
    keep: dict[str, set] = {}
    for task, per_agent in by_task.items():
        common = set.intersection(*per_agent.values()) if per_agent else set()
        keep[task] = common
        union = set().union(*per_agent.values()) if per_agent else set()
        dropped = len(union) - len(common)
        print(f"  {task}: {len(common)} personas common to all {len(per_agent)} methods"
              + (f", dropping {dropped}" if dropped else ""))
    return [o for o in outputs if o["persona_name"] in keep.get(o["task"], set())]


def create_pairwise_records(outputs: list[dict], swap_order: bool = False) -> list[dict]:
    """Create all pairwise comparisons per (seed, task, eval, persona)."""
    groups = defaultdict(dict)
    for o in outputs:
        key = (o["seed"], o["task"], o["eval_idx"], o["persona_name"])
        groups[key][method_id(o)] = o

    records = []
    for (seed, task, eval_idx, persona_name), agent_outputs in groups.items():
        agents = sorted(agent_outputs.keys())
        for a, b in combinations(agents, 2):
            if swap_order:
                a, b = b, a
            oa = agent_outputs[a]
            ob = agent_outputs[b]

            records.append({
                "seed": seed,
                "task": task,
                "eval_idx": eval_idx,
                "persona_name": persona_name,
                "method_a": a,
                "method_b": b,
                "output_a": oa["output"],
                "output_b": ob["output"],
                "persona": oa["persona"],
            })

    return records


def comparison_id(record: dict) -> tuple[str, str | None, str, str, str, str]:
    """Identity of one judged comparison: task, seed, eval prompt, persona, the pair as shown."""
    return (record["task"], record.get("seed"), record["eval_idx"], record["persona_name"],
            record["method_a"], record["method_b"])


def drop_judged(records: list[dict], verdicts: list[dict]) -> list[dict]:
    """Records whose comparison has no verdict yet, for resuming an interrupted run.

    Raises:
        KeyError: If a verdict lacks ``seed`` or ``eval_idx`` (every verdict the judge writes
            has both).
    """
    done = {comparison_id(v) for v in verdicts}
    return [r for r in records if comparison_id(r) not in done]


def resumable_verdicts(verdicts: list[dict], records: list[dict]) -> list[dict]:
    """Earlier verdicts that belong to this run, each comparison once.

    Every judge run writes its per-persona file with the verdicts it resumed from plus its new
    ones, so the files a resume reads overlap; each verdict is kept once. Verdicts for
    comparisons outside ``records`` (another exp-root or --tasks filter) are dropped. When
    two loaded verdicts for one comparison differ, the first one loaded is kept.
    """
    unique: dict[tuple, dict] = {}
    for v in verdicts:
        unique.setdefault(comparison_id(v), v)
    wanted = {comparison_id(r) for r in records}
    return [v for key, v in unique.items() if key in wanted]
