#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Run the pairwise judge over finished runs.

Extracts each agent's final eval outputs, pairs every method against every other per
(task, persona, eval prompt), and asks an OpenAI-compatible vLLM endpoint which output better
matches the persona's writing-style preferences (paper Fig. 16).

Usage:
    python -m pipeline.judge \
        --exp-root output --host localhost --port 8000 --both-orders
"""
import argparse
import asyncio
import glob as glob_mod
import json
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from pipeline import provenance
from pipeline.judge_client import run_evaluation
from pipeline.judge_prompt import build_tiered
from pipeline.judge_runs import (
    aggregate,
    create_pairwise_records,
    drop_judged,
    extract_eval_outputs,
    pair_key,
    position_bias,
    restrict_to_common_personas,
    resumable_verdicts,
)


# The files whose contents identify the judge's code in the result's provenance.
JUDGE_FILES = tuple(
    Path(__file__).resolve().parent / name
    for name in ("judge.py", "judge_prompt.py", "judge_runs.py", "judge_client.py")
)


def _write_per_persona(args, per_persona) -> Path:
    """Write only the per-persona verdicts, for the refusal path.

    Partial verdicts are worth keeping even when the aggregate is not: --resume reads this file
    and skips what has already been judged, so an aborted run is resumable rather than wasted.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(args.output.replace(".json", f"_{ts}_per_persona.json"))
    path.write_text(json.dumps(per_persona, indent=2))
    print(f"  Wrote {len(per_persona):,} per-persona verdicts to {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-root", type=str, required=True,
                        help="Root of finished runs: <model>/<task>/seed_<n>/train_<n>/<agent>")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, required=True, help="Port of the judge server")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--model", type=str, default=None, help="Model name (auto-detected if not set)")
    parser.add_argument("--tasks", type=str, nargs="+", default=None,
                        help="Filter to specific tasks (e.g. blog product_review)")
    parser.add_argument("--output", type=str, default="pairwise_rankings.json")
    parser.add_argument("--shard", type=str, default=None,
                        help="Run only a shard of records, e.g. '0/10' for shard 0 of 10")
    parser.add_argument("--n-evals", type=int, default=3,
                        help="Read eval_000..eval_{n-1} per agent; match the config's num_eval_tasks (default 3)")
    parser.add_argument("--swap-order", action="store_true",
                        help="Present each pair in reverse order, to cancel judge position bias")
    parser.add_argument("--both-orders", action="store_true",
                        help="Judge every pair in BOTH orders in one run and aggregate them into "
                             "one canonical cell: a win needs both orders to agree, and a "
                             "disagreement counts as a TIE (the rule pipeline.merge_orders uses). "
                             "Doubles the number of judge calls and yields a position-bias "
                             "measurement, which --swap-order alone cannot.")
    parser.add_argument("--common-personas", action="store_true",
                        help="Restrict to personas present for EVERY method within a task, so "
                             "all methods are judged on the same population. Without it a method "
                             "missing a persona is simply compared on fewer items.")
    parser.add_argument("--max-error-rate", type=float, default=0.02,
                        help="Refuse to write a rankings file when more than this fraction of "
                             "judge calls failed or returned an unreadable verdict (default "
                             "0.02). A dead vLLM engine returns 500 "
                             "for every request, which otherwise yields a normal-looking file "
                             "built from a handful of verdicts.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing per_persona verdicts files matching --output pattern")
    args = parser.parse_args(argv)

    base_url = f"http://{args.host}:{args.port}/v1"
    prompt_builder = build_tiered

    # Auto-detect model
    if args.model:
        model = args.model
    else:
        resp = urllib.request.urlopen(f"{base_url}/models")
        data = json.loads(resp.read())
        model = data['data'][0]['id']
    print(f"Model: {model}")
    print(f"Concurrency: {args.concurrency}")

    # Extract from the runs directory
    exp_root = Path(args.exp_root)
    print(f"\nExtracting outputs from {exp_root}...")
    outputs, rounds_by_agent = extract_eval_outputs(exp_root, n_evals=args.n_evals)
    if args.common_personas:
        print("\nRestricting to personas common to every method:")
        outputs = restrict_to_common_personas(outputs)
    print(f"  {len(outputs)} outputs")
    if not outputs:
        raise SystemExit(f"No eval outputs found under {exp_root}. Expected "
                         "<model>/<task>/seed_<s>/train_<n>/.../<Agent>/<phase>/...")

    models_found = set(o['model'] for o in outputs)
    agents = set(o['agent'] for o in outputs)
    tasks_found = set(o['task'] for o in outputs)
    print(f"  Models: {sorted(models_found)}")
    print(f"  Agents: {sorted(agents)}")
    print(f"  Tasks: {sorted(tasks_found)}")

    if args.tasks:
        outputs = [o for o in outputs if o['task'] in args.tasks]
        print(f"  Filtered to {len(outputs)} outputs for tasks: {args.tasks}")

    print("\nCreating pairwise comparisons...")
    records = create_pairwise_records(outputs, swap_order=args.swap_order)
    if args.both_orders:
        records += create_pairwise_records(outputs, swap_order=not args.swap_order)
    print(f"  {len(records)} pairwise comparisons")

    # Resume: load existing per-persona verdicts and skip already-judged pairs
    existing_verdicts = []
    if args.resume:
        # Find existing per_persona files matching the output pattern
        output_stem = Path(args.output).stem
        output_dir = str(Path(args.output).parent) if Path(args.output).parent != Path('.') else '.'
        pattern = f"{output_dir}/{output_stem}_*_per_persona.json"
        existing_files = sorted(glob_mod.glob(pattern))
        if existing_files:
            print(f"\n=== Resuming: found {len(existing_files)} existing verdict file(s) ===")
            for ef in existing_files:
                with open(ef) as f:
                    verdicts_data = json.load(f)
                existing_verdicts.extend(verdicts_data)
                print(f"  Loaded {len(verdicts_data)} verdicts from {ef}")
            # Each file repeats the verdicts its own run resumed from, so the files overlap.
            n_loaded = len(existing_verdicts)
            existing_verdicts = resumable_verdicts(existing_verdicts, records)
            print(f"  {len(existing_verdicts)} distinct verdicts for this run's comparisons "
                  f"({n_loaded - len(existing_verdicts)} repeated or not in this run)")

            original_count = len(records)
            records = drop_judged(records, existing_verdicts)
            print(f"  Skipping {original_count - len(records)} already-judged pairs, {len(records)} remaining")
        else:
            print(f"\n  No existing verdict files found matching '{pattern}', running all pairs.")

    # Shard if requested
    if args.shard:
        shard_idx, n_shards = map(int, args.shard.split('/'))
        shard_size = len(records) // n_shards
        start = shard_idx * shard_size
        end = start + shard_size if shard_idx < n_shards - 1 else len(records)
        print(f"\nSharding: shard {shard_idx}/{n_shards}, records [{start}:{end}] ({end-start} of {len(records)})")
        records = records[start:end]

    # Run evaluation
    if len(records) == 0:
        print("\nAll pairs already judged, skipping evaluation.")
        results = []
        unparsed = []
    else:
        results, unparsed = asyncio.run(run_evaluation(records, prompt_builder, base_url, model, args.concurrency))

    # Per-persona verdicts: the resumed ones plus the new ones.
    per_persona = list(existing_verdicts)
    for i, answer in enumerate(results):
        if answer in ('ERROR', 'UNPARSED', None):
            continue
        rec = records[i]
        per_persona.append({
            "task": rec["task"],
            "seed": rec["seed"],
            "eval_idx": rec["eval_idx"],
            "persona_name": rec.get("persona_name", ""),
            "method_a": rec["method_a"],
            "method_b": rec["method_b"],
            "verdict": answer,
        })

    # Verdicts first. They cost the entire run to produce, the aggregate is derived from them,
    # and a failure while assembling provenance must not throw away finished judging.
    per_persona_path = _write_per_persona(args, per_persona)

    print("\nAggregating results...")
    agg = aggregate(per_persona)

    # Save, with provenance: the input tree, the checkpoint read per agent, and the code version.
    output = {
        "timestamp": datetime.now().isoformat(),
        "model": model,
        "prompt_variant": "tiered",
        "exp_root": str(args.exp_root),
        "n_evals": args.n_evals,
        "common_personas": args.common_personas,
        "rounds_by_agent": dict(sorted(rounds_by_agent.items())),
        "git_commit": provenance.git_commit(),
        "code_sha256": provenance.code_sha256(*JUDGE_FILES),
        "both_orders": args.both_orders,
        "swap_order": args.swap_order,
        "position_bias": position_bias(per_persona),
        "n_personas": len({r.get("persona_name", "") for r in per_persona}),
        "n_records": len(per_persona),
        "n_resumed": len(existing_verdicts),
        "n_new": len(per_persona) - len(existing_verdicts),
        "n_comparisons": agg.n_comparisons,
        "n_single_order": agg.n_single_order,
        "n_tied_by_disagreement": agg.n_tied_by_disagreement,
        "n_errors": sum(1 for r in results if r == 'ERROR'),
        "n_unparsed": sum(1 for r in results if r == 'UNPARSED'),
    }
    n_unsent = sum(1 for r in results if r is None)
    if n_unsent:
        print(f"\n  {'='*70}")
        print(f"  REFUSING to write rankings: the judge client aborted with {n_unsent:,} of "
              f"{len(results):,} comparisons not judged.")
        print(f"  Per-persona verdicts were already written to {per_persona_path}; "
              f"re-run with --resume to continue.")
        print(f"  {'='*70}")
        return 1
    # Only calls that were made count, and a verdict that could not be read is a failure too.
    attempted = len(results)
    n_failed = output["n_errors"] + output["n_unparsed"]
    err_rate = (n_failed / attempted) if attempted else 0.0
    if err_rate > args.max_error_rate:
        print(f"\n  {'='*70}")
        print(f"  REFUSING to write rankings: {n_failed:,} of {attempted:,} judge calls failed "
              f"({output['n_errors']:,} errors, {output['n_unparsed']:,} unparsed; "
              f"{100*err_rate:.1f}%, limit {100*args.max_error_rate:.1f}%).")
        print(f"  A rankings file built from {100*(1-err_rate):.1f}% of the comparisons looks "
              f"valid and is not. Per-persona verdicts ARE written so --resume can continue.")
        print(f"  Override with --max-error-rate if a partial aggregate is genuinely wanted.")
        print(f"  Per-persona verdicts were already written to {per_persona_path}.")
        print(f"  {'='*70}")
        return 1

    for task in sorted(agg.rankings):
        output[task] = {pair_key(pair): counts for pair, counts in agg.rankings[task].items()}

    # Add timestamp to filename to avoid overwriting
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.output.replace('.json', f'_{ts}.json')
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")

    if unparsed:
        up_path = out_path.replace('.json', '_unparsed.json')
        rows = [{"record_index": i, "task": records[i]["task"],
                 "persona_name": records[i].get("persona_name", ""),
                 "method_a": records[i]["method_a"], "method_b": records[i]["method_b"],
                 "raw_response": raw,
                 "output_a": records[i]["output_a"], "output_b": records[i]["output_b"],
                 "verdict": None} for i, raw in unparsed]
        with open(up_path, 'w') as f:
            json.dump(rows, f, indent=2)
        print("Saved %d UNPARSED cases to %s" % (len(rows), up_path))

    # Print summary
    for task in sorted(agg.rankings):
        print(f"\n=== {task} ===")
        wins = defaultdict(int)
        losses = defaultdict(int)
        ties = defaultdict(int)
        for (a, b), counts in agg.rankings[task].items():
            wins[a] += counts['A']
            losses[a] += counts['B']
            ties[a] += counts['TIE']
            wins[b] += counts['B']
            losses[b] += counts['A']
            ties[b] += counts['TIE']

        all_methods = sorted(wins.keys(), key=lambda m: wins[m]/(wins[m]+losses[m]+ties[m]) if (wins[m]+losses[m]+ties[m]) > 0 else 0, reverse=True)
        print(f"{'Method':<45} {'WR':>6} {'W':>5} {'L':>5} {'T':>4}")
        for m in all_methods[:15]:
            total = wins[m] + losses[m] + ties[m]
            wr = wins[m] / total * 100 if total > 0 else 0
            print(f"  {m:<43} {wr:>5.1f}% {wins[m]:>5} {losses[m]:>5} {ties[m]:>4}")
    return 0


if __name__ == "__main__":
    # Exit code matters: the refusal path returns 1 so a task script can tell a mostly-failed
    # run from a clean one instead of finding out from the numbers later.
    sys.exit(main() or 0)
