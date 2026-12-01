#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Combine verdicts that judged the same pairs in both presentation orders.

The inputs can be one ``--both-orders`` judge run, or separate runs per order (so each order
can run as its own job). Point this at the ``*_per_persona.json`` files rather than the
aggregates: the per-persona records keep which
side the judge saw first, which is what makes the position-bias measurement possible. The
aggregates have already been folded to canonical orientation and cannot recover it.

    python -m pipeline.merge_orders \
        --inputs runA_per_persona.json runB_per_persona.json \
        --output pairwise_merged.json
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

from pipeline import judge_runs, provenance

# json.loads is fine below this; larger files are streamed.
STREAM_ABOVE_BYTES = 64 * 1024 * 1024
STREAM_CHUNK_CHARS = 1024 * 1024


def _stream_array(fh: TextIO, chunk_chars: int) -> Iterator[object]:
    """The elements of a top-level JSON array, decoded one at a time.

    Raises:
        ValueError: If the text is not a single well-formed JSON array.
    """
    decoder = json.JSONDecoder()
    buf, pos, eof = "", 0, False

    def fill() -> bool:
        nonlocal buf, pos, eof
        chunk = fh.read(chunk_chars)
        buf, pos = buf[pos:] + chunk, 0
        eof = not chunk
        return bool(chunk)

    def next_char() -> str:
        nonlocal pos
        while True:
            while pos < len(buf) and buf[pos].isspace():
                pos += 1
            if pos < len(buf) or not fill():
                return buf[pos] if pos < len(buf) else ""

    if next_char() != "[":
        raise ValueError("expected a JSON array")
    pos += 1
    if next_char() == "]":
        pos += 1
    else:
        while True:
            next_char()
            while True:
                try:
                    element, pos = decoder.raw_decode(buf, pos)
                    break
                except json.JSONDecodeError:
                    if eof or not fill():
                        raise
            yield element
            sep = next_char()
            pos += 1
            if sep == "]":
                break
            if sep != ",":
                raise ValueError(f"expected ',' or ']' between array elements, got {sep!r}")
    if next_char() != "":
        raise ValueError("unexpected content after the JSON array")


def load(path: Path) -> list[dict]:
    """Verdict records from a per-persona file; files above STREAM_ABOVE_BYTES are streamed.

    These files can be large at full coverage, so json.loads on several at once is wasteful.

    Raises:
        ValueError: If the file is not a well-formed JSON list.
    """
    if path.stat().st_size <= STREAM_ABOVE_BYTES:
        data = json.loads(path.read_text())
        if not isinstance(data, list):
            raise ValueError(f"{path} is not a verdict list; got {type(data).__name__}")
        records = data
    else:
        with path.open() as fh:
            records = list(_stream_array(fh, STREAM_CHUNK_CHARS))
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True, type=Path,
                    help="One or more *_per_persona.json files that together cover both orders")
    ap.add_argument("--output", type=Path, default=Path("pairwise_merged.json"))
    ap.add_argument("--allow-duplicates", action="store_true",
                    help="Proceed when the same comparison appears twice in the SAME "
                         "orientation, which normally means duplicated work")
    args = ap.parse_args(argv)

    all_records: list[dict] = []
    per_file = []
    for path in args.inputs:
        recs = load(path)
        all_records += recs
        per_file.append({
            "path": str(path),
            "n_records": len(recs),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        })
        print(f"  {path.name}: {len(recs)} verdicts")

    # Duplicate detection: same comparison, same orientation, seen twice.
    orientation_seen: dict[tuple, int] = defaultdict(int)
    for v in all_records:
        orientation_seen[judge_runs.comparison_key(v) + (judge_runs.orientation(v),)] += 1
    dupes = sum(1 for n in orientation_seen.values() if n > 1)
    if dupes:
        msg = (f"{dupes} comparison(s) appear more than once in the same orientation - "
               f"the inputs overlap rather than complement each other")
        if not args.allow_duplicates:
            print(f"ERROR: {msg}. Re-run with --allow-duplicates to override.")
            return 1
        print(f"WARNING: {msg}")

    agg = judge_runs.aggregate(all_records)
    if agg.n_single_order:
        print(f"WARNING: {agg.n_single_order:,} of {agg.n_comparisons:,} comparisons were "
              f"judged in only one order; their single verdict is counted as is")

    print(f"\n  {agg.n_comparisons:,} distinct comparisons")
    multi = agg.n_comparisons - agg.n_single_order
    print(f"  judged in both orders: {multi:,}")
    if multi:
        print(f"  of those, {agg.n_tied_by_disagreement:,} disagreed and became ties "
              f"({100*agg.n_tied_by_disagreement/multi:.1f}%)")

    bias = judge_runs.position_bias(all_records)
    output = {
        "merged_from": per_file,
        "n_records": len(all_records),
        "n_inputs": len(args.inputs),
        "position_bias": bias,
        "disagreement": "tie",
        "n_comparisons": agg.n_comparisons,
        "n_single_order": agg.n_single_order,
        "n_tied_by_disagreement": agg.n_tied_by_disagreement,
        "git_commit": provenance.git_commit(),
        "code_sha256": provenance.code_sha256(Path(__file__).resolve(),
                                              Path(judge_runs.__file__).resolve()),
    }
    for task in sorted(agg.rankings):
        output[task] = {judge_runs.pair_key(pair): counts
                        for pair, counts in agg.rankings[task].items()}
    args.output.write_text(json.dumps(output, indent=2))

    print(f"\nwrote {args.output}  ({len(all_records)} verdicts, "
          f"{sum(len(v) for v in agg.rankings.values())} cells)")
    if bias:
        print(f"  judged both ways: {bias['n_comparisons_judged_both_ways']}")
        print(f"  agreement rate  : {bias['agreement_rate']}")
        print(f"  position_a_rate : {bias['position_a_rate']}  (0.5 = no position preference)")
    else:
        print("  no comparison was judged in both orders; position bias not measurable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
