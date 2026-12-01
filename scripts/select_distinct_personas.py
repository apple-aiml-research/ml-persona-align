#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Select the first N personas with distinct writing style sets.

Walks the personas file in order, keeping only the first persona encountered
for each unique (Linguistic, Psycholinguistic, Stylometric, Emotional Valence)
combination. Outputs a new personas file.

Usage:
    python scripts/select_distinct_personas.py --n 100
    python scripts/select_distinct_personas.py --n 50 --input data/my_personas.json
    python scripts/select_distinct_personas.py --n 100 --strip-communication-styles
"""

import argparse
import json
import sys
from pathlib import Path


def style_key(persona: dict) -> tuple:
    """Return the writing_style_values as a hashable tuple."""
    wsv = persona.get("_metadata", {}).get("writing_style_values", {})
    return tuple(sorted(wsv.items()))


def main():
    parser = argparse.ArgumentParser(
        description="Select first N personas with distinct writing style value sets."
    )
    parser.add_argument(
        "--n", type=int, default=100,
        help="Number of distinct personas to select (default: 100)",
    )
    parser.add_argument(
        "--input", type=str,
        default="data/personas.json",
        help="Input personas JSON file (dict keyed by name)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output file path (default: auto-generated from input name)",
    )
    parser.add_argument(
        "--strip-communication-styles", action="store_true",
        help="Remove human_to_llm_communication_styles from output personas",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: {input_path} not found")
        sys.exit(1)

    with open(input_path) as f:
        all_personas = json.load(f)

    total = len(all_personas)
    print(f"Loaded {total} personas from {input_path}")

    # Count unique style sets
    all_keys = [style_key(p) for p in all_personas.values()]
    n_unique = len(set(all_keys))
    print(f"Unique writing style value sets: {n_unique}")

    if args.n > n_unique:
        print(f"Warning: requested {args.n} but only {n_unique} distinct sets exist. "
              f"Will select all {n_unique}.")

    # Walk in order, keep first persona per unique style set
    seen = set()
    selected = {}
    for name, persona in all_personas.items():
        key = style_key(persona)
        if key in seen:
            continue
        seen.add(key)

        if args.strip_communication_styles:
            persona = dict(persona)
            persona.pop("human_to_llm_communication_styles", None)
            meta = persona.get("_metadata", {})
            if meta:
                meta = dict(meta)
                meta.pop("communication_modulators", None)
                meta.pop("unstylized_intents", None)
                persona["_metadata"] = meta

        selected[name] = persona
        if len(selected) >= args.n:
            break

    print(f"Selected {len(selected)} personas with distinct writing style sets")

    # Summary of axes coverage
    axes_coverage = {}
    for name, p in selected.items():
        wsv = p.get("_metadata", {}).get("writing_style_values", {})
        for axis, value in wsv.items():
            axes_coverage.setdefault(axis, set()).add(value)

    print("\nAxes coverage:")
    for axis in sorted(axes_coverage):
        values = sorted(axes_coverage[axis])
        print(f"  {axis}: {len(values)} values — {values}")

    # Output
    if args.output:
        output_path = Path(args.output)
    else:
        stem = input_path.stem
        suffix = f"_distinct{len(selected)}"
        if args.strip_communication_styles:
            suffix += "_no_comm"
        output_path = input_path.parent / f"{stem}{suffix}.json"

    with open(output_path, "w") as f:
        json.dump(selected, f, indent=2)

    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
