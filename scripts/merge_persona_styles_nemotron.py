#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Merge persona_styles_all.csv with Nemotron-Personas-USA HuggingFace dataset.

Creates a new CSV where:
1. corrected_name is the only name field, renamed to persona_name
2. All relevant Nemotron-Personas-USA data is joined using name as key
"""

import argparse
import csv
import json
from pathlib import Path

from datasets import load_dataset


def build_nemotron_lookup(names_to_find: set[str]) -> dict:
    """Build a lookup dict from the Nemotron dataset keyed by name.

    Matches by checking if the persona text starts with the target name,
    which is more robust than trying to extract names via regex.
    """
    print("Loading Nemotron-Personas-USA dataset...")
    ds = load_dataset("nvidia/Nemotron-Personas-USA", split="train", streaming=True)

    lookup = {}
    # Map lowercase name -> original name for case-insensitive matching
    names_lower = {n.lower(): n for n in names_to_find}
    found = 0

    for i, row in enumerate(ds):
        if found == len(names_to_find):
            print(f"  All {found} names found after scanning {i} rows. Stopping early.")
            break

        persona = row["persona"].lower()
        for name_lower, original_name in names_lower.items():
            if original_name in lookup:
                continue
            # Check if persona starts with the name (followed by space, comma, etc.)
            if persona.startswith(name_lower + " ") or persona.startswith(name_lower + ","):
                lookup[original_name] = row
                found += 1
                if found % 5 == 0:
                    print(f"  Found {found}/{len(names_to_find)} names...")
                break

        if i > 0 and i % 50000 == 0:
            print(f"  Scanned {i} rows, found {found}/{len(names_to_find)}...")

    print(f"Done. Found {found}/{len(names_to_find)} matches.")
    return lookup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="Path to persona_styles_all.csv")
    parser.add_argument("output_csv", type=Path, help="Path of the enriched CSV to write")
    args = parser.parse_args()
    input_path = args.input_csv
    output_path = args.output_csv

    # Read input CSV
    with open(input_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        input_fields = reader.fieldnames
        rows = list(reader)

    print(f"Read {len(rows)} rows from {input_path.name}")
    print(f"Input columns: {input_fields}")

    # Collect names to look up
    names = {row["corrected_name"] for row in rows}
    print(f"Unique names to look up: {len(names)}")

    # Build lookup from HuggingFace dataset
    lookup = build_nemotron_lookup(names)

    # Determine output columns
    name_fields = [f for f in input_fields if f.endswith("_name")]
    non_name_fields = [f for f in input_fields if f not in name_fields]
    print(f"Dropping name fields: {name_fields}")

    # Nemotron columns to add (skip uuid)
    nemotron_cols = [
        "persona", "professional_persona", "sports_persona", "arts_persona",
        "travel_persona", "culinary_persona", "cultural_background",
        "skills_and_expertise", "skills_and_expertise_list",
        "hobbies_and_interests", "hobbies_and_interests_list",
        "career_goals_and_ambitions", "sex", "age", "marital_status",
        "education_level", "bachelors_field", "occupation",
        "city", "state", "zipcode", "country",
    ]

    output_fields = ["persona_name"] + non_name_fields + nemotron_cols

    # Write output
    matched = 0
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=output_fields)
        writer.writeheader()

        for row in rows:
            name = row["corrected_name"]
            out = {"persona_name": name}

            # Copy non-name fields from original
            for col in non_name_fields:
                out[col] = row[col]

            # Add Nemotron data
            nem = lookup.get(name, {})
            if nem:
                matched += 1
            for col in nemotron_cols:
                val = nem.get(col, "")
                # Convert lists to JSON strings for CSV
                if isinstance(val, list):
                    val = json.dumps(val)
                out[col] = val

            writer.writerow(out)

    print(f"\nWrote {len(rows)} rows to {output_path.name}")
    print(f"  Matched with Nemotron data: {matched}/{len(rows)}")
    if matched < len(rows):
        unmatched = [r["corrected_name"] for r in rows if r["corrected_name"] not in lookup]
        print(f"  Unmatched names: {unmatched}")


if __name__ == "__main__":
    main()
