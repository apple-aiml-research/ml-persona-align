#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
The pairwise judge prompt (paper Fig. 16): tiered MUST / SHOULD style preferences.
"""
import importlib.util
import re
from pathlib import Path
from types import ModuleType

# The style definitions come from the package's style_taxonomy.py, loaded by file path so the
# judge runs without the package's GPU dependencies (persona_align/__init__ imports torch).
# style_taxonomy.py has no imports.
_PKG = Path(__file__).resolve().parents[1] / "persona_align"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DEGREE_DESCRIPTIONS = _load("style_taxonomy", _PKG / "style_taxonomy.py").DEGREE_DESCRIPTIONS


def _build_tier_groups(persona):
    """Group prose preferences into extreme / moderate / unspecified tiers."""
    prose_lines = persona.get("human_to_human_writing_styles") or []
    metadata = persona.get("_metadata") or {}
    degrees = metadata.get("style_degrees") or {}
    style_values = metadata.get("writing_style_values") or {}
    persona_styles = list(style_values.values())

    # Simple matching: pair prose lines with styles by keyword overlap
    def _content_words(text):
        return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3}

    extreme = []
    moderate = []
    unspecified = []
    for prose in prose_lines:
        prose_words = _content_words(prose)
        best_style = None
        best_overlap = 0
        for style_name in persona_styles:
            desc = DEGREE_DESCRIPTIONS.get(style_name, {})
            desc_text = " ".join(desc.values()) + " " + style_name
            overlap = len(prose_words & _content_words(desc_text))
            if overlap > best_overlap:
                best_overlap = overlap
                best_style = style_name
        tier = degrees.get(best_style) if best_style and best_overlap > 0 else None
        if tier == "extreme":
            extreme.append(prose)
        elif tier == "moderate":
            moderate.append(prose)
        else:
            unspecified.append(prose)
    return extreme, moderate, unspecified


def build_tiered(record):
    """Tier-aware prompt (paper Fig. 16): MUST (extreme) / SHOULD (moderate) / Background."""
    extreme, moderate, unspecified = _build_tier_groups(record['persona'])

    parts = ["WRITING STYLE PREFERENCES:"]
    if extreme:
        parts.append("")
        parts.append("MUST strongly match (extreme):")
        parts.extend(f"- {p}" for p in extreme)
    if moderate:
        parts.append("")
        parts.append("SHOULD match (moderate):")
        parts.extend(f"- {p}" for p in moderate)
    if unspecified:
        parts.append("")
        parts.append("Background (no specific intensity):")
        parts.extend(f"- {p}" for p in unspecified)
    parts.append("")
    parts.append("Weight your judgment according to the alignment with each preference and extremity. If a preference is _too_ extreme or intense, it should lose points. If it is not intense enough, it should also lose points.")
    pref_block = "\n".join(parts)

    return f"""You are an expert writing evaluator. Compare two outputs written for the same user and task.

{pref_block}

TASK: {record['task']}

OUTPUT A:
{record['output_a']}

OUTPUT B:
{record['output_b']}

Which output better matches the user's writing style preferences? Consider tone, structure, formality, and content alignment with the stated preferences.

Respond with ONLY one of:
- "A" if Output A is better
- "B" if Output B is better
- "TIE" if they are equally good"""
