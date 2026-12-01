#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Satisfaction-judge prompts: single-criterion scoring and multi-style scoring.
"""
from __future__ import annotations

import json

from persona_align.style_taxonomy import STYLE_OPTIONS


def judge_scoring_prompt(
    target_text: str,
    criteria: str,
    context: dict[str, object] | None = None,  # Any required: context carries mixed persona/preferences data
    min_score: float = 0.0,
    max_score: float = 10.0,
) -> str:
    """Build scoring prompt for LLM judge.

    Args:
        target_text: Text to score
        criteria: Scoring criteria description
        context: Optional context dict with persona, preferences, etc.
        min_score: Minimum score value
        max_score: Maximum score value

    Returns:
        Formatted scoring prompt
    """
    prompt = f"""Score the following output based on the given criteria.

Output to Score:
{target_text}

Criteria:
{criteria}
"""

    if context:
        if "persona" in context:
            prompt += f"\n\nUser Persona:\n{json.dumps(context['persona'], indent=2)}"

        if "preferences" in context:
            persona = context.get("persona", {})
            if "preferences" not in persona:
                prompt += f"\n\nUser Preferences:\n{json.dumps(context['preferences'], indent=2)}"

    prompt += f"""

Provide your evaluation in the following format:
1. reasoning: Your internal analysis (explain your thinking)
2. score: A numerical score from {min_score} to {max_score}
3. justification: Clear explanation of the score for the user
4. confidence: Your confidence in this score (0.0 to 1.0)

Be specific about what the output does well and where it falls short relative to the criteria.
"""

    return prompt


def multi_style_scoring_prompt(text: str) -> str:
    """Build a prompt that rates all writing styles in a single call (paper Fig. 15).

    Args:
        text: The text to analyze for writing style

    Returns:
        Formatted prompt requesting one score per style on a 0-10 scale
    """
    style_list = ""
    for axis, styles in STYLE_OPTIONS.items():
        style_list += f"\n{axis}:\n"
        for name, desc in styles.items():
            style_list += f"  - {name}: {desc}\n"

    n_styles = sum(len(styles) for styles in STYLE_OPTIONS.values())

    return f"""You are a writing style analyst. Rate how strongly each of the following styles is present in this text.

Text:
---
{text}
---

For each style, first estimate what percentage of the text actively reflects it, then convert to a 0-10 score. Most styles will score 0-3 for any given text. Only the truly dominant styles should score above 5.

Percentage-to-score mapping:
- 0: Absent (0%)
- 1-2: Faint traces (5-15%)
- 3-4: Present in parts (20-35%)
- 5-6: A notable feature (40-55%)
- 7-8: Characterizes most of the text (60-80%)
- 9-10: Defines the entire text (85-100%)

Within each axis, consider how the styles relate to each other — a text is unlikely to score high on multiple styles within the same axis.

Styles to rate:
{style_list}
Output EXACTLY one line per style in this format ({n_styles} lines total):
StyleName: <score>"""
