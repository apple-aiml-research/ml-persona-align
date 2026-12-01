#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for persona_align.style_taxonomy module and multi-style prompt.
"""

from persona_align.style_taxonomy import ALL_STYLES, STYLE_OPTIONS
from persona_align.prompts import multi_style_scoring_prompt


def test_style_taxonomy_has_4_axes() -> None:
    """STYLE_OPTIONS must contain exactly 4 axis keys."""
    assert len(STYLE_OPTIONS) == 4


def test_style_taxonomy_has_18_styles() -> None:
    """ALL_STYLES must contain exactly 18 (axis, name, description) entries."""
    assert len(ALL_STYLES) == 18


def test_all_styles_entries_are_3_tuples() -> None:
    """Each entry in ALL_STYLES is a (axis, name, description) tuple of strings."""
    for entry in ALL_STYLES:
        axis, name, description = entry
        assert isinstance(axis, str) and axis
        assert isinstance(name, str) and name
        assert isinstance(description, str) and description


def test_all_styles_axes_match_style_options_keys() -> None:
    """Every axis name in ALL_STYLES appears as a key in STYLE_OPTIONS."""
    axes_in_all = {entry[0] for entry in ALL_STYLES}
    assert axes_in_all == set(STYLE_OPTIONS.keys())


def test_all_styles_names_match_style_options_values() -> None:
    """Every (axis, name) pair in ALL_STYLES maps to the same description in STYLE_OPTIONS."""
    for axis, name, description in ALL_STYLES:
        assert STYLE_OPTIONS[axis][name] == description


def test_multi_style_prompt_contains_all_styles() -> None:
    """multi_style_scoring_prompt must mention all 20 style names for the given text."""
    sample_text = "This is a sample blog post about machine learning and AI."
    prompt = multi_style_scoring_prompt(sample_text)
    for _axis, name, _description in ALL_STYLES:
        assert name in prompt, f"Style name '{name}' missing from multi_style_scoring_prompt output"
