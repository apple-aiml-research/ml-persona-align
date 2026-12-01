#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Test LLMs
"""
import msgspec
import pytest

SamplingParams = pytest.importorskip("vllm").SamplingParams


def test_sampling_param_keys_contains_known_fields():
    """Ensure msgspec field introspection picks up known SamplingParams fields."""
    keys = {f.name for f in msgspec.structs.fields(SamplingParams)}
    for field in ["temperature", "top_p", "top_k", "max_tokens", "seed",
                   "frequency_penalty", "presence_penalty", "stop",
                   "repetition_penalty", "min_p"]:
        assert field in keys, f"Expected '{field}' in SamplingParams fields"


def test_sampling_param_keys_excludes_non_fields():
    """Ensure methods and private internals aren't in the field set."""
    keys = {f.name for f in msgspec.structs.fields(SamplingParams)}
    for name in ["clone", "sampling_type", "__post_init__", "self"]:
        assert name not in keys, f"'{name}' should not be in SamplingParams fields"