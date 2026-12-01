#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Shared pytest configuration for baseline tests.
"""
import pytest

# These test classes use the old single-backend LoRA/DPO interface
# (hf_backend only). They are superseded by tests/test_lora_dpo_agents.py
# which tests the new dual-backend architecture (llm_backend + hf_backend).
_OLD_LORA_DPO_CLASSES = [
    "TestLoRAPersonalizationAgentLogic",
    "TestDPOPersonalizationAgentLogic",
]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        for cls_name in _OLD_LORA_DPO_CLASSES:
            if cls_name in item.nodeid and "test_baselines" in item.nodeid:
                item.add_marker(pytest.mark.skip(
                    reason="Superseded by tests/test_lora_dpo_agents.py (dual-backend)"
                ))
