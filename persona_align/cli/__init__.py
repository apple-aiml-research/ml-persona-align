#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Baselines evaluation helpers — agent construction, task loading, phase runner.
"""
from persona_align.cli.config import (
    DEFAULT_AGENTS,
    HF_AGENTS,
    LLM_AGENTS,
    PERSONA_ORACLE_AGENTS,
    PERSONA_SCORING_AGENTS,
    SCORER_AGENTS,
)
from persona_align.cli.helpers import (
    build_agent,
    build_proxy_humans,
    load_tasks_file,
    register_personas_on_agent,
    run_phase,
    split_tasks,
)
