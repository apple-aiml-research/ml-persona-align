#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for pipeline/provenance.py.
"""
import re
from pathlib import Path

import pytest

from pipeline import provenance


def test_code_sha256_tracks_file_contents(tmp_path: Path) -> None:
    source = tmp_path / "judge.py"
    source.write_text("PROMPT = 'a'\n")
    before = provenance.code_sha256(source)
    source.write_text("PROMPT = 'b'\n")
    assert provenance.code_sha256(source) != before


@pytest.mark.skipif(not (provenance.REPO_ROOT / ".git").exists(),
                    reason="not a git checkout (e.g. a downloaded source archive)")
def test_git_commit_in_this_checkout() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", provenance.git_commit() or "")


def test_git_commit_outside_a_checkout_is_none(tmp_path: Path) -> None:
    assert provenance.git_commit(tmp_path) is None
