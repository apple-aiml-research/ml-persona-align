#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Provenance: which code produced a result file.

Every result file the pipeline writes records two things:

- ``git_commit``: the repository commit the code ran from, suffixed ``-dirty`` when tracked files
  had uncommitted changes. Names the code version, but cannot say what the uncommitted edits were.
- ``code_sha256``: a hash of the source files that produced the result. Identifies the exact code
  that ran, including uncommitted edits.
"""
import hashlib
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def git_commit(repo_root: Path = REPO_ROOT) -> str | None:
    """HEAD of the repository, with ``-dirty`` appended if tracked files have changes.

    Returns None outside a git checkout (e.g. an unpacked release archive) rather than failing.
    """
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return head + ("-dirty" if dirty else "")


def code_sha256(*paths: Path) -> str:
    """Short SHA-256 over the contents of ``paths``, in order."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]
