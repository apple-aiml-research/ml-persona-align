#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Tests for load_tasks_file() -- Format A, B, and C detection and reshaping.
Tests for split_tasks() -- seeded deterministic train/eval splitting.
"""
import json

import pytest

from persona_align.cli.helpers import load_tasks_file, split_tasks


class TestLoadTasksFormatA:
    """Regression tests for Format A: persona-keyed list-of-strings."""

    def test_format_a_returns_persona_keyed_dict(self, tmp_path: pytest.TempPathFactory) -> None:
        data = {
            "Alice": ["Write a blog post about hiking."],
            "Bob": ["Describe your morning routine."],
        }
        path = tmp_path / "tasks.json"
        path.write_text(json.dumps(data))

        result = load_tasks_file(path)

        assert result["Alice"] == ["Write a blog post about hiking."]
        assert result["Bob"] == ["Describe your morning routine."]

    def test_format_a_preserves_multiple_tasks_per_persona(self, tmp_path: pytest.TempPathFactory) -> None:
        data = {"Alice": ["task 1", "task 2", "task 3"]}
        path = tmp_path / "tasks.json"
        path.write_text(json.dumps(data))

        result = load_tasks_file(path)

        assert result["Alice"] == ["task 1", "task 2", "task 3"]


class TestLoadTasksFormatB:
    """Regression tests for Format B: task-keyed with string persona notes."""

    def test_format_b_still_works(self, tmp_path: pytest.TempPathFactory) -> None:
        data = {
            "Write a blog post about hiking.": {
                "Alice": "Alice loves trail hiking in the Sierras.",
                "Bob": "Bob prefers short urban hikes.",
            }
        }
        path = tmp_path / "tasks.json"
        path.write_text(json.dumps(data))

        result = load_tasks_file(path)

        assert len(result["Alice"]) == 1
        assert "Write a blog post about hiking." in result["Alice"][0]
        assert "Alice loves trail hiking" in result["Alice"][0]

        assert len(result["Bob"]) == 1
        assert "Write a blog post about hiking." in result["Bob"][0]
        assert "Bob prefers short urban hikes." in result["Bob"][0]

    def test_format_b_empty_notes_omits_context_section(self, tmp_path: pytest.TempPathFactory) -> None:
        data = {
            "Write something.": {
                "Alice": "",
            }
        }
        path = tmp_path / "tasks.json"
        path.write_text(json.dumps(data))

        result = load_tasks_file(path)

        assert result["Alice"] == ["Write something."]


class TestLoadTasksFormatC:
    """Tests for Format C: task-keyed with {request, notes} dict per persona."""

    def test_format_c_styled_dicts(self, tmp_path: pytest.TempPathFactory) -> None:
        data = {
            "Write a blog post about hiking.": {
                "Alice": {
                    "request": "Write about her recent Sierra Nevada trip.",
                    "notes": "Alice uses a casual, first-person voice.",
                },
                "Bob": {
                    "request": "Write about urban trail running.",
                    "notes": "Bob prefers bullet-point style.",
                },
            }
        }
        path = tmp_path / "tasks.json"
        path.write_text(json.dumps(data))

        result = load_tasks_file(path)

        assert len(result["Alice"]) == 1
        assert "Write about her recent Sierra Nevada trip." in result["Alice"][0]
        assert "Alice uses a casual, first-person voice." in result["Alice"][0]

        assert len(result["Bob"]) == 1
        assert "Write about urban trail running." in result["Bob"][0]
        assert "Bob prefers bullet-point style." in result["Bob"][0]

    def test_format_c_list_notes_become_bullets(self, tmp_path: pytest.TempPathFactory) -> None:
        data = {"Write about hiking.": {"Alice": {"request": "could you cover my trail runs?",
                                                  "notes": ["Mention hiking.", "Keep it short."]}}}
        path = tmp_path / "blog_tasks.json"
        path.write_text(json.dumps(data))

        result = load_tasks_file(path)

        # The request is used as written, with no task-type prefix.
        assert result["Alice"] == [
            "could you cover my trail runs?\n\nAdditional context:\n- Mention hiking.\n- Keep it short."
        ]

    def test_format_c_uses_request_as_description(self, tmp_path: pytest.TempPathFactory) -> None:
        data = {
            "Write a product review.": {
                "Alice": {
                    "request": "Review the new trail running shoes she bought last month.",
                    "notes": "Keep it under 200 words.",
                },
            }
        }
        path = tmp_path / "tasks.json"
        path.write_text(json.dumps(data))

        result = load_tasks_file(path)

        description = result["Alice"][0]
        assert description.startswith("Review the new trail running shoes she bought last month.")

    def test_format_c_includes_notes_as_additional_context(self, tmp_path: pytest.TempPathFactory) -> None:
        data = {
            "Write something.": {
                "Alice": {
                    "request": "Describe her commute.",
                    "notes": "Alice lives in San Francisco.",
                },
            }
        }
        path = tmp_path / "tasks.json"
        path.write_text(json.dumps(data))

        result = load_tasks_file(path)

        description = result["Alice"][0]
        assert "Additional context:" in description
        assert "Alice lives in San Francisco." in description

    def test_format_c_multiple_tasks_per_persona(self, tmp_path: pytest.TempPathFactory) -> None:
        data = {
            "Write a blog post.": {
                "Alice": {"request": "Blog about hiking.", "notes": "Casual voice."},
            },
            "Write a review.": {
                "Alice": {"request": "Review trail shoes.", "notes": "Be concise."},
            },
        }
        path = tmp_path / "tasks.json"
        path.write_text(json.dumps(data))

        result = load_tasks_file(path)

        assert len(result["Alice"]) == 2
        descriptions = result["Alice"]
        assert any("Blog about hiking." in d for d in descriptions)
        assert any("Review trail shoes." in d for d in descriptions)


class TestSplitTasks:
    """Tests for split_tasks(): seeded train/eval splitting."""

    _PERSONAS = ["Alice", "Bob", "Carol"]
    _TASKS: dict[str, list[str]] = {
        "Alice": [f"Alice task {i}" for i in range(12)],
        "Bob": [f"Bob task {i}" for i in range(12)],
        "Carol": [f"Carol task {i}" for i in range(12)],
    }

    def test_split_tasks_deterministic_with_same_seed(self) -> None:
        train_a, eval_a = split_tasks(self._TASKS, self._PERSONAS, num_train=5, num_eval=3, seed=7)
        train_b, eval_b = split_tasks(self._TASKS, self._PERSONAS, num_train=5, num_eval=3, seed=7)

        assert train_a == train_b
        assert eval_a == eval_b

    def test_split_tasks_different_seed_different_split(self) -> None:
        train_a, eval_a = split_tasks(self._TASKS, self._PERSONAS, num_train=5, num_eval=3, seed=1)
        train_b, eval_b = split_tasks(self._TASKS, self._PERSONAS, num_train=5, num_eval=3, seed=99)

        # At least one persona should differ in train or eval across seeds
        all_same = all(
            train_a[p] == train_b[p] and eval_a[p] == eval_b[p]
            for p in self._PERSONAS
        )
        assert not all_same

    def test_split_tasks_no_overlap_between_train_and_eval(self) -> None:
        train, eval_ = split_tasks(self._TASKS, self._PERSONAS, num_train=5, num_eval=3, seed=42)

        for persona in self._PERSONAS:
            train_set = set(train[persona])
            eval_set = set(eval_[persona])
            assert train_set.isdisjoint(eval_set), (
                f"Persona '{persona}' has overlapping train/eval tasks: {train_set & eval_set}"
            )

    def test_split_tasks_correct_sizes(self) -> None:
        train, eval_ = split_tasks(self._TASKS, self._PERSONAS, num_train=5, num_eval=3, seed=42)

        for persona in self._PERSONAS:
            assert len(train[persona]) == 5
            assert len(eval_[persona]) == 3
