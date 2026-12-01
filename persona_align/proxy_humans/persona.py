#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Persona representation for proxy humans.

Persona format:
{
    "name": "Tayler Hamilton",
    "persona_background": "Short summary of the persona...",
    "human_to_human_writing_styles": [
        "Keeps things short, 2-3 sentences max",
        "Uses contractions and casual grammar",
        "Prefers vivid descriptions over dry facts"
    ],
    "human_to_llm_communication_styles": {
        "communication_style": "Casual and blunt.",
        "example_interactions": ["nah", "too stiff", "yeah that works"]
    }
}
"""
import pickle
import json
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Union

from persona_align.style_taxonomy import DEGREE_DESCRIPTIONS, NO_DEGREE_STYLES


class Persona:
    """Persona representation backed by a simple dictionary.

    Personas contain personality traits, preferences, and background.
    All data is accessible via standard dict-style access.
    """

    def __init__(self, data: Dict[str, Any]):
        """Initialize persona from a data dictionary.

        Args:
            data: Persona data dict. Must contain "name" at minimum.
        """
        if "name" not in data:
            raise ValueError("Persona data must contain 'name'")
        self._data = data

    @property
    def name(self) -> str:
        """Persona name."""
        return self._data["name"]

    @property
    def persona_background(self) -> str:
        """Short persona background summary."""
        return self._data.get("persona_background", "")

    @property
    def human_to_human_writing_styles(self) -> list[str]:
        """Writing style descriptions for this persona.

        If degree metadata is available, returns degree-aware descriptions
        sourced from DEGREE_DESCRIPTIONS. Otherwise falls back to the
        static descriptions stored in the persona JSON.
        """
        metadata = self._data.get("_metadata", {})
        style_degrees = metadata.get("style_degrees", {})
        style_values = metadata.get("writing_style_values", {})

        if not style_degrees or not style_values:
            return self._data.get("human_to_human_writing_styles", [])

        descriptions: list[str] = []
        for _category, style_name in style_values.items():
            degree = style_degrees.get(style_name)
            if degree and style_name not in NO_DEGREE_STYLES:
                if style_name in DEGREE_DESCRIPTIONS and degree in DEGREE_DESCRIPTIONS.get(style_name, {}):
                    descriptions.append(DEGREE_DESCRIPTIONS[style_name][degree])
                else:
                    # Fallback to stored descriptions by index
                    static = self._data.get("human_to_human_writing_styles", [])
                    idx = len(descriptions)
                    if idx < len(static):
                        warnings.warn(f"Persona '{self.name}': degree lookup failed for {style_name}/{degree}, using positional fallback idx={idx}")
                        descriptions.append(static[idx])
            else:
                # Fallback to stored descriptions by index
                static = self._data.get("human_to_human_writing_styles", [])
                idx = len(descriptions)
                if idx < len(static):
                    warnings.warn(f"Persona '{self.name}': no degree for {style_name}, using positional fallback idx={idx}")
                    descriptions.append(static[idx])
        return descriptions

    @property
    def human_to_llm_communication_styles(self) -> dict[str, str]:
        """Communication styles for interacting with LLM agents."""
        return self._data.get("human_to_llm_communication_styles", {})

    @property
    def communication_modulators(self) -> dict[str, str]:
        """Communication modulators (capitalization, grammar errors, etc.) from _metadata."""
        metadata = self._data.get("_metadata", {})
        return metadata.get("communication_modulators", {})

    def __getitem__(self, key: str) -> object:  # Any required: persona data dict has mixed value types
        """Dict-style access: persona["name"]."""
        return self._data[key]

    def to_dict(self) -> Dict[str, Any]:
        """Export persona as a dictionary.

        Returns:
            Copy of persona data dict
        """
        return dict(self._data)

    def to_scoring_dict(self) -> dict[str, object]:
        """Export persona for document scoring, excluding communication styles."""
        data = dict(self._data)
        data.pop("human_to_llm_communication_styles", None)
        metadata = data.get("_metadata")
        if metadata is not None:
            data["_metadata"] = {k: v for k, v in metadata.items() if k != "communication_modulators"}
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Persona":
        """Create persona from a dictionary.

        Args:
            data: Persona data dict

        Returns:
            New Persona instance
        """
        return cls(data)

    @classmethod
    def from_json_file(
        cls,
        file_path: Union[str, Path],
        persona_name: Optional[str] = None
    ) -> "Persona":
        """Load persona from a JSON file.

        The JSON file can contain either:
        - A single persona dict (when persona_name is None)
        - Multiple personas keyed by name (when persona_name is provided)

        Args:
            file_path: Path to JSON file
            persona_name: Name of persona to load (for multi-persona files)

        Returns:
            New Persona instance

        Raises:
            FileNotFoundError: If file doesn't exist
            KeyError: If persona_name not found in file
        """
        path = Path(file_path)
        with path.open("r") as f:
            data = json.load(f)

        if persona_name is not None:
            if persona_name not in data:
                available = list(data.keys())
                raise KeyError(
                    f"Persona '{persona_name}' not found. Available: {available}"
                )
            data = data[persona_name]

        return cls(data)

    @classmethod
    def from_dataframe_row(cls, row) -> "Persona":
        """Create a Persona from a DataFrame row.

        Expected columns:
            name (str), persona_background (str),
            concatenated_persona_background (str), persona_id,
            human_to_human_writing_styles (list)

        Args:
            row: A pandas Series or dict representing one row.

        Returns:
            New Persona instance.
        """
        return cls({
            "name": row["name"],
            "persona_background": row.get("persona_background", ""),
            "concatenated_persona_background": row.get("concatenated_persona_background", ""),
            "persona_id": row.get("persona_id"),
            "human_to_human_writing_styles": row.get("human_to_human_writing_styles", []),
        })

    @classmethod
    def load_all_from_file(cls, file_path: Union[str, Path]) -> Dict[str, "Persona"]:
        """Load all personas from a multi-persona JSON or pickle file.

        Args:
            file_path: Path to JSON or pickle file with multiple personas

        Returns:
            Dict mapping persona names to Persona instances
        """
        path = Path(file_path)
        if path.suffix == ".json":
            with path.open("r") as f:
                data = json.load(f)
            return {name: cls(persona_data) for name, persona_data in data.items()}
        elif path.suffix in (".pickle", ".pkl"):
            with path.open("rb") as f:
                data = pickle.load(f)
            return {row["name"]: cls.from_dataframe_row(row) for _, row in data.iterrows()}
        else:
            raise ValueError("Unsupported file type. Use .json or .pickle")

    def __repr__(self) -> str:
        """String representation."""
        return f"Persona(name='{self.name}')"

    def __str__(self) -> str:
        """Human-readable string."""
        return f"Persona: {self.name}"
