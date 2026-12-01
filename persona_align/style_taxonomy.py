#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Canonical writing style taxonomy for PersonaAlign.

This is a leaf module with no heavy dependencies so it can be imported
by scripts that do not need the full persona_align stack.
"""

STYLE_OPTIONS: dict[str, dict[str, str]] = {
    "Linguistic": {
        "Informational": "Dense with content, information-rich, precise",
        "Involved": "Focuses on interaction, feelings, engaging, strongly aware of audience",
        "Narrative": "Story-driven, descriptive",
        "Persuasive": "Argumentative, tries to persuade the audience, expresses a strong stance",
        "Abstract": "Impersonal, technical, thinking high level",
        "Online Information": "Spontaneous writing, text made up on the fly",
    },
    "Psycholinguistic": {
        "Analytical": "Focus on objects, logic, and categorization",
        "Social": "Focus on relationships, community, and references to other people, intuitive and personal",
        "Clout": "Displays social status, confidence, leadership, certainty",
        "Cautious": "Focuses on risk, uncertainty",
        "Authentic": "Spontaneous, does not self-regulate, humorous at times",
    },
    "Stylometric": {
        "Formal": "Polished, structured, clear grammar, professional to academic register",
        "Casual": "Grade 6-8 reading level, uses contractions, idioms",
        "Vernacular": "Uses regional slang, non-standard grammar, internet shorthand",
        "Minimalist": "Extremely short sentences, restricted vocabulary, blunt",
    },
    "Emotional Valence": {
        "Positive": "Warm, encouraging, optimistic, enthusiastic",
        "Neutral": "Detached, objective, factual",
        "Negative": "Critical, skeptical, hostile, pessimistic",
    },
}

ALL_STYLES: list[tuple[str, str, str]] = [
    (axis, name, description)
    for axis, styles in STYLE_OPTIONS.items()
    for name, description in styles.items()
]

# ── Degree system ────────────────────────────────────────────────────────────
# Each style can be targeted at "moderate" or "extreme" intensity.
# Neutral (Emotional Valence) has no degree — it is inherently the midpoint.


# Styles that do not take a degree.
NO_DEGREE_STYLES: frozenset[str] = frozenset({"Neutral"})

# Degree-aware descriptions for the judge / prompt context.
DEGREE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    # Linguistic
    "Informational":      {"moderate": "Includes relevant facts and details where appropriate",
                           "extreme":  "Densely packed with data, evidence, and precise specifics throughout"},
    "Involved":           {"moderate": "Engages the reader with some personal touches and audience awareness",
                           "extreme":  "Deeply interactive, emotionally engaging, constantly aware of the audience"},
    "Narrative":          {"moderate": "Uses some storytelling elements and descriptive flow",
                           "extreme":  "Fully story-driven with vivid descriptions and narrative arc"},
    "Persuasive":         {"moderate": "Makes clear arguments and takes a position",
                           "extreme":  "Aggressively argumentative, forcefully persuasive throughout"},
    "Abstract":           {"moderate": "Somewhat impersonal and high-level in framing",
                           "extreme":  "Entirely impersonal, deeply technical, purely conceptual"},
    "Online Information": {"moderate": "Feels somewhat spontaneous and off-the-cuff",
                           "extreme":  "Reads as completely unplanned, stream-of-consciousness"},
    # Psycholinguistic
    "Analytical":         {"moderate": "Shows logical thinking and some categorization",
                           "extreme":  "Rigorously systematic, everything categorized and logically ordered"},
    "Social":             {"moderate": "References people and relationships with some warmth",
                           "extreme":  "Deeply community-focused, everything framed through relationships"},
    "Clout":              {"moderate": "Projects some confidence and authority",
                           "extreme":  "Dominantly authoritative, exudes status and certainty"},
    "Cautious":           {"moderate": "Includes some hedging and acknowledgment of uncertainty",
                           "extreme":  "Pervasively tentative, qualifies nearly every statement"},
    "Authentic":          {"moderate": "Feels natural with some spontaneous touches",
                           "extreme":  "Completely unfiltered, raw, and spontaneous throughout"},
    # Stylometric
    "Formal":             {"moderate": "Clean and polished with standard business language",
                           "extreme":  "Academic-level prose, rare vocabulary, complex sentence structures"},
    "Casual":             {"moderate": "Relaxed tone with occasional contractions and idioms",
                           "extreme":  "Very conversational, heavy use of contractions and colloquialisms"},
    "Vernacular":         {"moderate": "Some slang and informal grammar mixed in",
                           "extreme":  "Heavy slang, non-standard grammar, internet shorthand throughout"},
    "Minimalist":         {"moderate": "Concise with shorter sentences, avoids unnecessary words",
                           "extreme":  "Extremely terse, bare-minimum words, blunt to the point of abrupt"},
    # Emotional Valence
    "Positive":           {"moderate": "Warm, encouraging, generally upbeat",
                           "extreme":  "Effusively optimistic, praising, bursting with enthusiasm"},
    "Negative":           {"moderate": "Critical, skeptical, noticeably annoyed",
                           "extreme":  "Hostile, aggressive, deeply pessimistic"},
}

# Default degree scoring matrix.
# Keys: (target_degree, detected_level) -> score contribution (0.0 to 1.0).
# detected_level is one of: "not_present", "semi_present", "very_present"
DEGREE_SCORE_MATRIX: dict[tuple[str, str], float] = {
    ("moderate", "not_present"):  0.0,
    ("moderate", "semi_present"): 1.0,
    ("moderate", "very_present"): 0.5,
    ("extreme",  "not_present"):  0.0,
    ("extreme",  "semi_present"): 0.5,
    ("extreme",  "very_present"): 1.0,
}

# Thresholds for bucketing a 0-10 raw score into presence levels.
PRESENCE_THRESHOLDS: dict[str, tuple[float, float]] = {
    "not_present": (0.0, 3.0),    # [0, 3]
    "semi_present": (3.0, 6.0),   # (3, 6]
    "very_present": (6.0, 10.0),  # (6, 10]
}


def bucket_score(raw_score: float) -> str:
    """Convert a 0-10 raw style score into a presence level."""
    if raw_score <= PRESENCE_THRESHOLDS["not_present"][1]:
        return "not_present"
    elif raw_score <= PRESENCE_THRESHOLDS["semi_present"][1]:
        return "semi_present"
    else:
        return "very_present"
