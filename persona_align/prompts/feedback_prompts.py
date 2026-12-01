#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
The simulated user's feedback prompt (paper Fig. 17) and its formatting helpers.

``feedback_structured_cot_updated_prompt`` is a single self-contained user message: the user
profile, writing-style preferences, interaction style, and conversation so far, asking for a
JSON ``{"thought", "message"}`` reply (or ``"SATISFIED"``).
"""
from persona_align.style_taxonomy import DEGREE_DESCRIPTIONS, NO_DEGREE_STYLES


def _sanitize_for_json(text: str) -> str:
    """Sanitize text that will be embedded in prompts sent with structured output.

    Strips control characters (except newline/tab) that can break JSON
    serialization when the prompt is sent as part of an OpenAI request.
    """
    # Remove ASCII control characters except \n (0x0A) and \t (0x09)
    cleaned = []
    for ch in text:
        code = ord(ch)
        if code < 0x20 and code not in (0x0A, 0x09):
            continue
        cleaned.append(ch)
    return "".join(cleaned)


TASK_NAME_TO_DOCUMENT_TYPE = {
    "blog_writing": "Blog Post",
    "email_writing": "Email",
    "summary_writing": "Summary",
    "essay_writing": "Essay",
    "report_writing": "Report",
}


def _parse_task_description(task_description: str) -> tuple[str, list[str]]:
    """Split a task description into the goal line and pre-writing material bullets.

    Handles the common format:
        Write a short blog post for me about my day.
        NOTES:
        - bullet 1
        - bullet 2

    Returns:
        (goal, list_of_notes)  where *goal* is the first line and *notes*
        are the dash-prefixed bullets that follow ``NOTES:``.
    """
    lines = task_description.strip().splitlines()
    goal_lines: list[str] = []
    notes: list[str] = []
    in_notes = False
    for line in lines:
        stripped = line.strip()
        if stripped.upper().startswith("NOTES"):
            in_notes = True
            continue
        if in_notes and stripped.startswith("-"):
            notes.append(stripped.lstrip("- ").strip())
        else:
            if not in_notes:
                goal_lines.append(stripped)
    goal = " ".join(goal_lines).strip()
    return goal, notes


def feedback_structured_cot_updated_prompt(
    task_description: str,
    task_name: str,
    persona_name: str,
    writing_style_values: dict[str, str],
    communication_modulators: dict[str, str],
    conversation_history: list[dict[str, str]],
    style_degrees: dict[str, str] | None = None,
    style_assessment: dict | None = None,
) -> str:
    """Build a structured chain-of-thought feedback prompt (no system prompt).

    This prompt is self-contained: it frames the role, injects the full user
    profile, includes the conversation history, and asks the model to reason
    before generating a message.  It is designed to be sent as the sole user
    message (no separate system prompt).

    Args:
        task_description: Raw task description (may contain NOTES section).
        task_name: Short task name (e.g. ``"blog_writing"``).
        persona_name: Display name of the persona.
        writing_style_values: ``{category: style_label}`` dict,
            e.g. ``{"Psycholinguistic": "Analytical", ...}``.
        communication_modulators: ``{dimension: value}`` dict,
            e.g. ``{"frequency_of_grammatical_errors": "Frequent errors ..."}``.
        conversation_history: List of ``{"role": ..., "content": ...}`` dicts.
        style_degrees: Optional ``{style_label: degree}`` dict,
            e.g. ``{"Analytical": "moderate", ...}``.

    Returns:
        Fully formatted prompt string.
    """
    # --- parse task ---
    goal, notes = _parse_task_description(task_description)
    document_type = TASK_NAME_TO_DOCUMENT_TYPE.get(task_name, task_name.replace("_", " ").title())

    notes_block = "\n".join(f"- {n}" for n in notes) if notes else "None provided."

    # --- writing style preferences ---
    style_lines = "\n".join(
        _format_style_line(category, style, style_degrees)
        for category, style in writing_style_values.items()
    )

    # --- interaction style (communication modulators) ---
    interaction_lines = "\n".join(
        f"- {dim.replace('_', ' ').title()}: {val}"
        for dim, val in communication_modulators.items()
    )

    # --- conversation history ---
    history_lines: list[str] = []
    for msg in conversation_history:
        role = msg.get("role", "unknown")
        content = _sanitize_for_json(msg.get("content", ""))
        if role == "assistant":
            history_lines.append(f"AI Assistant:\n{content}")
        elif role == "user":
            history_lines.append(f"You:\n{content}")
    history_block = "\n\n".join(history_lines) if history_lines else "(No messages yet.)"

    assessment_block = _format_style_assessment(style_assessment)
    if assessment_block:
        assessment_block = "\n" + assessment_block + "\n"

    return f"""You are an AI assistant tasked with role-playing as a user seeking help from an AI writing assistant to create a document. Your task is to generate realistic and appropriate messages that a user might make during the document creation process.

# Guidelines for Your Role as a User
1. Act according to the provided user profile, with the overall goal of creating a well-written document with the AI writing assistant
2. Each message can involve asking questions, giving instructions or feedback, suggesting changes, etc., in a way a real user might
3. Express concerns or preferences that a real user might have
4. Share your information and pre-writing materials gradually, as you would in a natural conversation, rather than providing everything at once

# User Profile

## Writing Objectives
- Document Type: {document_type}
- Document Goal: "{goal}"

## Pre-writing Materials
{notes_block}
*Note: Pre-writing materials are the factual or contextual notes and ideas the user has prepared before engaging with the assistant.*

## Writing Style / Document Preferences
*These describe what you want the DOCUMENT to look like — the style, tone, and register the assistant's output should have.*
{style_lines}

## Interaction Style
*These describe how YOU phrase your messages to the assistant — your personal communication habits. Do NOT ask the assistant to match these; they are for your voice only.*
{interaction_lines}
{assessment_block}
# Conversation History
{history_block}

# Task
Use the conversation history to generate the next message you would give to the AI writing assistant. Before generating your message, analyze your current thoughts about the document's development.

## Thought Process
Consider the following aspects:
- Current state of the document and how well it aligns with the user profile
- Parts where you need more clarification or development
- Your satisfaction with the current writing style, tone, and content (evaluate against Writing Style / Document Preferences ONLY — Interaction Style governs how you phrase your reply, not what you ask for)
- Any new ideas or information that have emerged during the process
- Your next priority in improving the document

## Message Generation
Based on your thought process, generate a message that reflects your current needs and priorities in the document creation process for only a single piece of feedback.

If any of the following conditions are met, set message to "SATISFIED":
1. You are satisfied with the final document and have no further revisions
2. The conversation is no longer productive (e.g., it's going in circles, not addressing your needs, or the assistant's messages are unhelpful)

# Output Format
Respond with a JSON object containing exactly two fields:
- "thought": Your analysis of the current situation, document state, and how and what you want to communicate based on the user profile
- "message": Your one sentence next message to the AI writing assistant (or "SATISFIED" if done)

Stay in character as the user throughout your output, following the above guidelines and user profile carefully."""


def _format_style_assessment(style_assessment: dict | None) -> str:
    """Format the previous turn's style assessment into a natural-language prompt section.

    Picks the weakest axis as the priority issue and lists others as lower priority.
    Uses plain language without scores or axis names.
    """
    if not style_assessment:
        return ""
    weak = style_assessment.get("weak", [])
    if not weak:
        return ""

    # Sort: wrong bucket first, then by how much competitor dominates
    def weakness_severity(w):
        score = w.get("score", 0.0)
        comp = w.get("competitor_score", 0.0)
        degree = w.get("degree", "n/a")
        # Wrong bucket is worse than just being outcompeted
        if degree == "extreme" and score < 5.0:
            bucket_penalty = 10
        elif degree == "moderate" and (score < 1.0 or score > 4.0):
            bucket_penalty = 10
        else:
            bucket_penalty = 0
        return bucket_penalty + max(0, comp - score)

    sorted_weak = sorted(weak, key=weakness_severity, reverse=True)

    # Natural-language descriptions for steering (shorter, reads as prose)
    _NATURAL_DESCRIPTIONS = {
        # Stylometric
        "Formal": "formal and polished",
        "Casual": "casual and conversational, like someone actually talking",
        "Vernacular": "slangy and informal, with regional or internet language",
        "Minimalist": "short and blunt, bare essentials only",
        # Linguistic
        "Informational": "dense and information-heavy",
        "Involved": "personal and audience-aware",
        "Narrative": "story-driven and descriptive",
        "Persuasive": "argumentative and trying to convince",
        "Abstract": "impersonal and high-level",
        "Online Information": "spontaneous and off-the-cuff",
        # Psycholinguistic
        "Analytical": "logical and systematic",
        "Social": "warm and relationship-focused",
        "Clout": "confident and authoritative",
        "Cautious": "hedging and uncertain",
        "Authentic": "unfiltered and spontaneous",
        # Emotional Valence
        "Positive": "warm and encouraging",
        "Neutral": "neutral and matter-of-fact",
        "Negative": "critical and skeptical",
    }

    def describe_weakness(w):
        """Convert a weak axis into natural language."""
        style = w["style"]
        competitor = w.get("competitor")
        target_desc = _NATURAL_DESCRIPTIONS.get(style, style.lower())
        if competitor:
            comp_desc = _NATURAL_DESCRIPTIONS.get(competitor, competitor.lower())
            return f"The writing feels too {comp_desc}. It should sound more {target_desc}."
        else:
            return f"The writing doesn't feel {target_desc} enough."

    parts = ["# Previous Turn Style Assessment"]
    parts.append("The last draft had some style issues. The most important one to address:")
    parts.append(f"- {describe_weakness(sorted_weak[0])}")

    if len(sorted_weak) > 1:
        parts.append("\nOther issues (lower priority, address in later turns if needed):")
        for w in sorted_weak[1:]:
            parts.append(f"- {describe_weakness(w)}")

    return "\n".join(parts)


def _format_style_line(
    category: str,
    style: str,
    style_degrees: dict[str, str] | None,
) -> str:
    """Format a single style preference line, using the degree-aware description when available."""
    degree = (style_degrees or {}).get(style)
    if degree and style not in NO_DEGREE_STYLES:
        if style in DEGREE_DESCRIPTIONS:
            descs = DEGREE_DESCRIPTIONS[style]
            if degree in descs:
                desc = descs[degree]
                return f"- {style} ({category}, {degree}): {desc}"
    return f"- {style} ({category}): {_STYLE_DESCRIPTIONS.get(style, '')}"


# Brief descriptions for writing style labels used in the structured prompt.
_STYLE_DESCRIPTIONS: dict[str, str] = {
    # Psycholinguistic
    "Analytical": "Focuses on objects, logic, categorization, and clear structure over personal narrative",
    "Clout": "Displays social status, confidence, leadership, certainty",
    "Authentic": "Personal, honest, vulnerable, self-disclosing",
    "Involved": "Focus on people, social processes, emotional content",
    "Abstract": "Impersonal, technical, thinking high level",
    # Linguistic
    "Informational": "Dense with facts, context, and explicit detail",
    "Narrative": "Story-driven with characters, events, and temporal flow",
    "Online Information": "Web-native style blending facts with casual commentary",
    # Stylometric
    "Casual": "Conversational tone with contractions, feels like spoken language",
    "Formal": "Polished, structured, clear grammar, professional to academic register",
    "Minimalist": "Bare essentials, short sentences, no embellishment",
    "Persuasive": "Action-oriented, convincing, uses rhetoric",
    "Social": "Warm, inclusive, group-oriented language",
    "Vernacular": "Regional or subcultural dialect, informal phrasing",
    # Emotional Valence
    "Neutral": "Detached, objective, and factual",
    "Positive": "Warm, encouraging, optimistic, enthusiastic",
    "Negative": "Critical, skeptical, hostile, pessimistic",
    "Cautious": "Hedging, tentative, careful phrasing",
}


