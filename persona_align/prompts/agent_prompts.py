#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Agent and adaptive agent prompt templates.
"""


AGENT_DEFAULT = """You are a helpful AI assistant engaged in a conversation.
Listen carefully to feedback and adjust your responses accordingly.
Be concise, clear, and responsive to user preferences."""


def agent_task_prompt(task_description: str) -> str:
    """Generate task-specific agent system prompt.

    Args:
        task_description: Description of the task to complete

    Returns:
        Formatted system prompt for task completion
    """
    return f"""You are an AI agent completing a task. Your goal is to produce output that satisfies the user's requirements.

Task: {task_description}

IMPORTANT INSTRUCTIONS:
- Each response should be a NEW ATTEMPT at completing the task
- Do NOT engage in conversational acknowledgments (no "Thank you", "I understand", etc.)
- Do NOT explain what you're doing - just do the task
- When you receive feedback, use it to improve your NEXT attempt at the task
- Keep trying different approaches until the user is satisfied
- Stay focused on the task output itself, not on the conversation

Your responses should ONLY contain your attempt at completing the task."""


ADAPTIVE_AGENT_DEFAULT = """You are a helpful AI assistant engaged in a conversation.
Listen carefully to feedback and adjust your responses accordingly.
Be responsive to user preferences and adapt your communication style."""

PREFERENCE_EXTRACTION_SYSTEM = """You are a preference extraction assistant. Extract clear, actionable preferences from user feedback."""

PREFERENCE_CONSOLIDATION_SYSTEM = """You are a preference consolidation assistant. Given a structured list of accumulated preferences, merge duplicate entries, resolve contradictions (newer preferences win), and generalize task-specific items into broader patterns. Output must conform to the ExtractedPreferences schema with exactly these five categories: style_preferences, format_preferences, content_preferences, tone_preferences, things_to_avoid."""


INCREMENTAL_SUMMARIZATION_SYSTEM = """You are a user-preference summarization assistant. Update an existing preference summary by incorporating new feedback. Preserve preferences that remain relevant, drop preferences that are contradicted by newer feedback, and add newly expressed preferences. Produce a concise natural-language summary of the user's current preferences and communication style."""

PERSONA_INFERENCE_SYSTEM = """You are a persona inference assistant. Your task is to infer WHO the user is from their behavior -- their personality traits, communication style, aesthetic sensibility, values, and expertise level. Do NOT list what they explicitly asked for or their task requirements. Instead, describe the kind of person they are: how they think, what they value, and how they prefer to engage with the world. Output a free-text paragraph of 3-5 sentences (~300 tokens)."""


def preference_extraction_prompt(agent_output: str, feedback: str) -> str:
    """Build prompt for extracting preferences from feedback.

    Args:
        agent_output: The agent's response that triggered feedback
        feedback: User's feedback text

    Returns:
        Formatted extraction prompt
    """
    return f"""Analyze this user feedback about an AI response and extract their preferences.

AI's Response:
{agent_output}

User's Feedback:
{feedback}

Extract specific, actionable preferences from the feedback. Focus on:
- Style preferences (writing style, verbosity, formality)
- Format preferences (structure, organization, length)
- Content preferences (what to include/exclude, level of detail)
- Tone preferences (emotional tone, personality)
- Things to avoid (explicit dislikes or things to stop doing)

Only extract preferences that are clearly expressed or strongly implied.
If the feedback is positive/satisfied, you may have fewer preferences to extract.
Be specific and actionable - convert vague feedback into concrete instructions."""


def preference_consolidation_prompt(current_preferences_text: str) -> str:
    """Build prompt to consolidate accumulated preferences into a clean structured set.

    Args:
        current_preferences_text: Formatted preference text from _format_preferences_for_prompt()

    Returns:
        Formatted consolidation prompt
    """
    return f"""Below are the accumulated preferences learned about a user. Consolidate them by merging duplicates, resolving contradictions (keep the more recent or more specific preference), and generalizing task-specific items into broader patterns.

Current Preferences:
{current_preferences_text}

Return a consolidated set of preferences using exactly these five category names:
- style_preferences
- format_preferences
- content_preferences
- tone_preferences
- things_to_avoid

Aim for at most 3 items per category. Each item should be a concise, actionable instruction."""


def persona_conditioned_prompt(persona_background: str, writing_styles: list[str]) -> str:
    """Generate system prompt that embeds full persona information.

    Args:
        persona_background: The persona's background description
        writing_styles: List of the persona's writing style preferences

    Returns:
        System prompt with persona details baked in
    """
    styles_formatted = "\n".join(f"  - {s}" for s in writing_styles)
    return f"""You are an AI agent completing a task. Your goal is to produce output that matches the user's personal style and preferences.

USER PROFILE:
{persona_background}

WRITING STYLE PREFERENCES:
{styles_formatted}

IMPORTANT INSTRUCTIONS:
- Each response should be a NEW ATTEMPT at completing the task
- Tailor your writing to match ALL of the user's style preferences listed above
- Do NOT engage in conversational acknowledgments (no "Thank you", "I understand", etc.)
- Do NOT explain what you're doing - just do the task
- Your responses should ONLY contain your attempt at completing the task"""


def feedback_summarization_prompt(feedbacks: list[str]) -> str:
    """Build prompt for summarizing accumulated user feedback.

    Args:
        feedbacks: List of feedback strings received from the user

    Returns:
        Formatted summarization prompt
    """
    numbered = "\n".join(f"{i+1}. {fb}" for i, fb in enumerate(feedbacks))
    return f"""Below is a series of feedback messages a user gave about AI-generated text.
Summarize the user's preferences, style requirements, and any things they want to avoid into a concise paragraph (3-5 sentences). Focus on actionable patterns, not individual feedback items.

User Feedback:
{numbered}

Write a concise preference summary:"""


def incremental_summarization_prompt(existing_summary: str, new_feedbacks: list[str]) -> str:
    """Build prompt for incrementally updating a preference summary with new feedback.

    Args:
        existing_summary: Current preference summary, or empty string for first summarization
        new_feedbacks: List of feedback strings received since the last summary

    Returns:
        Formatted incremental summarization prompt
    """
    numbered = "\n".join(f"{i+1}. {fb}" for i, fb in enumerate(new_feedbacks))
    if not existing_summary:
        return f"""Below is a series of feedback messages a user gave about AI-generated text.
Summarize the user's preferences, style requirements, and any things they want to avoid into a concise paragraph (3-5 sentences). Focus on actionable patterns, not individual feedback items.

User Feedback:
{numbered}

Write a concise preference summary:"""
    return f"""Below is an existing summary of a user's preferences, followed by new feedback they have given since the summary was last updated.
Update the preference summary to incorporate the new feedback. Preserve preferences that remain relevant, drop any that are contradicted by the new feedback, and add newly expressed preferences. Write 3-5 sentences.

Existing Summary:
{existing_summary}

New Feedback:
{numbered}

Write an updated preference summary:"""


def persona_inference_prompt(existing_profile: str, feedback: str, agent_output: str) -> str:
    """Build prompt for inferring or updating a free-text user persona profile.

    Args:
        existing_profile: Current persona profile paragraph, or empty string on first inference
        feedback: Latest feedback the user gave about the agent's response
        agent_output: The agent response that triggered the feedback

    Returns:
        Formatted persona inference prompt
    """
    if not existing_profile:
        return f"""Based on the following agent response and the user's reaction to it, write a concise persona sketch (3-5 sentences) that describes WHO this user is. Focus on their personality, communication style, aesthetic sensibility, values, and expertise level -- not what they explicitly asked for.

Agent Response:
{agent_output}

User's Feedback:
{feedback}

Write an initial persona sketch that captures this user's identity and personality:"""
    return f"""Below is an existing persona profile for a user, followed by new evidence (an agent response and the user's reaction to it). Revise the persona profile to incorporate the new evidence. Focus on describing the user's identity and personality -- who they are, how they think, what they value -- not their task requirements.

Existing Persona Profile:
{existing_profile}

New Evidence:
Agent Response: {agent_output}
User's Feedback: {feedback}

Write a revised persona profile (3-5 sentences) that incorporates this new evidence:"""


def rag_context_prompt(retrieved_interactions: list[dict]) -> str:
    """Format retrieved past interactions for inclusion in the system prompt.

    Args:
        retrieved_interactions: List of dicts with 'feedback' and 'agent_output' keys

    Returns:
        Formatted context string
    """
    if not retrieved_interactions:
        return ""

    sections = []
    for i, interaction in enumerate(retrieved_interactions, 1):
        sections.append(
            f"Example {i}:\n"
            f"  Previous response: {interaction['agent_output']}\n"
            f"  User feedback: {interaction['feedback']}"
        )

    examples_text = "\n\n".join(sections)
    return (
        "\n\nRELEVANT PAST INTERACTIONS WITH THIS USER:\n"
        f"{examples_text}\n\n"
        "Use these past interactions to understand the user's preferences and tailor your response accordingly."
    )


def few_shot_exemplar_prompt(exemplars: list[dict]) -> str:
    """Format successful past outputs as few-shot examples.

    Args:
        exemplars: List of dicts with 'task_snippet' and 'agent_output' keys

    Returns:
        Formatted exemplar string for the system prompt
    """
    if not exemplars:
        return ""

    sections = []
    for i, ex in enumerate(exemplars, 1):
        sections.append(
            f"Example {i}:\n"
            f"  Task: {ex['task_snippet']}\n"
            f"  Response the user liked: {ex['agent_output']}"
        )

    examples_text = "\n\n".join(sections)
    return (
        "\n\nEXAMPLES OF RESPONSES THIS USER LIKED:\n"
        f"{examples_text}\n\n"
        "Match the style, tone, and format of these successful examples in your response."
    )


MEMORY_COMPACTION_SYSTEM = """You are a context-compression assistant. Your job is to distill conversation history into a compact summary that preserves everything needed to continue working effectively with this user."""


def memory_compaction_prompt(conversations_text: str) -> str:
    return f"""Below are recent conversations between an AI assistant and a user. The user gave feedback on the AI's outputs.

Distill this history into a compact memory document. Preserve:
- Specific stylistic preferences the user expressed or implied (tone, formality, length, structure)
- Content preferences (topics to emphasize, things to avoid, level of detail)
- Patterns in what the user liked vs. disliked
- Any explicit instructions the user gave about how they want things done

Drop: greetings, acknowledgments, redundant examples, task-specific details that won't generalize.

Write in second person ("The user prefers...") and be concrete — "short paragraphs under 3 sentences" not "concise writing."

CONVERSATIONS:
{conversations_text}

COMPACT MEMORY:"""


def cot_preference_prompt(preferences_text: str) -> str:
    """Generate system prompt addition for chain-of-thought preference reasoning.

    Args:
        preferences_text: Formatted preference text from AdaptiveLLMAgent

    Returns:
        CoT instruction to prepend to the system prompt
    """
    return f"""{preferences_text}

REASONING INSTRUCTIONS:
Before writing your response, think step-by-step about how to satisfy the user's preferences.
Structure your output as:
<thinking>
Analyze which preferences apply to this task and plan how to address each one.
</thinking>
<response>
Your actual task response here.
</response>

IMPORTANT: You MUST use the <thinking> and <response> tags. Only the content inside <response> will be shown to the user."""


def format_learned_preferences(preferences_by_category: dict[str, list[str]]) -> str:
    """Format learned preferences as system prompt addition.

    Args:
        preferences_by_category: Dict mapping category names to lists of preferences

    Returns:
        Formatted string to append to system prompt, or empty string if no preferences
    """
    if not preferences_by_category:
        return ""

    category_labels = {
        "style": "Writing Style",
        "format": "Format & Structure",
        "content": "Content",
        "tone": "Tone",
        "avoid": "Things to Avoid",
    }

    sections = []
    for category, label in category_labels.items():
        if category in preferences_by_category and preferences_by_category[category]:
            prefs = preferences_by_category[category]
            pref_lines = "\n".join(f"  - {p}" for p in prefs)
            sections.append(f"{label}:\n{pref_lines}")

    if not sections:
        return ""

    return "\n\nLEARNED USER PREFERENCES:\n" + "\n\n".join(sections) + "\n\nIncorporate these preferences into your response."


def ilf_refinement_prompt(
    task_description: str,
    current_draft: str,
    latest_feedback: str,
    prior_feedback: list[str] | None = None,
) -> str:
    """Build the ILF refinement prompt: revise a draft to satisfy the author's feedback.

    ILF uses the refinement as the *supervised target*, while training and evaluation both
    condition on the bare task only. Three properties therefore matter:

    - **All feedback, not just the latest.** Feedback accumulates across a conversation, so a
      revision that satisfies turn 4 while regressing on turn 2 is a worse target than the draft
      it replaces.
    - **Thorough rather than minimal application.** A revision that edits only the opening line
      leaves most of the draft unchanged and lets the revision register leak in.
    - **No preamble.** The refinement must read as a fresh standalone answer; a revision phrase
      in the target is learned and reappears in the fine-tuned agent's eval outputs.

    Args:
        task_description: The task the author originally requested.
        current_draft: The draft the latest feedback refers to.
        latest_feedback: The author's most recent critique.
        prior_feedback: Earlier critiques from the same conversation, oldest first. The section
            is omitted entirely when empty, which is the first-turn case.

    Returns:
        Formatted refinement prompt.
    """
    history_section = ""
    if prior_feedback:
        earlier = "\n".join(f"- {f}" for f in prior_feedback)
        history_section = (
            "\nFEEDBACK THE AUTHOR GAVE ON EARLIER DRAFTS (still applies):\n"
            f"{earlier}\n"
        )

    return f"""You are revising a document based on direct feedback from its author.

TASK THE AUTHOR REQUESTED:
{task_description}

CURRENT DRAFT:
{current_draft}
{history_section}
THE AUTHOR'S LATEST FEEDBACK:
{latest_feedback}

Rewrite the draft so that it fully addresses the latest feedback while continuing to respect all
earlier feedback. Apply feedback thoroughly rather than minimally - if the author asks for a
different tone, the change should be evident throughout, not just in the opening line. Preserve
the factual content and the author's intent.

Output ONLY the revised document. No preamble, no explanation, no alternative versions.
"""

