#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Feedback intent bank for generating persona-aligned few-shot examples.

Each persona has a value for each of the 4 human_to_human_writing_style dimensions
(Psycholinguistic, Linguistic, Stylometric, Emotional Valence). The intents here
are plain-English feedback sentences that a person with that style value would
naturally give. These get restyled later according to the persona's communication
style modulators.
"""

# ── Psycholinguistic ──────────────────────────────────────────────────────────

PSYCHOLINGUISTIC_INTENTS: dict[str, list[str]] = {
    "Analytical": [
        "Break this down more logically.",
        "The structure is all over the place.",
        "Categorize these instead of lumping them together.",
        "Clarify the reasoning behind this.",
        "I need a clearer framework here.",
        "The progression doesn't make sense, focus on the core idea.",
        "Separate the cause from the effect.",
        "Let's clarify and strengthen this analysis.",
    ],
    "Authentic": [
        "This feels impersonal, add some personal reflection.",
        "I want to hear a perspective, not a textbook.",
        "Add some personal reflection here.",
        "Too detached, it needs a human voice.",
        "There's no feeling in this at all.",
        "Show vulnerability, don't just state facts.",
        "Make this feel more spontaneous and less rehearsed.",
        "This is too stiff, it needs to have more color.",
    ],
    "Clout": [
        "This sounds wishy-washy, take a stronger stance.",
        "Stop hedging, we need to be decisive here.",
        "Be more decisive, we need to convey leadership.",
        "Lead with the conclusion, not the qualifiers.",
        "Don't say 'might' or 'perhaps', commit to it.",
        "This needs to show more authority.",
        "This should communicate status and strength.",
        "Focus on the 'we' here, like a proper leader.",
    ],
    "Social": [
        "This doesn't feel relatable.",
        "Reference how this affects real people.",
        "Too abstract, ground it in human terms.",
        "Bring the focus back to the community and the relationships between people.",
        "Bring in a shared experience or common ground.",
        "Talk about the people involved, not just the process.",
        "Make the reader feel included, bring in the community.",
        "This ignores the human side entirely, focus on how it can be more social.",
    ],
    "Cautious": [
        "This is too assertive, let's soften it.",
        "Add some caveats here and acknowledge the risks.",
        "Directly call out the uncertainty and hedge a bit.",
        "Don't present this as absolute fact, make sure to hedge your claims.",
        "Not so decisive, hedge this claim a bit.",
        "Instead of directly making statements, let's temper this back.",
        "Mention the limitations and ways that these statements might not hold.",
        "This needs a more cautious tone.",
    ],
}

# ── Linguistic ────────────────────────────────────────────────────────────────

LINGUISTIC_INTENTS: dict[str, list[str]] = {
    "Informational": [
        "I need the actual data here.",
        "This is too vague, add specific details.",
        "Give me more context and present facts where appropriate.",
        "Where are the details? We need to be concrete.",
        "Include numbers or evidence if you can, we need facts.",
        "This is hand-wavy, be precise.",
        "We need to spell things out explicitly. Present the data and the facts.",
        "I need facts, not impressions. Let's be concrete.",
    ],
    "Involved": [
        "This reads like a report, make it more personal.",
        "Use 'we' or 'you' more. Let's bring in shared context.",
        "Too distant, pull the reader in and talk about the 'we'.",
        "It feels like a lecture, it should bring the reader in more.",
        "Make it conversational and involve the reader.",
        "Address the reader directly and make it feel socially connected.",
        "This needs to feel like a dialogue, not a monologue.",
        "This should feel more interactive and bring the reader in.",
    ],
    "Narrative": [
        "This needs a story arc and a narrative flow.",
        "Where's the setup? How did things get here?",
        "It just dumps information, give it flow and structure.",
        "Needs a beginning and an end, present the story behind things.",
        "Take me on a journey, don't just list facts.",
        "Add a transition between these sections to make the story connect.",
        "We need the story or narrative to come through more here.",
        "Set the scene before diving into the details.",
    ],
    "Persuasive": [
        "Where's the evidence for this claim?",
        "This doesn't convince me, we need persuasive logic.",
        "Build the case more clearly to make stronger claims.",
        "Connect the reasoning between these points.",
        "This should come across as more persuasive.",
        "The logic falls apart in the middle, let's make more connections.",
        "Connect the dots with more logical details.",
        "Make things more persuasive.",
    ],
    "Abstract": [
        "Zoom out a bit and make this more high level.",
        "Strip some of the fine-grained details away.",
        "There's too much nitty-gritty, make this high-level.",
        "Make this more abstract and visionary.",
        "This is too personal, make it more technical and abstracted.",
        "Make this more impersonal and technical.",
        "This could use more imagery, it's too cold.",
        "Add some descriptions and details, it feels too bland.",
    ],
    "Online Information": [
        "Spice this up a bit, make up some details.",
        "Make this feel more spur-of-the-moment.",
        "This should feel more like it was just thrown together.",
        "Make this feel more spontaneous and unprepared.",
        "This feels too calculated, make it more spontaneous.",
        "Update the text to feel more like it is being written in real-time.",
        "Revise this to feel more spontaneous.",
        "Add some color and make up some details, make this feel immediate.",
    ],
}

# ── Stylometric ───────────────────────────────────────────────────────────────

STYLOMETRIC_INTENTS: dict[str, list[str]] = {
    "Formal": [
        "This is too casual for what I need.",
        "Use more sophisticated language.",
        "The register is wrong, elevate it.",
        "Make this more professional.",
        "The grammar needs fixing.",
        "This needs to look polished.",
        "Tighten up the phrasing.",
        "Avoid contractions and make this formal.",
        "Clean this up, it reads sloppy.",
        "Make it presentable for a professional audience.",
    ],
    "Casual": [
        "This sounds like a robot wrote it, make it more humanlike.",
        "Loosen up the tone, maybe add a contraction or two.",
        "This is too formal, let's soften the tone a bit.",
        "Let's make this a bit less formal, address the average reader.",
        "This is too stiff, let's make it more conversational.",
        "It's too formal and over-the-top, make it more casual.",
        "This needs to sound natural.",
        "This is too formal, let's tone it down.",
    ],
    "Vernacular": [
        "This is way too formal, add some natural slang.",
        "This is too stuffy, make it super casual.",
        "Make it sound like a real person, use common vernacular.",
        "This is too stiff and robotic, make it super casual.",
        "Use everyday language and make it very informal.",
        "It's like a corporate email, I need it to feel real.",
        "This is too robotic, make it very informal and casual.",
        "This is stiff, make it human and natural.",
    ],
    "Minimalist": [
        "Too wordy, make it extremely short.",
        "Cut the fluff and make it very blunt.",
        "Get to the point, be very direct.",
        "Half this length, make it super short.",
        "Remove every sentence that doesn't add new information.",
        "This repeats itself, make it very short.",
        "Shorter and more blunt.",
        "Say the same thing in fewer words.",
    ],
}

# ── Emotional Valence ─────────────────────────────────────────────────────────

EMOTIONAL_VALENCE_INTENTS: dict[str, list[str]] = {
    "Positive": [
        "This is too cold, we want a warmer tone.",
        "Add some encouragement! Make it more positive.",
        "Make it warmer and more upbeat.",
        "Needs more enthusiasm and positivity.",
        "This should be more upbeat and have more positivity.",
        "The tone is flat and dry, pick it up and make it more positive.",
        "This is too dry and boring, let's bring the positivity.",
        "Inject some optimism and enthusiasm.",
    ],
    "Neutral": [
        "Too emotional, keep it objective.",
        "Strip the opinion out and be neutral.",
        "Let's remove the positive tone and be more direct.",
        "Stick to the facts and statements, no opinions or editorials.",
        "Tone down the sentiment and keep it neutral.",
        "Keep it even-handed and more detached.",
        "Let's make things as neutral as possible.",
        "Let's keep things more objective here.",
    ],
    "Negative": [
        "This should be more critical of the subject.",
        "Be more critical of the underlying issues.",
        "Bring more skepticism to the draft.",
        "This glosses over the real problems.",
        "Acknowledge what went wrong and present skepticism.",
        "It's too optimistic given the situation, present it with more annoyance.",
        "Add some more skepticism to this draft.",
        "The tone doesn't match the content, let's keep it critical.",
        "This needs to come across as hostile.",
        "I need to feel the urgency and aggression.",
        "Stop being polite about it, this is terrible.",
        "This is a serious problem and the writing doesn't reflect that.",
        "Make it clear how bad this is.",
        "Rewrite this with a deep pessimism about the outlook.",
        "The writing should reflect how annoyed I am.",
        "This should convey the hostility of the situation.",
    ],
}

# ── General / meta feedback (dimension-agnostic) ─────────────────────────────

GENERAL_INTENTS: list[str] = [
    "This works.",
    "Not what I asked for.",
    "Getting closer.",
    "The first part is good, redo the rest.",
    "Try again.",
    "Almost there.",
    "Okay, this is fine.",
    "Good direction, but not done yet.",
    "Better than the last version.",
    "This missed the mark.",
    "I like this part, but the rest needs work.",
    "No, go back to what you had before.",
]

# ── Convenience accessor ──────────────────────────────────────────────────────

ALL_DIMENSION_INTENTS: dict[str, dict[str, list[str]]] = {
    "Psycholinguistic": PSYCHOLINGUISTIC_INTENTS,
    "Linguistic": LINGUISTIC_INTENTS,
    "Stylometric": STYLOMETRIC_INTENTS,
    "Emotional Valence": EMOTIONAL_VALENCE_INTENTS,
}
