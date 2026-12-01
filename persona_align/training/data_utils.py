#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Training examples for the fine-tuned agents: SFT examples, DPO preference pairs, and the rule
that turns one task's scored attempts into a DPO pair.
"""
from dataclasses import dataclass


@dataclass
class SFTExample:
    """A single supervised fine-tuning example.

    Attributes:
        prompt: One-shot prompt the completion is conditioned on: the system
            message followed by the initial task request.
        completion: The assistant turn content.
        user_id: Identifier for the user this example belongs to.
        score: Score associated with this assistant turn (if available).
    """
    prompt: list[dict]
    completion: str
    user_id: str
    score: float | None = None


@dataclass
class DPOPair:
    """A preference pair for DPO training.

    Attributes:
        prompt: One-shot prompt both completions are conditioned on.
        chosen: Higher-scored assistant completion.
        rejected: Lower-scored assistant completion.
        user_id: Identifier for the user.
        chosen_score: Score of the chosen completion.
        rejected_score: Score of the rejected completion.
    """
    prompt: list[dict]
    chosen: str
    rejected: str
    user_id: str
    chosen_score: float
    rejected_score: float


def select_dpo_pair(
    attempts: list[tuple[list[dict], str, float]],
    min_score_gap: float,
    min_chosen_mean_fraction: float,
) -> list[tuple[str, float, str, float]]:
    """Pair the best- and worst-scoring attempt at one task (paper Appendix D).

    Args:
        attempts: (prompt, content, score) for every attempt at one task.
        min_score_gap: Minimum score difference between the two, on the 0-10 judge scale.
        min_chosen_mean_fraction: The chosen attempt must be at least this fraction of the
            mean attempt length for the task, so a very short output is never the target.

    Returns:
        ``[(rejected, rejected_score, chosen, chosen_score)]``, or ``[]`` when the attempts do
        not form a pair.
    """
    if len(attempts) < 2:
        return []
    best = max(attempts, key=lambda a: a[2])
    worst = min(attempts, key=lambda a: a[2])
    if best[2] - worst[2] < min_score_gap:
        return []
    mean_words = sum(len(a[1].split()) for a in attempts) / len(attempts)
    if len(best[1].split()) < min_chosen_mean_fraction * mean_words:
        return []
    return [(worst[1], worst[2], best[1], best[2])]
