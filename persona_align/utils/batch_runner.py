#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Batch Runner - Synchronous batch processing for multiple persona conversations.
"""
from datetime import datetime
from pathlib import Path
import time

from ..agents import BaseAgent
from ..proxy_humans import BaseProxyHuman
from ..llm_utils import LLMBackend
from ..dataset_utils import ConversationCache, TrainingDataset
from ..metrics.proxy_human_metrics import MultiStyleJudge, parse_multi_scores
from ..style_taxonomy import STYLE_OPTIONS, NO_DEGREE_STYLES
from ..prompts import multi_style_scoring_prompt
from .checkpoint_manager import CheckpointManager
from .conversation_state import ConversationState
from .batch_helpers import (
    HasGenerationParams,
    SupportsActiveUserPersona,
    SupportsLoRA,
    SupportsTaskPrompt,
    flatten_msg_lists,
    compute_results,
    SupportsTaskType,
    set_active_user_if_supported,
)


class BatchRunner:
    """Runs multiple conversations in parallel using batched LLM inference."""

    def __init__(
        self,
        agents: list[BaseAgent],
        proxy_humans: list[BaseProxyHuman],
        llm_backend: LLMBackend,
        max_turns: int = 10,
        satisfaction_threshold: float | None = None,
        enable_logging: bool = True,
        enable_learning: bool = True,
        enable_checkpointing: bool = False,
        checkpoint_dir: Path | None = None,
        checkpoint_interval: int = 1,
        verbose: bool = True,
        satisfaction_judge: MultiStyleJudge | None = None,
        scoring_backend: LLMBackend | None = None,
    ):
        if len(agents) != len(proxy_humans):
            raise ValueError(
                f"agents and proxy_humans must have same length, "
                f"got {len(agents)} agents and {len(proxy_humans)} proxy_humans"
            )
        self.agents = agents
        self.proxy_humans = proxy_humans
        self.llm_backend = llm_backend
        self.scoring_backend = scoring_backend or llm_backend
        self.max_turns = max_turns
        self.satisfaction_threshold = satisfaction_threshold
        self.enable_logging = enable_logging
        self.enable_learning = enable_learning
        self.verbose = verbose
        self.satisfaction_judge = satisfaction_judge
        self.dataset = TrainingDataset() if enable_logging else None
        if enable_checkpointing:
            checkpoint_dir = checkpoint_dir or Path("./checkpoints")
            self.checkpoint_manager = CheckpointManager(checkpoint_dir)
            self.checkpoint_interval = checkpoint_interval
        else:
            self.checkpoint_manager = None

    def run(
        self,
        tasks: list[dict[str, object]] | None = None,
        per_pair_tasks: list[dict[str, object]] | None = None,
        initial_agent_response: str | None = None,
    ) -> dict[str, object]:
        """Run all conversations in batch."""
        if (tasks is None) == (per_pair_tasks is None):
            raise ValueError("Exactly one of tasks or per_pair_tasks must be provided")
        start_time = time.time()
        if per_pair_tasks is not None:
            if len(per_pair_tasks) != len(self.agents):
                raise ValueError(
                    f"per_pair_tasks ({len(per_pair_tasks)}) must match "
                    f"agents ({len(self.agents)})"
                )
            num_convos = len(per_pair_tasks)
        else:
            num_convos = len(self.agents) * len(tasks)
        if self.verbose:
            print("=" * 80)
            print(f"Starting batch: {num_convos} conversations, max {self.max_turns} turns")
            print("=" * 80)

        conversation_states = self._initialize_conversations(tasks, per_pair_tasks)

        # Log initial user task message to each conversation's logger
        for state in conversation_states:
            if state.logger and state.conversation_history:
                first_msg = state.conversation_history[0]
                if first_msg["role"] == "user":
                    state.logger.add_user_feedback(
                        content=first_msg["content"], scores=None,
                        metadata={"turn": 0, "type": "initial_task"},
                    )

        # Initial agent turn: just generate responses, defer satisfaction scoring
        self._run_agent_generation(conversation_states,
                                   [i for i, s in enumerate(conversation_states) if not s.is_done],
                                   injected_response=initial_agent_response)

        # Save the agent's system prompt into the conversation logger
        for state in conversation_states:
            if state.logger and state.system_prompt is not None:
                state.logger.additional_context = {
                    "agent_system_prompt": state.system_prompt,
                }

        effective_max = self.max_turns - 1
        turn = 0
        while turn < effective_max:
            active_indices = [i for i, state in enumerate(conversation_states) if not state.is_done]
            if not active_indices:
                if self.verbose:
                    print("All conversations completed")
                break
            if self.verbose:
                print(f"--- Turn {turn + 2}/{self.max_turns} ---")
                print(f"Active conversations: {len(active_indices)}/{len(conversation_states)}")
            turn_start = time.time()
            self._step_batch(conversation_states, active_indices)
            if self.verbose:
                print(f"  Turn wall time: {time.time() - turn_start:.1f}s")
            if self.checkpoint_manager and (turn + 1) % self.checkpoint_interval == 0:
                self.checkpoint_manager.save_checkpoint(
                    turn=turn + 1, conversation_states=conversation_states,
                    config={
                        'num_agents': len(self.agents),
                        'max_turns': self.max_turns,
                        'satisfaction_threshold': self.satisfaction_threshold,
                    },
                    metadata={"active": len(active_indices),
                              "completed": len(conversation_states) - len(active_indices)},
                )
            turn += 1

        # Final satisfaction scoring for last agent outputs
        final_indices = [i for i in range(len(conversation_states))
                         if conversation_states[i].conversation_history]
        final_sat_scores = self._run_satisfaction_scoring(conversation_states, final_indices)

        # Build agent response map for logging
        final_agent_responses: dict[int, str] = {}
        for idx in final_indices:
            for msg in reversed(conversation_states[idx].conversation_history):
                if msg["role"] == "assistant":
                    final_agent_responses[idx] = msg["content"]
                    break
        self._apply_satisfaction(conversation_states, final_sat_scores, final_agent_responses)

        total_time = time.time() - start_time
        result = compute_results(conversation_states, total_time, self.dataset, self.verbose)
        if self.verbose:
            print("=" * 80)
            print(f"Done: {result['num_conversations']} convos, "
                  f"avg {result['avg_turns']:.1f} turns, {total_time:.1f}s")
            print("=" * 80)
        return result

    def _initialize_conversations(
        self,
        tasks: list[dict[str, object]] | None = None,
        per_pair_tasks: list[dict[str, object]] | None = None,
    ) -> list[ConversationState]:
        """Initialize conversation states for this batch of tasks."""
        if per_pair_tasks is not None:
            pairs_and_tasks = [
                (agent, proxy_human, task)
                for (agent, proxy_human), task
                in zip(zip(self.agents, self.proxy_humans), per_pair_tasks)
            ]
        else:
            pairs_and_tasks = [
                (agent, proxy_human, task)
                for agent, proxy_human in zip(self.agents, self.proxy_humans)
                for task in tasks
            ]
        conversation_states: list[ConversationState] = []
        for agent, proxy_human, task in pairs_and_tasks:
                user_id = str(proxy_human.persona._data.get('persona_id', proxy_human.name))
                if isinstance(agent, SupportsActiveUserPersona):
                    agent.set_active_user_persona(user_id, proxy_human.persona.to_dict())
                else:
                    set_active_user_if_supported(agent, user_id)
                proxy_human.reset_conversation()
                agent.reset()
                logger = None
                if self.enable_logging:
                    logger = ConversationCache(
                        task_name=task["type"],
                        task_description=task["description"],
                        agent_name=agent.name,
                        persona=proxy_human.persona.to_dict(),
                        preferences=proxy_human.persona.human_to_human_writing_styles,
                    )
                state = ConversationState(
                    task=task, proxy_human=proxy_human, agent=agent,
                    user_id=str(proxy_human.persona._data.get('persona_id', proxy_human.name)),
                    logger=logger,
                )
                state.conversation_history.append({
                    "role": "user", "content": task["description"],
                    "timestamp": datetime.now().isoformat(),
                })
                proxy_human.listen(task["description"], source="user")
                conversation_states.append(state)
        return conversation_states

    def _run_agent_generation(
        self,
        conversation_states: list[ConversationState],
        active_indices: list[int],
        injected_response: str | None = None,
    ) -> dict[int, str]:
        """Generate agent responses only (no scoring).

        Returns mapping of idx -> agent response text.
        """
        if not active_indices:
            return {}

        conv_agent_responses: dict[int, str] = {}
        if injected_response is not None:
            for idx in active_indices:
                state = conversation_states[idx]
                conv_agent_responses[idx] = injected_response
                state.conversation_history.append({
                    "role": "assistant", "content": injected_response,
                    "timestamp": datetime.now().isoformat(),
                })
                state.proxy_human.listen(injected_response, source="agent")
        else:
            all_messages = []
            for idx in active_indices:
                state = conversation_states[idx]
                set_active_user_if_supported(state.agent, state.user_id)
                if isinstance(state.agent, SupportsTaskPrompt):
                    state.agent.set_task_prompt(str(state.task["description"]))
                if isinstance(state.agent, SupportsTaskType):
                    # Task type only. Descriptions carry the target style and would
                    # leak it into a prompt whose job is to rate that style.
                    state.agent.set_task_type(str(state.task["type"]))
                messages = state.agent.prepare_messages(state.conversation_history)
                # Record the system prompt this response was generated under.
                # A shared agent overwrites its own task prompt on every state,
                # so the learning step cannot recover it from the agent later.
                state.system_prompt = next(
                    (m["content"] for m in messages if m["role"] == "system"), None,
                )
                all_messages.append(messages)

            first_agent = conversation_states[active_indices[0]].agent
            gen_kwargs: dict[str, object] = {}
            if isinstance(first_agent, HasGenerationParams):
                if first_agent.max_tokens is not None:
                    gen_kwargs["max_tokens"] = first_agent.max_tokens
                gen_kwargs["temperature"] = first_agent.temperature

            if isinstance(first_agent, SupportsLoRA):
                lora_requests = []
                for idx in active_indices:
                    set_active_user_if_supported(conversation_states[idx].agent, conversation_states[idx].user_id)
                    lora_requests.append(conversation_states[idx].agent.get_lora_request())
                gen_kwargs["lora_request"] = lora_requests

            responses = self.llm_backend.send_batch(
                batch_messages=all_messages, **gen_kwargs,
            )
            for idx, response in zip(active_indices, responses):
                state = conversation_states[idx]
                set_active_user_if_supported(state.agent, state.user_id)
                agent_response = state.agent.postprocess_response(response["content"])
                conv_agent_responses[idx] = agent_response
                state.conversation_history.append({
                    "role": "assistant", "content": agent_response,
                    "timestamp": datetime.now().isoformat(),
                })
                state.proxy_human.listen(agent_response, source="agent")

        return conv_agent_responses

    def _run_satisfaction_scoring(
        self,
        conversation_states: list[ConversationState],
        active_indices: list[int],
    ) -> dict[int, dict[str, object] | None]:
        """Run satisfaction judge scoring as a standalone batch.

        Returns mapping of idx -> judge result dict.
        """
        satisfaction_scores: dict[int, dict[str, object] | None] = {
            idx: None for idx in active_indices
        }
        if self.satisfaction_judge is None or not active_indices:
            return satisfaction_scores

        # Find last agent response for each conversation
        agent_responses: dict[int, str] = {}
        for idx in active_indices:
            for msg in reversed(conversation_states[idx].conversation_history):
                if msg["role"] == "assistant":
                    agent_responses[idx] = msg["content"]
                    break

        scorable = [idx for idx in active_indices if idx in agent_responses]
        if not scorable:
            return satisfaction_scores

        sat_results = self.satisfaction_judge.evaluate_response_batch([
            {
                "response": agent_responses[idx],
                "preferences": conversation_states[idx].proxy_human.persona.human_to_human_writing_styles,
                "persona": conversation_states[idx].proxy_human.persona.to_dict(),
            }
            for idx in scorable
        ])
        for idx, r in zip(scorable, sat_results):
            satisfaction_scores[idx] = {
                "satisfaction_score": r.get("score"),
                "satisfaction_confidence": r.get("confidence"),
                "satisfaction_reasoning": r.get("reasoning"),
                "satisfaction_justification": r.get("justification"),
                "style_scores": r["style_scores"],
            }
        if self.verbose:
            scores = [r.get("score", 0) for r in sat_results]
            mean_s = sum(scores) / len(scores)
            print(f"  [Satisfaction] n={len(scores)} mean={mean_s:.1f} "
                  f"min={min(scores):.1f} max={max(scores):.1f}")

        return satisfaction_scores

    def _apply_satisfaction(
        self,
        conversation_states: list[ConversationState],
        satisfaction_scores: dict[int, dict[str, object] | None],
        agent_responses: dict[int, str] | None = None,
    ) -> None:
        """Apply satisfaction results: set rewards, check done, log agent responses."""
        for idx, result in satisfaction_scores.items():
            state = conversation_states[idx]
            if result:
                mean_score = result["satisfaction_score"] or 0.0
                state.style_reward = mean_score
                state.final_satisfaction = mean_score / 10.0
                # Let the proxy human check the score against its own threshold
                if hasattr(state.proxy_human, 'apply_external_score'):
                    state.proxy_human.apply_external_score(mean_score)
            done = state.proxy_human.is_done() or state.agent.is_done()
            agent_scores: dict[str, object] | None = None
            if result:
                agent_scores = {f"judge_{k}": v for k, v in result.items()}
            if state.logger and agent_responses and idx in agent_responses:
                state.logger.add_agent_response(
                    content=agent_responses[idx], scores=agent_scores,
                    metadata={"turn": state.turn, "satisfaction": state.final_satisfaction},
                )
            if done:
                state.is_done = True

    def _update_style_steering(
        self,
        conversation_states: list[ConversationState],
        satisfaction_scores: dict[int, dict[str, object] | None],
    ) -> None:
        """Build per-axis assessment and pass to proxy human for next turn's feedback."""

        for idx, result in satisfaction_scores.items():
            if not result:
                continue
            state = conversation_states[idx]
            style_scores = result["style_scores"]
            meta = state.proxy_human.persona._data.get("_metadata", {})
            target_values = meta.get("writing_style_values", {})
            style_degrees = meta.get("style_degrees") or {}

            weak = []
            strong = []
            for axis, target_style in target_values.items():
                target_score = style_scores.get(target_style, 0.0)
                degree = style_degrees.get(target_style)

                # Find top competitor in same axis
                other_styles = [s for s in STYLE_OPTIONS.get(axis, {}) if s != target_style]
                competitor_scores = {s: style_scores.get(s, 0.0) for s in other_styles}
                top_competitor = max(competitor_scores, key=competitor_scores.get) if competitor_scores else None
                top_competitor_score = competitor_scores.get(top_competitor, 0.0) if top_competitor else 0.0

                # Check if target is in the right bucket for its degree
                if degree == "moderate":
                    in_right_bucket = 1.0 <= target_score <= 4.0
                elif degree == "extreme":
                    in_right_bucket = target_score >= 5.0
                elif target_style in NO_DEGREE_STYLES:
                    in_right_bucket = target_score >= 1.0
                else:
                    in_right_bucket = target_score >= 1.0

                # Weak if: wrong bucket OR competitor outscores target
                competitor_dominates = top_competitor is not None and top_competitor_score > target_score
                is_weak = not in_right_bucket or competitor_dominates

                if is_weak:
                    reasons = []
                    if not in_right_bucket:
                        expected = "1-4" if degree == "moderate" else "5-10" if degree == "extreme" else "≥1"
                        reasons.append(f"Scored {target_score:.0f}/10 but expected range is {expected}.")
                    if competitor_dominates:
                        reasons.append(f"The text reads more like {top_competitor}.")
                    weak.append({
                        "axis": axis,
                        "style": target_style,
                        "degree": degree or "n/a",
                        "score": target_score,
                        "reason": " ".join(reasons),
                        "competitor": top_competitor,
                        "competitor_score": top_competitor_score,
                    })
                else:
                    strong.append({
                        "axis": axis,
                        "style": target_style,
                        "score": target_score,
                    })

            assessment = {"weak": weak, "strong": strong} if weak else None
            if hasattr(state.proxy_human, "set_style_assessment"):
                state.proxy_human.set_style_assessment(assessment)

    def _step_batch(
        self,
        conversation_states: list[ConversationState],
        active_indices: list[int],
    ) -> None:
        """Step all active conversations through one full turn.

        Combines satisfaction scoring (deferred from previous agent output)
        with feedback generation into a single scoring_backend call using
        send_mixed_batch, cutting round-trips per turn from 3 to 2.
        """
        # ── Combined: satisfaction scoring + feedback generation ──
        # Both operate on the last agent output and can be prepared independently.
        # Satisfaction uses temp=0.3, plain text; feedback uses default temp, possibly structured.
        # send_mixed_batch sends them in one vLLM generate() call with per-prompt params.

        # Build satisfaction prompts (for last agent output)
        sat_indices: list[int] = []
        sat_messages: list[list[dict[str, object]]] = []
        agent_responses_for_logging: dict[int, str] = {}
        for idx in active_indices:
            state = conversation_states[idx]
            for msg in reversed(state.conversation_history):
                if msg["role"] == "assistant":
                    agent_responses_for_logging[idx] = msg["content"]
                    break
            if idx in agent_responses_for_logging and self.satisfaction_judge is not None:
                sat_indices.append(idx)
                sat_messages.append([{
                    "role": "user",
                    "content": multi_style_scoring_prompt(agent_responses_for_logging[idx]),
                }])

        # Build feedback prompts
        needs_feedback: list[int] = []
        feedback_messages_batch: list[list[dict[str, object]]] = []
        direct_feedback: dict[int, str] = {}
        for idx in active_indices:
            state = conversation_states[idx]
            fb_msgs = state.proxy_human.prepare_feedback_messages(state.task)
            if fb_msgs is not None:
                needs_feedback.append(idx)
                feedback_messages_batch.append(fb_msgs)
            elif state.proxy_human.has_quit():
                state.is_done = True
            else:
                direct_feedback[idx] = state.proxy_human.generate_response(
                    response_type="feedback", task_context=state.task,
                )

        # Send combined batch: [satisfaction prompts] + [feedback prompts]
        sat_results_raw: list[dict] = []
        fb_results_raw: list[dict] = []

        groups = []
        if sat_messages:
            groups.append({
                "batch_messages": sat_messages,
                "temperature": self.satisfaction_judge.temperature if self.satisfaction_judge else 0.3,
            })
        if feedback_messages_batch:
            groups.append({
                "batch_messages": feedback_messages_batch,
            })

        if groups:
            mixed_results = self.scoring_backend.send_mixed_batch(groups)
            group_idx = 0
            if sat_messages:
                sat_results_raw = mixed_results[group_idx]
                group_idx += 1
            if feedback_messages_batch:
                fb_results_raw = mixed_results[group_idx]

        # ── Apply satisfaction results ──
        if sat_results_raw:
            satisfaction_scores: dict[int, dict[str, object] | None] = {}
            for idx, raw in zip(sat_indices, sat_results_raw):
                style_scores = parse_multi_scores(raw["content"])

                state = conversation_states[idx]
                meta = state.proxy_human.persona._data.get("_metadata", {})
                target_style_values = meta.get("writing_style_values", {})
                style_degrees = meta.get("style_degrees") or {}
                if not target_style_values:
                    continue

                aggregate_score = self.satisfaction_judge._aggregate_score(
                    style_scores, target_style_values, style_degrees
                )
                satisfaction_scores[idx] = {
                    "satisfaction_score": aggregate_score,
                    "satisfaction_confidence": 0.0,
                    "satisfaction_reasoning": "",
                    "satisfaction_justification": "",
                    "style_scores": style_scores,
                }
            if self.verbose and satisfaction_scores:
                scores = [r["satisfaction_score"] for r in satisfaction_scores.values() if r]
                if scores:
                    mean_s = sum(scores) / len(scores)
                    print(f"  [Satisfaction] n={len(scores)} mean={mean_s:.1f} "
                          f"min={min(scores):.1f} max={max(scores):.1f}")
            self._apply_satisfaction(conversation_states, satisfaction_scores, agent_responses_for_logging)

            # Style steering: pass weak/strong axes to the proxy human for its next turn
            self._update_style_steering(conversation_states, satisfaction_scores)
        elif self.satisfaction_judge is not None:
            # No satisfaction prompts (shouldn't happen), but log agent responses
            for idx in active_indices:
                state = conversation_states[idx]
                if state.logger and idx in agent_responses_for_logging:
                    state.logger.add_agent_response(
                        content=agent_responses_for_logging[idx], scores=None,
                        metadata={"turn": state.turn},
                    )
        else:
            # No judge — just log agent responses
            for idx in active_indices:
                state = conversation_states[idx]
                if state.logger and idx in agent_responses_for_logging:
                    state.logger.add_agent_response(
                        content=agent_responses_for_logging[idx], scores=None,
                        metadata={"turn": state.turn},
                    )

        # ── Apply feedback ──
        pending: list[tuple[int, ConversationState, str]] = []
        for idx, fb_response in zip(needs_feedback, fb_results_raw):
            feedback = conversation_states[idx].proxy_human.parse_feedback_response(
                fb_response["content"],
            )
            pending.append((idx, conversation_states[idx], feedback))
        for idx, feedback in direct_feedback.items():
            pending.append((idx, conversation_states[idx], feedback))

        for idx, state, feedback in pending:
            state.conversation_history.append({
                "role": "user", "content": feedback,
                "timestamp": datetime.now().isoformat(),
            })
            state.proxy_human.listen(feedback, source="user")
            if state.logger:
                state.logger.add_user_feedback(content=feedback, scores=None)
            state.turn += 1
            # Check if proxy human signaled done (e.g. the noisy user quitting)
            if not state.is_done and state.proxy_human.is_done():
                state.is_done = True

        # ── Learning ──
        if self.enable_learning and pending:
            agent_groups: dict[int, list[tuple[ConversationState, str, str]]] = {}
            agent_map: dict[int, BaseAgent] = {}
            for idx, state, feedback in pending:
                last_agent_response = ""
                for msg in reversed(state.conversation_history[:-1]):
                    if msg["role"] == "assistant":
                        last_agent_response = msg["content"]
                        break
                key = id(state.agent)
                agent_groups.setdefault(key, []).append(
                    (state, last_agent_response, feedback),
                )
                agent_map[key] = state.agent
            for key, group in agent_groups.items():
                agent_map[key].update_batch([
                    {"feedback": fb, "agent_output": ar, "user_id": s.user_id,
                     "reward": s.style_reward if s.style_reward is not None else 0.0,
                     "system_prompt": s.system_prompt,
                     "conversation_history": list(s.conversation_history[:-2])}
                    for s, ar, fb in group
                ])

        # ── Agent generation (no scoring — deferred to next _step_batch) ──
        still_active = [
            idx for idx in active_indices
            if not conversation_states[idx].is_done
        ]
        self._run_agent_generation(conversation_states, still_active)
