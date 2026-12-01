#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Example: add a new agent.

FeedbackMemoryAgent remembers the feedback each user gives and adds it to the system prompt of
that user's later tasks. A new agent subclasses LLMAgent and overrides three methods:

- prepare_messages(): builds the prompt for each turn. BatchRunner calls this method, not act().
- update(): receives the user's feedback after each turn.
- set_active_user(): BatchRunner calls it before each turn, so the agent can keep per-user state.

Run it from the repository root, after `unzip persona_align_data.zip` and with a model server:

    vllm serve Qwen/Qwen3-8B --port 8001 --generation-config vllm
    OPENAI_API_KEY=EMPTY python examples/custom_agent.py \\
        --base-url http://localhost:8001/v1 --model Qwen/Qwen3-8B

To run the agent with `python -m persona_align.cli.run`, move the class into persona_align/agents/,
import it in persona_align/agents/__init__.py, and add its name to LLM_AGENTS in
persona_align/cli/config.py.
"""
import argparse

from persona_align.agents import register_agent
from persona_align.agents.llm_agent import LLMAgent
from persona_align.cli.helpers import load_tasks_file, run_phase, select_personas
from persona_align.llm_utils import OpenAIBackend
from persona_align.metrics import MultiStyleJudge
from persona_align.proxy_humans import Persona


@register_agent
class FeedbackMemoryAgent(LLMAgent):
    """Adds each user's earlier feedback to the system prompt."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(name="FeedbackMemoryAgent", **kwargs)
        self.feedback_by_user: dict[str, list[str]] = {}
        self.active_user = ""

    def set_active_user(self, user_id: str) -> None:
        self.active_user = user_id

    def update(self, feedback: str, reward: float | None = None,
               metadata: dict[str, object] | None = None) -> None:
        if feedback.strip().upper() != "SATISFIED":
            self.feedback_by_user.setdefault(self.active_user, []).append(feedback)

    def prepare_messages(self, conversation_history: list[dict[str, str]]) -> list[dict[str, str]]:
        messages = super().prepare_messages(conversation_history)
        notes = self.feedback_by_user.get(self.active_user)
        if notes:
            memory = "\n".join(f"- {note}" for note in notes)
            messages[0] = {"role": "system", "content": messages[0]["content"]
                           + f"\n\nFEEDBACK THIS USER GAVE ON EARLIER TASKS:\n{memory}"}
        return messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible server URL")
    parser.add_argument("--model", required=True, help="Model served at --base-url")
    args = parser.parse_args()

    # One server plays the agent, the simulated user, and the satisfaction judge.
    backend = OpenAIBackend(model=args.model, base_url=args.base_url, system_role="system",
                            default_max_tokens=2048,
                            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    personas = select_personas(Persona.load_all_from_file("data/personas.json"), 0, 2)
    tasks = load_tasks_file("data/blog_tasks.json")  # persona name -> that persona's requests
    agent = FeedbackMemoryAgent(llm_backend=backend)
    judge = MultiStyleJudge(backend)
    out = "output/examples/custom_agent"

    # Two training tasks with feedback, then one held-out task with a single attempt.
    for i in range(2):
        run_phase(f"train_{i}", agent, personas, backend, {n: tasks[n][i] for n in personas},
                  max_turns=3, output_dir=out, task_type="blog_writing",
                  satisfaction_judge=judge)
    run_phase("eval", agent, personas, backend, {n: tasks[n][2] for n in personas},
              max_turns=1, output_dir=out, task_type="blog_writing",
              satisfaction_judge=judge, enable_learning=False)

    for name, notes in agent.feedback_by_user.items():
        print(f"\n{name} feedback the agent remembered:", *notes, sep="\n  - ")


if __name__ == "__main__":
    main()
