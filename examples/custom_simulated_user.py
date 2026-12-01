#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Example: add new simulated users.

custom_personas.json defines two personas. A persona needs a name and, under "_metadata":

- writing_style_values: one style per axis (Linguistic, Psycholinguistic, Stylometric, Emotional
  Valence), from STYLE_OPTIONS in persona_align/style_taxonomy.py. The satisfaction judge scores
  each draft against these styles.
- style_degrees: "moderate" or "extreme" for each of those styles.
- communication_modulators: free-text habits that shape how the user phrases messages.

BriefEditor is a simulated user with its own feedback prompt. It subclasses ProxyHuman and
overrides _build_structured_cot_prompt(), which returns the prompt for the user's next message. The
reply must be JSON with "thought" and "message"; a message of "SATISFIED" ends the conversation.

Run it from the repository root with a model server:

    vllm serve Qwen/Qwen3-8B --port 8001 --generation-config vllm
    OPENAI_API_KEY=EMPTY python examples/custom_simulated_user.py \\
        --base-url http://localhost:8001/v1 --model Qwen/Qwen3-8B

New personas in the same format also work with the standard simulated user: point a config's
data.personas_file at the file (the tasks file must have a request for each persona).
"""
import argparse
from pathlib import Path

from persona_align.agents import get_agent
from persona_align.llm_utils import OpenAIBackend
from persona_align.metrics import MultiStyleJudge
from persona_align.proxy_humans import Persona, ProxyHuman
from persona_align.utils.batch_runner import BatchRunner

PERSONAS_FILE = Path(__file__).with_name("custom_personas.json")

FEEDBACK_PROMPT = """You are {name}. {background}
You asked an AI assistant to write something for you. You want the writing to be:
{styles}
When you write to the assistant, your habits are: {habits}.

Conversation so far:
{history}

Give the assistant one short piece of feedback on its latest draft, in your own voice. If the
draft already matches what you want, your message is exactly SATISFIED.
Respond with JSON: {{"thought": "<what you think of the draft>", "message": "<your message>"}}"""

TASKS = {
    "Rosa Delgado": "Write a short newsletter item reminding staff to double-check insulin doses.",
    "Sam Okafor": "write a post about the regular who orders the same jollof every saturday",
}


class BriefEditor(ProxyHuman):
    """A simulated user who gives one short note per draft."""

    def _build_structured_cot_prompt(self) -> str:
        speaker = {"user": "You", "assistant": "Assistant"}
        history = "\n\n".join(f"{speaker[m['role']]}: {m['content']}"
                              for m in self.current_messages if m["role"] != "system")
        return FEEDBACK_PROMPT.format(
            name=self.persona.name,
            background=self.persona.persona_background,
            styles="\n".join(f"- {s}" for s in self.persona.human_to_human_writing_styles),
            habits="; ".join(self.persona.communication_modulators.values()),
            history=history,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible server URL")
    parser.add_argument("--model", required=True, help="Model served at --base-url")
    args = parser.parse_args()

    backend = OpenAIBackend(model=args.model, base_url=args.base_url, system_role="system",
                            default_max_tokens=2048,
                            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    personas = Persona.load_all_from_file(PERSONAS_FILE)
    users = [BriefEditor(name, persona, backend, task_name="blog_writing")
             for name, persona in personas.items()]
    agent = get_agent("SummarizedFeedbackAgent", llm_backend=backend)

    runner = BatchRunner(agents=[agent] * len(users), proxy_humans=users, llm_backend=backend,
                         max_turns=3, satisfaction_judge=MultiStyleJudge(backend), verbose=False)
    result = runner.run(per_pair_tasks=[{"type": "blog_writing", "description": TASKS[u.name]}
                                        for u in users])
    print(f"{result['num_conversations']} conversations, avg {result['avg_turns']:.1f} turns")

    for user in users:
        print(f"\n=== {user.name}")
        for message in user.current_messages:
            speaker = user.name if message["role"] == "user" else "Agent"
            print(f"[{speaker}] {message['content'][:300]}")


if __name__ == "__main__":
    main()
