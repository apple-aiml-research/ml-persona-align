#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Example: add a new writing task.

A task type is a name plus one request per persona and topic. recipe_tasks.json adds recipe
writing for the first two personas in data/personas.json. Each topic maps a persona name to that
persona's request and notes, written in the persona's communication style:

    {"<topic>": {"<persona name>": {"request": "...", "notes": ["...", "..."]}}}

load_tasks_file() turns each entry into the text the agent receives: the request, then the notes
as "- " bullets. The task type ("recipe_writing") also reaches the simulated user's prompt, as the
document type "Recipe Writing".

Run it from the repository root, after `unzip persona_align_data.zip` and with a model server:

    vllm serve Qwen/Qwen3-8B --port 8001 --generation-config vllm
    OPENAI_API_KEY=EMPTY python examples/custom_task.py \\
        --base-url http://localhost:8001/v1 --model Qwen/Qwen3-8B

To run a new task type with `python -m persona_align.cli.run`, add a branch for its file name where
main() in persona_align/cli/run.py infers the task type from the tasks file name.
"""
import argparse
from pathlib import Path

from persona_align.agents import get_agent
from persona_align.cli.helpers import load_tasks_file, run_phase, select_personas
from persona_align.llm_utils import OpenAIBackend
from persona_align.metrics import MultiStyleJudge
from persona_align.proxy_humans import Persona

TASKS_FILE = Path(__file__).with_name("recipe_tasks.json")
TASK_TYPE = "recipe_writing"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible server URL")
    parser.add_argument("--model", required=True, help="Model served at --base-url")
    args = parser.parse_args()

    backend = OpenAIBackend(model=args.model, base_url=args.base_url, system_role="system",
                            default_max_tokens=2048,
                            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    personas = select_personas(Persona.load_all_from_file("data/personas.json"), 0, 2)
    tasks = load_tasks_file(TASKS_FILE)  # persona name -> that persona's recipe requests
    print("First task, as the agent receives it:\n" + tasks[next(iter(personas))][0] + "\n")

    agent = get_agent("SummarizedFeedbackAgent", llm_backend=backend)
    judge = MultiStyleJudge(backend)
    out = "output/examples/custom_task"

    # Two training tasks with feedback, then one held-out task with a single attempt.
    for i in range(2):
        run_phase(f"train_{i}", agent, personas, backend, {n: tasks[n][i] for n in personas},
                  max_turns=3, output_dir=out, task_type=TASK_TYPE, satisfaction_judge=judge)
    run_phase("eval", agent, personas, backend, {n: tasks[n][2] for n in personas},
              max_turns=1, output_dir=out, task_type=TASK_TYPE, satisfaction_judge=judge,
              enable_learning=False)
    print(f"Conversations saved under {out}/")


if __name__ == "__main__":
    main()
