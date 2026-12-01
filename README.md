<!--
For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
-->

# PersonaAlign

Code for [PersonaAlign: Persona-Driven Interactive Alignment Benchmark](https://openreview.net/forum?id=5CHcI4hZtd).

PersonaAlign benchmarks LLM personalization through multi-turn interaction with simulated users. Simulated users are run as an LLM conditioned on a persona (writing-style preferences, a communication style, and a background).
LLM agents can train or personalize to 1,000 simulated users over three writing tasks (product reviews, blogs, and about-me pages), engaging in multi-turn "write on my behalf" tasks.
After training, agents are evaluated in a one-shot setting (i.e., agents get one chance to write on a user's behalf, with no feedback) and all outputs are then judged by a pairwise ranking judge to choose the best personalization agent.

![PersonaAlign overview](figures/persona_align_overview.png)

*Sample interaction between a simulated user and an assistant. The simulated user is conditioned on the preferred writing styles, communication styles, and background and interacts with the Agent in a multi-turn dialogue during the **Learning from Feedback Phase**. In the **Pairwise Ranking Phase**, the simulated user ranks multiple agent responses to determine the final winner.*

## Repository layout

| Path | Contents |
|---|---|
| `persona_align/` | The benchmark: agents, simulated user, prompts, metrics, trainers |
| `persona_align/cli/` | `python -m persona_align.cli.run`: one (agent LLM, task, seed) run |
| `configs/` | The paper's experiments: `main.yaml` (§4), `noise.yaml` (App. C.1), `finetune.yaml` (App. D) |
| `pipeline/run_experiment.py` | Runs a config's grid and records the resolved config with each run |
| `pipeline/judge.py` | Pairwise judge over finished runs (prompt, run reading, and client in `judge_*.py`) |
| `pipeline/merge_orders.py` | Combines both presentation orders; a disagreement counts as a tie |
| `scripts/` | Persona generation |
| `docker/` | GPU image for the benchmark and the `vllm serve` endpoints |

## Methods

| Paper name | Class |
|---|---|
| ZS-Prompt | `ZeroShotAgent` |
| IF-Prompt | `InstructionFollowingAgent` |
| CC-Prompt | `ContextCompactingAgent` |
| RAG-Prompt | `RAGPersonalizationAgent` |
| Adaptive-Prompt | `AdaptiveLLMAgent` |
| SF-Prompt | `SummarizedFeedbackAgent` |
| CoT-Prompt | `ChainOfThoughtAdaptiveAgent` |
| IP-Prompt | `InferredPersonaAgent` |
| FSE-Prompt | `FewShotExemplarAgent` |
| BoN-Sample | `BestOfNAgent` |
| SFT-FT | `LoRAPersonalizationAgent` |
| DPO-FT | `DPOPersonalizationAgent` |
| SFT+DPO-FT | `SFTThenDPOPersonalizationAgent` |
| ILF-FT | `ILFAgent` |

## Results

![Pairwise win rate of the prompting methods, by task and by agent model](figures/results_by_model_task.png)

*Pairwise win rate (%) of the ten prompting methods, by writing task (left) and by agent model (right): Qwen3.5-35B-A3B, gemma-4-31B-it, Olmo-3.1-32B-Instruct, and Olmo-3-7B-Instruct.*

## Installation

```bash
python -m venv .venv
.venv/bin/pip install -e .              # benchmark runs: needs vLLM (Linux) and GPUs
.venv/bin/pip install -e ".[judge]"     # adds what the judge client needs
```

Tested with Python 3.11 or later.

## Data

The data ships in the repository as `persona_align_data.zip`:

```bash
unzip persona_align_data.zip
ls data/   # about_me_tasks.json  blog_tasks.json  personas.json  product_review_tasks.json
```

All four files cover the same 1,000 personas.

- `data/personas.json`: each persona's writing styles, communication style, and tiered preferences, which drive the simulated user and the judges.
- `data/blog_tasks.json`, `data/product_review_tasks.json`, `data/about_me_tasks.json`: each persona's request for every task seed (100 blog topics, 101 product types, 10 About Me requests), written from their [Nemotron-Personas-USA](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA) backstory and in their communication style. Blog and About Me requests carry three notes.

All data are licensed under the [CC-by-NC-ND](LICENSE_DATA) license.

## Get up and running

### 1. Serve the simulated user

The simulated user (`Qwen/Qwen3.5-122B-A10B`) runs as an OpenAI-compatible server. Start it with `vllm serve` on GPUs that the agent does not use, or on another machine:

```bash
vllm serve Qwen/Qwen3.5-122B-A10B --port 8001 --tensor-parallel-size 4 --generation-config vllm
export OPENAI_API_KEY=EMPTY   # the OpenAI client needs a value; vllm serve accepts any
```

`--generation-config vllm` keeps the server's sampling defaults. We use no-thinking and a max of 2048 tokens for each response.

The configs send the simulated user to `simulated_user.base_url` (`http://localhost:8001/v1`). Edit it if the server runs elsewhere. `docker/README.md` shows the same setup with Docker.

### 2. Run agents

```bash
python -m pipeline.run_experiment configs/main.yaml       # §4: 10 prompting methods x 4 LLMs x 3 tasks
python -m pipeline.run_experiment configs/noise.yaml      # App. C.1: noisy simulated user
python -m pipeline.run_experiment configs/finetune.yaml   # App. D: fine-tuned agents on OLMo-3-7B
```

In our experiments, prompt-based agents were given 3 training tasks, and fine-tuning agents were given 30 training tasks.

### 3. Pairwise judge

Assuming a judge model is running somewhere (i.e., `Qwen/Qwen3.5-122B-A10B` with `vllm serve`, as above), then judging is run as:

```bash
python -m pipeline.judge --exp-root output/main --host localhost --port 8001 \
    --both-orders --output pairwise.json
```

## Extending the benchmark

[`examples/`](examples) has three short, self-contained scripts showing how to add a new Agent, Task, or Simulated User.

* `examples/custom_agent.py` adds a custom agent that stores feedback.
* `examples/custom_task.py` adds a custom recipe writing task.
* `examples/custom_simulated_user.py` adds new personas and a new simulated user feedback prompt

## Tests

```bash
python -m pytest tests -m "not gpu"   # drop -m "not gpu" to include the GPU tests
```

## Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@inproceedings{mackraz2026personaalign,
  title     = {PersonaAlign: Persona-Driven Interactive Alignment Benchmark},
  author    = {Natalie Mackraz and Andrew Silva and Maartje Ter Hoeve and Aini Putkonen and
               Rik Koncel-Kedziorski and Barry-John Theobald and Katherine Metcalf},
  booktitle = {Workshop on Evaluation of Interactive Agents @ NeurIPS 2026},
  year      = {2026},
  url       = {https://openreview.net/forum?id=5CHcI4hZtd}
}
```

## License

Code for the benchmark is licensed under terms in our [LICENSE](LICENSE). 

Data are licensed under the [CC-by-NC-ND](LICENSE_DATA) license.

Third-party software this code uses is listed in
[ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS).
