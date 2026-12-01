<!--
For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
-->

# `persona_align.cli`: one benchmark run

`python -m persona_align.cli.run` runs one configuration (agent LLM, task file, seed) for a
list of agents. Experiments in the paper launch it through `python -m pipeline.run_experiment` and a
config in `configs/`; call it directly for one-off runs.

```bash
python -m persona_align.cli.run \
  --agent-backend vllm --agent-model Qwen/Qwen3.5-35B-A3B \
  --tasks-file data/blog_tasks.json \
  --personas-file data/personas.json \
  --num-personas 10 --seed 7777 --num-tasks 3 --num-eval-tasks 3 --max-turns 5 \
  --agents ZeroShotAgent InstructionFollowingAgent \
  --output-dir output/quick_test
```

`--list-agents` prints the registered agents.

## Phases

For each agent:

1. **Phase 1:** zero-shot evaluation on the held-out tasks.
2. **Phase 2:** `--num-tasks` training tasks, each up to `--max-turns` attempts with feedback from
   the simulated user.
3. **Phase 3:** evaluation on the same held-out tasks, one attempt each, no feedback. It runs
   inside the training loop at checkpoint rounds: round 1, every `--eval-every` rounds, and the
   last round, writing `phase3_eval/after_round_NNN/`.

Agents that do not learn (`ZeroShotAgent`, `InstructionFollowingAgent`, `BestOfNAgent`)
run phase 1 only; the judge reads their `phase1_zeroshot/` outputs.

Train/eval splits are randomized per seed but identical across agents within a seed.

## GPU allocation

When the fine-tuned agents run (`--hf-model`), vLLM serves the agent on GPUs
`0..tensor_parallel_size-1` and the HuggingFace trainer uses the rest. If vLLM takes every GPU,
the fine-tuned agents are skipped with a warning.

## Output

```
<output-dir>/
├── baselines_summary.json
├── <AgentName>/
│   ├── phase1_zeroshot/eval_000/        conversation JSONs
│   ├── phase2_training/round_000/
│   └── phase3_eval/after_round_NNN/eval_000/
└── ...
```

`pipeline/run_experiment.py` lays these out as
`<output_root>/<model>/<task>/seed_<s>/train_<n>/` and adds `experiment_config.json`.
