<!--
For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
-->

# Docker

`docker/Dockerfile` builds one GPU image with the package and its pinned model stack. The
benchmark data is unzipped into `/app/data`. The same image runs the benchmark and serves the
simulated user and the judge with `vllm serve`.

Build from the repository root:

```bash
docker build -f docker/Dockerfile -t persona-align .
```

The image needs the NVIDIA Container Toolkit (`docker run --gpus ...`). The pinned torch wheel is a
CUDA 13.0 build, so the host needs an NVIDIA driver that supports CUDA 13 (tested on driver 580).

## Run an experiment

The simulated user is an OpenAI-compatible server. Start it on its own GPUs, then run the
experiment on the others. Both containers use the host network so the configs'
`base_url: http://localhost:8001/v1` reaches the server.

```bash
# Simulated user (Qwen3.5-122B-A10B needs several GPUs; set --tensor-parallel-size to match).
docker run -d --name simulated-user --gpus '"device=0,1,2,3"' --network host \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    persona-align \
    vllm serve Qwen/Qwen3.5-122B-A10B --port 8001 --tensor-parallel-size 4 \
    --generation-config vllm

# Experiment. Lower tensor-parallel-size in the config to fit the remaining GPUs.
docker run --rm --gpus '"device=4,5,6,7"' --network host \
    -e OPENAI_API_KEY=EMPTY \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    -v "$PWD/output:/app/output" \
    persona-align \
    python -m pipeline.run_experiment configs/main.yaml
```

`OPENAI_API_KEY` must be set for the OpenAI client; a `vllm serve` endpoint started without
`--api-key` accepts any value. Mount `output/` to keep the results.

To run the simulator on a different machine, edit `simulated_user.base_url` in the config.
