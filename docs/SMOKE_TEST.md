# GPU smoke test

Checks whether the planned serving stack runs on the target laptop (Windows + WSL2,
RTX 4050 ~6 GB VRAM) **before** we build anything on top of it:

| Step | Checks | If it fails |
|---|---|---|
| 0. Preflight | Docker, `nvidia-smi`, driver version, disk, ports | Install/update the missing piece |
| 1. GPU in Docker | A container with `--gpus all` sees the GPU | Update Docker Desktop + NVIDIA driver, `wsl --shutdown` |
| 2. vLLM | `Qwen2.5-3B-Instruct-AWQ` loads, reports its KV-cache size, answers a request | Smaller context / model, or Ollama fallback |
| 3. TEI | `bge-small-en-v1.5` loads **next to** vLLM, answers a request | Less VRAM for vLLM, or TEI on CPU |
| 4. Soak | 20 min of mixed load: generation at concurrency 1→2→4→8 + embeddings at 10/s; logs latency, VRAM, GPU clock, temperature | Reported in the summary |

Total time: ~30 min, plus the first-time downloads (~15 GB of images and models).

## Before running

- **Docker Desktop** with the WSL2 backend, and *Settings → Resources → WSL integration*
  enabled for your distro.
- A recent **NVIDIA Windows driver** (it provides `nvidia-smi` inside WSL). The default vLLM
  image is built on CUDA 13, which needs driver **580 or newer**.
- Clone the repo **inside WSL** (e.g. `~/thesis-sandbox`), not under `/mnt/c/...`.
- ~30 GB of free disk.
- Laptop **plugged in**, power mode set to best performance, other GPU-heavy apps closed.

## Run

```bash
cd ~/thesis-sandbox
```

```bash
./scripts/smoke_test.sh
```

Everything is configurable with environment variables (see the top of
`scripts/smoke_test.sh`). Common retries:

```bash
MAX_LEN=2048 ./scripts/smoke_test.sh
```

```bash
LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct-AWQ ./scripts/smoke_test.sh
```

```bash
TEI_IMAGE=ghcr.io/huggingface/text-embeddings-inference:cpu-1.9.4 ./scripts/smoke_test.sh
```

`KEEP=1` leaves the containers running afterwards so you can poke at them.

## What to send back

Everything lands in `results/smoke/<timestamp>/`:

| File | Content |
|---|---|
| `errors.txt` | **Read this first if it fails**: numbered list of every error and warning with what to try, error lines pulled from the server logs, and failed soak requests grouped by type |
| `summary.txt` | Step-by-step result, hints on failure, soak tables |
| `summary.json` | Soak numbers: latency percentiles per concurrency, tokens/s, embedding latency, max VRAM, temperature, clock range |
| `vllm.log`, `tei.log` | Server logs (KV-cache size, errors) |
| `requests.csv`, `gpu.csv` | Raw per-request and per-sample data |
| `environment.txt`, `config.env` | Driver, Docker version, settings used |

Commit and push the folder, or paste `errors.txt` (on failure) / `summary.txt` (on success).
The error report is written even if the script crashes or you press Ctrl+C, and it is printed at the end of the run.

## What we learn from it

- Whether vLLM + TEI fit together in 6 GB, and how many concurrent requests the KV cache allows.
- Real latency vs concurrency curves — a first rough version of the mock's calibration data.
- Embedding latency while generation is running (GPU contention).
- Whether the GPU clock drops over 20 minutes (thermal/power limits), which matters for
  multi-hour unattended runs.
