# gBench (`google-deepmind/gbench`) Operator Reference

Distilled from upstream [`google-deepmind/gbench`](https://github.com/google-deepmind/gbench) (`docs/cli-reference.md`, `docs/remote-endpoints.md`, `docs/golden-set.md`, `docs/results.md`, and `docs/evals/*.md`).

## Remote Endpoint Mode (Apple Mac Studio `llama-server`)
gBench works with any OpenAI-compatible `/v1` server via `--remote-endpoint` without requiring local CUDA GPUs:
- **Required flags with `--remote-endpoint`**:
  - `--remote-endpoint http://127.0.0.1:8000/v1` (normalized once to end in `/v1`)
  - `--tokenizer <hf_id>` (e.g. `ornith-ai/Ornith-1.5-35B-A3B`) — required so gBench can count prompt tokens and verify chat-template leak checks locally.
  - `--models <model_id>` — matched against `/v1/models`. If the local server serves a different model string (e.g. a `.gguf` filename), pass `--served-model-id <exact_id_from_/v1/models>`.
- **Flags refused with `--remote-endpoint`**: `--throughput-only`, `--num-gpus`, `--tool-call-parser`, `--reasoning-parser`, `--vllm-serve-args`.

## Core Benchmark Pillars & Exact CLI Patterns

### 1. Preflight Check (Run Before Long Sweeps — Zero Model Calls)
Verifies prerequisites, required local Docker images, `GEMINI_API_KEY` (for judged/search suites), free disk (`GBENCH_PREFLIGHT_MIN_DISK_GB`), Docker daemon, and `/v1/models` reachability:
```bash
gbench --preflight \
  --models "$MODEL_ID" \
  --tokenizer ornith-ai/Ornith-1.5-35B-A3B \
  --remote-endpoint http://127.0.0.1:8000/v1 \
  --evals-only --evals mcp_atlas gorilla_apibench t_eval \
  --max-output-tokens 2048
```
Exits `2` on any FAIL with an actionable PASS/FAIL table.

### 2. Serving Performance Campaign (`--campaign agentic` or `--personal`)
```bash
# Agentic serving performance (skip multi-hour stress certification sweep on local Mac Studio)
gbench --models "$MODEL_ID" \
  --tokenizer ornith-ai/Ornith-1.5-35B-A3B \
  --remote-endpoint http://127.0.0.1:8000/v1 \
  --serving-only --campaign agentic --no-stress-test \
  --results-dir results/pi/baseline_campaign

# Alternative for quick single-stream Mac Studio decode tok/s & TTFT (incompatible with --campaign):
gbench --models "$MODEL_ID" \
  --tokenizer ornith-ai/Ornith-1.5-35B-A3B \
  --remote-endpoint http://127.0.0.1:8000/v1 \
  --personal \
  --results-dir results/pi/baseline_personal
```

### 3. Golden Set Deterministic Capability Smoke Tests (`--golden-only`)
**Important:** Golden Set is selected with `--golden-only` (or `--golden`), **not** `--evals golden_set`.
Runs 16 deterministic checks (`code_canonical`, `function_call_single`, `structured_json`, `template_multi_turn` + twin, `template_tool_response` + twin, etc.) that cleanly separate broken chat templates from weak model weights:
```bash
gbench --models "$MODEL_ID" \
  --tokenizer ornith-ai/Ornith-1.5-35B-A3B \
  --remote-endpoint http://127.0.0.1:8000/v1 \
  --golden-only \
  --results-dir results/pi/baseline_golden
```

### 4. Academic & Tool-Use Eval Suites (`--evals-only --evals ...`)
**Important:** Eval runs **fail fast** unless `--max-output-tokens` is explicitly set. Always pass `--evals-only` when running eval suites so gBench doesn't also launch full serving/throughput sweeps.
```bash
gbench --models "$MODEL_ID" \
  --tokenizer ornith-ai/Ornith-1.5-35B-A3B \
  --remote-endpoint http://127.0.0.1:8000/v1 \
  --evals-only \
  --evals gorilla_apibench t_eval mcp_atlas \
  --max-output-tokens 2048 \
  --sandboxes 2 \
  --results-dir results/pi/baseline_evals
```

### Key Eval Flags
- `--eval-thinking` (alias `--thinking`): Off by default. When off, gBench samples at `temperature=0.0` and disables thinking; when on, samples at `temperature=1.0` and sends `chat_template_kwargs.enable_thinking=true`. Keep **off** for `pi` (`reasoning_policy: disabled`).
- `--eval-limit N` (alias `--limit`): Draws a stratified seeded subset of `N` total samples per suite (fast smoke comparison). Omit for full suites.
- `--sandboxes N`: Caps concurrent Docker containers (`terminal_bench`, `mcp_atlas`, SWE suites). Use `--sandboxes 2` on 64GB Mac Studio.
- `--skip-existing`: Resumes interrupted sweeps only when `canonical_sync`, `run_shape`, and `scaffold_id` match identically.
- `--calibrate`: Inspects host CPU/RAM and Docker bridge network pools before running containerized suites.
- `--list evals`: Lists all 86+ available suites and which ones send native `[tools]`.

## Suite-Specific Prerequisites
| Suite | Scoring / Infra | Requirements |
| :--- | :--- | :--- |
| `golden_set` (`--golden-only`) | Deterministic local Python checks (16 cases, incl. chat-template sensitivity pairs) | None beyond `/v1` endpoint + `--tokenizer` |
| `gorilla_apibench` | Deterministic tree-sitter AST eval across TorchHub, HF, TFHub (0-shot + retrievers) | None (downloads pinned dataset to `~/.cache/gbench`) |
| `t_eval` | Deterministic 6-dimension tool-use eval (`Instruct`, `Plan`, `Reason`, `Retrieve`, `Understand`, `Review`) | Local sentence-transformers embedders (auto-downloaded) |
| `mcp_atlas` | Multi-server MCP orchestration (Scale AI 500 tasks) + claim judge | **Docker running** + locally built `mcp_atlas` image (`docker run --pull never`) + **`GEMINI_API_KEY`** (claim judge & Google Search grounding) |
| `terminal_bench` | Autonomous Linux terminal tasks via Harbor `0.20.0` | **Docker / OrbStack running** + locally built `gbench-terminal-bench:harbor-0.20.0` image (`docker build -t gbench-terminal-bench:harbor-0.20.0 -f gbench/docker/terminal_bench.Dockerfile gbench/docker` from gBench repo root) |

> **Containerized note:** gBench never pulls prebuilt harness images (`docker run --pull never`). If `mcp_atlas` or `terminal_bench` images haven't been built locally yet, `--preflight` prints the exact `docker build` command.

## Output Layout (`--results-dir`)
Each run writes into `<results-dir>/<timestamp>/`:
- `metadata.json`: models, scaffold conditions, gBench commit, hardware metadata.
- `summary.json`: aggregated scores for every pillar (Golden Set, evals, performance) + failure list + `answer_in_thinking_rate`.
- `eval_summary.csv`: tabular eval scores & failure status.
- `eval_<suite>_<model>_hf.json`: per-suite scores (`accuracy` / `pass_rate` / `score`), `run_shape`, and `sample_traces`.
- `performance/serve_<model>_<fmt>_<campaign>_b<N>.json`: serving TTFT, ITL, and output throughput tok/s.
