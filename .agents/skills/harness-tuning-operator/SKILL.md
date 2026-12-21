---
name: harness-tuning-operator
description: >-
  End-to-end operator skill for fine-tuning Ornith-1.5-35B-A3B (`qwen3_5_moe`) and
  Gemma-4-26B-A4B-it (`gemma4`) LoRA adapters on Google Colab (`google-colab-cli` / `colab`)
  and running comparative before/after local evaluations via `gbench` against an Apple Mac Studio
  OpenAI-compatible server. Use when preparing harness-hub datasets, running Gate 1/Gate 2 checks,
  provisioning or running Colab CPU/A100 jobs, running gBench serving/Golden Set/eval suites, or
  publishing harness-hub model cards.
---

# Skill: Harness Tuning Operator (`Ornith-1.5-35B-A3B` & `Gemma-4-26B-A4B-it` + `colab` + `gbench`)

Operate the full repeatable LoRA fine-tuning, `gBench` evaluation, and Hugging Face release workflow in this repository without wasting paid Colab compute units.

## Supported Base Models
| Preset (`--model-preset`) | Base Config (`--base-config`) | HF Model ID | BF16 Weights (Colab) | Local GGUF RAM (Mac Studio) | Masking Delimiters |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ornith` (default) | `configs/base_model.yaml` | `ornith-ai/Ornith-1.5-35B-A3B` | ~70 GB (A100 80GB, `seq=6144`) | ~21–22 GB (`Q4_K_M`) | `<\|im_start\|>user\n` / `<\|im_start\|>assistant\n` |
| `gemma4` | `configs/models/gemma4_26b_a4b.yaml` | `google/gemma-4-26B-A4B-it` | ~52 GB (A100 80GB; 4-bit on 40GB) | ~15–17 GB (`Q4_K_M`) | `<\|turn>user\n` / `<\|turn>model\n` + inline `<\|tool_response>...<tool_response\|>` masked |
| `minicpm5` | `configs/models/minicpm5_15b_a2_5b.yaml` | `openbmb/MiniCPM5-15B-A2.5B` | **~28 GB (fits A100 40GB BF16)** (`transformers>=5.25.0`) | **8.5 GB** (`Q4_K_M`) / **14.9 GB** (`Q8_0`) (`llama.cpp >= b12847`, `--min-p 0`) | `<\|im_start\|>user\n` / `<\|im_start\|>assistant\n` |
| `qwen4` (Option A H200) | `configs/models/qwen4_35b_a3b.yaml` | `Qwen/Qwen4-35B-A3B` | **~105.8 GiB BF16** (`scripts/03_train_qwen4_h200.py` on single H200 141GB) | **20.5 GB** active (`UD-IQ4_XS`, 36GB MBP) / **24.7 GB** active (`UD-Q4_K_XL`, 64GB Studio) w/ Engram SSD offload + `--lora` | `Qwen4ChatEncoder.render_tokens_and_labels` (`<\|im_start\|>user\n` + `<\|im_start\|>tool\n` masked) |
| `muse_glimmer` | `configs/models/muse_glimmer_1_5_30b.yaml` | `meta-models/Muse-Glimmer-1.5-30B` | **~59.6 GB BF16** (80GB+ GPU) or **4-bit QLoRA on A100 40GB** (dense LM; `transformers>=5.27.0`) | **17.4 GB** (`INT4-Q4_K` QAD GGUF) + **1.9 GB** DFlash-2 + `mmproj` + standalone F16 `--lora` | `<\|start\|>user<\|message\|>` + `<\|start\|>tool` masked; `<\|start\|>assistant` response boundary |

## Reference Manuals (Read On Demand)
- **Colab CLI (`google-colab-cli`) full rules, auth, gotchas & recovery:** [colab-cli-reference.md](./references/colab-cli-reference.md)
- **gBench (`google-deepmind/gbench`) exact flags, remote endpoints, Golden Set, eval suites & Docker images:** [gbench-reference.md](./references/gbench-reference.md)
- **Repository runbook & troubleshooting:** [RUNBOOK.md](../../../docs/RUNBOOK.md)
- **Adding a new harness (`opencode`, `claude-code`, `hermes`):** [ADAPTATION_GUIDE.md](../../../docs/ADAPTATION_GUIDE.md)

---

## Hard Safety & Credit Guardrails (Never Violate)

1. **Never launch `colab run --gpu A100` until ALL THREE gates pass:**
   - **Gate 1 (Local, $0):** `scripts/01_prepare_dataset.py` exits `0` with `emitted_validation_errors == 0` and verified response-only masking.
   - **Gate 2 (Colab CPU, 0 GPU credits):** `colab run scripts/02_smoke_test_colab.py ...` exits `0` (CPU is the default when `--gpu` is omitted — **there is NO `--cpu` flag**).
   - **Gate 3 (Human Confirmation):** Present the exact `colab run --gpu A100 ...` command, target HF repo IDs (`lora-repo`, `gguf-repo`), and estimated compute burn (~5–11 Colab units / ~30–50 min) and obtain explicit user approval.
2. **Never pass an unrecognized `--gpu` value to `colab`** — `colab` silently falls back to `A100`. Valid values: `T4`, `L4`, `G4`, `H100`, `A100`.
3. **Always prefer `colab run` (without `--keep`)** for training and smoke tests so the VM tears down automatically even on exception. If using `colab new -s <name>`, always run `colab stop -s <name>` immediately when done.
4. **Never run interactive `colab` commands from an agent** (`colab repl`, bare `colab ssh`, `colab auth`, `colab drivemount` expect a TTY and hang).
5. **Never confuse `colab auth` with CLI authentication.** For CLI 401/403 errors, inspect with `colab whoami` and fix CLI credentials via `--auth=adc` or browser `oauth2` (see [colab-cli-reference.md](./references/colab-cli-reference.md)).
6. **Preserve native `chat_template.jinja`, inline tool-response masking, and `load_in_4bit: false` (BF16 LoRA)** — both `Ornith-1.5-35B-A3B` (`qwen3_5_moe`) and `Gemma-4-26B-A4B-it` (`gemma4`) are sparse MoEs. Never use 4-bit QLoRA on MoE routers, never overwrite their native templates with generic `qwen`/`gemma` templates, and always pass `--model-preset gemma4` for Gemma 4 so `<|tool_response>...<tool_response|>` spans embedded inside `<|turn>model` turns are masked to `-100`.

---

## Mac Studio Quick-Kickoff Workflow

### Step 0: Verify Local Environment & Credentials (Mac Studio)
```bash
uv sync
colab whoami                              # Verify Colab CLI auth (or use `colab --auth=adc whoami`)
hf auth whoami                            # Verify Hugging Face write token
curl -s http://localhost:8000/v1/models   # Verify local llama-server endpoint
docker info >/dev/null && echo "Docker OK" || echo "Docker stopped (terminal_bench/mcp_atlas skipped)"
```
Ensure environment variables are exported (or stored in `.env` / Colab Secrets):
- `HF_TOKEN` (write-scoped; also add to Colab Secrets as `HF_TOKEN` or pass via env)
- `HF_NAMESPACE` (target HF user/org)
- `GEMINI_API_KEY` (required by `gbench` `mcp_atlas` claim judge + search grounding)

---

### Step 1 (Gate 1): Prepare & Validate `harness-hub` Dataset Locally
Pulls curated native `pi` v3 trajectories from `harness-hub/traj2envs-rl/sources.json` (`TeichAI/Ox-Alpha-Pi-Traces`, `TeichAI/DeepSeek-v4-Pro-Agent`, `AletheiaResearch/GLM-5.2-Agent`), quarantines malformed upstream tool calls, enforces `reasoning_policy: disabled`, verifies Ornith `chat_template.jinja` + response-only loss masking on 100% of emitted rows, and uploads to a private HF dataset repo:

```bash
uv run python scripts/01_prepare_dataset.py \
  --harness pi \
  --from-harness-hub \
  --include-seed \
  --push-to-hub "$HF_NAMESPACE/ornith-1.5-pi-sft"
```
**Verify:** Exit code `0`, `emitted train/val validation errors: 0`, and inspect `data/processed/pi/validation_report.json`.

---

### Step 2 (Gate 2): Zero-GPU Colab CPU Smoke Test
CPU is the default when `--gpu` is omitted. `colab run` forwards arguments directly after the script path and tears down the VM automatically on exit:

```bash
colab run scripts/02_smoke_test_colab.py \
  --dataset-repo "$HF_NAMESPACE/ornith-1.5-pi-sft" \
  --lora-repo "$HF_NAMESPACE/Ornith-1.5-35B-A3B-pi-lora" \
  --gguf-repo "$HF_NAMESPACE/Ornith-1.5-35B-A3B-pi-GGUF" \
  --max-seq-length 6144 \
  --require-hf-auth
```
*(If using ADC auth, place `--auth=adc` **before** `run`: `colab --auth=adc run scripts/02_smoke_test_colab.py ...`.)*
**Verify:** Exit code `0`, `model_type=qwen3_5_moe`, all Ornith markers verified, token-level masking non-zero on every row.

---

### Step 3: Baseline Local `gBench` Evaluation (Before Fine-Tuning)
1. Start `llama-server` serving the unmodified base `Q4_K_M` GGUF on the Mac Studio:
   ```bash
   llama-server \
     -hf ornith-ai/Ornith-1.5-35B-A3B-GGUF:Q4_K_M \
     --host 127.0.0.1 --port 8000 -c 32768 --jinja
   ```
2. Run `gbench` preflight + baseline suite via the repo wrapper:
   ```bash
   uv run python scripts/04_run_gbench.py --harness pi --label baseline --preflight
   uv run python scripts/04_run_gbench.py --harness pi --label baseline
   ```
   - Preview exact commands first anytime with `--dry-run`.
   - For fast iteration, cap tasks with `--eval-limit 25`.
   - Note: `golden_set` runs via `--golden-only`; serving performance runs via `--serving-only --campaign agentic --no-stress-test`; capability evals run via `--evals-only --evals <suite>` (see [gbench-reference.md](./references/gbench-reference.md)).

---

### Step 4 (Gate 3): Paid A100 80GB BF16 LoRA Training + HF Hub Push
**Stop and confirm with the user before running.** Once confirmed:

```bash
colab run --gpu A100 scripts/03_train_unsloth_colab.py \
  --harness pi \
  --dataset-repo "$HF_NAMESPACE/ornith-1.5-pi-sft" \
  --lora-repo "$HF_NAMESPACE/Ornith-1.5-35B-A3B-pi-lora" \
  --gguf-repo "$HF_NAMESPACE/Ornith-1.5-35B-A3B-pi-GGUF" \
  --max-seq-length 6144 \
  --lora-r 16 --lora-alpha 32 \
  --epochs 2 --batch-size 1 --grad-accum 8 --lr 1e-4 \
  --gguf-quant q4_k_m
```
**Verify:** Both safetensors LoRA (`Ornith-1.5-35B-A3B-pi-lora`) and merged `Q4_K_M` GGUF (`Ornith-1.5-35B-A3B-pi-GGUF`) plus `chat_template.jinja` and `training_summary.json` are pushed before VM teardown. Check `colab sessions` afterward to confirm zero lingering billable VMs.

---

### Step 5: Adapted Local `gBench` Evaluation & Comparison
1. Swap `llama-server` on the Mac Studio to the trained GGUF using identical flags:
   ```bash
   llama-server \
     -hf "$HF_NAMESPACE/Ornith-1.5-35B-A3B-pi-GGUF:Q4_K_M" \
     --host 127.0.0.1 --port 8000 -c 32768 --jinja
   ```
2. Run identical `--label adapted` benchmarks:
   ```bash
   uv run python scripts/04_run_gbench.py --harness pi --label adapted
   ```
3. Inspect the auto-generated before/after table in `results/pi/comparison.md` and log metrics in `docs/EXPERIMENT_LOG.md`.

---

### Step 6: Publish `harness-hub` Model Cards (Only if Metrics Improve)
```bash
uv run python scripts/05_prepare_hf_release.py --harness pi --namespace "$HF_NAMESPACE"
# Only after verifying results/pi/comparison.md shows improvement (recommendation == PUBLISH):
uv run python scripts/05_prepare_hf_release.py --harness pi --namespace "$HF_NAMESPACE" --upload
```
