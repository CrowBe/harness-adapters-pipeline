# Execution Runbook: Harness Adapters Pipeline (`Ornith-1.5-35B-A3B` & `Gemma-4-26B-A4B-it`)

This runbook walks through every step of fine-tuning, evaluating, and publishing harness-specific LoRA adapters and `Q4_K_M` GGUFs without wasting Google Colab compute units.

## Choosing a Base Model
Every script defaults to `ornith-ai/Ornith-1.5-35B-A3B` (`configs/base_model.yaml`, `--model-preset ornith`). Other configured models:
- **`google/gemma-4-26B-A4B-it`** (~52GB BF16 / ~16.8GB `Q4_K_M`, 8192 seq budget): `--base-config configs/models/gemma4_26b_a4b.yaml` / `--model-preset gemma4`
- **`openbmb/MiniCPM5-15B-A2.5B`** (~28GB BF16 — fits native BF16 LoRA on Colab A100 40GB; 8.5GB `Q4_K_M` / 14.9GB `Q8_0`, 524K context): `--base-config configs/models/minicpm5_15b_a2_5b.yaml` / `--model-preset minicpm5`
- **`Qwen/Qwen4-35B-A3B`** (~105.8 GiB BF16 incl. 20B Engram — Option A single **NVIDIA H200 141GB** BF16 LoRA via `scripts/03_train_qwen4_h200.py`; runs locally on **36GB MBP M3 Max** via `UD-IQ4_XS` and **64GB Mac Studio M1 Max** via `UD-Q4_K_XL` w/ Engram SSD offload + MTP): `--base-config configs/models/qwen4_35b_a3b.yaml`
- **`meta-models/Muse-Glimmer-1.5-30B`** (dense 29.6B causal LM + ~1.8B frozen ViT-G/14, 1M+ context, Apache-2.0 — 4-bit NF4 QLoRA fits Colab A100 40GB safely since it is dense, or BF16 LoRA on 80GB+; exports standalone F16 `--lora` GGUF stacking onto Meta's official QAD `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + DFlash-2 + `mmproj`): `--base-config configs/models/muse_glimmer_1_5_30b.yaml` / `--model-preset muse_glimmer`

```bash
# Example Muse-Glimmer-1.5-30B end-to-end flow (dual high concise `to=self` + low direct SFT):
# 1. Gate 1 (Local, $0):
uv run python scripts/01_prepare_dataset.py \
  --base-config configs/models/muse_glimmer_1_5_30b.yaml \
  --harness pi --from-harness-hub --include-seed \
  --push-to-hub "$HF_NAMESPACE/muse-glimmer-1.5-30b-pi-sft"

# 2. Gate 2 (Colab Free CPU, 0 GPU credits — verifies HF parity, token masking, and synthetic LoRA->GGUF):
colab run --timeout 300 --env "HF_TOKEN=$(cat ~/.cache/huggingface/token)" scripts/02_smoke_test_colab.py \
  --model-preset muse_glimmer \
  --dataset-repo "$HF_NAMESPACE/muse-glimmer-1.5-30b-pi-sft" \
  --lora-repo "$HF_NAMESPACE/Muse-Glimmer-1.5-30B-pi-lora" \
  --gguf-repo "$HF_NAMESPACE/Muse-Glimmer-1.5-30B-pi-GGUF" \
  --max-seq-length 8192 --require-hf-auth --verify-lora-gguf

# 3. Step 4 (Colab A100 40GB 4-bit QLoRA — requires Gate 3 confirmation; omit --load-in-4bit on 80GB+ BF16):
colab run --timeout 600 --gpu A100 --env "HF_TOKEN=$(cat ~/.cache/huggingface/token)" scripts/03_train_unsloth_colab.py \
  --model-preset muse_glimmer --harness pi --load-in-4bit \
  --dataset-repo "$HF_NAMESPACE/muse-glimmer-1.5-30b-pi-sft" \
  --lora-repo "$HF_NAMESPACE/Muse-Glimmer-1.5-30B-pi-lora" \
  --gguf-repo "$HF_NAMESPACE/Muse-Glimmer-1.5-30B-pi-GGUF" \
  --max-seq-length 8192 --lora-r 16 --lora-alpha 32 --epochs 2 --batch-size 1 --grad-accum 8 --lr 5e-5

# 4. Mac Studio serving (stack standalone `--lora` F16 GGUF onto Meta's QAD INT4-Q4_K + DFlash-2 + mmproj):
# llama-server \
#   -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
#   --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096 \
#   --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
#   --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 \
#   --lora Muse-Glimmer-1.5-30B-pi-lora-F16.gguf \
#   --host 0.0.0.0 --port 8000 -c 65536 -ngl 999 -fa on --jinja \
#   --temp 1.0 --top-p 0.95 --top-k 64

# 5. Paired gBench evaluation:
uv run python scripts/04_run_gbench.py --base-config configs/models/muse_glimmer_1_5_30b.yaml --harness pi --label baseline --endpoint http://169.254.188.150:8000/v1 --thinking --max-output-tokens 8192
uv run python scripts/04_run_gbench.py --base-config configs/models/muse_glimmer_1_5_30b.yaml --harness pi --label adapted  --endpoint http://169.254.188.150:8000/v1 --thinking --max-output-tokens 8192
```

```bash
# Example Qwen4-35B-A3B end-to-end flow (Option A: H200 141GB BF16 LoRA, dual thinking + non-thinking):
# 1. Gate 1 (Local, $0): Build dual thinking (70% concise effort=high) + non-thinking (30% effort=off) Pi SFT dataset
uv run python scripts/01_prepare_dataset.py \
  --base-config configs/models/qwen4_35b_a3b.yaml \
  --harness pi --from-harness-hub --include-seed \
  --push-to-hub "$HF_NAMESPACE/qwen4-35b-a3b-pi-think-sft"

# 2. Gate 2 (Local/CPU preflight, $0): Verify canonical tiktoken Qwen4ChatEncoder & -100 masking
uv run --with tiktoken --with xgrammar --with "transformers>=5.26.0" python scripts/03_train_qwen4_h200.py \
  --harness pi --local-dataset-dir data/processed/pi/qwen4-35b-a3b \
  --lora-repo "$HF_NAMESPACE/Qwen4-35B-A3B-pi-think-lora" \
  --gguf-repo "$HF_NAMESPACE/Qwen4-35B-A3B-pi-think-GGUF" --dry-run-preflight

# 3. Step 4 (Single NVIDIA H200 141GB on RunPod / Modal / Prime Intellect / HF Jobs — requires Gate 3 confirmation):
#    pip install -U "transformers>=5.26.0" peft accelerate bitsandbytes datasets huggingface_hub hf_transfer tiktoken xgrammar
python scripts/03_train_qwen4_h200.py \
  --harness pi \
  --dataset-repo "$HF_NAMESPACE/qwen4-35b-a3b-pi-think-sft" \
  --lora-repo "$HF_NAMESPACE/Qwen4-35B-A3B-pi-think-lora" \
  --gguf-repo "$HF_NAMESPACE/Qwen4-35B-A3B-pi-think-GGUF" \
  --max-seq-length 8192 --lora-r 32 --lora-alpha 64 --epochs 2 --batch-size 1 --grad-accum 8 --lr 5e-5

# 4a. Serve on 36GB MacBook Pro M3 Max (UD-IQ4_XS: 20.5GB active + 11.5GB Engram on SSD, MTP on):
#     Add `--lora Qwen4-35B-A3B-pi-think-lora-F16.gguf` for adapted runs; add `--reasoning off` for non-thinking.
# llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
#   --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
#   --spec-type draft-mtp --spec-draft-n-max 1 \
#   --host 127.0.0.1 --port 8000 -c 32768 --jinja \
#   --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 4b. Serve on 64GB Mac Studio M1 Max (UD-Q4_K_XL: 24.7GB active + Engram on SSD or --ple Q8_0, MTP on):
# llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL \
#   --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
#   --spec-type draft-mtp --spec-draft-n-max 1 \
#   --host 127.0.0.1 --port 8000 -c 65536 --jinja \
#   --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0

# 5. Paired gBench evaluation (thinking ON and/or thinking OFF):
uv run python scripts/04_run_gbench.py --base-config configs/models/qwen4_35b_a3b.yaml --harness pi --label baseline --thinking --max-output-tokens 8192
uv run python scripts/04_run_gbench.py --base-config configs/models/qwen4_35b_a3b.yaml --harness pi --label adapted --thinking --max-output-tokens 8192
```

```bash
# Example MiniCPM5-15B-A2.5B end-to-end flow (native BF16 on A100 40GB):
uv run python scripts/01_prepare_dataset.py --base-config configs/models/minicpm5_15b_a2_5b.yaml --harness pi --from-harness-hub --include-seed --push-to-hub "$HF_NAMESPACE/minicpm5-15b-a2.5b-pi-sft"
colab run scripts/02_smoke_test_colab.py --model-preset minicpm5 --dataset-repo "$HF_NAMESPACE/minicpm5-15b-a2.5b-pi-sft" --lora-repo "$HF_NAMESPACE/MiniCPM5-15B-A2.5B-pi-lora" --gguf-repo "$HF_NAMESPACE/MiniCPM5-15B-A2.5B-pi-GGUF" --require-hf-auth
colab run --gpu A100 scripts/03_train_unsloth_colab.py --model-preset minicpm5 --harness pi --dataset-repo "$HF_NAMESPACE/minicpm5-15b-a2.5b-pi-sft" --lora-repo "$HF_NAMESPACE/MiniCPM5-15B-A2.5B-pi-lora" --gguf-repo "$HF_NAMESPACE/MiniCPM5-15B-A2.5B-pi-GGUF"
# Mac Studio serving (requires llama.cpp >= b12847; always include --min-p 0):
# llama-server -hf openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M --host 127.0.0.1 --port 8000 -c 65536 -fa on --min-p 0 --jinja
uv run python scripts/04_run_gbench.py --base-config configs/models/minicpm5_15b_a2_5b.yaml --harness pi --label baseline
uv run python scripts/04_run_gbench.py --base-config configs/models/minicpm5_15b_a2_5b.yaml --harness pi --label adapted
uv run python scripts/05_prepare_hf_release.py --base-config configs/models/minicpm5_15b_a2_5b.yaml --harness pi --namespace "$HF_NAMESPACE"
```

```bash
# Example Gemma-4-26B-A4B-it end-to-end flow:
uv run python scripts/01_prepare_dataset.py --base-config configs/models/gemma4_26b_a4b.yaml --harness pi --from-harness-hub --include-seed --push-to-hub "$HF_NAMESPACE/gemma-4-26b-a4b-pi-sft"
colab run scripts/02_smoke_test_colab.py --model-preset gemma4 --dataset-repo "$HF_NAMESPACE/gemma-4-26b-a4b-pi-sft" --lora-repo "$HF_NAMESPACE/Gemma-4-26B-A4B-it-pi-lora" --gguf-repo "$HF_NAMESPACE/Gemma-4-26B-A4B-it-pi-GGUF" --require-hf-auth
colab run --gpu A100 scripts/03_train_unsloth_colab.py --model-preset gemma4 --harness pi --dataset-repo "$HF_NAMESPACE/gemma-4-26b-a4b-pi-sft" --lora-repo "$HF_NAMESPACE/Gemma-4-26B-A4B-it-pi-lora" --gguf-repo "$HF_NAMESPACE/Gemma-4-26B-A4B-it-pi-GGUF"
uv run python scripts/04_run_gbench.py --base-config configs/models/gemma4_26b_a4b.yaml --harness pi --label baseline
uv run python scripts/04_run_gbench.py --base-config configs/models/gemma4_26b_a4b.yaml --harness pi --label adapted
uv run python scripts/05_prepare_hf_release.py --base-config configs/models/gemma4_26b_a4b.yaml --harness pi --namespace "$HF_NAMESPACE"
```

---

## 0. Prerequisites & Environment Setup

### Required CLI Tools
| Tool | Purpose | Install Command |
| :--- | :--- | :--- |
| `uv` | Local Python environment & script runner | Already installed (`uv 0.13.9`) |
| `colab` (`google-colab-cli`) | Ephemeral CPU/A100 Colab execution | `uv tool install google-colab-cli` (then `colab login`) |
| `hf` (`huggingface_hub`) | HF auth & repo management | `uv tool install "huggingface_hub[cli]"` (then `hf auth login`) |
| `gbench` | Local agentic serving & capability benchmarks | Install per Google DeepMind `gbench` repo (`uv tool install ...`) |
| `llama-server` | Local OpenAI-compatible GGUF server on Mac Studio M1 Max | `brew install llama.cpp` (on macOS) |
| Docker / OrbStack | Required **only** for `terminal_bench` (and `mcp_atlas` sandboxes) | Start OrbStack / Docker Desktop or `systemctl start docker` |

### Required Environment Variables
Copy `.env.example` to `.env` (or export in your shell):

```bash
export HF_TOKEN="hf_..."                      # Write-scoped token (also store in Colab Secrets as HF_TOKEN)
export HF_NAMESPACE="your-hf-username"        # Target HF user/org
export GEMINI_API_KEY="AIza..."               # Required by gBench `mcp_atlas` claim judge
export LOCAL_SERVER_URL="http://localhost:8000/v1"
```

Sync local Python dependencies once:

```bash
uv sync
```

---

## Gate 1: Local Dataset Preparation & 100% Validation (Zero Cost)

Never touch Colab until Gate 1 passes with exit code `0`.

### About `harness-hub` Training Data
`harness-hub`'s own dataset repos (`harness-hub/harness-adapters`, `harness-hub/scale800-harbor`, `harness-hub/traj2envs-rl`, `harness-hub/termgrade-train-harbor`) ship **executable Docker/Harbor RL environments** (for online `AsyncGRPO`), not static SFT chat logs. However, [`harness-hub/traj2envs-rl`](https://huggingface.co/datasets/harness-hub/traj2envs-rl) ships a `sources.json` manifest pointing directly to the curated upstream **native `pi` v3 session JSONL corpora** (`TeichAI/Ox-Alpha-Pi-Traces`, `TeichAI/DeepSeek-v4-Pro-Agent`, `AletheiaResearch/GLM-5.2-Agent` — >6,500 real `pi` sessions using the exact `read`/`bash`/`edit`/`write` schema).

`01_prepare_dataset.py` pulls directly from that `harness-hub` manifest (or any upstream HF trace repo), quarantines malformed upstream tool calls, truncates oversized tool outputs, applies `reasoning_policy: disabled`, and re-verifies 100% of emitted `train.jsonl` + `val.jsonl` rows:

```bash
# 1. Recommended: pull curated `pi` traces referenced by harness-hub/traj2envs-rl (sources.json)
#    (Add --max-hf-files 50 for a fast smoke build, or omit to pull all ~251 curated pi sessions)
uv run python scripts/01_prepare_dataset.py \
  --harness pi \
  --from-harness-hub \
  --include-seed \
  --push-to-hub "$HF_NAMESPACE/ornith-1.5-pi-sft"

# 2. Optional: scale up with additional sessions directly from TeichAI/Ox-Alpha-Pi-Traces (2,247 sessions)
uv run python scripts/01_prepare_dataset.py \
  --harness pi \
  --hf-dataset TeichAI/Ox-Alpha-Pi-Traces \
  --max-hf-files 500 \
  --include-seed \
  --push-to-hub "$HF_NAMESPACE/ornith-1.5-pi-sft"

# 3. Offline seed-only verification:
uv run python scripts/01_prepare_dataset.py --harness pi --seed-only
```

### What Gate 1 Verifies
1. Pinned `configs/templates/ornith_chat_template.jinja` contains all required markers (`<think>`, `</think>`, `<tool_call>`, `<function=`, `<parameter=`, `<tool_response>`).
2. Every `tool_call.arguments` is normalized to a JSON object (`dict`) so Ornith's Jinja `|items` filter never crashes.
3. Every tool call references a declared `pi` tool (`read`, `bash`, `edit`, `write`) with all required arguments present.
4. `reasoning_policy.mode: disabled` leaves zero non-empty `<think>` blocks in assistant turns.
5. Simulated `train_on_responses_only` (`<|im_start|>user\n` / `<|im_start|>assistant\n`) masks 100% of system, user, and `<tool_response>` turns and computes loss exclusively on assistant turns.
6. Produces `data/processed/pi/{train.jsonl,val.jsonl,validation_report.json}`.

---

## Gate 2: Zero-GPU Colab CPU Smoke Test (Zero GPU Credits)

Run `02_smoke_test_colab.py` on a free Colab CPU runtime (CPU is the default when `--gpu` is omitted — `colab run` does **not** take a `--cpu` flag) to verify remote HF auth, `qwen3_5_moe` config loading, real HF `AutoTokenizer.apply_chat_template` rendering, and token-level response-only masking:

```bash
colab run scripts/02_smoke_test_colab.py \
  --dataset-repo "$HF_NAMESPACE/ornith-1.5-pi-sft" \
  --lora-repo "$HF_NAMESPACE/Ornith-1.5-35B-A3B-pi-lora" \
  --gguf-repo "$HF_NAMESPACE/Ornith-1.5-35B-A3B-pi-GGUF" \
  --max-seq-length 6144 \
  --require-hf-auth
```

*(For headless ADC auth, pass `--auth=adc` **before** `run`: `colab --auth=adc run scripts/02_smoke_test_colab.py ...`.)*

**Gate 2 passes only when the command exits with code `0` and reports zero masking errors.**

---

## Step 3: Baseline Local `gBench` Evaluation (Before Training)

Run `gBench` against the **unmodified base model** first so you have an exact apples-to-apples baseline.

1. Start `llama-server` on your Apple Mac Studio (M1 Max, 64GB unified RAM):
   ```bash
   llama-server \
     -hf ornith-ai/Ornith-1.5-35B-A3B-GGUF:Q4_K_M \
     --host 127.0.0.1 \
     --port 8000 \
     -c 32768 \
     --jinja
   ```
2. Verify the endpoint:
   ```bash
   curl -s http://localhost:8000/v1/models
   ```
3. Run preflight + baseline `gBench` (preview first with `--dry-run`):
   ```bash
   uv run python scripts/04_run_gbench.py --harness pi --label baseline --dry-run
   uv run python scripts/04_run_gbench.py --harness pi --label baseline --preflight
   uv run python scripts/04_run_gbench.py --harness pi --label baseline
   ```

---

## Gate 3 & Step 4: Paid Colab A100 80GB BF16 LoRA Training + HF Export

> **Guardrail:** Only run this command after:
> - Gate 1 (`01_prepare_dataset.py`) passed 100%
> - Gate 2 (`colab run scripts/02_smoke_test_colab.py`) exited `0`
> - You have confirmed the target HF repo names and compute budget below.

### Expected Colab Compute Unit Burn (A100 80GB)
- **Rate:** ~11–13 Colab compute units / hour for an A100 80GB runtime.
- **Estimated breakdown (200–1,000 multi-turn trajectories, 2 epochs, `max_seq_length=6144`, BF16 LoRA):**
  - Dependency install + 70GB HF weight download (`hf_transfer`): ~5–8 min
  - BF16 LoRA fine-tuning: ~10–25 min
  - LoRA push + merged `Q4_K_M` GGUF conversion & HF upload: ~12–18 min
  - **Total estimated wall-clock:** ~27–51 min (**~5 to 11 Colab compute units**).
- `colab run` automatically tears down the A100 VM the moment `03_train_unsloth_colab.py` exits.

### Exact A100 Command
```bash
colab run --gpu A100 scripts/03_train_unsloth_colab.py \
  --harness pi \
  --dataset-repo "$HF_NAMESPACE/ornith-1.5-pi-sft" \
  --lora-repo "$HF_NAMESPACE/Ornith-1.5-35B-A3B-pi-lora" \
  --gguf-repo "$HF_NAMESPACE/Ornith-1.5-35B-A3B-pi-GGUF" \
  --max-seq-length 6144 \
  --lora-r 16 \
  --lora-alpha 32 \
  --epochs 2 \
  --batch-size 1 \
  --grad-accum 8 \
  --lr 1e-4 \
  --gguf-quant q4_k_m
```

---

## Step 5: Adapted Local `gBench` Evaluation & Comparison

1. Swap `llama-server` to your newly exported `Q4_K_M` GGUF using identical serving flags:
   ```bash
   llama-server \
     -hf "$HF_NAMESPACE/Ornith-1.5-35B-A3B-pi-GGUF:Q4_K_M" \
     --host 127.0.0.1 \
     --port 8000 \
     -c 32768 \
     --jinja
   ```
2. Run the identical `gBench` suite with `--label adapted`:
   ```bash
   uv run python scripts/04_run_gbench.py --harness pi --label adapted
   ```
3. Inspect the auto-generated delta report at `results/pi/comparison.md` and record the results in `docs/EXPERIMENT_LOG.md`.

### Planned UltraTerminal pilot for Gemma 4

After the paired `gBench` evaluation, use UltraTerminal to test whether the existing `gemma4-pi-r01` adapter finishes more tasks than base Gemma within the same budget. Each UltraTerminal row points to a Harbor environment with a private grader. This pilot needs a Harbor runner that launches Pi inside each task workspace. [UltraTerminal dataset card](https://huggingface.co/datasets/harness-hub/UltraTerminal)

1. **Freeze the evaluation panel.** Before running either model, select a small set of tasks from the 502 reviewed knowledge-work tasks (`pool=knowledge_work`, `nine_point_qualified=true`). Record the dataset revision, task IDs, bundle revisions and image digests. Reserve the tasks and their source documents or workbooks for evaluation so related examples stay out of later training.
2. **Run each task twice, once per model.** Serve base Gemma and the existing Pi adapter at the same `Q4_K_M` quantization. Use a fresh copy of the same starting workspace for each attempt. Pin the Pi version, tool definitions, sampling settings, token budget and wall-clock limit across the pair. Give Pi the instruction and environment files. Keep the grader and reference solution in the verifier.
3. **Compare outcomes before choosing another training run.** Record the grader result, timeout status, elapsed time, tool calls and generated tokens per attempt. Report tasks solved by each model, including which tasks only one model solved. Count timeouts as unsolved and report infrastructure errors separately. Add the paired results and panel revision to the [experiment log](EXPERIMENT_LOG.md).

If the pilot motivates more supervised fine-tuning, collect graded Pi sessions on a separate training panel and pass successful trajectories through Gate 1. Check per-task licences and usage metadata before collection, exclude the 871 `quarantine_only` coding-baseline tasks, and keep verifier contents out of the traces. Any new paid run follows Gates 1–3. [Task usage fields](https://huggingface.co/datasets/harness-hub/UltraTerminal#fields) · [Per-task licences](https://huggingface.co/datasets/harness-hub/UltraTerminal/blob/main/LICENSES.md)

---

## Step 6: Publish `harness-hub` Model Cards (Only if Metrics Improve)

```bash
# 1. Generate and review README_lora.md and README_gguf.md locally:
uv run python scripts/05_prepare_hf_release.py \
  --harness pi \
  --namespace "$HF_NAMESPACE"

# 2. If comparison.json recommends PUBLISH, upload README.md to both HF repos:
uv run python scripts/05_prepare_hf_release.py \
  --harness pi \
  --namespace "$HF_NAMESPACE" \
  --upload
```

---

## Troubleshooting

| Issue | Cause | Fix |
| :--- | :--- | :--- |
| `CUDA OutOfMemoryError` on A100 80GB | 35B BF16 weights occupy ~70 GiB; long sequences push activations over 80 GiB | Lower `--max-seq-length 2048` or `3072`, keep `--batch-size 1` and increase `--grad-accum 16`, or reduce `--lora-r 8`. Keep `load_in_4bit: false` for MoE stability. |
| Jinja error `dict object has no attribute items` or type mismatch | `tool_call.arguments` stored as JSON string instead of dict | Always normalize via `01_prepare_dataset.py`, which coerces every `arguments` field to `dict`. |
| Model outputs malformed `<tool_call>` JSON instead of XML `<function=...>` | Generic Qwen chat template overwrote Ornith's template | Verify `chat_template.jinja` has `<function=` and `<parameter=`. Never call `get_chat_template(tokenizer, "qwen")` over Ornith's tokenizer. |
| `train_on_responses_only` masks 100% of tokens | Delimiter mismatch on `<|im_start|>assistant\n` | Run `02_smoke_test_colab.py` on CPU first; it verifies exact token IDs for `instruction_part` and `response_part`. |
| `gbench` skips `terminal_bench` | Docker / OrbStack daemon is not running | Start OrbStack / Docker Desktop, verify `docker info`, and keep `--sandboxes 2` on 64GB RAM. |
| `mcp_atlas` judge errors | Missing `GEMINI_API_KEY` | Export `GEMINI_API_KEY` before running `04_run_gbench.py`. |
| Colab VM fails to push to HF Hub | Missing or read-only `HF_TOKEN` | Store a **write-scoped** token in Colab Secrets (`HF_TOKEN`) or pass via env; verify in Gate 2 before running A100. |
