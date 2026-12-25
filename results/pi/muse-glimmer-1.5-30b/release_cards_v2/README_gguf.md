---
base_model: meta-models/Muse-Glimmer-1.5-30B
library_name: gguf
license: apache-2.0
pipeline_tag: text-generation
tags:
  - harness-adapter
  - pi
  - lora
  - mlx
  - peft
  - muse_glimmer
  - tool-calling
  - agentic-coding
  - gguf
  - llama.cpp
---

# CrowBe/Muse-Glimmer-1.5-30B-pi-v2-GGUF

Harness-specific LoRA adaptation of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`muse_glimmer`, 29.6B (dense LM + ~1.8B ViT-G/14 vision) total / 27.8B (dense text) active parameters) tuned for **Pi Coding Agent** (`pi`) with response-only SFT and reasoning policy `dual` (concise `high` reasoning + paired direct `low` tool calling) to minimize tool-call friction and token bloat on local Apple Silicon hardware.

[![Results](https://img.shields.io/badge/Results-gBench-blue)](#results)
[![LoRA](https://img.shields.io/badge/Adapter-PEFT_LoRA-green)](https://huggingface.co/CrowBe/Muse-Glimmer-1.5-30B-pi-v2-lora)
[![GGUF](https://img.shields.io/badge/Local-GGUF_LoRA_F16-orange)](https://huggingface.co/CrowBe/Muse-Glimmer-1.5-30B-pi-v2-GGUF)
[![Serve](https://img.shields.io/badge/Serve-llama.cpp_%7C_vLLM-purple)](#deployment)
[![Training](https://img.shields.io/badge/Training-MLX_4bit_QLoRA-red)](#training-details)

> **Companion repositories:**
> - **LoRA adapter (safetensors):** [`CrowBe/Muse-Glimmer-1.5-30B-pi-v2-lora`](https://huggingface.co/CrowBe/Muse-Glimmer-1.5-30B-pi-v2-lora)
> - **Standalone F16 LoRA GGUF (`--lora`):** [`CrowBe/Muse-Glimmer-1.5-30B-pi-v2-GGUF`](https://huggingface.co/CrowBe/Muse-Glimmer-1.5-30B-pi-v2-GGUF)

---

## Results

Evaluated locally with identical prompts, sampling parameters, and `gBench` suites against `http://localhost:8000/v1` on **Apple Mac Studio (M1 Max, 64GB unified RAM)** (`thinking: true`).

| Benchmark | Metric | Base (`Muse-Glimmer-1.5-30B`) | Adapted | Delta | Delta % |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `eval:golden_set` | `score` | 1.50 | 1.50 | +0.00 | +0.0% |
| `eval:gorilla_apibench` | `score` | 66.67 | 66.67 | +0.00 | +0.0% |
| `eval:t_eval` | `score` | 82.81 | 86.49 | +3.68 | +4.4% |


---

## Deployment

<details open>
<summary><strong>Run locally with llama.cpp (<code>llama-server</code>) + standalone F16 <code>--lora</code> on Apple Mac Studio (M1 Max, 64GB unified RAM)</strong></summary>

This GGUF repository ships a **standalone F16 LoRA adapter (`Muse-Glimmer-1.5-30B-pi-lora-F16.gguf`)** that stacks directly onto Meta's official QAD base GGUF ([`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)), preserving Meta's trained INT4 grid, `mmproj` vision/video encoder, and DFlash-2 speculative decoding.

```bash
# Download the standalone F16 LoRA GGUF from this repository
hf download CrowBe/Muse-Glimmer-1.5-30B-pi-v2-GGUF Muse-Glimmer-1.5-30B-pi-lora-F16.gguf --local-dir ./adapters

# Serve stacked onto Meta's official QAD INT4-Q4_K base GGUF (requires mainline llama.cpp w/ Muse Glimmer support)
llama-server \
  -hf meta-models/Muse-Glimmer-1.5-30B-GGUF:Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --lora ./adapters/Muse-Glimmer-1.5-30B-pi-lora-F16.gguf \
  --host 127.0.0.1 \
  --port 8000 \
  -c 65536 \
  -ngl 999 -fa on --jinja \
  --temp 1.0 \
  --top-p 0.95 \
  --top-k 64
```

Optional companions from `meta-models/Muse-Glimmer-1.5-30B-GGUF`:
- **DFlash-2 speculative decoding:** add `-md` / drafter `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (where supported by your `llama.cpp` build)
- **Multimodal vision/video:** add `--mmproj` `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (vision weights stayed frozen during LoRA training)
- If your build does not auto-detect the embedded Jinja template, pass `--chat-template-file chat_template.jinja` from this repository.

</details>

<details>
<summary><strong>Serve dynamically with vLLM (LoRA adapter)</strong></summary>

```bash
vllm serve meta-models/Muse-Glimmer-1.5-30B \
  --enable-lora \
  --lora-modules pi-adapter=CrowBe/Muse-Glimmer-1.5-30B-pi-v2-lora \
  --port 8000
```

</details>

<details>
<summary><strong>Load or merge with PEFT / Transformers</strong></summary>

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "meta-models/Muse-Glimmer-1.5-30B"
adapter_id = "CrowBe/Muse-Glimmer-1.5-30B-pi-v2-lora"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base_model = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)

# Optional: merge permanently
merged = model.merge_and_unload()
```

</details>

---

## Training Details

- **Training Hardware:** Apple Silicon Mac Studio (M1 Max, 64 GiB unified RAM; MLX peak `29.6 GiB`)
- **Training Dataset Split:** `637` train / `115` val rows
- **Final Loss:** train `0.2957`, eval loss: `0.2890` (steps: `40`, grad_accum: `8`)
- **Precision:** 4-bit MLX QLoRA (`bfloat16` PEFT LoRA export)
- **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.0`, `target_modules='model\\.language_model\\.layers\\.\\d+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\\.(gate_proj|up_proj|down_proj))'`
- **Loss Masking:** Response-only (`instruction_part='<|start|>user<|message|>'`, `extra_instruction_parts=['<|start|>tool', '<|start|>developer<|message|>', '<|start|>system<|message|>']`, `response_part='<|start|>assistant'`, `inline_masked_spans=[]`)
- **Chat Template:** Preserves native `muse_glimmer` `chat_template.jinja`
- **Optimizer / Schedule:** `AdamW (MLX)`, `lr=2e-05`, `cosine`, `max_seq_length=6144`
- **Generated:** `2026-12-25`

<details>
<summary><strong>Reproduction Commands</strong></summary>

```bash
# 1. Local Gate 1 dataset prep & validation
uv run python scripts/01_prepare_dataset.py --base-config configs/models/muse_glimmer_1_5_30b.yaml --harness pi --from-harness-hub --include-seed --reasoning-mode dual --push-to-hub CrowBe/muse-glimmer-1.5-30b-pi-v2-sft

# 2. Gate 2 zero-GPU Colab CPU smoke test (CPU is default when --gpu is omitted)
colab run scripts/02_smoke_test_colab.py \
  --model-preset muse_glimmer \
  --dataset-repo CrowBe/muse-glimmer-1.5-30b-pi-v2-sft \
  --lora-repo CrowBe/Muse-Glimmer-1.5-30B-pi-v2-lora \
  --gguf-repo CrowBe/Muse-Glimmer-1.5-30B-pi-v2-GGUF --verify-lora-gguf

# 3. LoRA training + HF Hub safetensors & GGUF export
MLX_MAX_OPS_PER_BUFFER=10 python scripts/03_train_mlx_studio.py \
  --dataset-repo CrowBe/muse-glimmer-1.5-30b-pi-v2-sft \
  --lora-repo CrowBe/Muse-Glimmer-1.5-30B-pi-v2-lora \
  --gguf-repo CrowBe/Muse-Glimmer-1.5-30B-pi-v2-GGUF \
  --max-seq-length 6144 \
  --lora-r 16 --lora-alpha 32 \
  --max-steps 40 --grad-accum 8 \
  --lr 2e-05 --eval-steps 20 --save-best-lora

# 4. Local gBench before/after verification
uv run python scripts/04_run_gbench.py --base-config configs/models/muse_glimmer_1_5_30b.yaml --harness pi --label baseline --thinking --max-output-tokens 8192
uv run python scripts/04_run_gbench.py --base-config configs/models/muse_glimmer_1_5_30b.yaml --harness pi --label adapted --thinking --max-output-tokens 8192
```

</details>
