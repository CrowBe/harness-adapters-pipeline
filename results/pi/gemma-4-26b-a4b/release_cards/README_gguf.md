---
base_model: google/gemma-4-26B-A4B-it
library_name: gguf
license: apache-2.0
pipeline_tag: text-generation
tags:
  - harness-adapter
  - pi
  - lora
  - unsloth
  - peft
  - gemma4
  - tool-calling
  - agentic-coding
  - gguf
  - llama.cpp
---

# CrowBe/Gemma-4-26B-A4B-it-pi-GGUF

Harness-specific LoRA adaptation of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (`gemma4`, 26B total / 4B active parameters) tuned for **Pi Coding Agent** (`pi`) with response-only SFT and reasoning policy `disabled` to minimize tool-call friction and token bloat on local Apple Silicon hardware.

[![Results](https://img.shields.io/badge/Results-gBench-blue)](#results)
[![LoRA](https://img.shields.io/badge/Adapter-PEFT_LoRA-green)](https://huggingface.co/CrowBe/Gemma-4-26B-A4B-it-pi-lora)
[![GGUF](https://img.shields.io/badge/Local-GGUF_Q4_K_M-orange)](https://huggingface.co/CrowBe/Gemma-4-26B-A4B-it-pi-GGUF)
[![Serve](https://img.shields.io/badge/Serve-llama.cpp_%7C_vLLM-purple)](#deployment)
[![Training](https://img.shields.io/badge/Training-Unsloth_QLoRA-red)](#training-details)

> **Companion repositories:**
> - **LoRA adapter (safetensors):** [`CrowBe/Gemma-4-26B-A4B-it-pi-lora`](https://huggingface.co/CrowBe/Gemma-4-26B-A4B-it-pi-lora)
> - **Merged quantized GGUF (`Q4_K_M`):** [`CrowBe/Gemma-4-26B-A4B-it-pi-GGUF`](https://huggingface.co/CrowBe/Gemma-4-26B-A4B-it-pi-GGUF)

---

## Results

Evaluated locally with identical prompts, sampling parameters, and `gBench` suites against `http://localhost:8000/v1` on **Apple Mac Studio (M1 Max, 64GB unified RAM)** (`thinking: false`).

| Benchmark | Metric | Base (`Gemma-4-26B-A4B-it`) | Adapted | Delta |
| :--- | :--- | ---: | ---: | ---: |
| `campaign:agentic` | `throughput_tok_s` | _TBD_ | _TBD_ | _TBD_ |
| `eval:golden_set` | `score` | _TBD_ | _TBD_ | _TBD_ |
| `eval:mcp_atlas` | `score` | _TBD_ | _TBD_ | _TBD_ |
| `eval:gorilla_apibench` | `score` | _TBD_ | _TBD_ | _TBD_ |
| `eval:t_eval` | `score` | _TBD_ | _TBD_ | _TBD_ |
| `eval:terminal_bench` | `score` | _TBD_ | _TBD_ | _TBD_ |


---

## Deployment

<details open>
<summary><strong>Run locally with llama.cpp (<code>llama-server</code>) on Apple Mac Studio (M1 Max, 64GB unified RAM)</strong></summary>

```bash
llama-server \
  -hf CrowBe/Gemma-4-26B-A4B-it-pi-GGUF:Q4_K_M \
  --host 127.0.0.1 \
  --port 8000 \
  -c 65536 \
  --jinja \
  --temp 1.0 \
  --top-p 0.95 \
  --top-k 64
```

If your `llama.cpp` build does not auto-detect the embedded Jinja template, pass `--chat-template-file chat_template.jinja` from this repository.

</details>

<details>
<summary><strong>Serve dynamically with vLLM (LoRA adapter)</strong></summary>

```bash
vllm serve google/gemma-4-26B-A4B-it \
  --enable-lora \
  --lora-modules pi-adapter=CrowBe/Gemma-4-26B-A4B-it-pi-lora \
  --port 8000
```

</details>

<details>
<summary><strong>Load or merge with PEFT / Transformers</strong></summary>

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "google/gemma-4-26B-A4B-it"
adapter_id = "CrowBe/Gemma-4-26B-A4B-it-pi-lora"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base_model = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)

# Optional: merge permanently
merged = model.merge_and_unload()
```

</details>

---

## Training Details

- **Training GPU:** NVIDIA A100-SXM4-40GB (39.5 GiB)
- **Training Dataset Split:** `187` train / `33` val rows
- **Final Loss:** train `0.6874`, eval loss: `0.5547` (epochs: `2.0`, steps: `48`, runtime: `22.69 min`)
- **Precision:** 4-bit NF4 QLoRA (`bfloat16` compute)
- **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.0`, `target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']`
- **Loss Masking:** Response-only (`instruction_part='<|turn>user\n'`, `extra_instruction_parts=[]`, `response_part='<|turn>model\n'`, `inline_masked_spans=[['<|tool_response>', '<tool_response|>']]`)
- **Chat Template:** Preserves native `gemma4` `chat_template.jinja`
- **Optimizer / Schedule:** `adamw_8bit`, `lr=0.0001`, `cosine`, `max_seq_length=6144`
- **Generated:** `2026-12-20`

<details>
<summary><strong>Reproduction Commands</strong></summary>

```bash
# 1. Local Gate 1 dataset prep & validation
uv run python scripts/01_prepare_dataset.py --base-config configs/models/gemma4_26b_a4b.yaml --harness pi --from-harness-hub --include-seed --push-to-hub CrowBe/gemma-4-26b-a4b-pi-sft

# 2. Gate 2 zero-GPU Colab CPU smoke test (CPU is default when --gpu is omitted)
colab run scripts/02_smoke_test_colab.py \
  --model-preset gemma4 \
  --dataset-repo CrowBe/gemma-4-26b-a4b-pi-sft \
  --lora-repo CrowBe/Gemma-4-26B-A4B-it-pi-lora \
  --gguf-repo CrowBe/Gemma-4-26B-A4B-it-pi-GGUF

# 3. LoRA training + HF Hub safetensors & GGUF export
colab run --gpu A100 scripts/03_train_unsloth_colab.py \
  --model-preset gemma4 \
  --harness pi \
  --dataset-repo CrowBe/gemma-4-26b-a4b-pi-sft \
  --lora-repo CrowBe/Gemma-4-26B-A4B-it-pi-lora \
  --gguf-repo CrowBe/Gemma-4-26B-A4B-it-pi-GGUF \
  --max-seq-length 6144 \
  --lora-r 16 --lora-alpha 32 \
  --lr 0.0001 \
  --load-in-4bit

# 4. Local gBench before/after verification
uv run python scripts/04_run_gbench.py --base-config configs/models/gemma4_26b_a4b.yaml --harness pi --label baseline
uv run python scripts/04_run_gbench.py --base-config configs/models/gemma4_26b_a4b.yaml --harness pi --label adapted
```

</details>
