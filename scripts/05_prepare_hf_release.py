#!/usr/bin/env python3
"""
Step 05: Generate `harness-hub`-Style Hugging Face Model Card (`README.md`).

Populates a standardized `harness-adapter` README.md (discoverable by
`harness-hub/harness-adapters-radar`) using:
  - `--model-preset` or `--base-config` (`configs/base_model.yaml`, `configs/models/*.yaml`)
  - `configs/harnesses/<harness>.yaml`
  - `results/<harness>/<model_slug>/comparison.json` (actual before/after gBench metrics)
  - Optional `training_summary.json` (local file or `--fetch-training-summary` from HF Hub)

Optionally uploads the generated README.md to the HF LoRA and GGUF repos when `--upload` is passed.

Examples:
    uv run python scripts/05_prepare_hf_release.py --model-preset muse_glimmer --harness pi --namespace CrowBe
    uv run python scripts/05_prepare_hf_release.py --model-preset gemma4 --harness pi --namespace CrowBe --fetch-training-summary
    uv run python scripts/05_prepare_hf_release.py --model-preset muse_glimmer --harness pi --namespace CrowBe --upload
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness_tuning.config import (
    load_base_config,
    load_harness_config,
    resolve_repo_path,
)

MODEL_PRESET_CONFIGS: dict[str, str] = {
    "ornith": "configs/base_model.yaml",
    "gemma4": "configs/models/gemma4_26b_a4b.yaml",
    "minicpm5": "configs/models/minicpm5_15b_a2_5b.yaml",
    "qwen4": "configs/models/qwen4_35b_a3b.yaml",
    "muse_glimmer": "configs/models/muse_glimmer_1_5_30b.yaml",
}


def render_benchmark_table(comparison: dict[str, Any] | None, base_short: str = "Base") -> str:
    if not comparison or not comparison.get("rows"):
        return (
            f"| Benchmark | Metric | Base (`{base_short}`) | Adapted | Delta |\n"
            "| :--- | :--- | ---: | ---: | ---: |\n"
            "| `campaign:agentic` | `throughput_tok_s` | _TBD_ | _TBD_ | _TBD_ |\n"
            "| `eval:golden_set` | `score` | _TBD_ | _TBD_ | _TBD_ |\n"
            "| `eval:mcp_atlas` | `score` | _TBD_ | _TBD_ | _TBD_ |\n"
            "| `eval:gorilla_apibench` | `score` | _TBD_ | _TBD_ | _TBD_ |\n"
            "| `eval:t_eval` | `score` | _TBD_ | _TBD_ | _TBD_ |\n"
            "| `eval:terminal_bench` | `score` | _TBD_ | _TBD_ | _TBD_ |\n"
        )

    lines = [
        f"| Benchmark | Metric | Base (`{base_short}`) | Adapted | Delta | Delta % |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in comparison["rows"]:
        b = f"{r['baseline']:.2f}" if r.get("baseline") is not None else "N/A"
        a = f"{r['adapted']:.2f}" if r.get("adapted") is not None else "N/A"
        d = f"{r['delta']:+.2f}" if r.get("delta") is not None else "N/A"
        p = f"{r['delta_pct']:+.1f}%" if r.get("delta_pct") is not None else "N/A"
        lines.append(f"| `{r['benchmark']}` | `{r['metric']}` | {b} | {a} | {d} | {p} |")
    return "\n".join(lines) + "\n"


def _render_deployment_section(
    *,
    base_cfg: dict[str, Any],
    base_model: str,
    model_short: str,
    harness_name: str,
    lora_repo: str,
    gguf_repo: str,
    quant: str,
    is_standalone_lora_gguf: bool,
    template_style: str,
) -> str:
    serving_cfg = base_cfg["local_serving"]
    sampling = serving_cfg.get("sampling_general", {})
    extra_flags = list(serving_cfg.get("recommended_extra_flags", []))
    target_hw = serving_cfg.get("target_hardware", "Apple Mac Studio (M1 Max, 64GB unified RAM)")
    context_size = serving_cfg.get("context_size", 32768)
    hf_class = base_cfg["model"].get("hf_class", "AutoModelForCausalLM")
    auto_loader = (
        "AutoModelForImageTextToText"
        if str(hf_class).endswith("ForConditionalGeneration")
        else "AutoModelForCausalLM"
    )

    lora_gguf_filename = f"{model_short}-{harness_name}-lora-F16.gguf"
    if template_style == "qwen4":
        lora_gguf_filename = f"{model_short}-{harness_name}-think-lora-F16.gguf"

    if is_standalone_lora_gguf and template_style == "muse_glimmer":
        base_gguf_repo = serving_cfg.get("official_base_gguf_repo", "meta-models/Muse-Glimmer-1.5-30B-GGUF")
        base_file = serving_cfg.get("recommended_base_file", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        draft_file = serving_cfg.get("recommended_draft_file", "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        mmproj_file = serving_cfg.get("recommended_mmproj_file", "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
        llama_block = f"""<details open>
<summary><strong>Run locally with llama.cpp (<code>llama-server</code>) + standalone F16 <code>--lora</code> on {target_hw}</strong></summary>

This GGUF repository ships a **standalone F16 LoRA adapter (`{lora_gguf_filename}`)** that stacks directly onto Meta's official QAD base GGUF ([`{base_gguf_repo}`](https://huggingface.co/{base_gguf_repo})), preserving Meta's trained INT4 grid, `mmproj` vision/video encoder, and DFlash-2 speculative decoding.

```bash
# Download the standalone F16 LoRA GGUF from this repository
hf download {gguf_repo} {lora_gguf_filename} --local-dir ./adapters

# Serve stacked onto Meta's official QAD INT4-Q4_K base GGUF (requires mainline llama.cpp w/ Muse Glimmer support)
llama-server \\
  -hf {base_gguf_repo}:{base_file} \\
  --lora ./adapters/{lora_gguf_filename} \\
  --host 127.0.0.1 \\
  --port 8000 \\
  -c {context_size} \\
  -ngl 999 -fa on --jinja \\
  --temp {sampling.get("temperature", 1.0)} \\
  --top-p {sampling.get("top_p", 0.95)} \\
  --top-k {sampling.get("top_k", 64)}
```

Optional companions from `{base_gguf_repo}`:
- **DFlash-2 speculative decoding:** add `-md` / drafter `{draft_file}` (where supported by your `llama.cpp` build)
- **Multimodal vision/video:** add `--mmproj` `{mmproj_file}` (vision weights stayed frozen during LoRA training)
- If your build does not auto-detect the embedded Jinja template, pass `--chat-template-file chat_template.jinja` from this repository.

</details>"""
    elif is_standalone_lora_gguf:
        base_gguf_repo = serving_cfg.get("official_base_gguf_repo", base_model)
        base_quant = serving_cfg.get("recommended_base_quant", quant)
        extra_lines = "".join(f"  {flag} \\\n" for flag in extra_flags if flag != "--jinja")
        llama_block = f"""<details open>
<summary><strong>Run locally with llama.cpp (<code>llama-server</code>) + standalone F16 <code>--lora</code> on {target_hw}</strong></summary>

This GGUF repository ships a **standalone F16 LoRA adapter (`{lora_gguf_filename}`)** that stacks directly onto [`{base_gguf_repo}`](https://huggingface.co/{base_gguf_repo}).

```bash
# Download the standalone F16 LoRA GGUF from this repository
hf download {gguf_repo} {lora_gguf_filename} --local-dir ./adapters

llama-server \\
  -hf {base_gguf_repo}:{base_quant} \\
  --lora ./adapters/{lora_gguf_filename} \\
  --host 127.0.0.1 \\
  --port 8000 \\
  -c {context_size} \\
  --jinja \\
{extra_lines}  --temp {sampling.get("temperature", 0.7)} \\
  --top-p {sampling.get("top_p", 0.95)} \\
  --top-k {sampling.get("top_k", 20)}
```

If your `llama.cpp` build does not auto-detect the embedded Jinja template, pass `--chat-template-file chat_template.jinja` from this repository.

</details>"""
    else:
        extra_lines = "".join(f"  {flag} \\\n" for flag in extra_flags if flag != "--jinja")
        llama_block = f"""<details open>
<summary><strong>Run locally with llama.cpp (<code>llama-server</code>) on {target_hw}</strong></summary>

```bash
llama-server \\
  -hf {gguf_repo}:{quant} \\
  --host 127.0.0.1 \\
  --port 8000 \\
  -c {context_size} \\
  --jinja \\
{extra_lines}  --temp {sampling.get("temperature", 0.7)} \\
  --top-p {sampling.get("top_p", 0.95)} \\
  --top-k {sampling.get("top_k", 20)}
```

If your `llama.cpp` build does not auto-detect the embedded Jinja template, pass `--chat-template-file chat_template.jinja` from this repository.

</details>"""

    return f"""{llama_block}

<details>
<summary><strong>Serve dynamically with vLLM (LoRA adapter)</strong></summary>

```bash
vllm serve {base_model} \\
  --enable-lora \\
  --lora-modules {harness_name}-adapter={lora_repo} \\
  --port 8000
```

</details>

<details>
<summary><strong>Load or merge with PEFT / Transformers</strong></summary>

```python
import torch
from peft import PeftModel
from transformers import {auto_loader}, AutoTokenizer

base_id = "{base_model}"
adapter_id = "{lora_repo}"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base_model = {auto_loader}.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)

# Optional: merge permanently
merged = model.merge_and_unload()
```

</details>"""


def render_model_card(
    base_cfg: dict[str, Any],
    harness_cfg: dict[str, Any],
    base_config_path: str,
    lora_repo: str,
    gguf_repo: str,
    dataset_repo: str,
    comparison: dict[str, Any] | None,
    training_summary: dict[str, Any] | None,
    variant: str,
) -> str:
    base_model = base_cfg["model"]["id"]
    model_short = base_cfg["model"].get("short_name", base_model.split("/")[-1])
    total_params = base_cfg["model"].get("total_params", "N/A")
    active_params = base_cfg["model"].get("active_params", "N/A")
    model_license = str(base_cfg["model"].get("license", "mit")).lower()
    arch = base_cfg["model"]["architecture"]
    template_style = base_cfg["chat_template"].get("template_style", "ornith")
    mask_cfg = base_cfg["chat_template"]["response_only_masking"]
    harness_name = harness_cfg["harness"]["name"]
    harness_display = harness_cfg["harness"]["display_name"]
    lora_cfg = base_cfg["unsloth_lora"]
    train_cfg = base_cfg["training"]
    export_cfg = base_cfg["export"]
    serving_cfg = base_cfg["local_serving"]
    quant = export_cfg["gguf_quantization"].upper()

    hp = (training_summary or {}).get("hyperparameters", {})
    is_standalone_lora_gguf = bool(
        hp.get(
            "export_lora_gguf",
            export_cfg.get("push_lora_gguf", False) and not export_cfg.get("push_merged_gguf", True),
        )
    )
    used_4bit = bool(hp.get("load_in_4bit", lora_cfg.get("load_in_4bit", False)))
    summary_backend = (training_summary or {}).get("backend")
    is_mlx_studio = summary_backend == "mlx_lm_4bit_studio"
    backend = "mlx" if is_mlx_studio else lora_cfg.get("backend", "unsloth")
    reasoning_mode = train_cfg.get("default_reasoning_mode") or harness_cfg["reasoning_policy"]["mode"]
    is_thinking_eval = reasoning_mode == "dual" or bool(harness_cfg["gbench"].get("thinking", False))

    is_gguf = variant == "gguf"
    title_repo = gguf_repo if is_gguf else lora_repo
    library_name = "gguf" if is_gguf else "peft"
    bench_table = render_benchmark_table(comparison, base_short=model_short)

    lora_r = hp.get("lora_r", lora_cfg["r"])
    lora_alpha = hp.get("lora_alpha", lora_cfg["lora_alpha"])
    lora_dropout = lora_cfg.get("lora_dropout", 0.0)
    target_modules = hp.get("target_modules", lora_cfg.get("target_modules_regex") or lora_cfg["target_modules"])
    max_seq_len = hp.get("max_seq_length", lora_cfg["max_seq_length"])
    lr = hp.get("lr", train_cfg["learning_rate"])
    epochs = hp.get("epochs", train_cfg["num_train_epochs"])
    extra_instr = hp.get("extra_instruction_parts", mask_cfg.get("extra_instruction_parts", []))
    inline_spans = hp.get("inline_masked_spans", mask_cfg.get("inline_masked_spans", []))

    if is_mlx_studio:
        precision_label = "4-bit MLX QLoRA (`bfloat16` PEFT LoRA export)"
        training_badge_label = "MLX_4bit_QLoRA"
    else:
        precision_label = "4-bit NF4 QLoRA (`bfloat16` compute)" if used_4bit else "Native `bfloat16` LoRA (`load_in_4bit: false`)"
        training_badge_label = (
            ("TRL_PEFT_QLoRA" if backend == "trl_peft" else "Unsloth_QLoRA")
            if used_4bit
            else ("TRL_PEFT_BF16" if backend == "trl_peft" else "Unsloth_BF16")
        )
    gguf_badge_label = "GGUF_LoRA_F16" if is_standalone_lora_gguf else f"GGUF_{quant}"
    gguf_companion_desc = (
        "Standalone F16 LoRA GGUF (`--lora`)"
        if is_standalone_lora_gguf
        else f"Merged quantized GGUF (`{quant}`)"
    )

    if training_summary:
        m = training_summary.get("metrics", {})
        eval_metrics = m.get("eval") or {}
        ds_counts = training_summary.get("dataset_counts") or {}
        eval_loss_val = (
            m.get("final_eval_loss")
            if isinstance(m.get("final_eval_loss"), (int, float))
            else eval_metrics.get("eval_loss")
        )
        eval_str = f", eval loss: `{eval_loss_val:.4f}`" if isinstance(eval_loss_val, (int, float)) else ""
        train_loss_val = m.get("train_loss")
        train_loss_str = f"{train_loss_val:.4f}" if isinstance(train_loss_val, (int, float)) else str(train_loss_val or "N/A")
        ds_line = (
            f"- **Training Dataset Split:** `{ds_counts['train']}` train / `{ds_counts['val']}` val rows\n"
            if "train" in ds_counts and "val" in ds_counts
            else ""
        )
        if is_mlx_studio:
            hw_line = (
                f"- **Training Hardware:** Apple Silicon Mac Studio (M1 Max, 64 GiB unified RAM; "
                f"MLX peak `{m.get('peak_mem_gib', 'N/A')} GiB`)\n"
            )
            step_desc = f"steps: `{m.get('global_step', 'N/A')}`, grad_accum: `{hp.get('grad_accum', 8)}`"
        else:
            hw_line = (
                f"- **Training GPU:** {training_summary.get('gpu', 'NVIDIA A100')} "
                f"({training_summary.get('vram_gib', 'N/A')} GiB)\n"
            )
            step_desc = f"epochs: `{epochs}`, steps: `{m.get('global_step', 'N/A')}`, runtime: `{m.get('train_minutes', 'N/A')} min`"
        train_metrics_block = (
            f"{hw_line}"
            f"{ds_line}"
            f"- **Final Loss:** train `{train_loss_str}`{eval_str} ({step_desc})\n"
        )
    else:
        default_gpu = lora_cfg.get("recommended_gpu", "Google Colab NVIDIA A100")
        train_metrics_block = f"- **Training GPU:** {default_gpu} ({precision_label})\n"

    tags = [
        "harness-adapter",
        harness_name,
        "lora",
        "mlx" if is_mlx_studio else ("trl" if backend == "trl_peft" else "unsloth"),
        "peft",
        arch,
        "tool-calling",
        "agentic-coding",
    ]
    if is_gguf:
        tags.extend(["gguf", "llama.cpp"])
    tags_yaml = "\n".join(f"  - {t}" for t in tags)

    if reasoning_mode == "dual":
        low_label = "low" if template_style == "muse_glimmer" else "off"
        reasoning_desc = f"`dual` (concise `high` reasoning + paired direct `{low_label}` tool calling)"
    else:
        reasoning_desc = f"`{reasoning_mode}`"

    deployment_section = _render_deployment_section(
        base_cfg=base_cfg,
        base_model=base_model,
        model_short=model_short,
        harness_name=harness_name,
        lora_repo=lora_repo,
        gguf_repo=gguf_repo,
        quant=quant,
        is_standalone_lora_gguf=is_standalone_lora_gguf,
        template_style=template_style,
    )

    prep_extra = " --reasoning-mode dual" if reasoning_mode == "dual" else ""
    smoke_extra = " --verify-lora-gguf" if template_style == "muse_glimmer" else ""
    if is_mlx_studio:
        train_cmd = (
            f"MLX_MAX_OPS_PER_BUFFER=10 python scripts/03_train_mlx_studio.py \\\n"
            f"  --dataset-repo {dataset_repo} \\\n"
            f"  --lora-repo {lora_repo} \\\n"
            f"  --gguf-repo {gguf_repo} \\\n"
            f"  --max-seq-length {max_seq_len} \\\n"
            f"  --lora-r {lora_r} --lora-alpha {lora_alpha} \\\n"
            f"  --max-steps {hp.get('max_steps', 40)} --grad-accum {hp.get('grad_accum', 8)} \\\n"
            f"  --lr {lr} --eval-steps {hp.get('eval_steps', 20)} --save-best-lora"
        )
    elif template_style == "qwen4":
        train_cmd = (
            f"uv run python scripts/03_train_qwen4_h200.py \\\n"
            f"  --dataset-repo {dataset_repo} \\\n"
            f"  --lora-repo {lora_repo} \\\n"
            f"  --gguf-repo {gguf_repo}"
        )
    else:
        train_flags = []
        if used_4bit:
            train_flags.append("--load-in-4bit")
        if is_standalone_lora_gguf:
            train_flags.append("--export-lora-gguf")
        extra_train_str = "".join(f" \\\n  {f}" for f in train_flags)
        train_cmd = (
            f"colab run --gpu A100 scripts/03_train_unsloth_colab.py \\\n"
            f"  --model-preset {template_style} \\\n"
            f"  --harness {harness_name} \\\n"
            f"  --dataset-repo {dataset_repo} \\\n"
            f"  --lora-repo {lora_repo} \\\n"
            f"  --gguf-repo {gguf_repo} \\\n"
            f"  --max-seq-length {max_seq_len} \\\n"
            f"  --lora-r {lora_r} --lora-alpha {lora_alpha} \\\n"
            f"  --lr {lr}{extra_train_str}"
        )

    eval_extra = " --thinking --max-output-tokens 8192" if is_thinking_eval else ""
    generated_date = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")

    return f"""---
base_model: {base_model}
library_name: {library_name}
license: {model_license}
pipeline_tag: text-generation
tags:
{tags_yaml}
---

# {title_repo}

Harness-specific LoRA adaptation of [`{base_model}`](https://huggingface.co/{base_model}) (`{arch}`, {total_params} total / {active_params} active parameters) tuned for **{harness_display}** (`{harness_name}`) with response-only SFT and reasoning policy {reasoning_desc} to minimize tool-call friction and token bloat on local Apple Silicon hardware.

[![Results](https://img.shields.io/badge/Results-gBench-blue)](#results)
[![LoRA](https://img.shields.io/badge/Adapter-PEFT_LoRA-green)](https://huggingface.co/{lora_repo})
[![GGUF](https://img.shields.io/badge/Local-{gguf_badge_label}-orange)](https://huggingface.co/{gguf_repo})
[![Serve](https://img.shields.io/badge/Serve-llama.cpp_%7C_vLLM-purple)](#deployment)
[![Training](https://img.shields.io/badge/Training-{training_badge_label}-red)](#training-details)

> **Companion repositories:**
> - **LoRA adapter (safetensors):** [`{lora_repo}`](https://huggingface.co/{lora_repo})
> - **{gguf_companion_desc}:** [`{gguf_repo}`](https://huggingface.co/{gguf_repo})

---

## Results

Evaluated locally with identical prompts, sampling parameters, and `gBench` suites against `{serving_cfg["endpoint"]}` on **{serving_cfg["target_hardware"]}** (`thinking: {str(is_thinking_eval).lower()}`).

{bench_table}

---

## Deployment

{deployment_section}

---

## Training Details

{train_metrics_block}- **Precision:** {precision_label}
- **LoRA Config:** `r={lora_r}`, `lora_alpha={lora_alpha}`, `lora_dropout={lora_dropout}`, `target_modules={target_modules!r}`
- **Loss Masking:** Response-only (`instruction_part={mask_cfg["instruction_part"]!r}`, `extra_instruction_parts={extra_instr!r}`, `response_part={mask_cfg["response_part"]!r}`, `inline_masked_spans={inline_spans!r}`)
- **Chat Template:** Preserves native `{template_style}` `chat_template.jinja`
- **Optimizer / Schedule:** `{"AdamW (MLX)" if is_mlx_studio else train_cfg["optim"]}`, `lr={lr}`, `{train_cfg["lr_scheduler_type"]}`, `max_seq_length={max_seq_len}`
- **Generated:** `{generated_date}`

<details>
<summary><strong>Reproduction Commands</strong></summary>

```bash
# 1. Local Gate 1 dataset prep & validation
uv run python scripts/01_prepare_dataset.py --base-config {base_config_path} --harness {harness_name} --from-harness-hub --include-seed{prep_extra} --push-to-hub {dataset_repo}

# 2. Gate 2 zero-GPU Colab CPU smoke test (CPU is default when --gpu is omitted)
colab run scripts/02_smoke_test_colab.py \\
  --model-preset {template_style} \\
  --dataset-repo {dataset_repo} \\
  --lora-repo {lora_repo} \\
  --gguf-repo {gguf_repo}{smoke_extra}

# 3. LoRA training + HF Hub safetensors & GGUF export
{train_cmd}

# 4. Local gBench before/after verification
uv run python scripts/04_run_gbench.py --base-config {base_config_path} --harness {harness_name} --label baseline{eval_extra}
uv run python scripts/04_run_gbench.py --base-config {base_config_path} --harness {harness_name} --label adapted{eval_extra}
```

</details>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate harness-hub / harness-adapter style README.md model cards.")
    parser.add_argument("--harness", default="pi")
    parser.add_argument(
        "--model-preset",
        choices=sorted(MODEL_PRESET_CONFIGS.keys()),
        default=None,
        help="Shorthand model preset (overrides --base-config).",
    )
    parser.add_argument("--base-config", default="configs/base_model.yaml")
    parser.add_argument("--namespace", default=os.getenv("HF_NAMESPACE", "your-hf-username"))
    parser.add_argument("--lora-repo", default=None)
    parser.add_argument("--gguf-repo", default=None)
    parser.add_argument("--dataset-repo", default=None)
    parser.add_argument("--comparison-json", default=None, help="Path to results/<harness>/<model_slug>/comparison.json")
    parser.add_argument("--training-summary", default=None, help="Optional local path to training_summary.json")
    parser.add_argument(
        "--fetch-training-summary",
        action="store_true",
        help="Download training_summary.json from the HF LoRA repo if --training-summary is not given.",
    )
    parser.add_argument("--output-dir", default=None, help="Where to write generated model cards.")
    parser.add_argument("--upload", action="store_true", help="Upload generated README.md files to HF Hub.")
    parser.add_argument(
        "--make-public",
        action="store_true",
        help="When used with --upload, also switch both HF repos to public visibility so harness-adapters-radar can crawl them.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_config_path = MODEL_PRESET_CONFIGS[args.model_preset] if args.model_preset else args.base_config
    base_cfg = load_base_config(base_config_path)
    harness_cfg = load_harness_config(args.harness)
    harness_name = harness_cfg["harness"]["name"]
    naming = base_cfg["export"]["repo_naming"]
    model_short = base_cfg["model"].get("short_name", base_cfg["model"]["id"].split("/")[-1])
    model_slug = base_cfg["model"].get("slug", model_short.lower())
    fmt_vars = {
        "namespace": args.namespace,
        "harness": harness_name,
        "model_short": model_short,
        "model_slug": model_slug,
    }

    lora_repo = args.lora_repo or naming["lora_template"].format(**fmt_vars)
    gguf_repo = args.gguf_repo or naming["gguf_template"].format(**fmt_vars)
    dataset_repo = args.dataset_repo or naming["dataset_template"].format(**fmt_vars)

    results_dir = resolve_repo_path(harness_cfg["gbench"]["results_dir"]) / model_slug
    comp_path = Path(args.comparison_json) if args.comparison_json else (results_dir / "comparison.json")
    if not comp_path.exists():
        # Fallback to legacy un-nested path
        legacy_comp = resolve_repo_path(harness_cfg["gbench"]["results_dir"]) / "comparison.json"
        if legacy_comp.exists():
            comp_path = legacy_comp
    comparison = json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else None
    if comparison is None:
        print(f"[info] No comparison.json found at {comp_path}; generating preview model card with TBD placeholders.")

    train_summary = None
    if args.training_summary and Path(args.training_summary).exists():
        train_summary = json.loads(Path(args.training_summary).read_text(encoding="utf-8"))
    elif args.fetch_training_summary:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, HFValidationError

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        try:
            summary_path = hf_hub_download(
                repo_id=lora_repo,
                filename="training_summary.json",
                repo_type="model",
                token=token,
            )
            train_summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
            print(f"[ok] Fetched training_summary.json from {lora_repo}.")
        except (EntryNotFoundError, HFValidationError, OSError, json.JSONDecodeError) as exc:
            print(f"[warn] Could not fetch training_summary.json from {lora_repo}: {exc}", file=sys.stderr)

    out_dir = Path(args.output_dir) if args.output_dir else (results_dir / "release_cards")
    out_dir.mkdir(parents=True, exist_ok=True)

    lora_card = render_model_card(
        base_cfg, harness_cfg, base_config_path, lora_repo, gguf_repo, dataset_repo, comparison, train_summary, variant="lora"
    )
    gguf_card = render_model_card(
        base_cfg, harness_cfg, base_config_path, lora_repo, gguf_repo, dataset_repo, comparison, train_summary, variant="gguf"
    )

    lora_readme = out_dir / "README_lora.md"
    gguf_readme = out_dir / "README_gguf.md"
    lora_readme.write_text(lora_card, encoding="utf-8")
    gguf_readme.write_text(gguf_card, encoding="utf-8")

    print(f"[ok] Generated harness-adapter release cards:\n     - {lora_readme}\n     - {gguf_readme}")

    if args.upload:
        if comparison is None:
            print("[FAIL] Refusing to --upload release cards without verified gBench comparison.json.", file=sys.stderr)
            return 1
        if comparison.get("recommendation") != "PUBLISH":
            print(
                f"[FAIL] Publish gate status is {comparison.get('recommendation')!r}. "
                "Verify benchmark deltas before uploading.",
                file=sys.stderr,
            )
            return 1

        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=token)
        api.upload_file(
            path_or_fileobj=str(lora_readme),
            path_in_repo="README.md",
            repo_id=lora_repo,
            repo_type="model",
            commit_message="Publish harness-adapter model card with gBench results",
        )
        api.upload_file(
            path_or_fileobj=str(gguf_readme),
            path_in_repo="README.md",
            repo_id=gguf_repo,
            repo_type="model",
            commit_message="Publish harness-adapter GGUF model card with gBench results",
        )
        print(f"[ok] Uploaded README.md to {lora_repo} and {gguf_repo}.")

        if args.make_public:
            for repo_id in (lora_repo, gguf_repo):
                api.update_repo_settings(repo_id=repo_id, repo_type="model", private=False)
            print(f"[ok] Switched {lora_repo} and {gguf_repo} to public (ready for harness-adapters-radar).")
        else:
            for repo_id in (lora_repo, gguf_repo):
                info = api.model_info(repo_id)
                if info.private:
                    print(
                        f"[note] {repo_id} is still private; re-run with --make-public (or flip on HF) "
                        "when you want harness-adapters-radar to index it."
                    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
