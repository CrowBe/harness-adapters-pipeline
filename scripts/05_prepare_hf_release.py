#!/usr/bin/env python3
"""
Step 05: Generate `harness-hub`-Style Hugging Face Model Card (`README.md`).

Populates a standardized `harness-hub` README.md using:
  - `configs/base_model.yaml`
  - `configs/harnesses/<harness>.yaml`
  - `results/<harness>/comparison.json` (actual before/after gBench metrics)
  - Optional `training_summary.json` (from Colab training run)

Optionally uploads the generated README.md to the HF LoRA and GGUF repos when `--upload` is passed.

Example:
    uv run python scripts/05_prepare_hf_release.py --harness pi --namespace your-hf-user
    uv run python scripts/05_prepare_hf_release.py --harness pi --namespace your-hf-user --upload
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

from harness_tuning.config import (  # noqa: E402
    load_base_config,
    load_harness_config,
    resolve_repo_path,
)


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
    reasoning_mode = harness_cfg["reasoning_policy"]["mode"]
    lora_cfg = base_cfg["unsloth_lora"]
    train_cfg = base_cfg["training"]
    serving_cfg = base_cfg["local_serving"]
    quant = base_cfg["export"]["gguf_quantization"].upper()

    is_gguf = variant == "gguf"
    title_repo = gguf_repo if is_gguf else lora_repo
    library_name = "gguf" if is_gguf else "peft"
    bench_table = render_benchmark_table(comparison, base_short=model_short)

    train_metrics_block = ""
    if training_summary:
        m = training_summary.get("metrics", {})
        train_metrics_block = (
            f"- **Training GPU:** {training_summary.get('gpu', 'NVIDIA A100 80GB')} "
            f"({training_summary.get('vram_gib', 80)} GiB)\n"
            f"- **Final Train Loss:** `{m.get('train_loss', 'N/A')}` "
            f"(steps: `{m.get('global_step', 'N/A')}`, runtime: `{m.get('train_minutes', 'N/A')} min`)\n"
        )
    else:
        train_metrics_block = "- **Training GPU:** Google Colab NVIDIA A100 80GB (`bf16` LoRA, `load_in_4bit: false`)\n"

    generated_date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")

    return f"""---
base_model: {base_model}
library_name: {library_name}
license: {model_license}
pipeline_tag: text-generation
tags:
  - harness-adapted
  - {harness_name}
  - lora
  - unsloth
  - {arch}
  - tool-calling
  - agentic-coding
---

# {title_repo}

Harness-specific LoRA adaptation of [`{base_model}`](https://huggingface.co/{base_model}) (`{arch}`, {total_params} total / {active_params} active parameters) tuned for **{harness_display}** (`{harness_name}`) with response-only SFT and `reasoning_policy: {reasoning_mode}` to minimize tool-call friction and token bloat on local Apple Silicon hardware.

[![Results](https://img.shields.io/badge/Results-gBench-blue)](#results)
[![LoRA](https://img.shields.io/badge/Adapter-PEFT_LoRA-green)](https://huggingface.co/{lora_repo})
[![GGUF](https://img.shields.io/badge/Local-GGUF_{quant}-orange)](https://huggingface.co/{gguf_repo})
[![Serve](https://img.shields.io/badge/Serve-llama.cpp_%7C_vLLM-purple)](#deployment)
[![Training](https://img.shields.io/badge/Training-Unsloth_BF16-red)](#training-details)

> **Companion repositories:**
> - **LoRA adapter (safetensors):** [`{lora_repo}`](https://huggingface.co/{lora_repo})
> - **Merged quantized GGUF (`{quant}`):** [`{gguf_repo}`](https://huggingface.co/{gguf_repo})

---

## Results

Evaluated locally with identical prompts, sampling parameters, and `gBench` suites against `{serving_cfg["endpoint"]}` on **{serving_cfg["target_hardware"]}** (`thinking: {str(harness_cfg["gbench"].get("thinking", False)).lower()}`).

{bench_table}

---

## Deployment

<details open>
<summary><strong>Run locally with llama.cpp (`llama-server`) on Mac Studio M1 Max (64GB)</strong></summary>

```bash
llama-server \\
  -hf {gguf_repo}:{quant} \\
  --host 127.0.0.1 \\
  --port 8000 \\
  -c {serving_cfg["context_size"]} \\
  --jinja \\
  --temp {serving_cfg["sampling_general"]["temperature"]} \\
  --top-p {serving_cfg["sampling_general"]["top_p"]} \\
  --top-k {serving_cfg["sampling_general"]["top_k"]}
```

If your `llama.cpp` build does not auto-detect the embedded Jinja template, pass `--chat-template-file chat_template.jinja` from this repository.

</details>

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
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "{base_model}"
adapter_id = "{lora_repo}"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base_model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)

# Optional: merge permanently
merged = model.merge_and_unload()
```

</details>

---

## Training Details

{train_metrics_block}- **Precision:** Native `bfloat16` LoRA (`load_in_4bit: false` to avoid sparse MoE quantization drift)
- **LoRA Config:** `r={lora_cfg["r"]}`, `lora_alpha={lora_cfg["lora_alpha"]}`, `lora_dropout={lora_cfg["lora_dropout"]}`, `target_modules={lora_cfg["target_modules"]}`
- **Loss Masking:** Response-only (`instruction_part={mask_cfg["instruction_part"]!r}`, `response_part={mask_cfg["response_part"]!r}`, `inline_masked_spans={mask_cfg.get("inline_masked_spans", [])}`)
- **Chat Template:** Preserves native `{template_style}` `chat_template.jinja`
- **Optimizer / Schedule:** `{train_cfg["optim"]}`, `lr={train_cfg["learning_rate"]}`, `{train_cfg["lr_scheduler_type"]}`, `max_seq_length={lora_cfg["max_seq_length"]}`
- **Generated:** `{generated_date}`

<details>
<summary><strong>Reproduction Commands</strong></summary>

```bash
# 1. Local Gate 1 dataset prep & validation
uv run python scripts/01_prepare_dataset.py --base-config {base_config_path} --harness {harness_name} --from-harness-hub --include-seed --push-to-hub {dataset_repo}

# 2. Gate 2 zero-GPU Colab CPU smoke test (CPU is default when --gpu is omitted)
colab run scripts/02_smoke_test_colab.py \\
  --model-preset {template_style} \\
  --dataset-repo {dataset_repo} \\
  --lora-repo {lora_repo} \\
  --gguf-repo {gguf_repo}

# 3. A100 BF16 LoRA training + HF Hub safetensors & GGUF export
colab run --gpu A100 scripts/03_train_unsloth_colab.py \\
  --model-preset {template_style} \\
  --harness {harness_name} \\
  --dataset-repo {dataset_repo} \\
  --lora-repo {lora_repo} \\
  --gguf-repo {gguf_repo}

# 4. Local gBench before/after verification
uv run python scripts/04_run_gbench.py --base-config {base_config_path} --harness {harness_name} --label baseline
uv run python scripts/04_run_gbench.py --base-config {base_config_path} --harness {harness_name} --label adapted
```

</details>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate harness-hub style README.md model cards.")
    parser.add_argument("--harness", default="pi")
    parser.add_argument("--base-config", default="configs/base_model.yaml")
    parser.add_argument("--namespace", default=os.getenv("HF_NAMESPACE", "your-hf-username"))
    parser.add_argument("--lora-repo", default=None)
    parser.add_argument("--gguf-repo", default=None)
    parser.add_argument("--dataset-repo", default=None)
    parser.add_argument("--comparison-json", default=None, help="Path to results/<harness>/comparison.json")
    parser.add_argument("--training-summary", default=None, help="Optional path to training_summary.json")
    parser.add_argument("--output-dir", default=None, help="Where to write generated model cards.")
    parser.add_argument("--upload", action="store_true", help="Upload generated README.md files to HF Hub.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_cfg = load_base_config(args.base_config)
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

    out_dir = Path(args.output_dir) if args.output_dir else (results_dir / "release_cards")
    out_dir.mkdir(parents=True, exist_ok=True)

    lora_card = render_model_card(
        base_cfg, harness_cfg, args.base_config, lora_repo, gguf_repo, dataset_repo, comparison, train_summary, variant="lora"
    )
    gguf_card = render_model_card(
        base_cfg, harness_cfg, args.base_config, lora_repo, gguf_repo, dataset_repo, comparison, train_summary, variant="gguf"
    )

    lora_readme = out_dir / "README_lora.md"
    gguf_readme = out_dir / "README_gguf.md"
    lora_readme.write_text(lora_card, encoding="utf-8")
    gguf_readme.write_text(gguf_card, encoding="utf-8")

    print(f"[ok] Generated harness-hub release cards:\n     - {lora_readme}\n     - {gguf_readme}")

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
            commit_message="Publish harness-hub model card with gBench results",
        )
        api.upload_file(
            path_or_fileobj=str(gguf_readme),
            path_in_repo="README.md",
            repo_id=gguf_repo,
            repo_type="model",
            commit_message="Publish harness-hub GGUF model card with gBench results",
        )
        print(f"[ok] Uploaded README.md to {lora_repo} and {gguf_repo}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
