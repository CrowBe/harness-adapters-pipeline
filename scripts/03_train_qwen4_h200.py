#!/usr/bin/env python3
"""
Step 03 (Option A): Qwen4-35B-A3B BF16 LoRA Training & GGUF LoRA Export (Single NVIDIA H200 141GB).

Trains a dual-capable (thinking + non-thinking) Pi harness LoRA adapter for `Qwen/Qwen4-35B-A3B`
(`qwen4_moe`) using Qwen4's canonical `tiktoken` encoder (`Qwen4ChatEncoder.render_tokens_and_labels`),
freezing the vision tower, 256 routed MoE experts, and 20B Engram (PLE) n-gram table.

Designed to run on a single rented NVIDIA H200 (141GB) / B200 (180GB) on RunPod, Modal,
Prime Intellect, Lambda, or Hugging Face Jobs, and deploy to BOTH:
  - 36 GB Apple MacBook Pro M3 Max (`unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` + `--lora` + Engram on SSD)
  - 64 GB Apple Mac Studio M1 Max  (`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` + `--lora` + Engram on SSD)

Example (preflight-only check on CPU or GPU, $0 weight download):
    python scripts/03_train_qwen4_h200.py \\
        --harness pi \\
        --local-dataset-dir data/processed/pi/qwen4-35b-a3b \\
        --lora-repo CrowBe/Qwen4-35B-A3B-pi-think-lora \\
        --gguf-repo CrowBe/Qwen4-35B-A3B-pi-think-GGUF \\
        --dry-run-preflight

Example (full H200 141GB training + PEFT & GGUF LoRA export):
    python scripts/03_train_qwen4_h200.py \\
        --harness pi \\
        --dataset-repo CrowBe/qwen4-35b-a3b-pi-think-sft \\
        --lora-repo CrowBe/Qwen4-35B-A3B-pi-think-lora \\
        --gguf-repo CrowBe/Qwen4-35B-A3B-pi-think-GGUF \\
        --max-seq-length 8192 \\
        --lora-r 32 --lora-alpha 64 \\
        --epochs 2 --batch-size 1 --grad-accum 8 --lr 5e-5
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


BASE_MODEL_ID = "Qwen/Qwen4-35B-A3B"

# Targets all 40 language-model layers without touching:
# - vision tower (`model.visual.*`)
# - 256 routed MoE experts (`*.mlp.experts.*`)
# - 20B Engram/PLE table (`*.ple.*`)
# - MTP head (`mtp.*`)
# - Gated DeltaNet fused `_SHARED_INPUT_MERGES` projections (`in_proj_qkv/z/a/b`), so
#   mainline `llama.cpp/convert_lora_to_gguf.py` can emit a standalone F16 `--lora` GGUF.
GGUF_LORA_TARGET_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.out_proj"
    r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$"
)

ATTENTION_ONLY_TARGET_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj))$"
)


def resolve_hf_token() -> str | None:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.is_file():
        val = token_path.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BF16 LoRA training + PEFT/GGUF LoRA export for Qwen/Qwen4-35B-A3B on a single H200."
    )
    parser.add_argument("--base-model", default=BASE_MODEL_ID, help=f"Base HF model ID (default: {BASE_MODEL_ID}).")
    parser.add_argument("--harness", default="pi", help="Harness name (e.g. pi).")
    parser.add_argument(
        "--dataset-repo",
        default=None,
        help="HF dataset repo containing train.jsonl & val.jsonl (from Gate 1).",
    )
    parser.add_argument(
        "--local-dataset-dir",
        default=None,
        help="Optional local directory containing train.jsonl & val.jsonl (overrides --dataset-repo).",
    )
    parser.add_argument("--lora-repo", required=True, help="Target HF repo for PEFT safetensors LoRA adapter.")
    parser.add_argument(
        "--gguf-repo",
        default=None,
        help="Optional target HF repo for standalone F16 GGUF LoRA adapter (`--lora`) and/or merged GGUF.",
    )
    parser.add_argument(
        "--backend",
        choices=["trl_peft", "unsloth"],
        default="trl_peft",
        help=(
            "Training backend: `trl_peft` (native transformers>=5.26 + PEFT + BF16 grad checkpointing, "
            "most predictable on H200) or `unsloth` (Unsloth FastModel)."
        ),
    )
    parser.add_argument(
        "--lora-scope",
        choices=["gguf_lora", "attention_only"],
        default="gguf_lora",
        help=(
            "`gguf_lora` (default): targets QSA q/k/v/o_proj + DeltaNet out_proj + shared_expert gate/up/down_proj "
            "across all 40 layers (100%% compatible with standalone llama.cpp `--lora`). "
            "`attention_only`: targets all QSA + DeltaNet attention projections."
        ),
    )
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Override epochs with fixed step count (e.g. 30 for pilot).")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument(
        "--engram-cpu-offload",
        action="store_true",
        help=(
            "Keep the frozen 20B Engram (`ple.ple_embedding.ngram_embedding`) and vision tower (`model.visual`) "
            "in host CPU RAM via `device_map`. Cuts GPU weight footprint from ~106 GiB -> ~64 GiB (BF16) or "
            "~34 GiB (FP8 on Hopper/Blackwell), enabling 80-96 GiB GPUs (e.g. A100 80GB / H100 / RTX PRO 6000)."
        ),
    )
    parser.add_argument(
        "--min-vram-gib",
        type=float,
        default=None,
        help="Minimum GPU VRAM guard (default: 120 GiB full-GPU, or 75 GiB with --engram-cpu-offload).",
    )
    parser.add_argument("--work-dir", default="/tmp/qwen4_h200_run", help="Working directory for checkpoints and exports.")
    parser.add_argument("--skip-gguf-lora", action="store_true", help="Skip converting PEFT adapter to standalone F16 GGUF LoRA.")
    parser.add_argument(
        "--export-merged-gguf",
        action="store_true",
        help="Also merge LoRA into BF16 weights and convert via llama.cpp (requires ~320 GiB free disk + CPU RAM).",
    )
    parser.add_argument("--gguf-quant", default="q4_k_m", help="Quantization type if --export-merged-gguf is set.")
    parser.add_argument("--public", action="store_true", help="Create public HF repos (default: private).")
    parser.add_argument(
        "--dry-run-preflight",
        action="store_true",
        help="Verify HF auth, disk, tokenizer, and exact Qwen4ChatEncoder tokenization/masking, then exit without loading weights.",
    )
    return parser.parse_args()


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def fetch_dataset_files(args: argparse.Namespace, token: str | None, work_dir: Path) -> tuple[Path, Path | None]:
    if args.local_dataset_dir:
        base = Path(args.local_dataset_dir).expanduser().resolve()
        train_path = base / "train.jsonl"
        val_path = base / "val.jsonl"
        if not train_path.is_file():
            raise FileNotFoundError(f"Missing train.jsonl in {base}")
        return train_path, (val_path if val_path.is_file() else None)

    if not args.dataset_repo:
        raise ValueError("Provide either --dataset-repo or --local-dataset-dir.")

    from huggingface_hub import hf_hub_download

    ds_dir = work_dir / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    train_path = Path(
        hf_hub_download(
            repo_id=args.dataset_repo,
            filename="train.jsonl",
            repo_type="dataset",
            local_dir=str(ds_dir),
            token=token,
        )
    )
    val_path: Path | None = None
    try:
        val_path = Path(
            hf_hub_download(
                repo_id=args.dataset_repo,
                filename="val.jsonl",
                repo_type="dataset",
                local_dir=str(ds_dir),
                token=token,
            )
        )
    except Exception:  # noqa: BLE001
        val_path = None
    return train_path, val_path


def pretokenize_with_qwen4_encoder(
    rows: list[dict[str, Any]],
    tokenizer,
    max_seq_length: int,
    split_name: str,
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
    """
    Pre-tokenize conversations BEFORE loading model weights using Qwen4's canonical
    `Qwen4ChatEncoder.render_tokens_and_labels` (anti-injection `allow_special=False`
    + exact `-100` masking on system, user, `<|im_start|>tool`, and prefilled `<think>` tags).
    """
    tok_mod = sys.modules.get(type(tokenizer).__module__)
    encoder_cls = getattr(tok_mod, "Qwen4ChatEncoder", None) if tok_mod is not None else None
    if encoder_cls is None:
        raise RuntimeError(
            "Could not resolve Qwen4ChatEncoder from tokenizer module. "
            "Ensure `trust_remote_code=True` and `tiktoken` are installed."
        )
    encoder = encoder_cls(tokenizer)

    tokenized: list[dict[str, list[int]]] = []
    lengths: list[int] = []
    unmasked_ratios: list[float] = []
    truncated_count = 0
    dropped_zero_loss = 0
    thinking_rows = 0
    non_thinking_rows = 0

    for row in rows:
        enable_thinking = bool(row.get("enable_thinking", True))
        reasoning_effort = row.get("reasoning_effort") or ("high" if enable_thinking else "off")
        preserve_thinking = bool(row.get("preserve_thinking", enable_thinking))

        ids, labels = encoder.render_tokens_and_labels(
            row["messages"],
            tools=row.get("tools"),
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        if len(ids) > max_seq_length:
            truncated_count += 1
            ids = ids[:max_seq_length]
            labels = labels[:max_seq_length]

        unmasked = sum(1 for lbl in labels if lbl != -100)
        if unmasked == 0:
            dropped_zero_loss += 1
            continue

        tokenized.append(
            {
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "labels": labels,
            }
        )
        lengths.append(len(ids))
        unmasked_ratios.append(unmasked / len(ids))
        if enable_thinking:
            thinking_rows += 1
        else:
            non_thinking_rows += 1

    if not tokenized:
        raise RuntimeError(f"[{split_name}] Zero valid tokenized rows after pre-tokenization!")

    lengths_sorted = sorted(lengths)
    n = len(lengths_sorted)
    stats = {
        "split": split_name,
        "rows_in": len(rows),
        "rows_out": n,
        "thinking_rows": thinking_rows,
        "non_thinking_rows": non_thinking_rows,
        "truncated_rows": truncated_count,
        "dropped_zero_loss": dropped_zero_loss,
        "tokens_min": lengths_sorted[0],
        "tokens_p50": lengths_sorted[n // 2],
        "tokens_p95": lengths_sorted[int(n * 0.95)],
        "tokens_max": lengths_sorted[-1],
        "trainable_ratio_mean": round(sum(unmasked_ratios) / len(unmasked_ratios), 4),
    }
    return tokenized, stats


class ExactLabelDataCollator:
    """Pad pre-tokenized `(input_ids, attention_mask, labels)` without altering `-100` masks."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids = []
        batch_mask = []
        batch_labels = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            batch_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def ensure_llamacpp_repo(llama_dir: Path) -> Path:
    if not llama_dir.exists():
        print(f"[gguf] Cloning mainline llama.cpp -> {llama_dir} ...", flush=True)
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)]
        )
    return llama_dir


def export_standalone_lora_gguf(
    lora_dir: Path,
    base_model_id: str,
    gguf_repo: str,
    harness: str,
    api,
    summary_path: Path,
    work_dir: Path,
    private: bool,
) -> Path:
    """Convert PEFT safetensors LoRA -> standalone F16 GGUF LoRA via llama.cpp/convert_lora_to_gguf.py."""
    llama_dir = ensure_llamacpp_repo(work_dir / "llama.cpp")
    out_gguf = work_dir / f"Qwen4-35B-A3B-{harness}-think-lora-F16.gguf"

    cmd = [
        sys.executable,
        str(llama_dir / "convert_lora_to_gguf.py"),
        "--base-model-id",
        base_model_id,
        "--outtype",
        "f16",
        "--outfile",
        str(out_gguf),
        str(lora_dir),
    ]
    print(f"[gguf] Running: {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd)
    if not out_gguf.is_file() or out_gguf.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty GGUF LoRA at {out_gguf}")

    size_mib = out_gguf.stat().st_size / (1024**2)
    print(f"[gguf] Exported standalone F16 LoRA GGUF: {out_gguf.name} ({size_mib:.1f} MiB)", flush=True)

    api.create_repo(repo_id=gguf_repo, repo_type="model", private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(out_gguf),
        path_in_repo=out_gguf.name,
        repo_id=gguf_repo,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=str(summary_path),
        path_in_repo="training_summary.json",
        repo_id=gguf_repo,
        repo_type="model",
    )
    print(f"[hf] Uploaded {out_gguf.name} -> https://huggingface.co/{gguf_repo}", flush=True)
    return out_gguf


def main() -> int:
    t0 = time.time()
    args = parse_args()
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    print("=== Step 03 (Option A): Qwen4-35B-A3B BF16 LoRA on H200 ===", flush=True)
    print(
        f"[cfg] base={args.base_model} | backend={args.backend} | lora_scope={args.lora_scope} | "
        f"seq={args.max_seq_length} | r={args.lora_r} alpha={args.lora_alpha} | "
        f"lr={args.lr} | epochs={args.epochs} max_steps={args.max_steps}",
        flush=True,
    )

    # 1. Preflight checks: disk, HF auth, GPU VRAM
    free_gib = shutil.disk_usage(work_dir).free / (1024**3)
    print(f"[preflight] Free disk at {work_dir}: {free_gib:.1f} GiB", flush=True)
    if not args.dry_run_preflight:
        min_disk = 320.0 if args.export_merged_gguf else 170.0
        if free_gib < min_disk:
            print(
                f"[FAIL] Only {free_gib:.1f} GiB free disk (need >= {min_disk:.0f} GiB for 106 GiB BF16 cache + outputs).",
                file=sys.stderr,
            )
            return 1

    token = resolve_hf_token()
    if not token and not args.dry_run_preflight:
        print("[FAIL] HF_TOKEN / HUGGING_FACE_HUB_TOKEN is required for pushing LoRA/GGUF repos.", file=sys.stderr)
        return 1

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if token:
        who = api.whoami()
        print(f"[preflight] HF authenticated as: {who.get('name', 'unknown')}", flush=True)
    else:
        print("[preflight] HF token unset (allowed in --dry-run-preflight).", flush=True)

    gpu_name = "CPU (dry-run)"
    vram_gib = 0.0
    min_vram_gib = args.min_vram_gib if args.min_vram_gib is not None else (75.0 if args.engram_cpu_offload else 120.0)
    if not args.dry_run_preflight:
        import torch

        if not torch.cuda.is_available():
            print("[FAIL] CUDA GPU required for BF16 Qwen4-35B-A3B training.", file=sys.stderr)
            return 1
        gpu_name = torch.cuda.get_device_name(0)
        vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(
            f"[preflight] GPU: {gpu_name} ({vram_gib:.1f} GiB VRAM) | "
            f"engram_cpu_offload={args.engram_cpu_offload}",
            flush=True,
        )
        if vram_gib < min_vram_gib:
            print(
                f"[FAIL] GPU VRAM ({vram_gib:.1f} GiB) < required ({min_vram_gib:.1f} GiB). "
                "Use a single H200 (141 GiB), or an 80-96 GiB GPU with --engram-cpu-offload.",
                file=sys.stderr,
            )
            return 1

    # 2. Fetch dataset & pre-tokenize BEFORE loading the 106 GiB model (per Unsloth's Qwen4 guide)
    train_path, val_path = fetch_dataset_files(args, token, work_dir)
    raw_train = load_jsonl_rows(train_path)
    raw_val = load_jsonl_rows(val_path) if val_path else []
    print(f"[data] Loaded raw splits: train={len(raw_train)}, val={len(raw_val)}", flush=True)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True, token=token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_tok, train_stats = pretokenize_with_qwen4_encoder(raw_train, tokenizer, args.max_seq_length, "train")
    val_tok, val_stats = (
        pretokenize_with_qwen4_encoder(raw_val, tokenizer, args.max_seq_length, "val")
        if raw_val
        else ([], {})
    )
    print(f"[data] Pre-tokenized train: {json.dumps(train_stats)}", flush=True)
    if val_stats:
        print(f"[data] Pre-tokenized val:   {json.dumps(val_stats)}", flush=True)

    # Sanity-check batch 0 masking before touching 106 GiB weights
    b0 = train_tok[0]
    b0_unmasked = sum(1 for x in b0["labels"] if x != -100)
    b0_total = len(b0["labels"])
    assert 0 < b0_unmasked < b0_total, f"Batch 0 masking broken: {b0_unmasked}/{b0_total} unmasked"
    print(
        f"[preflight] Batch 0 masking verified: {b0_unmasked}/{b0_total} trainable tokens "
        f"({b0_unmasked / b0_total:.1%})",
        flush=True,
    )

    if args.dry_run_preflight:
        print("[PASS] Dry-run preflight complete (zero GPU weights downloaded).", flush=True)
        return 0

    # 3. Load Qwen4-35B-A3B in BF16 (load_in_4bit=False) and attach LoRA
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, Trainer, TrainingArguments

    target_regex = GGUF_LORA_TARGET_REGEX if args.lora_scope == "gguf_lora" else ATTENTION_ONLY_TARGET_REGEX

    if args.backend == "unsloth":
        from unsloth import FastModel

        print(f"[model] Loading {args.base_model} via Unsloth FastModel (BF16) ...", flush=True)
        model, _processor = FastModel.from_pretrained(
            model_name=args.base_model,
            max_seq_length=args.max_seq_length,
            dtype=torch.bfloat16,
            load_in_4bit=False,
            full_finetuning=False,
            trust_remote_code=True,
            token=token,
        )
        if args.lora_scope == "attention_only":
            model = FastModel.get_peft_model(
                model,
                finetune_vision_layers=False,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=False,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=args.seed,
            )
        else:
            lora_cfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=target_regex,
            )
            model = get_peft_model(model, lora_cfg)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
    else:
        print(f"[model] Loading {args.base_model} via native Transformers BF16 + PEFT ...", flush=True)
        if args.engram_cpu_offload:
            # Pin frozen 20B Engram table (`layers.1.ple.ple_embedding.ngram_embedding`) and unused
            # vision tower to host CPU RAM; `Qwen4MoeTextNGramEmbedding.forward` moves lookup outputs
            # back to GPU automatically (`ngram_ids.to(execution_device)` -> `.to(ngram_ids.device)`).
            device_map: dict[str, Any] = {
                "": 0,
                "model.visual": "cpu",
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": "cpu",
            }
            print(f"[model] Using CPU-Engram device_map: {device_map}", flush=True)
        else:
            device_map = {"": 0}
        model = AutoModelForImageTextToText.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True,
            token=token,
        )
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False

        # Verify target regex matches expected language layers before attaching LoRA
        matched_names = [
            name
            for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear) and re.match(target_regex, name)
        ]
        if not matched_names:
            raise RuntimeError(f"Target regex matched 0 Linear modules: {target_regex}")
        print(
            f"[lora] Target regex matched {len(matched_names)} Linear modules "
            f"(sample: {matched_names[:4]} ... {matched_names[-2:]})",
            flush=True,
        )

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_regex,
        )
        model = get_peft_model(model, lora_cfg)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    model.print_trainable_parameters()

    # 4. Train with exact pre-tokenized labels (no re-tokenization, packing=False)
    train_ds = Dataset.from_list(train_tok)
    val_ds = Dataset.from_list(val_tok) if val_tok else None
    collator = ExactLabelDataCollator(pad_token_id=tokenizer.pad_token_id)

    output_dir = work_dir / "trainer_out"
    train_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        bf16=True,
        fp16=False,
        logging_steps=5,
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=25,
        save_strategy="no",
        remove_unused_columns=False,
        dataloader_num_workers=0,  # Avoid RAM duplication while 106 GiB model is resident
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    print("[train] Starting BF16 LoRA training ...", flush=True)
    train_start = time.time()
    train_result = trainer.train()
    train_minutes = (time.time() - train_start) / 60.0
    eval_metrics = trainer.evaluate() if val_ds is not None else {}
    peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3)
    print(
        f"[train] Done in {train_minutes:.1f} min | train_loss={train_result.training_loss:.4f} | "
        f"eval={eval_metrics} | peak_vram={peak_vram_gib:.1f} GiB",
        flush=True,
    )

    # 5. Save & push PEFT safetensors LoRA adapter
    lora_dir = work_dir / "lora_adapter"
    lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    summary = {
        "base_model": args.base_model,
        "harness": args.harness,
        "backend": args.backend,
        "lora_scope": args.lora_scope,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "max_seq_length": args.max_seq_length,
        "lr": args.lr,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "gpu": gpu_name,
        "vram_gib": round(vram_gib, 1),
        "peak_vram_gib": round(peak_vram_gib, 1),
        "train_minutes": round(train_minutes, 2),
        "train_loss": round(float(train_result.training_loss), 4),
        "eval_loss": round(float(eval_metrics["eval_loss"]), 4) if "eval_loss" in eval_metrics else None,
        "metrics": {
            "train_loss": round(float(train_result.training_loss), 4),
            "eval_loss": round(float(eval_metrics["eval_loss"]), 4) if "eval_loss" in eval_metrics else None,
            "global_step": int(train_result.global_step),
            "train_minutes": round(train_minutes, 2),
        },
        "train_dataset_stats": train_stats,
        "val_dataset_stats": val_stats,
        "lora_repo": args.lora_repo,
        "gguf_repo": args.gguf_repo,
    }
    summary_path = lora_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    private = not args.public
    api.create_repo(repo_id=args.lora_repo, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(lora_dir),
        repo_id=args.lora_repo,
        repo_type="model",
    )
    print(f"[hf] Uploaded PEFT LoRA -> https://huggingface.co/{args.lora_repo}", flush=True)

    # Release GPU memory before GGUF conversion
    del trainer
    if not args.export_merged_gguf:
        del model
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Export standalone F16 GGUF LoRA (`--lora`) for both 36GB MBP & 64GB Mac Studio
    if args.gguf_repo and not args.skip_gguf_lora:
        export_standalone_lora_gguf(
            lora_dir=lora_dir,
            base_model_id=args.base_model,
            gguf_repo=args.gguf_repo,
            harness=args.harness,
            api=api,
            summary_path=summary_path,
            work_dir=work_dir,
            private=private,
        )

    total_min = (time.time() - t0) / 60.0
    print(f"[DONE] Total wall-clock: {total_min:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
