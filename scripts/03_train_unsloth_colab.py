#!/usr/bin/env python3
"""
Step 03: Self-Contained Unsloth BF16 LoRA Training & HF Hub Export (Google Colab A100 80GB).

Supports both `ornith` (`ornith-ai/Ornith-1.5-35B-A3B`) and `gemma4` (`google/gemma-4-26B-A4B-it`)
via `--model-preset`:

    # Ornith-1.5-35B-A3B
    colab run --gpu A100 scripts/03_train_unsloth_colab.py \
        --model-preset ornith --harness pi \
        --dataset-repo <hf_user>/ornith-1.5-35b-a3b-pi-sft \
        --lora-repo <hf_user>/Ornith-1.5-35B-A3B-pi-lora \
        --gguf-repo <hf_user>/Ornith-1.5-35B-A3B-pi-GGUF

    # Gemma-4-26B-A4B-it
    colab run --gpu A100 scripts/03_train_unsloth_colab.py \
        --model-preset gemma4 --harness pi \
        --dataset-repo <hf_user>/gemma-4-26b-a4b-pi-sft \
        --lora-repo <hf_user>/Gemma-4-26B-A4B-it-pi-lora \
        --gguf-repo <hf_user>/Gemma-4-26B-A4B-it-pi-GGUF

Key guardrails built in:
  1. Verifies GPU VRAM (>= 70 GiB for Ornith 35B, >= 48 GiB for Gemma 4 26B) and HF write auth
     BEFORE downloading model weights.
  2. Loads in native `bf16` (`load_in_4bit=False`) for MoE routing stability.
  3. Preserves the model's exact `chat_template.jinja` (never clobbered by generic templates).
  4. Applies `train_on_responses_only` + inline `<|tool_response>...<tool_response|>` token
     masking for Gemma 4, and verifies non-zero unmasked labels on batch 0 before training.
  5. Pushes both safetensors LoRA adapter AND merged `Q4_K_M` GGUF directly to Hugging Face Hub
     before exiting cleanly so `colab run` immediately releases the A100 VM.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "ornith": {
        "base_model": "ornith-ai/Ornith-1.5-35B-A3B",
        "max_seq_length": 6144,
        "min_vram_gib": 70.0,
        "instruction_part": "<|im_start|>user\n",
        "response_part": "<|im_start|>assistant\n",
        "inline_masked_spans": [],
        "required_markers": ["<think>", "</think>", "<tool_call>", "<function=", "<parameter=", "<tool_response>"],
    },
    "gemma4": {
        "base_model": "google/gemma-4-26B-A4B-it",
        "max_seq_length": 8192,
        "min_vram_gib": 48.0,
        "instruction_part": "<|turn>user\n",
        "response_part": "<|turn>model\n",
        "inline_masked_spans": [("<|tool_response>", "<tool_response|>")],
        "required_markers": ["<|turn>model", "<turn|>", "<|tool_call>call:", "<tool_call|>", "<|tool_response>", "<tool_response|>"],
    },
}

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def resolve_hf_token() -> str | None:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        secret = userdata.get("HF_TOKEN")
        if secret:
            os.environ["HF_TOKEN"] = secret.strip()
            return secret.strip()
    except Exception:  # noqa: BLE001
        pass
    return None


def find_subsequence(seq: list[int], sub: list[int], start: int = 0) -> int:
    n, m = len(seq), len(sub)
    if m == 0:
        return -1
    for i in range(start, n - m + 1):
        if seq[i : i + m] == sub:
            return i
    return -1


def mask_inline_spans_in_dataset(dataset, tokenizer, inline_spans: list[tuple[str, str]]):
    """Mask inline tool-response tokens (e.g. Gemma 4 `<|tool_response>...<tool_response|>`) to -100."""
    if not inline_spans or dataset is None:
        return dataset

    id_pairs = [
        (
            tokenizer.encode(start_tok, add_special_tokens=False),
            tokenizer.encode(end_tok, add_special_tokens=False),
        )
        for start_tok, end_tok in inline_spans
    ]

    def _mask_example(example: dict[str, Any]) -> dict[str, Any]:
        input_ids = list(example["input_ids"])
        labels = list(example["labels"])
        for start_ids, end_ids in id_pairs:
            cursor = 0
            while True:
                s_idx = find_subsequence(input_ids, start_ids, cursor)
                if s_idx == -1:
                    break
                e_idx = find_subsequence(input_ids, end_ids, s_idx + len(start_ids))
                if e_idx == -1:
                    break
                e_end = e_idx + len(end_ids)
                for j in range(s_idx, min(e_end, len(labels))):
                    labels[j] = -100
                cursor = e_end
        example["labels"] = labels
        return example

    return dataset.map(_mask_example)


def bootstrap_unsloth_env() -> None:
    """Install Unsloth and training dependencies on Colab if missing."""
    try:
        import unsloth  # noqa: F401
        import trl  # noqa: F401
        import datasets  # noqa: F401
        import huggingface_hub  # noqa: F401
        return
    except ImportError:
        pass

    print("[setup] Installing Unsloth + training stack for Colab GPU runtime ...", flush=True)
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-deps",
            "unsloth",
            "unsloth_zoo",
            "cut_cross_entropy",
        ]
    )
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "bitsandbytes",
            "accelerate",
            "peft",
            "trl",
            "datasets",
            "huggingface_hub",
            "hf_transfer",
            "sentencepiece",
            "protobuf",
            "tyro",
            "msgspec",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unsloth BF16 LoRA fine-tuning and HF Hub safetensors + Q4_K_M GGUF export."
    )
    parser.add_argument(
        "--model-preset",
        choices=sorted(MODEL_PRESETS.keys()),
        default="ornith",
        help="Base model preset (`ornith` for Ornith-1.5-35B-A3B, `gemma4` for Gemma-4-26B-A4B-it).",
    )
    parser.add_argument("--harness", default="pi", help="Target harness name (e.g. pi, opencode, hermes).")
    parser.add_argument("--base-model", default=None, help="Override base HF model ID.")
    parser.add_argument("--dataset-repo", required=True, help="HF dataset repo with train.jsonl & val.jsonl.")
    parser.add_argument("--lora-repo", required=True, help="Target HF repo for LoRA safetensors adapter.")
    parser.add_argument("--gguf-repo", required=True, help="Target HF repo for merged Q4_K_M GGUF.")
    parser.add_argument("--private-repos", action="store_true", help="Create target HF model repos as private.")

    # LoRA & sequence hyperparameters
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Set >0 to cap steps (overrides --epochs).")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--gguf-quant", default="q4_k_m")
    parser.add_argument("--skip-gguf", action="store_true", help="Push LoRA adapter only (skip GGUF export).")
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Opt-in 4-bit QLoRA for 40GB GPUs (default: False / native BF16 LoRA for 80GB+ GPUs).",
    )
    parser.add_argument("--allow-low-vram", action="store_true", help="Bypass preset VRAM guardrail.")
    return parser.parse_args()


def load_jsonl_from_hf(dataset_repo: str, filename: str, token: str) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id=dataset_repo, filename=filename, repo_type="dataset", token=token))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    start_time = time.time()
    args = parse_args()
    preset = MODEL_PRESETS[args.model_preset]
    base_model = args.base_model or preset["base_model"]
    max_seq_length = args.max_seq_length or int(preset["max_seq_length"])
    min_vram_gib = 24.0 if args.load_in_4bit else float(preset["min_vram_gib"])
    mode_label = "4-bit QLoRA" if args.load_in_4bit else "BF16 LoRA"
    instruction_part = preset["instruction_part"]
    response_part = preset["response_part"]
    inline_spans = preset["inline_masked_spans"]
    required_markers = preset["required_markers"]

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    print(
        f"=== Step 03: Unsloth {mode_label} Training | preset={args.model_preset} | "
        f"model={base_model} | harness={args.harness} ===",
        flush=True,
    )

    # 1. Fail-fast BEFORE downloading weights: check GPU & HF auth
    import torch

    if not torch.cuda.is_available():
        print("[FAIL] No CUDA GPU detected. Launch with `colab run --gpu A100 ...`.", file=sys.stderr)
        return 1

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[gpu] Detected {gpu_name} ({vram_gib:.1f} GiB VRAM)", flush=True)
    if vram_gib < min_vram_gib and not args.allow_low_vram:
        print(
            f"[FAIL] {mode_label} for preset={args.model_preset} requires >= {min_vram_gib:.0f} GiB VRAM "
            f"(detected {vram_gib:.1f} GiB). Aborting immediately to protect Colab compute units.",
            file=sys.stderr,
        )
        return 1

    hf_token = resolve_hf_token()
    if not hf_token:
        print("[FAIL] HF_TOKEN is required to push adapter & GGUF before ephemeral VM teardown.", file=sys.stderr)
        return 1

    bootstrap_unsloth_env()

    # Import unsloth BEFORE transformers/trl/peft so Unsloth patches kernels cleanly
    from unsloth import FastLanguageModel, FastModel, is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only

    from datasets import Dataset
    from huggingface_hub import HfApi
    from transformers import DataCollatorForSeq2Seq
    from trl import SFTConfig, SFTTrainer

    # 2. Verify HF write access upfront by ensuring target repos exist
    api = HfApi(token=hf_token)
    who = api.whoami()
    print(f"[hf] Authenticated as {who.get('name')} | ensuring target repos exist ...", flush=True)
    api.create_repo(repo_id=args.lora_repo, repo_type="model", private=args.private_repos, exist_ok=True)
    if not args.skip_gguf:
        api.create_repo(repo_id=args.gguf_repo, repo_type="model", private=args.private_repos, exist_ok=True)

    # 3. Download validated dataset splits
    print(f"[data] Downloading train/val splits from dataset repo: {args.dataset_repo}", flush=True)
    train_raw = load_jsonl_from_hf(args.dataset_repo, "train.jsonl", hf_token)
    val_raw: list[dict[str, Any]] = []
    try:
        val_raw = load_jsonl_from_hf(args.dataset_repo, "val.jsonl", hf_token)
    except Exception:  # noqa: BLE001
        print("[warn] No val.jsonl found; training without eval split.", flush=True)

    if not train_raw:
        print("[FAIL] train.jsonl is empty.", file=sys.stderr)
        return 1
    print(f"[data] Loaded {len(train_raw)} train rows and {len(val_raw)} val rows.", flush=True)

    model = None
    processor = None
    tokenizer = None
    try:
        # 4. Load base model (BF16 by default; 4-bit QLoRA only when --load-in-4bit is explicitly passed)
        print(
            f"[model] Loading {base_model} ({mode_label}, load_in_4bit={args.load_in_4bit}, "
            f"max_seq_length={max_seq_length}) ...",
            flush=True,
        )
        if args.model_preset == "gemma4":
            model, processor = FastModel.from_pretrained(
                model_name=base_model,
                max_seq_length=max_seq_length,
                dtype=torch.bfloat16 if is_bfloat16_supported() else None,
                load_in_4bit=args.load_in_4bit,
                full_finetuning=False,
                token=hf_token,
            )
            tokenizer = getattr(processor, "tokenizer", processor)
        else:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=base_model,
                max_seq_length=max_seq_length,
                dtype=torch.bfloat16 if is_bfloat16_supported() else None,
                load_in_4bit=args.load_in_4bit,
                token=hf_token,
            )
            processor = tokenizer

        chat_tpl = (
            getattr(tokenizer, "chat_template", None)
            or getattr(processor, "chat_template", None)
            or ""
        )
        missing_markers = [m for m in required_markers if m not in chat_tpl]
        if missing_markers:
            raise RuntimeError(
                f"Tokenizer chat_template is missing required {args.model_preset} markers: {missing_markers}. "
                "Aborting rather than training with a mismatched template."
            )
        print(f"[ok] Verified native {args.model_preset} chat_template.jinja on loaded tokenizer.", flush=True)

        # 5. Attach LoRA adapters (attention + MoE expert projections; routers & vision layers remain frozen)
        if args.model_preset == "gemma4":
            model = FastModel.get_peft_model(
                model,
                finetune_vision_layers=False,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=args.seed,
            )
        else:
            model = FastLanguageModel.get_peft_model(
                model,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                target_modules=DEFAULT_TARGET_MODULES,
                use_gradient_checkpointing="unsloth",
                random_state=args.seed,
                use_rslora=False,
            )
        model.print_trainable_parameters()

        # 6. Build HF Datasets using verified rendered text (avoid double-BOS if tokenizer prepends BOS)
        bos_tok = getattr(tokenizer, "bos_token", None) or ""
        strip_bos = bool(bos_tok and getattr(tokenizer, "add_bos_token", False))

        def _prepare_text_rows(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
            out: list[dict[str, str]] = []
            for r in rows:
                if r.get("text"):
                    text = r["text"]
                else:
                    text = tokenizer.apply_chat_template(
                        r["messages"],
                        tools=r.get("tools") or None,
                        tokenize=False,
                        add_generation_prompt=False,
                        enable_thinking=False,
                    )
                if strip_bos and text.startswith(bos_tok):
                    text = text[len(bos_tok) :]
                out.append({"text": text})
            return out

        train_ds = Dataset.from_list(_prepare_text_rows(train_raw))
        val_ds = Dataset.from_list(_prepare_text_rows(val_raw)) if val_raw else None

        # 7. Configure SFTTrainer + response-only loss masking (+ inline tool_response masking for Gemma 4)
        output_dir = Path(f"/tmp/{args.model_preset}_sft_out")
        output_dir.mkdir(parents=True, exist_ok=True)

        sft_args = SFTConfig(
            output_dir=str(output_dir),
            dataset_text_field="text",
            max_length=max_seq_length,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            warmup_ratio=args.warmup_ratio,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            weight_decay=0.01,
            max_grad_norm=1.0,
            bf16=is_bfloat16_supported(),
            fp16=not is_bfloat16_supported(),
            packing=False,
            logging_steps=5,
            eval_strategy="steps" if val_ds is not None else "no",
            eval_steps=25 if val_ds is not None else None,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
        )

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
            args=sft_args,
        )

        trainer = train_on_responses_only(
            trainer,
            instruction_part=instruction_part,
            response_part=response_part,
        )

        if inline_spans:
            print(f"[mask-check] Applying inline tool-response masking for {args.model_preset}: {inline_spans}", flush=True)
            trainer.train_dataset = mask_inline_spans_in_dataset(trainer.train_dataset, tokenizer, inline_spans)
            if trainer.eval_dataset is not None:
                trainer.eval_dataset = mask_inline_spans_in_dataset(trainer.eval_dataset, tokenizer, inline_spans)

        # Sanity check batch 0 masking & BOS before burning training steps
        sample_ids = trainer.train_dataset[0]["input_ids"]
        sample_labels = trainer.train_dataset[0]["labels"]
        unmasked_toks = sum(1 for x in sample_labels if x != -100)
        masked_toks = sum(1 for x in sample_labels if x == -100)
        print(
            f"[mask-check] Row 0 prefix_ids={sample_ids[:6]} | unmasked={unmasked_toks} tokens | "
            f"masked={masked_toks} tokens ({unmasked_toks / max(1, len(sample_labels)):.1%} loss-active)",
            flush=True,
        )
        if unmasked_toks == 0:
            raise RuntimeError("Response-only masking masked 100% of tokens on row 0! Check delimiters.")

        # 8. Train
        print("[train] Starting BF16 LoRA fine-tuning ...", flush=True)
        train_result = trainer.train()
        eval_metrics = trainer.evaluate() if val_ds is not None else {}
        elapsed_train_s = time.time() - start_time
        print(
            f"[train] Finished in {elapsed_train_s / 60:.1f} min | "
            f"train_loss={train_result.training_loss:.4f} | eval={eval_metrics}",
            flush=True,
        )

        # 9. Save & push LoRA safetensors adapter + chat_template.jinja + training_summary.json
        local_lora_dir = output_dir / "lora_adapter"
        model.save_pretrained(str(local_lora_dir))
        tokenizer.save_pretrained(str(local_lora_dir))
        (local_lora_dir / "chat_template.jinja").write_text(chat_tpl, encoding="utf-8")

        summary = {
            "model_preset": args.model_preset,
            "base_model": base_model,
            "harness": args.harness,
            "dataset_repo": args.dataset_repo,
            "lora_repo": args.lora_repo,
            "gguf_repo": None if args.skip_gguf else args.gguf_repo,
            "gguf_quant": None if args.skip_gguf else args.gguf_quant,
            "gpu": gpu_name,
            "vram_gib": round(vram_gib, 1),
            "hyperparameters": {
                "load_in_4bit": bool(args.load_in_4bit),
                "dtype": "bfloat16",
                "max_seq_length": max_seq_length,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "target_modules": DEFAULT_TARGET_MODULES,
                "epochs": args.epochs,
                "max_steps": args.max_steps,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "lr": args.lr,
                "seed": args.seed,
                "instruction_part": instruction_part,
                "response_part": response_part,
                "inline_masked_spans": inline_spans,
            },
            "dataset_counts": {"train": len(train_raw), "val": len(val_raw)},
            "metrics": {
                "train_loss": float(train_result.training_loss),
                "global_step": int(train_result.global_step),
                "eval": eval_metrics,
                "train_minutes": round(elapsed_train_s / 60.0, 2),
            },
        }
        summary_path = local_lora_dir / "training_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        print(f"[push] Uploading LoRA safetensors adapter -> {args.lora_repo} ...", flush=True)
        api.upload_folder(
            folder_path=str(local_lora_dir),
            repo_id=args.lora_repo,
            repo_type="model",
            commit_message=f"Upload {base_model} {args.harness} BF16 LoRA adapter",
        )
        print(f"[ok] LoRA pushed: https://huggingface.co/{args.lora_repo}", flush=True)

        # 10. Merge & push Q4_K_M GGUF directly to HF Hub before ephemeral VM terminates
        if not args.skip_gguf:
            print(
                f"[push] Merging LoRA & pushing {args.gguf_quant.upper()} GGUF -> {args.gguf_repo} ...",
                flush=True,
            )
            model.push_to_hub_gguf(
                args.gguf_repo,
                tokenizer,
                quantization_method=args.gguf_quant,
                token=hf_token,
            )
            api.upload_file(
                path_or_fileobj=str(local_lora_dir / "chat_template.jinja"),
                path_in_repo="chat_template.jinja",
                repo_id=args.gguf_repo,
                repo_type="model",
                commit_message=f"Include pinned {args.model_preset} chat_template.jinja",
            )
            api.upload_file(
                path_or_fileobj=str(summary_path),
                path_in_repo="training_summary.json",
                repo_id=args.gguf_repo,
                repo_type="model",
                commit_message="Include training_summary.json",
            )
            print(f"[ok] GGUF pushed: https://huggingface.co/{args.gguf_repo}", flush=True)

        total_min = (time.time() - start_time) / 60.0
        print(f"\n[DONE] Complete training + HF export finished in {total_min:.1f} min. Releasing A100.", flush=True)
        return 0
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sys.stdout.flush()
        sys.stderr.flush()


if __name__ == "__main__":
    raise SystemExit(main())
