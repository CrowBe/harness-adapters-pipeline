#!/usr/bin/env python3
"""
Step 03: Self-Contained BF16 LoRA Training & HF Hub Export (Google Colab A100).

Supports `ornith` (`ornith-ai/Ornith-1.5-35B-A3B`), `gemma4` (`google/gemma-4-26B-A4B-it`),
and `minicpm5` (`openbmb/MiniCPM5-15B-A2.5B`) via `--model-preset`:

    # Ornith-1.5-35B-A3B (Unsloth)
    colab run --gpu A100 scripts/03_train_unsloth_colab.py \
        --model-preset ornith --harness pi \
        --dataset-repo <hf_user>/ornith-1.5-35b-a3b-pi-sft \
        --lora-repo <hf_user>/Ornith-1.5-35B-A3B-pi-lora \
        --gguf-repo <hf_user>/Ornith-1.5-35B-A3B-pi-GGUF

    # Gemma-4-26B-A4B-it (Unsloth)
    colab run --gpu A100 scripts/03_train_unsloth_colab.py \
        --model-preset gemma4 --harness pi \
        --dataset-repo <hf_user>/gemma-4-26b-a4b-pi-sft \
        --lora-repo <hf_user>/Gemma-4-26B-A4B-it-pi-lora \
        --gguf-repo <hf_user>/Gemma-4-26B-A4B-it-pi-GGUF

    # MiniCPM5-15B-A2.5B (Native BF16 TRL/PEFT on transformers>=5.25 + upstream llama.cpp GGUF)
    colab run --gpu A100 scripts/03_train_unsloth_colab.py \
        --model-preset minicpm5 --harness pi \
        --dataset-repo <hf_user>/minicpm5-15b-a2.5b-pi-sft \
        --lora-repo <hf_user>/MiniCPM5-15B-A2.5B-pi-lora \
        --gguf-repo <hf_user>/MiniCPM5-15B-A2.5B-pi-GGUF

Key guardrails built in:
  1. Verifies GPU VRAM (>= 70 GiB Ornith 35B, >= 48 GiB Gemma 4 26B, >= 38 GiB MiniCPM5 15B)
     and HF write auth BEFORE downloading model weights.
  2. Loads in native `bf16` (`load_in_4bit=False`) for MoE routing stability.
  3. Preserves the model's exact `chat_template.jinja` (never clobbered by generic templates).
  4. Applies response-only token loss masking (+ inline `<|tool_response>...<tool_response|>`
     masking for Gemma 4) and verifies non-zero unmasked labels on batch 0 before training.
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
        "backend": "unsloth",
        "max_seq_length": 8192,
        "min_vram_gib": 48.0,
        "instruction_part": "<|turn>user\n",
        "response_part": "<|turn>model\n",
        "inline_masked_spans": [("<|tool_response>", "<tool_response|>")],
        "required_markers": ["<|turn>model", "<turn|>", "<|tool_call>call:", "<tool_call|>", "<|tool_response>", "<tool_response|>"],
    },
    "minicpm5": {
        "base_model": "openbmb/MiniCPM5-15B-A2.5B",
        "backend": "trl_peft",
        "min_transformers_version": "5.25.0",
        "max_seq_length": 6144,
        "min_vram_gib": 38.0,
        "instruction_part": "<|im_start|>user\n",
        "response_part": "<|im_start|>assistant\n",
        "inline_masked_spans": [],
        "required_markers": [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            '<function name="',
            '<param name="',
            "</function>",
            "<tool_response>",
        ],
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


def _parse_version_tuple(version_str: str) -> tuple[int, ...]:
    parts: list[int] = []
    for token in version_str.split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def bootstrap_trl_peft_env(min_transformers_version: str = "5.25.0") -> None:
    """Install native Transformers/PEFT/Accelerate stack (e.g. transformers>=5.25.0 for minicpm5_moe)."""
    needs_upgrade = False
    try:
        import transformers
        import peft  # noqa: F401
        import datasets  # noqa: F401
        import bitsandbytes  # noqa: F401
        import huggingface_hub  # noqa: F401

        installed = getattr(transformers, "__version__", "0.0.0")
        if _parse_version_tuple(installed) < _parse_version_tuple(min_transformers_version):
            needs_upgrade = True
    except ImportError:
        needs_upgrade = True

    if not needs_upgrade:
        return

    print(
        f"[setup] Installing native Transformers (>={min_transformers_version}) + PEFT training stack ...",
        flush=True,
    )
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-U",
            f"transformers>={min_transformers_version}",
            "peft",
            "accelerate",
            "bitsandbytes",
            "datasets",
            "huggingface_hub",
            "hf_transfer",
            "sentencepiece",
            "protobuf",
        ]
    )
    for mod_name in [k for k in sys.modules if k == "transformers" or k.startswith("transformers.")]:
        del sys.modules[mod_name]


def tokenize_and_mask_rows(
    text_rows: list[dict[str, str]],
    tokenizer,
    max_seq_length: int,
    instruction_part: str,
    response_part: str,
    inline_spans: list[tuple[str, str]],
) -> list[dict[str, list[int]]]:
    """Tokenize rendered chat rows and apply exact response-only (-100) masking."""
    instruction_ids = tokenizer.encode(instruction_part, add_special_tokens=False)
    response_ids = tokenizer.encode(response_part, add_special_tokens=False)
    inline_id_pairs = [
        (
            tokenizer.encode(s, add_special_tokens=False),
            tokenizer.encode(e, add_special_tokens=False),
        )
        for s, e in inline_spans
    ]

    out: list[dict[str, list[int]]] = []
    for row in text_rows:
        input_ids = tokenizer.encode(row["text"], add_special_tokens=False)[:max_seq_length]
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(input_ids)

        events: list[tuple[int, str, int]] = []
        for kind, needle in (("user", instruction_ids), ("assistant", response_ids)):
            pos = 0
            while True:
                idx = find_subsequence(input_ids, needle, pos)
                if idx == -1:
                    break
                events.append((idx, kind, len(needle)))
                pos = idx + len(needle)
        events.sort(key=lambda item: item[0])

        for i, (pos, kind, nlen) in enumerate(events):
            end = events[i + 1][0] if i + 1 < len(events) else len(input_ids)
            if kind == "assistant":
                for j in range(pos + nlen, end):
                    labels[j] = input_ids[j]

        for start_ids, end_ids in inline_id_pairs:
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

        out.append({"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels})
    return out


def export_merged_gguf_via_llamacpp(
    merged_dir: Path,
    gguf_repo: str,
    gguf_quant: str,
    model_prefix: str,
    api,
    chat_tpl_path: Path,
    summary_path: Path,
    work_dir: Path,
) -> None:
    """Convert merged HF BF16 weights to GGUF via upstream llama.cpp (>= b12847) and upload to HF Hub."""
    llama_dir = Path("/tmp/llama.cpp")
    if not llama_dir.exists():
        print("[gguf] Cloning upstream llama.cpp (master, includes minicpm5_moe >= b12847) ...", flush=True)
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)]
        )

    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gguf", "mistral_common"])

    quant_lower = gguf_quant.lower()
    outtype = "f16" if quant_lower == "f16" else "bf16"
    base_gguf = work_dir / f"{model_prefix}-{outtype.upper()}.gguf"
    print(f"[gguf] Running convert_hf_to_gguf.py ({outtype}) -> {base_gguf} ...", flush=True)
    subprocess.check_call(
        [
            sys.executable,
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outfile",
            str(base_gguf),
            "--outtype",
            outtype,
        ]
    )

    if quant_lower in ("bf16", "f16"):
        final_gguf = base_gguf
    else:
        build_dir = llama_dir / "build"
        quant_bin = build_dir / "bin" / "llama-quantize"
        if not quant_bin.exists():
            print("[gguf] Building llama-quantize from upstream llama.cpp ...", flush=True)
            subprocess.check_call(
                ["cmake", "-S", str(llama_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
            )
            subprocess.check_call(
                ["cmake", "--build", str(build_dir), "--config", "Release", "--target", "llama-quantize", "-j"]
            )
        quant_upper = gguf_quant.upper()
        final_gguf = work_dir / f"{model_prefix}-{quant_upper}.gguf"
        print(f"[gguf] Quantizing {base_gguf.name} -> {final_gguf.name} ({quant_upper}) ...", flush=True)
        subprocess.check_call([str(quant_bin), str(base_gguf), str(final_gguf), quant_upper])
        base_gguf.unlink(missing_ok=True)

    print(f"[push] Uploading {final_gguf.name} ({final_gguf.stat().st_size / (1024**3):.2f} GiB) -> {gguf_repo} ...", flush=True)
    api.upload_file(
        path_or_fileobj=str(final_gguf),
        path_in_repo=final_gguf.name,
        repo_id=gguf_repo,
        repo_type="model",
        commit_message=f"Upload merged {gguf_quant.upper()} GGUF",
    )
    api.upload_file(
        path_or_fileobj=str(chat_tpl_path),
        path_in_repo="chat_template.jinja",
        repo_id=gguf_repo,
        repo_type="model",
        commit_message=f"Include pinned {model_prefix} chat_template.jinja",
    )
    api.upload_file(
        path_or_fileobj=str(summary_path),
        path_in_repo="training_summary.json",
        repo_id=gguf_repo,
        repo_type="model",
        commit_message="Include training_summary.json",
    )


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
        help="Base model preset (`ornith`, `gemma4`, or `minicpm5`).",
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
    backend = preset.get("backend", "unsloth")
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
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    print(
        f"=== Step 03: {backend} {mode_label} Training | preset={args.model_preset} | "
        f"model={base_model} | harness={args.harness} ===",
        flush=True,
    )

    if backend == "trl_peft" and args.load_in_4bit:
        print(
            f"[FAIL] preset={args.model_preset} uses native BF16 LoRA (fits 40GB A100 directly); "
            "omit --load-in-4bit to preserve sparse MoE routing stability.",
            file=sys.stderr,
        )
        return 1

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

    if backend == "trl_peft":
        bootstrap_trl_peft_env(preset.get("min_transformers_version", "5.25.0"))
        bf16_supported = bool(torch.cuda.is_bf16_supported())
    else:
        bootstrap_unsloth_env()
        # Import unsloth BEFORE transformers/trl/peft so Unsloth patches kernels cleanly
        from unsloth import FastLanguageModel, FastModel, is_bfloat16_supported
        from unsloth.chat_templates import train_on_responses_only
        from trl import SFTConfig, SFTTrainer

        bf16_supported = bool(is_bfloat16_supported())

    from datasets import Dataset
    from huggingface_hub import HfApi
    from transformers import DataCollatorForSeq2Seq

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
        if backend == "trl_peft":
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

            tokenizer = AutoTokenizer.from_pretrained(base_model, token=hf_token)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            processor = tokenizer
            model = AutoModelForCausalLM.from_pretrained(
                base_model,
                dtype=torch.bfloat16 if bf16_supported else torch.float16,
                device_map={"": torch.cuda.current_device()},
                attn_implementation="sdpa",
                token=hf_token,
            )
            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        elif args.model_preset == "gemma4":
            model, processor = FastModel.from_pretrained(
                model_name=base_model,
                max_seq_length=max_seq_length,
                dtype=torch.bfloat16 if bf16_supported else None,
                load_in_4bit=args.load_in_4bit,
                full_finetuning=False,
                token=hf_token,
            )
            tokenizer = getattr(processor, "tokenizer", processor)
        else:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=base_model,
                max_seq_length=max_seq_length,
                dtype=torch.bfloat16 if bf16_supported else None,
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
        if backend == "trl_peft":
            lora_cfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                target_modules=DEFAULT_TARGET_MODULES,
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)
        elif args.model_preset == "gemma4":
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

        train_text_rows = _prepare_text_rows(train_raw)
        val_text_rows = _prepare_text_rows(val_raw) if val_raw else []

        # 7. Configure Trainer + response-only loss masking (+ inline tool_response masking for Gemma 4)
        output_dir = Path(f"/tmp/{args.model_preset}_sft_out")
        output_dir.mkdir(parents=True, exist_ok=True)

        if backend == "trl_peft":
            train_tok = tokenize_and_mask_rows(
                train_text_rows, tokenizer, max_seq_length, instruction_part, response_part, inline_spans
            )
            val_tok = (
                tokenize_and_mask_rows(
                    val_text_rows, tokenizer, max_seq_length, instruction_part, response_part, inline_spans
                )
                if val_text_rows
                else None
            )
            train_ds = Dataset.from_list(train_tok)
            val_ds = Dataset.from_list(val_tok) if val_tok else None

            train_args = TrainingArguments(
                output_dir=str(output_dir),
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=1,
                gradient_accumulation_steps=args.grad_accum,
                num_train_epochs=args.epochs,
                max_steps=args.max_steps,
                learning_rate=args.lr,
                warmup_steps=args.warmup_ratio,
                lr_scheduler_type="cosine",
                optim="paged_adamw_8bit",
                weight_decay=0.01,
                max_grad_norm=1.0,
                bf16=bf16_supported,
                fp16=not bf16_supported,
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                logging_steps=5,
                eval_strategy="steps" if val_ds is not None else "no",
                eval_steps=25 if val_ds is not None else None,
                prediction_loss_only=True,
                save_strategy="no",
                report_to="none",
                seed=args.seed,
                remove_unused_columns=False,
            )

            class ChunkedLossTrainer(Trainer):
                """Compute lm_head + cross-entropy in 256-token chunks on unmasked labels only (~6 GiB VRAM saved)."""

                def __init__(self, *t_args, **t_kwargs):
                    super().__init__(*t_args, **t_kwargs)
                    self.model_accepts_loss_kwargs = False

                def compute_loss(self, model_obj, inputs, return_outputs=False, num_items_in_batch=None):
                    import torch.nn.functional as F

                    labels = inputs["labels"]
                    base_lm = model_obj.base_model.model if hasattr(model_obj, "base_model") else model_obj
                    outputs = base_lm.model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs.get("attention_mask"),
                        use_cache=False,
                    )
                    hidden_states = outputs.last_hidden_state[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    valid_mask = shift_labels != -100
                    valid_h = hidden_states[valid_mask]
                    valid_y = shift_labels[valid_mask]
                    num_valid = valid_y.numel()

                    if num_valid == 0:
                        loss = hidden_states.sum() * 0.0
                    else:
                        lm_head = base_lm.lm_head

                        def _chunk_ce(h_c: torch.Tensor, y_c: torch.Tensor) -> torch.Tensor:
                            return F.cross_entropy(lm_head(h_c).float(), y_c, reduction="sum")

                        total_loss = hidden_states.new_zeros((), dtype=torch.float32)
                        chunk_size = 256
                        for start in range(0, num_valid, chunk_size):
                            h_c = valid_h[start : start + chunk_size]
                            y_c = valid_y[start : start + chunk_size]
                            if torch.is_grad_enabled() and h_c.requires_grad:
                                c_loss = torch.utils.checkpoint.checkpoint(
                                    _chunk_ce, h_c, y_c, use_reentrant=False
                                )
                            else:
                                c_loss = _chunk_ce(h_c, y_c)
                            total_loss = total_loss + c_loss
                        loss = total_loss / num_valid

                    return (loss, {"loss": loss}) if return_outputs else loss

            trainer = ChunkedLossTrainer(
                model=model,
                args=train_args,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                data_collator=DataCollatorForSeq2Seq(
                    tokenizer=tokenizer,
                    padding=True,
                    label_pad_token_id=-100,
                ),
            )
        else:
            train_ds = Dataset.from_list(train_text_rows)
            val_ds = Dataset.from_list(val_text_rows) if val_text_rows else None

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
                bf16=bf16_supported,
                fp16=not bf16_supported,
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
                print(
                    f"[mask-check] Applying inline tool-response masking for {args.model_preset}: {inline_spans}",
                    flush=True,
                )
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

        # 10. Merge & push GGUF directly to HF Hub before ephemeral VM terminates
        if not args.skip_gguf:
            print(
                f"[push] Merging LoRA & pushing {args.gguf_quant.upper()} GGUF -> {args.gguf_repo} ...",
                flush=True,
            )
            if backend == "trl_peft":
                merged_dir = output_dir / "merged_bf16"
                model.config.use_cache = True
                merged_model = model.merge_and_unload()
                merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
                tokenizer.save_pretrained(str(merged_dir))
                (merged_dir / "chat_template.jinja").write_text(chat_tpl, encoding="utf-8")
                del merged_model
                del model
                model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                model_prefix = f"{base_model.split('/')[-1]}-{args.harness}"
                export_merged_gguf_via_llamacpp(
                    merged_dir=merged_dir,
                    gguf_repo=args.gguf_repo,
                    gguf_quant=args.gguf_quant,
                    model_prefix=model_prefix,
                    api=api,
                    chat_tpl_path=local_lora_dir / "chat_template.jinja",
                    summary_path=summary_path,
                    work_dir=output_dir,
                )
            else:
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
