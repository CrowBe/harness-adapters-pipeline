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
import importlib.metadata
import importlib.util
import inspect
import json
import os
import re
import shutil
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
        "extra_instruction_parts": [],
        "response_part": "<|im_start|>assistant\n",
        "inline_masked_spans": [],
        "target_modules": r"model\.layers\.(?:\d+\.(?:self_attn\.(?:q_gate_proj|q_proj|k_proj|v_proj|o_proj)|mlp\.shared_experts\.(?:gate_proj|up_proj|down_proj))|0\.mlp\.(?:gate_proj|up_proj|down_proj))",
        "required_markers": [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            '<function name="',
            '<param name="',
            "</function>",
            "<tool_response>",
            "</tool_response>",
        ],
    },
    "muse_glimmer": {
        "base_model": "meta-models/Muse-Glimmer-1.5-30B",
        "backend": "trl_peft",
        "model_loader": "image_text_to_text",
        "min_transformers_version": "5.27.0",
        "allow_4bit_qlora": True,
        "default_export_lora_gguf": True,
        "max_seq_length": 8192,
        "min_vram_gib": 72.0,
        "instruction_part": "<|start|>user<|message|>",
        "extra_instruction_parts": [
            "<|start|>tool",
            "<|start|>developer<|message|>",
            "<|start|>system<|message|>",
        ],
        "response_part": "<|start|>assistant",
        "inline_masked_spans": [],
        "target_modules": r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\.(gate_proj|up_proj|down_proj))",
        "required_markers": [
            "<|start|>",
            "<|message|>",
            "<|eot|>",
            "<|eom|>",
            "to=self",
            "<|start|>assistant to=",
            "<atem:function_calls>",
            "<atem:invoke",
            "<atem:parameter",
            "<tool_output",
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
    if token and token.strip():
        clean = token.strip()
        os.environ.setdefault("HF_TOKEN", clean)
        return clean

    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except ImportError:
        userdata = None

    if userdata is not None:
        colab_errors = tuple(
            exc
            for name in ("SecretNotFoundError", "NotebookAccessError", "TimeoutException")
            if isinstance((exc := getattr(userdata, name, None)), type) and issubclass(exc, Exception)
        )
        try:
            secret = userdata.get("HF_TOKEN")
        except (*colab_errors, OSError, RuntimeError):
            secret = None
        if secret and str(secret).strip():
            clean = str(secret).strip()
            os.environ.setdefault("HF_TOKEN", clean)
            return clean

    token_candidates: list[Path] = []
    hf_token_path = os.getenv("HF_TOKEN_PATH")
    if hf_token_path:
        token_candidates.append(Path(hf_token_path))
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        token_candidates.append(Path(hf_home) / "token")
    token_candidates.append(Path.home() / ".cache" / "huggingface" / "token")

    for path in token_candidates:
        try:
            if path.is_file():
                content = path.read_text(encoding="utf-8").strip()
                if content:
                    os.environ.setdefault("HF_TOKEN", content)
                    return content
        except OSError:
            continue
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
    required_packages = (
        "transformers",
        "peft",
        "accelerate",
        "bitsandbytes",
        "datasets",
        "huggingface_hub",
        "hf_transfer",
        "sentencepiece",
        "protobuf",
    )
    missing_packages: list[str] = []
    needs_upgrade = False

    for pkg in required_packages:
        try:
            installed = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            missing_packages.append(pkg)
            needs_upgrade = True
            continue
        if pkg == "transformers" and _parse_version_tuple(installed) < _parse_version_tuple(
            min_transformers_version
        ):
            needs_upgrade = True

    if not needs_upgrade:
        return

    print(
        f"[setup] Installing native Transformers (>={min_transformers_version}) + PEFT training stack "
        f"(missing={missing_packages}) ...",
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
    extra_instruction_parts: list[str] | None = None,
) -> list[dict[str, list[int]]]:
    """Tokenize rendered chat rows and apply exact response-only (-100) masking."""
    instruction_parts = [instruction_part, *(extra_instruction_parts or [])]
    instruction_ids_list = [
        tokenizer.encode(part, add_special_tokens=False) for part in instruction_parts if part
    ]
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
        for needle in instruction_ids_list:
            pos = 0
            while True:
                idx = find_subsequence(input_ids, needle, pos)
                if idx == -1:
                    break
                events.append((idx, "user", len(needle)))
                pos = idx + len(needle)
        pos = 0
        while True:
            idx = find_subsequence(input_ids, response_ids, pos)
            if idx == -1:
                break
            events.append((idx, "assistant", len(response_ids)))
            pos = idx + len(response_ids)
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


def export_lora_gguf_via_llamacpp(
    lora_dir: Path,
    base_model: str,
    gguf_repo: str,
    model_prefix: str,
    api,
    chat_tpl_path: Path,
    summary_path: Path,
    work_dir: Path,
    hf_token: str | None = None,
) -> None:
    """Convert PEFT LoRA adapter directly to standalone F16 GGUF (`--lora`) via mainline llama.cpp."""
    llama_dir = Path("/tmp/llama.cpp")
    if not llama_dir.exists():
        print("[gguf] Cloning upstream llama.cpp (master) for standalone LoRA GGUF export ...", flush=True)
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)]
        )
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gguf", "mistral_common"])

    mg_conv = llama_dir / "conversion" / "muse_glimmer.py"
    if mg_conv.exists():
        src = mg_conv.read_text(encoding="utf-8")
        patched = src.replace("tensor.ndim", "tensor.dim()").replace(
            'if bid is not None and name.endswith(f"model.layers.{bid}.self_attn.q_proj.weight"):',
            'if not hasattr(data_torch, "get_lora_A_B") and bid is not None and name.endswith(f"model.layers.{bid}.self_attn.q_proj.weight"):',
        )
        if patched != src:
            mg_conv.write_text(patched, encoding="utf-8")
            print("[gguf] Patched llama.cpp conversion/muse_glimmer.py for LoraTorchTensor compatibility.", flush=True)

    out_gguf = work_dir / f"{model_prefix}-lora-F16.gguf"
    env = os.environ.copy()
    if hf_token:
        env["HF_TOKEN"] = hf_token
    print(f"[gguf] Running convert_lora_to_gguf.py (f16) -> {out_gguf} ...", flush=True)
    subprocess.check_call(
        [
            sys.executable,
            str(llama_dir / "convert_lora_to_gguf.py"),
            str(lora_dir),
            "--base-model-id",
            base_model,
            "--outtype",
            "f16",
            "--outfile",
            str(out_gguf),
        ],
        env=env,
    )

    print(f"[push] Uploading {out_gguf.name} ({out_gguf.stat().st_size / (1024**2):.1f} MiB) -> {gguf_repo} ...", flush=True)
    api.upload_file(
        path_or_fileobj=str(out_gguf),
        path_in_repo=out_gguf.name,
        repo_id=gguf_repo,
        repo_type="model",
        commit_message="Upload standalone F16 LoRA GGUF (--lora)",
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
    required = ("unsloth", "trl", "datasets", "huggingface_hub")
    if all(importlib.util.find_spec(name) is not None for name in required):
        return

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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unsloth BF16 LoRA fine-tuning and HF Hub safetensors + Q4_K_M GGUF export."
    )
    parser.add_argument(
        "--model-preset",
        choices=sorted(MODEL_PRESETS.keys()),
        default="ornith",
        help="Base model preset (`ornith`, `gemma4`, `minicpm5`, or `muse_glimmer`).",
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
    parser.add_argument(
        "--target-modules-regex",
        default=None,
        help="Optional regex overriding preset target_modules (e.g. to freeze routed MoE experts).",
    )
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Set >0 to cap steps (overrides --epochs).")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--optim",
        default="paged_adamw_8bit",
        help="Optimizer name for trl_peft TrainingArguments (default: paged_adamw_8bit; use adamw_torch_fused on G4/Blackwell).",
    )
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--eval-steps", type=int, default=25, help="Run validation every N optimizer steps.")
    parser.add_argument(
        "--save-best-lora",
        action="store_true",
        help="Track eval_loss on trl_peft and export the lowest eval_loss LoRA checkpoint if strictly better than final.",
    )
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--gguf-quant", default="q4_k_m")
    parser.add_argument("--skip-gguf", action="store_true", help="Push LoRA adapter only (skip GGUF export).")
    parser.add_argument(
        "--export-lora-gguf",
        action="store_true",
        default=None,
        help="Export standalone F16 LoRA GGUF (`--lora`) instead of merging full weights (default for muse_glimmer).",
    )
    parser.add_argument(
        "--export-merged-gguf",
        dest="export_lora_gguf",
        action="store_false",
        help="Force full merged BF16 -> quantized GGUF export instead of standalone LoRA GGUF.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Opt-in 4-bit QLoRA for 40GB GPUs (default: False / native BF16 LoRA for 80GB+ GPUs).",
    )
    parser.add_argument("--allow-low-vram", action="store_true", help="Bypass preset VRAM guardrail.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional working/output directory for checkpoints, training_summary.json, and preflight_report.json.",
    )
    parser.add_argument(
        "--dry-run-preflight",
        action="store_true",
        help="Run CPU-safe read-only preflight checks (HF auth, full masking audit, meta-device LoRA match, TrainingArguments, disk/toolchain) and write preflight_report.json.",
    )
    return parser.parse_args(argv)


def _prepare_peft_model_for_export(
    model: Any,
    export_lora_dir: Path,
    exported_checkpoint: str,
    peft_model_cls: Any = None,
) -> Any:
    """Return the PEFT model matching `export_lora_dir` without duplicating base weights."""
    if exported_checkpoint != "best":
        return model
    if peft_model_cls is None:
        from peft import PeftModel

        peft_model_cls = PeftModel
    base_model = model.unload()
    return peft_model_cls.from_pretrained(base_model, str(export_lora_dir))


def load_jsonl_from_hf(dataset_repo: str, filename: str, token: str) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id=dataset_repo, filename=filename, repo_type="dataset", token=token))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _match_lora_target_modules(
    meta_model: Any,
    target_modules: str | list[str],
    lora_r: int,
) -> dict[str, Any]:
    """Inspect meta-device nn.Linear modules and simulate exact PEFT target_modules matching."""
    import torch

    matched: list[tuple[str, int, int]] = []
    is_regex = isinstance(target_modules, str)
    pattern = re.compile(target_modules) if is_regex else None
    target_set = set(target_modules) if not is_regex else set()

    for name, mod in meta_model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if is_regex:
            hit = bool(pattern.fullmatch(name))  # type: ignore[union-attr]
        else:
            hit = name.split(".")[-1] in target_set
        if hit:
            matched.append((name, int(mod.in_features), int(mod.out_features)))

    routed_expert_matches = [name for name, _, _ in matched if re.search(r"\.experts\.\d+\.", name)]
    trainable_params = sum(lora_r * (in_f + out_f) for _, in_f, out_f in matched)
    # Conservative VRAM estimate: BF16 LoRA weights + grads + 8-bit Adam (~6 B/p) vs FP32-state upper bound (~10 B/p)
    vram_8bit_gib = (trainable_params * 6) / (1024**3)
    vram_conservative_gib = (trainable_params * 10) / (1024**3)

    return {
        "matched_count": len(matched),
        "sample_matched": [name for name, _, _ in matched[:12]],
        "routed_expert_matches": routed_expert_matches,
        "routed_expert_match_count": len(routed_expert_matches),
        "estimated_trainable_lora_params": trainable_params,
        "estimated_lora_vram_8bit_gib": round(vram_8bit_gib, 4),
        "estimated_lora_vram_conservative_gib": round(vram_conservative_gib, 4),
    }


def _audit_tokenized_split(
    split_name: str,
    text_rows: list[dict[str, str]],
    tokenizer: Any,
    max_seq_length: int,
    instruction_part: str,
    response_part: str,
    inline_spans: list[tuple[str, str]],
    extra_instruction_parts: list[str],
) -> dict[str, Any]:
    """Tokenize, mask, and audit ALL rows in a split for zero unmasked tokens, leaks, and truncation."""
    tok_rows = tokenize_and_mask_rows(
        text_rows,
        tokenizer,
        max_seq_length,
        instruction_part,
        response_part,
        inline_spans,
        extra_instruction_parts=extra_instruction_parts,
    )
    bad_tokens = ("<tool_output", "<tool_response>")
    bad_id_map = [
        (bad_tok, tokenizer.encode(bad_tok, add_special_tokens=False)) for bad_tok in bad_tokens
    ]

    truncated = 0
    zero_unmasked: list[int] = []
    leaks: list[str] = []
    total_tokens = 0
    total_unmasked = 0

    for idx, (raw_row, tok_row) in enumerate(zip(text_rows, tok_rows, strict=True)):
        full_len = len(tokenizer.encode(raw_row["text"], add_special_tokens=False))
        if full_len > max_seq_length:
            truncated += 1

        input_ids = tok_row["input_ids"]
        labels = tok_row["labels"]
        unmasked = sum(1 for x in labels if x != -100)
        total_tokens += len(labels)
        total_unmasked += unmasked
        if unmasked == 0:
            zero_unmasked.append(idx)

        for bad_tok, bad_ids in bad_id_map:
            pos = 0
            while bad_ids:
                hit = find_subsequence(input_ids, bad_ids, pos)
                if hit == -1:
                    break
                if any(labels[j] != -100 for j in range(hit, hit + len(bad_ids))):
                    leaks.append(f"{split_name}[{idx}]:{bad_tok}")
                    break
                pos = hit + len(bad_ids)

    return {
        "split": split_name,
        "rows": len(text_rows),
        "truncated_rows": truncated,
        "zero_unmasked_rows": zero_unmasked,
        "leak_hits": leaks,
        "total_tokens": total_tokens,
        "total_unmasked_tokens": total_unmasked,
        "unmasked_ratio": round(total_unmasked / max(1, total_tokens), 4),
    }


def run_dry_run_preflight(
    *,
    args: argparse.Namespace,
    preset: dict[str, Any],
    backend: str,
    base_model: str,
    max_seq_length: int,
    instruction_part: str,
    extra_instruction_parts: list[str],
    response_part: str,
    inline_spans: list[tuple[str, str]],
    required_markers: list[str],
    target_modules: str | list[str],
    output_dir: Path,
) -> int:
    """CPU-safe, read-only preflight validator for Colab free CPU before burning GPU compute units."""
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "preflight_report.json"
    print(f"=== Step 03 DRY-RUN PREFLIGHT (CPU-safe, read-only) | preset={args.model_preset} ===", flush=True)

    # (a) Environment bootstrap for trl_peft
    if backend == "trl_peft":
        bootstrap_trl_peft_env(preset.get("min_transformers_version", "5.25.0"))

    from huggingface_hub import HfApi
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        TrainingArguments,
    )

    # (b) HF token + read-only repo checks (never call create_repo!)
    hf_token = resolve_hf_token()
    if not hf_token:
        print("[FAIL] HF_TOKEN not found in env, Colab userdata, or token files.", file=sys.stderr)
        return 1
    api = HfApi(token=hf_token)
    who = api.whoami()
    dataset_info = api.repo_info(args.dataset_repo, repo_type="dataset")
    hf_user = who.get("name")
    print(
        f"[preflight][hf] Authenticated as {hf_user} | dataset_repo={dataset_info.id} (read-only OK)",
        flush=True,
    )

    # (c) Load train.jsonl + val.jsonl, tokenizer, verify required_markers
    train_raw = load_jsonl_from_hf(args.dataset_repo, "train.jsonl", hf_token)
    val_raw: list[dict[str, Any]] = []
    try:
        val_raw = load_jsonl_from_hf(args.dataset_repo, "val.jsonl", hf_token)
    except Exception:  # noqa: BLE001
        print("[preflight][warn] No val.jsonl found; auditing train.jsonl only.", flush=True)
    if not train_raw:
        print("[FAIL] train.jsonl is empty.", file=sys.stderr)
        return 1

    tokenizer = AutoTokenizer.from_pretrained(base_model, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    chat_tpl = getattr(tokenizer, "chat_template", None) or ""
    missing_markers = [m for m in required_markers if m not in chat_tpl]
    if missing_markers:
        print(
            f"[FAIL] Tokenizer chat_template missing required {args.model_preset} markers: {missing_markers}",
            file=sys.stderr,
        )
        return 1
    print(
        f"[preflight][tok] Verified {len(required_markers)} required chat_template markers | "
        f"train={len(train_raw)} val={len(val_raw)}",
        flush=True,
    )

    # (d) Prepare text rows + tokenize/mask audit on ALL train + val rows
    bos_tok = getattr(tokenizer, "bos_token", None) or ""
    strip_bos = bool(backend != "trl_peft" and bos_tok and getattr(tokenizer, "add_bos_token", False))

    def _prep_rows(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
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

    train_audit = _audit_tokenized_split(
        "train",
        _prep_rows(train_raw),
        tokenizer,
        max_seq_length,
        instruction_part,
        response_part,
        inline_spans,
        extra_instruction_parts,
    )
    val_audit = (
        _audit_tokenized_split(
            "val",
            _prep_rows(val_raw),
            tokenizer,
            max_seq_length,
            instruction_part,
            response_part,
            inline_spans,
            extra_instruction_parts,
        )
        if val_raw
        else None
    )
    for audit in (train_audit, val_audit):
        if audit is None:
            continue
        print(
            f"[preflight][mask] {audit['split']}: rows={audit['rows']} truncated={audit['truncated_rows']} "
            f"zero_unmasked={len(audit['zero_unmasked_rows'])} leaks={len(audit['leak_hits'])} "
            f"unmasked_ratio={audit['unmasked_ratio']:.2%}",
            flush=True,
        )
        if audit["zero_unmasked_rows"]:
            print(
                f"[FAIL] {audit['split']} has rows with 0 unmasked tokens: {audit['zero_unmasked_rows'][:10]}",
                file=sys.stderr,
            )
            return 1
        if audit["leak_hits"]:
            print(
                f"[FAIL] {audit['split']} leaked forbidden tool tokens into labels: {audit['leak_hits'][:10]}",
                file=sys.stderr,
            )
            return 1

    # (e) Meta-device model config + forward logit scaling inspection + LoRA regex verification
    cfg = AutoConfig.from_pretrained(base_model, token=hf_token)
    model_cls = (
        AutoModelForImageTextToText
        if preset.get("model_loader") == "image_text_to_text"
        else AutoModelForCausalLM
    )
    with torch.device("meta"):
        meta_model = model_cls.from_config(cfg)

    try:
        fwd_src = inspect.getsource(type(meta_model).forward)
    except (OSError, TypeError):
        fwd_src = ""
    logit_scaling_hits = [
        kw
        for kw in ("scale_width", "dim_model_base", "output_multiplier", "logit_softcap")
        if kw in fwd_src
    ]
    text_cfg = getattr(cfg, "text_config", cfg)
    config_scaling = {
        kw: getattr(text_cfg, kw, None)
        for kw in ("output_multiplier", "dim_model_base", "scale_width", "final_logit_softcapping", "hidden_size")
    }
    supports_sdpa = getattr(meta_model, "_supports_sdpa", None)

    lora_audit = _match_lora_target_modules(meta_model, target_modules, args.lora_r)
    print(
        f"[preflight][lora] matched_count={lora_audit['matched_count']} "
        f"routed_experts={lora_audit['routed_expert_match_count']} "
        f"est_params={lora_audit['estimated_trainable_lora_params']:,} "
        f"est_vram_8bit={lora_audit['estimated_lora_vram_8bit_gib']:.4f} GiB "
        f"est_vram_cons={lora_audit['estimated_lora_vram_conservative_gib']:.4f} GiB "
        f"supports_sdpa={supports_sdpa} logit_scaling_fwd={logit_scaling_hits}",
        flush=True,
    )
    print(f"[preflight][lora] sample={lora_audit['sample_matched']}", flush=True)

    if lora_audit["matched_count"] == 0:
        print(f"[FAIL] target_modules matched 0 nn.Linear layers: {target_modules!r}", file=sys.stderr)
        return 1
    if args.model_preset == "minicpm5" and lora_audit["routed_expert_match_count"] > 0:
        print(
            f"[FAIL] minicpm5 target_modules matched {lora_audit['routed_expert_match_count']} routed expert "
            f"modules! Sample: {lora_audit['routed_expert_matches'][:5]}",
            file=sys.stderr,
        )
        return 1

    # (f) Validate TrainingArguments on CPU
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    cpu_flag_kwargs: dict[str, Any] = {"use_cpu": True} if "use_cpu" in ta_params else {"no_cuda": True}

    def _build_ta(optim_name: str) -> TrainingArguments:
        return TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            warmup_steps=args.warmup_ratio,
            lr_scheduler_type="cosine",
            optim=optim_name,
            weight_decay=0.01,
            max_grad_norm=1.0,
            bf16=False,
            fp16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=5,
            eval_strategy="steps" if val_audit is not None else "no",
            eval_steps=args.eval_steps if val_audit is not None else None,
            prediction_loss_only=True,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
            remove_unused_columns=False,
            **cpu_flag_kwargs,
        )

    optim_check: dict[str, Any] = {"requested_optim": args.optim}
    try:
        _build_ta(args.optim)
        optim_check["optim_validated_cpu"] = True
        optim_check["fallback_optim_used"] = None
        print(f"[preflight][args] TrainingArguments validated on CPU with optim={args.optim!r}.", flush=True)
    except Exception as exc:  # noqa: BLE001
        optim_check["optim_validated_cpu"] = False
        optim_check["requested_optim_cpu_error"] = str(exc)
        _build_ta("adamw_torch")
        optim_check["fallback_optim_used"] = "adamw_torch"
        print(
            f"[preflight][args] optim={args.optim!r} rejected on CPU ({exc}); "
            "fallback validation with optim='adamw_torch' PASSED.",
            flush=True,
        )

    # (g) Disk & native build toolchain
    disk = shutil.disk_usage(output_dir)
    tools = {name: shutil.which(name) for name in ("git", "cmake", "g++")}
    disk_free_gib = round(disk.free / (1024**3), 2)
    disk_total_gib = round(disk.total / (1024**3), 2)
    print(f"[preflight][sys] disk_free={disk_free_gib}/{disk_total_gib} GiB | tools={tools}", flush=True)

    # (h) Write preflight_report.json
    report = {
        "status": "ok",
        "model_preset": args.model_preset,
        "base_model": base_model,
        "backend": backend,
        "transformers_version": importlib.metadata.version("transformers"),
        "hf_user": hf_user,
        "dataset_repo": dataset_info.id,
        "max_seq_length": max_seq_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "target_modules": target_modules,
        "required_markers_count": len(required_markers),
        "masking_audit": {"train": train_audit, "val": val_audit},
        "meta_model": {
            "class": type(meta_model).__name__,
            "supports_sdpa": supports_sdpa,
            "logit_scaling_in_forward": logit_scaling_hits,
            "config_scaling": config_scaling,
        },
        "lora_audit": lora_audit,
        "training_args_check": optim_check,
        "system": {
            "disk_free_gib": disk_free_gib,
            "disk_total_gib": disk_total_gib,
            "tools": tools,
        },
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[preflight][OK] Wrote {report_path}", flush=True)
    return 0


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
    extra_instruction_parts = preset.get("extra_instruction_parts", [])
    response_part = preset["response_part"]
    inline_spans = preset["inline_masked_spans"]
    required_markers = preset["required_markers"]
    target_modules = (
        args.target_modules_regex
        if args.target_modules_regex is not None
        else preset.get("target_modules", DEFAULT_TARGET_MODULES)
    )
    export_lora_gguf = (
        bool(preset.get("default_export_lora_gguf", False))
        if args.export_lora_gguf is None
        else bool(args.export_lora_gguf)
    )
    output_dir = Path(args.output_dir) if args.output_dir else Path(f"/tmp/{args.model_preset}_sft_out")

    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    print(
        f"=== Step 03: {backend} {mode_label} Training | preset={args.model_preset} | "
        f"model={base_model} | harness={args.harness} ===",
        flush=True,
    )

    if backend == "trl_peft" and args.load_in_4bit and not preset.get("allow_4bit_qlora", False):
        print(
            f"[FAIL] preset={args.model_preset} uses native BF16 LoRA (fits 40GB A100 directly); "
            "omit --load-in-4bit to preserve sparse MoE routing stability.",
            file=sys.stderr,
        )
        return 1

    if backend == "trl_peft" and args.load_in_4bit and not args.skip_gguf and not export_lora_gguf:
        print(
            "[FAIL] In-place `merge_and_unload()` on a 4-bit NF4 model OOMs 40GB GPUs and degrades weights. "
            "Use the default standalone `--lora` GGUF export (`--export-lora-gguf` or omit `--export-merged-gguf`), "
            "then run `scripts/06_merge_and_quantize_gguf.py` on CPU for exact BF16 merge -> Q8_0/Q6_K.",
            file=sys.stderr,
        )
        return 1

    if args.dry_run_preflight:
        return run_dry_run_preflight(
            args=args,
            preset=preset,
            backend=backend,
            base_model=base_model,
            max_seq_length=max_seq_length,
            instruction_part=instruction_part,
            extra_instruction_parts=extra_instruction_parts,
            response_part=response_part,
            inline_spans=inline_spans,
            required_markers=required_markers,
            target_modules=target_modules,
            output_dir=output_dir,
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

    if backend == "trl_peft":
        bootstrap_trl_peft_env(preset.get("min_transformers_version", "5.25.0"))
        bf16_supported = bool(torch.cuda.is_bf16_supported())
    else:
        bootstrap_unsloth_env()
        # Import unsloth BEFORE transformers/trl/peft so Unsloth patches kernels cleanly
        import unsloth  # noqa: F401
        from trl import SFTConfig, SFTTrainer
        from unsloth import FastLanguageModel, FastModel, is_bfloat16_supported
        from unsloth.chat_templates import train_on_responses_only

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
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            from transformers import (
                AutoModelForCausalLM,
                AutoModelForImageTextToText,
                AutoTokenizer,
                BitsAndBytesConfig,
                Trainer,
                TrainerCallback,
                TrainingArguments,
            )

            tokenizer = AutoTokenizer.from_pretrained(base_model, token=hf_token)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            processor = tokenizer

            model_cls = (
                AutoModelForImageTextToText
                if preset.get("model_loader") == "image_text_to_text"
                else AutoModelForCausalLM
            )
            compute_dtype = torch.bfloat16 if bf16_supported else torch.float16
            cur_dev = torch.cuda.current_device()
            if preset.get("model_loader") == "image_text_to_text":
                # Keep frozen vision encoder/adapter on CPU for text-only SFT (~2.5 GiB VRAM saved,
                # zero Params4bit CPU-transfer issues, and PEFT still saves identical language LoRA weights).
                dev_map: dict[str, Any] = {
                    "model.language_model": cur_dev,
                    "lm_head": cur_dev,
                    "model.vision_tower": "cpu",
                    "model.vision_adapter": "cpu",
                    "model.vision_projection": "cpu",
                }
            else:
                dev_map = {"": cur_dev}
            load_kwargs: dict[str, Any] = {
                "device_map": dev_map,
                "attn_implementation": "sdpa",
                "token": hf_token,
            }
            if args.load_in_4bit:
                bnb_kwargs: dict[str, Any] = {
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_use_double_quant": True,
                    "bnb_4bit_compute_dtype": compute_dtype,
                }
                if preset.get("model_loader") == "image_text_to_text":
                    bnb_kwargs["llm_int8_enable_fp32_cpu_offload"] = True
                    bnb_kwargs["llm_int8_skip_modules"] = [
                        "lm_head",
                        "vision_tower",
                        "vision_adapter",
                        "vision_projection",
                    ]
                load_kwargs["quantization_config"] = BitsAndBytesConfig(**bnb_kwargs)
                load_kwargs["dtype"] = compute_dtype
            else:
                load_kwargs["dtype"] = compute_dtype

            model = model_cls.from_pretrained(base_model, **load_kwargs)
            model.config.use_cache = False
            if preset.get("model_loader") == "image_text_to_text":
                alloc_gib = torch.cuda.memory_allocated() / (1024**3)
                print(
                    f"[vram] Loaded text backbone on CUDA (vision tower kept on CPU) | "
                    f"CUDA allocated={alloc_gib:.2f} GiB",
                    flush=True,
                )
            if args.load_in_4bit:
                model = prepare_model_for_kbit_training(
                    model,
                    use_gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False},
                )
            else:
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
                target_modules=target_modules,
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

        # 6. Build HF Datasets using verified rendered text (avoid double-BOS only for SFTTrainer;
        #    trl_peft encodes with add_special_tokens=False so BOS must stay intact in `text`).
        bos_tok = getattr(tokenizer, "bos_token", None) or ""
        strip_bos = bool(backend != "trl_peft" and bos_tok and getattr(tokenizer, "add_bos_token", False))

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
        output_dir.mkdir(parents=True, exist_ok=True)

        best_lora_cb = None
        if backend == "trl_peft":
            train_tok = tokenize_and_mask_rows(
                train_text_rows,
                tokenizer,
                max_seq_length,
                instruction_part,
                response_part,
                inline_spans,
                extra_instruction_parts=extra_instruction_parts,
            )
            val_tok = (
                tokenize_and_mask_rows(
                    val_text_rows,
                    tokenizer,
                    max_seq_length,
                    instruction_part,
                    response_part,
                    inline_spans,
                    extra_instruction_parts=extra_instruction_parts,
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
                optim=args.optim,
                weight_decay=0.01,
                max_grad_norm=1.0,
                bf16=bf16_supported,
                fp16=not bf16_supported,
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                logging_steps=5,
                eval_strategy="steps" if val_ds is not None else "no",
                eval_steps=args.eval_steps if val_ds is not None else None,
                prediction_loss_only=True,
                save_strategy="no",
                report_to="none",
                seed=args.seed,
                remove_unused_columns=False,
            )

            class ChunkedLossTrainer(Trainer):
                """Compute lm_head + cross-entropy in 128-token chunks on unmasked labels only (~6 GiB VRAM saved)."""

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
                        text_cfg = getattr(base_lm.config, "text_config", base_lm.config)
                        out_mult = getattr(text_cfg, "output_multiplier", None)
                        dim_model_base = getattr(text_cfg, "dim_model_base", None)
                        hidden_size = getattr(text_cfg, "hidden_size", None)
                        scale_width: float | None = None
                        if out_mult is None and dim_model_base and hidden_size:
                            scale_width = float(hidden_size) / float(dim_model_base)
                        elif out_mult is None and getattr(text_cfg, "scale_width", None) is not None:
                            scale_width = float(text_cfg.scale_width)
                        softcap = getattr(text_cfg, "final_logit_softcapping", None)

                        def _chunk_ce(h_c: torch.Tensor, y_c: torch.Tensor) -> torch.Tensor:
                            logits = lm_head(h_c.to(lm_head.weight.dtype)).float()
                            if out_mult is not None:
                                logits = logits * float(out_mult)
                            elif scale_width:
                                logits = logits / scale_width
                            if softcap is not None:
                                cap = float(softcap)
                                logits = torch.tanh(logits / cap) * cap
                            return F.cross_entropy(logits, y_c, reduction="sum")

                        total_loss = hidden_states.new_zeros((), dtype=torch.float32)
                        chunk_size = 128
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

            callbacks = []
            if args.save_best_lora and val_ds is not None:
                best_lora_dir = output_dir / "best_lora_adapter"

                class BestLoraCheckpointCallback(TrainerCallback):
                    """Save lightweight LoRA adapter (~390 MiB) whenever eval_loss improves."""

                    def __init__(self, target_dir: Path):
                        self.target_dir = target_dir
                        self.best_eval_loss: float | None = None
                        self.best_eval_step: int | None = None

                    def on_evaluate(self, cb_args, state, control, model=None, metrics=None, **kwargs):
                        eval_loss = (metrics or {}).get("eval_loss")
                        if eval_loss is None or model is None:
                            return
                        val = float(eval_loss)
                        if self.best_eval_loss is None or val < self.best_eval_loss:
                            self.best_eval_loss = val
                            self.best_eval_step = int(state.global_step)
                            self.target_dir.mkdir(parents=True, exist_ok=True)
                            model.save_pretrained(str(self.target_dir))
                            print(
                                f"[best-lora] step={self.best_eval_step} eval_loss={self.best_eval_loss:.4f} "
                                f"-> saved {self.target_dir}",
                                flush=True,
                            )

                best_lora_cb = BestLoraCheckpointCallback(best_lora_dir)
                callbacks.append(best_lora_cb)

            trainer = ChunkedLossTrainer(
                model=model,
                args=train_args,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                callbacks=callbacks,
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
                eval_steps=args.eval_steps if val_ds is not None else None,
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
        for bad_tok in ("<tool_output", "<tool_response>"):
            bad_ids = tokenizer.encode(bad_tok, add_special_tokens=False)
            pos = 0
            while bad_ids:
                idx = find_subsequence(sample_ids, bad_ids, pos)
                if idx == -1:
                    break
                if any(sample_labels[j] != -100 for j in range(idx, idx + len(bad_ids))):
                    raise RuntimeError(f"CRITICAL: {bad_tok!r} leaked into unmasked labels on row 0!")
                pos = idx + len(bad_ids)

        # 8. Train
        print(f"[train] Starting {mode_label} fine-tuning ...", flush=True)
        train_result = trainer.train()
        eval_metrics = trainer.evaluate() if val_ds is not None else {}
        peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        elapsed_train_s = time.time() - start_time
        print(
            f"[train] Finished in {elapsed_train_s / 60:.1f} min | peak_vram={peak_vram_gib:.2f} GiB | "
            f"train_loss={train_result.training_loss:.4f} | eval={eval_metrics}",
            flush=True,
        )

        # 9. Save & push LoRA safetensors adapter + chat_template.jinja + training_summary.json
        local_lora_dir = output_dir / "lora_adapter"
        model.save_pretrained(str(local_lora_dir))
        tokenizer.save_pretrained(str(local_lora_dir))
        (local_lora_dir / "chat_template.jinja").write_text(chat_tpl, encoding="utf-8")

        final_eval_loss = (
            float(eval_metrics["eval_loss"])
            if isinstance(eval_metrics, dict) and eval_metrics.get("eval_loss") is not None
            else None
        )
        best_eval_loss = best_lora_cb.best_eval_loss if best_lora_cb is not None else final_eval_loss
        best_eval_step = (
            best_lora_cb.best_eval_step
            if best_lora_cb is not None
            else (int(train_result.global_step) if final_eval_loss is not None else None)
        )
        exported_checkpoint = "final"
        export_lora_dir = local_lora_dir
        if (
            best_lora_cb is not None
            and best_lora_cb.best_eval_loss is not None
            and (final_eval_loss is None or best_lora_cb.best_eval_loss < final_eval_loss)
            and (best_lora_cb.target_dir / "adapter_model.safetensors").exists()
        ):
            exported_checkpoint = "best"
            export_lora_dir = best_lora_cb.target_dir
            tokenizer.save_pretrained(str(export_lora_dir))
            (export_lora_dir / "chat_template.jinja").write_text(chat_tpl, encoding="utf-8")
            print(
                f"[best-lora] Exporting best checkpoint from step {best_eval_step} "
                f"(best_eval_loss={best_eval_loss:.4f} < final_eval_loss={final_eval_loss})",
                flush=True,
            )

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
                "target_modules": target_modules,
                "export_lora_gguf": export_lora_gguf,
                "epochs": args.epochs,
                "max_steps": args.max_steps,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "lr": args.lr,
                "optim": args.optim,
                "eval_steps": args.eval_steps,
                "save_best_lora": bool(args.save_best_lora),
                "seed": args.seed,
                "instruction_part": instruction_part,
                "extra_instruction_parts": extra_instruction_parts,
                "response_part": response_part,
                "inline_masked_spans": inline_spans,
            },
            "dataset_counts": {"train": len(train_raw), "val": len(val_raw)},
            "metrics": {
                "train_loss": float(train_result.training_loss),
                "global_step": int(train_result.global_step),
                "eval": eval_metrics,
                "final_eval_loss": final_eval_loss,
                "best_eval_loss": best_eval_loss,
                "best_eval_step": best_eval_step,
                "exported_checkpoint": exported_checkpoint,
                "train_minutes": round(elapsed_train_s / 60.0, 2),
            },
        }
        summary_path = export_lora_dir / "training_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        print(f"[push] Uploading LoRA safetensors adapter ({exported_checkpoint}) -> {args.lora_repo} ...", flush=True)
        api.upload_folder(
            folder_path=str(export_lora_dir),
            repo_id=args.lora_repo,
            repo_type="model",
            commit_message=f"Upload {base_model} {args.harness} {mode_label} adapter ({exported_checkpoint})",
        )
        print(f"[ok] LoRA pushed: https://huggingface.co/{args.lora_repo}", flush=True)

        # 10. Export & push GGUF (standalone F16 --lora GGUF or merged quantized GGUF) before ephemeral VM terminates
        if not args.skip_gguf:
            model_prefix = f"{base_model.split('/')[-1]}-{args.harness}"
            if export_lora_gguf:
                print(
                    f"[push] Converting PEFT LoRA -> standalone F16 GGUF (--lora) & pushing -> {args.gguf_repo} ...",
                    flush=True,
                )
                export_lora_gguf_via_llamacpp(
                    lora_dir=export_lora_dir,
                    base_model=base_model,
                    gguf_repo=args.gguf_repo,
                    model_prefix=model_prefix,
                    api=api,
                    chat_tpl_path=export_lora_dir / "chat_template.jinja",
                    summary_path=summary_path,
                    work_dir=output_dir,
                    hf_token=hf_token,
                )
            elif backend == "trl_peft":
                print(
                    f"[push] Merging LoRA ({exported_checkpoint}) & pushing {args.gguf_quant.upper()} GGUF -> {args.gguf_repo} ...",
                    flush=True,
                )
                model = _prepare_peft_model_for_export(model, export_lora_dir, exported_checkpoint)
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

                export_merged_gguf_via_llamacpp(
                    merged_dir=merged_dir,
                    gguf_repo=args.gguf_repo,
                    gguf_quant=args.gguf_quant,
                    model_prefix=model_prefix,
                    api=api,
                    chat_tpl_path=export_lora_dir / "chat_template.jinja",
                    summary_path=summary_path,
                    work_dir=output_dir,
                )
            else:
                print(
                    f"[push] Merging LoRA ({exported_checkpoint}) & pushing {args.gguf_quant.upper()} GGUF -> {args.gguf_repo} ...",
                    flush=True,
                )
                model = _prepare_peft_model_for_export(model, export_lora_dir, exported_checkpoint)
                model.push_to_hub_gguf(
                    args.gguf_repo,
                    tokenizer,
                    quantization_method=args.gguf_quant,
                    token=hf_token,
                )
                api.upload_file(
                    path_or_fileobj=str(export_lora_dir / "chat_template.jinja"),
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
