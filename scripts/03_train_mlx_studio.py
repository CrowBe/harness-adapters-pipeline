#!/usr/bin/env python3
"""
Step 03 (Apple Silicon MLX): Self-contained 4-bit QLoRA trainer for Muse-Glimmer-1.5-30B.

Runs natively on Apple Silicon Mac Studio (64 GiB unified RAM) via `mlx` + `mlx_lm`
(e.g., `/Users/niki/Repos/tensorfold-opt-pipeline/runs/neon-high/.venv-omlx/bin/python`)
at $0 Colab GPU cost.

Key correctness guardrails:
  1. Exact multi-turn response-only loss masking matching `scripts/03_train_unsloth_colab.py`
     (NOT `mlx_lm.lora`'s single-offset `mask_prompt`), asserting `unmasked > 0` and zero
     leaked `<tool_output` / `<tool_response>` tokens across 100% of train + val rows.
  2. Memory-safe chunked `lm_head` + `output_multiplier` + `final_logit_softcapping`
     cross-entropy loss wrapped in `mx.checkpoint` over unmasked assistant tokens only.
  3. Exact MLX -> PEFT adapter export (`lora_a/b` transposed to `lora_A/B.weight`, BF16,
     832 tensors / 416 module pairs) + non-destructive standalone F16 `--lora` GGUF export
     via `convert_lora_to_gguf.py` (without modifying the `llama.cpp` git checkout).

Examples:
    # Offline PEFT transpose parity self-test (numpy only, runs on Linux or macOS):
    uv run --with numpy python scripts/03_train_mlx_studio.py --self-test-peft-parity

    # 1-step timing & memory smoke test on Mac Studio:
    /path/to/.venv-omlx/bin/python scripts/03_train_mlx_studio.py \
        --max-steps 1 --skip-eval --skip-push
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

DEFAULT_MLX_MODEL = "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit"
DEFAULT_BASE_MODEL = "meta-models/Muse-Glimmer-1.5-30B"
DEFAULT_DATASET_REPO = "CrowBe/muse-glimmer-1.5-30b-pi-v2-sft"
DEFAULT_LORA_REPO = "CrowBe/Muse-Glimmer-1.5-30B-pi-v2-lora"
DEFAULT_GGUF_REPO = "CrowBe/Muse-Glimmer-1.5-30B-pi-v2-GGUF"
DEFAULT_WORK_DIR = "/Users/niki/models/muse-glimmer-1.5-v2-work"
DEFAULT_LLAMA_CPP_DIR = "/Users/niki/Repos/llama.cpp"

INSTRUCTION_PART = "<|start|>user<|message|>"
EXTRA_INSTRUCTION_PARTS = [
    "<|start|>tool",
    "<|start|>developer<|message|>",
    "<|start|>system<|message|>",
]
RESPONSE_PART = "<|start|>assistant"
REQUIRED_MARKERS = [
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
]
LORA_KEYS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "self_attn.gate_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]
PEFT_TARGET_REGEX = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
EXPECTED_LORA_PAIRS = 52 * len(LORA_KEYS)  # 416
EXPECTED_LORA_TENSORS = EXPECTED_LORA_PAIRS * 2  # 832
EXPECTED_TRAINABLE_PARAMS_R16 = 104_792_064

_MLX_LORA_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.([^.]+)\.lora_([ab])$")
_PEFT_LORA_KEY_RE = re.compile(
    r"^base_model\.model\.model\.language_model\.layers\.(\d+)\.(self_attn|mlp)\.([^.]+)\.lora_([AB])\.weight$"
)
_METAL_INTERACTIVITY_MARKERS = (
    "Impacting Interactivity",
    "kIOGPUCommandBufferCallbackErrorImpactingInteractivity",
    "kIOGPUCommandBufferCallbackError",
)


def _is_metal_interactivity_error(exc: BaseException) -> bool:
    msg = str(exc)
    return any(marker in msg for marker in _METAL_INTERACTIVITY_MARKERS)


def _resolve_hf_token() -> str | None:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        val = token_file.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def find_subsequence(seq: list[int], sub: list[int], start: int = 0) -> int:
    n, m = len(seq), len(sub)
    if m == 0:
        return -1
    for i in range(start, n - m + 1):
        if seq[i : i + m] == sub:
            return i
    return -1


def load_jsonl_from_hf(dataset_repo: str, filename: str, token: str | None) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id=dataset_repo, filename=filename, repo_type="dataset", token=token))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tokenize_and_mask_rows(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_length: int,
    split_name: str,
) -> list[dict[str, Any]]:
    """
    Tokenize rendered `text` rows and compute exact multi-turn response-only loss positions.

    Asserts `unmasked > 0` (after causal shift) and zero leaked `<tool_output` / `<tool_response>`
    tokens across 100% of rows.
    """
    instruction_parts = [INSTRUCTION_PART, *EXTRA_INSTRUCTION_PARTS]
    instruction_ids_list = [
        tokenizer.encode(part, add_special_tokens=False) for part in instruction_parts if part
    ]
    response_ids = tokenizer.encode(RESPONSE_PART, add_special_tokens=False)
    forbidden_seqs = [
        (tok, tokenizer.encode(tok, add_special_tokens=False))
        for tok in ("<tool_output", "<tool_response>")
    ]

    print(
        f"[mask] {split_name}: delimiters user/tool={instruction_ids_list} | assistant={response_ids}",
        flush=True,
    )

    prepared: list[dict[str, Any]] = []
    lengths: list[int] = []
    total_unmasked = 0
    truncated = 0

    for idx, row in enumerate(rows):
        rid = row.get("id", f"{split_name}-{idx}")
        text = row.get("text")
        if not text:
            effort = row.get("reasoning_effort") or ("low" if row.get("reasoning_mode") == "disabled" else "high")
            if effort == "off":
                effort = "low"
            text = tokenizer.apply_chat_template(
                row["messages"],
                tools=row.get("tools") or None,
                tokenize=False,
                add_generation_prompt=False,
                reasoning_effort=effort,
                current_date=None,
            )

        full_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(full_ids) > max_seq_length:
            truncated += 1
        input_ids = full_ids[:max_seq_length]
        labels = [-100] * len(input_ids)

        events: list[tuple[int, str, int]] = []
        for needle in instruction_ids_list:
            pos = 0
            while True:
                found = find_subsequence(input_ids, needle, pos)
                if found == -1:
                    break
                events.append((found, "user", len(needle)))
                pos = found + len(needle)
        pos = 0
        while True:
            found = find_subsequence(input_ids, response_ids, pos)
            if found == -1:
                break
            events.append((found, "assistant", len(response_ids)))
            pos = found + len(response_ids)
        events.sort(key=lambda item: item[0])

        for i, (ev_pos, kind, nlen) in enumerate(events):
            end = events[i + 1][0] if i + 1 < len(events) else len(input_ids)
            if kind == "assistant":
                for j in range(ev_pos + nlen, end):
                    labels[j] = input_ids[j]

        # Strict anti-leak assertion for tool outputs across every single row
        for bad_tok, bad_ids in forbidden_seqs:
            cursor = 0
            while bad_ids:
                hit = find_subsequence(input_ids, bad_ids, cursor)
                if hit == -1:
                    break
                if any(labels[j] != -100 for j in range(hit, hit + len(bad_ids))):
                    raise RuntimeError(
                        f"CRITICAL: {bad_tok!r} leaked into unmasked labels in {split_name} row {rid}!"
                    )
                cursor = hit + len(bad_ids)

        # Causal shift: position i predicts targets[i] = input_ids[i + 1]
        valid_indices = [i for i, lbl in enumerate(labels[1:]) if lbl != -100]
        if not valid_indices:
            raise RuntimeError(
                f"CRITICAL: zero unmasked assistant target tokens in {split_name} row {rid}!"
            )

        lengths.append(len(input_ids))
        total_unmasked += len(valid_indices)
        prepared.append(
            {
                "id": rid,
                "tokens": input_ids,
                "valid_indices": valid_indices,
            }
        )

    lengths.sort()
    p50 = lengths[len(lengths) // 2]
    p95 = lengths[int(0.95 * (len(lengths) - 1))]
    print(
        f"[ok] {split_name}: {len(prepared)}/{len(rows)} rows verified | "
        f"len min={lengths[0]} p50={p50} p95={p95} max={lengths[-1]} | "
        f"truncated={truncated} | mean_unmasked={total_unmasked / max(1, len(prepared)):.1f} tok/row | "
        "leaked_tool_outputs=0",
        flush=True,
    )
    return prepared


def _mlx_key_to_peft_key(mlx_key: str) -> str:
    match = _MLX_LORA_KEY_RE.match(mlx_key)
    if not match:
        raise ValueError(f"Unexpected MLX LoRA parameter key: {mlx_key!r}")
    layer_idx, sub, proj, ab = match.groups()
    peft_ab = "A" if ab == "a" else "B"
    return f"base_model.model.model.language_model.layers.{layer_idx}.{sub}.{proj}.lora_{peft_ab}.weight"


def _peft_key_to_mlx_key(peft_key: str) -> str:
    match = _PEFT_LORA_KEY_RE.match(peft_key)
    if not match:
        raise ValueError(f"Unexpected PEFT LoRA parameter key: {peft_key!r}")
    layer_idx, sub, proj, ab = match.groups()
    mlx_ab = "a" if ab == "A" else "b"
    return f"model.layers.{layer_idx}.{sub}.{proj}.lora_{mlx_ab}"


def _run_peft_parity_self_test() -> int:
    """Offline numpy test verifying MLX <-> PEFT LoRA round-trip transpose parity."""
    import numpy as np

    print("=== Self-Test: MLX <-> PEFT LoRA Transpose Parity ===", flush=True)
    rng = np.random.default_rng(3407)
    in_dim, out_dim, r, alpha = 64, 96, 16, 32
    scale = alpha / r

    x = rng.standard_normal((5, in_dim)).astype(np.float32)
    lora_a_mlx = rng.standard_normal((in_dim, r)).astype(np.float32)
    lora_b_mlx = rng.standard_normal((r, out_dim)).astype(np.float32)

    # MLX LoRALinear: (x @ lora_a @ lora_b) * scale
    out_mlx = (x @ lora_a_mlx @ lora_b_mlx) * scale

    # PEFT LoRA: (x @ lora_A.T @ lora_B.T) * (alpha / r)
    lora_A_peft = lora_a_mlx.T.copy()
    lora_B_peft = lora_b_mlx.T.copy()
    assert lora_A_peft.shape == (r, in_dim)
    assert lora_B_peft.shape == (out_dim, r)
    out_peft = (x @ lora_A_peft.T @ lora_B_peft.T) * (alpha / r)

    # Round-trip PEFT -> MLX reload
    lora_a_reloaded = lora_A_peft.T.copy()
    lora_b_reloaded = lora_B_peft.T.copy()
    assert np.array_equal(lora_a_mlx, lora_a_reloaded)
    assert np.array_equal(lora_b_mlx, lora_b_reloaded)

    max_diff = float(np.max(np.abs(out_mlx - out_peft)))
    denom = np.maximum(np.abs(out_mlx), np.abs(out_peft))
    max_rel_diff = float(np.max(np.abs(out_mlx - out_peft) / np.maximum(denom, 1e-8)))
    assert np.allclose(out_mlx, out_peft, rtol=1e-5, atol=1e-4), (
        f"PEFT parity mismatch: max_abs_diff={max_diff} max_rel_diff={max_rel_diff}"
    )

    # Verify bidirectional key mapping
    mlx_a = "model.layers.17.self_attn.gate_proj.lora_a"
    mlx_b = "model.layers.51.mlp.down_proj.lora_b"
    mapped_a = _mlx_key_to_peft_key(mlx_a)
    mapped_b = _mlx_key_to_peft_key(mlx_b)
    assert mapped_a == "base_model.model.model.language_model.layers.17.self_attn.gate_proj.lora_A.weight"
    assert mapped_b == "base_model.model.model.language_model.layers.51.mlp.down_proj.lora_B.weight"
    assert _peft_key_to_mlx_key(mapped_a) == mlx_a
    assert _peft_key_to_mlx_key(mapped_b) == mlx_b

    print(
        f"[ok] max_abs_diff={max_diff:.2e} max_rel_diff={max_rel_diff:.2e} "
        "(rtol=1e-5, atol=1e-4) | bidirectional key mapping + reload parity verified",
        flush=True,
    )
    print("[PASS] MLX <-> PEFT parity self-test passed.", flush=True)
    return 0


def export_mlx_lora_to_peft(
    model: Any,
    out_dir: Path,
    base_model: str,
    lora_r: int,
    lora_alpha: int,
    tokenizer: Any,
    chat_tpl: str,
    summary: dict[str, Any] | None = None,
) -> Path:
    """Export MLX LoRA trainable parameters to exact PEFT BF16 safetensors layout."""
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten

    out_dir.mkdir(parents=True, exist_ok=True)
    flat_params = tree_flatten(model.trainable_parameters())
    peft_keys_and_np: list[tuple[str, Any]] = []
    for mlx_key, arr in flat_params:
        peft_key = _mlx_key_to_peft_key(mlx_key)
        # Transpose MLX (in, r) / (r, out) -> PEFT (r, in) / (out, r)
        np_arr = np.asarray(arr.astype(mx.float32)).T.copy()
        peft_keys_and_np.append((peft_key, np_arr))

    if len(peft_keys_and_np) != EXPECTED_LORA_TENSORS:
        raise RuntimeError(
            f"Expected {EXPECTED_LORA_TENSORS} PEFT LoRA tensors ({EXPECTED_LORA_PAIRS} pairs), "
            f"got {len(peft_keys_and_np)}!"
        )

    adapter_path = out_dir / "adapter_model.safetensors"
    try:
        import torch
        from safetensors.torch import save_file

        tensors_pt = {
            k: torch.from_numpy(v).to(torch.bfloat16).contiguous()
            for k, v in peft_keys_and_np
        }
        save_file(tensors_pt, str(adapter_path), metadata={"format": "pt"})
    except ImportError:
        tensors_mx = {k: mx.array(v).astype(mx.bfloat16) for k, v in peft_keys_and_np}
        mx.save_safetensors(str(adapter_path), tensors_mx, metadata={"format": "pt"})

    adapter_cfg = {
        "alora_invocation_tokens": None,
        "alpha_pattern": {},
        "arrow_config": None,
        "astra_config": None,
        "auto_mapping": None,
        "base_model_name_or_path": base_model,
        "bias": "none",
        "corda_config": None,
        "ensure_weight_tying": False,
        "eva_config": None,
        "exclude_modules": None,
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "kasa_config": None,
        "layer_replication": None,
        "layers_pattern": None,
        "layers_to_transform": None,
        "loftq_config": {},
        "lora_alpha": int(lora_alpha),
        "lora_bias": False,
        "lora_dropout": 0.0,
        "lora_ga_config": None,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "monteclora_config": None,
        "peft_type": "LORA",
        "qalora_group_size": 16,
        "r": int(lora_r),
        "rank_pattern": {},
        "revision": None,
        "target_modules": PEFT_TARGET_REGEX,
        "target_parameters": None,
        "task_type": "CAUSAL_LM",
        "trainable_token_indices": None,
        "use_bdlora": None,
        "use_dora": False,
        "use_qalora": False,
        "use_rslora": False,
        "velora_config": None,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "chat_template.jinja").write_text(chat_tpl, encoding="utf-8")
    if summary is not None:
        (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[export] Saved PEFT BF16 adapter ({len(peft_keys_and_np)} tensors, "
        f"{adapter_path.stat().st_size / (1024**2):.1f} MiB) -> {out_dir}",
        flush=True,
    )
    return adapter_path


def load_peft_lora_into_mlx(model: Any, peft_dir: Path) -> int:
    """Load a saved PEFT BF16 safetensors adapter back into MLX LoRALinear weights."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    adapter_path = peft_dir / "adapter_model.safetensors"
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Resume adapter not found: {adapter_path}")

    expected_shapes = {k: tuple(arr.shape) for k, arr in tree_flatten(model.trainable_parameters())}
    expected_dtypes = {k: arr.dtype for k, arr in tree_flatten(model.trainable_parameters())}
    loaded_peft = mx.load(str(adapter_path))

    mlx_updates: list[tuple[str, Any]] = []
    for peft_key, arr in loaded_peft.items():
        mlx_key = _peft_key_to_mlx_key(peft_key)
        if mlx_key not in expected_shapes:
            raise KeyError(f"Resumed key {mlx_key!r} (from {peft_key!r}) not found in MLX trainable params")
        transposed = mx.transpose(arr).astype(expected_dtypes[mlx_key])
        if tuple(transposed.shape) != expected_shapes[mlx_key]:
            raise ValueError(
                f"Shape mismatch for {mlx_key}: expected {expected_shapes[mlx_key]}, got {tuple(transposed.shape)}"
            )
        mlx_updates.append((mlx_key, transposed))

    if len(mlx_updates) != len(expected_shapes):
        raise RuntimeError(
            f"Resume adapter tensor count mismatch: loaded {len(mlx_updates)}, expected {len(expected_shapes)}"
        )

    model.load_weights(mlx_updates, strict=False)
    mx.eval(model.trainable_parameters())
    print(
        f"[resume] Loaded {len(mlx_updates)} LoRA tensors from {adapter_path} into MLX model.",
        flush=True,
    )
    return len(mlx_updates)


def convert_peft_to_lora_gguf(
    lora_dir: Path,
    base_model: str,
    llama_cpp_dir: Path,
    out_gguf: Path,
    hf_token: str | None,
) -> Path:
    """
    Convert PEFT LoRA adapter -> standalone F16 `--lora` GGUF via `llama.cpp/convert_lora_to_gguf.py`
    without modifying the `llama.cpp` git checkout on disk.
    """
    if not (llama_cpp_dir / "convert_lora_to_gguf.py").is_file():
        raise FileNotFoundError(f"convert_lora_to_gguf.py not found in {llama_cpp_dir}")

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    gguf_py = str(llama_cpp_dir / "gguf-py")
    prev_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{gguf_py}:{prev_py}" if prev_py else gguf_py
    if hf_token:
        env["HF_TOKEN"] = hf_token

    mg_conv = llama_cpp_dir / "conversion" / "muse_glimmer.py"
    needs_patch = False
    if mg_conv.is_file():
        src = mg_conv.read_text(encoding="utf-8")
        if "tensor.ndim" in src or (
            'if bid is not None and name.endswith(f"model.layers.{bid}.self_attn.q_proj.weight"):' in src
        ):
            needs_patch = True

    if not needs_patch:
        cmd = [
            sys.executable,
            str(llama_cpp_dir / "convert_lora_to_gguf.py"),
            str(lora_dir),
            "--base-model-id",
            base_model,
            "--outtype",
            "f16",
            "--outfile",
            str(out_gguf),
        ]
        print(f"[gguf] Running convert_lora_to_gguf.py -> {out_gguf} ...", flush=True)
        subprocess.check_call(cmd, env=env)
    else:
        # Symlink llama.cpp into a temporary directory and patch only the copied conversion/muse_glimmer.py
        # so /Users/niki/Repos/llama.cpp remains completely clean.
        with tempfile.TemporaryDirectory(prefix="llamacpp_lora_patch_") as tmp_dir:
            tmp_llama = Path(tmp_dir) / "llama.cpp"
            tmp_llama.mkdir()
            for entry in llama_cpp_dir.iterdir():
                if entry.name == "conversion":
                    continue
                if entry.name == "convert_lora_to_gguf.py":
                    shutil.copy2(entry, tmp_llama / entry.name)
                else:
                    os.symlink(entry, tmp_llama / entry.name)
            tmp_conv = tmp_llama / "conversion"
            tmp_conv.mkdir()
            for entry in (llama_cpp_dir / "conversion").iterdir():
                if entry.name == "muse_glimmer.py":
                    orig = entry.read_text(encoding="utf-8")
                    patched = orig.replace("tensor.ndim", "tensor.dim()").replace(
                        'if bid is not None and name.endswith(f"model.layers.{bid}.self_attn.q_proj.weight"):',
                        'if not hasattr(data_torch, "get_lora_A_B") and bid is not None and name.endswith(f"model.layers.{bid}.self_attn.q_proj.weight"):',
                    )
                    (tmp_conv / "muse_glimmer.py").write_text(patched, encoding="utf-8")
                else:
                    os.symlink(entry, tmp_conv / entry.name)
            patch_env = env.copy()
            patch_env["PYTHONPATH"] = f"{tmp_llama}:{env['PYTHONPATH']}"
            cmd = [
                sys.executable,
                str(tmp_llama / "convert_lora_to_gguf.py"),
                str(lora_dir),
                "--base-model-id",
                base_model,
                "--outtype",
                "f16",
                "--outfile",
                str(out_gguf),
            ]
            print(
                f"[gguf] Running convert_lora_to_gguf.py (temp-patched muse_glimmer.py) -> {out_gguf} ...",
                flush=True,
            )
            subprocess.check_call(cmd, env=patch_env)

    size_mib = out_gguf.stat().st_size / (1024**2)
    print(f"[ok] Standalone LoRA GGUF written: {out_gguf} ({size_mib:.1f} MiB)", flush=True)
    return out_gguf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Native Apple Silicon MLX 4-bit QLoRA trainer for Muse-Glimmer-1.5-30B."
    )
    parser.add_argument("--mlx-model", default=DEFAULT_MLX_MODEL)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Optional local directory containing train.jsonl / val.jsonl (overrides --dataset-repo).",
    )
    parser.add_argument("--lora-repo", default=DEFAULT_LORA_REPO)
    parser.add_argument("--gguf-repo", default=DEFAULT_GGUF_REPO)
    parser.add_argument("--harness", default="pi")
    parser.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    parser.add_argument("--llama-cpp-dir", default=DEFAULT_LLAMA_CPP_DIR)
    parser.add_argument("--max-seq-length", type=int, default=6144)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument(
        "--save-steps",
        type=int,
        default=5,
        help="Save rolling resumable PEFT checkpoint (`latest_lora_adapter` + `trainer_state.json`) every N steps (0=off).",
    )
    parser.add_argument("--resume-from", default=None, help="Path to PEFT LoRA adapter dir to resume training from.")
    parser.add_argument(
        "--resume-step",
        type=int,
        default=0,
        help="Completed optimizer step corresponding to --resume-from (fast-forwards data cursor and cosine LR).",
    )
    parser.add_argument(
        "--resume-best-val-loss",
        type=float,
        default=None,
        help="Prior best validation loss (so --save-best-lora keeps the earlier best adapter if final eval is worse).",
    )
    parser.add_argument(
        "--resume-best-val-step",
        type=int,
        default=None,
        help="Step of prior best validation loss.",
    )
    parser.add_argument(
        "--metal-retries",
        type=int,
        default=5,
        help="Retries with cache clear & backoff on macOS Metal ImpactingInteractivity watchdog errors.",
    )
    parser.add_argument("--loss-chunk-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--save-best-lora", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-push", action="store_true")
    parser.add_argument("--skip-gguf", action="store_true")
    parser.add_argument("--private-repos", action="store_true")
    parser.add_argument("--self-test-peft-parity", action="store_true")
    return parser.parse_args()


def _lr_for_step(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if total_steps <= 1:
        return base_lr
    if step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def main() -> int:
    args = parse_args()
    if args.self_test_peft_parity:
        return _run_peft_parity_self_test()

    import mlx.core as mx
    import mlx.optimizers as optim
    from huggingface_hub import HfApi
    from mlx import nn
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm import load as mlx_load
    from mlx_lm.tuner.trainer import grad_checkpoint
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from transformers import AutoTokenizer

    peak_mem_fn = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    active_mem_fn = getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory
    clear_cache_fn = getattr(mx, "clear_cache", None) or mx.metal.clear_cache

    start_time = time.time()
    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    llama_cpp_dir = Path(args.llama_cpp_dir).expanduser().resolve()
    hf_token = _resolve_hf_token()

    print(
        f"=== Step 03 (MLX Mac Studio): {args.mlx_model} | base={args.base_model} | "
        f"dataset={args.dataset_repo} | r={args.lora_r} alpha={args.lora_alpha} "
        f"lr={args.lr} grad_accum={args.grad_accum} seq={args.max_seq_length} ===",
        flush=True,
    )

    # 1. Verify HF auth upfront if pushing
    api: HfApi | None = None
    if not args.skip_push:
        if not hf_token:
            print("[FAIL] HF_TOKEN (or ~/.cache/huggingface/token) required unless --skip-push is set.", file=sys.stderr)
            return 1
        api = HfApi(token=hf_token)
        who = api.whoami()
        print(f"[hf] Authenticated as {who.get('name')}", flush=True)
        api.create_repo(repo_id=args.lora_repo, repo_type="model", private=args.private_repos, exist_ok=True)
        if not args.skip_gguf:
            api.create_repo(repo_id=args.gguf_repo, repo_type="model", private=args.private_repos, exist_ok=True)

    # 2. Load dataset (local --dataset-dir or HF --dataset-repo) & validate 100% BEFORE loading MLX model
    if args.dataset_dir:
        ds_dir = Path(args.dataset_dir).expanduser().resolve()
        print(f"[data] Loading train/val from local dir {ds_dir} ...", flush=True)
        train_raw = [
            json.loads(line)
            for line in (ds_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        val_raw = []
        val_file = ds_dir / "val.jsonl"
        if not args.skip_eval and val_file.exists():
            val_raw = [
                json.loads(line)
                for line in val_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    else:
        print(f"[data] Loading train/val from {args.dataset_repo} ...", flush=True)
        train_raw = load_jsonl_from_hf(args.dataset_repo, "train.jsonl", hf_token)
        val_raw = []
        if not args.skip_eval:
            try:
                val_raw = load_jsonl_from_hf(args.dataset_repo, "val.jsonl", hf_token)
            except Exception:  # noqa: BLE001
                print("[warn] val.jsonl not found; continuing without eval.", flush=True)
    if not train_raw:
        print("[FAIL] train.jsonl is empty.", file=sys.stderr)
        return 1

    print(f"[tok] Loading tokenizer from {args.base_model} for fail-fast validation ...", flush=True)
    hf_tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_token)
    chat_tpl = getattr(hf_tokenizer, "chat_template", None) or ""
    missing_markers = [m for m in REQUIRED_MARKERS if m not in chat_tpl]
    if missing_markers:
        raise RuntimeError(f"Tokenizer chat_template missing required muse_glimmer markers: {missing_markers}")
    print(f"[ok] Verified pinned muse_glimmer chat_template markers (vocab={len(hf_tokenizer)}).", flush=True)

    train_rows = tokenize_and_mask_rows(train_raw, hf_tokenizer, args.max_seq_length, "train")
    val_rows = (
        tokenize_and_mask_rows(val_raw, hf_tokenizer, args.max_seq_length, "val")
        if val_raw
        else []
    )

    # 3. Load 4-bit MLX model & attach LoRA to all 52 layers (8 projections/layer = 416 pairs)
    t_load0 = time.time()
    print(f"[model] Loading MLX model {args.mlx_model} ...", flush=True)
    model, mlx_tok = mlx_load(args.mlx_model)
    load_sec = time.time() - t_load0
    model.freeze()

    lora_scale = args.lora_alpha / args.lora_r
    linear_to_lora_layers(
        model,
        num_layers=-1,
        config={
            "rank": args.lora_r,
            "scale": lora_scale,
            "dropout": 0.0,
            "keys": LORA_KEYS,
        },
    )
    flat_trainable = tree_flatten(model.trainable_parameters())
    trainable_params = sum(int(arr.size) for _, arr in flat_trainable)
    print(
        f"[model] Loaded in {load_sec:.1f}s | active_mem={active_mem_fn() / (1024**3):.2f} GiB | "
        f"trainable_arrays={len(flat_trainable)} ({len(flat_trainable) // 2} pairs) | "
        f"trainable_params={trainable_params:,}",
        flush=True,
    )
    if len(flat_trainable) != EXPECTED_LORA_TENSORS:
        raise RuntimeError(
            f"Expected {EXPECTED_LORA_TENSORS} trainable LoRA arrays ({EXPECTED_LORA_PAIRS} pairs), "
            f"got {len(flat_trainable)}! Sample keys: {[k for k, _ in flat_trainable[:6]]}"
        )
    if args.lora_r == 16 and trainable_params != EXPECTED_TRAINABLE_PARAMS_R16:
        raise RuntimeError(
            f"Expected {EXPECTED_TRAINABLE_PARAMS_R16:,} trainable params for r=16, got {trainable_params:,}!"
        )

    # Enable gradient checkpointing on decoder layers to keep 6144-seq VRAM comfortably under 40 GiB
    grad_checkpoint(model.layers[0])
    print("[model] Enabled gradient checkpointing on all 52 decoder layers.", flush=True)

    if args.resume_from:
        resume_dir = Path(args.resume_from).expanduser().resolve()
        load_peft_lora_into_mlx(model, resume_dir)

    # Save reference tokenizer check (verify MLX wrapper tokenizer matches if chat_template present)
    inner_mlx_tok = getattr(mlx_tok, "_tokenizer", mlx_tok)
    if getattr(inner_mlx_tok, "chat_template", None):
        mlx_missing = [m for m in REQUIRED_MARKERS if m not in inner_mlx_tok.chat_template]
        if mlx_missing:
            print(f"[warn] MLX checkpoint chat_template missing {mlx_missing}; will save base_model template.", flush=True)

    out_mult = float(model.args.output_multiplier)
    softcap = float(model.args.final_logit_softcapping)
    chunk_size = int(args.loss_chunk_size)

    def _chunk_ce(h_c: Any, y_c: Any) -> Any:
        logits = model.lm_head(h_c).astype(mx.float32)
        logits = logits * out_mult
        logits = mx.tanh(logits / softcap) * softcap
        return nn.losses.cross_entropy(logits, y_c, reduction="sum")

    def compute_loss(mod: Any, inputs: Any, targets: Any, valid_idx: Any) -> Any:
        hidden = mod.model(inputs[None, :])[0]  # (L-1, hidden)
        valid_h = hidden[valid_idx]
        valid_y = targets[valid_idx]
        n_valid = int(valid_idx.shape[0])
        total = mx.array(0.0, dtype=mx.float32)
        for start in range(0, n_valid, chunk_size):
            end = min(n_valid, start + chunk_size)
            y_c = mx.stop_gradient(valid_y[start:end])

            def _ce_chunk(h_c: Any, _y: Any = y_c) -> Any:
                return _chunk_ce(h_c, mx.stop_gradient(_y))

            total = total + mx.checkpoint(_ce_chunk)(valid_h[start:end])
        return total / float(n_valid)

    def compute_loss_eval(mod: Any, inputs: Any, targets: Any, valid_idx: Any) -> Any:
        hidden = mod.model(inputs[None, :])[0]
        valid_h = hidden[valid_idx]
        valid_y = targets[valid_idx]
        n_valid = int(valid_idx.shape[0])
        total = mx.array(0.0, dtype=mx.float32)
        for start in range(0, n_valid, chunk_size):
            end = min(n_valid, start + chunk_size)
            total = total + _chunk_ce(valid_h[start:end], valid_y[start:end])
        return total / float(n_valid)

    loss_and_grad_fn = nn.value_and_grad(model, compute_loss)

    def run_eval(step_label: int) -> float:
        if not val_rows:
            return float("nan")
        t_ev0 = time.time()
        model.eval()
        losses: list[float] = []
        for i, row in enumerate(val_rows, start=1):
            toks = mx.array(row["tokens"], dtype=mx.int32)
            v_idx = mx.array(row["valid_indices"], dtype=mx.int32)
            lv: float | None = None
            for attempt in range(1, max(1, args.metal_retries) + 1):
                try:
                    l_val = compute_loss_eval(model, toks[:-1], toks[1:], v_idx)
                    mx.eval(l_val)
                    lv = float(l_val.item())
                    break
                except RuntimeError as exc:
                    if _is_metal_interactivity_error(exc) and attempt < max(1, args.metal_retries):
                        wait_s = 15 * attempt
                        print(
                            f"[warn] Metal interactivity watchdog during eval step={step_label} row={i}/{len(val_rows)} "
                            f"(attempt {attempt}/{args.metal_retries}); clearing cache and retrying in {wait_s}s ...",
                            flush=True,
                        )
                        clear_cache_fn()
                        time.sleep(wait_s)
                        continue
                    raise
            assert lv is not None
            if not math.isfinite(lv):
                raise RuntimeError(f"Non-finite val loss ({lv}) at step {step_label} row {row['id']}")
            losses.append(lv)
            if i % 8 == 0:
                clear_cache_fn()
            if i % 10 == 0 or i == len(val_rows):
                print(
                    f"  [eval-progress] step={step_label} row={i}/{len(val_rows)} "
                    f"running_mean={sum(losses) / len(losses):.4f} elapsed={time.time() - t_ev0:.1f}s",
                    flush=True,
                )
        clear_cache_fn()
        model.train()
        mean_loss = sum(losses) / len(losses)
        print(
            f"[eval] step={step_label} val_loss={mean_loss:.4f} ({len(losses)} rows in {time.time() - t_ev0:.1f}s) | "
            f"peak_mem={peak_mem_fn() / (1024**3):.2f} GiB",
            flush=True,
        )
        return mean_loss

    # 4. Build schedule & training order
    rng = random.Random(args.seed)
    order: list[dict[str, Any]] = []
    full_epochs = math.ceil(args.epochs)
    for _ in range(max(1, full_epochs)):
        ep_rows = list(train_rows)
        rng.shuffle(ep_rows)
        order.extend(ep_rows)
    target_examples = round(len(train_rows) * args.epochs)
    if args.max_steps > 0:
        target_examples = min(len(order), args.max_steps * args.grad_accum)
        while len(order) < args.max_steps * args.grad_accum:
            ep_rows = list(train_rows)
            rng.shuffle(ep_rows)
            order.extend(ep_rows)
        order = order[: args.max_steps * args.grad_accum]
    else:
        order = order[:target_examples]

    total_steps = math.ceil(len(order) / args.grad_accum)
    start_step = max(0, int(args.resume_step))
    if start_step >= total_steps:
        raise ValueError(f"--resume-step ({start_step}) must be < total_steps ({total_steps})")
    warmup_steps = max(1, round(total_steps * args.warmup_ratio))
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)

    print(
        f"[train] Starting MLX 4-bit QLoRA: examples={len(order)} | start_step={start_step} -> total_steps={total_steps} | "
        f"warmup={warmup_steps} | grad_accum={args.grad_accum} | loss_chunk={chunk_size} | "
        f"save_steps={args.save_steps} | MLX_MAX_OPS_PER_BUFFER={os.getenv('MLX_MAX_OPS_PER_BUFFER', 'default')}",
        flush=True,
    )

    model.train()
    train_losses: list[float] = []
    step_times: list[float] = []
    micro_metrics: list[dict[str, Any]] = []
    eval_history: list[dict[str, Any]] = []
    best_val_loss: float | None = args.resume_best_val_loss
    best_val_step: int | None = args.resume_best_val_step
    best_lora_dir = work_dir / "best_lora_adapter"
    latest_lora_dir = work_dir / "latest_lora_adapter"
    state_path = work_dir / "trainer_state.json"

    if best_val_loss is not None and best_val_step is not None:
        eval_history.append({"step": best_val_step, "val_loss": round(best_val_loss, 5), "resumed": True})
        if args.resume_from and not (best_lora_dir / "adapter_model.safetensors").is_file():
            # Ensure best_lora_dir holds the prior best adapter if work_dir changed on resume
            shutil.copytree(Path(args.resume_from).expanduser().resolve(), best_lora_dir, dirs_exist_ok=True)
            print(f"[resume] Seeded {best_lora_dir} from --resume-from (val_loss={best_val_loss:.4f} @ step {best_val_step})", flush=True)

    t_train0 = time.time()
    cursor = start_step * args.grad_accum
    for step in range(start_step + 1, total_steps + 1):
        t_step0 = time.time()
        batch_rows = order[cursor : cursor + args.grad_accum]
        cursor += len(batch_rows)
        if not batch_rows:
            break

        cur_lr = _lr_for_step(step, total_steps, args.lr, warmup_steps)
        if start_step > 0 and step == start_step + 1:
            # Gentle 0.5x LR on the first resumed step while fresh AdamW moments initialize
            cur_lr *= 0.5
        optimizer.learning_rate = cur_lr

        acc_grads = None
        step_loss_sum = 0.0
        step_toks = 0
        for mb_i, row in enumerate(batch_rows, start=1):
            t_mb0 = time.time()
            toks = mx.array(row["tokens"], dtype=mx.int32)
            v_idx = mx.array(row["valid_indices"], dtype=mx.int32)
            loss_val: float | None = None
            for attempt in range(1, max(1, args.metal_retries) + 1):
                try:
                    loss, grads = loss_and_grad_fn(model, toks[:-1], toks[1:], v_idx)
                    mx.eval(grads, loss)
                    if acc_grads is None:
                        acc_grads = grads
                    else:
                        acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                        mx.eval(acc_grads)
                    del grads
                    loss_val = float(loss.item())
                    break
                except RuntimeError as exc:
                    if _is_metal_interactivity_error(exc) and attempt < max(1, args.metal_retries):
                        wait_s = 15 * attempt
                        print(
                            f"[warn] Metal interactivity watchdog at step={step} mb={mb_i}/{len(batch_rows)} "
                            f"seq={len(row['tokens'])} (attempt {attempt}/{args.metal_retries}); "
                            f"clearing cache and retrying in {wait_s}s ...",
                            flush=True,
                        )
                        clear_cache_fn()
                        time.sleep(wait_s)
                        continue
                    raise
            assert loss_val is not None
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite train loss ({loss_val}) at step={step} mb={mb_i} row={row['id']}!")

            mb_sec = time.time() - t_mb0
            seq_len = len(row["tokens"])
            n_unmasked = len(row["valid_indices"])
            mb_tps = seq_len / max(1e-6, mb_sec)
            step_loss_sum += loss_val
            step_toks += seq_len
            peak_gb = peak_mem_fn() / (1024**3)
            print(
                f"  [mb] step={step} mb={mb_i}/{len(batch_rows)} id={row['id']} "
                f"seq={seq_len} unmasked={n_unmasked} loss={loss_val:.4f} "
                f"sec={mb_sec:.2f}s ({mb_tps:.1f} tok/s) peak_mem={peak_gb:.2f} GiB",
                flush=True,
            )
            if step == start_step + 1:
                micro_metrics.append(
                    {
                        "id": row["id"],
                        "seq_len": seq_len,
                        "unmasked": n_unmasked,
                        "loss": round(loss_val, 4),
                        "sec": round(mb_sec, 3),
                        "tok_per_s": round(mb_tps, 2),
                        "peak_mem_gib": round(peak_gb, 2),
                    }
                )

        scale_inv = 1.0 / float(len(batch_rows))
        acc_grads = tree_map(lambda g, inv=scale_inv: g * inv, acc_grads)
        acc_grads, grad_norm = optim.clip_grad_norm(acc_grads, args.max_grad_norm)
        optimizer.update(model, acc_grads)
        mx.eval(model.trainable_parameters(), optimizer.state, grad_norm)
        del acc_grads
        clear_cache_fn()

        step_loss = step_loss_sum / len(batch_rows)
        step_sec = time.time() - t_step0
        train_losses.append(step_loss)
        step_times.append(step_sec)
        avg_step_sec = sum(step_times) / len(step_times)
        eta_min = (total_steps - step) * avg_step_sec / 60.0
        peak_gb = peak_mem_fn() / (1024**3)
        print(
            f"[step {step:3d}/{total_steps}] loss={step_loss:.4f} | lr={cur_lr:.2e} | "
            f"gnorm={float(grad_norm.item()):.3f} | toks={step_toks} | "
            f"sec={step_sec:.2f}s | eta={eta_min:.1f}m | peak_mem={peak_gb:.2f} GiB",
            flush=True,
        )

        if args.save_steps > 0 and step % args.save_steps == 0 and step < total_steps:
            export_mlx_lora_to_peft(
                model=model,
                out_dir=latest_lora_dir,
                base_model=args.base_model,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                tokenizer=hf_tokenizer,
                chat_tpl=chat_tpl,
            )
            state_payload = {
                "completed_step": step,
                "total_steps": total_steps,
                "best_val_loss": best_val_loss,
                "best_val_step": best_val_step,
                "last_step_loss": round(step_loss, 5),
                "eval_history": eval_history,
                "updated_at_epoch": round(time.time(), 1),
            }
            state_path.write_text(json.dumps(state_payload, indent=2) + "\n", encoding="utf-8")
            print(f"[ckpt] Saved rolling checkpoint at step={step}/{total_steps} -> {latest_lora_dir}", flush=True)

        if not args.skip_eval and val_rows and step % args.eval_steps == 0 and step < total_steps:
            val_loss = run_eval(step)
            eval_history.append({"step": step, "val_loss": round(val_loss, 5)})
            if args.save_best_lora and (best_val_loss is None or val_loss < best_val_loss):
                best_val_loss = val_loss
                best_val_step = step
                export_mlx_lora_to_peft(
                    model=model,
                    out_dir=best_lora_dir,
                    base_model=args.base_model,
                    lora_r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    tokenizer=hf_tokenizer,
                    chat_tpl=chat_tpl,
                )
                print(f"[best-lora] New best val_loss={best_val_loss:.4f} at step={best_val_step}", flush=True)

    train_minutes = (time.time() - t_train0) / 60.0
    final_eval_loss: float | None = None
    if not args.skip_eval and val_rows:
        final_eval_loss = run_eval(total_steps)
        eval_history.append({"step": total_steps, "val_loss": round(final_eval_loss, 5)})

    avg_train_loss = sum(train_losses) / max(1, len(train_losses))
    peak_mem_gib = peak_mem_fn() / (1024**3)
    print(
        f"[train] Done in {train_minutes:.2f} min | avg_train_loss={avg_train_loss:.4f} | "
        f"final_eval_loss={final_eval_loss} | peak_mem={peak_mem_gib:.2f} GiB",
        flush=True,
    )

    # 5. Export final PEFT adapter (and select best checkpoint if strictly better)
    final_lora_dir = work_dir / "lora_adapter"
    exported_checkpoint = "final"
    export_lora_dir = final_lora_dir
    chosen_best_loss = best_val_loss if best_val_loss is not None else final_eval_loss
    chosen_best_step = best_val_step if best_val_step is not None else (total_steps if final_eval_loss is not None else None)

    if (
        args.save_best_lora
        and best_val_loss is not None
        and (final_eval_loss is None or best_val_loss < final_eval_loss)
        and (best_lora_dir / "adapter_model.safetensors").is_file()
    ):
        exported_checkpoint = "best"
        export_lora_dir = best_lora_dir
        print(
            f"[best-lora] Using best checkpoint from step {best_val_step} "
            f"(best={best_val_loss:.4f} < final={final_eval_loss})",
            flush=True,
        )

    summary = {
        "backend": "mlx_lm_4bit_studio",
        "mlx_model": args.mlx_model,
        "base_model": args.base_model,
        "harness": args.harness,
        "dataset_repo": args.dataset_repo,
        "lora_repo": None if args.skip_push else args.lora_repo,
        "gguf_repo": None if (args.skip_push or args.skip_gguf) else args.gguf_repo,
        "hyperparameters": {
            "load_in_4bit": True,
            "max_seq_length": args.max_seq_length,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "target_modules": PEFT_TARGET_REGEX,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "eval_steps": args.eval_steps,
            "loss_chunk_size": args.loss_chunk_size,
            "save_best_lora": bool(args.save_best_lora),
            "seed": args.seed,
        },
        "dataset_counts": {"train": len(train_rows), "val": len(val_rows)},
        "metrics": {
            "train_loss": round(avg_train_loss, 5),
            "last_step_loss": round(train_losses[-1], 5) if train_losses else None,
            "global_step": total_steps,
            "eval_history": eval_history,
            "final_eval_loss": round(final_eval_loss, 5) if final_eval_loss is not None else None,
            "best_eval_loss": round(chosen_best_loss, 5) if chosen_best_loss is not None else None,
            "best_eval_step": chosen_best_step,
            "exported_checkpoint": exported_checkpoint,
            "load_seconds": round(load_sec, 2),
            "train_minutes": round(train_minutes, 2),
            "avg_step_seconds": round(sum(step_times) / max(1, len(step_times)), 2),
            "peak_mem_gib": round(peak_mem_gib, 2),
            "step1_micro_batches": micro_metrics,
        },
    }

    export_mlx_lora_to_peft(
        model=model,
        out_dir=final_lora_dir,
        base_model=args.base_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        tokenizer=hf_tokenizer,
        chat_tpl=chat_tpl,
        summary=summary,
    )
    if exported_checkpoint == "best":
        (best_lora_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Free MLX model memory before GGUF conversion
    model = None
    gc.collect()
    clear_cache_fn()

    summary_path = export_lora_dir / "training_summary.json"
    out_gguf: Path | None = None
    if not args.skip_gguf:
        model_prefix = f"{args.base_model.split('/')[-1]}-{args.harness}"
        out_gguf = work_dir / f"{model_prefix}-lora-F16.gguf"
        convert_peft_to_lora_gguf(
            lora_dir=export_lora_dir,
            base_model=args.base_model,
            llama_cpp_dir=llama_cpp_dir,
            out_gguf=out_gguf,
            hf_token=hf_token,
        )

    if not args.skip_push and api is not None:
        print(f"[push] Uploading PEFT LoRA ({exported_checkpoint}) -> {args.lora_repo} ...", flush=True)
        api.upload_folder(
            folder_path=str(export_lora_dir),
            repo_id=args.lora_repo,
            repo_type="model",
            commit_message=f"Upload {args.base_model} {args.harness} MLX 4-bit QLoRA adapter ({exported_checkpoint})",
        )
        print(f"[ok] LoRA pushed: https://huggingface.co/{args.lora_repo}", flush=True)
        if out_gguf is not None and out_gguf.is_file():
            api.upload_file(
                path_or_fileobj=str(out_gguf),
                path_in_repo=out_gguf.name,
                repo_id=args.gguf_repo,
                repo_type="model",
                commit_message="Upload standalone F16 LoRA GGUF (--lora)",
            )
            api.upload_file(
                path_or_fileobj=str(export_lora_dir / "chat_template.jinja"),
                path_in_repo="chat_template.jinja",
                repo_id=args.gguf_repo,
                repo_type="model",
                commit_message="Include pinned muse_glimmer chat_template.jinja",
            )
            api.upload_file(
                path_or_fileobj=str(summary_path),
                path_in_repo="training_summary.json",
                repo_id=args.gguf_repo,
                repo_type="model",
                commit_message="Include training_summary.json",
            )
            print(f"[ok] Standalone LoRA GGUF pushed: https://huggingface.co/{args.gguf_repo}", flush=True)

    total_min = (time.time() - start_time) / 60.0
    print(f"[DONE] MLX Mac Studio run completed in {total_min:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
