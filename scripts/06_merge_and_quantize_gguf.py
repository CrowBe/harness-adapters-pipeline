#!/usr/bin/env python3
"""
Step 06: Zero-GPU streaming BF16 LoRA merge & GGUF quantization pipeline.

Merges a PEFT LoRA adapter (`adapter_model.safetensors` + `adapter_config.json`)
into a sharded BF16 Hugging Face base checkpoint one shard at a time on CPU
(peak RAM < 10 GiB), then converts & quantizes directly to GGUF (`q8_0`, `q6_k`, etc.)
via mainline `llama.cpp`.

Important workstation note:
  Default `--work-dir` is `outputs/gguf_merge` (gitignored, on `/home`), NOT `/tmp`,
  because `/tmp` on Linux workstations is often a small `tmpfs`.

Examples:
    # Self-test (zero downloads, CPU-only synthetic 2-shard merge + negative test):
    uv run --index https://download.pytorch.org/whl/cpu --default-index https://pypi.org/simple \
        --with torch --with safetensors --with numpy python scripts/06_merge_and_quantize_gguf.py --synthetic-self-test

    # Merge & export Q8_0 GGUF (single streaming pass, no intermediate BF16 GGUF):
    python scripts/06_merge_and_quantize_gguf.py \
        --base-model meta-models/Muse-Glimmer-1.5-30B \
        --lora-repo CrowBe/Muse-Glimmer-1.5-30B-pi-v2-lora \
        --quant q8_0 \
        --push-to-hub CrowBe/Muse-Glimmer-1.5-30B-pi-v2-GGUF
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORK_DIR = REPO_ROOT / "outputs" / "gguf_merge"
DEFAULT_BASE_MODEL = "meta-models/Muse-Glimmer-1.5-30B"
LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp.git"
DIRECT_OUTTYPES = frozenset({"q8_0", "bf16", "f16"})

_PEFT_KEY_RE = re.compile(r"^base_model\.model\.(.+)\.lora_([AB])(?:\.([^.]+))?\.weight$")

# Reverse-renamings for Hugging Face load-time weight renamings where PEFT
# LoRA adapters store the post-load module name rather than the checkpoint key.
# MiniCPM5MoeForCausalLM (transformers >= 5.25.0) applies:
#   WeightRenaming("self_attn.q_proj", "self_attn.q_gate_proj")
_MINICPM5_REVERSE_RENAMES: tuple[tuple[str, str], ...] = (
    (".self_attn.q_gate_proj.weight", ".self_attn.q_proj.weight"),
)


def resolve_lora_to_base_keys(
    pairs_keys: Iterable[str],
    weight_map: dict[str, str],
    model_type: str | None = None,
) -> tuple[dict[str, str], list[tuple[str, str]], list[str]]:
    """
    Map each PEFT-derived base key (`<module_path>.weight`) to its actual key in `weight_map`.

    Returns `(key_map, remapped, missing)`:
      - `key_map`: `{lora_base_key: resolved_base_key}` for all resolved keys.
      - `remapped`: sorted `(lora_base_key, resolved_base_key)` pairs where reverse-renaming occurred.
      - `missing`: sorted list of unresolved/orphaned LoRA base keys.

    Raises `ValueError` if two distinct LoRA keys resolve to the same base weight key.
    """
    key_map: dict[str, str] = {}
    resolved_to_src: dict[str, str] = {}
    remapped: list[tuple[str, str]] = []
    missing: list[str] = []

    for base_key in sorted(set(pairs_keys)):
        resolved: str | None = None
        was_remapped = False

        if base_key in weight_map:
            resolved = base_key
        elif model_type == "minicpm5_moe":
            for src_suffix, dst_suffix in _MINICPM5_REVERSE_RENAMES:
                if src_suffix in base_key:
                    candidate = base_key.replace(src_suffix, dst_suffix)
                    if candidate in weight_map:
                        resolved = candidate
                        was_remapped = True
                        break

        if resolved is None:
            missing.append(base_key)
            continue

        prev_src = resolved_to_src.get(resolved)
        if prev_src is not None and prev_src != base_key:
            raise ValueError(
                f"LoRA key collision: both {prev_src!r} and {base_key!r} resolve to "
                f"base weight key {resolved!r}"
            )
        resolved_to_src[resolved] = base_key
        key_map[base_key] = resolved
        if was_remapped:
            remapped.append((base_key, resolved))

    return key_map, remapped, missing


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


def _parse_quant_list(raw_quants: list[str] | None) -> list[str]:
    if not raw_quants:
        return ["q8_0"]
    out: list[str] = []
    for item in raw_quants:
        for part in item.split(","):
            q = part.strip().lower()
            if q and q not in out:
                out.append(q)
    return out or ["q8_0"]


def _lookup_pattern_value(pattern_map: dict[str, Any], module_path: str, default: float) -> float:
    if not pattern_map:
        return default
    if module_path in pattern_map:
        return float(pattern_map[module_path])
    for pattern, val in pattern_map.items():
        if re.fullmatch(pattern, module_path) or re.match(rf".*\.{pattern}$", module_path):
            return float(val)
    return default


def _copy_non_weight_files(base_dir: Path, lora_dir: Path, merged_dir: Path) -> None:
    merged_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(base_dir.iterdir()):
        if not src.is_file():
            continue
        name = src.name
        if name.endswith((".safetensors", ".bin", ".pt", ".pth", ".gguf")):
            continue
        if (
            name.endswith((".json", ".jinja", ".model", ".txt"))
            or name.startswith("tokenizer")
        ):
            shutil.copy2(src, merged_dir / name)

    # Prefer pinned chat_template.jinja from adapter directory if present
    lora_tpl = lora_dir / "chat_template.jinja"
    if lora_tpl.is_file():
        shutil.copy2(lora_tpl, merged_dir / "chat_template.jinja")


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(src.resolve(), dst)
        except OSError:
            shutil.copy2(src, dst)


def merge_peft_lora_streaming(
    base_dir: Path,
    lora_dir: Path,
    merged_dir: Path,
    lora_scale: float = 1.0,
) -> dict[str, Any]:
    """
    Stream-merge a PEFT LoRA adapter into a (sharded or single-file) safetensors base checkpoint.

    Loads only one base shard into CPU RAM at a time and hardlinks untouched shards directly.
    Raises ValueError if any LoRA key is unpaired or missing from the base weight map.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    adapter_cfg_path = lora_dir / "adapter_config.json"
    adapter_weights_path = lora_dir / "adapter_model.safetensors"
    if not adapter_cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {lora_dir}")
    if not adapter_weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {lora_dir}")

    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    default_r = float(adapter_cfg["r"])
    default_alpha = float(adapter_cfg["lora_alpha"])
    use_rslora = bool(adapter_cfg.get("use_rslora", False))
    fan_in_fan_out = bool(adapter_cfg.get("fan_in_fan_out", False))
    rank_pattern = adapter_cfg.get("rank_pattern") or {}
    alpha_pattern = adapter_cfg.get("alpha_pattern") or {}

    print(f"[merge] Loading LoRA weights on CPU from {adapter_weights_path} ...", flush=True)
    lora_state = load_file(str(adapter_weights_path), device="cpu")

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    module_paths: dict[str, str] = {}
    adapter_names: set[str] = set()
    unrecognized: list[str] = []

    for key, tensor in lora_state.items():
        match = _PEFT_KEY_RE.match(key)
        if not match:
            unrecognized.append(key)
            continue
        module_path, ab, adapter_name = match.groups()
        if adapter_name:
            adapter_names.add(adapter_name)
        base_key = f"{module_path}.weight"
        pairs.setdefault(base_key, {})[ab] = tensor
        module_paths[base_key] = module_path

    if unrecognized:
        raise ValueError(
            f"Unrecognized PEFT LoRA key(s) ({len(unrecognized)}), e.g.: {unrecognized[:5]}"
        )
    if len(adapter_names) > 1:
        raise ValueError(
            f"Multiple LoRA adapter names found in {adapter_weights_path}: {sorted(adapter_names)}"
        )

    incomplete = [
        k for k, parts in pairs.items() if "A" not in parts or "B" not in parts
    ]
    if incomplete:
        raise ValueError(
            f"Unpaired lora_A/lora_B tensor(s) ({len(incomplete)}), e.g.: {sorted(incomplete)[:5]}"
        )
    if not pairs:
        raise ValueError(f"No LoRA pairs found in {adapter_weights_path}")

    # Load base weight map (sharded index or single model.safetensors)
    index_path = base_dir / "model.safetensors.index.json"
    single_path = base_dir / "model.safetensors"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = dict(index_data["weight_map"])
    elif single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as sf:
            weight_map = dict.fromkeys(sf.keys(), "model.safetensors")
    else:
        raise FileNotFoundError(
            f"Expected model.safetensors.index.json or model.safetensors in {base_dir}"
        )

    model_type: str | None = None
    cfg_path = base_dir / "config.json"
    if cfg_path.is_file():
        base_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw_model_type = base_cfg.get("model_type")
        if isinstance(raw_model_type, str) and raw_model_type:
            model_type = raw_model_type

    key_map, remapped_keys, missing_in_base = resolve_lora_to_base_keys(
        pairs.keys(), weight_map, model_type=model_type
    )
    if missing_in_base:
        raise ValueError(
            f"Orphaned LoRA target key(s) not present in base weight map "
            f"({len(missing_in_base)}), e.g.: {missing_in_base[:5]}"
        )

    if remapped_keys:
        print(
            f"[merge] Remapped {len(remapped_keys)} LoRA key(s) for model_type={model_type!r}, "
            f"e.g.: {remapped_keys[0][0]} -> {remapped_keys[0][1]}",
            flush=True,
        )

    # Preserve original PEFT module paths so rank_pattern/alpha_pattern still match.
    pairs = {resolved_key: pairs[orig_key] for orig_key, resolved_key in key_map.items()}
    module_paths = {
        resolved_key: module_paths[orig_key] for orig_key, resolved_key in key_map.items()
    }

    # Group targets by shard filename
    shard_to_keys: dict[str, list[str]] = {}
    for shard_name in sorted(set(weight_map.values())):
        shard_to_keys[shard_name] = []
    for base_key in sorted(pairs):
        shard_to_keys[weight_map[base_key]].append(base_key)

    _copy_non_weight_files(base_dir, lora_dir, merged_dir)

    merged_tensor_count = 0
    shards_rewritten = 0
    shards_linked = 0
    default_scaling = lora_scale * (
        default_alpha / math.sqrt(default_r) if use_rslora else default_alpha / default_r
    )
    effective_scalings: dict[str, float] = {}

    for shard_name, keys in shard_to_keys.items():
        src_shard = base_dir / shard_name
        dst_shard = merged_dir / shard_name
        if not src_shard.is_file():
            raise FileNotFoundError(f"Base shard missing: {src_shard}")

        if not keys:
            _link_or_copy(src_shard, dst_shard)
            shards_linked += 1
            print(f"[merge] Linked untouched shard: {shard_name}", flush=True)
            continue

        print(
            f"[merge] Rewriting shard {shard_name} ({len(keys)} LoRA target tensor(s)) ...",
            flush=True,
        )
        with safe_open(str(src_shard), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
        tensors = load_file(str(src_shard), device="cpu")

        for base_key in keys:
            base_w = tensors[base_key]
            lora_a = pairs[base_key]["A"].float()
            lora_b = pairs[base_key]["B"].float()
            mod_path = module_paths[base_key]
            r = _lookup_pattern_value(rank_pattern, mod_path, default_r)
            alpha = _lookup_pattern_value(alpha_pattern, mod_path, default_alpha)
            scaling = lora_scale * (alpha / math.sqrt(r) if use_rslora else alpha / r)
            effective_scalings[base_key] = scaling

            delta = (lora_b @ lora_a) * scaling
            if fan_in_fan_out:
                delta = delta.T
            if delta.shape != base_w.shape:
                raise ValueError(
                    f"Shape mismatch merging {base_key}: delta {tuple(delta.shape)} "
                    f"vs base {tuple(base_w.shape)}"
                )
            tensors[base_key] = (base_w.float() + delta).to(base_w.dtype)
            merged_tensor_count += 1

        if dst_shard.exists() or dst_shard.is_symlink():
            dst_shard.unlink()
        save_file(tensors, str(dst_shard), metadata=meta if meta else None)
        del tensors
        gc.collect()
        shards_rewritten += 1

    del lora_state, pairs
    gc.collect()

    unique_scales = sorted({round(s, 10) for s in effective_scalings.values()})
    summary = {
        "merged_tensor_count": merged_tensor_count,
        "total_base_tensors": len(weight_map),
        "shards_rewritten": shards_rewritten,
        "shards_linked": shards_linked,
        "remapped_key_count": len(remapped_keys),
        "sample_remapped_keys": [
            {"lora_key": src, "base_key": dst} for src, dst in remapped_keys[:5]
        ],
        "lora_r": default_r,
        "lora_alpha": default_alpha,
        "use_rslora": use_rslora,
        "fan_in_fan_out": fan_in_fan_out,
        "lora_scale": lora_scale,
        "effective_scaling": default_scaling if len(unique_scales) <= 1 else unique_scales,
        "adapter_names": sorted(adapter_names) if adapter_names else ["default"],
    }
    print(
        f"[ok] Streaming merge done: {merged_tensor_count}/{len(weight_map)} tensors merged | "
        f"shards_rewritten={shards_rewritten} | shards_linked={shards_linked} | "
        f"scale={lora_scale} | effective_scaling={summary['effective_scaling']}",
        flush=True,
    )
    return summary


def _ensure_llama_cpp(work_dir: Path) -> Path:
    llama_dir = work_dir / "llama.cpp"
    if not llama_dir.exists():
        llama_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"[gguf] Cloning upstream llama.cpp (depth=1) -> {llama_dir} ...", flush=True)
        subprocess.check_call(
            ["git", "clone", "--depth", "1", LLAMA_CPP_URL, str(llama_dir)]
        )
    return llama_dir


def _build_llama_quantize(llama_dir: Path) -> Path:
    build_dir = llama_dir / "build"
    quant_bin = build_dir / "bin" / "llama-quantize"
    if quant_bin.exists():
        return quant_bin
    print("[gguf] Building llama-quantize with CMake (Release) ...", flush=True)
    subprocess.check_call(
        ["cmake", "-S", str(llama_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
    )
    subprocess.check_call(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--target",
            "llama-quantize",
            "-j",
        ]
    )
    if not quant_bin.is_file():
        raise FileNotFoundError(f"Expected llama-quantize binary at {quant_bin}")
    return quant_bin


def convert_and_quantize_gguf(
    merged_dir: Path,
    work_dir: Path,
    output_prefix: str,
    quants: list[str],
    llama_cpp_dir: Path | None = None,
) -> list[Path]:
    """
    Convert a merged HF safetensors directory to one or more GGUF files.

    Optimization: when all requested quants are in `{"q8_0", "bf16", "f16"}`,
    invokes `convert_hf_to_gguf.py` directly per quant (no intermediate 52 GiB BF16 GGUF
    and no CMake build required).
    """
    llama_dir = llama_cpp_dir.expanduser().resolve() if llama_cpp_dir is not None else _ensure_llama_cpp(work_dir)
    if not (llama_dir / "convert_hf_to_gguf.py").is_file():
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found in {llama_dir}")
    converter = llama_dir / "convert_hf_to_gguf.py"
    out_dir = work_dir / "gguf"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    gguf_py = str(llama_dir / "gguf-py")
    prev_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{gguf_py}:{prev_py}" if prev_py else gguf_py

    need_kquant = any(q not in DIRECT_OUTTYPES for q in quants)
    produced: list[Path] = []
    bf16_gguf: Path | None = None

    def _run_convert(outtype: str, outfile: Path) -> None:
        print(f"[gguf] Running convert_hf_to_gguf.py --outtype {outtype} -> {outfile.name} ...", flush=True)
        subprocess.check_call(
            [
                sys.executable,
                str(converter),
                str(merged_dir),
                "--outtype",
                outtype,
                "--outfile",
                str(outfile),
            ],
            env=env,
        )

    if need_kquant:
        bf16_gguf = out_dir / f"{output_prefix}-BF16.gguf"
        _run_convert("bf16", bf16_gguf)
        quant_bin = _build_llama_quantize(llama_dir)
        for q in quants:
            if q == "bf16":
                produced.append(bf16_gguf)
            elif q in ("q8_0", "f16"):
                out_path = out_dir / f"{output_prefix}-{q.upper()}.gguf"
                _run_convert(q, out_path)
                produced.append(out_path)
            else:
                out_path = out_dir / f"{output_prefix}-{q.upper()}.gguf"
                print(f"[gguf] Quantizing {bf16_gguf.name} -> {out_path.name} ({q.upper()}) ...", flush=True)
                subprocess.check_call([str(quant_bin), str(bf16_gguf), str(out_path), q.upper()])
                produced.append(out_path)
        if "bf16" not in quants and bf16_gguf.exists():
            print(f"[gguf] Removing intermediate {bf16_gguf.name} ...", flush=True)
            bf16_gguf.unlink()
    else:
        for q in quants:
            out_path = out_dir / f"{output_prefix}-{q.upper()}.gguf"
            _run_convert(q, out_path)
            produced.append(out_path)

    for p in produced:
        print(f"[ok] Produced GGUF: {p} ({p.stat().st_size / (1024**3):.2f} GiB)", flush=True)
    return produced


def _derive_output_prefix(base_model: str, lora_repo: str | None, lora_dir: Path | None) -> str:
    if lora_repo:
        name = lora_repo.split("/")[-1]
        return name.removesuffix("-lora")
    if lora_dir is not None:
        name = lora_dir.name
        return name.removesuffix("-lora")
    return base_model.split("/")[-1]


def _run_synthetic_self_test() -> int:
    """Zero-download CPU self-test for streaming shard merge, link reuse, and error guards."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    print("=== Synthetic Self-Test: scripts/06_merge_and_quantize_gguf.py ===", flush=True)
    torch.manual_seed(42)

    with tempfile.TemporaryDirectory(prefix="merge_selftest_") as tmp:
        root = Path(tmp)
        base_dir = root / "base"
        lora_dir = root / "lora"
        merged_dir = root / "merged"
        base_dir.mkdir()
        lora_dir.mkdir()

        # Shard 1: untouched tensors (simulates lm_head + vision tower)
        s1 = {
            "lm_head.weight": torch.randn(32, 16, dtype=torch.bfloat16),
            "model.vision_tower.proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        }
        save_file(s1, str(base_dir / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})

        # Shard 2: 2 LoRA target tensors + 1 untouched tensor
        q_w = torch.randn(16, 16, dtype=torch.bfloat16)
        down_w = torch.randn(16, 24, dtype=torch.bfloat16)
        norm_w = torch.randn(16, dtype=torch.bfloat16)
        s2 = {
            "model.language_model.layers.0.self_attn.q_proj.weight": q_w,
            "model.language_model.layers.0.mlp.down_proj.weight": down_w,
            "model.language_model.layers.0.input_layernorm.weight": norm_w,
        }
        save_file(
            s2,
            str(base_dir / "model-00002-of-00002.safetensors"),
            metadata={"format": "pt", "shard": "2"},
        )

        weight_map = {
            "lm_head.weight": "model-00001-of-00002.safetensors",
            "model.vision_tower.proj.weight": "model-00001-of-00002.safetensors",
            "model.language_model.layers.0.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
            "model.language_model.layers.0.mlp.down_proj.weight": "model-00002-of-00002.safetensors",
            "model.language_model.layers.0.input_layernorm.weight": "model-00002-of-00002.safetensors",
        }
        (base_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
            encoding="utf-8",
        )
        (base_dir / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}), encoding="utf-8")
        (base_dir / "chat_template.jinja").write_text("BASE_TPL", encoding="utf-8")

        r = 4
        alpha = 8
        scale = 0.75
        q_a = torch.randn(r, 16, dtype=torch.float32)
        q_b = torch.randn(16, r, dtype=torch.float32)
        d_a = torch.randn(r, 24, dtype=torch.float32)
        d_b = torch.randn(16, r, dtype=torch.float32)

        lora_tensors = {
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": q_a,
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": q_b,
            "base_model.model.model.language_model.layers.0.mlp.down_proj.lora_A.default.weight": d_a,
            "base_model.model.model.language_model.layers.0.mlp.down_proj.lora_B.default.weight": d_b,
        }
        save_file(lora_tensors, str(lora_dir / "adapter_model.safetensors"))
        (lora_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": r,
                    "lora_alpha": alpha,
                    "use_rslora": False,
                    "fan_in_fan_out": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (lora_dir / "chat_template.jinja").write_text("PINNED_LORA_TPL", encoding="utf-8")

        summary = merge_peft_lora_streaming(base_dir, lora_dir, merged_dir, lora_scale=scale)
        assert summary["merged_tensor_count"] == 2, f"Expected 2 merged tensors, got {summary}"
        assert summary["shards_linked"] == 1, f"Expected 1 linked shard, got {summary}"
        assert summary["shards_rewritten"] == 1, f"Expected 1 rewritten shard, got {summary}"
        assert summary["remapped_key_count"] == 0, f"Unexpected remaps: {summary}"
        assert summary["sample_remapped_keys"] == [], f"Unexpected sample remaps: {summary}"
        assert (merged_dir / "chat_template.jinja").read_text(encoding="utf-8") == "PINNED_LORA_TPL"

        # Verify untouched shard 1 bit-for-bit
        m1 = load_file(str(merged_dir / "model-00001-of-00002.safetensors"), device="cpu")
        for k, v in s1.items():
            assert torch.equal(m1[k], v), f"Untouched shard tensor {k} changed!"

        # Verify shard 2 merged tensors & metadata preservation bit-for-bit
        with safe_open(str(merged_dir / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as sf:
            meta2 = sf.metadata() or {}
        assert meta2.get("shard") == "2", f"Lost shard metadata: {meta2}"

        m2 = load_file(str(merged_dir / "model-00002-of-00002.safetensors"), device="cpu")
        eff = scale * (alpha / r)
        ref_q = (q_w.float() + eff * (q_b.float() @ q_a.float())).to(torch.bfloat16)
        ref_d = (down_w.float() + eff * (d_b.float() @ d_a.float())).to(torch.bfloat16)
        assert torch.equal(m2["model.language_model.layers.0.self_attn.q_proj.weight"], ref_q)
        assert torch.equal(m2["model.language_model.layers.0.mlp.down_proj.weight"], ref_d)
        assert torch.equal(m2["model.language_model.layers.0.input_layernorm.weight"], norm_w)

        # Negative test: orphaned LoRA key must raise ValueError
        bad_lora_dir = root / "bad_lora"
        bad_lora_dir.mkdir()
        bad_tensors = dict(lora_tensors)
        bad_tensors["base_model.model.model.language_model.layers.99.self_attn.q_proj.lora_A.weight"] = q_a.clone()
        bad_tensors["base_model.model.model.language_model.layers.99.self_attn.q_proj.lora_B.weight"] = q_b.clone()
        save_file(bad_tensors, str(bad_lora_dir / "adapter_model.safetensors"))
        shutil.copy2(lora_dir / "adapter_config.json", bad_lora_dir / "adapter_config.json")
        try:
            merge_peft_lora_streaming(base_dir, bad_lora_dir, root / "merged_bad", lora_scale=1.0)
        except ValueError as exc:
            print(f"[ok] Negative test rejected orphaned LoRA key as expected: {exc}", flush=True)
        else:
            raise AssertionError("Expected ValueError for orphaned LoRA key!")

    print("[PASS] Synthetic streaming merge self-test passed (bit-for-bit + metadata + negative test).", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-GPU streaming BF16 PEFT LoRA merge and GGUF quantization pipeline."
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"Base HF model repo ID (default: {DEFAULT_BASE_MODEL}).",
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        help="Optional local base model directory (skips HF download of --base-model).",
    )
    parser.add_argument(
        "--lora-repo",
        default=None,
        help="HF repo ID containing PEFT adapter_config.json & adapter_model.safetensors.",
    )
    parser.add_argument(
        "--lora-dir",
        default=None,
        help="Optional local PEFT LoRA adapter directory (skips HF download of --lora-repo).",
    )
    parser.add_argument(
        "--lora-scale",
        type=float,
        default=1.0,
        help="Extra multiplier applied to LoRA delta during merge (default: 1.0).",
    )
    parser.add_argument(
        "--quant",
        action="append",
        default=None,
        help="Target GGUF quant(s), repeatable or comma-separated (default: q8_0; e.g. q8_0, q6_k, bf16).",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Output GGUF filename prefix (default: derived from --lora-repo or --base-model).",
    )
    parser.add_argument(
        "--work-dir",
        default=str(DEFAULT_WORK_DIR),
        help=f"Working directory for downloads/merged shards/GGUFs (default: {DEFAULT_WORK_DIR}; avoid small /tmp tmpfs).",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        default=None,
        help="Optional existing llama.cpp checkout directory (reused instead of cloning into work-dir).",
    )
    parser.add_argument(
        "--keep-merged-hf",
        action="store_true",
        help="Retain the merged BF16 Hugging Face shard directory after GGUF conversion (default: delete to free ~56 GiB).",
    )
    parser.add_argument(
        "--skip-gguf",
        action="store_true",
        help="Stop after writing merged BF16 Hugging Face safetensors directory.",
    )
    parser.add_argument(
        "--push-to-hub",
        default=None,
        help="Optional HF model repo ID to upload produced GGUF(s), chat_template.jinja, and merge_summary.json.",
    )
    parser.add_argument(
        "--private-repos",
        action="store_true",
        help="When --push-to-hub is set, create target repo as private.",
    )
    parser.add_argument(
        "--synthetic-self-test",
        action="store_true",
        help="Run zero-download CPU synthetic 2-shard merge + negative guard test and exit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.synthetic_self_test:
        return _run_synthetic_self_test()

    if not args.lora_repo and not args.lora_dir:
        print("[FAIL] Provide either --lora-repo or --lora-dir (or --synthetic-self-test).", file=sys.stderr)
        return 1

    start_time = time.time()
    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    quants = _parse_quant_list(args.quant)
    hf_token = _resolve_hf_token()

    # Resolve base model directory
    if args.base_dir:
        base_dir = Path(args.base_dir).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download

        print(f"[download] Downloading base model {args.base_model} ...", flush=True)
        base_dir = Path(
            snapshot_download(
                repo_id=args.base_model,
                repo_type="model",
                token=hf_token,
                ignore_patterns=["*.gguf", "*.bin", "*.pth"],
            )
        )

    # Resolve LoRA directory
    if args.lora_dir:
        lora_dir = Path(args.lora_dir).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download

        print(f"[download] Downloading LoRA adapter {args.lora_repo} ...", flush=True)
        lora_dir = Path(
            snapshot_download(
                repo_id=args.lora_repo,
                repo_type="model",
                token=hf_token,
            )
        )

    output_prefix = args.output_prefix or _derive_output_prefix(
        args.base_model, args.lora_repo, Path(args.lora_dir) if args.lora_dir else None
    )
    merged_dir = work_dir / f"{output_prefix}-merged-bf16"

    merge_summary = merge_peft_lora_streaming(
        base_dir=base_dir,
        lora_dir=lora_dir,
        merged_dir=merged_dir,
        lora_scale=args.lora_scale,
    )
    merge_summary.update(
        {
            "base_model": args.base_model,
            "lora_repo": args.lora_repo,
            "lora_dir": str(lora_dir),
            "output_prefix": output_prefix,
            "quants": [] if args.skip_gguf else quants,
        }
    )

    summary_path = work_dir / f"{output_prefix}-merge_summary.json"
    summary_path.write_text(json.dumps(merge_summary, indent=2) + "\n", encoding="utf-8")

    produced_ggufs: list[Path] = []
    if not args.skip_gguf:
        produced_ggufs = convert_and_quantize_gguf(
            merged_dir=merged_dir,
            work_dir=work_dir,
            output_prefix=output_prefix,
            quants=quants,
            llama_cpp_dir=Path(args.llama_cpp_dir) if args.llama_cpp_dir else None,
        )
        merge_summary["produced_ggufs"] = [
            {"name": p.name, "size_gib": round(p.stat().st_size / (1024**3), 3)}
            for p in produced_ggufs
        ]
        summary_path.write_text(json.dumps(merge_summary, indent=2) + "\n", encoding="utf-8")

        if not args.keep_merged_hf and merged_dir.exists():
            print(f"[cleanup] Removing temporary merged HF dir: {merged_dir}", flush=True)
            shutil.rmtree(merged_dir)

    if args.push_to_hub and produced_ggufs:
        from huggingface_hub import HfApi

        if not hf_token:
            print("[FAIL] HF_TOKEN is required for --push-to-hub.", file=sys.stderr)
            return 1
        api = HfApi(token=hf_token)
        who = api.whoami()
        print(f"[hf] Authenticated as {who.get('name')} | ensuring {args.push_to_hub} exists ...", flush=True)
        api.create_repo(
            repo_id=args.push_to_hub,
            repo_type="model",
            private=args.private_repos,
            exist_ok=True,
        )
        for gguf_path in produced_ggufs:
            print(f"[push] Uploading {gguf_path.name} -> {args.push_to_hub} ...", flush=True)
            api.upload_file(
                path_or_fileobj=str(gguf_path),
                path_in_repo=gguf_path.name,
                repo_id=args.push_to_hub,
                repo_type="model",
                commit_message=f"Upload merged {gguf_path.name} (scale={args.lora_scale})",
            )
        tpl_candidate = lora_dir / "chat_template.jinja"
        if not tpl_candidate.is_file():
            tpl_candidate = base_dir / "chat_template.jinja"
        if tpl_candidate.is_file():
            api.upload_file(
                path_or_fileobj=str(tpl_candidate),
                path_in_repo="chat_template.jinja",
                repo_id=args.push_to_hub,
                repo_type="model",
                commit_message="Include pinned chat_template.jinja",
            )
        api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo="merge_summary.json",
            repo_id=args.push_to_hub,
            repo_type="model",
            commit_message="Include merge_summary.json",
        )
        print(f"[ok] Uploaded merged GGUF artifacts -> https://huggingface.co/{args.push_to_hub}", flush=True)

    elapsed_min = (time.time() - start_time) / 60.0
    print(f"[DONE] Merge pipeline completed in {elapsed_min:.1f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
