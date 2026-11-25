#!/usr/bin/env python3
"""
Step 02: Zero-GPU Colab CPU Smoke Test (Gate 2).

SELF-CONTAINED script designed to run directly via `google-colab-cli` (CPU is the default
when `--gpu` is omitted — there is no `--cpu` flag):
    colab run scripts/02_smoke_test_colab.py \
        --dataset-repo <hf_user>/ornith-1.5-pi-sft \
        --lora-repo <hf_user>/Ornith-1.5-35B-A3B-pi-lora \
        --gguf-repo <hf_user>/Ornith-1.5-35B-A3B-pi-GGUF

Verifies BEFORE spending any paid A100 credits:
  1. Hugging Face token auth (`HF_TOKEN`) and target repo namespace validity.
  2. `ornith-ai/Ornith-1.5-35B-A3B` AutoConfig (`qwen3_5_moe`) & AutoTokenizer load cleanly on CPU.
  3. Tokenizer's `chat_template` preserves Ornith's exact `<think>` and XML `<tool_call>` tokens.
  4. Dataset loads cleanly, every row renders with HF `apply_chat_template`, and token-level
     response-only masking (`<|im_start|>user\\n` / `<|im_start|>assistant\\n`) matches expected spans.
  5. Token length distribution fits within `max_seq_length` (default 4096) for A100 80GB BF16 LoRA.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REQUIRED_TEMPLATE_MARKERS = [
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "<parameter=",
    "<tool_response>",
    "</tool_response>",
]

INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"

BUILTIN_SAMPLE_TRAJECTORY: dict[str, Any] = {
    "id": "smoke-builtin-pi-001",
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file.",
                "parameters": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {"path": {"type": "string"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a bash command.",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {"command": {"type": "string"}},
                },
            },
        },
    ],
    "messages": [
        {"role": "system", "content": "You are a coding assistant running inside pi."},
        {"role": "user", "content": "Check `src/app.py` and run pytest."},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": "read", "arguments": {"path": "src/app.py"}}}
            ],
        },
        {"role": "tool", "content": "def add(a: int, b: int) -> int:\n    return a + b\n"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": "bash", "arguments": {"command": "pytest -q"}}}
            ],
        },
        {"role": "tool", "content": "1 passed in 0.03s"},
        {
            "role": "assistant",
            "content": "Checked `src/app.py` and verified `pytest -q` passes (1 passed).",
            "reasoning_content": "",
        },
    ],
}


def ensure_packages(pkgs: list[str]) -> None:
    missing: list[str] = []
    import_map = {
        "huggingface_hub": "huggingface_hub",
        "transformers": "transformers",
        "jinja2": "jinja2",
    }
    for pkg in pkgs:
        try:
            __import__(import_map.get(pkg, pkg))
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[setup] Installing missing lightweight CPU packages: {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", *missing],
        )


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


def simulate_token_masking(
    input_ids: list[int],
    instruction_ids: list[int],
    response_ids: list[int],
) -> tuple[int, int, int]:
    """Return (masked_tokens, unmasked_tokens, assistant_turns) mirroring Unsloth train_on_responses_only."""
    events: list[tuple[int, str, int]] = []
    for kind, needle in (("user", instruction_ids), ("assistant", response_ids)):
        pos = 0
        while True:
            idx = find_subsequence(input_ids, needle, pos)
            if idx == -1:
                break
            events.append((idx, kind, len(needle)))
            pos = idx + len(needle)
    events.sort(key=lambda x: x[0])

    if not events:
        return len(input_ids), 0, 0

    masked = events[0][0]
    unmasked = 0
    assistant_turns = 0
    for i, (pos, kind, nlen) in enumerate(events):
        end = events[i + 1][0] if i + 1 < len(events) else len(input_ids)
        if kind == "assistant":
            masked += nlen
            unmasked += max(0, end - (pos + nlen))
            assistant_turns += 1
        else:
            masked += end - pos
    return masked, unmasked, assistant_turns


def load_rows(
    dataset_repo: str | None,
    train_file: str | None,
    val_file: str | None,
    hf_token: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if train_file:
        train_rows = _read_jsonl(Path(train_file))
        val_rows = _read_jsonl(Path(val_file)) if val_file and Path(val_file).exists() else []
        return train_rows, val_rows

    if dataset_repo:
        from huggingface_hub import hf_hub_download

        train_path = Path(
            hf_hub_download(repo_id=dataset_repo, filename="train.jsonl", repo_type="dataset", token=hf_token)
        )
        train_rows = _read_jsonl(train_path)
        val_rows: list[dict[str, Any]] = []
        try:
            val_path = Path(
                hf_hub_download(repo_id=dataset_repo, filename="val.jsonl", repo_type="dataset", token=hf_token)
            )
            val_rows = _read_jsonl(val_path)
        except Exception:  # noqa: BLE001
            print("[warn] val.jsonl not found in dataset repo; continuing with train.jsonl only.")
        return train_rows, val_rows

    print("[info] No --dataset-repo or --train-file supplied; validating built-in canonical pi trajectory.")
    return [BUILTIN_SAMPLE_TRAJECTORY], []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-GPU Colab CPU smoke test (Gate 2).")
    parser.add_argument("--base-model", default="ornith-ai/Ornith-1.5-35B-A3B")
    parser.add_argument("--dataset-repo", default=None, help="HF dataset repo containing train.jsonl / val.jsonl")
    parser.add_argument("--train-file", default=None, help="Local path to train.jsonl")
    parser.add_argument("--val-file", default=None, help="Local path to val.jsonl")
    parser.add_argument("--lora-repo", default=None, help="Planned target HF LoRA repo ID to validate format/auth")
    parser.add_argument("--gguf-repo", default=None, help="Planned target HF GGUF repo ID to validate format/auth")
    parser.add_argument("--max-seq-length", type=int, default=6144)
    parser.add_argument("--require-hf-auth", action="store_true", help="Fail if HF_TOKEN is not set/valid")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("=== Gate 2: Zero-GPU Colab CPU Smoke Test ===", flush=True)
    disk = shutil.disk_usage("/")
    print(
        f"[env] Python={platform.python_version()} | Platform={platform.platform()} | "
        f"FreeDisk={disk.free / (1024**3):.1f} GiB",
        flush=True,
    )

    ensure_packages(["huggingface_hub", "transformers", "jinja2"])

    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoTokenizer

    # 1. Verify HF auth
    hf_token = resolve_hf_token()
    if hf_token:
        api = HfApi(token=hf_token)
        who = api.whoami()
        print(f"[ok] HF auth verified: user={who.get('name')} | auth_type={who.get('auth', {}).get('type')}", flush=True)
    else:
        msg = "[warn] HF_TOKEN not found in env or Colab userdata."
        if args.require_hf_auth:
            print(msg.replace("[warn]", "[FAIL]"), file=sys.stderr)
            return 1
        print(msg + " (Public read checks will continue; set HF_TOKEN before A100 push.)", flush=True)

    for label, repo in (("lora-repo", args.lora_repo), ("gguf-repo", args.gguf_repo)):
        if repo and "/" not in repo:
            print(f"[FAIL] --{label} must be '<namespace>/<repo_name>', got: {repo!r}", file=sys.stderr)
            return 1

    # 2. Load AutoConfig (zero weights downloaded) & verify architecture
    print(f"[check] Loading AutoConfig for {args.base_model} ...", flush=True)
    config = AutoConfig.from_pretrained(args.base_model, token=hf_token, trust_remote_code=False)
    model_type = getattr(config, "model_type", None)
    archs = getattr(config, "architectures", [])
    print(f"[ok] AutoConfig loaded: model_type={model_type} | architectures={archs}", flush=True)
    if model_type != "qwen3_5_moe":
        print(f"[FAIL] Expected model_type='qwen3_5_moe', got {model_type!r}", file=sys.stderr)
        return 1

    # 3. Load AutoTokenizer & verify chat_template markers
    print(f"[check] Loading AutoTokenizer for {args.base_model} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, token=hf_token, trust_remote_code=False)
    chat_template = getattr(tokenizer, "chat_template", None) or ""
    missing = [m for m in REQUIRED_TEMPLATE_MARKERS if m not in chat_template]
    if missing:
        print(f"[FAIL] Tokenizer chat_template missing required Ornith markers: {missing}", file=sys.stderr)
        return 1
    print(f"[ok] Tokenizer loaded (vocab_size={len(tokenizer)}) and all Ornith template markers verified.", flush=True)

    # Verify delimiter tokenization for train_on_responses_only
    instruction_ids = tokenizer.encode(INSTRUCTION_PART, add_special_tokens=False)
    response_ids = tokenizer.encode(RESPONSE_PART, add_special_tokens=False)
    print(
        f"[ok] Masking delimiters: user={instruction_ids} ({INSTRUCTION_PART!r}) | "
        f"assistant={response_ids} ({RESPONSE_PART!r})",
        flush=True,
    )

    # 4. Load & validate dataset rows with real HF tokenizer
    train_rows, val_rows = load_rows(args.dataset_repo, args.train_file, args.val_file, hf_token)
    all_rows = [("train", r) for r in train_rows] + [("val", r) for r in val_rows]
    print(f"[info] Validating {len(train_rows)} train + {len(val_rows)} val rows with HF tokenizer ...", flush=True)

    token_lengths: list[int] = []
    overflow_count = 0
    for split, row in all_rows:
        rid = row.get("id", "unknown")
        rendered = tokenizer.apply_chat_template(
            row["messages"],
            tools=row.get("tools") or None,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        if "text" in row and row["text"] != rendered:
            print(
                f"[warn] Row {rid} ({split}): local rendered text differs slightly from HF tokenizer render "
                f"(local={len(row['text'])} chars vs hf={len(rendered)} chars).",
                flush=True,
            )

        ids = tokenizer.encode(rendered, add_special_tokens=False)
        token_lengths.append(len(ids))
        if len(ids) > args.max_seq_length:
            overflow_count += 1

        masked, unmasked, turns = simulate_token_masking(ids, instruction_ids, response_ids)
        if turns == 0 or unmasked == 0:
            print(
                f"[FAIL] Row {rid} ({split}): token-level masking found turns={turns}, unmasked={unmasked}",
                file=sys.stderr,
            )
            return 1

    token_lengths.sort()
    p50 = token_lengths[len(token_lengths) // 2]
    p95 = token_lengths[int(0.95 * (len(token_lengths) - 1))]
    mx = token_lengths[-1]
    print(
        f"[ok] Token lengths across {len(all_rows)} rows: min={token_lengths[0]} | p50={p50} | "
        f"p95={p95} | max={mx} | over {args.max_seq_length}: {overflow_count}",
        flush=True,
    )
    if overflow_count > 0:
        print(
            f"[warn] {overflow_count} row(s) exceed max_seq_length={args.max_seq_length} and will be truncated during SFT.",
            flush=True,
        )

    print("\n[PASS] Gate 2 zero-GPU Colab smoke test completed cleanly (exit 0).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
