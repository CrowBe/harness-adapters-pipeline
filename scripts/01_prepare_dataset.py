#!/usr/bin/env python3
"""
Step 01: Harness-pluggable dataset preparation & Gate 1 local validator.

Converts raw harness session logs (e.g. `pi` v3 JSONL) and/or seed trajectories into
validated multi-turn JSONL matching `ornith-ai/Ornith-1.5-35B-A3B`'s `chat_template.jinja`,
verifies zero malformed tool calls, verifies response-only loss masking on every row,
and writes deterministic train/val splits.

Example:
    uv run python scripts/01_prepare_dataset.py --harness pi --include-seed
    uv run python scripts/01_prepare_dataset.py --harness pi --include-seed --push-to-hub user/ornith-1.5-pi-sft
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness_tuning.chat_template import (  # noqa: E402
    build_jinja_template,
    load_template_source,
    render_and_validate_trajectory,
    verify_template_markers,
)
from harness_tuning.config import (  # noqa: E402
    load_base_config,
    load_harness_config,
    resolve_repo_path,
)
from harness_tuning.hf_sources import (  # noqa: E402
    fetch_configured_hf_sources,
    fetch_hf_dataset_jsonl_files,
)
from harness_tuning.masking import verify_response_only_masking  # noqa: E402
from harness_tuning.parsers import get_parser, list_parsers  # noqa: E402


def discover_input_files(
    harness_cfg: dict[str, Any],
    explicit_inputs: list[str],
    from_harness_hub: bool,
    hf_datasets: list[str],
    max_hf_files: int | None,
    include_seed: bool,
    seed_only: bool,
    max_hf_file_kb: int | None = None,
    hf_sample_seed: int | None = None,
) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        resolved = p.expanduser().resolve()
        if resolved.is_file() and resolved not in seen:
            seen.add(resolved)
            paths.append(resolved)

    hf_cache_dir = resolve_repo_path(
        harness_cfg["dataset"].get("hf_sources", {}).get("cache_dir", "data/raw/hf_cache")
    )
    max_file_bytes = (max_hf_file_kb * 1024) if max_hf_file_kb is not None and max_hf_file_kb > 0 else None

    if from_harness_hub:
        for p in fetch_configured_hf_sources(harness_cfg, cache_dir=hf_cache_dir, max_files=max_hf_files):
            _add(p)

    for repo_id in hf_datasets:
        for p in fetch_hf_dataset_jsonl_files(
            repo_id,
            cache_dir=hf_cache_dir,
            max_files=max_hf_files,
            max_file_bytes=max_file_bytes,
            sample_seed=hf_sample_seed,
        ):
            _add(p)

    if explicit_inputs:
        for raw in explicit_inputs:
            expanded = Path(raw).expanduser()
            if expanded.is_dir():
                for child in sorted(expanded.rglob("*.jsonl")):
                    _add(child)
            elif any(ch in raw for ch in "*?[]"):
                for match in sorted(glob.glob(str(expanded), recursive=True)):
                    _add(Path(match))
            else:
                _add(expanded)
    elif not seed_only and not from_harness_hub and not hf_datasets:
        for pattern in harness_cfg["dataset"].get("raw_log_globs", []):
            p = Path(pattern).expanduser()
            if not p.is_absolute():
                p = REPO_ROOT / p
            for match in sorted(glob.glob(str(p), recursive=True)):
                _add(Path(match))

    if include_seed or seed_only:
        for seed_rel in harness_cfg["dataset"].get("seed_files", []):
            seed_path = resolve_repo_path(seed_rel)
            if seed_path.exists():
                _add(seed_path)
            else:
                print(f"[warn] Configured seed file not found: {seed_path}", file=sys.stderr)

    return paths


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def push_dataset_to_hub(output_dir: Path, repo_id: str, private: bool) -> None:
    from huggingface_hub import HfApi

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    who = api.whoami()
    print(f"[hf] Authenticated as: {who.get('name', 'unknown')}")
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for fname in ("train.jsonl", "val.jsonl", "validation_report.json"):
        fpath = output_dir / fname
        if fpath.exists():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=repo_id,
                repo_type="dataset",
            )
            print(f"[hf] Uploaded {fname} -> https://huggingface.co/datasets/{repo_id}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare and validate multi-turn SFT dataset for Ornith-1.5-35B-A3B."
    )
    parser.add_argument(
        "--harness",
        default="pi",
        help="Harness name (matches configs/harnesses/<name>.yaml) or explicit YAML path.",
    )
    parser.add_argument(
        "--base-config",
        default="configs/base_model.yaml",
        help="Path to base model YAML config.",
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        help="Explicit input JSONL file, directory, or glob (repeatable). Overrides raw_log_globs.",
    )
    parser.add_argument(
        "--from-harness-hub",
        action="store_true",
        help="Fetch curated pi trace files indexed by harness-hub/traj2envs-rl (sources.json).",
    )
    parser.add_argument(
        "--hf-dataset",
        action="append",
        default=[],
        help="Fetch JSONL traces directly from a Hugging Face dataset repo (repeatable, e.g. TeichAI/Ox-Alpha-Pi-Traces).",
    )
    parser.add_argument(
        "--max-hf-files",
        type=int,
        default=None,
        help="Optional cap on number of files fetched per HF source (e.g. 50 for quick iteration).",
    )
    parser.add_argument(
        "--max-hf-file-kb",
        type=int,
        default=None,
        help="Optional max file size in KiB when listing files from --hf-dataset repos.",
    )
    parser.add_argument(
        "--hf-sample-seed",
        type=int,
        default=None,
        help="Optional RNG seed for deterministic random sampling when --max-hf-files caps a --hf-dataset repo.",
    )
    parser.add_argument(
        "--include-seed",
        action="store_true",
        help="Include seed trajectories configured in harness YAML alongside raw logs.",
    )
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="Use only seed trajectories (useful for Gate 1 pipeline verification).",
    )
    parser.add_argument(
        "--strict-raw",
        action="store_true",
        help="Fail Gate 1 if even a single raw upstream trace has a malformed tool call (default: quarantine bad raw traces and assert 100%% validity on emitted train/val splits).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory (default: dataset.output_dir in harness config).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Override max estimated token filter (default: dataset.max_estimated_tokens).",
    )
    parser.add_argument(
        "--reasoning-mode",
        choices=["disabled", "concise", "preserve", "dual"],
        default=None,
        help=(
            "Override harness reasoning_policy.mode. "
            "`dual` emits thinking trajectories (using --think-base-mode) alongside paired "
            "non-thinking (`disabled`) variants grouped together so train/val never leaks."
        ),
    )
    parser.add_argument(
        "--think-base-mode",
        choices=["concise", "preserve"],
        default="concise",
        help="Reasoning mode for the thinking half when --reasoning-mode dual is used (default: concise).",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["off", "low", "medium", "high", "xhigh"],
        default=None,
        help="Optional reasoning effort header for thinking rows (Qwen4: off/low/high/xhigh; Muse Glimmer 1.5: low/medium/high/xhigh).",
    )
    parser.add_argument(
        "--max-think-chars",
        type=int,
        default=None,
        help="Override reasoning_policy.max_think_chars when using concise/dual reasoning modes.",
    )
    parser.add_argument(
        "--non-thinking-ratio",
        type=float,
        default=0.30,
        help="Fraction of trajectories that also emit a paired non-thinking row in --reasoning-mode dual (default: 0.30).",
    )
    parser.add_argument(
        "--allow-undeclared-tools",
        action="store_true",
        help="Allow tool calls referencing tools not listed in harness YAML (default: strict reject).",
    )
    parser.add_argument(
        "--sample-audit-count",
        type=int,
        default=2,
        help="Number of sample rows to print detailed masking audits for.",
    )
    parser.add_argument(
        "--push-to-hub",
        default=None,
        help="Optional HF dataset repo ID (e.g. username/ornith-1.5-pi-sft) to upload train/val JSONL.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="When --push-to-hub is set, create a public dataset repo (default: private).",
    )
    return parser.parse_args()


def _strip_reasoning_from_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of messages with assistant reasoning_content emptied for paired non-thinking rows."""
    out: list[dict[str, Any]] = []
    for m in messages:
        copied = dict(m)
        if copied.get("role") == "assistant":
            copied["reasoning_content"] = ""
        out.append(copied)
    return out


def main() -> int:
    args = parse_args()
    base_cfg = load_base_config(args.base_config)
    harness_cfg = load_harness_config(args.harness)

    harness_name = harness_cfg["harness"]["name"]
    parser_name = harness_cfg["harness"]["parser"]
    train_cfg = base_cfg.get("training", {})
    reasoning_mode = (
        args.reasoning_mode
        or train_cfg.get("default_reasoning_mode")
        or harness_cfg["reasoning_policy"]["mode"]
    )
    think_base_mode = (
        args.think_base_mode
        if args.reasoning_mode == "dual"
        else train_cfg.get("default_think_base_mode", args.think_base_mode)
    )
    reasoning_effort = (
        args.reasoning_effort
        or train_cfg.get("default_reasoning_effort")
        or ("off" if reasoning_mode == "disabled" else "high")
    )
    max_think_chars = (
        args.max_think_chars
        or train_cfg.get("default_max_think_chars")
        or int(harness_cfg["reasoning_policy"].get("max_think_chars", 400))
    )
    non_thinking_ratio = (
        args.non_thinking_ratio
        if args.reasoning_mode == "dual"
        else float(train_cfg.get("default_non_thinking_ratio", args.non_thinking_ratio))
    )

    # Apply effective parser reasoning policy (in `dual` mode, parse with think_base_mode first)
    effective_harness_cfg = dict(harness_cfg)
    effective_policy = dict(harness_cfg["reasoning_policy"])
    effective_policy["mode"] = think_base_mode if reasoning_mode == "dual" else reasoning_mode
    effective_policy["max_think_chars"] = int(max_think_chars)
    effective_harness_cfg["reasoning_policy"] = effective_policy

    dataset_cfg = harness_cfg["dataset"]
    tpl_cfg = base_cfg["chat_template"]
    mask_cfg = tpl_cfg["response_only_masking"]
    template_style = tpl_cfg.get("template_style", "ornith")
    bos_token = tpl_cfg.get("bos_token", "")
    inline_masked_spans = mask_cfg.get("inline_masked_spans", [])
    extra_instruction_parts = mask_cfg.get("extra_instruction_parts", [])
    model_id = base_cfg["model"]["id"]
    model_slug = base_cfg["model"].get("slug", model_id.split("/")[-1].lower())

    print(
        f"=== Gate 1 Dataset Prep | model={model_id} ({template_style}) | "
        f"harness={harness_name} | parser={parser_name} | reasoning={reasoning_mode} "
        f"(effort={reasoning_effort}, max_think_chars={max_think_chars}) ==="
    )

    # 1. Verify pinned chat template
    template_source = load_template_source(base_cfg)
    missing_markers = verify_template_markers(template_source, base_cfg)
    if missing_markers:
        print(f"[FAIL] Pinned chat_template.jinja missing required markers: {missing_markers}", file=sys.stderr)
        return 1
    template = build_jinja_template(template_source)
    print(f"[ok] Loaded pinned {template_style} chat_template.jinja ({len(template_source)} bytes)")

    # 2. Discover & parse input files
    files = discover_input_files(
        harness_cfg=effective_harness_cfg,
        explicit_inputs=args.input,
        from_harness_hub=args.from_harness_hub,
        hf_datasets=args.hf_dataset,
        max_hf_files=args.max_hf_files,
        include_seed=args.include_seed,
        seed_only=args.seed_only,
        max_hf_file_kb=args.max_hf_file_kb,
        hf_sample_seed=args.hf_sample_seed,
    )
    if not files:
        print(
            "[FAIL] No input JSONL files found. Pass --from-harness-hub, --hf-dataset <repo>, --input <path>, or --seed-only.\n"
            f"       Registered parsers: {list_parsers()}",
            file=sys.stderr,
        )
        return 1
    print(f"[info] Discovered {len(files)} input file(s):")
    for f in files[:10]:
        print(f"       - {f}")
    if len(files) > 10:
        print(f"       ... and {len(files) - 10} more file(s)")

    trace_parser = get_parser(parser_name)
    raw_trajectories = []
    parse_errors: list[dict[str, str]] = []
    for f in files:
        try:
            parsed = trace_parser.parse_file(f, effective_harness_cfg)
            raw_trajectories.extend(parsed)
        except Exception as exc:  # noqa: BLE001
            parse_errors.append({"file": str(f), "error": str(exc)})

    print(f"[info] Parsed {len(raw_trajectories)} raw trajectory(ies) ({len(parse_errors)} file parse error(s))")

    # 3. Validate rendering, tool calls, length budget, deduplication, and response-only masking
    model_seq_cap = int(base_cfg.get("unsloth_lora", {}).get("max_seq_length", 6144))
    max_tokens = args.max_tokens or model_seq_cap
    min_turns = int(dataset_cfg.get("min_turns", 2))
    dedup = bool(dataset_cfg.get("deduplicate_by_hash", True))

    seen_hashes: set[str] = set()
    # Map group_id -> list of emitted rows (1 row normally, or [thinking, non-thinking] in `dual` mode)
    grouped_rows: dict[str, list[dict[str, Any]]] = {}
    rejected: list[dict[str, Any]] = []
    sample_audits: list[dict[str, Any]] = []
    total_tool_calls = 0
    est_token_counts: list[int] = []
    thinking_row_count = 0
    non_thinking_row_count = 0
    dual_rng = random.Random(int(dataset_cfg.get("split_seed", 3407)) + 17)

    def _validate_and_build_row(
        *,
        row_id: str,
        group_id: str,
        traj,
        messages: list[dict[str, Any]],
        row_mode: str,
        row_effort: str,
        row_preserve: bool,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        nonlocal total_tool_calls
        val = render_and_validate_trajectory(
            messages=messages,
            tools=traj.tools,
            template=template,
            reasoning_mode=row_mode,
            strict_tool_schema=(not args.allow_undeclared_tools),
            template_style=template_style,
            bos_token=bos_token,
            reasoning_effort=row_effort if template_style in ("qwen4", "muse_glimmer") else None,
            preserve_thinking=row_preserve,
        )
        if not val.valid:
            return None, {"id": row_id, "reason": "template_or_tool_error", "errors": val.errors}

        if val.estimated_tokens > max_tokens:
            return None, {
                "id": row_id,
                "reason": f"estimated_tokens ({val.estimated_tokens}) > max_tokens ({max_tokens})",
            }

        mask_report = verify_response_only_masking(
            rendered_text=val.rendered_text,
            instruction_part=mask_cfg["instruction_part"],
            response_part=mask_cfg["response_part"],
            inline_masked_spans=inline_masked_spans,
            extra_instruction_parts=extra_instruction_parts,
        )
        if not mask_report.valid:
            return None, {"id": row_id, "reason": "masking_error", "errors": mask_report.errors}

        total_tool_calls += val.tool_call_count
        est_token_counts.append(val.estimated_tokens)

        row_thinking = row_mode != "disabled"
        non_empty_think_turns = sum(
            1
            for m in messages
            if m.get("role") == "assistant" and str(m.get("reasoning_content") or "").strip()
        )
        row = {
            "id": row_id,
            "group_id": group_id,
            "harness": traj.harness,
            "source": traj.source,
            "reasoning_mode": row_mode,
            "enable_thinking": row_thinking,
            "reasoning_effort": row_effort,
            "preserve_thinking": row_preserve,
            "messages": messages,
            "tools": traj.tools,
            "text": val.rendered_text,
            "stats": {
                "assistant_turns": val.assistant_turn_count,
                "thinking_turns": non_empty_think_turns,
                "tool_calls": val.tool_call_count,
                "estimated_tokens": val.estimated_tokens,
                "unmasked_char_ratio": round(mask_report.unmasked_ratio, 4),
            },
            "metadata": traj.metadata,
        }
        if len(sample_audits) < args.sample_audit_count:
            sample_audits.append(
                {
                    "id": row_id,
                    "reasoning_mode": row_mode,
                    "reasoning_effort": row_effort,
                    "assistant_spans": mask_report.assistant_spans,
                    "user_or_tool_spans": mask_report.user_or_tool_spans,
                    "unmasked_ratio": round(mask_report.unmasked_ratio, 4),
                    "spans": [
                        {
                            "role": s.role,
                            "masked": s.masked,
                            "chars": s.char_end - s.char_start,
                            "preview": s.preview,
                        }
                        for s in mask_report.spans
                    ],
                }
            )
        return row, None

    for traj in raw_trajectories:
        non_system_turns = [m for m in traj.messages if m.get("role") != "system"]
        if len(non_system_turns) < min_turns:
            rejected.append({"id": traj.trajectory_id, "reason": f"fewer than {min_turns} non-system turns"})
            continue

        h = traj.content_hash()
        if dedup and h in seen_hashes:
            rejected.append({"id": traj.trajectory_id, "reason": "duplicate_hash"})
            continue

        group_id = traj.trajectory_id
        primary_mode = think_base_mode if reasoning_mode == "dual" else reasoning_mode
        disabled_effort = "low" if template_style == "muse_glimmer" else "off"
        primary_effort = disabled_effort if primary_mode == "disabled" else reasoning_effort
        primary_preserve = primary_mode != "disabled"

        row, err = _validate_and_build_row(
            row_id=traj.trajectory_id,
            group_id=group_id,
            traj=traj,
            messages=traj.messages,
            row_mode=primary_mode,
            row_effort=primary_effort,
            row_preserve=primary_preserve,
        )
        if err is not None:
            rejected.append(err)
            continue

        assert row is not None
        seen_hashes.add(h)
        grouped_rows.setdefault(group_id, []).append(row)
        if row["enable_thinking"]:
            thinking_row_count += 1
        else:
            non_thinking_row_count += 1

        # In `dual` mode, emit a paired non-thinking (`effort=off`) row for a deterministic subset
        # so the resulting adapter stays sharp with both thinking ON and thinking OFF.
        if reasoning_mode == "dual" and non_thinking_ratio > 0 and dual_rng.random() < non_thinking_ratio:
            nt_msgs = _strip_reasoning_from_messages(traj.messages)
            nt_row, nt_err = _validate_and_build_row(
                row_id=f"{traj.trajectory_id}__nothink",
                group_id=group_id,
                traj=traj,
                messages=nt_msgs,
                row_mode="disabled",
                row_effort=disabled_effort,
                row_preserve=False,
            )
            if nt_row is not None:
                grouped_rows[group_id].append(nt_row)
                non_thinking_row_count += 1
            elif nt_err is not None:
                rejected.append(nt_err)

    valid_rows = [r for rows in grouped_rows.values() for r in rows]

    # 4. Quarantine malformed raw traces vs fail fast if nothing valid
    quarantined_raw = [
        r for r in rejected if r.get("reason") in ("template_or_tool_error", "masking_error")
    ]
    drop_malformed_raw = bool(dataset_cfg.get("drop_malformed_raw_trajectories", True)) and (
        not args.strict_raw
    )
    if not valid_rows:
        print("[FAIL] Zero valid trajectories after filtering/validation.", file=sys.stderr)
        if rejected:
            print(json.dumps(rejected[:5], indent=2), file=sys.stderr)
        return 1

    # 5. Group-aware deterministic train / validation split (prevents dual-mode train/val leakage)
    rng = random.Random(int(dataset_cfg.get("split_seed", 3407)))
    group_ids = list(grouped_rows.keys())
    rng.shuffle(group_ids)

    val_ratio = float(dataset_cfg.get("val_ratio", 0.15))
    min_val = int(dataset_cfg.get("min_val_examples", 1))
    if len(group_ids) >= 2:
        val_group_count = max(min_val, int(round(len(group_ids) * val_ratio)))
        val_group_count = min(val_group_count, len(group_ids) - 1)
    else:
        val_group_count = 0

    val_groups = set(group_ids[:val_group_count])
    val_rows = [r for gid in group_ids[:val_group_count] for r in grouped_rows[gid]]
    train_rows = [r for gid in group_ids[val_group_count:] for r in grouped_rows[gid]]
    rng.shuffle(train_rows)

    default_out = Path(dataset_cfg["output_dir"]) / model_slug
    out_dir = resolve_repo_path(args.output_dir or default_out)
    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "val.jsonl", val_rows)

    # 6. Post-write verification pass: re-verify 100% of emitted train.jsonl + val.jsonl rows
    emitted_errors: list[dict[str, Any]] = []
    for split_name in ("train.jsonl", "val.jsonl"):
        split_path = out_dir / split_name
        for line_no, raw_line in enumerate(split_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            row_mode = row.get("reasoning_mode", reasoning_mode)
            row_effort = row.get("reasoning_effort")
            row_preserve = row.get("preserve_thinking")
            val_check = render_and_validate_trajectory(
                messages=row["messages"],
                tools=row.get("tools"),
                template=template,
                reasoning_mode=row_mode,
                strict_tool_schema=(not args.allow_undeclared_tools),
                template_style=template_style,
                bos_token=bos_token,
                reasoning_effort=row_effort if template_style in ("qwen4", "muse_glimmer") else None,
                preserve_thinking=row_preserve,
            )
            mask_check = verify_response_only_masking(
                rendered_text=row.get("text", ""),
                instruction_part=mask_cfg["instruction_part"],
                response_part=mask_cfg["response_part"],
                inline_masked_spans=inline_masked_spans,
                extra_instruction_parts=extra_instruction_parts,
            )
            if not val_check.valid or not mask_check.valid or val_check.rendered_text != row.get("text"):
                emitted_errors.append(
                    {
                        "split": split_name,
                        "line": line_no,
                        "id": row.get("id"),
                        "template_errors": val_check.errors,
                        "mask_errors": mask_check.errors,
                    }
                )

    est_token_counts.sort()
    source_model_counts: dict[str, int] = {}
    for rows in grouped_rows.values():
        meta = rows[0].get("metadata") or {}
        src_model = str(meta.get("source_model") or meta.get("kind") or "unknown")
        source_model_counts[src_model] = source_model_counts.get(src_model, 0) + 1
    source_model_counts = dict(sorted(source_model_counts.items(), key=lambda kv: (-kv[1], kv[0])))

    rejected_by_reason: dict[str, int] = {}
    for r in rejected:
        key = str(r.get("reason", "unknown")).split(" (")[0]
        rejected_by_reason[key] = rejected_by_reason.get(key, 0) + 1

    gate1_ok = (
        len(emitted_errors) == 0
        and len(train_rows) > 0
        and (drop_malformed_raw or (len(quarantined_raw) == 0 and len(parse_errors) == 0))
    )

    report = {
        "harness": harness_name,
        "base_model": base_cfg["model"]["id"],
        "reasoning_mode": reasoning_mode,
        "think_base_mode": think_base_mode if reasoning_mode == "dual" else None,
        "reasoning_effort": reasoning_effort,
        "max_think_chars": max_think_chars,
        "input_file_count": len(files),
        "input_files_sample": [str(f) for f in files[:20]],
        "counts": {
            "raw_parsed": len(raw_trajectories),
            "unique_groups": len(grouped_rows),
            "val_groups": len(val_groups),
            "valid_total": len(valid_rows),
            "thinking_rows": thinking_row_count,
            "non_thinking_rows": non_thinking_row_count,
            "train": len(train_rows),
            "val": len(val_rows),
            "rejected_total": len(rejected),
            "quarantined_malformed_raw": len(quarantined_raw),
            "emitted_validation_errors": len(emitted_errors),
            "parse_errors": len(parse_errors),
            "total_tool_calls": total_tool_calls,
        },
        "source_model_counts": source_model_counts,
        "rejected_by_reason": rejected_by_reason,
        "estimated_tokens": {
            "min": est_token_counts[0],
            "median": est_token_counts[len(est_token_counts) // 2],
            "max": est_token_counts[-1],
        },
        "masking_config": mask_cfg,
        "sample_masking_audits": sample_audits,
        "parse_errors": parse_errors[:25],
        "emitted_errors": emitted_errors[:25],
        "rejected_details": rejected[:25],
        "gate1_passed": gate1_ok,
    }
    (out_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"\n[ok] Wrote dataset splits to: {out_dir}")
    print(
        f"     train.jsonl: {len(train_rows)} rows | val.jsonl: {len(val_rows)} rows "
        f"(thinking={thinking_row_count}, non_thinking={non_thinking_row_count}, groups={len(grouped_rows)})"
    )
    print(
        f"     tool calls validated: {total_tool_calls} | filtered/rejected raw: {len(rejected)} "
        f"(breakdown: {rejected_by_reason})"
    )
    print(f"     source models (unique groups): {source_model_counts}")
    print(f"     emitted train/val validation errors: {len(emitted_errors)} (must be 0)")
    print(
        f"     est tokens: min={report['estimated_tokens']['min']} "
        f"median={report['estimated_tokens']['median']} max={report['estimated_tokens']['max']}"
    )

    print("\n--- Sample Response-Only Masking Audit ---")
    for audit in sample_audits:
        print(
            f"Trajectory {audit['id']}: assistant_spans={audit['assistant_spans']} "
            f"user_or_tool_spans={audit['user_or_tool_spans']} "
            f"unmasked_ratio={audit['unmasked_ratio']:.1%}"
        )
        for sp in audit["spans"]:
            tag = "MASKED  " if sp["masked"] else "LOSS=ON "
            print(f"  [{tag}] {sp['role']:14s} ({sp['chars']:4d} chars): {sp['preview']}")

    if not report["gate1_passed"]:
        print("\n[FAIL] Gate 1 failed due to critical template/tool/masking or parse errors.", file=sys.stderr)
        print(f"       Inspect: {out_dir / 'validation_report.json'}", file=sys.stderr)
        return 1

    print("\n[PASS] Gate 1 local dataset validation passed 100%.")

    if args.push_to_hub:
        push_dataset_to_hub(out_dir, args.push_to_hub, private=(not args.public))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
