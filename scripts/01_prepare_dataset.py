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

    if from_harness_hub:
        for p in fetch_configured_hf_sources(harness_cfg, cache_dir=hf_cache_dir, max_files=max_hf_files):
            _add(p)

    for repo_id in hf_datasets:
        for p in fetch_hf_dataset_jsonl_files(repo_id, cache_dir=hf_cache_dir, max_files=max_hf_files):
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


def main() -> int:
    args = parse_args()
    base_cfg = load_base_config(args.base_config)
    harness_cfg = load_harness_config(args.harness)

    harness_name = harness_cfg["harness"]["name"]
    parser_name = harness_cfg["harness"]["parser"]
    reasoning_mode = harness_cfg["reasoning_policy"]["mode"]
    dataset_cfg = harness_cfg["dataset"]
    tpl_cfg = base_cfg["chat_template"]
    mask_cfg = tpl_cfg["response_only_masking"]
    template_style = tpl_cfg.get("template_style", "ornith")
    bos_token = tpl_cfg.get("bos_token", "")
    inline_masked_spans = mask_cfg.get("inline_masked_spans", [])
    model_id = base_cfg["model"]["id"]
    model_slug = base_cfg["model"].get("slug", model_id.split("/")[-1].lower())

    print(
        f"=== Gate 1 Dataset Prep | model={model_id} ({template_style}) | "
        f"harness={harness_name} | parser={parser_name} | reasoning={reasoning_mode} ==="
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
        harness_cfg=harness_cfg,
        explicit_inputs=args.input,
        from_harness_hub=args.from_harness_hub,
        hf_datasets=args.hf_dataset,
        max_hf_files=args.max_hf_files,
        include_seed=args.include_seed,
        seed_only=args.seed_only,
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
            parsed = trace_parser.parse_file(f, harness_cfg)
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
    valid_rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    sample_audits: list[dict[str, Any]] = []
    total_tool_calls = 0
    est_token_counts: list[int] = []

    for traj in raw_trajectories:
        non_system_turns = [m for m in traj.messages if m.get("role") != "system"]
        if len(non_system_turns) < min_turns:
            rejected.append({"id": traj.trajectory_id, "reason": f"fewer than {min_turns} non-system turns"})
            continue

        h = traj.content_hash()
        if dedup and h in seen_hashes:
            rejected.append({"id": traj.trajectory_id, "reason": "duplicate_hash"})
            continue

        val = render_and_validate_trajectory(
            messages=traj.messages,
            tools=traj.tools,
            template=template,
            reasoning_mode=reasoning_mode,
            strict_tool_schema=(not args.allow_undeclared_tools),
            template_style=template_style,
            bos_token=bos_token,
        )
        if not val.valid:
            rejected.append({"id": traj.trajectory_id, "reason": "template_or_tool_error", "errors": val.errors})
            continue

        if val.estimated_tokens > max_tokens:
            rejected.append(
                {
                    "id": traj.trajectory_id,
                    "reason": f"estimated_tokens ({val.estimated_tokens}) > max_tokens ({max_tokens})",
                }
            )
            continue

        mask_report = verify_response_only_masking(
            rendered_text=val.rendered_text,
            instruction_part=mask_cfg["instruction_part"],
            response_part=mask_cfg["response_part"],
            inline_masked_spans=inline_masked_spans,
        )
        if not mask_report.valid:
            rejected.append({"id": traj.trajectory_id, "reason": "masking_error", "errors": mask_report.errors})
            continue

        seen_hashes.add(h)
        total_tool_calls += val.tool_call_count
        est_token_counts.append(val.estimated_tokens)

        row = {
            "id": traj.trajectory_id,
            "harness": traj.harness,
            "source": traj.source,
            "messages": traj.messages,
            "tools": traj.tools,
            "text": val.rendered_text,
            "stats": {
                "assistant_turns": val.assistant_turn_count,
                "tool_calls": val.tool_call_count,
                "estimated_tokens": val.estimated_tokens,
                "unmasked_char_ratio": round(mask_report.unmasked_ratio, 4),
            },
            "metadata": traj.metadata,
        }
        valid_rows.append(row)

        if len(sample_audits) < args.sample_audit_count:
            sample_audits.append(
                {
                    "id": traj.trajectory_id,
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

    # 5. Deterministic train / validation split
    rng = random.Random(int(dataset_cfg.get("split_seed", 3407)))
    shuffled = list(valid_rows)
    rng.shuffle(shuffled)

    val_ratio = float(dataset_cfg.get("val_ratio", 0.15))
    min_val = int(dataset_cfg.get("min_val_examples", 1))
    if len(shuffled) >= 2:
        val_count = max(min_val, int(round(len(shuffled) * val_ratio)))
        val_count = min(val_count, len(shuffled) - 1)
    else:
        val_count = 0

    val_rows = shuffled[:val_count]
    train_rows = shuffled[val_count:]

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
            val_check = render_and_validate_trajectory(
                messages=row["messages"],
                tools=row.get("tools"),
                template=template,
                reasoning_mode=reasoning_mode,
                strict_tool_schema=(not args.allow_undeclared_tools),
                template_style=template_style,
                bos_token=bos_token,
            )
            mask_check = verify_response_only_masking(
                rendered_text=row.get("text", ""),
                instruction_part=mask_cfg["instruction_part"],
                response_part=mask_cfg["response_part"],
                inline_masked_spans=inline_masked_spans,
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
        "input_file_count": len(files),
        "input_files_sample": [str(f) for f in files[:20]],
        "counts": {
            "raw_parsed": len(raw_trajectories),
            "valid_total": len(valid_rows),
            "train": len(train_rows),
            "val": len(val_rows),
            "rejected_total": len(rejected),
            "quarantined_malformed_raw": len(quarantined_raw),
            "emitted_validation_errors": len(emitted_errors),
            "parse_errors": len(parse_errors),
            "total_tool_calls": total_tool_calls,
        },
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
    print(f"     train.jsonl: {len(train_rows)} rows | val.jsonl: {len(val_rows)} rows")
    print(
        f"     tool calls validated: {total_tool_calls} | filtered/rejected raw: {len(rejected)} "
        f"(breakdown: {rejected_by_reason})"
    )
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
