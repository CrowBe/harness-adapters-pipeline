#!/usr/bin/env python3
"""
Step 08 (Gate 1): Prepare & validate mixed `pi_codemode` + `pi-v2` replay SFT dataset
for `meta-models/Muse-Glimmer-1.5-30B`.

Guarantees:
  1. Group-splits `pi_codemode` trajectories by `task_id` (from `<session>.meta.json`) so
     multiple teacher rollouts of the same training task NEVER leak across train/val.
  2. Renders every codemode trajectory through Muse Glimmer 1.5's pinned `chat_template.jinja`
     with strict tool-schema validation and response-only masking verification (0 errors).
  3. Mixes in deterministic replay rows from `data/processed/pi/muse-glimmer-1.5-30b-v2`
     (retaining multi-teacher concise `to=self` thinking + general `pi` coding capability).
  4. Re-validates 100% of emitted `train.jsonl` and `val.jsonl` rows post-write.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness_tuning.chat_template import (
    build_jinja_template,
    load_template_source,
    render_and_validate_trajectory,
    verify_template_markers,
)
from harness_tuning.config import load_base_config, load_harness_config, resolve_repo_path
from harness_tuning.masking import verify_response_only_masking
from harness_tuning.parsers import get_parser


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare validated Muse-Glimmer pi_codemode + replay dataset.")
    parser.add_argument("--base-config", default="configs/models/muse_glimmer_1_5_30b.yaml")
    parser.add_argument("--harness", default="pi_codemode")
    parser.add_argument("--codemode-dir", default="data/raw/pi_codemode")
    parser.add_argument("--replay-dir", default="data/processed/pi/muse-glimmer-1.5-30b-v2")
    parser.add_argument("--output-dir", default="data/processed/pi_codemode/muse-glimmer-1.5-30b-v1")
    parser.add_argument("--replay-train-count", type=int, default=160)
    parser.add_argument("--replay-val-count", type=int, default=30)
    parser.add_argument("--codemode-high-effort-ratio", type=float, default=0.50)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--push-to-hub", default=None, help="Optional private HF dataset repo ID.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_cfg = load_base_config(args.base_config)
    harness_cfg = load_harness_config(args.harness)
    tpl_cfg = base_cfg["chat_template"]
    mask_cfg = tpl_cfg["response_only_masking"]
    template_style = tpl_cfg.get("template_style", "muse_glimmer")
    bos_token = tpl_cfg.get("bos_token", "")
    extra_instruction_parts = mask_cfg.get("extra_instruction_parts", [])

    template_source = load_template_source(base_cfg)
    missing = verify_template_markers(template_source, base_cfg)
    if missing:
        print(f"[FAIL] Template missing markers: {missing}", file=sys.stderr)
        return 1
    template = build_jinja_template(template_source)

    cm_dir = resolve_repo_path(args.codemode_dir)
    cm_files = sorted(cm_dir.rglob("*.jsonl"))
    if not cm_files:
        print(f"[FAIL] No codemode JSONL files found under {cm_dir}", file=sys.stderr)
        return 1

    parser = get_parser(harness_cfg["harness"]["parser"])
    rng = random.Random(args.seed)

    grouped_cm: dict[str, list[dict[str, Any]]] = {}
    rejected: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    teacher_counts: dict[str, int] = {}
    total_cm_calls = 0

    for f in cm_files:
        meta_path = f.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        task_group = str(meta.get("task_id") or f.stem)
        try:
            trajs = parser.parse_file(f, harness_cfg)
        except Exception as exc:  # noqa: BLE001
            rejected.append({"file": str(f), "reason": f"parse_error: {exc}"})
            continue

        for traj in trajs:
            h = traj.content_hash()
            if h in seen_hashes:
                rejected.append({"id": traj.trajectory_id, "reason": "duplicate_hash"})
                continue
            seen_hashes.add(h)

            has_think = any(
                m.get("role") == "assistant" and str(m.get("reasoning_content") or "").strip()
                for m in traj.messages
            )
            efforts_to_emit = [("concise", "high", True)] if has_think else [("disabled", "low", False)]
            if not has_think and rng.random() < args.codemode_high_effort_ratio:
                # Also teach concise zero-bloat codemode tool-calling under effort=high
                efforts_to_emit.append(("concise", "high", False))

            emitted_any = False
            for r_mode, r_effort, r_preserve in efforts_to_emit:
                val = render_and_validate_trajectory(
                    messages=traj.messages,
                    tools=traj.tools,
                    template=template,
                    reasoning_mode=r_mode,
                    strict_tool_schema=True,
                    template_style=template_style,
                    bos_token=bos_token,
                    reasoning_effort=r_effort,
                    preserve_thinking=r_preserve,
                )
                if not val.valid:
                    rejected.append({"id": f"{traj.trajectory_id}:{r_effort}", "reason": "template_error", "errors": val.errors})
                    continue
                if val.estimated_tokens > args.max_tokens:
                    rejected.append({"id": f"{traj.trajectory_id}:{r_effort}", "reason": f"tokens {val.estimated_tokens} > {args.max_tokens}"})
                    continue
                mrep = verify_response_only_masking(
                    rendered_text=val.rendered_text,
                    instruction_part=mask_cfg["instruction_part"],
                    response_part=mask_cfg["response_part"],
                    extra_instruction_parts=extra_instruction_parts,
                )
                if not mrep.valid:
                    rejected.append({"id": f"{traj.trajectory_id}:{r_effort}", "reason": "masking_error", "errors": mrep.errors})
                    continue

                row = {
                    "id": f"{task_group}__{f.parent.name}__{r_effort}",
                    "group_id": task_group,
                    "harness": "pi_codemode",
                    "source": str(f),
                    "reasoning_mode": r_mode,
                    "enable_thinking": r_mode != "disabled",
                    "reasoning_effort": r_effort,
                    "preserve_thinking": r_preserve,
                    "messages": traj.messages,
                    "tools": traj.tools,
                    "text": val.rendered_text,
                    "stats": {
                        "assistant_turns": val.assistant_turn_count,
                        "tool_calls": val.tool_call_count,
                        "estimated_tokens": val.estimated_tokens,
                        "unmasked_char_ratio": round(mrep.unmasked_ratio, 4),
                    },
                    "metadata": {**traj.metadata, "task_id": task_group, "split_origin": "codemode_rollout"},
                }
                grouped_cm.setdefault(task_group, []).append(row)
                emitted_any = True
                total_cm_calls += val.tool_call_count

            if emitted_any:
                sm = str(traj.metadata.get("source_model") or "unknown")
                teacher_counts[sm] = teacher_counts.get(sm, 0) + 1

    # Deterministic group split by task_id so train/val NEVER share a task across teachers
    group_ids = sorted(grouped_cm.keys())
    rng.shuffle(group_ids)
    n_val_groups = max(1, round(len(group_ids) * args.val_ratio))
    val_group_set = set(group_ids[:n_val_groups])

    cm_train: list[dict[str, Any]] = []
    cm_val: list[dict[str, Any]] = []
    for gid in group_ids:
        if gid in val_group_set:
            cm_val.extend(grouped_cm[gid])
        else:
            cm_train.extend(grouped_cm[gid])

    # Load and sample replay rows from verified pi-v2 dataset (already leak-free split)
    replay_dir = resolve_repo_path(args.replay_dir)
    replay_train_all = _load_jsonl(replay_dir / "train.jsonl")
    replay_val_all = _load_jsonl(replay_dir / "val.jsonl")
    rng.shuffle(replay_train_all)
    rng.shuffle(replay_val_all)

    replay_train = [r for r in replay_train_all if r.get("stats", {}).get("estimated_tokens", 0) <= args.max_tokens][: args.replay_train_count]
    replay_val = [r for r in replay_val_all if r.get("stats", {}).get("estimated_tokens", 0) <= args.max_tokens][: args.replay_val_count]

    train_rows = cm_train + replay_train
    val_rows = cm_val + replay_val
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    out_dir = resolve_repo_path(args.output_dir)
    _write_jsonl(out_dir / "train.jsonl", train_rows)
    _write_jsonl(out_dir / "val.jsonl", val_rows)

    # Strict post-write masking & marker validation on 100% of emitted rows
    emitted_errors = 0
    for split_name, fname in (("train", "train.jsonl"), ("val", "val.jsonl")):
        for row in _load_jsonl(out_dir / fname):
            mrep = verify_response_only_masking(
                rendered_text=row["text"],
                instruction_part=mask_cfg["instruction_part"],
                response_part=mask_cfg["response_part"],
                extra_instruction_parts=extra_instruction_parts,
            )
            if not mrep.valid:
                emitted_errors += 1
                print(f"[FAIL] Post-write masking error in {split_name} {row['id']}: {mrep.errors}", file=sys.stderr)

    report = {
        "model_id": base_cfg["model"]["id"],
        "harness": "pi_codemode",
        "codemode_input_files": len(cm_files),
        "codemode_task_groups": len(group_ids),
        "codemode_train_rows": len(cm_train),
        "codemode_val_rows": len(cm_val),
        "replay_train_rows": len(replay_train),
        "replay_val_rows": len(replay_val),
        "total_train_rows": len(train_rows),
        "total_val_rows": len(val_rows),
        "codemode_teacher_counts": teacher_counts,
        "codemode_tool_calls_validated": total_cm_calls,
        "rejected_count": len(rejected),
        "emitted_validation_errors": emitted_errors,
    }
    (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Gate 1 Mixed `pi_codemode` + Replay Dataset Summary ===")
    print(json.dumps(report, indent=2))
    if emitted_errors > 0:
        return 1

    if args.push_to_hub:
        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_to_hub, repo_type="dataset", private=True, exist_ok=True)
        for fname in ("train.jsonl", "val.jsonl", "validation_report.json"):
            api.upload_file(
                path_or_fileobj=str(out_dir / fname),
                path_in_repo=fname,
                repo_id=args.push_to_hub,
                repo_type="dataset",
            )
        print(f"[hf] Uploaded private dataset -> https://huggingface.co/datasets/{args.push_to_hub}")

    print("[PASS] Gate 1 mixed dataset validation passed 100%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
