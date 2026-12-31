#!/usr/bin/env python3
"""
Zero-Leak, Single-Shot Google Colab Dispatcher for MiniCPM5-15B-A2.5B v2.

Wraps `scripts/03_train_unsloth_colab.py` with strict pre-allocation guards,
non-interactive `colab ssh` streaming (avoiding Jupyter 30s iopub timeouts),
`0600` file-based HF token transfer (never exposed in argv or logs), and
guaranteed VM teardown in `finally:`.

Structured Exit Codes & Status Names (also emitted in `--status-json`):
    0  (`EXIT_OK`):
         - `ALREADY_COMPLETE`       `training_summary.json` already exists in `--lora-repo`
         - `DRY_RUN_OK`             `--local-dry-run` or `--cpu-dry-run` succeeded
         - `TRAIN_COMPLETE`         GPU training and summary download succeeded
    1  (`EXIT_REMOTE_FAILURE`):
         - `REMOTE_FAILURE`         Remote upload/setup/training command failed (VM stopped)
         - `TRANSFER_FAILED`        Expected report/summary failed to download (VM stopped)
    2  (`EXIT_CONFIG_ERROR`):
         - `CONFIG_ERROR`           Missing or invalid train script / config error
         - `MISSING_HF_TOKEN`       No token in `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or cache
    3  (`EXIT_AUTH_OR_CU`):
         - `COLAB_AUTH_ERROR`       `colab usage` / `colab sessions` failed or unparseable
         - `INSUFFICIENT_CU`        Compute-unit balance below `--min-compute-units`
    74 (`EXIT_ACTIVE_SESSION`):
         - `ACTIVE_SESSION_EXISTS`  Another Colab session/assignment is active (no double-bill)
    75 (`EXIT_CAPACITY_503`):
         - `CAPACITY_503`           Transient Colab GPU pool unavailable (HTTP 503 / timeout)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import py_compile
import random
import re
import shlex
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_REMOTE_FAILURE = 1
EXIT_CONFIG_ERROR = 2
EXIT_AUTH_OR_CU = 3
EXIT_ACTIVE_SESSION = 74
EXIT_CAPACITY_503 = 75

VALID_GPUS = ("A100", "G4", "H100", "L4", "T4")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_SCRIPT = REPO_ROOT / "scripts" / "03_train_unsloth_colab.py"
REMOTE_TRAIN_SCRIPT = "/content/03_train_unsloth_colab.py"
REMOTE_TEMP_TOKEN_PATH = "/tmp/.hf_tok"
REMOTE_PREFLIGHT_OUTPUT_DIR = "/content/outputs/03_train"
REMOTE_PREFLIGHT_REPORT = f"{REMOTE_PREFLIGHT_OUTPUT_DIR}/preflight_report.json"
REMOTE_GPU_OUTPUT_DIR = "/content/outputs/minicpm5_v2"
REMOTE_SUMMARY_CANDIDATES = (
    f"{REMOTE_GPU_OUTPUT_DIR}/best_lora_adapter/training_summary.json",
    f"{REMOTE_GPU_OUTPUT_DIR}/lora_adapter/training_summary.json",
)

BALANCE_RE = re.compile(
    r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units",
    re.IGNORECASE,
)
ASSIGNMENTS_RE = re.compile(
    r"Active assignments:\s*(\d+)",
    re.IGNORECASE,
)
CAPACITY_ERROR_RE = re.compile(
    r"(503|service unavailable|cannot connect to gpu|timeout|timed out)",
    re.IGNORECASE,
)
WINDOW_RE = re.compile(r"^(\d{2}):(\d{2})-(\d{2}):(\d{2})$")


def pick_random_window_time(
    window: str,
    *,
    now_local: dt.datetime | None = None,
    min_forward_gap_minutes: int = 90,
    rng: random.Random | None = None,
) -> str:
    """Pick a randomized non-quarter-hour HH:MM inside a same-day 24-hour window."""
    match = WINDOW_RE.match(window.strip())
    if not match:
        raise ValueError(f"Invalid window format {window!r}; expected 'HH:MM-HH:MM' (24-hour).")
    sh, sm, eh, em = (int(g) for g in match.groups())
    if not (0 <= sh <= 23 and 0 <= sm <= 59 and 0 <= eh <= 23 and 0 <= em <= 59):
        raise ValueError(f"Invalid hour/minute in window {window!r}; expected 00:00-23:59.")
    start_min = sh * 60 + sm
    end_min = eh * 60 + em
    if start_min >= end_min:
        raise ValueError(f"Invalid window range {window!r}; start must be strictly before end.")

    candidates = [m for m in range(start_min, end_min + 1) if m % 15 != 0]
    if not candidates:
        raise ValueError(f"No valid non-quarter-hour minutes in window {window!r}.")

    now = now_local if now_local is not None else datetime.now().astimezone()
    now_min = now.hour * 60 + now.minute

    earlier = [m for m in candidates if m < now_min]
    if len(earlier) >= 20:
        pool = earlier
    else:
        gap_end = now_min + min_forward_gap_minutes
        outside_gap = [m for m in candidates if not (now_min <= m < gap_end)]
        pool = outside_gap if outside_gap else candidates

    chooser = rng if rng is not None else random.SystemRandom()
    chosen = chooser.choice(pool)
    return f"{chosen // 60:02d}:{chosen % 60:02d}"


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sanitize_session_name(prefix: str) -> str:
    cleaned = re.sub(r"[^a-z0-9-]+", "-", prefix.lower()).strip("-") or "minicpm5-v2"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{cleaned}-{stamp}"


def _format_epochs(epochs: float) -> str:
    return str(int(epochs)) if float(epochs).is_integer() else str(epochs)


def resolve_local_hf_token() -> str | None:
    """Resolve HF token from env vars or `~/.cache/huggingface/token` without logging it."""
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.getenv(var)
        if value and value.strip():
            return value.strip()
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.is_file():
        value = token_path.read_text(encoding="utf-8").strip()
        if value:
            return value
    return None


def write_temp_token_file(token: str) -> Path:
    """Write HF token to a local 0600 temp file so it never appears in subprocess argv."""
    fd, tmp_path = tempfile.mkstemp(prefix=".hf_tok_", suffix=".tmp")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(token.strip() + "\n")
    except Exception:
        with suppress(OSError):
            os.unlink(tmp_path)
        raise
    return Path(tmp_path)


def check_lora_complete(lora_repo: str, token: str | None) -> bool:
    """Return True if `training_summary.json` already exists in the target HF LoRA repo."""
    from huggingface_hub import HfApi

    api = HfApi(token=token) if token else HfApi()
    return bool(
        api.file_exists(
            repo_id=lora_repo,
            filename="training_summary.json",
            repo_type="model",
        )
    )


def parse_colab_usage(output: str) -> tuple[float | None, int | None]:
    """Parse compute-unit balance and active-assignment count from `colab usage` output."""
    bal_match = BALANCE_RE.search(output)
    assign_match = ASSIGNMENTS_RE.search(output)
    balance = float(bal_match.group(1)) if bal_match else None
    assignments = int(assign_match.group(1)) if assign_match else None
    return balance, assignments


def parse_active_sessions(output: str) -> list[str]:
    """Extract active session lines from `colab sessions` output."""
    active: list[str] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower = line.lower()
        if "no active sessions" in lower:
            continue
        if line.startswith("[colab]") and "pruned" in lower:
            continue
        active.append(line)
    return active


def is_capacity_error(output: str) -> bool:
    """Return True if `colab new` failed due to transient GPU unavailability/timeout."""
    return bool(CAPACITY_ERROR_RE.search(output))


def build_remote_train_args(args: argparse.Namespace, *, cpu_dry_run: bool) -> list[str]:
    """Build exact remote `python3 -u /content/03_train_unsloth_colab.py ...` argv list."""
    cmd = [
        "python3",
        "-u",
        REMOTE_TRAIN_SCRIPT,
        "--model-preset",
        args.model_preset,
        "--harness",
        args.harness,
        "--dataset-repo",
        args.dataset_repo,
        "--lora-repo",
        args.lora_repo,
        "--gguf-repo",
        args.gguf_repo,
        "--max-seq-length",
        str(args.max_seq_length),
        "--lora-r",
        str(args.lora_r),
        "--lora-alpha",
        str(args.lora_alpha),
        "--epochs",
        _format_epochs(args.epochs),
        "--max-steps",
        str(args.max_steps),
        "--batch-size",
        str(args.batch_size),
        "--grad-accum",
        str(args.grad_accum),
        "--lr",
        str(args.lr),
        "--optim",
        args.optim,
        "--eval-steps",
        str(args.eval_steps),
        "--gguf-quant",
        args.gguf_quant,
    ]
    if args.save_best_lora:
        cmd.append("--save-best-lora")
    if args.skip_gguf:
        cmd.append("--skip-gguf")
    if args.private_repos:
        cmd.append("--private-repos")
    if cpu_dry_run:
        cmd.extend(["--output-dir", REMOTE_PREFLIGHT_OUTPUT_DIR, "--dry-run-preflight"])
    else:
        cmd.extend(["--output-dir", REMOTE_GPU_OUTPUT_DIR])
    return cmd


def _build_remote_ssh_train_cmd(session_name: str, remote_train_args: list[str]) -> list[str]:
    """Run training over `colab ssh` reading HF token strictly from `~/.cache/huggingface/token`."""
    inner = (
        'HF_TOKEN="$(cat ~/.cache/huggingface/token)" && export HF_TOKEN && '
        f"exec {shlex.join(remote_train_args)}"
    )
    return ["colab", "ssh", "-s", session_name, "--", "sh", "-c", inner]


def _write_status_json(path_str: str | None, payload: dict[str, Any]) -> None:
    if not path_str:
        return
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _stop_and_verify_session(session_name: str) -> list[str] | None:
    """Always stop the Colab session and check `colab sessions` afterward."""
    print(f"[cleanup] Stopping Colab session: {session_name}", flush=True)
    try:
        stop_proc = subprocess.run(
            ["colab", "stop", "-s", session_name],
            capture_output=True,
            text=True,
            check=False,
        )
        if stop_proc.returncode != 0:
            print(
                f"[warn] `colab stop -s {session_name}` exited {stop_proc.returncode}: "
                f"{(stop_proc.stderr or stop_proc.stdout or '').strip()}",
                file=sys.stderr,
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001
        print(
            f"[warn] Exception while stopping Colab session {session_name}: {exc}",
            file=sys.stderr,
            flush=True,
        )

    try:
        sess_proc = subprocess.run(
            ["colab", "sessions"],
            capture_output=True,
            text=True,
            check=False,
        )
        if sess_proc.returncode != 0:
            print(
                f"[warn] Could not verify `colab sessions` after stop (rc={sess_proc.returncode}).",
                file=sys.stderr,
                flush=True,
            )
            return None
        combined = f"{sess_proc.stdout or ''}\n{sess_proc.stderr or ''}"
        remaining = parse_active_sessions(combined)
        if remaining:
            print(
                f"[warn] Active Colab sessions remain after stopping {session_name}: {remaining}",
                file=sys.stderr,
                flush=True,
            )
        else:
            print("[cleanup] Verified 0 active Colab sessions remaining.", flush=True)
        return remaining
    except Exception as exc:  # noqa: BLE001
        print(
            f"[warn] Exception verifying `colab sessions` after stop: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None


def _upload_token_and_script(session_name: str, token: str, train_script: Path) -> tuple[bool, str]:
    """Upload HF token (0600 file -> `~/.cache/huggingface/token`) and training script."""
    tmp_token_path: Path | None = None
    try:
        tmp_token_path = write_temp_token_file(token)
        up_tok = subprocess.run(
            ["colab", "upload", "-s", session_name, str(tmp_token_path), REMOTE_TEMP_TOKEN_PATH],
            capture_output=True,
            text=True,
            check=False,
        )
        if up_tok.returncode != 0:
            return False, f"Failed uploading HF token file (rc={up_tok.returncode})"
    finally:
        if tmp_token_path is not None:
            with suppress(OSError):
                tmp_token_path.unlink()

    move_cmd = (
        f"umask 077 && mkdir -p ~/.cache/huggingface && "
        f"mv -f {shlex.quote(REMOTE_TEMP_TOKEN_PATH)} ~/.cache/huggingface/token && "
        f"chmod 600 ~/.cache/huggingface/token"
    )
    mv_tok = subprocess.run(
        ["colab", "ssh", "-s", session_name, "--", "sh", "-c", move_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    if mv_tok.returncode != 0:
        return False, f"Failed installing HF token on VM (rc={mv_tok.returncode})"

    up_script = subprocess.run(
        ["colab", "upload", "-s", session_name, str(train_script), REMOTE_TRAIN_SCRIPT],
        capture_output=True,
        text=True,
        check=False,
    )
    if up_script.returncode != 0:
        return False, f"Failed uploading training script (rc={up_script.returncode})"

    return True, "Uploaded token and training script"


def _download_artifacts(session_name: str, results_dir: Path, *, cpu_dry_run: bool) -> Path | None:
    """Download preflight report (CPU dry-run) or training summary (GPU mode)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    if cpu_dry_run:
        local_dest = results_dir / "preflight_report.json"
        proc = subprocess.run(
            ["colab", "download", "-s", session_name, REMOTE_PREFLIGHT_REPORT, str(local_dest)],
            capture_output=True,
            text=True,
            check=False,
        )
        return local_dest if proc.returncode == 0 else None

    local_dest = results_dir / "training_summary.json"
    for remote_path in REMOTE_SUMMARY_CANDIDATES:
        proc = subprocess.run(
            ["colab", "download", "-s", session_name, remote_path, str(local_dest)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return local_dest
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Zero-leak, single-shot Google Colab dispatcher for MiniCPM5-15B-A2.5B v2 "
            "(scripts/03_train_unsloth_colab.py)."
        )
    )
    parser.add_argument("--model-preset", default="minicpm5")
    parser.add_argument("--harness", default="pi")
    parser.add_argument("--dataset-repo", default="CrowBe/minicpm5-15b-a2.5b-pi-v2-sft")
    parser.add_argument("--lora-repo", default="CrowBe/MiniCPM5-15B-A2.5B-pi-v2-lora")
    parser.add_argument("--gguf-repo", default="CrowBe/MiniCPM5-15B-A2.5B-pi-v2-GGUF")
    parser.add_argument(
        "--gpu",
        default="A100",
        choices=sorted(VALID_GPUS),
        help="Colab GPU accelerator (strictly validated against T4/L4/G4/H100/A100).",
    )
    parser.add_argument("--max-seq-length", type=int, default=6144)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--optim", default="adamw_8bit")
    parser.add_argument("--eval-steps", type=int, default=15)
    parser.add_argument(
        "--save-best-lora",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Track eval_loss and export best LoRA checkpoint (default: enabled).",
    )
    parser.add_argument("--gguf-quant", default="q4_k_m")
    gguf_group = parser.add_mutually_exclusive_group()
    gguf_group.add_argument(
        "--skip-gguf",
        dest="skip_gguf",
        action="store_true",
        default=True,
        help="Push LoRA adapter only, skipping GGUF export (default: Option 1 minimal CU burn).",
    )
    gguf_group.add_argument(
        "--include-gguf",
        dest="skip_gguf",
        action="store_false",
        help="Also merge and push quantized GGUF repo (drops --skip-gguf).",
    )
    parser.add_argument("--private-repos", action="store_true", default=False)
    parser.add_argument("--results-dir", default="results/pi/minicpm5-15b-a2.5b")
    parser.add_argument("--min-compute-units", type=float, default=10.0)
    parser.add_argument("--session-prefix", default="minicpm5-v2")
    parser.add_argument("--train-script", default=str(DEFAULT_TRAIN_SCRIPT))
    parser.add_argument("--status-json", default=None)
    parser.add_argument(
        "--jitter-seconds",
        type=float,
        default=0.0,
        help="Max random sleep (0-600s) before GPU allocation (default: 0.0).",
    )
    parser.add_argument(
        "--next-window",
        default=None,
        help="Optional off-peak HH:MM-HH:MM window for suggesting a randomized next timeOfDay.",
    )
    parser.add_argument("--force", action="store_true", help="Skip HF completion guard.")

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--local-dry-run",
        action="store_true",
        help="Run all pre-allocation guards and validate script locally without allocating a VM.",
    )
    mode_group.add_argument(
        "--cpu-dry-run",
        action="store_true",
        help="Allocate a free Colab CPU VM (no --gpu) and run --dry-run-preflight.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mode = "local-dry-run" if args.local_dry_run else ("cpu-dry-run" if args.cpu_dry_run else "gpu")
    remote_train_args = build_remote_train_args(args, cpu_dry_run=bool(args.cpu_dry_run))
    results_dir = Path(args.results_dir)
    train_script = Path(args.train_script)

    status_payload: dict[str, Any] = {
        "timestamp_utc": _utc_now_iso(),
        "mode": mode,
        "status": "PENDING",
        "exit_code": None,
        "model_preset": args.model_preset,
        "harness": args.harness,
        "gpu": None if args.cpu_dry_run else args.gpu,
        "dataset_repo": args.dataset_repo,
        "lora_repo": args.lora_repo,
        "gguf_repo": None if args.skip_gguf else args.gguf_repo,
        "skip_gguf": bool(args.skip_gguf),
        "session_name": None,
        "compute_units_balance": None,
        "active_assignments": None,
        "active_sessions": [],
        "active_sessions_after_stop": None,
        "artifact_path": None,
        "jitter_seconds_applied": 0.0,
        "suggested_next_time_of_day": None,
        "message": "",
        "remote_command": remote_train_args,
    }

    def finish(exit_code: int, status: str, message: str, *, stderr: bool = False) -> int:
        status_payload["exit_code"] = exit_code
        status_payload["status"] = status
        status_payload["message"] = message
        _write_status_json(args.status_json, status_payload)
        print(message, file=(sys.stderr if stderr else sys.stdout), flush=True)
        suggested = status_payload["suggested_next_time_of_day"]
        if suggested and (
            exit_code in (EXIT_CAPACITY_503, EXIT_ACTIVE_SESSION) or status == "DRY_RUN_OK"
        ):
            print(
                f"[next-window] Suggested randomized timeOfDay={suggested} "
                f"(window={args.next_window})",
                flush=True,
            )
        return exit_code

    # Validate timing flags before any network or guard checks.
    if not (0.0 <= args.jitter_seconds <= 600.0):
        return finish(
            EXIT_CONFIG_ERROR,
            "CONFIG_ERROR",
            f"[FAIL] --jitter-seconds must be between 0 and 600 (got {args.jitter_seconds}).",
            stderr=True,
        )
    if args.next_window is not None:
        try:
            status_payload["suggested_next_time_of_day"] = pick_random_window_time(args.next_window)
        except ValueError as exc:
            return finish(
                EXIT_CONFIG_ERROR,
                "CONFIG_ERROR",
                f"[FAIL] Invalid --next-window: {exc}",
                stderr=True,
            )

    # Guard 1: Completion check (unless --force or --cpu-dry-run)
    hf_token = resolve_local_hf_token()
    if not args.force and not args.cpu_dry_run:
        try:
            already_done = check_lora_complete(args.lora_repo, hf_token)
        except Exception as exc:  # noqa: BLE001
            # If no token is available and HF failed (e.g. private repo), fall through to token guard.
            if not hf_token:
                already_done = False
            else:
                return finish(
                    EXIT_CONFIG_ERROR,
                    "CONFIG_ERROR",
                    f"[FAIL] Could not check completion status for {args.lora_repo}: {exc}",
                    stderr=True,
                )
        if already_done:
            return finish(
                EXIT_OK,
                "ALREADY_COMPLETE",
                f"[ALREADY_COMPLETE] training_summary.json already exists in {args.lora_repo}",
            )

    # Guard 2: Local HF token presence (never log or place token in argv)
    if not hf_token:
        return finish(
            EXIT_CONFIG_ERROR,
            "MISSING_HF_TOKEN",
            "[FAIL] Missing HF token (set HF_TOKEN, HUGGING_FACE_HUB_TOKEN, or ~/.cache/huggingface/token).",
            stderr=True,
        )

    # Guard 3: Local training script exists and compiles cleanly
    if not train_script.is_file():
        return finish(
            EXIT_CONFIG_ERROR,
            "CONFIG_ERROR",
            f"[FAIL] Training script not found: {train_script}",
            stderr=True,
        )
    try:
        py_compile.compile(str(train_script), doraise=True)
    except py_compile.PyCompileError as exc:
        return finish(
            EXIT_CONFIG_ERROR,
            "CONFIG_ERROR",
            f"[FAIL] Training script failed py_compile: {exc}",
            stderr=True,
        )

    # Guard 4: Colab auth & compute-unit floor
    usage_proc = subprocess.run(
        ["colab", "usage"],
        capture_output=True,
        text=True,
        check=False,
    )
    usage_out = f"{usage_proc.stdout or ''}\n{usage_proc.stderr or ''}".strip()
    if usage_proc.returncode != 0:
        return finish(
            EXIT_AUTH_OR_CU,
            "COLAB_AUTH_ERROR",
            f"[FAIL] `colab usage` failed (rc={usage_proc.returncode}): {usage_out}",
            stderr=True,
        )

    balance, active_assignments = parse_colab_usage(usage_out)
    status_payload["compute_units_balance"] = balance
    status_payload["active_assignments"] = active_assignments
    if balance is None or active_assignments is None:
        return finish(
            EXIT_AUTH_OR_CU,
            "COLAB_AUTH_ERROR",
            f"[FAIL] Could not parse `colab usage` output: {usage_out}",
            stderr=True,
        )
    if not args.cpu_dry_run and balance < args.min_compute_units:
        return finish(
            EXIT_AUTH_OR_CU,
            "INSUFFICIENT_CU",
            f"[FAIL] Compute balance {balance:.2f} CU is below floor {args.min_compute_units:.2f} CU.",
            stderr=True,
        )

    # Guard 5: Duplicate active session check
    sessions_proc = subprocess.run(
        ["colab", "sessions"],
        capture_output=True,
        text=True,
        check=False,
    )
    sessions_out = f"{sessions_proc.stdout or ''}\n{sessions_proc.stderr or ''}".strip()
    if sessions_proc.returncode != 0:
        return finish(
            EXIT_AUTH_OR_CU,
            "COLAB_AUTH_ERROR",
            f"[FAIL] `colab sessions` failed (rc={sessions_proc.returncode}): {sessions_out}",
            stderr=True,
        )
    active_sessions = parse_active_sessions(sessions_out)
    status_payload["active_sessions"] = active_sessions
    if active_assignments > 0 or active_sessions:
        return finish(
            EXIT_ACTIVE_SESSION,
            "ACTIVE_SESSION_EXISTS",
            (
                f"[ACTIVE_SESSION_EXISTS] Refusing to allocate a second Colab VM "
                f"(active_assignments={active_assignments}, sessions={active_sessions})."
            ),
            stderr=True,
        )

    # Local dry-run stops here before touching VM allocation.
    if args.local_dry_run:
        return finish(
            EXIT_OK,
            "DRY_RUN_OK",
            (
                f"[DRY_RUN_OK] Pre-allocation guards passed "
                f"(balance={balance:.2f} CU, active_assignments={active_assignments}). "
                f"Remote cmd: {shlex.join(remote_train_args)}"
            ),
        )

    # Apply optional pre-allocation jitter only in GPU mode.
    if not args.cpu_dry_run and args.jitter_seconds > 0:
        max_jitter = float(args.jitter_seconds)
        delay = random.SystemRandom().uniform(min(5.0, max_jitter), max_jitter)
        print(
            f"[jitter] Sleeping {delay:.1f}s before single-shot GPU allocation ...",
            flush=True,
        )
        time.sleep(delay)
        status_payload["jitter_seconds_applied"] = round(delay, 2)

    # Single-shot VM allocation (CPU dry-run omits --gpu; GPU mode enforces COLAB_CLI_ASSIGN_RETRIES=1).
    session_name = _sanitize_session_name(args.session_prefix)
    status_payload["session_name"] = session_name
    alloc_cmd = ["colab", "new", "-s", session_name]
    if not args.cpu_dry_run:
        alloc_cmd.extend(["--gpu", args.gpu])
    alloc_env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "1"}

    print(f"[alloc] Running single-shot allocation: {' '.join(alloc_cmd)}", flush=True)
    alloc_proc = subprocess.run(
        alloc_cmd,
        capture_output=True,
        text=True,
        env=alloc_env,
        check=False,
    )
    if alloc_proc.returncode != 0:
        combined = f"{alloc_proc.stdout or ''}\n{alloc_proc.stderr or ''}".strip()
        if not args.cpu_dry_run and is_capacity_error(combined):
            return finish(
                EXIT_CAPACITY_503,
                "CAPACITY_503",
                f"[CAPACITY_503] Colab {args.gpu} unavailable (HTTP 503). Zero sessions allocated.",
                stderr=True,
            )
        return finish(
            EXIT_REMOTE_FAILURE,
            "REMOTE_FAILURE",
            f"[FAIL] `colab new` failed (rc={alloc_proc.returncode}): {combined}",
            stderr=True,
        )

    # Session is allocated: ALWAYS tear down and verify in finally.
    try:
        uploaded, upload_msg = _upload_token_and_script(session_name, hf_token, train_script)
        if not uploaded:
            return finish(EXIT_REMOTE_FAILURE, "REMOTE_FAILURE", f"[FAIL] {upload_msg}", stderr=True)

        ssh_cmd = _build_remote_ssh_train_cmd(session_name, remote_train_args)
        print(
            f"[run] Starting remote {'CPU preflight' if args.cpu_dry_run else f'{args.gpu} training'} "
            f"over colab ssh on session {session_name} ...",
            flush=True,
        )
        # Stream live stdout/stderr directly (no capture) to prevent silent hangs.
        run_proc = subprocess.run(ssh_cmd, check=False)
        if run_proc.returncode != 0:
            return finish(
                EXIT_REMOTE_FAILURE,
                "REMOTE_FAILURE",
                f"[FAIL] Remote command exited with code {run_proc.returncode}.",
                stderr=True,
            )

        artifact = _download_artifacts(session_name, results_dir, cpu_dry_run=bool(args.cpu_dry_run))
        if artifact is None:
            return finish(
                EXIT_REMOTE_FAILURE,
                "TRANSFER_FAILED",
                (
                    "[FAIL] Remote command succeeded, but downloading "
                    f"{'preflight_report.json' if args.cpu_dry_run else 'training_summary.json'} failed."
                ),
                stderr=True,
            )
        status_payload["artifact_path"] = str(artifact)
        if args.cpu_dry_run:
            return finish(
                EXIT_OK,
                "DRY_RUN_OK",
                f"[DRY_RUN_OK] CPU preflight succeeded; saved {artifact}",
            )
        return finish(
            EXIT_OK,
            "TRAIN_COMPLETE",
            f"[TRAIN_COMPLETE] GPU training succeeded; saved {artifact}",
        )
    except Exception as exc:  # noqa: BLE001
        return finish(
            EXIT_REMOTE_FAILURE,
            "REMOTE_FAILURE",
            f"[FAIL] Unhandled error during remote execution: {exc}",
            stderr=True,
        )
    finally:
        remaining = _stop_and_verify_session(session_name)
        status_payload["active_sessions_after_stop"] = remaining
        _write_status_json(args.status_json, status_payload)


if __name__ == "__main__":
    raise SystemExit(main())
