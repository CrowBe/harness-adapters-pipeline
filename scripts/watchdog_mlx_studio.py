#!/usr/bin/env python3
"""
Lightweight health server + remote watchdog for Muse Glimmer 1.5 MLX training on Mac Studio.

Two modes:
  1. `--serve` (runs on Mac Studio, bound to Thunderbolt link-local IP `169.254.188.150:8009`):
     Exposes read-only `GET /status` JSON inspecting PID liveness, log freshness, latest step,
     Metal warning count, and `trainer_state.json`. Zero GPU usage.
  2. `--watch-url http://169.254.188.150:8009/status` (runs on Linux workstation):
     Polls the health endpoint periodically and POSTs immediately to a webhook URL read from
     `--webhook-file` (chmod 600) on crash, stall, repeated unreachability, or completion.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

STEP_RE = re.compile(r"^\[step\s+(\d+)/(\d+)\].*")
EVAL_RE = re.compile(r"^\[eval\]\s+step=(\d+)\s+val_loss=([0-9.]+).*")
MB_RE = re.compile(r"^\s*\[mb\]\s+step=(\d+)\s+mb=(\d+)/(\d+).*")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def inspect_local_run(
    pid_file: Path,
    log_file: Path,
    state_file: Path,
    stall_minutes: float = 35.0,
) -> dict[str, Any]:
    now = time.time()
    pid = 0
    if pid_file.is_file():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except ValueError:
            pid = 0
    alive = _pid_alive(pid)

    log_exists = log_file.is_file()
    log_size = log_file.stat().st_size if log_exists else 0
    log_mtime = log_file.stat().st_mtime if log_exists else 0.0
    log_age_sec = round(now - log_mtime, 1) if log_exists else -1.0

    lines: list[str] = []
    if log_exists:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()

    done = any("[DONE]" in ln for ln in lines[-30:])
    has_traceback = any("Traceback (most recent call last):" in ln for ln in lines[-40:])
    metal_warnings = sum(1 for ln in lines if "Metal interactivity watchdog" in ln)

    last_step_line = ""
    last_eval_line = ""
    last_mb_line = ""
    for ln in reversed(lines):
        if not last_step_line and STEP_RE.match(ln):
            last_step_line = ln
        if not last_eval_line and EVAL_RE.match(ln):
            last_eval_line = ln
        if not last_mb_line and MB_RE.match(ln):
            last_mb_line = ln
        if last_step_line and last_eval_line and last_mb_line:
            break

    trainer_state: dict[str, Any] | None = None
    if state_file.is_file():
        try:
            trainer_state = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            trainer_state = None

    if done:
        state = "done"
    elif not alive:
        state = "crashed"
    elif log_exists and log_age_sec > stall_minutes * 60.0:
        state = "stalled"
    else:
        state = "running"

    return {
        "state": state,
        "checked_at_epoch": round(now, 1),
        "pid": pid,
        "pid_alive": alive,
        "log_size_bytes": log_size,
        "log_age_sec": log_age_sec,
        "done": done,
        "has_traceback": has_traceback,
        "metal_warnings": metal_warnings,
        "last_step_line": last_step_line,
        "last_eval_line": last_eval_line,
        "last_mb_line": last_mb_line,
        "trainer_state": trainer_state,
        "tail": lines[-25:],
    }


def serve_status(host: str, port: int, pid_file: Path, log_file: Path, state_file: Path, stall_minutes: float) -> int:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path not in ("/", "/status", "/health"):
                self.send_response(404)
                self.end_headers()
                return
            payload = inspect_local_run(pid_file, log_file, state_file, stall_minutes=stall_minutes)
            body = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer((host, port), Handler)

    def _handle_sig(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sig)
    print(f"[watchdog-server] Listening on http://{host}:{port}/status (pid_file={pid_file})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _post_webhook(webhook_url: str, payload: dict[str, Any]) -> bool:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "harness-tuning-watchdog/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            print(f"[watchdog] Webhook POST -> HTTP {resp.status}", flush=True)
            return 200 <= resp.status < 300
    except Exception as exc:  # noqa: BLE001
        print(f"[watchdog] Webhook POST failed: {exc}", file=sys.stderr, flush=True)
        return False


def watch_remote(
    watch_url: str,
    webhook_file: Path,
    poll_seconds: int,
    max_unreachable: int,
    cooldown_seconds: int,
) -> int:
    webhook_url = webhook_file.read_text(encoding="utf-8").strip()
    if not webhook_url:
        print(f"[FAIL] Empty webhook file: {webhook_file}", file=sys.stderr)
        return 1

    print(
        f"[watchdog] Watching {watch_url} every {poll_seconds}s (max_unreachable={max_unreachable})",
        flush=True,
    )
    consecutive_unreachable = 0
    last_alert_time: dict[str, float] = {}

    while True:
        now = time.time()
        try:
            with urllib.request.urlopen(watch_url, timeout=15) as resp:
                status = json.loads(resp.read().decode("utf-8"))
            consecutive_unreachable = 0
        except Exception as exc:  # noqa: BLE001
            consecutive_unreachable += 1
            print(
                f"[watchdog] Poll failed ({consecutive_unreachable}/{max_unreachable}): {exc}",
                flush=True,
            )
            if consecutive_unreachable >= max_unreachable:
                last_t = last_alert_time.get("unreachable", 0.0)
                if now - last_t >= cooldown_seconds:
                    _post_webhook(
                        webhook_url,
                        {
                            "event": "unreachable",
                            "watch_url": watch_url,
                            "consecutive_failures": consecutive_unreachable,
                            "error": str(exc),
                        },
                    )
                    last_alert_time["unreachable"] = now
            time.sleep(poll_seconds)
            continue

        state = status.get("state", "unknown")
        print(
            f"[watchdog] state={state} pid={status.get('pid')} alive={status.get('pid_alive')} "
            f"log_age={status.get('log_age_sec')}s metal_warns={status.get('metal_warnings')} "
            f"step={status.get('last_step_line') or status.get('last_mb_line')}",
            flush=True,
        )

        if state == "done":
            _post_webhook(
                webhook_url,
                {
                    "event": "done",
                    "last_step_line": status.get("last_step_line"),
                    "last_eval_line": status.get("last_eval_line"),
                    "metal_warnings": status.get("metal_warnings"),
                    "tail": status.get("tail", [])[-15:],
                },
            )
            print("[watchdog] Training completed; exiting cleanly.", flush=True)
            return 0

        if state in ("crashed", "stalled"):
            last_t = last_alert_time.get(state, 0.0)
            if now - last_t >= cooldown_seconds:
                _post_webhook(
                    webhook_url,
                    {
                        "event": state,
                        "pid": status.get("pid"),
                        "pid_alive": status.get("pid_alive"),
                        "log_age_sec": status.get("log_age_sec"),
                        "has_traceback": status.get("has_traceback"),
                        "metal_warnings": status.get("metal_warnings"),
                        "last_step_line": status.get("last_step_line"),
                        "trainer_state": status.get("trainer_state"),
                        "tail": status.get("tail", [])[-20:],
                    },
                )
                last_alert_time[state] = now
            if state == "crashed":
                print("[watchdog] Crash alert delivered; exiting watchdog.", flush=True)
                return 2

        time.sleep(poll_seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description="Health server & alert watchdog for Mac Studio MLX runs.")
    parser.add_argument("--serve", action="store_true", help="Run read-only HTTP status server on Mac Studio.")
    parser.add_argument("--host", default="169.254.188.150")
    parser.add_argument("--port", type=int, default=8009)
    parser.add_argument("--pid-file", default="/Users/niki/models/muse-glimmer-1.5-v2-work/r02_mlx_train.pid")
    parser.add_argument("--log-file", default="/Users/niki/models/muse-glimmer-1.5-v2-work/r02_mlx_train.log")
    parser.add_argument("--state-file", default="/Users/niki/models/muse-glimmer-1.5-v2-work/r02_mlx/trainer_state.json")
    parser.add_argument("--stall-minutes", type=float, default=35.0)
    parser.add_argument("--watch-url", default=None, help="Poll remote /status URL and POST alerts to webhook.")
    parser.add_argument("--webhook-file", default="/tmp/r02_mlx_webhook_url")
    parser.add_argument("--poll-seconds", type=int, default=180)
    parser.add_argument("--max-unreachable", type=int, default=3)
    parser.add_argument("--cooldown-seconds", type=int, default=1800)
    args = parser.parse_args()

    if args.serve:
        return serve_status(
            host=args.host,
            port=args.port,
            pid_file=Path(args.pid_file),
            log_file=Path(args.log_file),
            state_file=Path(args.state_file),
            stall_minutes=args.stall_minutes,
        )
    if args.watch_url:
        return watch_remote(
            watch_url=args.watch_url,
            webhook_file=Path(args.webhook_file),
            poll_seconds=args.poll_seconds,
            max_unreachable=args.max_unreachable,
            cooldown_seconds=args.cooldown_seconds,
        )
    print("Specify either --serve or --watch-url.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
