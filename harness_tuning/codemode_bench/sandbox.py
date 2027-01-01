"""Isolated per-task sandbox manager (ephemeral repo snapshot, personal-kb, localmaxxing, ops_tracker, pi agent-dir)."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEV_ROOT = Path("/home/crowbe/Development")
LOCALMAXXING_DIR = DEV_ROOT / "localmaxxing"
PERSONAL_KB_CLI = DEV_ROOT / "personal-kb-mcp" / "dist" / "cli.js"
HARNESS_TUNING_ROOT = Path(__file__).resolve().parent.parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _snapshot_repo(repo_name: str, dest: Path) -> Path:
    """Create an isolated copy of a local repo at HEAD (never touching source working tree)."""
    src = DEV_ROOT / repo_name
    if not src.exists():
        raise FileNotFoundError(f"Local repository not found: {src}")
    dest.mkdir(parents=True, exist_ok=True)
    # Use `git archive HEAD` for a fast, clean snapshot without .git locks
    git_dir = src / ".git"
    if git_dir.exists():
        tar_proc = subprocess.Popen(
            ["git", "-C", str(src), "archive", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        untar = subprocess.run(
            ["tar", "-x", "-C", str(dest)],
            stdin=tar_proc.stdout,
            capture_output=True,
            check=False,
        )
        tar_proc.wait(timeout=30)
        if untar.returncode != 0:
            raise RuntimeError(f"git archive/untar failed for {repo_name}: {untar.stderr.decode()}")
    else:
        shutil.copytree(
            src,
            dest,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".git", "node_modules", ".venv", "__pycache__", "dist", "results"),
        )

    # Read-only symlink for node_modules / .venv so repo unit tests run fast without copying 500MB
    for dep_name in ("node_modules", ".venv"):
        src_dep = src / dep_name
        dst_dep = dest / dep_name
        if src_dep.exists() and not dst_dep.exists():
            os.symlink(src_dep, dst_dep)
    # Also symlink workspace nested node_modules for pnpm monorepos (e.g. localmaxxing/apps/mcp/node_modules)
    for sub in ("apps/mcp/node_modules", "packages/core/node_modules"):
        src_sub = src / sub
        dst_sub = dest / sub
        if src_sub.exists() and dst_sub.parent.exists() and not dst_sub.exists():
            os.symlink(src_sub, dst_sub)

    return dest


@dataclass
class SandboxHandle:
    root: Path
    workspace: Path
    agent_dir: Path
    session_dir: Path
    kb_dir: Path | None = None
    kb_port: int | None = None
    kb_token: str | None = None
    kb_proc: subprocess.Popen | None = None
    ops_state_path: Path | None = None
    ci_state_path: Path | None = None
    mcp_namespaces: list[dict[str, str]] = field(default_factory=list)
    _tmpdir: tempfile.TemporaryDirectory | None = None

    def query_kb_entries(self, status: str = "all") -> list[dict[str, Any]]:
        if not self.kb_dir:
            return []
        proc = subprocess.run(
            [
                "node",
                str(PERSONAL_KB_CLI),
                "list",
                "--home",
                str(self.kb_dir),
                "--status",
                status,
                "--limit",
                "100",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"personal-kb list failed: {proc.stderr}")
        data = json.loads(proc.stdout)
        return data if isinstance(data, list) else data.get("entries", data.get("results", []))

    def read_ops_state(self) -> dict[str, Any]:
        if not self.ops_state_path or not self.ops_state_path.exists():
            return {}
        return json.loads(self.ops_state_path.read_text(encoding="utf-8"))

    def read_ci_state(self) -> dict[str, Any]:
        if not self.ci_state_path or not self.ci_state_path.exists():
            return {}
        return json.loads(self.ci_state_path.read_text(encoding="utf-8"))

    def close(self) -> None:
        if self.kb_proc is not None:
            try:
                self.kb_proc.terminate()
                self.kb_proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                self.kb_proc.kill()
            self.kb_proc = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


def provision_sandbox(
    *,
    repo_name: str | None,
    mcps: list[str],
    kb_seed_entries: list[dict[str, Any]] | None = None,
    extra_files: dict[str, str] | None = None,
    provider_config: dict[str, Any] | None = None,
    codemode_mode: str = "on",
    link_user_auth: bool = False,
) -> SandboxHandle:
    """Provision an isolated task sandbox with selected local MCPs and optional repo snapshot."""
    tmpdir = tempfile.TemporaryDirectory(prefix="pi-cm-bench-")
    root = Path(tmpdir.name)
    workspace = root / "work"
    agent_dir = root / "agent"
    session_dir = root / "sessions"
    workspace.mkdir(parents=True)
    agent_dir.mkdir(parents=True)
    session_dir.mkdir(parents=True)

    handle = SandboxHandle(
        root=root,
        workspace=workspace,
        agent_dir=agent_dir,
        session_dir=session_dir,
        _tmpdir=tmpdir,
    )

    try:
        if repo_name:
            _snapshot_repo(repo_name, workspace)

        for rel_path, content in (extra_files or {}).items():
            fpath = workspace / rel_path
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")

        mcp_servers: dict[str, Any] = {}
        namespaces: list[dict[str, str]] = []

        if "personal_kb" in mcps:
            kb_dir = root / "kb"
            kb_dir.mkdir(parents=True)
            for entry in kb_seed_entries or []:
                cmd = [
                    "node",
                    str(PERSONAL_KB_CLI),
                    "remember",
                    "--home",
                    str(kb_dir),
                    "--title",
                    str(entry["title"]),
                    "--content",
                    str(entry["content"]),
                    "--category",
                    str(entry.get("category", "note")),
                ]
                if entry.get("key"):
                    cmd.extend(["--key", str(entry["key"])])
                if entry.get("tags"):
                    cmd.extend(["--tags", ",".join(entry["tags"])])
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
                if res.returncode != 0:
                    raise RuntimeError(f"Failed to seed personal_kb entry: {res.stderr or res.stdout}")

            port = _free_port()
            kb_proc = subprocess.Popen(
                [
                    "node",
                    str(PERSONAL_KB_CLI),
                    "start",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--home",
                    str(kb_dir),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            handle.kb_dir = kb_dir
            handle.kb_port = port
            handle.kb_proc = kb_proc

            ready = False
            for _ in range(50):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except Exception:  # noqa: BLE001
                    time.sleep(0.12)
            if not ready:
                raise RuntimeError("Ephemeral personal-kb-mcp failed to become healthy")

            token = (kb_dir / "auth-token").read_text(encoding="utf-8").strip()
            handle.kb_token = token
            desc = "Local SQLite FTS5 personal knowledge base (kb_search, kb_get, kb_remember, kb_forget, kb_summary)."
            mcp_servers["personal_kb"] = {
                "url": f"http://127.0.0.1:{port}/mcp",
                "headers": {"Authorization": f"Bearer {token}"},
                "exposure": "codemode",
                "description": desc,
            }
            namespaces.append({"name": "mcp__personal_kb", "description": desc})

        if "localmaxxing" in mcps:
            desc = "Local AI hardware, model, VRAM, quantization, stack recommendation, and cloud break-even knowledge base."
            mcp_servers["localmaxxing"] = {
                "command": "node",
                "args": [str(LOCALMAXXING_DIR / "apps/mcp/dist/stdio.js")],
                "cwd": str(LOCALMAXXING_DIR),
                "exposure": "codemode",
                "description": desc,
            }
            namespaces.append({"name": "mcp__localmaxxing", "description": desc})

        if "ops_tracker" in mcps:
            ops_state = root / "ops_state.json"
            handle.ops_state_path = ops_state
            desc = "Operations tracker for production services, latency/error metrics, incidents, logs, deploys, and postmortems."
            mcp_servers["ops_tracker"] = {
                "command": sys.executable,
                "args": [
                    str(HARNESS_TUNING_ROOT / "harness_tuning/codemode_bench/heldout_ops_mcp.py"),
                    "--state-file",
                    str(ops_state),
                ],
                "exposure": "codemode",
                "description": desc,
            }
            namespaces.append({"name": "mcp__ops_tracker", "description": desc})

        if "ci_hub" in mcps:
            ci_state = root / "ci_state.json"
            handle.ci_state_path = ci_state
            desc = "CI Hub for listing pipelines, build runs, failed test lists, artifacts, and quarantining flaky tests."
            mcp_servers["ci_hub"] = {
                "command": sys.executable,
                "args": [
                    str(HARNESS_TUNING_ROOT / "harness_tuning/codemode_bench/train_ci_mcp.py"),
                    "--state-file",
                    str(ci_state),
                ],
                "exposure": "codemode",
                "description": desc,
            }
            namespaces.append({"name": "mcp__ci_hub", "description": desc})

        handle.mcp_namespaces = namespaces

        settings: dict[str, Any] = {
            "quietStartup": True,
            "codemode": {"mode": codemode_mode},
        }
        (agent_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

        if mcp_servers:
            (agent_dir / "mcp.json").write_text(
                json.dumps({"mcpServers": mcp_servers}, indent=2),
                encoding="utf-8",
            )

        if provider_config:
            (agent_dir / "models.json").write_text(
                json.dumps(provider_config, indent=2),
                encoding="utf-8",
            )

        if link_user_auth:
            user_auth = Path.home() / ".pi" / "agent" / "auth.json"
            if user_auth.exists():
                os.symlink(user_auth, agent_dir / "auth.json")

        return handle
    except Exception:
        handle.close()
        raise
