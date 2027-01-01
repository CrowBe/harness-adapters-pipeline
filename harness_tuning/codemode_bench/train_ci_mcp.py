#!/usr/bin/env python3
"""
Deterministic, stdlib-only stdio MCP server (`ci_hub`) used EXCLUSIVELY in the `train` split
to give multi-namespace generalization across distinct MCP schemas (never used in `eval`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PIPELINES: list[dict[str, Any]] = [
    {"id": "pipe-web", "repo": "frontend-app", "branch": "main", "owner": "web-ui", "avg_duration_s": 145},
    {"id": "pipe-api", "repo": "core-api", "branch": "main", "owner": "backend", "avg_duration_s": 210},
    {"id": "pipe-ml", "repo": "trainer-kit", "branch": "main", "owner": "ml-infra", "avg_duration_s": 480},
    {"id": "pipe-sdk", "repo": "ts-sdk", "branch": "main", "owner": "devex", "avg_duration_s": 95},
]

RUNS: list[dict[str, Any]] = [
    {"run_id": "run-101", "pipeline_id": "pipe-web", "status": "passed", "duration_s": 138, "failed_tests": []},
    {"run_id": "run-102", "pipeline_id": "pipe-web", "status": "failed", "duration_s": 162, "failed_tests": ["test_modal_focus", "test_dark_theme"]},
    {"run_id": "run-103", "pipeline_id": "pipe-web", "status": "failed", "duration_s": 159, "failed_tests": ["test_modal_focus"]},
    {"run_id": "run-104", "pipeline_id": "pipe-api", "status": "failed", "duration_s": 244, "failed_tests": ["test_rate_limit", "test_jwt_refresh"]},
    {"run_id": "run-105", "pipeline_id": "pipe-api", "status": "passed", "duration_s": 205, "failed_tests": []},
    {"run_id": "run-106", "pipeline_id": "pipe-api", "status": "failed", "duration_s": 231, "failed_tests": ["test_rate_limit"]},
    {"run_id": "run-107", "pipeline_id": "pipe-ml", "status": "passed", "duration_s": 465, "failed_tests": []},
    {"run_id": "run-108", "pipeline_id": "pipe-ml", "status": "failed", "duration_s": 512, "failed_tests": ["test_lora_mask", "test_gguf_export"]},
    {"run_id": "run-109", "pipeline_id": "pipe-sdk", "status": "passed", "duration_s": 92, "failed_tests": []},
]

ARTIFACTS: dict[str, list[dict[str, Any]]] = {
    "run-102": [{"name": "junit.xml", "bytes": 48200}, {"name": "screenshots.tar.gz", "bytes": 2450000}],
    "run-104": [{"name": "junit.xml", "bytes": 91300}, {"name": "server.log", "bytes": 820000}],
    "run-106": [{"name": "junit.xml", "bytes": 62100}],
    "run-108": [{"name": "junit.xml", "bytes": 33400}, {"name": "profile.json", "bytes": 1240000}],
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_pipelines",
        "description": "List CI pipelines with repo, branch, owner, and average duration.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_runs",
        "description": "List CI runs optionally filtered by pipeline_id or status (passed|failed).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pipeline_id": {"type": "string"},
                "status": {"type": "string", "enum": ["passed", "failed"]},
            },
        },
    },
    {
        "name": "get_run_artifacts",
        "description": "List build artifacts (name and byte size) for a run_id.",
        "inputSchema": {
            "type": "object",
            "required": ["run_id"],
            "properties": {"run_id": {"type": "string"}},
        },
    },
    {
        "name": "quarantine_test",
        "description": "Mark a flaky test name as quarantined for a pipeline with a reason.",
        "inputSchema": {
            "type": "object",
            "required": ["pipeline_id", "test_name", "reason"],
            "properties": {
                "pipeline_id": {"type": "string"},
                "test_name": {"type": "string"},
                "reason": {"type": "string"},
            },
        },
    },
]


class CiState:
    def __init__(self, state_path: Path | None) -> None:
        self.state_path = state_path
        if state_path and state_path.exists():
            self.data = json.loads(state_path.read_text(encoding="utf-8"))
        else:
            self.data = {"quarantined": []}
        self._save()

    def _save(self) -> None:
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        def ok(payload: Any) -> dict[str, Any]:
            return {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "structuredContent": payload if isinstance(payload, dict) else {"items": payload},
            }

        def err(msg: str) -> dict[str, Any]:
            return {"isError": True, "content": [{"type": "text", "text": msg}]}

        if name == "list_pipelines":
            return ok({"count": len(PIPELINES), "pipelines": PIPELINES})
        if name == "list_runs":
            out = list(RUNS)
            if args.get("pipeline_id"):
                out = [r for r in out if r["pipeline_id"] == args["pipeline_id"]]
            if args.get("status"):
                out = [r for r in out if r["status"] == args["status"]]
            return ok({"count": len(out), "runs": out})
        if name == "get_run_artifacts":
            rid = str(args.get("run_id", ""))
            if not any(r["run_id"] == rid for r in RUNS):
                return err(f"Unknown run_id: {rid}")
            arts = ARTIFACTS.get(rid, [])
            return ok({"run_id": rid, "count": len(arts), "artifacts": arts})
        if name == "quarantine_test":
            pid = str(args.get("pipeline_id", ""))
            tname = str(args.get("test_name", "")).strip()
            reason = str(args.get("reason", "")).strip()
            if not any(p["id"] == pid for p in PIPELINES):
                return err(f"Unknown pipeline_id: {pid}")
            if not tname or not reason:
                return err("test_name and reason are required")
            rec = {"pipeline_id": pid, "test_name": tname, "reason": reason}
            self.data["quarantined"].append(rec)
            self._save()
            return ok({"quarantined": True, "record": rec})
        return err(f"Unknown tool: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Training-only CI Hub stdio MCP server")
    parser.add_argument("--state-file", default=None)
    args = parser.parse_args()
    state = CiState(Path(args.state_file) if args.state_file else None)

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        method = req.get("method")
        req_id = req.get("id")
        if method == "notifications/initialized" or req_id is None:
            continue
        if method == "initialize":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "ci-hub-mcp", "version": "0.1.0"},
                    "instructions": "CI Hub manages build pipelines, runs, test failures, artifacts, and flaky-test quarantine.",
                },
            }
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
        elif method == "tools/call":
            params = req.get("params") or {}
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": state.call_tool(str(params.get("name", "")), params.get("arguments") or {}),
            }
        else:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
