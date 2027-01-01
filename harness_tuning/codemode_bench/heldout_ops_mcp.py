#!/usr/bin/env python3
"""
Deterministic, stdlib-only stdio MCP server (`ops_tracker`) used EXCLUSIVELY as an unseen
MCP namespace in the held-out evaluation split to measure true codemode generalization.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_SERVICES: list[dict[str, Any]] = [
    {
        "id": "svc-auth",
        "name": "Auth Gateway",
        "env": "prod",
        "owner": "platform-sec",
        "latency_p95_ms": 42,
        "error_rate": 0.002,
        "status": "healthy",
        "deps": ["svc-redis", "svc-pg-core"],
    },
    {
        "id": "svc-billing",
        "name": "Billing Worker",
        "env": "prod",
        "owner": "payments",
        "latency_p95_ms": 810,
        "error_rate": 0.087,
        "status": "degraded",
        "deps": ["svc-pg-core", "svc-ledger"],
    },
    {
        "id": "svc-ledger",
        "name": "Ledger API",
        "env": "prod",
        "owner": "payments",
        "latency_p95_ms": 620,
        "error_rate": 0.064,
        "status": "degraded",
        "deps": ["svc-pg-core"],
    },
    {
        "id": "svc-search",
        "name": "Search Indexer",
        "env": "prod",
        "owner": "discovery",
        "latency_p95_ms": 115,
        "error_rate": 0.004,
        "status": "healthy",
        "deps": ["svc-redis"],
    },
    {
        "id": "svc-notify",
        "name": "Notification Fanout",
        "env": "prod",
        "owner": "comms",
        "latency_p95_ms": 195,
        "error_rate": 0.011,
        "status": "healthy",
        "deps": ["svc-redis", "svc-billing"],
    },
    {
        "id": "svc-pg-core",
        "name": "Core Postgres Proxy",
        "env": "prod",
        "owner": "data-infra",
        "latency_p95_ms": 340,
        "error_rate": 0.041,
        "status": "degraded",
        "deps": [],
    },
    {
        "id": "svc-redis",
        "name": "Shared Redis Cache",
        "env": "prod",
        "owner": "data-infra",
        "latency_p95_ms": 6,
        "error_rate": 0.0,
        "status": "healthy",
        "deps": [],
    },
    {
        "id": "svc-stage-api",
        "name": "Staging API",
        "env": "staging",
        "owner": "platform-sec",
        "latency_p95_ms": 55,
        "error_rate": 0.005,
        "status": "healthy",
        "deps": ["svc-redis"],
    },
]

DEFAULT_INCIDENTS: list[dict[str, Any]] = [
    {
        "id": "INC-401",
        "service_id": "svc-billing",
        "severity": "sev1",
        "status": "open",
        "started_at": "2026-12-30T14:12:00Z",
        "summary": "Invoice settlement retries spiking with connection pool exhaustion",
    },
    {
        "id": "INC-402",
        "service_id": "svc-ledger",
        "severity": "sev1",
        "status": "open",
        "started_at": "2026-12-30T14:14:00Z",
        "summary": "Write timeouts against Core Postgres Proxy",
    },
    {
        "id": "INC-403",
        "service_id": "svc-pg-core",
        "severity": "sev1",
        "status": "open",
        "started_at": "2026-12-30T14:10:00Z",
        "summary": "PgBouncer max_client_conn saturation following deploy dpl-908",
    },
    {
        "id": "INC-399",
        "service_id": "svc-search",
        "severity": "sev3",
        "status": "resolved",
        "started_at": "2026-12-28T09:00:00Z",
        "summary": "Brief shard rebalance lag",
    },
]

DEFAULT_DEPLOYS: list[dict[str, Any]] = [
    {
        "id": "dpl-908",
        "service_id": "svc-pg-core",
        "commit": "8f3c21a",
        "deployed_at": "2026-12-30T14:05:00Z",
        "author": "alex",
        "summary": "Lowered default_pool_size from 200 to 25 during config cleanup",
        "status": "completed",
    },
    {
        "id": "dpl-907",
        "service_id": "svc-billing",
        "commit": "4b1d99e",
        "deployed_at": "2026-12-29T18:30:00Z",
        "author": "priya",
        "summary": "Added idempotency key header to webhook emitter",
        "status": "completed",
    },
    {
        "id": "dpl-906",
        "service_id": "svc-auth",
        "commit": "2c9a11f",
        "deployed_at": "2026-12-29T11:00:00Z",
        "author": "sam",
        "summary": "Rotated JWT signing keyset",
        "status": "completed",
    },
]


def _make_logs(incident_id: str) -> list[dict[str, Any]]:
    base = []
    for i in range(28):
        level = "INFO" if i % 4 != 0 else "WARN"
        base.append(
            {
                "seq": i + 1,
                "ts": f"2026-12-30T14:{10 + (i // 6):02d}:{(i % 6) * 10:02d}Z",
                "level": level,
                "msg": f"heartbeat pool_check worker={i % 4} queue_depth={5 + i}",
            }
        )
    if incident_id == "INC-403":
        base.extend(
            [
                {
                    "seq": 29,
                    "ts": "2026-12-30T14:05:12Z",
                    "level": "INFO",
                    "msg": "config_reload deploy=dpl-908 default_pool_size=25 prev=200",
                },
                {
                    "seq": 30,
                    "ts": "2026-12-30T14:10:03Z",
                    "level": "ERROR",
                    "msg": "pgbouncer: no more connections allowed (max_client_conn=25) blocking svc-billing,svc-ledger",
                },
                {
                    "seq": 31,
                    "ts": "2026-12-30T14:11:45Z",
                    "level": "ERROR",
                    "msg": "wait_queue_timeout count=142 upstream=svc-pg-core",
                },
            ]
        )
    elif incident_id == "INC-401":
        base.append(
            {
                "seq": 29,
                "ts": "2026-12-30T14:12:04Z",
                "level": "ERROR",
                "msg": "downstream_error target=svc-pg-core code=POOL_EXHAUSTED retry=3",
            }
        )
    elif incident_id == "INC-402":
        base.append(
            {
                "seq": 29,
                "ts": "2026-12-30T14:14:09Z",
                "level": "ERROR",
                "msg": "write_timeout target=svc-pg-core wait_ms=5002",
            }
        )
    return base


TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_services",
        "description": "List monitored services with latency, error_rate, status, owner, and dependency IDs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "env": {"type": "string", "description": "Optional environment filter (prod or staging)."},
                "status": {"type": "string", "description": "Optional status filter (healthy or degraded)."},
            },
        },
    },
    {
        "name": "get_service_metrics",
        "description": "Return hourly latency_p95_ms and error_rate time series for one service_id.",
        "inputSchema": {
            "type": "object",
            "required": ["service_id"],
            "properties": {
                "service_id": {"type": "string", "description": "Service ID such as svc-billing."},
            },
        },
    },
    {
        "name": "list_incidents",
        "description": "List operational incidents with optional severity and status filters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "severity": {"type": "string", "description": "sev1, sev2, or sev3"},
                "status": {"type": "string", "description": "open, mitigated, or resolved"},
            },
        },
    },
    {
        "name": "get_incident_logs",
        "description": "Fetch raw log lines for an incident_id (may contain many INFO/WARN lines).",
        "inputSchema": {
            "type": "object",
            "required": ["incident_id"],
            "properties": {
                "incident_id": {"type": "string", "description": "Incident ID such as INC-403."},
            },
        },
    },
    {
        "name": "list_deploys",
        "description": "List recent deployments, optionally filtered by service_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "service_id": {"type": "string", "description": "Optional service ID filter."},
            },
        },
    },
    {
        "name": "create_postmortem",
        "description": "Persist a structured postmortem for an incident.",
        "inputSchema": {
            "type": "object",
            "required": ["incident_id", "root_cause", "action_items", "owner"],
            "properties": {
                "incident_id": {"type": "string"},
                "root_cause": {"type": "string"},
                "action_items": {"type": "array", "items": {"type": "string"}},
                "owner": {"type": "string"},
            },
        },
    },
    {
        "name": "update_incident_status",
        "description": "Update an incident's status (open, mitigated, resolved) with a resolution note.",
        "inputSchema": {
            "type": "object",
            "required": ["incident_id", "status", "note"],
            "properties": {
                "incident_id": {"type": "string"},
                "status": {"type": "string", "enum": ["open", "mitigated", "resolved"]},
                "note": {"type": "string"},
            },
        },
    },
]


class OpsState:
    def __init__(self, state_path: Path | None) -> None:
        self.state_path = state_path
        if state_path and state_path.exists():
            data = json.loads(state_path.read_text(encoding="utf-8"))
        else:
            data = {
                "services": DEFAULT_SERVICES,
                "incidents": [dict(x) for x in DEFAULT_INCIDENTS],
                "deploys": DEFAULT_DEPLOYS,
                "postmortems": [],
            }
        self.data = data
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

        if name == "list_services":
            out = list(self.data["services"])
            if args.get("env"):
                out = [s for s in out if s["env"] == args["env"]]
            if args.get("status"):
                out = [s for s in out if s["status"] == args["status"]]
            return ok({"count": len(out), "services": out})

        if name == "get_service_metrics":
            sid = args.get("service_id")
            svc = next((s for s in self.data["services"] if s["id"] == sid), None)
            if not svc:
                return err(f"Unknown service_id: {sid}")
            base_lat = svc["latency_p95_ms"]
            base_err = svc["error_rate"]
            series = [
                {
                    "hour": f"2026-12-30T{9 + i:02d}:00Z",
                    "latency_p95_ms": round(base_lat * (0.25 if i < 5 else 1.0), 1),
                    "error_rate": round(base_err * (0.05 if i < 5 else 1.0), 4),
                }
                for i in range(6)
            ]
            return ok({"service_id": sid, "owner": svc["owner"], "series": series})

        if name == "list_incidents":
            out = list(self.data["incidents"])
            if args.get("severity"):
                out = [x for x in out if x["severity"] == args["severity"]]
            if args.get("status"):
                out = [x for x in out if x["status"] == args["status"]]
            return ok({"count": len(out), "incidents": out})

        if name == "get_incident_logs":
            iid = args.get("incident_id")
            inc = next((x for x in self.data["incidents"] if x["id"] == iid), None)
            if not inc:
                return err(f"Unknown incident_id: {iid}")
            logs = _make_logs(iid)
            return ok({"incident_id": iid, "count": len(logs), "logs": logs})

        if name == "list_deploys":
            out = list(self.data["deploys"])
            if args.get("service_id"):
                out = [d for d in out if d["service_id"] == args["service_id"]]
            return ok({"count": len(out), "deploys": out})

        if name == "create_postmortem":
            iid = args.get("incident_id")
            if not any(x["id"] == iid for x in self.data["incidents"]):
                return err(f"Unknown incident_id: {iid}")
            pm = {
                "incident_id": str(iid),
                "root_cause": str(args.get("root_cause", "")).strip(),
                "action_items": [str(a) for a in (args.get("action_items") or [])],
                "owner": str(args.get("owner", "")).strip(),
            }
            if not pm["root_cause"] or not pm["action_items"] or not pm["owner"]:
                return err("root_cause, non-empty action_items, and owner are required")
            self.data["postmortems"].append(pm)
            self._save()
            return ok({"created": True, "postmortem": pm})

        if name == "update_incident_status":
            iid = args.get("incident_id")
            status = args.get("status")
            note = str(args.get("note", "")).strip()
            inc = next((x for x in self.data["incidents"] if x["id"] == iid), None)
            if not inc:
                return err(f"Unknown incident_id: {iid}")
            if status not in ("open", "mitigated", "resolved"):
                return err(f"Invalid status: {status}")
            inc["status"] = status
            inc["resolution_note"] = note
            self._save()
            return ok({"updated": True, "incident": inc})

        return err(f"Unknown tool: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Held-out Ops Tracker stdio MCP server")
    parser.add_argument("--state-file", default=None, help="Optional JSON state file for mutations")
    args = parser.parse_args()
    state = OpsState(Path(args.state_file) if args.state_file else None)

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
                    "serverInfo": {"name": "ops-tracker-mcp", "version": "0.1.0"},
                    "instructions": (
                        "Ops Tracker tracks production services, incidents, deployments, logs, and postmortems. "
                        "Inspect services and incidents before mutating status or filing postmortems."
                    ),
                },
            }
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
        elif method == "tools/call":
            params = req.get("params") or {}
            result = state.call_tool(str(params.get("name", "")), params.get("arguments") or {})
            resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
