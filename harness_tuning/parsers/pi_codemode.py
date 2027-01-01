"""Trace parser for `pi` v3 session JSONL logs with built-in QuickJS `codemode` enabled."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from harness_tuning.parsers.base import (
    NormalizedTrajectory,
    apply_reasoning_policy,
    truncate_tool_output,
)
from harness_tuning.parsers.pi import (
    PiTraceParser,
    _extract_text_from_blocks,
    _reconstruct_active_branch,
)

_API_CALL_RE = re.compile(r"\b(?:api|searchTools|describeTool|describeNamespace)\s*\(")
_PARALLEL_RE = re.compile(r"\bPromise\.(?:all|allSettled)\s*\(")
_STORE_LOAD_RE = re.compile(r"\b(?:store|load)\s*\(")
_NODE_FORBIDDEN_RE = re.compile(
    r"\b(?:require\s*\(|process\.|setTimeout\s*\(|setInterval\s*\(|fetch\s*\(|import\s+.*from\s+['\"](?:fs|path|node:))"
)
_DIRECT_HIDDEN_ERR = "is not available as a direct tool call"


def analyze_codemode_messages(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute codemode execution & discipline metrics over normalized OpenAI messages."""
    codemode_calls = 0
    direct_calls = 0
    api_discovery_calls = 0
    parallel_calls = 0
    store_load_calls = 0
    node_api_violations = 0
    sandbox_errors = 0
    direct_hidden_tool_violations = 0
    fenced_code_violations = 0

    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", tc)
                name = str(fn.get("name") or "")
                args = fn.get("arguments") or {}
                if name == "codemode":
                    codemode_calls += 1
                    code = str(args.get("code") or "") if isinstance(args, dict) else ""
                    if _API_CALL_RE.search(code):
                        api_discovery_calls += 1
                    if _PARALLEL_RE.search(code):
                        parallel_calls += 1
                    if _STORE_LOAD_RE.search(code):
                        store_load_calls += 1
                    if _NODE_FORBIDDEN_RE.search(code):
                        node_api_violations += 1
                    if code.lstrip().startswith("```"):
                        fenced_code_violations += 1
                elif name:
                    direct_calls += 1
        elif role == "tool":
            tname = str(msg.get("name") or "")
            content = str(msg.get("content") or "")
            if _DIRECT_HIDDEN_ERR in content:
                direct_hidden_tool_violations += 1
            if tname == "codemode" and (
                "Script failed" in content or "[tool:codemode error]" in content
            ):
                sandbox_errors += 1

    return {
        "codemode_calls": codemode_calls,
        "direct_calls": direct_calls,
        "api_discovery_calls": api_discovery_calls,
        "parallel_calls": parallel_calls,
        "store_load_calls": store_load_calls,
        "node_api_violations": node_api_violations,
        "fenced_code_violations": fenced_code_violations,
        "sandbox_errors": sandbox_errors,
        "direct_hidden_tool_violations": direct_hidden_tool_violations,
    }


def _format_namespace_section(namespaces: list[dict[str, str]]) -> str:
    if not namespaces:
        return ""
    lines = [
        "",
        "## Codemode namespaces",
        'Namespaces of tools scripts can call; a namespace is not a tool, api("<namespace>") shows its tools:',
    ]
    for ns in sorted(namespaces, key=lambda x: x.get("name", "")):
        name = str(ns.get("name", "")).strip()
        desc = str(ns.get("description", "")).strip()
        if not name:
            continue
        lines.append(f"- {name}: {desc}" if desc else f"- {name}")
    return "\n".join(lines)


def _extract_sidecar_namespaces(path: Path) -> list[dict[str, str]]:
    """Read optional sidecar `<session>.meta.json` emitted by the codemode bench runner."""
    meta_path = path.with_suffix(".meta.json")
    if not meta_path.exists():
        return []
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    raw = meta.get("mcp_namespaces")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw:
        if isinstance(item, dict) and item.get("name"):
            out.append(
                {
                    "name": str(item["name"]),
                    "description": str(item.get("description", "")),
                }
            )
    return out


class PiCodemodeTraceParser(PiTraceParser):
    """Parses `pi` v3 codemode sessions and OpenAI-style seed JSONL with codemode metrics."""

    harness_name = "pi_codemode"

    def _parse_pi_v3_session(
        self,
        records: list[dict[str, Any]],
        path: Path,
        harness_cfg: dict[str, Any],
    ) -> NormalizedTrajectory | None:
        policy = harness_cfg["reasoning_policy"]
        dataset_cfg = harness_cfg["dataset"]
        drop_stop_reasons = set(dataset_cfg.get("drop_error_stop_reasons", ["error", "aborted"]))
        max_tool_chars = int(dataset_cfg.get("max_tool_response_chars", 12000))
        default_tools = harness_cfg["tools"]
        default_system = harness_cfg["system_prompt"].strip()

        namespaces = _extract_sidecar_namespaces(path)
        system_prompt = default_system + _format_namespace_section(namespaces)

        session_meta = next((r for r in records if r.get("type") == "session"), {})
        branch = _reconstruct_active_branch(records)

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        source_model: str | None = None
        pending_tcs: list[tuple[str, str]] = []
        tc_counter = 0
        codemode_store_entries = 0

        for rec in branch:
            rtype = rec.get("type")
            if rtype == "custom" and rec.get("customType") == "codemode-store":
                codemode_store_entries += 1
                continue
            if rtype != "message":
                continue
            msg = rec.get("message", {})
            role = msg.get("role")
            if role in ("system", "developer"):
                continue

            if role == "user":
                text, _, _ = _extract_text_from_blocks(msg.get("content"))
                if text:
                    messages.append({"role": "user", "content": text})
            elif role == "assistant":
                stop_reason = msg.get("stopReason")
                if stop_reason in drop_stop_reasons:
                    continue
                source_model = msg.get("model") or source_model
                text, think_text, tool_calls = _extract_text_from_blocks(msg.get("content"))
                clean_text, clean_think = apply_reasoning_policy(text, think_text, policy)
                if not clean_text and not tool_calls:
                    continue
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": clean_text,
                    "reasoning_content": clean_think,
                }
                if tool_calls:
                    for tc in tool_calls:
                        if "id" not in tc:
                            tc_counter += 1
                            tc["id"] = f"call_{tc_counter:04d}"
                        pending_tcs.append((tc["id"], tc["function"]["name"]))
                    entry["tool_calls"] = tool_calls
                messages.append(entry)
            elif role in ("toolResult", "tool"):
                text, _, _ = _extract_text_from_blocks(msg.get("content"))
                tool_name = msg.get("toolName") or msg.get("name")
                tool_call_id = msg.get("toolCallId") or msg.get("tool_call_id")
                if (not tool_call_id or not tool_name) and pending_tcs:
                    popped_id, popped_name = pending_tcs.pop(0)
                    tool_call_id = tool_call_id or popped_id
                    tool_name = tool_name or popped_name
                is_error = bool(msg.get("isError", False))
                if tool_name and is_error:
                    text = f"[tool:{tool_name} error]\n{text}"
                tool_entry: dict[str, Any] = {
                    "role": "tool",
                    "content": truncate_tool_output(text, max_tool_chars),
                }
                if tool_call_id:
                    tool_entry["tool_call_id"] = str(tool_call_id)
                if tool_name:
                    tool_entry["name"] = str(tool_name)
                messages.append(tool_entry)

        user_msgs = [m["content"].strip() for m in messages if m["role"] == "user"]
        has_assistant = any(m["role"] == "assistant" for m in messages)
        if not (user_msgs and has_assistant):
            return None

        if dataset_cfg.get("drop_slash_only_sessions", True) and all(
            u.startswith("/") for u in user_msgs
        ):
            return None

        cm_metrics = analyze_codemode_messages(messages)
        cm_metrics["codemode_store_entries"] = codemode_store_entries

        return NormalizedTrajectory(
            trajectory_id=str(session_meta.get("id") or path.stem),
            harness=self.harness_name,
            source=str(path),
            messages=messages,
            tools=default_tools,
            metadata={
                "kind": "pi_codemode_session_v3",
                "source_model": source_model,
                "timestamp": session_meta.get("timestamp"),
                "mcp_namespaces": [n["name"] for n in namespaces],
                "codemode_metrics": cm_metrics,
            },
        )
