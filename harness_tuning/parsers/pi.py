"""Trace parser for `pi` session JSONL logs (v3 format) and OpenAI-style seed files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harness_tuning.parsers.base import (
    HarnessTraceParser,
    NormalizedTrajectory,
    apply_reasoning_policy,
    coerce_arguments_dict,
    truncate_tool_output,
)


def _extract_text_from_blocks(content: Any) -> tuple[str, str, list[dict[str, Any]]]:
    """
    Extract (visible_text, thinking_text, tool_calls) from pi content blocks.
    Supports both string content and Anthropic/pi/OpenAI content block arrays.
    """
    if content is None:
        return "", "", []
    if isinstance(content, str):
        return content, "", []
    if not isinstance(content, list):
        return str(content), "", []

    text_parts: list[str] = []
    think_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for block in content:
        if isinstance(block, str):
            text_parts.append(block)
            continue
        if not isinstance(block, dict):
            continue

        btype = block.get("type", "")
        if btype in ("text", "output_text", "input_text"):
            txt = block.get("text", "")
            if txt:
                text_parts.append(str(txt))
        elif btype in ("thinking", "reasoning"):
            thought = block.get("thinking") or block.get("text") or block.get("summary") or ""
            if thought:
                think_parts.append(str(thought))
        elif btype in ("toolCall", "tool_call", "tool_use"):
            name = block.get("name") or block.get("function", {}).get("name")
            raw_args = (
                block.get("arguments")
                if "arguments" in block
                else block.get("input", block.get("function", {}).get("arguments", {}))
            )
            if name:
                norm_name = str(name)
                norm_args = coerce_arguments_dict(raw_args)
                # Normalize legacy pi `edit(path, oldText, newText)` -> pi v3 `edit(path, edits=[...])`
                if (
                    norm_name == "edit"
                    and "edits" not in norm_args
                    and "oldText" in norm_args
                    and "newText" in norm_args
                ):
                    norm_args = {
                        "path": norm_args.get("path"),
                        "edits": [
                            {
                                "oldText": norm_args["oldText"],
                                "newText": norm_args["newText"],
                            }
                        ],
                    }
                tc_entry: dict[str, Any] = {
                    "type": "function",
                    "function": {
                        "name": norm_name,
                        "arguments": norm_args,
                    },
                }
                if block.get("id"):
                    tc_entry["id"] = str(block["id"])
                tool_calls.append(tc_entry)
    return "\n".join(text_parts).strip(), "\n".join(think_parts).strip(), tool_calls


def _reconstruct_active_branch(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    `pi` v3 session logs are append-only trees (`id` / `parentId`).
    Walk backward from the latest message node to reconstruct the clean linear conversation branch.
    Falls back to file order if records do not carry `id`/`parentId`.
    """
    by_id: dict[str, dict[str, Any]] = {}
    last_msg_id: str | None = None
    for rec in records:
        rid = rec.get("id")
        if rid:
            by_id[rid] = rec
        if rec.get("type") == "message" and rid:
            last_msg_id = rid

    if not last_msg_id:
        return records

    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    cur: str | None = last_msg_id
    while cur and cur in by_id and cur not in seen:
        seen.add(cur)
        node = by_id[cur]
        chain.append(node)
        cur = node.get("parentId")
    chain.reverse()
    return chain


class PiTraceParser(HarnessTraceParser):
    """Parses native `~/.pi/agent/sessions/**/*.jsonl` v3 files and OpenAI-format pi seed JSONL."""

    harness_name = "pi"

    def parse_file(
        self,
        path: Path,
        harness_cfg: dict[str, Any],
    ) -> list[NormalizedTrajectory]:
        raw_lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not raw_lines:
            return []

        records: list[dict[str, Any]] = []
        for idx, line in enumerate(raw_lines, start=1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {path}:{idx}: {exc}") from exc

        # Detect OpenAI/seed multi-trajectory JSONL (each line is `{"messages": [...]}`)
        if "messages" in records[0]:
            return self._parse_seed_records(records, path, harness_cfg)

        # Otherwise treat entire file as a single `pi` v3 session log
        traj = self._parse_pi_v3_session(records, path, harness_cfg)
        return [traj] if traj is not None else []

    def _parse_seed_records(
        self,
        records: list[dict[str, Any]],
        path: Path,
        harness_cfg: dict[str, Any],
    ) -> list[NormalizedTrajectory]:
        policy = harness_cfg["reasoning_policy"]
        max_tool_chars = int(harness_cfg["dataset"].get("max_tool_response_chars", 12000))
        default_tools = harness_cfg["tools"]
        default_system = harness_cfg["system_prompt"].strip()
        results: list[NormalizedTrajectory] = []

        for idx, rec in enumerate(records):
            raw_msgs = rec.get("messages", [])
            if not raw_msgs:
                continue
            tools = rec.get("tools") or default_tools
            normalized: list[dict[str, Any]] = []

            if raw_msgs[0].get("role") != "system":
                normalized.append({"role": "system", "content": default_system})

            pending_tool_calls: list[tuple[str, str]] = []
            tc_counter = 0

            for msg in raw_msgs:
                role = msg.get("role")
                if role == "system":
                    normalized.append({"role": "system", "content": str(msg.get("content", "")).strip() or default_system})
                elif role == "user":
                    text, _, _ = _extract_text_from_blocks(msg.get("content"))
                    normalized.append({"role": "user", "content": text})
                elif role == "assistant":
                    text, block_think, block_tcs = _extract_text_from_blocks(msg.get("content"))
                    explicit_think = str(msg.get("reasoning_content") or "")
                    clean_text, clean_think = apply_reasoning_policy(
                        text,
                        "\n".join(p for p in (explicit_think, block_think) if p),
                        policy,
                    )
                    structured_tcs: list[dict[str, Any]] = []
                    for tc in msg.get("tool_calls") or []:
                        fn = tc.get("function", tc)
                        tc_counter += 1
                        tc_id = str(tc.get("id") or f"call_{tc_counter:04d}")
                        structured_tcs.append(
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {
                                    "name": str(fn["name"]),
                                    "arguments": coerce_arguments_dict(fn.get("arguments")),
                                },
                            }
                        )
                    all_tcs = structured_tcs or block_tcs
                    for tc in all_tcs:
                        if "id" not in tc:
                            tc_counter += 1
                            tc["id"] = f"call_{tc_counter:04d}"
                        pending_tool_calls.append((tc["id"], tc["function"]["name"]))
                    entry: dict[str, Any] = {
                        "role": "assistant",
                        "content": clean_text,
                        "reasoning_content": clean_think,
                    }
                    if all_tcs:
                        entry["tool_calls"] = all_tcs
                    normalized.append(entry)
                elif role in ("tool", "toolResult"):
                    text, _, _ = _extract_text_from_blocks(msg.get("content"))
                    tool_entry: dict[str, Any] = {
                        "role": "tool",
                        "content": truncate_tool_output(text, max_tool_chars),
                    }
                    tc_id = msg.get("tool_call_id") or msg.get("toolCallId")
                    t_name = msg.get("name") or msg.get("toolName")
                    if (not tc_id or not t_name) and pending_tool_calls:
                        popped_id, popped_name = pending_tool_calls.pop(0)
                        tc_id = tc_id or popped_id
                        t_name = t_name or popped_name
                    if tc_id:
                        tool_entry["tool_call_id"] = str(tc_id)
                    if t_name:
                        tool_entry["name"] = str(t_name)
                    normalized.append(tool_entry)

            results.append(
                NormalizedTrajectory(
                    trajectory_id=str(rec.get("id") or f"{path.stem}-{idx:04d}"),
                    harness=self.harness_name,
                    source=str(path),
                    messages=normalized,
                    tools=tools,
                    metadata=rec.get("metadata", {"kind": "seed"}),
                )
            )
        return results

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

        session_meta = next((r for r in records if r.get("type") == "session"), {})
        branch = _reconstruct_active_branch(records)

        messages: list[dict[str, Any]] = [{"role": "system", "content": default_system}]
        source_model: str | None = None
        pending_tcs: list[tuple[str, str]] = []
        tc_counter = 0

        for rec in branch:
            if rec.get("type") != "message":
                continue
            msg = rec.get("message", {})
            role = msg.get("role")
            if role in ("system", "developer"):
                # Keep canonical harness system prompt for consistent training distribution,
                # rather than leaking machine-specific cwd/skills dumps into adapter weights.
                continue

            if role == "user":
                text, _, _ = _extract_text_from_blocks(msg.get("content"))
                if text:
                    messages.append({"role": "user", "content": text})
            elif role == "assistant":
                stop_reason = msg.get("stopReason")
                if stop_reason in drop_stop_reasons:
                    # Drop aborted/failed assistant turns so we never train on broken generations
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

        # Must contain at least one user turn and one assistant turn
        user_msgs = [m["content"].strip() for m in messages if m["role"] == "user"]
        has_assistant = any(m["role"] == "assistant" for m in messages)
        if not (user_msgs and has_assistant):
            return None

        # Skip trivial CLI-only sessions (e.g., `/exit` -> `Goodbye!`)
        if dataset_cfg.get("drop_slash_only_sessions", True) and all(
            u.startswith("/") for u in user_msgs
        ):
            return None

        return NormalizedTrajectory(
            trajectory_id=str(session_meta.get("id") or path.stem),
            harness=self.harness_name,
            source=str(path),
            messages=messages,
            tools=default_tools,
            metadata={
                "kind": "pi_session_v3",
                "source_model": source_model,
                "timestamp": session_meta.get("timestamp"),
            },
        )
