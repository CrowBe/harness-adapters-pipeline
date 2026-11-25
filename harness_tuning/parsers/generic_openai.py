"""Generic OpenAI-messages JSONL parser for quick onboarding of new harnesses."""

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


class GenericOpenAITraceParser(HarnessTraceParser):
    """Parses JSONL files where each line has `{"messages": [...], "tools": [...]}`."""

    harness_name = "generic_openai"

    def parse_file(
        self,
        path: Path,
        harness_cfg: dict[str, Any],
    ) -> list[NormalizedTrajectory]:
        policy = harness_cfg["reasoning_policy"]
        max_tool_chars = int(harness_cfg["dataset"].get("max_tool_response_chars", 12000))
        default_tools = harness_cfg["tools"]
        default_system = harness_cfg["system_prompt"].strip()
        harness_name = harness_cfg["harness"]["name"]

        trajectories: list[NormalizedTrajectory] = []
        for idx, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            raw_msgs = rec.get("messages", [])
            if not raw_msgs:
                continue

            messages: list[dict[str, Any]] = []
            if raw_msgs[0].get("role") != "system":
                messages.append({"role": "system", "content": default_system})

            for msg in raw_msgs:
                role = msg.get("role")
                content = msg.get("content") or ""
                if isinstance(content, list):
                    content = "\n".join(
                        str(b.get("text", "")) for b in content if isinstance(b, dict) and "text" in b
                    )
                content = str(content)

                if role == "system":
                    messages.append({"role": "system", "content": content.strip() or default_system})
                elif role == "user":
                    messages.append({"role": "user", "content": content.strip()})
                elif role == "assistant":
                    clean_text, clean_think = apply_reasoning_policy(
                        content,
                        str(msg.get("reasoning_content") or ""),
                        policy,
                    )
                    entry: dict[str, Any] = {
                        "role": "assistant",
                        "content": clean_text,
                        "reasoning_content": clean_think,
                    }
                    if msg.get("tool_calls"):
                        entry["tool_calls"] = [
                            {
                                "type": "function",
                                "function": {
                                    "name": str((tc.get("function") or tc)["name"]),
                                    "arguments": coerce_arguments_dict(
                                        (tc.get("function") or tc).get("arguments")
                                    ),
                                },
                            }
                            for tc in msg["tool_calls"]
                        ]
                    messages.append(entry)
                elif role == "tool":
                    messages.append(
                        {"role": "tool", "content": truncate_tool_output(content, max_tool_chars)}
                    )

            trajectories.append(
                NormalizedTrajectory(
                    trajectory_id=str(rec.get("id") or f"{path.stem}-{idx:04d}"),
                    harness=harness_name,
                    source=str(path),
                    messages=messages,
                    tools=rec.get("tools") or default_tools,
                    metadata=rec.get("metadata", {"kind": "generic_openai"}),
                )
            )
        return trajectories
