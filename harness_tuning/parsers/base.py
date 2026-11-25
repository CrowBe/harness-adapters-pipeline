"""Base abstractions and shared normalization helpers for harness trace parsers."""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>\s*", flags=re.DOTALL)


@dataclass
class NormalizedTrajectory:
    """Canonical harness-agnostic multi-turn conversation ready for Ornith templating."""

    trajectory_id: str
    harness: str
    source: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def content_hash(self) -> str:
        payload = json.dumps(
            {"messages": self.messages, "tools": self.tools},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def coerce_arguments_dict(raw_args: Any) -> dict[str, Any]:
    """Ensure tool_call.arguments is always a Python dict (required by Ornith's Jinja `|items`)."""
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError(f"Tool arguments JSON must decode to object, got {type(parsed).__name__}")
        return parsed
    raise ValueError(f"Unsupported tool arguments type: {type(raw_args).__name__}")


def apply_reasoning_policy(
    text: str,
    reasoning_text: str,
    policy: dict[str, Any],
) -> tuple[str, str]:
    """Apply harness reasoning policy (`disabled`, `concise`, `preserve`) to assistant text + reasoning."""
    mode = policy.get("mode", "disabled")
    strip_tags = policy.get("strip_raw_think_tags_from_content", True)
    max_chars = int(policy.get("max_think_chars", 400))

    extracted_thinks = [m.strip() for m in THINK_BLOCK_RE.findall(text) if m.strip()]
    if strip_tags and extracted_thinks:
        text = THINK_BLOCK_RE.sub("", text).strip()

    combined_reasoning = "\n".join(
        part for part in [reasoning_text.strip(), *extracted_thinks] if part
    ).strip()

    if mode == "disabled":
        return text.strip(), ""
    if mode == "concise":
        if len(combined_reasoning) > max_chars:
            combined_reasoning = combined_reasoning[: max_chars - 3].rstrip() + "..."
        return text.strip(), combined_reasoning
    if mode == "preserve":
        return text.strip(), combined_reasoning
    raise ValueError(f"Unknown reasoning_policy.mode: {mode!r}")


def truncate_tool_output(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = int(max_chars * 0.7)
    tail = max_chars - head - 64
    if tail < 100:
        return text[:max_chars] + "\n...[truncated]"
    omitted = len(text) - head - tail
    return f"{text[:head]}\n\n...[truncated {omitted} chars]...\n\n{text[-tail:]}"


class HarnessTraceParser(ABC):
    """Abstract interface implemented by every harness-specific trace parser."""

    harness_name: str = "base"

    @abstractmethod
    def parse_file(
        self,
        path: Path,
        harness_cfg: dict[str, Any],
    ) -> list[NormalizedTrajectory]:
        """Parse a single raw log or trajectory file into normalized multi-turn conversations."""
