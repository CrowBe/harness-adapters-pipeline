"""Session metrics parser and before/after comparison reporting for `pi` codemode evals."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from harness_tuning.parsers.pi import _extract_text_from_blocks, _reconstruct_active_branch
from harness_tuning.parsers.pi_codemode import analyze_codemode_messages


def parse_session_metrics(session_path: Path) -> dict[str, Any]:
    """Extract codemode discipline, turn count, token usage, and final answer from a pi v3 JSONL."""
    if not session_path.exists():
        return {
            "session_found": False,
            "assistant_turns": 0,
            "tool_calls_total": 0,
            "codemode_calls": 0,
            "direct_calls": 0,
            "codemode_adopted": False,
            "api_discovery_calls": 0,
            "parallel_calls": 0,
            "store_load_calls": 0,
            "codemode_store_entries": 0,
            "node_api_violations": 0,
            "fenced_code_violations": 0,
            "sandbox_errors": 0,
            "direct_hidden_tool_violations": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "final_text": "",
        }

    records = [
        json.loads(line)
        for line in session_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    branch = _reconstruct_active_branch(records)

    messages: list[dict[str, Any]] = []
    assistant_turns = 0
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    codemode_store_entries = 0
    final_text = ""

    for rec in branch:
        rtype = rec.get("type")
        if rtype == "custom" and rec.get("customType") == "codemode-store":
            codemode_store_entries += 1
            continue
        if rtype != "message":
            continue
        msg = rec.get("message", {})
        role = msg.get("role")
        if role == "assistant":
            assistant_turns += 1
            usage = msg.get("usage") or {}
            input_tokens += int(usage.get("input", 0) or 0)
            output_tokens += int(usage.get("output", 0) or 0)
            cache_read_tokens += int(usage.get("cacheRead", 0) or 0)
            text, _think, tcs = _extract_text_from_blocks(msg.get("content"))
            if text:
                final_text = text
            entry: dict[str, Any] = {"role": "assistant", "content": text}
            if tcs:
                entry["tool_calls"] = tcs
            messages.append(entry)
        elif role in ("toolResult", "tool"):
            text, _, _ = _extract_text_from_blocks(msg.get("content"))
            tool_name = msg.get("toolName") or msg.get("name") or ""
            is_err = bool(msg.get("isError", False))
            if tool_name and is_err:
                text = f"[tool:{tool_name} error]\n{text}"
            messages.append({"role": "tool", "name": tool_name, "content": text})

    cm = analyze_codemode_messages(messages)
    cm["codemode_store_entries"] = codemode_store_entries
    cm["codemode_adopted"] = cm["codemode_calls"] > 0
    cm["tool_calls_total"] = cm["codemode_calls"] + cm["direct_calls"]
    cm["assistant_turns"] = assistant_turns
    cm["input_tokens"] = input_tokens
    cm["output_tokens"] = output_tokens
    cm["cache_read_tokens"] = cache_read_tokens
    cm["final_text"] = final_text
    cm["session_found"] = True
    return cm


def aggregate_run_summary(task_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate benchmark metrics across a list of per-task results."""
    n = len(task_results)
    if n == 0:
        return {"total_tasks": 0}

    passed = [r for r in task_results if r.get("passed")]
    by_cat: dict[str, dict[str, Any]] = {}
    for r in task_results:
        cat = r.get("category", "uncategorized")
        slot = by_cat.setdefault(cat, {"total": 0, "passed": 0})
        slot["total"] += 1
        if r.get("passed"):
            slot["passed"] += 1
    for slot in by_cat.values():
        slot["pass_rate"] = round(slot["passed"] / slot["total"], 4) if slot["total"] else 0.0

    unseen_mcp = [r for r in task_results if r.get("unseen_mcp")]
    unseen_repo = [r for r in task_results if r.get("unseen_repo")]

    def _rate(items: list[dict[str, Any]], pred) -> float | None:
        if not items:
            return None
        return round(sum(1 for x in items if pred(x)) / len(items), 4)

    def _med(items: list[dict[str, Any]], key: str) -> float | None:
        vals = [x["metrics"].get(key) for x in items if key in x.get("metrics", {})]
        vals = [v for v in vals if isinstance(v, (int, float))]
        return round(float(statistics.median(vals)), 2) if vals else None

    wall_vals = [float(r["wall_time_s"]) for r in task_results if r.get("wall_time_s") is not None]
    pass_wall = [float(r["wall_time_s"]) for r in passed if r.get("wall_time_s") is not None]

    return {
        "total_tasks": n,
        "passed_tasks": len(passed),
        "pass_rate": round(len(passed) / n, 4),
        "unseen_mcp_pass_rate": _rate(unseen_mcp, lambda r: r.get("passed")),
        "unseen_repo_pass_rate": _rate(unseen_repo, lambda r: r.get("passed")),
        "codemode_adoption_rate": _rate(task_results, lambda r: r["metrics"].get("codemode_adopted")),
        "api_discovery_rate": _rate(task_results, lambda r: r["metrics"].get("api_discovery_calls", 0) > 0),
        "parallel_batching_rate": _rate(task_results, lambda r: r["metrics"].get("parallel_calls", 0) > 0),
        "direct_hidden_tool_violation_tasks": sum(
            1 for r in task_results if r["metrics"].get("direct_hidden_tool_violations", 0) > 0
        ),
        "sandbox_error_tasks": sum(
            1 for r in task_results if r["metrics"].get("sandbox_errors", 0) > 0
        ),
        "node_api_violation_tasks": sum(
            1 for r in task_results if r["metrics"].get("node_api_violations", 0) > 0
        ),
        "fenced_code_violation_tasks": sum(
            1 for r in task_results if r["metrics"].get("fenced_code_violations", 0) > 0
        ),
        "total_sandbox_errors": sum(r["metrics"].get("sandbox_errors", 0) for r in task_results),
        "total_direct_hidden_violations": sum(
            r["metrics"].get("direct_hidden_tool_violations", 0) for r in task_results
        ),
        "median_turns_all": _med(task_results, "assistant_turns"),
        "median_turns_passed": _med(passed, "assistant_turns"),
        "median_output_tokens_all": _med(task_results, "output_tokens"),
        "median_output_tokens_passed": _med(passed, "output_tokens"),
        "median_wall_time_s_all": round(float(statistics.median(wall_vals)), 2) if wall_vals else None,
        "median_wall_time_s_passed": round(float(statistics.median(pass_wall)), 2) if pass_wall else None,
        "by_category": by_cat,
    }


def render_comparison_markdown(runs: list[dict[str, Any]]) -> str:
    """Render side-by-side Markdown comparison table across multiple benchmark runs."""
    lines = ["# `pi` Codemode Benchmark Comparison", ""]
    headers = ["Metric"] + [r["label"] for r in runs]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| :--- | " + " | ".join([":---:"] * len(runs)) + " |")

    def _fmt_pct(v: Any) -> str:
        return "N/A" if v is None else f"{v * 100:.1f}%"

    def _fmt_num(v: Any) -> str:
        return "N/A" if v is None else str(v)

    rows = [
        ("Tasks Passed", lambda s: f"{s.get('passed_tasks', 0)}/{s.get('total_tasks', 0)} ({_fmt_pct(s.get('pass_rate'))})"),
        ("Unseen MCP Pass Rate", lambda s: _fmt_pct(s.get("unseen_mcp_pass_rate"))),
        ("Unseen Repo Pass Rate", lambda s: _fmt_pct(s.get("unseen_repo_pass_rate"))),
        ("Codemode Adoption", lambda s: _fmt_pct(s.get("codemode_adoption_rate"))),
        ("`api()` Discovery Rate", lambda s: _fmt_pct(s.get("api_discovery_rate"))),
        ("Parallel Batching Rate", lambda s: _fmt_pct(s.get("parallel_batching_rate"))),
        ("Direct Hidden-MCP Violations (tasks)", lambda s: _fmt_num(s.get("direct_hidden_tool_violation_tasks"))),
        ("Sandbox Errors (tasks / total)", lambda s: f"{s.get('sandbox_error_tasks', 0)} / {s.get('total_sandbox_errors', 0)}"),
        ("Node-API Violations (tasks)", lambda s: _fmt_num(s.get("node_api_violation_tasks"))),
        ("Median Turns (all / passed)", lambda s: f"{_fmt_num(s.get('median_turns_all'))} / {_fmt_num(s.get('median_turns_passed'))}"),
        ("Median Output Tok (all / passed)", lambda s: f"{_fmt_num(s.get('median_output_tokens_all'))} / {_fmt_num(s.get('median_output_tokens_passed'))}"),
        ("Median Wall Time s (all / passed)", lambda s: f"{_fmt_num(s.get('median_wall_time_s_all'))} / {_fmt_num(s.get('median_wall_time_s_passed'))}"),
    ]

    for title, fn in rows:
        vals = [fn(r.get("summary", {})) for r in runs]
        lines.append(f"| {title} | " + " | ".join(vals) + " |")

    # Category breakdown
    cats = sorted({c for r in runs for c in r.get("summary", {}).get("by_category", {})})
    if cats:
        lines.extend(["", "## Per-Category Pass Rate", ""])
        lines.append("| Category | " + " | ".join(r["label"] for r in runs) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(runs)) + " |")
        for cat in cats:
            vals = []
            for r in runs:
                slot = r.get("summary", {}).get("by_category", {}).get(cat)
                if not slot:
                    vals.append("N/A")
                else:
                    vals.append(f"{slot['passed']}/{slot['total']} ({slot['pass_rate'] * 100:.0f}%)")
            lines.append(f"| `{cat}` | " + " | ".join(vals) + " |")

    return "\n".join(lines) + "\n"
