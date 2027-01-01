"""Unit tests for pi_codemode parser, Muse Glimmer ATEM/masking parity, held-out MCP, and task split invariants."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from harness_tuning.chat_template import (
    build_jinja_template,
    load_template_source,
    render_and_validate_trajectory,
)
from harness_tuning.codemode_bench.metrics import (
    aggregate_run_summary,
    parse_session_metrics,
    render_comparison_markdown,
)
from harness_tuning.codemode_bench.tasks import load_tasks
from harness_tuning.config import load_base_config, load_harness_config
from harness_tuning.masking import verify_response_only_masking
from harness_tuning.parsers import get_parser

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pi_codemode_parser_and_muse_glimmer_masking(tmp_path: Path) -> None:
    session_file = tmp_path / "sample_cm.jsonl"
    records = [
        {"type": "session", "version": 3, "id": "sess-cm-001", "timestamp": "2027-01-01T00:00:00Z"},
        {
            "type": "message",
            "id": "m1",
            "parentId": None,
            "message": {"role": "user", "content": [{"type": "text", "text": "Store a test note in personal_kb."}]},
        },
        {
            "type": "message",
            "id": "m2",
            "parentId": "m1",
            "message": {
                "role": "assistant",
                "model": "gpt-6.3-astra",
                "stopReason": "toolUse",
                "usage": {"input": 1200, "output": 110, "cacheRead": 400},
                "content": [
                    {"type": "thinking", "thinking": "Discover personal_kb tools first using api()."},
                    {
                        "type": "toolCall",
                        "id": "call_1",
                        "name": "codemode",
                        "arguments": {"code": "return await api('personal_kb');"},
                    },
                ],
            },
        },
        {
            "type": "message",
            "id": "m3",
            "parentId": "m2",
            "message": {
                "role": "toolResult",
                "toolCallId": "call_1",
                "toolName": "codemode",
                "isError": False,
                "content": [{"type": "text", "text": "Script completed\nOutput:\ntools.mcp__personal_kb__kb_remember(...)"}],
            },
        },
        {
            "type": "custom",
            "id": "c1",
            "parentId": "m3",
            "customType": "codemode-store",
            "data": {"key": "last_id", "value": "kb_123"},
        },
        {
            "type": "message",
            "id": "m4",
            "parentId": "c1",
            "message": {
                "role": "assistant",
                "model": "gpt-6.3-astra",
                "stopReason": "toolUse",
                "usage": {"input": 1500, "output": 140, "cacheRead": 1100},
                "content": [
                    {"type": "thinking", "thinking": "Call kb_remember and kb_summary in sequence."},
                    {
                        "type": "toolCall",
                        "id": "call_2",
                        "name": "codemode",
                        "arguments": {
                            "code": (
                                "const r = await tools.mcp__personal_kb__kb_remember({title:'T',key:'k.1',category:'note',content:'ok'});\n"
                                "store('saved', r.structuredContent);\n"
                                "return await Promise.all([tools.mcp__personal_kb__kb_summary({})]);"
                            )
                        },
                    },
                ],
            },
        },
        {
            "type": "message",
            "id": "m5",
            "parentId": "m4",
            "message": {
                "role": "toolResult",
                "toolCallId": "call_2",
                "toolName": "codemode",
                "isError": False,
                "content": [{"type": "text", "text": "Script completed\nOutput:\n[{\"totalActive\":1}]"}],
            },
        },
        {
            "type": "message",
            "id": "m6",
            "parentId": "m5",
            "message": {
                "role": "assistant",
                "model": "gpt-6.3-astra",
                "stopReason": "stop",
                "usage": {"input": 1700, "output": 45, "cacheRead": 1400},
                "content": [{"type": "text", "text": "Stored key `k.1` cleanly (1 active entry)."}],
            },
        },
    ]
    session_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    session_file.with_suffix(".meta.json").write_text(
        json.dumps({"mcp_namespaces": [{"name": "mcp__personal_kb", "description": "Local SQLite KB"}]}),
        encoding="utf-8",
    )

    base_cfg = load_base_config("configs/models/muse_glimmer_1_5_30b.yaml")
    harness_cfg = load_harness_config("pi_codemode")
    parser = get_parser("pi_codemode")
    trajs = parser.parse_file(session_file, harness_cfg)
    assert len(trajs) == 1
    traj = trajs[0]
    assert "mcp__personal_kb" in traj.messages[0]["content"]
    cm = traj.metadata["codemode_metrics"]
    assert cm["codemode_calls"] == 2
    assert cm["api_discovery_calls"] == 1
    assert cm["parallel_calls"] == 1
    assert cm["store_load_calls"] == 1
    assert cm["codemode_store_entries"] == 1
    assert cm["sandbox_errors"] == 0

    tpl = build_jinja_template(load_template_source(base_cfg))
    val = render_and_validate_trajectory(
        messages=traj.messages,
        tools=traj.tools,
        template=tpl,
        reasoning_mode="concise",
        strict_tool_schema=True,
        template_style="muse_glimmer",
        bos_token=base_cfg["chat_template"]["bos_token"],
        reasoning_effort="high",
        preserve_thinking=True,
    )
    assert val.valid, f"Template errors: {val.errors}"
    assert '<atem:invoke name="codemode">' in val.rendered_text
    assert '<atem:parameter name="code">return await api(\'personal_kb\');</atem:parameter>' in val.rendered_text

    mask_cfg = base_cfg["chat_template"]["response_only_masking"]
    mask_report = verify_response_only_masking(
        rendered_text=val.rendered_text,
        instruction_part=mask_cfg["instruction_part"],
        response_part=mask_cfg["response_part"],
        extra_instruction_parts=mask_cfg["extra_instruction_parts"],
    )
    assert mask_report.valid, f"Masking errors: {mask_report.errors}"

    sess_metrics = parse_session_metrics(session_file)
    assert sess_metrics["codemode_adopted"] is True
    assert sess_metrics["assistant_turns"] == 3
    assert sess_metrics["output_tokens"] == 295


def test_heldout_ops_mcp_stdio_roundtrip(tmp_path: Path) -> None:
    state_file = tmp_path / "ops_state.json"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(REPO_ROOT / "harness_tuning/codemode_bench/heldout_ops_mcp.py"),
            "--state-file",
            str(state_file),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_service_metrics", "arguments": {"service_id": "svc-unknown"}}},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "create_postmortem",
                "arguments": {
                    "incident_id": "INC-403",
                    "root_cause": "dpl-908 reduced pool_size to 25",
                    "action_items": ["Revert dpl-908", "Add config guard"],
                    "owner": "data-infra",
                },
            },
        },
    ]
    out, _err = proc.communicate("\n".join(json.dumps(r) for r in reqs) + "\n", timeout=10)
    assert proc.returncode == 0
    msgs = {json.loads(line)["id"]: json.loads(line) for line in out.splitlines() if line.strip()}
    assert len(msgs[2]["result"]["tools"]) == 7
    assert msgs[3]["result"].get("isError") is True
    assert msgs[4]["result"]["structuredContent"]["created"] is True
    persisted = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(persisted["postmortems"]) == 1


def test_task_splits_are_disjoint_and_summary_renders() -> None:
    eval_tasks = load_tasks("eval")
    train_tasks = load_tasks("train")
    assert len(eval_tasks) == 14
    assert len(train_tasks) >= 30
    assert {t.task_id for t in eval_tasks}.isdisjoint({t.task_id for t in train_tasks})
    assert all("ops_tracker" not in t.mcps for t in train_tasks)
    heldout_repos = {t.repo_name for t in eval_tasks if t.repo_name}
    train_repos = {t.repo_name for t in train_tasks if t.repo_name}
    assert heldout_repos.isdisjoint(train_repos)

    from harness_tuning.codemode_bench.tasks import _make_noisy_log

    for seed in range(4):
        _, truth = _make_noisy_log(seed)
        code_vals = sorted(truth["by_code"].values(), reverse=True)
        svc_vals = sorted(truth["by_service"].values(), reverse=True)
        assert code_vals[0] > code_vals[1], f"Tie in top_code for seed={seed}: {truth['by_code']}"
        assert svc_vals[0] > svc_vals[1], f"Tie in top_service for seed={seed}: {truth['by_service']}"

    fake_res = [
        {
            "task_id": "t1",
            "category": "mcp_fanout",
            "unseen_mcp": True,
            "unseen_repo": False,
            "passed": True,
            "wall_time_s": 12.5,
            "metrics": {
                "codemode_adopted": True,
                "api_discovery_calls": 1,
                "parallel_calls": 1,
                "direct_hidden_tool_violations": 0,
                "sandbox_errors": 0,
                "node_api_violations": 0,
                "fenced_code_violations": 0,
                "assistant_turns": 2,
                "output_tokens": 300,
            },
        }
    ]
    summary = aggregate_run_summary(fake_res)
    assert summary["pass_rate"] == 1.0
    md = render_comparison_markdown([{"label": "test-run", "summary": summary}])
    assert "test-run" in md and "100.0%" in md
