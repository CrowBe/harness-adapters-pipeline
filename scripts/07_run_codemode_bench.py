#!/usr/bin/env python3
"""
Step 07: Executable `pi` codemode benchmark & verified teacher rollout runner.

Runs isolated per-task sandboxes (ephemeral repo snapshot, ephemeral `personal_kb` SQLite
MCP, `localmaxxing` stdio MCP, and held-out `ops_tracker` stdio MCP) via `pi -p --tools +codemode`,
grades every task programmatically, parses `pi` v3 session logs for codemode discipline &
efficiency metrics, and optionally exports passing trajectories (plus `.meta.json` sidecars)
ready for `scripts/01_prepare_dataset.py --harness pi_codemode --base-config configs/models/muse_glimmer_1_5_30b.yaml`.

Examples:
    # Fast offline sanity test of tasks, sandboxes, and held-out MCP (no LLM calls):
    uv run python scripts/07_run_codemode_bench.py --self-test

    # Run held-out eval benchmark against Mac Studio Muse Glimmer:
    uv run python scripts/07_run_codemode_bench.py \
        --split eval --label muse-glimmer-pi-v2 \
        --provider mac-studio --endpoint http://192.168.1.120:8000/v1 \
        --thinking high

    # Collect rejection-sampled teacher rollouts on the train split:
    uv run python scripts/07_run_codemode_bench.py \
        --split train --label teacher-gpt-6.3-astra \
        --provider openai-codex --model gpt-6.3-astra --thinking high \
        --workers 2 --save-passing-traces data/raw/pi_codemode/teacher_v1

    # Compare two or more benchmark run JSONs:
    uv run python scripts/07_run_codemode_bench.py \
        --compare results/pi_codemode/base/summary.json results/pi_codemode/adapted/summary.json \
        --out-md results/pi_codemode/comparison.md
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness_tuning.codemode_bench.metrics import (
    aggregate_run_summary,
    parse_session_metrics,
    render_comparison_markdown,
)
from harness_tuning.codemode_bench.sandbox import provision_sandbox
from harness_tuning.codemode_bench.tasks import TaskSpec, load_tasks


def _detect_remote_model_id(endpoint: str) -> str:
    url = endpoint.rstrip("/") + "/models"
    with urllib.request.urlopen(url, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data.get("data"), list) and data["data"]:
        return str(data["data"][0]["id"])
    if isinstance(data.get("models"), list) and data["models"]:
        return str(data["models"][0].get("model") or data["models"][0].get("name"))
    raise RuntimeError(f"Could not detect model ID from {url}: {data}")


def _build_mac_studio_provider_config(endpoint: str, model_id: str, max_tokens: int) -> dict[str, Any]:
    return {
        "providers": {
            "mac-studio": {
                "baseUrl": endpoint.rstrip("/"),
                "api": "openai-completions",
                "apiKey": "local-no-key",
                "models": [
                    {
                        "id": model_id,
                        "name": "muse-glimmer-1.5",
                        "reasoning": True,
                        "contextWindow": 65536,
                        "maxTokens": max_tokens,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "samplingParams": {"temperature": 0.6, "top_p": 0.95, "top_k": 64},
                        "compat": {
                            "supportsStore": False,
                            "supportsDeveloperRole": False,
                            "supportsReasoningEffort": True,
                            "maxTokensField": "max_tokens",
                        },
                    }
                ],
            }
        }
    }


def run_single_task(
    task: TaskSpec,
    *,
    run_dir: Path,
    provider: str,
    model_arg: str,
    endpoint: str | None,
    remote_model_id: str | None,
    thinking: str,
    codemode_mode: str,
    max_tokens: int,
    timeout_override: int | None,
    passing_traces_dir: Path | None,
    max_sandbox_errors_for_trace: int,
) -> dict[str, Any]:
    """Execute one isolated task inside `pi -p`, grade it, and collect metrics."""
    provider_cfg = (
        _build_mac_studio_provider_config(endpoint, remote_model_id, max_tokens)
        if provider == "mac-studio" and endpoint and remote_model_id
        else None
    )
    link_auth = provider != "mac-studio"

    sandbox = provision_sandbox(
        repo_name=task.repo_name,
        mcps=task.mcps,
        kb_seed_entries=task.kb_seed_entries,
        extra_files=task.extra_files,
        provider_config=provider_cfg,
        codemode_mode=codemode_mode,
        link_user_auth=link_auth,
    )
    t0 = time.monotonic()
    rc = -1
    timed_out = False
    stderr_tail = ""
    stdout_tail = ""
    saved_session: Path | None = None
    exported_trace: Path | None = None

    try:
        cmd = [
            "pi",
            "-p",
            "--agent-dir",
            str(sandbox.agent_dir),
            "--session-dir",
            str(sandbox.session_dir),
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
            "--no-approve",
            "--provider",
            provider,
            "--model",
            model_arg,
            "--thinking",
            thinking,
            "--tools",
            "+codemode",
            task.prompt,
        ]
        timeout_s = timeout_override or task.timeout_s
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(sandbox.workspace),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            rc = proc.returncode
            stdout_tail = proc.stdout[-1200:]
            stderr_tail = proc.stderr[-800:]
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stderr_tail = f"TIMEOUT after {timeout_s}s: {str(exc.stderr or '')[-400:]}"

        elapsed = round(time.monotonic() - t0, 2)
        sessions = sorted(sandbox.session_dir.rglob("*.jsonl"))
        sessions_out_dir = run_dir / "sessions"
        sessions_out_dir.mkdir(parents=True, exist_ok=True)
        if sessions:
            saved_session = sessions_out_dir / f"{task.task_id}.jsonl"
            shutil.copy2(sessions[-1], saved_session)
            meta = {
                "task_id": task.task_id,
                "split": task.split,
                "category": task.category,
                "provider": provider,
                "model": model_arg,
                "thinking": thinking,
                "codemode_mode": codemode_mode,
                "mcp_namespaces": sandbox.mcp_namespaces,
            }
            saved_session.with_suffix(".meta.json").write_text(
                json.dumps(meta, indent=2),
                encoding="utf-8",
            )

        metrics = parse_session_metrics(saved_session) if saved_session else parse_session_metrics(Path("/nonexistent"))

        try:
            passed, grade_detail = task.grader(sandbox, metrics)
        except Exception as exc:  # noqa: BLE001
            passed, grade_detail = False, f"Grader exception: {exc}"

        if (
            passed
            and passing_traces_dir is not None
            and saved_session is not None
            and metrics.get("codemode_adopted")
            and metrics.get("node_api_violations", 0) == 0
            and metrics.get("fenced_code_violations", 0) == 0
            and metrics.get("direct_hidden_tool_violations", 0) == 0
            and metrics.get("sandbox_errors", 0) <= max_sandbox_errors_for_trace
        ):
            passing_traces_dir.mkdir(parents=True, exist_ok=True)
            dst = passing_traces_dir / f"{task.task_id}.jsonl"
            shutil.copy2(saved_session, dst)
            shutil.copy2(saved_session.with_suffix(".meta.json"), dst.with_suffix(".meta.json"))
            exported_trace = dst

        return {
            "task_id": task.task_id,
            "split": task.split,
            "category": task.category,
            "unseen_mcp": task.unseen_mcp,
            "unseen_repo": task.unseen_repo,
            "passed": bool(passed),
            "grade_detail": grade_detail,
            "returncode": rc,
            "timed_out": timed_out,
            "wall_time_s": elapsed,
            "session_path": str(saved_session) if saved_session else None,
            "exported_trace": str(exported_trace) if exported_trace else None,
            "metrics": {k: v for k, v in metrics.items() if k != "final_text"},
            "final_text_preview": str(metrics.get("final_text", ""))[:400],
            "stderr_tail": stderr_tail if not passed else "",
            "stdout_tail": stdout_tail if not passed else "",
        }
    finally:
        sandbox.close()


def run_self_test() -> int:
    """Offline sanity check of all task splits, isolated sandboxes, and held-out MCP."""
    eval_tasks = load_tasks("eval")
    train_tasks = load_tasks("train")
    print(f"[self-test] Loaded {len(eval_tasks)} eval tasks and {len(train_tasks)} train tasks.")

    eval_ids = {t.task_id for t in eval_tasks}
    train_ids = {t.task_id for t in train_tasks}
    assert len(eval_ids) == len(eval_tasks), "Duplicate eval task_id"
    assert len(train_ids) == len(train_tasks), "Duplicate train task_id"
    assert eval_ids.isdisjoint(train_ids), f"Overlap between train and eval IDs: {eval_ids & train_ids}"

    heldout_repos = {t.repo_name for t in eval_tasks if t.repo_name}
    train_repos = {t.repo_name for t in train_tasks if t.repo_name}
    assert heldout_repos.isdisjoint(train_repos), f"Repo leak between train and eval: {heldout_repos & train_repos}"
    assert all("ops_tracker" not in t.mcps for t in train_tasks), "ops_tracker leaked into train split!"

    # Verify sandbox startup with all 3 MCPs and empty-solution negative grading
    sample = next(t for t in eval_tasks if t.task_id == "eval_ops_root_cause")
    sb = provision_sandbox(repo_name=None, mcps=["localmaxxing", "personal_kb", "ops_tracker"])
    try:
        passed, msg = sample.grader(sb, {})
        assert not passed, f"Empty sandbox unexpectedly passed eval_ops_root_cause: {msg}"
        print(f"[self-test] All 3 MCPs provisioned cleanly; negative grader check OK ({msg})")
    finally:
        sb.close()

    print("[self-test] PASS")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run executable `pi` codemode benchmark or teacher rollouts.")
    parser.add_argument("--self-test", action="store_true", help="Run offline sandbox & split invariant self-test.")
    parser.add_argument("--split", choices=["eval", "train", "all"], default="eval")
    parser.add_argument("--label", default="baseline", help="Run label (e.g., base, pi-v2, pi-codemode-r01).")
    parser.add_argument("--task", action="append", default=[], help="Optional specific task_id(s) to run.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of tasks to run.")
    parser.add_argument("--provider", default="mac-studio", help="Pi provider (mac-studio or openai-codex).")
    parser.add_argument("--model", default="muse-glimmer-1.5", help="Pi model name (e.g. muse-glimmer-1.5 or gpt-6.3-astra).")
    parser.add_argument("--endpoint", default="http://192.168.1.120:8000/v1", help="OpenAI-compatible endpoint for mac-studio.")
    parser.add_argument("--thinking", default="high", choices=["off", "low", "medium", "high", "xhigh"])
    parser.add_argument("--codemode-mode", default="on", choices=["on", "only"])
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=None, help="Override per-task timeout in seconds.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel task workers (keep 1 for local single-GPU).")
    parser.add_argument("--results-dir", default="results/pi_codemode")
    parser.add_argument("--save-passing-traces", default=None, help="Optional directory to export clean passing session JSONLs.")
    parser.add_argument("--max-sandbox-errors-for-trace", type=int, default=1, help="Max recoverable sandbox errors allowed in exported traces.")
    parser.add_argument("--compare", nargs="+", default=None, help="Compare two or more summary.json files.")
    parser.add_argument("--out-md", default=None, help="Optional path to write comparison Markdown.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if args.compare:
        runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare]
        md = render_comparison_markdown(runs)
        print(md)
        if args.out_md:
            out_p = Path(args.out_md)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(md, encoding="utf-8")
            print(f"[ok] Wrote comparison report to {out_p}")
        return 0

    tasks = load_tasks(args.split)
    if args.task:
        wanted = set(args.task)
        tasks = [t for t in tasks if t.task_id in wanted]
    if args.limit is not None:
        tasks = tasks[: args.limit]
    if not tasks:
        print("[FAIL] No matching tasks selected.", file=sys.stderr)
        return 1

    remote_model_id: str | None = None
    if args.provider == "mac-studio":
        remote_model_id = _detect_remote_model_id(args.endpoint)
        print(f"[info] Connected to Mac Studio endpoint {args.endpoint} -> {remote_model_id}")

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = REPO_ROOT / args.results_dir / f"{args.label}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    passing_dir = Path(args.save_passing_traces) if args.save_passing_traces else None
    if passing_dir and not passing_dir.is_absolute():
        passing_dir = REPO_ROOT / passing_dir

    print(
        f"=== pi-codemode bench | label={args.label} | split={args.split} | tasks={len(tasks)} | "
        f"provider={args.provider}/{args.model} | thinking={args.thinking} | mode={args.codemode_mode} ===",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    t_all = time.monotonic()

    def _run_one(task: TaskSpec) -> dict[str, Any]:
        return run_single_task(
            task,
            run_dir=run_dir,
            provider=args.provider,
            model_arg=args.model,
            endpoint=args.endpoint,
            remote_model_id=remote_model_id,
            thinking=args.thinking,
            codemode_mode=args.codemode_mode,
            max_tokens=args.max_tokens,
            timeout_override=args.timeout,
            passing_traces_dir=passing_dir,
            max_sandbox_errors_for_trace=args.max_sandbox_errors_for_trace,
        )

    if args.workers <= 1:
        for idx, task in enumerate(tasks, start=1):
            res = _run_one(task)
            results.append(res)
            status = "PASS" if res["passed"] else "FAIL"
            m = res["metrics"]
            print(
                f"[{idx:02d}/{len(tasks):02d}] {status} {task.task_id} "
                f"({res['wall_time_s']:.1f}s | turns={m.get('assistant_turns')} | "
                f"cm={m.get('codemode_calls')} | err={m.get('sandbox_errors')} | "
                f"hid={m.get('direct_hidden_tool_violations')}) — {res['grade_detail']}",
                flush=True,
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run_one, t): t for t in tasks}
            for done_cnt, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                res = fut.result()
                results.append(res)
                status = "PASS" if res["passed"] else "FAIL"
                m = res["metrics"]
                print(
                    f"[{done_cnt:02d}/{len(tasks):02d}] {status} {res['task_id']} "
                    f"({res['wall_time_s']:.1f}s | turns={m.get('assistant_turns')} | "
                    f"cm={m.get('codemode_calls')} | err={m.get('sandbox_errors')} | "
                    f"hid={m.get('direct_hidden_tool_violations')}) — {res['grade_detail']}",
                    flush=True,
                )
        # Preserve canonical task order
        order = {t.task_id: i for i, t in enumerate(tasks)}
        results.sort(key=lambda r: order.get(r["task_id"], 9999))

    summary = aggregate_run_summary(results)
    payload = {
        "label": args.label,
        "timestamp_utc": ts,
        "split": args.split,
        "provider": args.provider,
        "model": args.model,
        "remote_model_id": remote_model_id,
        "endpoint": args.endpoint if args.provider == "mac-studio" else None,
        "thinking": args.thinking,
        "codemode_mode": args.codemode_mode,
        "total_wall_time_s": round(time.monotonic() - t_all, 2),
        "summary": summary,
        "tasks": results,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = render_comparison_markdown([payload])
    (run_dir / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"[ok] Saved summary to {summary_path}")
    if passing_dir:
        exported = sum(1 for r in results if r.get("exported_trace"))
        print(f"[ok] Exported {exported}/{len(results)} clean passing trace(s) -> {passing_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
