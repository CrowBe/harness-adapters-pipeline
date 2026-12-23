#!/usr/bin/env python3
"""
Step 04: Identical Before (`baseline`) and After (`adapted`) Local gBench Runner.

Runs the exact same `gbench` workload against a local OpenAI-compatible server
(default: http://localhost:8000/v1 on Mac Studio M1 Max 64GB):
  1. Agentic serving performance (`--serving-only --campaign agentic --no-stress-test`)
  2. Golden Set deterministic smoke tests (`--golden-only`)
  3. Tool-use capability suites (`--evals-only --evals gorilla_apibench t_eval`, plus
     Docker-backed `mcp_atlas` and `terminal_bench` when Docker/OrbStack is active)

Saves structured JSON artifacts under `results/<harness>/` and generates a Markdown
before/after comparison table (`results/<harness>/comparison.md`).

Examples:
    # Preview exact gbench commands without executing
    uv run python scripts/04_run_gbench.py --harness pi --label baseline --dry-run

    # Run gbench preflight checks (zero model calls)
    uv run python scripts/04_run_gbench.py --harness pi --label baseline --preflight

    # Run baseline (serving unmodified base Ornith-1.5-35B-A3B Q4_K_M on localhost:8000)
    uv run python scripts/04_run_gbench.py --harness pi --label baseline

    # Run adapted (after swapping localhost:8000 to the LoRA-merged Q4_K_M GGUF)
    uv run python scripts/04_run_gbench.py --harness pi --label adapted

    # Compare two saved result JSON files directly
    uv run python scripts/04_run_gbench.py --harness pi --compare results/pi/baseline_latest.json results/pi/adapted_latest.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness_tuning.config import (  # noqa: E402
    load_base_config,
    load_harness_config,
    resolve_repo_path,
)


def is_docker_running() -> bool:
    if not shutil.which("docker"):
        return False
    proc = subprocess.run(
        ["docker", "info"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


def query_local_server_models(endpoint: str, api_key: str | None = None) -> list[str]:
    url = endpoint.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    resp = requests.get(url, headers=headers, timeout=5)
    resp.raise_for_status()
    payload = resp.json()
    return [item["id"] for item in payload.get("data", []) if isinstance(item, dict) and "id" in item]


def extract_metrics_from_gbench_dir(step_dir: Path, stdout_text: str) -> tuple[dict[str, float], list[str]]:
    """
    Parse real gBench structured output artifacts (`summary.json`, `eval_*.json`,
    `performance/serve_*.json`) under `step_dir`, falling back to stdout regexes.
    """
    metrics: dict[str, float] = {}
    artifacts: list[str] = []

    for jf in sorted(step_dir.rglob("*.json")):
        rel = str(jf.relative_to(step_dir))
        artifacts.append(rel)
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(data, dict):
            continue

        # 1. Eval suite JSON (`eval_<suite>_*.json`)
        if jf.name.startswith("eval_"):
            for key in ("accuracy", "pass_rate", "score", "overall", "pass@1"):
                val = data.get(key)
                if isinstance(val, (int, float)):
                    metrics["score"] = float(val)
                    break
            if isinstance(data.get("answer_in_thinking_rate"), (int, float)):
                metrics["answer_in_thinking_rate"] = float(data["answer_in_thinking_rate"])

        # 2. Serving performance JSON (`performance/serve_*.json`)
        elif jf.name.startswith("serve_"):
            for key in ("output_throughput", "output_tok_s", "decode_tok_s", "throughput_tok_s"):
                val = data.get(key)
                if isinstance(val, (int, float)):
                    metrics["throughput_tok_s"] = float(val)
                    break
            for key in ("median_ttft_ms", "mean_ttft_ms", "p50_ttft_ms", "ttft_ms"):
                val = data.get(key)
                if isinstance(val, (int, float)):
                    metrics["ttft_ms"] = float(val)
                    break

        # 3. Top-level `summary.json` (covers Golden Set + evals fallback)
        elif jf.name == "summary.json":
            golden = data.get("golden_set") or data.get("golden")
            if isinstance(golden, dict):
                for key in ("pass_rate", "accuracy", "score"):
                    if isinstance(golden.get(key), (int, float)):
                        metrics.setdefault("score", float(golden[key]))
                        break
                if "passed" in golden and "total" in golden and golden["total"]:
                    metrics.setdefault("score", round(100.0 * float(golden["passed"]) / float(golden["total"]), 2))
            # gBench >= 0.5 Golden Set `summary.json` schema (`models[0]`)
            models_list = data.get("models")
            if isinstance(models_list, list) and models_list and isinstance(models_list[0], dict):
                m0 = models_list[0]
                if isinstance(m0.get("accuracy_percent"), (int, float)):
                    metrics.setdefault("score", float(m0["accuracy_percent"]))
                elif isinstance(m0.get("passed_cases"), (int, float)):
                    denom = m0.get("applicable_tasks") or (
                        float(m0.get("passed_cases", 0)) + float(m0.get("failed_cases", 0))
                    )
                    if isinstance(denom, (int, float)) and denom > 0:
                        metrics.setdefault("score", round(100.0 * float(m0["passed_cases"]) / float(denom), 2))
                for k in ("passed_cases", "failed_cases", "error_cases", "applicable_tasks"):
                    if isinstance(m0.get(k), (int, float)):
                        metrics[k] = float(m0[k])

    # Fallback regex extraction from stdout/stderr if no structured JSON matched
    if not metrics:
        patterns = {
            "ttft_ms": r"(?:ttft|time[_\s-]to[_\s-]first[_\s-]token)[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*(?:ms)?",
            "throughput_tok_s": r"(?:throughput|decode|output[_\s-]tok/s)[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*tok/s",
            "score": r"(?:pass@1|pass_rate|accuracy|score|overall)[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*%?",
        }
        lower = stdout_text.lower()
        for key, pat in patterns.items():
            m = re.search(pat, lower)
            if m:
                try:
                    metrics[key] = float(m.group(1))
                except ValueError:
                    pass

    return metrics, artifacts


def build_gbench_commands(
    base_cfg: dict[str, Any],
    harness_cfg: dict[str, Any],
    model_id: str,
    served_model_id: str | None,
    endpoint: str,
    run_dir: Path,
    suites: list[str],
    eval_limit: int | None,
    sandboxes: int,
    skip_campaign: bool,
    skip_golden: bool,
    preflight_only: bool,
    thinking_override: bool | None = None,
    max_output_tokens_override: int | None = None,
) -> list[dict[str, Any]]:
    gb_cfg = harness_cfg["gbench"]
    tokenizer_id = base_cfg["model"]["id"]
    max_tokens = int(
        max_output_tokens_override
        if max_output_tokens_override is not None
        else gb_cfg.get("max_output_tokens", 2048)
    )
    thinking = bool(gb_cfg.get("thinking", False) if thinking_override is None else thinking_override)

    def _base_cmd(step_results_dir: Path) -> list[str]:
        cmd = [
            "gbench",
            "--models",
            model_id,
            "--tokenizer",
            tokenizer_id,
            "--remote-endpoint",
            endpoint,
            "--results-dir",
            str(step_results_dir),
        ]
        if served_model_id and served_model_id != model_id:
            cmd.extend(["--served-model-id", served_model_id])
        return cmd

    if preflight_only:
        eval_suites = [s for s in suites if s != "golden_set"]
        cmd = _base_cmd(run_dir / "preflight") + [
            "--preflight",
            "--evals-only",
            "--evals",
            *eval_suites,
            "--max-output-tokens",
            str(max_tokens),
            "--sandboxes",
            str(sandboxes),
        ]
        return [{"name": "preflight", "kind": "preflight", "cmd": cmd, "step_dir": run_dir / "preflight"}]

    commands: list[dict[str, Any]] = []

    # 1. Serving performance campaign (`--serving-only --campaign agentic --no-stress-test`)
    if not skip_campaign:
        campaign = gb_cfg.get("campaign", "agentic")
        step_dir = run_dir / f"campaign_{campaign}"
        cmd = _base_cmd(step_dir) + [
            "--serving-only",
            "--campaign",
            campaign,
            "--no-stress-test",
        ]
        commands.append({"name": f"campaign:{campaign}", "kind": "campaign", "cmd": cmd, "step_dir": step_dir})

    # 2. Golden Set deterministic smoke tests (`--golden-only`, NOT `--evals golden_set`)
    if not skip_golden and ("golden_set" in suites or gb_cfg.get("include_golden_set", True)):
        step_dir = run_dir / "golden_set"
        cmd = _base_cmd(step_dir) + ["--golden-only"]
        commands.append({"name": "eval:golden_set", "kind": "eval", "suite": "golden_set", "cmd": cmd, "step_dir": step_dir})

    # 3. Academic & tool-use eval suites (`--evals-only --evals <suite> --max-output-tokens N`)
    for suite in suites:
        if suite == "golden_set":
            continue
        step_dir = run_dir / f"eval_{suite}"
        cmd = _base_cmd(step_dir) + [
            "--evals-only",
            "--evals",
            suite,
            "--max-output-tokens",
            str(max_tokens),
        ]
        if thinking:
            cmd.append("--eval-thinking")
        if eval_limit is not None:
            cmd.extend(["--eval-limit", str(eval_limit)])
        if suite in ("mcp_atlas", "terminal_bench"):
            cmd.extend(["--sandboxes", str(sandboxes)])
        commands.append({"name": f"eval:{suite}", "kind": "eval", "suite": suite, "cmd": cmd, "step_dir": step_dir})

    return commands


def run_step(step: dict[str, Any], dry_run: bool) -> dict[str, Any]:
    cmd = step["cmd"]
    step_dir: Path = step["step_dir"]
    print(f"\n[gbench] {step['name']}: {' '.join(cmd)}")
    if dry_run:
        return {"name": step["name"], "kind": step["kind"], "cmd": cmd, "status": "dry_run", "returncode": 0, "metrics": {}}

    step_dir.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed_s = (dt.datetime.now(dt.timezone.utc) - started).total_seconds()
    (step_dir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
    (step_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")

    metrics, artifacts = extract_metrics_from_gbench_dir(step_dir, proc.stdout + "\n" + proc.stderr)
    status = "ok" if proc.returncode == 0 else "failed"
    print(f"         status={status} | rc={proc.returncode} | elapsed={elapsed_s:.1f}s | parsed={metrics}")
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-10:])
        print(f"         [stderr/stdout tail]\n{tail}", file=sys.stderr)

    return {
        "name": step["name"],
        "kind": step["kind"],
        "cmd": cmd,
        "status": status,
        "returncode": proc.returncode,
        "elapsed_seconds": round(elapsed_s, 2),
        "metrics": metrics,
        "artifacts": artifacts,
    }


def generate_comparison_report(
    baseline_path: Path,
    adapted_path: Path,
    out_md_path: Path,
    out_json_path: Path,
) -> dict[str, Any]:
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    adap = json.loads(adapted_path.read_text(encoding="utf-8"))

    base_steps = {s["name"]: s for s in base.get("steps", [])}
    adap_steps = {s["name"]: s for s in adap.get("steps", [])}
    all_names = list(dict.fromkeys([*base_steps.keys(), *adap_steps.keys()]))

    rows: list[dict[str, Any]] = []
    improved_evals = 0
    regressed_evals = 0

    for name in all_names:
        bs = base_steps.get(name, {})
        ad = adap_steps.get(name, {})
        bm = bs.get("metrics", {})
        am = ad.get("metrics", {})

        primary_key = "throughput_tok_s" if name.startswith("campaign:") else "score"
        b_val = bm.get(primary_key)
        a_val = am.get(primary_key)
        delta = (a_val - b_val) if (b_val is not None and a_val is not None) else None
        pct = ((delta / b_val) * 100.0) if (delta is not None and b_val not in (None, 0)) else None

        if name.startswith("eval:") and delta is not None:
            if delta > 0:
                improved_evals += 1
            elif delta < 0:
                regressed_evals += 1

        rows.append(
            {
                "benchmark": name,
                "metric": primary_key,
                "baseline": b_val,
                "adapted": a_val,
                "delta": round(delta, 4) if delta is not None else None,
                "delta_pct": round(pct, 2) if pct is not None else None,
                "baseline_status": bs.get("status", "missing"),
                "adapted_status": ad.get("status", "missing"),
            }
        )

    recommendation = "PUBLISH" if (improved_evals > 0 and regressed_evals == 0) else "REVIEW_BEFORE_PUBLISH"
    comparison = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "harness": adap.get("harness") or base.get("harness"),
        "baseline_file": str(baseline_path),
        "adapted_file": str(adapted_path),
        "baseline_model": base.get("model_id"),
        "adapted_model": adap.get("model_id"),
        "endpoint": adap.get("endpoint") or base.get("endpoint"),
        "docker_active": adap.get("docker_active"),
        "recommendation": recommendation,
        "rows": rows,
    }

    lines = [
        f"# gBench Comparison Report (`{comparison['harness']}`)",
        "",
        f"- **Generated:** `{comparison['generated_at']}`",
        f"- **Endpoint:** `{comparison['endpoint']}`",
        f"- **Baseline model:** `{comparison['baseline_model']}`",
        f"- **Adapted model:** `{comparison['adapted_model']}`",
        f"- **Publish Gate Recommendation:** **{recommendation}**",
        "",
        "| Benchmark | Metric | Baseline | Adapted | Delta | Delta % | Status (Base / Adapted) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        b_str = f"{r['baseline']:.2f}" if r["baseline"] is not None else "N/A"
        a_str = f"{r['adapted']:.2f}" if r["adapted"] is not None else "N/A"
        d_str = f"{r['delta']:+.2f}" if r["delta"] is not None else "N/A"
        p_str = f"{r['delta_pct']:+.1f}%" if r["delta_pct"] is not None else "N/A"
        lines.append(
            f"| `{r['benchmark']}` | `{r['metric']}` | {b_str} | {a_str} | {d_str} | {p_str} | "
            f"{r['baseline_status']} / {r['adapted_status']} |"
        )
    lines.append("")

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(lines), encoding="utf-8")
    out_json_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ok] Wrote comparison report:\n     - {out_md_path}\n     - {out_json_path}")
    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run identical baseline/adapted gBench suites locally.")
    parser.add_argument("--harness", default="pi")
    parser.add_argument("--base-config", default="configs/base_model.yaml")
    parser.add_argument("--label", choices=["baseline", "adapted"], default="baseline")
    parser.add_argument("--endpoint", default=None, help="Override OpenAI-compatible server URL.")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key for authenticated remote servers (falls back to OPENAI_API_KEY).")
    parser.add_argument("--model-id", default=None, help="Logical model ID for gBench metadata (default: base model or served ID).")
    parser.add_argument("--served-model-id", default=None, help="Exact model ID returned by /v1/models if different from --model-id.")
    parser.add_argument("--eval-limit", type=int, default=None, help="Optional cap on total samples per suite.")
    parser.add_argument("--sandboxes", type=int, default=None, help="Max concurrent Docker sandboxes.")
    parser.add_argument("--skip-campaign", action="store_true", help="Skip `--serving-only --campaign agentic` run.")
    parser.add_argument("--skip-golden", action="store_true", help="Skip `--golden-only` deterministic smoke tests.")
    parser.add_argument("--preflight", action="store_true", help="Run `gbench --preflight` checks only (zero model calls).")
    parser.add_argument("--suites", nargs="*", default=None, help="Override list of gBench eval suites.")
    parser.add_argument(
        "--thinking",
        action="store_true",
        default=None,
        help="Enable `--eval-thinking` on capability eval suites (e.g. for Qwen4 thinking-mode evaluation).",
    )
    parser.add_argument(
        "--no-thinking",
        dest="thinking",
        action="store_false",
        help="Force `--eval-thinking` off even if enabled in harness config.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Override `--max-output-tokens` (e.g. 8192 or 16384 for thinking-mode evals).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print exact gBench commands without running them.")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "ADAPTED_JSON"),
        default=None,
        help="Skip execution and generate comparison table from two existing run JSONs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_cfg = load_base_config(args.base_config)
    harness_cfg = load_harness_config(args.harness)
    harness_name = harness_cfg["harness"]["name"]
    gb_cfg = harness_cfg["gbench"]
    model_short = base_cfg["model"].get("short_name", base_cfg["model"]["id"].split("/")[-1])
    model_slug = base_cfg["model"].get("slug", model_short.lower())
    results_dir = resolve_repo_path(gb_cfg["results_dir"]) / model_slug
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        generate_comparison_report(
            Path(args.compare[0]),
            Path(args.compare[1]),
            results_dir / "comparison.md",
            results_dir / "comparison.json",
        )
        return 0

    endpoint = args.endpoint or os.getenv("LOCAL_SERVER_URL") or gb_cfg["endpoint"]
    docker_active = is_docker_running()
    gbench_bin = shutil.which("gbench")

    print(f"=== Step 04: gBench Runner | harness={harness_name} | label={args.label} ===")
    print(f"[env] endpoint={endpoint} | gbench={gbench_bin or 'NOT FOUND'} | docker_active={docker_active}")

    if not args.dry_run and not gbench_bin:
        print(
            "[FAIL] `gbench` CLI not found in PATH. Install gBench first (see docs/RUNBOOK.md).",
            file=sys.stderr,
        )
        return 1

    # Auto-detect served model ID when live
    model_id = args.model_id
    served_model_id = args.served_model_id
    if not args.dry_run:
        api_key = args.api_key or os.getenv("OPENAI_API_KEY")
        try:
            served = query_local_server_models(endpoint, api_key=api_key)
            print(f"[ok] Local server reachable at {endpoint} | models={served}")
            if not served:
                print("[FAIL] Server returned zero models at /v1/models.", file=sys.stderr)
                return 1
            served_model_id = served_model_id or served[0]
            model_id = model_id or served_model_id
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] Local inference server not reachable at {endpoint}: {exc}", file=sys.stderr)
            return 1
    else:
        model_id = model_id or (
            base_cfg["model"]["id"]
            if args.label == "baseline"
            else f"<hf_namespace>/{model_short}-{harness_name}-GGUF"
        )

    # Determine suites (include Docker-backed suites only when Docker is active unless overridden)
    if args.suites:
        suites = list(args.suites)
    else:
        suites = list(gb_cfg["suites"]["core"])
        docker_suites = list(gb_cfg["suites"].get("docker_only", []))
        if docker_active:
            suites.extend(docker_suites)
        else:
            print(f"[info] Docker daemon inactive -> skipping docker-only suites: {docker_suites}")

    if "mcp_atlas" in suites and not os.getenv("GEMINI_API_KEY"):
        print(
            "[warn] GEMINI_API_KEY is not set; `mcp_atlas` claim-judge & search grounding require GEMINI_API_KEY.",
            file=sys.stderr,
        )

    eval_limit = args.eval_limit if args.eval_limit is not None else gb_cfg.get("eval_limit")
    sandboxes = args.sandboxes if args.sandboxes is not None else int(gb_cfg.get("sandboxes", 2))

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = results_dir / f"{args.label}_{ts}"

    commands = build_gbench_commands(
        base_cfg=base_cfg,
        harness_cfg=harness_cfg,
        model_id=model_id,
        served_model_id=served_model_id,
        endpoint=endpoint,
        run_dir=run_dir,
        suites=suites,
        eval_limit=eval_limit,
        sandboxes=sandboxes,
        skip_campaign=args.skip_campaign,
        skip_golden=args.skip_golden,
        preflight_only=args.preflight,
        thinking_override=args.thinking,
        max_output_tokens_override=args.max_output_tokens,
    )

    step_results = [run_step(step, dry_run=args.dry_run) for step in commands]

    summary = {
        "timestamp_utc": ts,
        "harness": harness_name,
        "label": args.label,
        "model_id": model_id,
        "served_model_id": served_model_id,
        "base_model": base_cfg["model"]["id"],
        "endpoint": endpoint,
        "docker_active": docker_active,
        "dry_run": args.dry_run,
        "preflight": args.preflight,
        "suites": suites,
        "steps": step_results,
    }

    if not args.dry_run and not args.preflight:
        run_json = results_dir / f"{args.label}_{ts}.json"
        latest_json = results_dir / f"{args.label}_latest.json"
        payload = json.dumps(summary, indent=2) + "\n"
        run_json.write_text(payload, encoding="utf-8")
        latest_json.write_text(payload, encoding="utf-8")
        print(f"\n[ok] Saved run summary -> {run_json}")

        other_label = "baseline" if args.label == "adapted" else "adapted"
        other_latest = results_dir / f"{other_label}_latest.json"
        if other_latest.exists():
            generate_comparison_report(
                results_dir / "baseline_latest.json",
                results_dir / "adapted_latest.json",
                results_dir / "comparison.md",
                results_dir / "comparison.json",
            )

    failed = [s for s in step_results if s["returncode"] != 0]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
