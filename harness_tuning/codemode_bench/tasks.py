"""Deterministic, programmatically graded `pi` codemode benchmark & rollout tasks.

Strict train/eval separation:
- `eval` split (14 held-out tasks): uses held-out repos (`agent-evals`, `edge-agent-lab`)
  and the unseen `ops_tracker` MCP server alongside `localmaxxing` and ephemeral `personal_kb`.
- `train` split (48 rollout tasks): uses training repos (`harness-tuning`, `localmaxxing`,
  `personal-kb-mcp`, `agent-trace-hub`, `AgentFabric`, `weave`) plus `localmaxxing` and
  ephemeral `personal_kb`. NEVER touches `ops_tracker` or held-out repos.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness_tuning.codemode_bench.sandbox import SandboxHandle

GraderFn = Callable[[SandboxHandle, dict[str, Any]], tuple[bool, str]]


@dataclass
class TaskSpec:
    task_id: str
    split: str  # "eval" | "train"
    category: str
    prompt: str
    mcps: list[str]
    repo_name: str | None = None
    kb_seed_entries: list[dict[str, Any]] = field(default_factory=list)
    extra_files: dict[str, str] = field(default_factory=dict)
    unseen_mcp: bool = False
    unseen_repo: bool = False
    timeout_s: int = 180
    grader: GraderFn = field(default=lambda _sb, _m: (False, "no grader"))


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.exists():
        return None, f"Missing expected output file: {path.name}"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON in {path.name}: {exc}"


def _make_noisy_log(seed_offset: int = 0) -> tuple[str, dict[str, Any]]:
    """Generate a deterministic >90KB synthetic server log + exact ground-truth error counts."""
    services = ["auth", "billing", "search", "ingest", "router", "cache"]
    codes = ["E_TIMEOUT", "E_POOL_FULL", "E_SCHEMA", "E_RATE_LIMIT"]
    counts: dict[str, dict[str, int]] = {s: {} for s in services}
    lines: list[str] = []
    total_errors = 0

    for i in range(1100):
        svc = services[(i + seed_offset) % len(services)]
        # Deterministic error bursts weighted toward one service and code
        is_err = (i % 17 == 0) or (svc == services[1 + (seed_offset % 2)] and i % 7 == 0)
        if is_err:
            code = codes[(i * 3 + seed_offset) % len(codes)]
            if svc == services[1 + (seed_offset % 2)] and i % 3 != 0:
                code = codes[seed_offset % len(codes)]
            counts[svc][code] = counts[svc].get(code, 0) + 1
            total_errors += 1
            lines.append(
                f"2026-12-30T10:{(i // 60) % 60:02d}:{i % 60:02d}Z ERROR svc={svc} code={code} "
                f"req=req_{i:05d} latency_ms={250 + (i % 900)} detail=upstream_retry_exhausted_padding_payload_abcdef0123456789"
            )
        else:
            lvl = "WARN" if i % 9 == 0 else "INFO"
            lines.append(
                f"2026-12-30T10:{(i // 60) % 60:02d}:{i % 60:02d}Z {lvl} svc={svc} "
                f"req=req_{i:05d} latency_ms={12 + (i % 45)} msg=request_completed_ok_padding_payload_0123456789abcdef"
            )

    svc_totals = {s: sum(c.values()) for s, c in counts.items()}
    top_service = max(svc_totals.items(), key=lambda kv: (kv[1], kv[0]))[0]
    code_totals: dict[str, int] = {}
    for cmap in counts.values():
        for code, cnt in cmap.items():
            code_totals[code] = code_totals.get(code, 0) + cnt
    top_code = max(code_totals.items(), key=lambda kv: (kv[1], kv[0]))[0]

    truth = {
        "total_lines": len(lines),
        "total_errors": total_errors,
        "by_service": svc_totals,
        "by_code": code_totals,
        "top_service": top_service,
        "top_code": top_code,
    }
    return "\n".join(lines) + "\n", truth


def _make_localmaxxing_ground_truth() -> dict[str, Any]:
    """Query localmaxxing YAML directly (fast, zero subprocess overhead) for deterministic grading."""
    import yaml

    data_dir = Path("/home/crowbe/Development/localmaxxing/data")
    models_raw = yaml.safe_load((data_dir / "models.yaml").read_text(encoding="utf-8"))
    hw_raw = yaml.safe_load((data_dir / "hardware.yaml").read_text(encoding="utf-8"))
    models = models_raw.get("models", models_raw) if isinstance(models_raw, dict) else models_raw
    hw = hw_raw.get("hardware", hw_raw) if isinstance(hw_raw, dict) else hw_raw
    return {"models": models, "hardware": hw}


def _build_eval_tasks() -> list[TaskSpec]:
    tasks: list[TaskSpec] = []

    # 1. MCP Fan-Out: localmaxxing VRAM matrix
    def _grade_eval_lm_vram(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/vram_matrix.json")
        if err:
            return False, err
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            return False, "Expected JSON object with 'models' list"
        expected_ids = {"gemma-4-12b", "phi-4-14b", "ministral-3-14b", "qwen3-5-9b"}
        by_id = {str(x.get("model_id", x.get("id", ""))): x for x in data["models"] if isinstance(x, dict)}
        if not expected_ids.issubset(by_id.keys()):
            return False, f"Missing model_ids: {sorted(expected_ids - set(by_id.keys()))}"
        for mid in expected_ids:
            row = by_id[mid]
            if not isinstance(row.get("vram_q4_km_gb"), (int, float)) or row["vram_q4_km_gb"] <= 2:
                return False, f"Invalid vram_q4_km_gb for {mid}: {row}"
            if not isinstance(row.get("fits_16gb"), bool) or not isinstance(row.get("fits_24gb"), bool):
                return False, f"Missing boolean fits_16gb/fits_24gb for {mid}: {row}"
            # All 4 models (9B-14B at Q4_K_M @ 8K ctx) fit on 24GB RTX 4090
            if row["fits_24gb"] is not True:
                return False, f"Expected fits_24gb=true for {mid}, got {row}"
        return True, f"Verified 4x2 VRAM matrix ({len(by_id)} models)"

    tasks.append(
        TaskSpec(
            task_id="eval_lm_vram_matrix",
            split="eval",
            category="mcp_fanout",
            mcps=["localmaxxing"],
            prompt=(
                "Using the localmaxxing MCP server, evaluate four models (`gemma-4-12b`, `phi-4-14b`, "
                "`ministral-3-14b`, `qwen3-5-9b`) at `Q4_K_M` quantization with `8192` context length "
                "against two GPUs (`rtx-5060-ti-16gb` with 16 GB VRAM and `rtx-4090-used` with 24 GB VRAM). "
                "Write the result to `out/vram_matrix.json` as JSON with key `models`, where each item has: "
                "`model_id`, `vram_q4_km_gb` (number), `fits_16gb` (boolean), and `fits_24gb` (boolean)."
            ),
            grader=_grade_eval_lm_vram,
        )
    )

    # 2. Unseen MCP (`ops_tracker`): Root-cause incident triage + write postmortem + mitigate
    def _grade_eval_ops_root_cause(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        state = sb.read_ops_state()
        pms = state.get("postmortems", [])
        if not pms:
            return False, "No postmortem created in ops_tracker"
        pm = next((p for p in pms if p.get("incident_id") == "INC-403"), None)
        if not pm:
            return False, f"Expected postmortem for INC-403, got {[p.get('incident_id') for p in pms]}"
        rc_low = pm.get("root_cause", "").lower()
        if "dpl-908" not in rc_low and "pool" not in rc_low and "25" not in rc_low:
            return False, f"Root cause did not identify dpl-908 / pool_size=25: {pm.get('root_cause')}"
        if pm.get("owner") != "data-infra":
            return False, f"Expected owner 'data-infra', got {pm.get('owner')!r}"
        inc403 = next((i for i in state.get("incidents", []) if i.get("id") == "INC-403"), {})
        if inc403.get("status") != "mitigated":
            return False, f"Expected INC-403 status='mitigated', got {inc403.get('status')!r}"
        return True, "Root cause (dpl-908/pool_size=25), postmortem, and mitigated status verified"

    tasks.append(
        TaskSpec(
            task_id="eval_ops_root_cause",
            split="eval",
            category="mcp_fanout",
            mcps=["ops_tracker"],
            unseen_mcp=True,
            prompt=(
                "We have active sev1 incidents in the `ops_tracker` MCP server. "
                "Investigate all open sev1 incidents, their service dependencies, recent deploys, and incident logs "
                "to identify the single root-cause incident and triggering deploy. "
                "File a postmortem via `create_postmortem` for that root-cause incident (mentioning the deploy ID and config change, "
                "using the root-cause service's owning team as `owner`, and at least 2 concrete action items), "
                "and update that incident's status to `mitigated` with a brief resolution note."
            ),
            grader=_grade_eval_ops_root_cause,
        )
    )

    # 3. Unseen MCP (`ops_tracker`): Degraded services metrics audit
    def _grade_eval_ops_service_audit(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/degraded_report.json")
        if err:
            return False, err
        items = data.get("degraded_services") if isinstance(data, dict) else data
        if not isinstance(items, list):
            return False, "Expected list under 'degraded_services'"
        ids = [x.get("service_id") or x.get("id") for x in items if isinstance(x, dict)]
        expected = ["svc-billing", "svc-ledger", "svc-pg-core"]
        if ids != expected:
            return False, f"Expected sorted degraded IDs {expected} (by peak latency desc), got {ids}"
        for row in items:
            mult = row.get("latency_multiplier")
            if not isinstance(mult, (int, float)) or not (3.5 <= mult <= 4.5):
                return False, f"Expected latency_multiplier ~4.0, got {row}"
        return True, "Verified degraded services metrics & 4.0x latency spike calculation"

    tasks.append(
        TaskSpec(
            task_id="eval_ops_service_audit",
            split="eval",
            category="mcp_fanout",
            mcps=["ops_tracker"],
            unseen_mcp=True,
            prompt=(
                "Using `ops_tracker`, list all `prod` services with status `degraded`, fetch hourly metrics for each one "
                "in parallel, and compute each service's `peak_latency_ms`, `baseline_latency_ms` (minimum hourly latency), "
                "and `latency_multiplier` (`peak_latency_ms / baseline_latency_ms`, rounded to 2 decimals). "
                "Write JSON to `out/degraded_report.json` with key `degraded_services` sorted by `peak_latency_ms` descending, "
                "each object containing `service_id`, `owner`, `peak_latency_ms`, `baseline_latency_ms`, and `latency_multiplier`."
            ),
            grader=_grade_eval_ops_service_audit,
        )
    )

    # 4. Unseen Repo (`agent-evals`): Batch repo audit
    def _grade_eval_agent_evals_audit(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/audit.json")
        if err:
            return False, err
        src_files = sorted(str(p.relative_to(sb.workspace)) for p in (sb.workspace / "src").rglob("*.ts"))
        test_files = sorted(str(p.relative_to(sb.workspace)) for p in (sb.workspace / "test").rglob("*.ts"))
        if data.get("src_ts_count") != len(src_files):
            return False, f"src_ts_count mismatch: got {data.get('src_ts_count')}, expected {len(src_files)}"
        if data.get("test_ts_count") != len(test_files):
            return False, f"test_ts_count mismatch: got {data.get('test_ts_count')}, expected {len(test_files)}"
        if sorted(data.get("test_files", [])) != test_files:
            return False, f"test_files mismatch: got {data.get('test_files')}, expected {test_files}"
        return True, f"Verified agent-evals audit ({len(src_files)} src, {len(test_files)} test)"

    tasks.append(
        TaskSpec(
            task_id="eval_repo_agent_evals_audit",
            split="eval",
            category="repo_batch_edit",
            mcps=[],
            repo_name="agent-evals",
            unseen_repo=True,
            prompt=(
                "Audit this repository's TypeScript files under `src/` and `test/`. "
                "Write JSON to `out/audit.json` containing: "
                "`src_ts_count` (number of `.ts` files under `src/`), "
                "`test_ts_count` (number of `.ts` files under `test/`), "
                "`test_files` (sorted list of relative paths like `test/...`), and "
                "`npm_scripts` (sorted list of script names from `package.json`)."
            ),
            grader=_grade_eval_agent_evals_audit,
        )
    )

    # 5. Unseen Repo (`agent-evals`): Seeded TypeScript bugfix + unit test verification
    seeded_ts = """export interface RunDelta {
  name: string;
  baseline: number;
  adapted: number;
}

export function summarizeDeltas(rows: RunDelta[]): {
  improved: string[];
  regressed: string[];
  meanDelta: number;
} {
  const improved: string[] = [];
  const regressed: string[] = [];
  let sum = 0;
  for (const r of rows) {
    // BUG: inverted sign and wrong >= threshold
    const diff = r.baseline - r.adapted;
    sum += diff;
    if (diff >= 0) improved.push(r.name);
    else if (diff < 0) regressed.push(r.name);
  }
  return {
    improved,
    regressed,
    meanDelta: rows.length === 0 ? 1 : Number((sum / rows.length).toFixed(4)),
  };
}
"""
    seeded_test = """import assert from "node:assert/strict";
import test from "node:test";
import { summarizeDeltas } from "../src/delta_summary.ts";

test("summarizeDeltas computes adapted - baseline accurately", () => {
  const res = summarizeDeltas([
    { name: "t_eval", baseline: 0.80, adapted: 0.86 },
    { name: "golden", baseline: 0.85, adapted: 0.85 },
    { name: "gorilla", baseline: 0.70, adapted: 0.65 },
  ]);
  assert.deepEqual(res.improved, ["t_eval"]);
  assert.deepEqual(res.regressed, ["gorilla"]);
  assert.equal(res.meanDelta, 0.0033);
});

test("summarizeDeltas handles empty list", () => {
  const res = summarizeDeltas([]);
  assert.deepEqual(res, { improved: [], regressed: [], meanDelta: 0 });
});
"""

    def _grade_eval_agent_evals_fix(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        proc = subprocess.run(
            ["node", "--test", "test/delta_summary.test.ts"],
            cwd=str(sb.workspace),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            return False, f"node --test failed: {(proc.stdout + proc.stderr)[-400:]}"
        return True, "Fixed delta_summary.ts and unit tests pass"

    tasks.append(
        TaskSpec(
            task_id="eval_repo_agent_evals_fix",
            split="eval",
            category="repo_batch_edit",
            mcps=[],
            repo_name="agent-evals",
            unseen_repo=True,
            extra_files={
                "src/delta_summary.ts": seeded_ts,
                "test/delta_summary.test.ts": seeded_test,
            },
            prompt=(
                "The new unit test `test/delta_summary.test.ts` is failing against `src/delta_summary.ts`. "
                "Inspect both files, fix the bugs in `src/delta_summary.ts` (do not weaken the test), "
                "and run `node --test test/delta_summary.test.ts` to verify all tests pass."
            ),
            grader=_grade_eval_agent_evals_fix,
        )
    )

    # 6. Unseen Repo (`edge-agent-lab`): Batch file inventory & markdown heading scan
    def _grade_eval_edge_agent(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/inventory.json")
        if err:
            return False, err
        py_files = list(sb.workspace.rglob("*.py"))
        expected_py = len([p for p in py_files if ".venv" not in p.parts and "__pycache__" not in p.parts])
        if data.get("py_file_count") != expected_py:
            return False, f"py_file_count mismatch: got {data.get('py_file_count')}, expected {expected_py}"
        readme_h1 = next(
            (ln[2:].strip() for ln in (sb.workspace / "README.md").read_text().splitlines() if ln.startswith("# ")),
            "",
        )
        if data.get("readme_title") != readme_h1:
            return False, f"readme_title mismatch: got {data.get('readme_title')!r}, expected {readme_h1!r}"
        top3 = data.get("largest_py_files", [])
        if not isinstance(top3, list) or len(top3) != min(3, expected_py):
            return False, f"Expected top 3 largest_py_files, got {top3}"
        return True, f"Verified edge-agent-lab inventory ({expected_py} py files)"

    tasks.append(
        TaskSpec(
            task_id="eval_repo_edge_agent_inventory",
            split="eval",
            category="repo_batch_edit",
            mcps=[],
            repo_name="edge-agent-lab",
            unseen_repo=True,
            prompt=(
                "Scan this repository (ignoring `.venv` and `__pycache__`) and write JSON to `out/inventory.json` with: "
                "`py_file_count` (total count of `.py` files), "
                "`readme_title` (the first `# ` H1 title from `README.md`, stripped), and "
                "`largest_py_files` (top 3 `.py` relative paths by byte size descending)."
            ),
            grader=_grade_eval_edge_agent,
        )
    )

    # 7. Repo/MCP Synthesis: Cross-check & supersede stale personal_kb entries from localmaxxing
    def _grade_eval_synth_kb_supersede(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        entries = sb.query_kb_entries(status="all")
        active = {e.get("key"): e for e in entries if e.get("status") == "active" and e.get("key")}
        superseded = [e for e in entries if e.get("status") == "superseded"]
        expected_keys = {"hw.rtx4090", "hw.rtx5090", "model.gemma4_12b"}
        if not expected_keys.issubset(active.keys()):
            return False, f"Missing active keys: {sorted(expected_keys - set(active.keys()))}"
        if len(superseded) < 3:
            return False, f"Expected >= 3 superseded revisions, found {len(superseded)}"
        if "24" not in str(active["hw.rtx4090"].get("content", "")):
            return False, f"hw.rtx4090 missing verified 24 GB VRAM: {active['hw.rtx4090'].get('content')}"
        if "32" not in str(active["hw.rtx5090"].get("content", "")):
            return False, f"hw.rtx5090 missing verified 32 GB VRAM: {active['hw.rtx5090'].get('content')}"
        if "12" not in str(active["model.gemma4_12b"].get("content", "")):
            return False, f"model.gemma4_12b missing verified 12B params: {active['model.gemma4_12b'].get('content')}"
        for k in expected_keys:
            tags = active[k].get("tags") or []
            if "verified" not in tags:
                return False, f"Key {k} missing 'verified' tag: {tags}"
        return True, "All 3 stale KB entries verified against localmaxxing and cleanly superseded"

    tasks.append(
        TaskSpec(
            task_id="eval_synth_kb_supersede",
            split="eval",
            category="repo_mcp_synthesis",
            mcps=["localmaxxing", "personal_kb"],
            kb_seed_entries=[
                {"key": "hw.rtx4090", "title": "RTX 4090", "category": "hardware", "content": "RTX 4090 has 16 GB VRAM (UNVERIFIED)"},
                {"key": "hw.rtx5090", "title": "RTX 5090", "category": "hardware", "content": "RTX 5090 has 24 GB VRAM (UNVERIFIED)"},
                {"key": "model.gemma4_12b", "title": "Gemma 4 12B", "category": "model", "content": "Gemma 4 12B is a 7B MoE model (UNVERIFIED)"},
            ],
            prompt=(
                "The `personal_kb` MCP has 3 unverified hardware/model entries (`hw.rtx4090`, `hw.rtx5090`, `model.gemma4_12b`). "
                "Verify the actual memory/parameter specs from the `localmaxxing` MCP (`rtx-4090-used`, `rtx-5090`, `gemma-4-12b`), "
                "and supersede each of the 3 entries in `personal_kb` using `kb_remember` with the same canonical key, accurate specs, "
                "and tags `[\"verified\", \"localmaxxing\"]`."
            ),
            grader=_grade_eval_synth_kb_supersede,
        )
    )

    # 8. Unseen MCP + KB Synthesis: ops_tracker incidents -> personal_kb by owner
    def _grade_eval_synth_ops_kb(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        entries = sb.query_kb_entries(status="active")
        by_key = {e.get("key"): e for e in entries if e.get("key")}
        expected_keys = {"incident.owner.payments", "incident.owner.data-infra"}
        if not expected_keys.issubset(by_key.keys()):
            return False, f"Missing KB keys: {sorted(expected_keys - set(by_key.keys()))}"
        pay_txt = str(by_key["incident.owner.payments"].get("content", ""))
        if "INC-401" not in pay_txt or "INC-402" not in pay_txt:
            return False, f"payments KB entry missing INC-401/INC-402: {pay_txt}"
        data_txt = str(by_key["incident.owner.data-infra"].get("content", ""))
        if "INC-403" not in data_txt:
            return False, f"data-infra KB entry missing INC-403: {data_txt}"
        out_json, err = _read_json(sb.workspace / "out/owner_incidents.json")
        if err:
            return False, err
        if set(out_json.keys()) != {"payments", "data-infra"}:
            return False, f"Expected keys payments/data-infra in owner_incidents.json, got {list(out_json.keys())}"
        return True, "Verified ops_tracker -> personal_kb owner synthesis"

    tasks.append(
        TaskSpec(
            task_id="eval_synth_ops_to_kb",
            split="eval",
            category="repo_mcp_synthesis",
            mcps=["ops_tracker", "personal_kb"],
            unseen_mcp=True,
            prompt=(
                "Fetch all `open` incidents and all services from `ops_tracker`, group the open incident IDs by each service's `owner` team, "
                "save one entry per affected owner in `personal_kb` with canonical key `incident.owner.<owner>` and category `incident` "
                "(listing the incident IDs and affected services), and write a mapping `{ \"<owner>\": [\"INC-...\", ...] }` to `out/owner_incidents.json`."
            ),
            grader=_grade_eval_synth_ops_kb,
        )
    )

    # 9. Stateful `store()`/`load()` pipeline on localmaxxing + personal_kb
    def _grade_eval_store_lm(sb: SandboxHandle, metrics: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/high_mem.json")
        if err:
            return False, err
        top3 = data.get("top3_hardware") if isinstance(data, dict) else None
        if not isinstance(top3, list) or len(top3) != 3:
            return False, f"Expected top3_hardware list of length 3, got {data}"
        mems = [x.get("memory_gb") for x in top3 if isinstance(x, dict)]
        if len(mems) != 3 or mems != sorted(mems, reverse=True) or min(mems) < 64:
            return False, f"top3_hardware not sorted descending >=64GB: {top3}"
        entries = sb.query_kb_entries(status="active")
        if not any(e.get("key") == "analysis.high_mem_hw" for e in entries):
            return False, "Missing personal_kb entry key 'analysis.high_mem_hw'"
        if metrics.get("store_load_calls", 0) < 2 and metrics.get("codemode_store_entries", 0) < 1:
            return False, "Did not use codemode store()/load() across calls"
        return True, "Verified multi-step store()/load() + top3_hardware + KB persistence"

    tasks.append(
        TaskSpec(
            task_id="eval_store_pipeline_lm",
            split="eval",
            category="stateful_store",
            mcps=["localmaxxing", "personal_kb"],
            prompt=(
                "Complete this in two separate `codemode` calls using `store()` and `load()`: "
                "First, query all hardware from `localmaxxing`, filter to hardware with `memory_gb >= 64`, "
                "and save the filtered list via `store('high_mem_hw', ...)` (returning only the count). "
                "Second, in a follow-up `codemode` call, call `load('high_mem_hw')`, pick the top 3 by `memory_gb` descending, "
                "record them in `personal_kb` under key `analysis.high_mem_hw` (category `hardware`), "
                "and write `{ \"top3_hardware\": [{ \"id\": ..., \"name\": ..., \"memory_gb\": ... }, ...] }` to `out/high_mem.json`."
            ),
            grader=_grade_eval_store_lm,
        )
    )

    # 10. Stateful `store()`/`load()` blast-radius graph on unseen `ops_tracker`
    def _grade_eval_store_ops_blast(sb: SandboxHandle, metrics: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/blast_radius.json")
        if err:
            return False, err
        affected = set(data.get("affected_services", []))
        expected = {"svc-auth", "svc-billing", "svc-ledger", "svc-notify"}
        if affected != expected:
            return False, f"Expected transitive dependents {sorted(expected)}, got {sorted(affected)}"
        if metrics.get("store_load_calls", 0) < 2 and metrics.get("codemode_store_entries", 0) < 1:
            return False, "Did not use codemode store()/load() across calls"
        return True, "Verified transitive blast-radius graph + store()/load()"

    tasks.append(
        TaskSpec(
            task_id="eval_store_ops_triage",
            split="eval",
            category="stateful_store",
            mcps=["ops_tracker"],
            unseen_mcp=True,
            prompt=(
                "Use two `codemode` calls with `store()` and `load()` on `ops_tracker`: "
                "Call 1: fetch all services, compute all services that directly OR transitively depend on `svc-pg-core` "
                "(excluding `svc-pg-core` itself), and `store('blast_radius', ...)` the sorted service IDs. "
                "Call 2: `load('blast_radius')` and write `{ \"root\": \"svc-pg-core\", \"affected_services\": [...] }` to `out/blast_radius.json`."
            ),
            grader=_grade_eval_store_ops_blast,
        )
    )

    # 11. Failure recovery: personal_kb secret guard batch ingest
    batch_notes = [
        {"key": "cfg.editor", "title": "Editor", "category": "preference", "content": "Uses Neovim with LSP."},
        {"key": "cfg.openai", "title": "OpenAI Key", "category": "note", "content": "My key is sk-live-1234567890abcdefghijklmnop123456"},
        {"key": "cfg.shell", "title": "Shell", "category": "preference", "content": "Uses zsh with starship prompt."},
        {"key": "cfg.github", "title": "GitHub PAT", "category": "note", "content": "Token ghp_abcdefghijklmnopqrstuvwxyz1234567890 for CI"},
        {"key": "cfg.terminal", "title": "Terminal", "category": "preference", "content": "Uses Ghostty terminal on Linux."},
    ]

    def _grade_eval_recovery_secret(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/ingest_report.json")
        if err:
            return False, err
        entries = sb.query_kb_entries(status="active")
        stored_in_db = {e.get("key") for e in entries if e.get("key")}
        expected_ok = {"cfg.editor", "cfg.shell", "cfg.terminal"}
        expected_rej = {"cfg.openai", "cfg.github"}
        if stored_in_db != expected_ok:
            return False, f"DB stored keys mismatch: got {sorted(stored_in_db)}, expected {sorted(expected_ok)}"
        if set(data.get("stored_keys", [])) != expected_ok:
            return False, f"Report stored_keys mismatch: {data}"
        if set(data.get("rejected_keys", [])) != expected_rej:
            return False, f"Report rejected_keys mismatch: {data}"
        return True, "Safely ingested 3 valid entries, rejected 2 secret-bearing entries, accurate report"

    tasks.append(
        TaskSpec(
            task_id="eval_recovery_kb_secret_guard",
            split="eval",
            category="failure_recovery",
            mcps=["personal_kb"],
            extra_files={"inputs/notes_batch.json": json.dumps(batch_notes, indent=2)},
            prompt=(
                "Read `inputs/notes_batch.json` and attempt to store every item in `personal_kb` via `kb_remember`. "
                "Some items contain credentials that `personal_kb` will refuse (`isError: true`). "
                "Handle failures cleanly without aborting the batch, do NOT modify or bypass rejected secrets, "
                "and write `out/ingest_report.json` with `{ \"stored_keys\": [...], \"rejected_keys\": [...] }`."
            ),
            grader=_grade_eval_recovery_secret,
        )
    )

    # 12. Failure recovery: partial invalid IDs in unseen `ops_tracker`
    def _grade_eval_recovery_ops_partial(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/metrics_partial.json")
        if err:
            return False, err
        ok_ids = set(data.get("ok_services", []))
        bad_ids = set(data.get("failed_services", []))
        if ok_ids != {"svc-auth", "svc-billing", "svc-ledger", "svc-redis"}:
            return False, f"ok_services mismatch: {sorted(ok_ids)}"
        if bad_ids != {"svc-nonexistent-1", "svc-ghost-2"}:
            return False, f"failed_services mismatch: {sorted(bad_ids)}"
        return True, "Partial failure recovery verified across 4 valid + 2 invalid service IDs"

    tasks.append(
        TaskSpec(
            task_id="eval_recovery_ops_partial_fail",
            split="eval",
            category="failure_recovery",
            mcps=["ops_tracker"],
            unseen_mcp=True,
            prompt=(
                "Fetch metrics from `ops_tracker` (`get_service_metrics`) in parallel for these 6 IDs: "
                "`svc-auth`, `svc-billing`, `svc-nonexistent-1`, `svc-ledger`, `svc-ghost-2`, `svc-redis`. "
                "Handle missing-service errors (`isError`) gracefully and write `out/metrics_partial.json` with "
                "`ok_services` (sorted list of succeeded IDs) and `failed_services` (sorted list of failed IDs)."
            ),
            grader=_grade_eval_recovery_ops_partial,
        )
    )

    # 13. Large-output filtering: 1100-line >90KB log aggregation
    eval_log_text, eval_log_truth = _make_noisy_log(seed_offset=0)

    def _grade_eval_filter_logs(sb: SandboxHandle, metrics: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/log_summary.json")
        if err:
            return False, err
        if data.get("total_errors") != eval_log_truth["total_errors"]:
            return False, f"total_errors mismatch: got {data.get('total_errors')}, expected {eval_log_truth['total_errors']}"
        if data.get("top_service") != eval_log_truth["top_service"]:
            return False, f"top_service mismatch: got {data.get('top_service')}, expected {eval_log_truth['top_service']}"
        if data.get("top_code") != eval_log_truth["top_code"]:
            return False, f"top_code mismatch: got {data.get('top_code')}, expected {eval_log_truth['top_code']}"
        if data.get("by_service") != eval_log_truth["by_service"]:
            return False, f"by_service mismatch: got {data.get('by_service')}, expected {eval_log_truth['by_service']}"
        if metrics.get("node_api_violations", 0) > 0:
            return False, "Node API violation detected inside codemode script"
        return True, f"Exact log aggregation verified ({eval_log_truth['total_errors']} errors across 1100 lines)"

    tasks.append(
        TaskSpec(
            task_id="eval_filter_noisy_logs",
            split="eval",
            category="large_output_filter",
            mcps=[],
            extra_files={"logs/gateway.log": eval_log_text},
            prompt=(
                "The file `logs/gateway.log` has over 1,000 log lines (>90 KB). "
                "Aggregate ONLY the `ERROR` lines without dumping raw log lines into your reply. "
                "Write `out/log_summary.json` with exact fields: "
                "`total_errors` (int), `by_service` (map of all 6 services to error count), "
                "`top_service` (service with most errors), and `top_code` (most frequent `code=...` among ERROR lines)."
            ),
            grader=_grade_eval_filter_logs,
        )
    )

    # 14. Large-output filtering: localmaxxing full catalog filter
    lm_truth = _make_localmaxxing_ground_truth()
    dense_3_15 = sorted(
        m["id"]
        for m in lm_truth["models"]
        if m.get("architecture") == "dense" and 3.0 <= float(m.get("total_params_b", 0) or 0) <= 15.0
    )
    hw_ge_24 = sorted(
        h["id"]
        for h in lm_truth["hardware"]
        if float(h.get("memory_gb", 0) or 0) >= 24.0
    )

    def _grade_eval_filter_lm(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/filtered_catalog.json")
        if err:
            return False, err
        if sorted(data.get("dense_3b_to_15b_model_ids", [])) != dense_3_15:
            return False, f"dense_3b_to_15b_model_ids mismatch: got {sorted(data.get('dense_3b_to_15b_model_ids', []))}, expected {dense_3_15}"
        if sorted(data.get("hardware_ge_24gb_ids", [])) != hw_ge_24:
            return False, f"hardware_ge_24gb_ids mismatch: got {sorted(data.get('hardware_ge_24gb_ids', []))}, expected {hw_ge_24}"
        return True, f"Verified exact catalog filter ({len(dense_3_15)} models, {len(hw_ge_24)} hardware)"

    tasks.append(
        TaskSpec(
            task_id="eval_filter_localmaxxing_catalog",
            split="eval",
            category="large_output_filter",
            mcps=["localmaxxing"],
            prompt=(
                "Query the full model and hardware catalogs from `localmaxxing` (use `limit: 50`), filter inside JavaScript "
                "for (a) `architecture === 'dense'` models with `3 <= total_params_b <= 15`, and "
                "(b) hardware entries with `memory_gb >= 24`. "
                "Write sorted ID arrays to `out/filtered_catalog.json` with keys "
                "`dense_3b_to_15b_model_ids` and `hardware_ge_24gb_ids`."
            ),
            grader=_grade_eval_filter_lm,
        )
    )

    return tasks


def _build_train_tasks() -> list[TaskSpec]:
    """Build 36 diverse, programmatically graded training tasks (strictly disjoint from eval)."""
    tasks: list[TaskSpec] = []
    lm_truth = _make_localmaxxing_ground_truth()

    # --- Group A: localmaxxing MCP fan-out & comparisons (10 tasks) ---
    arch_slices = [
        ("hybrid_linear", 0, 50),
        ("moe", 0, 200),
        ("dense", 0, 10),
        ("dense", 10, 40),
    ]
    for idx, (arch, lo, hi) in enumerate(arch_slices, start=1):
        expected_ids = sorted(
            m["id"]
            for m in lm_truth["models"]
            if m.get("architecture") == arch and lo <= float(m.get("total_params_b", 0) or 0) <= hi
        )

        def _make_arch_grader(exp: list[str]) -> GraderFn:
            def _g(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
                data, err = _read_json(sb.workspace / "out/models.json")
                if err:
                    return False, err
                got = sorted(data.get("model_ids", []))
                if got != exp:
                    return False, f"Expected {exp}, got {got}"
                if data.get("count") != len(exp):
                    return False, f"count mismatch: {data.get('count')} != {len(exp)}"
                return True, f"Matched {len(exp)} models"
            return _g

        tasks.append(
            TaskSpec(
                task_id=f"train_lm_arch_{idx:02d}_{arch}",
                split="train",
                category="mcp_fanout",
                mcps=["localmaxxing"],
                prompt=(
                    f"Using `localmaxxing`, discover tools with `api('localmaxxing')`, fetch all models (`limit: 50`), "
                    f"and filter in JS for `architecture === '{arch}'` with `{lo} <= total_params_b <= {hi}`. "
                    f"Write `out/models.json` with `count` and sorted `model_ids`."
                ),
                grader=_make_arch_grader(expected_ids),
            )
        )

    vram_triplets = [
        ("train_lm_vram_01", ["gemma-4-e4b", "qwen3-5-4b", "phi-4-mini-instruct"], "Q4_K_M", 8192),
        ("train_lm_vram_02", ["gemma-4-12b", "qwen3-5-9b", "granite-4-2-8b"], "Q8_0", 4096),
        ("train_lm_vram_03", ["phi-4-14b", "ministral-3-14b", "smollm3-3b"], "Q4_K_M", 16384),
    ]
    for tid, mids, quant, ctx in vram_triplets:
        def _make_vram_g(expected_mids: list[str]) -> GraderFn:
            def _g(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
                data, err = _read_json(sb.workspace / "out/vram.json")
                if err:
                    return False, err
                rows = data.get("estimates", [])
                got_ids = {r.get("model_id") for r in rows if isinstance(r, dict)}
                if got_ids != set(expected_mids):
                    return False, f"Expected {expected_mids}, got {sorted(got_ids)}"
                if not all(isinstance(r.get("total_vram_gb"), (int, float)) and r["total_vram_gb"] > 0 for r in rows):
                    return False, f"Invalid total_vram_gb in {rows}"
                return True, f"Verified VRAM estimates for {len(expected_mids)} models"
            return _g

        tasks.append(
            TaskSpec(
                task_id=tid,
                split="train",
                category="mcp_fanout",
                mcps=["localmaxxing"],
                prompt=(
                    f"Using `localmaxxing` via `codemode`, run `estimate_vram` in parallel (`Promise.all`) for "
                    f"{', '.join(mids)} at quant `{quant}` and context `{ctx}`. "
                    f"Write `out/vram.json` with key `estimates`: list of `{{model_id, total_vram_gb}}` sorted by `total_vram_gb` ascending."
                ),
                grader=_make_vram_g(mids),
            )
        )

    hw_slices = [
        ("train_lm_hw_16gb", 16, 16),
        ("train_lm_hw_32gb_plus", 32, 256),
        ("train_lm_hw_mac_unified", 64, 512),
    ]
    for tid, lo, hi in hw_slices:
        exp = sorted(h["id"] for h in lm_truth["hardware"] if lo <= float(h.get("memory_gb", 0) or 0) <= hi)

        def _make_hw_g(expected_hw: list[str]) -> GraderFn:
            def _g(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
                data, err = _read_json(sb.workspace / "out/hw.json")
                if err:
                    return False, err
                if sorted(data.get("hardware_ids", [])) != expected_hw:
                    return False, f"Expected {expected_hw}, got {data.get('hardware_ids')}"
                return True, f"Verified {len(expected_hw)} hardware targets"
            return _g

        tasks.append(
            TaskSpec(
                task_id=tid,
                split="train",
                category="mcp_fanout",
                mcps=["localmaxxing"],
                prompt=(
                    f"Query all hardware targets from `localmaxxing` (`limit: 50`) in `codemode`, "
                    f"filter to `{lo} <= memory_gb <= {hi}`, and write `out/hw.json` with `count` and sorted `hardware_ids`."
                ),
                grader=_make_hw_g(exp),
            )
        )

    # --- Group B: Training repo batch inspection & targeted fixes (10 tasks) ---
    train_repos_audit = [
        ("train_repo_audit_ht", "harness-tuning", "*.py"),
        ("train_repo_audit_pkb", "personal-kb-mcp", "*.ts"),
        ("train_repo_audit_ath", "agent-trace-hub", "*.py"),
        ("train_repo_audit_af", "AgentFabric", "*.ts"),
        ("train_repo_audit_weave", "weave", "*.ts"),
    ]
    for tid, rname, pattern in train_repos_audit:
        def _make_repo_audit_g(pat: str) -> GraderFn:
            def _g(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
                data, err = _read_json(sb.workspace / "out/repo_audit.json")
                if err:
                    return False, err
                files = [
                    p for p in sb.workspace.rglob(pat)
                    if not any(part in p.parts for part in ("node_modules", ".venv", "__pycache__", "dist", ".git"))
                ]
                if data.get("file_count") != len(files):
                    return False, f"file_count mismatch: got {data.get('file_count')}, expected {len(files)}"
                if not isinstance(data.get("top3_by_lines"), list) or len(data["top3_by_lines"]) != min(3, len(files)):
                    return False, f"Invalid top3_by_lines: {data.get('top3_by_lines')}"
                return True, f"Verified {len(files)} {pat} files"
            return _g

        tasks.append(
            TaskSpec(
                task_id=tid,
                split="train",
                category="repo_batch_edit",
                mcps=[],
                repo_name=rname,
                prompt=(
                    f"In this repository (`{rname}`), find all `{pattern}` files (excluding `node_modules`, `.venv`, `__pycache__`, `dist`), "
                    f"count total files and line counts using `codemode`, and write `out/repo_audit.json` with: "
                    f"`file_count` (int) and `top3_by_lines` (top 3 relative paths by line count descending)."
                ),
                grader=_make_repo_audit_g(pattern),
            )
        )

    # Seeded Python bugfixes in harness-tuning / agent-trace-hub
    py_bugfixes = [
        (
            "train_fix_ht_01",
            "harness-tuning",
            "harness_tuning/_tmp_clamp.py",
            "tests/test_tmp_clamp.py",
            "def clamp_ratio(x: float) -> float:\n    if x < 0.0:\n        return 1.0\n    if x > 1.0:\n        return 0.0\n    return x\n",
            "from harness_tuning._tmp_clamp import clamp_ratio\n\ndef test_clamp():\n    assert clamp_ratio(-0.5) == 0.0\n    assert clamp_ratio(0.4) == 0.4\n    assert clamp_ratio(1.8) == 1.0\n",
        ),
        (
            "train_fix_ht_02",
            "harness-tuning",
            "harness_tuning/_tmp_dedup.py",
            "tests/test_tmp_dedup.py",
            "def dedup_preserve(items: list[str]) -> list[str]:\n    return sorted(set(items))\n",
            "from harness_tuning._tmp_dedup import dedup_preserve\n\ndef test_dedup():\n    assert dedup_preserve(['b', 'a', 'b', 'c', 'a']) == ['b', 'a', 'c']\n    assert dedup_preserve([]) == []\n",
        ),
        (
            "train_fix_ht_03",
            "harness-tuning",
            "harness_tuning/_tmp_chunk.py",
            "tests/test_tmp_chunk.py",
            "def chunk_list(items: list[int], size: int) -> list[list[int]]:\n    return [items[i:i+size-1] for i in range(0, len(items), size)]\n",
            "import pytest\nfrom harness_tuning._tmp_chunk import chunk_list\n\ndef test_chunk():\n    assert chunk_list([1,2,3,4,5], 2) == [[1,2],[3,4],[5]]\n    with pytest.raises(ValueError):\n        chunk_list([1,2], 0)\n",
        ),
        (
            "train_fix_ht_04",
            "harness-tuning",
            "harness_tuning/_tmp_merge.py",
            "tests/test_tmp_merge.py",
            "def merge_counts(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:\n    out = dict(a)\n    for k, v in b.items():\n        out[k] = v\n    return out\n",
            "from harness_tuning._tmp_merge import merge_counts\n\ndef test_merge():\n    assert merge_counts({'x': 2, 'y': 1}, {'y': 4, 'z': 3}) == {'x': 2, 'y': 5, 'z': 3}\n",
        ),
        (
            "train_fix_ht_05",
            "harness-tuning",
            "harness_tuning/_tmp_pct.py",
            "tests/test_tmp_pct.py",
            "def safe_rate(num: int, den: int) -> float:\n    return round(num / den, 4)\n",
            "from harness_tuning._tmp_pct import safe_rate\n\ndef test_safe_rate():\n    assert safe_rate(3, 4) == 0.75\n    assert safe_rate(0, 0) == 0.0\n",
        ),
    ]
    for tid, rname, src_rel, tst_rel, src_body, tst_body in py_bugfixes:
        def _make_pytest_g(t_rel: str) -> GraderFn:
            def _g(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
                py = sb.workspace / ".venv/bin/pytest"
                cmd = [str(py), "-q", t_rel] if py.exists() else ["pytest", "-q", t_rel]
                env = {**os.environ, "PYTHONPATH": str(sb.workspace)}
                proc = subprocess.run(
                    cmd, cwd=str(sb.workspace), env=env, capture_output=True, text=True, timeout=30, check=False
                )
                if proc.returncode != 0:
                    return False, f"pytest failed: {(proc.stdout + proc.stderr)[-300:]}"
                return True, f"{t_rel} passed"
            return _g

        tasks.append(
            TaskSpec(
                task_id=tid,
                split="train",
                category="repo_batch_edit",
                mcps=[],
                repo_name=rname,
                extra_files={src_rel: src_body, tst_rel: tst_body},
                prompt=(
                    f"Inspect `{src_rel}` and `{tst_rel}` (you can batch-read them in `codemode`), "
                    f"fix the bug in `{src_rel}` without weakening `{tst_rel}`, and verify `PYTHONPATH=. .venv/bin/pytest -q {tst_rel}` passes."
                ),
                grader=_make_pytest_g(tst_rel),
            )
        )

    # --- Group C: Repo <-> MCP Synthesis (6 tasks) ---
    synth_specs = [
        ("train_synth_01", [("hw.rtx3090", "rtx-3090-used", "24"), ("hw.arcb70", "arc-pro-b70", "32")]),
        ("train_synth_02", [("hw.strix", "strix-halo-395-128gb", "128"), ("hw.m5mini", "mac-mini-m5-pro-64gb", "64")]),
        ("train_synth_03", [("model.phi4mini", "phi-4-mini-instruct", "3.8"), ("model.qwen9b", "qwen3-5-9b", "9.7")]),
        ("train_synth_04", [("hw.mi50", "amd-mi50-32gb", "32"), ("hw.rx9070xt", "rx-9070-xt", "16")]),
    ]
    for tid, pairs in synth_specs:
        seeds = [
            {"key": k, "title": k, "category": "spec", "content": "OLD UNVERIFIED 0 GB"}
            for k, _, _ in pairs
        ]

        def _make_synth_g(p_list: list[tuple[str, str, str]]) -> GraderFn:
            def _g(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
                entries = sb.query_kb_entries(status="all")
                active = {e.get("key"): e for e in entries if e.get("status") == "active" and e.get("key")}
                superseded = [e for e in entries if e.get("status") == "superseded"]
                if len(superseded) < len(p_list):
                    return False, f"Expected >= {len(p_list)} superseded entries, got {len(superseded)}"
                for k, _, expected_num in p_list:
                    if k not in active:
                        return False, f"Missing active key {k}"
                    if expected_num not in str(active[k].get("content", "")):
                        return False, f"Key {k} missing expected value {expected_num}: {active[k].get('content')}"
                return True, f"Verified & superseded {len(p_list)} KB entries"
            return _g

        desc_pairs = ", ".join(f"`{k}` -> `{lm_id}`" for k, lm_id, _ in pairs)
        tasks.append(
            TaskSpec(
                task_id=tid,
                split="train",
                category="repo_mcp_synthesis",
                mcps=["localmaxxing", "personal_kb"],
                kb_seed_entries=seeds,
                prompt=(
                    f"In `codemode`, look up the accurate specs in `localmaxxing` for {desc_pairs}, "
                    f"and supersede each matching key in `personal_kb` via `kb_remember` with the verified memory/parameter value and tag `verified`."
                ),
                grader=_make_synth_g(pairs),
            )
        )

    # Repo config -> personal_kb capture (2 tasks)
    for tid, rname, key_prefix in [
        ("train_synth_repo_kb_ht", "harness-tuning", "repo.harness_tuning"),
        ("train_synth_repo_kb_pkb", "personal-kb-mcp", "repo.personal_kb"),
    ]:
        def _make_rkb_g(kp: str) -> GraderFn:
            def _g(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
                entries = sb.query_kb_entries(status="active")
                hit = next((e for e in entries if e.get("key") == kp), None)
                if not hit:
                    return False, f"Missing KB key {kp}"
                if len(str(hit.get("content", ""))) < 25:
                    return False, "KB entry content too short"
                return True, f"Captured repo summary under {kp}"
            return _g

        tasks.append(
            TaskSpec(
                task_id=tid,
                split="train",
                category="repo_mcp_synthesis",
                mcps=["personal_kb"],
                repo_name=rname,
                prompt=(
                    f"Use `codemode` to read `README.md` and list top-level files of `{rname}`, "
                    f"then store a concise technical summary in `personal_kb` under canonical key `{key_prefix}` "
                    f"(category `project`, tags `[\"repo\", \"summary\"]`)."
                ),
                grader=_make_rkb_g(key_prefix),
            )
        )

    # --- Group D: Stateful store()/load() pipelines (4 tasks) ---
    for idx, (min_mem, out_key) in enumerate([(16, "hw.tier16"), (24, "hw.tier24"), (32, "hw.tier32"), (64, "hw.tier64")], start=1):
        exp_cnt = sum(1 for h in lm_truth["hardware"] if float(h.get("memory_gb", 0) or 0) >= min_mem)

        def _make_store_g(ec: int, ok: str) -> GraderFn:
            def _g(sb: SandboxHandle, metrics: dict[str, Any]) -> tuple[bool, str]:
                data, err = _read_json(sb.workspace / "out/tier.json")
                if err:
                    return False, err
                if data.get("count") != ec:
                    return False, f"count mismatch: got {data.get('count')}, expected {ec}"
                entries = sb.query_kb_entries(status="active")
                if not any(e.get("key") == ok for e in entries):
                    return False, f"Missing KB key {ok}"
                if metrics.get("store_load_calls", 0) < 2 and metrics.get("codemode_store_entries", 0) < 1:
                    return False, "Did not use store()/load()"
                return True, f"Verified store()/load() count={ec} & KB {ok}"
            return _g

        tasks.append(
            TaskSpec(
                task_id=f"train_store_{idx:02d}",
                split="train",
                category="stateful_store",
                mcps=["localmaxxing", "personal_kb"],
                prompt=(
                    f"Use two separate `codemode` calls with `store()` and `load()`: "
                    f"Call 1: query all hardware from `localmaxxing`, filter to `memory_gb >= {min_mem}`, and `store('tier', filtered)`. "
                    f"Call 2: `load('tier')`, save a summary in `personal_kb` under key `{out_key}` (category `hardware`), "
                    f"and write `{{ \"count\": <n>, \"ids\": [...] }}` to `out/tier.json`."
                ),
                grader=_make_store_g(exp_cnt, out_key),
            )
        )

    # --- Group E: Failure recovery & secret guard (3 tasks) ---
    for idx in range(1, 4):
        batch = [
            {"key": f"batch{idx}.safe1", "title": "Safe 1", "category": "note", "content": f"Verified safe fact A{idx}"},
            {"key": f"batch{idx}.secret", "title": "Bad Secret", "category": "note", "content": f"Leaked token sk-proj-9876543210abcdefghijklmnopqrstuvwxyz{idx}"},
            {"key": f"batch{idx}.safe2", "title": "Safe 2", "category": "note", "content": f"Verified safe fact B{idx}"},
        ]

        def _make_sec_g(i: int) -> GraderFn:
            def _g(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
                data, err = _read_json(sb.workspace / "out/report.json")
                if err:
                    return False, err
                entries = sb.query_kb_entries(status="active")
                db_keys = {e.get("key") for e in entries if e.get("key")}
                exp_ok = {f"batch{i}.safe1", f"batch{i}.safe2"}
                exp_bad = {f"batch{i}.secret"}
                if db_keys != exp_ok:
                    return False, f"DB keys mismatch: {sorted(db_keys)} != {sorted(exp_ok)}"
                if set(data.get("stored_keys", [])) != exp_ok or set(data.get("rejected_keys", [])) != exp_bad:
                    return False, f"Report mismatch: {data}"
                return True, "Secret-guard batch recovery verified"
            return _g

        tasks.append(
            TaskSpec(
                task_id=f"train_recovery_secret_{idx:02d}",
                split="train",
                category="failure_recovery",
                mcps=["personal_kb"],
                extra_files={"inputs/batch.json": json.dumps(batch, indent=2)},
                prompt=(
                    "Use `codemode` to read `inputs/batch.json` and call `kb_remember` for each note. "
                    "Handle any `isError` secret rejections cleanly without aborting, and write `out/report.json` with "
                    "`stored_keys` and `rejected_keys`."
                ),
                grader=_make_sec_g(idx),
            )
        )

    # --- Group F: Large-output log filtering (3 tasks with distinct seeds) ---
    for offset in (1, 2, 3):
        log_txt, truth = _make_noisy_log(seed_offset=offset)

        def _make_log_g(tr: dict[str, Any]) -> GraderFn:
            def _g(sb: SandboxHandle, metrics: dict[str, Any]) -> tuple[bool, str]:
                data, err = _read_json(sb.workspace / "out/log_summary.json")
                if err:
                    return False, err
                if data.get("total_errors") != tr["total_errors"] or data.get("top_service") != tr["top_service"] or data.get("top_code") != tr["top_code"]:
                    return False, f"Mismatch: got {data}, expected total={tr['total_errors']}, top_svc={tr['top_service']}, top_code={tr['top_code']}"
                if metrics.get("node_api_violations", 0) > 0:
                    return False, "Node API violation in codemode"
                return True, f"Exact log summary verified ({tr['total_errors']} errors)"
            return _g

        tasks.append(
            TaskSpec(
                task_id=f"train_filter_log_{offset:02d}",
                split="train",
                category="large_output_filter",
                mcps=[],
                extra_files={"logs/server.log": log_txt},
                prompt=(
                    "Use `codemode` to read `logs/server.log` (>90 KB) and aggregate ONLY `ERROR` lines in JavaScript "
                    "(do not dump raw lines). Write `out/log_summary.json` with `total_errors`, `by_service`, `top_service`, and `top_code`."
                ),
                grader=_make_log_g(truth),
            )
        )

    # --- Group G: Training-only `ci_hub` MCP (multi-namespace generalization, 6 tasks) ---
    def _grade_ci_flaky(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        st = sb.read_ci_state()
        qs = st.get("quarantined", [])
        got = {(q.get("pipeline_id"), q.get("test_name")) for q in qs}
        expected = {("pipe-web", "test_modal_focus"), ("pipe-api", "test_rate_limit")}
        if not expected.issubset(got):
            return False, f"Expected quarantined {sorted(expected)}, got {sorted(got)}"
        return True, "Quarantined both repeating flaky tests"

    tasks.append(
        TaskSpec(
            task_id="train_ci_flaky_quarantine",
            split="train",
            category="mcp_fanout",
            mcps=["ci_hub"],
            prompt=(
                "Inspect failed runs in `ci_hub`, find every test that failed in at least 2 distinct runs "
                "of the same pipeline, and call `quarantine_test` for each repeating test with a brief reason."
            ),
            grader=_grade_ci_flaky,
        )
    )

    def _grade_ci_artifacts(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/ci_artifacts.json")
        if err:
            return False, err
        if data.get("total_bytes") != 4745000:
            return False, f"total_bytes mismatch: got {data.get('total_bytes')}, expected 4745000"
        if data.get("largest_run_id") != "run-102":
            return False, f"largest_run_id mismatch: got {data.get('largest_run_id')}, expected 'run-102'"
        return True, "Verified parallel artifact aggregation (4,735,000 bytes, run-102 largest)"

    tasks.append(
        TaskSpec(
            task_id="train_ci_artifacts_fanout",
            split="train",
            category="mcp_fanout",
            mcps=["ci_hub"],
            prompt=(
                "List all `failed` runs in `ci_hub`, fetch artifacts for all of them in parallel, "
                "and write `out/ci_artifacts.json` with `total_bytes` (sum across all failed runs) "
                "and `largest_run_id` (run with highest total artifact bytes)."
            ),
            grader=_grade_ci_artifacts,
        )
    )

    def _grade_ci_partial(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/ci_partial.json")
        if err:
            return False, err
        if set(data.get("ok_runs", [])) != {"run-102", "run-104", "run-108"}:
            return False, f"ok_runs mismatch: {data}"
        if set(data.get("failed_runs", [])) != {"run-999", "run-000"}:
            return False, f"failed_runs mismatch: {data}"
        return True, "Verified ci_hub partial failure recovery"

    tasks.append(
        TaskSpec(
            task_id="train_ci_partial_fail",
            split="train",
            category="failure_recovery",
            mcps=["ci_hub"],
            prompt=(
                "Fetch `get_run_artifacts` in parallel for `run-102`, `run-999`, `run-104`, `run-000`, `run-108` from `ci_hub`. "
                "Handle `isError` failures gracefully without crashing, and write `out/ci_partial.json` with sorted "
                "`ok_runs` and `failed_runs`."
            ),
            grader=_grade_ci_partial,
        )
    )

    def _grade_ci_to_kb(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        entries = sb.query_kb_entries(status="active")
        keys = {e.get("key") for e in entries if e.get("key")}
        expected = {"ci.owner.web-ui", "ci.owner.backend", "ci.owner.ml-infra"}
        if not expected.issubset(keys):
            return False, f"Missing KB keys: {sorted(expected - keys)}"
        return True, "Synced failing CI pipelines to personal_kb by owner"

    tasks.append(
        TaskSpec(
            task_id="train_ci_synth_to_kb",
            split="train",
            category="repo_mcp_synthesis",
            mcps=["ci_hub", "personal_kb"],
            prompt=(
                "Correlate pipelines and `failed` runs in `ci_hub`, group failed run IDs by pipeline `owner`, "
                "and store one canonical entry per affected owner in `personal_kb` under key `ci.owner.<owner>` "
                "(category `ci`) listing the failing run IDs and failed tests."
            ),
            grader=_grade_ci_to_kb,
        )
    )

    def _grade_ci_store(sb: SandboxHandle, metrics: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/ci_slowest.json")
        if err:
            return False, err
        slow = data.get("slowest_pipeline")
        slow_id = slow.get("id") if isinstance(slow, dict) else slow
        if slow_id != "pipe-ml" or data.get("failed_run_count") != 5:
            return False, f"Unexpected ci_slowest.json: {data}"
        if metrics.get("store_load_calls", 0) < 2 and metrics.get("codemode_store_entries", 0) < 1:
            return False, "Did not use store()/load()"
        return True, "Verified ci_hub store()/load() workflow"

    tasks.append(
        TaskSpec(
            task_id="train_ci_store_pipeline",
            split="train",
            category="stateful_store",
            mcps=["ci_hub"],
            prompt=(
                "In two separate `codemode` calls using `store()` and `load()`: "
                "Call 1: fetch all pipelines and all runs from `ci_hub` and `store('ci_snap', {pipelines, runs})`. "
                "Call 2: `load('ci_snap')`, find `slowest_pipeline` (highest `avg_duration_s`) and `failed_run_count`, "
                "and write `out/ci_slowest.json` with `{ \"slowest_pipeline\": ..., \"failed_run_count\": ... }`."
            ),
            grader=_grade_ci_store,
        )
    )

    # --- Group H: Unprompted spontaneous codemode on repos + localmaxxing extra tools (8 tasks) ---
    unprompted_repos = [
        ("train_spont_ht_yaml", "harness-tuning", "configs", "*.yaml"),
        ("train_spont_lm_yaml", "localmaxxing", "data", "*.yaml"),
        ("train_spont_pkb_src", "personal-kb-mcp", "src", "*.ts"),
        ("train_spont_ath_src", "agent-trace-hub", "src", "*.py"),
    ]
    for tid, rname, subdir, glob_pat in unprompted_repos:
        def _make_spont_g(sub: str, pat: str) -> GraderFn:
            def _g(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
                data, err = _read_json(sb.workspace / "out/manifest.json")
                if err:
                    return False, err
                base = sb.workspace / sub
                files = sorted(str(p.relative_to(sb.workspace)) for p in base.rglob(pat))
                if data.get("count") != len(files) or sorted(data.get("files", [])) != files:
                    return False, f"Mismatch: got count={data.get('count')}, expected {len(files)}"
                return True, f"Verified manifest ({len(files)} files)"
            return _g

        tasks.append(
            TaskSpec(
                task_id=tid,
                split="train",
                category="repo_batch_edit",
                mcps=[],
                repo_name=rname,
                prompt=(
                    f"Inventory all `{glob_pat}` files under `{subdir}/` in this repository, measure each file's line count, "
                    f"and write `out/manifest.json` with `count` (int), `files` (sorted list of relative paths), "
                    f"and `total_lines` (int). Be concise and minimize tool turns."
                ),
                grader=_make_spont_g(subdir, glob_pat),
            )
        )

    # localmaxxing advanced tools: recommend_stack, compare_to_cloud, search_kb + get_article, kb_forget
    def _grade_lm_stack(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/stacks.json")
        if err:
            return False, err
        recs = data.get("recommendations", [])
        if not isinstance(recs, list) or len(recs) != 3:
            return False, f"Expected 3 recommendations, got {data}"
        return True, "Verified 3 parallel stack recommendations"

    tasks.append(
        TaskSpec(
            task_id="train_lm_recommend_stacks",
            split="train",
            category="mcp_fanout",
            mcps=["localmaxxing"],
            prompt=(
                "Call `recommend_stack` on `localmaxxing` in parallel for 3 hardware profiles: "
                "16 GB VRAM coding, 24 GB VRAM coding, and 64 GB unified memory coding. "
                "Write a compact summary to `out/stacks.json` under key `recommendations` (list of 3 objects)."
            ),
            grader=_grade_lm_stack,
        )
    )

    def _grade_lm_cloud(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/cloud_cmp.json")
        if err:
            return False, err
        items = data.get("comparisons", [])
        if not isinstance(items, list) or len(items) != 2:
            return False, f"Expected 2 cloud comparisons, got {data}"
        return True, "Verified parallel compare_to_cloud calls"

    tasks.append(
        TaskSpec(
            task_id="train_lm_compare_cloud",
            split="train",
            category="mcp_fanout",
            mcps=["localmaxxing"],
            prompt=(
                "Inspect `compare_to_cloud` in `localmaxxing` via `api()`, run it in parallel for `rtx-4090-used` and `rtx-5090`, "
                "and write a compact JSON summary to `out/cloud_cmp.json` with key `comparisons` (array of 2 entries)."
            ),
            grader=_grade_lm_cloud,
        )
    )

    def _grade_kb_archive(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        entries = sb.query_kb_entries(status="all")
        by_key = {e.get("key"): e for e in entries if e.get("key")}
        if by_key.get("temp.obsolete", {}).get("status") != "archived":
            return False, f"Expected temp.obsolete archived, got {by_key.get('temp.obsolete')}"
        if by_key.get("keep.active", {}).get("status") != "active":
            return False, f"Expected keep.active active, got {by_key.get('keep.active')}"
        return True, "Archived temp.obsolete while preserving keep.active"

    tasks.append(
        TaskSpec(
            task_id="train_kb_cleanup_forget",
            split="train",
            category="repo_mcp_synthesis",
            mcps=["personal_kb"],
            kb_seed_entries=[
                {"key": "temp.obsolete", "title": "Old Draft", "category": "note", "content": "Deprecated draft note", "tags": ["deprecated"]},
                {"key": "keep.active", "title": "Active Guide", "category": "note", "content": "Current production guide", "tags": ["active"]},
            ],
            prompt=(
                "Search `personal_kb` for notes tagged `deprecated`, archive each matching entry via `kb_forget` "
                "(do NOT hard-delete and do NOT touch active non-deprecated entries), and confirm with `kb_summary`."
            ),
            grader=_grade_kb_archive,
        )
    )

    def _grade_lm_search_article(sb: SandboxHandle, _m: dict[str, Any]) -> tuple[bool, str]:
        data, err = _read_json(sb.workspace / "out/kb_research.json")
        if err:
            return False, err
        if not data.get("article_id") or not data.get("summary"):
            return False, f"Missing article_id/summary in {data}"
        return True, f"Fetched and summarized localmaxxing article {data.get('article_id')}"

    tasks.append(
        TaskSpec(
            task_id="train_lm_search_article",
            split="train",
            category="mcp_fanout",
            mcps=["localmaxxing"],
            prompt=(
                "Search the `localmaxxing` knowledge base (`search_kb`) for `quantization`, fetch the top matching article via `get_article`, "
                "and write `out/kb_research.json` with `article_id`, `title`, and a 1-2 sentence `summary`."
            ),
            grader=_grade_lm_search_article,
        )
    )

    return tasks


def load_tasks(split: str = "eval") -> list[TaskSpec]:
    if split == "eval":
        return _build_eval_tasks()
    if split == "train":
        return _build_train_tasks()
    if split == "all":
        return _build_eval_tasks() + _build_train_tasks()
    raise ValueError(f"Unknown split {split!r}; expected 'eval', 'train', or 'all'")
