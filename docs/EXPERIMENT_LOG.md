# Experiment Log

Chronological record of environment audits, dataset versions, Colab training runs, and local `gBench` before/after deltas for `ornith-ai/Ornith-1.5-35B-A3B`.

---

## 2026-11-25 — Phase 1: Repository Scaffolding & Initial Environment Audit

### Local Environment Audit (Control Workstation)
- **OS:** Linux (`omarchy`, kernel `7.2.15-4-omarchy`, `x86_64`, 12 cores)
- **Target Inference Host (planned):** Apple Mac Studio (M1 Max, 64GB unified RAM) serving `http://localhost:8000/v1`
- **CLI Tools:**
  - `uv`: installed (`0.13.9`)
  - `python3`: installed (`3.14.8`)
  - `docker`: installed (`29.9.2`), daemon currently **not running**
  - `colab` (`google-colab-cli`): **missing** (install needed before Gate 2)
  - `gbench`: **missing** (install needed before Step 3 / Step 5)
  - `hf` / `huggingface-cli`: **missing** (install needed; `huggingface_hub` Python library included in `pyproject.toml`)
  - `llama-server` / `ollama`: **not installed** on this Linux box; `http://localhost:8000/v1` currently **unreachable**
- **Antigravity Skills:** `google-colab-cli` skill is **not loaded** in this session's skills list.
- **Auth / Env Vars:** `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, and `GEMINI_API_KEY` are currently **unset**; `~/.cache/huggingface/token` is missing.
- **Local `pi` Logs Found:** 1 session file discovered under `~/.pi/agent/sessions/` (2 turns, text-only, verified `pi` v3 session schema + 4 canonical tools: `read`, `bash`, `edit`, `write`).

### Base Model Verification (Public HF Inspection)
- **Model:** `ornith-ai/Ornith-1.5-35B-A3B`
- **Architecture:** `qwen3_5_moe` (`Qwen3_5MoeForConditionalGeneration`)
- **Pinned Template:** Fetched official `chat_template.jinja` directly from Hugging Face and pinned to `configs/templates/ornith_chat_template.jinja`. Confirmed exact `<think>\n...\n</think>\n\n` and XML `<tool_call><function=...><parameter=...>` formatting, plus `|items` requirement that `tool_call.arguments` be a dict.

### `harness-hub` Dataset Audit
- Audited all 7 datasets under `harness-hub` on Hugging Face: `harness-adapters`, `traj2envs-rl`, `scale800-harbor`, `scale800-heldout-harbor`, `termgrade-train-harbor`, `automation-adapter-envs` (all Harbor RL environments), and `safeagents-judge-bench` (safety classifier benchmark).
- Verified `harness-hub/traj2envs-rl/sources.json` indexes **251 curated native `pi` v3 JSONL sessions** (`TeichAI/Ox-Alpha-Pi-Traces`: 242, `TeichAI/DeepSeek-v4-Pro-Agent`: 7, `AletheiaResearch/GLM-5.2-Agent`: 2), with 6,572 total `pi` v3 sessions available across those three upstream repos.
- Added first-class `--from-harness-hub` and `--hf-dataset` ingestion to `scripts/01_prepare_dataset.py` with automatic quarantining of malformed upstream teacher tool calls and 100% post-write validation on emitted splits.

---

## Experiment Table (Template for Upcoming Runs)

| Run ID | Date | Harness | Dataset Version / Size | LoRA Config | Colab GPU / Run Time | Train / Val Loss | `golden_set` | `mcp_atlas` | `gorilla_apibench` | `t_eval` | `terminal_bench` | Agentic tok/s | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `base-00` | TBD | `pi` | N/A (Base Q4_K_M) | Base | N/A | N/A | TBD | TBD | TBD | TBD | TBD | TBD | Baseline |
| `pi-r01` | TBD | `pi` | `v1` (TBD rows) | `bf16`, `r=16`, `a=32`, `seq=4096` | A100 80GB (TBD min) | TBD / TBD | TBD | TBD | TBD | TBD | TBD | TBD | Pending |
