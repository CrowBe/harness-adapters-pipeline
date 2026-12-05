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

## 2026-11-27 — Multi-Model Support Added (`google/gemma-4-26B-A4B-it`)
- Added `configs/models/gemma4_26b_a4b.yaml` + pinned `configs/templates/gemma4_chat_template.jinja` (`gemma4`, 26B total / 4B active, 128 experts top-8, ungated, ~52GB BF16 / ~15–16GB `Q4_K_M`, `max_seq_length: 8192`).
- Preserved `id` / `tool_call_id` / `name` linking across `PiTraceParser` so Gemma 4's template resolves every `<|tool_response>response:<tool_name>{...}<tool_response|>` cleanly.
- Added inline `<|tool_response>...<tool_response|>` span masking in Gate 1 (`harness_tuning/masking.py`), Gate 2 (`scripts/02_smoke_test_colab.py --model-preset gemma4`), and Step 3 (`scripts/03_train_unsloth_colab.py --model-preset gemma4`) because Gemma 4 embeds tool responses inside `<|turn>model\n...<turn|>` turns.

---

## 2026-11-30 — First Complete Run: `Gemma-4-26B-A4B-it` (`pi` Harness)
- **CLIs installed on Linux workstation:** `colab 0.8.0`, `hf 2.5.0`, `gbench 0.5.0.post1`.
- **Gate 1 (Local):** Full `harness-hub/traj2envs-rl` curated manifest + seed (`252` files) → `220` valid rows (`187` train / `33` val, `2,341` validated tool calls, `0` emitted errors). Uploaded to private dataset `CrowBe/gemma-4-26b-a4b-pi-sft`.
- **Gate 2 (Colab Free CPU):** Passed `0` errors; exact byte-for-byte HF `AutoTokenizer.apply_chat_template` parity across all `220` rows; all `2,341/2,341` inline `<|tool_response>...<tool_response|>` spans masked.
- **Step 4 (Colab A100 40GB, 4-bit QLoRA — user-approved opt-in `--load-in-4bit` after Colab `H100` entitlement rejection and `G4`/`A100 --high-mem` 503):**
  - Switched `gemma4` loader in `scripts/03_train_unsloth_colab.py` to `FastModel` (`finetune_vision_layers=False`, language attention + 128-expert MoE MLP LoRA: `494,376,960` trainable params / `1.88%`).
  - `48/48` steps (2 epochs, `max_seq_length=6144`, `r=16`, `alpha=32`, `lr=1e-4`), finished training in `22.7 min` (`train_loss=0.6874`, `eval_loss=0.5547`).
  - Merged LoRA cleanly across `60/60` MoE expert tensors into 16-bit, converted text model to `Q4_K_M` GGUF (`16.8 GB`), and pushed both repos in `51.0 min` total (`6.94` Colab compute units; `360.52` remaining; `0` active VMs):
    - LoRA: `https://huggingface.co/CrowBe/Gemma-4-26B-A4B-it-pi-lora`
    - GGUF: `https://huggingface.co/CrowBe/Gemma-4-26B-A4B-it-pi-GGUF`
- **Next:** Baseline vs. adapted `gBench` evaluation once Mac Studio LAN switch is connected.

---

## 2026-12-03 — Planned follow-up for `gemma4-pi-r01`

After the pending Mac Studio `gBench` comparison, evaluate base Gemma and the existing Pi adapter on the same held-out UltraTerminal tasks. Use the private graders to measure task completion and the Pi session logs to measure its cost. [Pilot protocol in the runbook](RUNBOOK.md#planned-ultraterminal-pilot-for-gemma-4)

---

## 2026-12-04 — Added `MiniCPM5-15B-A2.5B` (Full Preset) & `Qwen4-35B-A3B` (Baseline Target)
- **Added `openbmb/MiniCPM5-15B-A2.5B` (`configs/models/minicpm5_15b_a2_5b.yaml`, `--model-preset minicpm5`):**
  - Sparse MoE (15B total / 2.5B active, 160 routed experts top-16 + 1 shared, 524K context, Apache-2.0, ungated).
  - ~28 GB in BF16 → fits **native BF16 LoRA** on Colab A100 40GB via native TRL/PEFT (`transformers>=5.25.0`, avoiding Unsloth's `transformers<=5.17` cap) + upstream `llama.cpp` (`>= b12847`) GGUF export (`Q4_K_M`: 8.49 GiB, `Q8_0`: 14.87 GiB).
  - Pinned official `configs/templates/minicpm5_chat_template.jinja` (`<|im_start|>`/`<|im_end|>`, `<think>`, XML `<function name="..."><param name="...">...</param></function>` w/ CDATA, tool responses inside `user` turns) and added strict `minicpm5` validation in `harness_tuning/chat_template.py`.
  - **Gate 1 (Local):** Passed `100%` (`0` emitted errors) on `252` curated `harness-hub` + seed files → **`155` valid rows (`132` train / `23` val, `1,391` validated XML/CDATA tool calls, `est_tokens` min `958` / median `4,630` / max `6,121`)** written to `data/processed/pi/minicpm5-15b-a2.5b/` and uploaded to private dataset `CrowBe/minicpm5-15b-a2.5b-pi-sft`.
  - **Gate 2 (Colab Free CPU):** Passed `exit 0` (`transformers 5.24.0 -> >=5.25.0`, `model_type=minicpm5_moe`, `MiniCPM5MoeForCausalLM`, `vocab_size=130560`, 100% byte-for-byte HF `apply_chat_template` parity across all `155` rows, token lengths `min=889 / p50=4,897 / p95=6,483 / max=7,353`, `0` masking errors). Ready for Gate 3 confirmation.
- **Added `Qwen/Qwen4-35B-A3B` baseline stub (`configs/models/qwen4_35b_a3b.yaml` + `configs/templates/qwen4_chat_template.jinja`):**
  - ~57B total params (35B MoE + 20B Engram/PLE n-gram table + 2B MTP, 3B active, 1M context, Apache-2.0) = `113.65 GB` in BF16.
  - Ready now for Mac Studio `gBench` baseline via `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`, 35.18 GB total / ~20–25 GB RAM w/ Engram SSD offload).
  - Colab LoRA fine-tuning deferred until 4-bit QLoRA + Engram CPU-offload lands (or >128GB GPU runtime is used).

---

## 2026-12-05 — Promoted `Qwen/Qwen4-35B-A3B` to Option A (Single H200 141GB BF16 LoRA, Dual Thinking + Non-Thinking)
- **Fixed Qwen4 masking & chat-template validation:**
  - Added `extra_instruction_parts` support in `harness_tuning/masking.py` so Qwen4's `<|im_start|>tool\n` turns are 100% masked out of training loss (never leaking into assistant spans).
  - Added HF `{% generation %}...{% endgeneration %}` Jinja2 extension + `qwen4` validation branch (`Reasoning effort is set to <effort>.`, balanced `<think>` / `<tool_call>` / `<function=...>`) in `harness_tuning/chat_template.py`.
  - Added `--reasoning-mode dual` (`concise` thinking `effort=high` + 30% paired `disabled` `effort=off`, group-split so train/val never leaks) to `scripts/01_prepare_dataset.py` and `--thinking` / `--max-output-tokens` flags to `scripts/04_run_gbench.py`.
- **Built Option A H200 training & export pipeline (`scripts/03_train_qwen4_h200.py` + `configs/models/qwen4_35b_a3b.yaml`):**
  - Pre-tokenizes before loading the 105.84 GiB BF16 model using Qwen4's canonical `tiktoken` encoder (`Qwen4ChatEncoder.render_tokens_and_labels`), enforcing `allow_special=False` anti-injection and exact `-100` labels on system, user, `<|im_start|>tool`, and prefilled `<think>`/`</think>` tags.
  - Targets `GGUF_LORA_TARGET_REGEX` across all 40 language layers (`self_attn.{q,k,v,o}_proj` on 10 QSA layers + `linear_attn.out_proj` on 30 Gated DeltaNet layers + `mlp.shared_expert.{gate,up,down}_proj` on all 40 layers, freezing vision, 256 routed experts, 20B Engram, and Gated DeltaNet fused `_SHARED_INPUT_MERGES` projections).
- **Gate 1 (Local, $0):** Passed `100%` (`0` emitted errors) on `252` curated `harness-hub` + seed files → **`241` rows (`204` train / `37` val; `192` thinking `effort=high` + `49` paired non-thinking `effort=off`, `192` leak-free trajectory groups, `2,413` validated tool calls)** written to `data/processed/pi/qwen4-35b-a3b/` and uploaded to private dataset `CrowBe/qwen4-35b-a3b-pi-think-sft`.
- **Gate 2 (Local CPU preflight + synthetic GGUF LoRA check, $0):**
  - `scripts/03_train_qwen4_h200.py --dry-run-preflight` passed `exit 0` (`transformers>=5.26.0`, `tiktoken`, `xgrammar`): `204/204` train (`min=866 / p50=5,886 / p95=8,192 / max=8,192`, `63.6%` mean trainable ratio) and `37/37` val (`min=3,537 / p50=5,903 / p95=8,182 / max=8,192`, `66.2%` mean trainable ratio), `0` dropped rows.
  - Synthetic PEFT adapter matching `GGUF_LORA_TARGET_REGEX` converted cleanly (`RC=0`, `22/22` tensors) via mainline `llama.cpp/convert_lora_to_gguf.py --base-model-id Qwen/Qwen4-35B-A3B --outtype f16` → verified standalone `--lora` GGUF path for both 36GB MBP M3 Max (`UD-IQ4_XS`) and 64GB Mac Studio M1 Max (`UD-Q4_K_XL`).
- **Colab GPU Probe (`360.52` CU remaining, `0` CU spent):**
  - Verified `Qwen4MoePreTrainedModel._no_placement_params` supports native CPU-offload of the 20B Engram (`~64 GiB` GPU BF16 or `~34 GiB` GPU FP8 on Hopper/Blackwell with all LoRA targets still full BF16); added `--engram-cpu-offload` to `scripts/03_train_qwen4_h200.py`.
  - Probed Colab accelerators directly: `G4` (96GB Blackwell) and `H100` rejected (no account entitlement / 503); `A100` / `A100 --high-mem` hit intermittent `503 Service Unavailable` (and Colab A100 40GB cannot hold the ~64 GiB BF16 backbone). Confirmed single cloud H200 (141 GB) — or an 80–96 GB GPU with `--engram-cpu-offload` — is the cleanest Option A path.
- **Next:** Gate 3 confirmation for single H200 141GB run (`CrowBe/Qwen4-35B-A3B-pi-think-lora` + `CrowBe/Qwen4-35B-A3B-pi-think-GGUF`) and/or baseline `gBench` on Mac Studio / MBP.

---

## Experiment Table (Template for Upcoming Runs)

| Run ID | Date | Base Model | Harness | Dataset Version / Size | LoRA Config | Colab GPU / Run Time | Train / Val Loss | `golden_set` | `mcp_atlas` | `gorilla_apibench` | `t_eval` | `terminal_bench` | Agentic tok/s | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ornith-base` | TBD | `Ornith-1.5-35B-A3B` | `pi` | N/A (Base Q4_K_M) | Base | N/A | N/A | TBD | TBD | TBD | TBD | TBD | TBD | Baseline |
| `ornith-pi-r01` | TBD | `Ornith-1.5-35B-A3B` | `pi` | `v1` (149 rows) | `bf16`, `r=16`, `a=32`, `seq=6144` | A100 80GB (TBD min) | TBD / TBD | TBD | TBD | TBD | TBD | TBD | TBD | Pending |
| `gemma4-base` | TBD | `Gemma-4-26B-A4B-it` | `pi` | N/A (Base Q4_K_M) | Base | N/A | N/A | TBD | TBD | TBD | TBD | TBD | TBD | Baseline |
| `gemma4-pi-r01` | 2026-11-30 | `Gemma-4-26B-A4B-it` | `pi` | `v1` (187 train / 33 val) | `4-bit QLoRA`, `r=16`, `a=32`, `seq=6144` | A100 40GB (51.0 min / 6.94 CU) | `0.6874` / `0.5547` | TBD | TBD | TBD | TBD | TBD | TBD | Awaiting gBench |
| `minicpm5-base` | TBD | `MiniCPM5-15B-A2.5B` | `pi` | N/A (Base Q4_K_M / Q8_0) | Base | N/A | N/A | TBD | TBD | TBD | TBD | TBD | TBD | Baseline |
| `minicpm5-pi-r01` | TBD | `MiniCPM5-15B-A2.5B` | `pi` | `v1` (132 train / 23 val) | `bf16` TRL/PEFT, `r=16`, `a=32`, `seq=6144` | A100 40GB (TBD min) | TBD / TBD | TBD | TBD | TBD | TBD | TBD | TBD | Gate 1 & 2 passed; awaiting Gate 3 |
| `qwen4-base` | TBD | `Qwen4-35B-A3B` | `pi` | N/A (`UD-IQ4_XS` / `UD-Q4_K_XL`) | Base | N/A | N/A | TBD | TBD | TBD | TBD | TBD | TBD | Baseline bar |
| `qwen4-pi-think-r01` | TBD | `Qwen4-35B-A3B` | `pi` | `v1-dual` (204 train / 37 val; 192 think + 49 no-think) | `bf16` TRL/PEFT `gguf_lora`, `r=32`, `a=64`, `seq=8192` | H200 141GB (TBD min) | TBD / TBD | TBD | TBD | TBD | TBD | TBD | TBD | Gate 1 & 2 passed; awaiting H200 Gate 3 |
