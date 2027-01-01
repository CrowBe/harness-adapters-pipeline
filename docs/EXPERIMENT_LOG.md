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

## 2026-12-20 — Added `meta-models/Muse-Glimmer-1.5-30B` (`pi` Harness, Dual `high`/`low` Reasoning + Standalone `--lora` GGUF)
- **Model & Pipeline Design (`configs/models/muse_glimmer_1_5_30b.yaml` + pinned `configs/templates/muse_glimmer_1_5_chat_template.jinja`):**
  - Dense 29.6B causal transformer (`muse_glimmer`, `MuseGlimmerForConditionalGeneration`, 52 layers `[Local SWA-2048 x3, Global x1] x13`, gated attention `self_attn.gate_proj`, 32Q/2KV GQA, SwiGLU 6656/19968, 1M+ context, Apache-2.0, ungated) + ~1.8B frozen ViT-G/14 perception encoder.
  - Because Muse Glimmer 1.5 is a **dense** transformer (not a sparse MoE), **4-bit NF4 QLoRA (`--load-in-4bit`) fits comfortably on Colab A100 40GB** while BF16 LoRA (`~59.6 GB` weights) works on 80GB+ GPUs.
  - Strict language-only LoRA target regex (`model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\.(gate_proj|up_proj|down_proj))`) freezes the ViT-G/14 vision tower and preserves multimodal capability.
  - Added Muse Glimmer `output_multiplier` (`0.196116...`) + `final_logit_softcapping` (`20.0`, `T * tanh(logits * mult / T)`) inside `ChunkedLossTrainer` in `scripts/03_train_unsloth_colab.py` to match `MuseGlimmerForConditionalGeneration.forward()` identically while saving ~6 GiB VRAM on the 202,048-vocab `lm_head`.
  - Exports a **standalone F16 `--lora` GGUF** via mainline `llama.cpp/convert_lora_to_gguf.py` (with a 2-line runtime patch to `conversion/muse_glimmer.py` for `LoraTorchTensor.dim()` and skipping base `q_norm`/`k_norm` synthesis) so the adapter stacks directly onto Meta's QAD `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (17.4 GB) while preserving Meta's trained INT4 grid, `mmproj` vision/video, and DFlash-2 (`1.9 GB`) speculative decoding.
- **Gate 1 (Local, $0):** Passed `100%` (`0` emitted validation errors, `0` parse errors) on `252` curated `harness-hub` + seed files → **`213` valid rows (`180` train / `33` val; `169` concise `to=self` `effort=high` + `44` paired direct `effort=low`, `169` leak-free trajectory groups, `1,946` validated `<atem:invoke>` tool calls, `est_tokens` min `1,458` / median `5,837` / max `8,167`)** written to `data/processed/pi/muse-glimmer-1.5-30b/` and uploaded to private dataset `CrowBe/muse-glimmer-1.5-30b-pi-sft`.
- **Gate 2 (Colab Free CPU, 0 GPU credits):**
  - Caught & fixed two real bugs before touching any paid GPU: (1) BPE trailing-space merge bug (`"<|start|>tool "` → `"<|start|>tool"` `[200022, 21188]`, eliminating all `tool_output` masking leaks); (2) upstream `llama.cpp/conversion/muse_glimmer.py` `LoraTorchTensor` `.ndim` + `q_norm`/`k_norm` synthesis bug.
  - Re-ran cleanly with **`exit 0`**: `transformers 5.24.1 -> >=5.27.0`, `model_type=muse_glimmer`, `vocab_size=202048`, **100% byte-for-byte HF `apply_chat_template` parity (`parity_mismatches=0`) across all `213/213` rows**, `0` leaked `<tool_output` tokens, token lengths `min=1,317 / p50=5,954 / p95=8,088 / max=9,898` (`11` rows > `8192`), and **synthetic LoRA→F16 GGUF conversion succeeded (`muse_glimmer-synthetic-lora-F16.gguf`, `3.85 MiB`, `16/16` tensors)**.
- **Step 4 (Colab A100 40GB, 4-bit NF4 QLoRA — user-approved Gate 3):**
  - Kept frozen 1.8B ViT-G/14 `vision_tower`/`vision_adapter`/`vision_projection` on CPU via custom `device_map` + `llm_int8_enable_fp32_cpu_offload=True` (`CUDA allocated=17.10 GiB` after load) and halved `ChunkedLossTrainer` chunk size to `128` at `max_seq_length=6144` (`peak_vram=35.06 GiB` on `39.5 GiB` A100-SXM4-40GB).
  - `104,792,064` trainable params (`0.3507%`, all 52 language layers: `self_attn.{q,k,v,o,gate}_proj` + `mlp.{gate,up,down}_proj`, vision 100% frozen).
  - `46/46` steps (2 epochs, `r=16`, `alpha=32`, `lr=5e-5`, effective batch size `8`), finished training in `88.6 min` (`step 25`: `train=0.2955 / val=0.3143` → `step 46`: `train=0.2556 / val=0.3125`; overall avg `train_loss=0.3034`, final `eval_loss=0.3125`).
  - Converted PEFT adapter cleanly to standalone F16 `--lora` GGUF (`Muse-Glimmer-1.5-30B-pi-lora-F16.gguf`, `199.9 MiB`) via mainline `llama.cpp/convert_lora_to_gguf.py` (+ runtime `LoraTorchTensor` patch) and pushed both repos in `94.7 min` total (`0` active Colab VMs remaining):
    - LoRA: `https://huggingface.co/CrowBe/Muse-Glimmer-1.5-30B-pi-lora`
    - GGUF (`--lora`): `https://huggingface.co/CrowBe/Muse-Glimmer-1.5-30B-pi-GGUF`
- **Mac Studio Baseline (`muse-inference` / ExecuTorch `glimmer_1_5`, `http://169.254.188.150:8000/v1`, 2026-12-20):**
  - Run summary: `results/pi/muse-glimmer-1.5-30b/baseline_20261220T040052Z.json` (`--thinking --max-output-tokens 8192 --eval-limit 25`).
  - **`gorilla_apibench` (25 stratified tasks):** **`33.33%` headline accuracy** (`16/25` correct overall; `100%` oracle/TFHub-BM25, `50%` retriever splits, `0%` 0-shot), **`27.8 tok/s` observed median decode**, **`8.0%` `answer_in_thinking_rate`** (`2/25` `empty_reasoned`), `0` failed/looping requests (`48.5 min`).
  - **`golden_set`:** `9/14` text checks passed (`5` failed due to default `xhigh` thinking exhausting Golden Set's short token cap; `multimodal_vision_landmark` returned `HTTP 400` on ExecuTorch; `audio_transcription_smoketest` N/A).
  - **`campaign:agentic`:** `HTTP 400` (`0/90` — `muse-inference` ExecuTorch rejects `gbench` serving-campaign requests).
  - **`t_eval`:** skipped (`INFRA REQUIRED` — `gbench` venv needs `sentence-transformers` + `networkx`).
- **Mac Studio Apples-to-Apples `llama-server` Evaluation (`b93d298` Metal + DFlash-2 + `mmproj`, `http://169.254.188.150:8000/v1`, `--skip-campaign --thinking --max-output-tokens 8192 --eval-limit 25`, 2026-12-21):**
  - **Baseline (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, no `--lora`):** `results/pi/muse-glimmer-1.5-30b/baseline_20261220T213728Z.json`
    - `golden_set`: `11/13` passed (`2` FAIL: `code_canonical`, `template_tool_response_twin`; `2` timeouts, `1` audio N/A)
    - `gorilla_apibench`: **`66.67%`** 0-shot headline (`16/25` correct, `0%` think-trap, `20.5 tok/s`, `62.1 min`, avg `11,075` chars/trace)
    - `t_eval`: **`82.81%`** EN / `71.06%` ZH (`19/25` correct, `0%` think-trap, `19.3 tok/s`, `30.0 min`, avg `3,568` chars/trace; dims: `instruct 100`, `plan 80.14`, `reason 66.72`, `retrieve 75`, `understand 75`, `review 100`)
  - **Adapted (`+ --lora Muse-Glimmer-1.5-30B-pi-lora-F16.gguf`, `832` tensors, `scale=1.0`, DFlash-2 active):** `results/pi/muse-glimmer-1.5-30b/adapted_20261220T231910Z.json`
    - `golden_set`: **`13/13` passed (`0` FAIL!)** (`2` timeouts, `1` audio N/A — fixed both `code_canonical` and `template_tool_response_twin`)
    - `gorilla_apibench`: **`50.00%`** 0-shot headline (`15/25` correct — 1 single sample diff on `tensorflowhub/0_shot`, all other 8 splits identical; `0%` think-trap, **`46.9 min` / `-24.5%` wall time**, avg **`7,338` chars/trace / `-33.7%` verbosity**)
    - `t_eval`: **`72.36%`** EN / **`79.77%`** ZH (+8.71 pts ZH; `18/25` correct with `1` `endpoint_failure` on `rru_json`, `0%` think-trap, **`26.4 tok/s` (+37%)**, **`19.3 min` / `-35.5%` wall time**, avg **`1,765` chars/trace / `-50.5%` verbosity**; dims: `retrieve 75->100`, `understand 75->100`, `plan 80.14->81.05`, `instruct 100->50`, `review 100->50`, `reason 66.72->53.09`)
  - **Adapted (`--lora-scaled ...:0.6`, FP16 KV, DFlash-2 active, 2026-12-21):** `results/pi/muse-glimmer-1.5-30b/adapted_20261221T101323Z.json`
    - `golden_set`: `10/12` passed (`2` fail, `3` timeouts, `1` audio N/A)
    - `gorilla_apibench`: `33.33%` 0-shot headline (`13/25` correct, `0%` think-trap, `18.0 tok/s`, `58.0 min`, avg `9,302` chars/trace / `-16.0%`)
    - `t_eval`: **`85.53%`** EN (+2.72 pts vs base!) / **`79.93%`** ZH (+8.87 pts vs base!; **`21/25` correct**, `0` errors, `0%` think-trap, `18.8 tok/s`, `26.0 min`, avg `2,644` chars/trace / `-25.9%`; dims: `instruct 100`, `plan 81.31`, `retrieve 100`, `understand 75`, `review 100`, `reason 56.85`)
  - **Publish Gate (`results/pi/muse-glimmer-1.5-30b/comparison.md`):** **`REVIEW_BEFORE_PUBLISH`** (cards NOT uploaded). `s=0.6` beats base on `t_eval` (`85.53%` EN / `79.93%` ZH, `21/25`), `s=1.0` hits `13/13` Golden Set and `-34%` to `-51%` trace length, while 6-sample `gorilla_apibench` 0-shot API memorization dips without general-API replay data.
- **Mac Studio Engine Comparison (`TensorFold 1.4.7` `40b2bb87bf` on M1 Max 64 GB, 2026-12-21):**
  - Updated & built `/Users/niki/Repos/TensorFold` (`ReleaseFast`, MetalToolchain `27C47`).
  - Confirmed `muse_glimmer` supports **BF16 and EXL3 only** (MLX affine rejected with `error.UnsupportedQuantization`); **no runtime `--lora` for LLMs**; `tensorfold merge` requires MLX affine 4-bit (cannot merge into EXL3/BF16 `muse_glimmer`).
  - Tested `BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg` (20 GiB) + official BF16 DFlash-2 drafter (5.2 GiB): coherent output & strong DFlash-2 acceptance (`32–66%`, `2.7–3.2 tok/round`), but TensorFold's NAX / fused `shared_suh` EXL3 fast paths require **Apple M5 Metal 4 tensor units** (`device.tensorUnits()`). On M1 Max (Metal 3.2), fallback decode is **`1.83–2.51 tok/s`** (`10–15×` slower than `llama-server` Metal + DFlash-2 at `17.3–35.3 tok/s`).
  - **Engine conclusion on M1 Max 64 GB:** Mainline **`llama.cpp` (`llama-server`, Metal + DFlash-2 + `mmproj`)** is clearly the fastest & highest-scoring engine that supports our `pi` LoRA (next best upgrade: merge LoRA → `Q8_0` / `UD-Q6_K_XL` + hybrid `Q4_1`/`F16` SWA KV cache, or `--lora-scaled 0.6`).
  - **BaseQuant spot-check (`Muse-Glimmer-1.5-30B-BaseQuant-V1-Medium.gguf`, 2026-12-23):** Standalone `t_eval` (`25/25`, `0` errors) scored **`70.95%` EN** (`-11.86` pts vs QAD `INT4-Q4_K`'s `82.81%`) / `78.81%` ZH (`19/25` correct) at `12.3 tok/s` median decode (vs `20.5 tok/s` QAD + DFlash-2); `golden_set` timed out on `8/15` cases on port `8001` — confirming Meta's QAD `INT4-Q4_K` + DFlash-2 remains the clear base quant choice.

---

## 2026-12-22 — `Muse-Glimmer-1.5-30B` `v2` (`r02`) Prep: Multi-Teacher Dataset, Trainer Safeguards & Streaming CPU Merge
- **Pipeline upgrades (zero GPU spend):**
  - Added size-aware deterministic multi-repo sampling (`--max-hf-file-kb`, `--hf-sample-seed`, `source_model_counts`) in `harness_tuning/hf_sources.py` and `scripts/01_prepare_dataset.py`.
  - Added `--eval-steps`, `--save-best-lora` (`BestLoraCheckpointCallback` exporting the strictly lowest `eval_loss` LoRA checkpoint), dynamic `mode_label` logging/commits, and a fail-fast guard blocking 4-bit QLoRA in-place `merge_and_unload()` in `scripts/03_train_unsloth_colab.py`.
  - Added `scripts/06_merge_and_quantize_gguf.py` for zero-GPU streaming BF16 CPU shard merging (`<10 GiB` peak RAM, hardlinks untouched shards, single-pass `convert_hf_to_gguf.py --outtype q8_0` or `llama-quantize` for k-quants, default work dir `outputs/gguf_merge`). Synthetic 2-shard self-test passed bit-for-bit (including metadata preservation and orphaned-key `ValueError` negative test).
- **Gate 1 (Local, $0) — `data/processed/pi/muse-glimmer-1.5-30b-v2` → private `CrowBe/muse-glimmer-1.5-30b-pi-v2-sft`:**
  - `1,316` input files (`harness-hub` manifest + `550` sampled `<=38 KiB` each from `Ox-Alpha`/`DeepSeek-v4-Pro` + `26` `<=38 KiB` from `GLM-5.2` + seed, `seed=3407`, `--max-tokens 5400`).
  - **`579` unique groups (`752` dual rows: `637` train / `115` val; `579` `high` + `173` `low`, `87` val groups, `4,202` validated tool calls).**
  - Teacher mix (unique groups): **`stealth/ox-alpha: 315`**, **`deepseek/deepseek-v4-pro: 237`**, **`z-ai/glm-5.2: 19`**, **`seed: 8`**.
  - Quality: `0` parse errors, `0` emitted validation errors, only `4` quarantined malformed raw traces (`0.3%`), `est_tokens` min `1,457` / median `4,171` / max `5,388`.
- **Gate 2 (Colab Free CPU, 0 GPU credits, session `run-e5b573`, exit `0`):**
  - `transformers 5.24.1 -> >=5.27.0`, `model_type=muse_glimmer`, `vocab_size=202048`, HF auth verified (`user=CrowBe`).
  - All `752/752` rows validated with **`parity_mismatches=0`**, **`0` leaked `<tool_output` tokens**, real token lengths **`min=1,317` / `p50=4,312` / `p95=5,641` / `max=6,647`** (`4` rows > `6144`, `0.53%`).
  - Synthetic LoRA→F16 GGUF check passed (`muse_glimmer-synthetic-lora-F16.gguf`, `3.85 MiB`, `16` tensors); `0` active Colab sessions remaining.
- **Next:** Colab `G4` / `A100 --high-mem` / `A100` returned sustained HTTP `503 Service Unavailable` (`0` CU spent, `541.23` CU untouched), so `r02` trained natively on Niki's Mac Studio (M1 Max 64 GB) via `scripts/03_train_mlx_studio.py` at `$0` CU.

---

## 2026-12-23 — Paired Mac Studio `gBench` Evaluation: `Gemma-4-26B-A4B-it` (`pi-r01`)
- **Setup (strictly apples-to-apples):**
  - Host: Niki's Mac Studio (M1 Max 64 GB, `http://169.254.188.150:8000/v1`), `/Users/niki/Repos/llama.cpp/build/bin/llama-server` (`1.2.0-dev`, commit `927f2a2`), identical flags: `--host 0.0.0.0 --port 8000 -c 32768 -ngl 999 -fa on --jinja --temp 1.0 --top-p 0.95 --top-k 64`.
  - Exact vanilla `Q4_K_M` quant match: base `lmstudio-community/gemma-4-26B-A4B-it-GGUF` (`gemma-4-26B-A4B-it-Q4_K_M.gguf`, `16,796,017,248` bytes) vs. adapted `CrowBe/Gemma-4-26B-A4B-it-pi-GGUF` (`gemma-4-26B-A4B-it.Q4_K_M.gguf`, `16,796,017,664` bytes).
  - Identical `gBench` (`0.5.0.post1`) flags: `--base-config configs/models/gemma4_26b_a4b.yaml --harness pi --eval-limit 25 --skip-campaign` (`thinking: false`, `--max-output-tokens 2048`; Docker inactive locally so `mcp_atlas`/`terminal_bench` skipped; `--skip-campaign` used because `campaign:agentic` sweeps 8K-token multi-concurrency grids over hours on M1 Max).
  - Also fixed `scripts/04_run_gbench.py` to parse `gBench >= 0.5`'s `summary.json` `models[0]` schema for `golden_set` instead of falling back to stdout regex.
- **Baseline (`google/gemma-4-26B-A4B-it`, `results/pi/gemma-4-26b-a4b/baseline_20261223T090107Z.json`, `4m47s`):**
  - `eval:golden_set`: **`86.67%`** (`13/15` applicable; `13/14` text checks passed, `1` fail `code_canonical`, `1` error `multimodal_vision_landmark` HTTP 500 without `--mmproj`, `1` audio N/A)
  - `eval:gorilla_apibench`: **`16.67%`** 0-shot headline (`10/25` correct across all settings: `0_shot 16.67%`, `bm25 22.22%`, `gpt_index 33.33%`, `oracle 83.33%`; `0.0%` `answer_in_thinking_rate`, `41.3 tok/s` median decode, avg `153.1` completion tok)
  - `eval:t_eval`: **`92.65%`** EN / `78.77%` ZH (`22/25` correct, `0` errors, `0.0%` think-trap, `40.4 tok/s` median decode, avg `91.7` completion tok; EN dims: `instruct 100`, `plan 81.70`, `reason 74.20`, `retrieve 100`, `understand 100`, `review 100`)
- **Adapted (`CrowBe/Gemma-4-26B-A4B-it-pi-GGUF`, `results/pi/gemma-4-26b-a4b/adapted_20261223T090710Z.json`, `4m55s`):**
  - `eval:golden_set`: **`80.00%`** (`-6.67` pts / `-7.7%`; `12/15` applicable; `12/14` text checks passed — regressed `safety_boundary`, still failed `code_canonical`, same `multimodal_vision_landmark` HTTP 500 w/o `--mmproj`)
  - `eval:gorilla_apibench`: **`16.67%`** 0-shot headline (`+0.00` pts; `8/25` correct overall — `0_shot 16.67%`, `bm25 11.11%`, `gpt_index 16.67%`, `oracle 83.33%`; `0.0%` think-trap, `40.2 tok/s`, avg `159.5` completion tok)
  - `eval:t_eval`: **`80.90%`** EN (`-11.75` pts / `-12.7%`) / `78.60%` ZH (`-0.17` pts; `20/25` correct, `0` errors, `0.0%` think-trap, `39.9 tok/s`, avg `88.9` completion tok; EN dims: `instruct 100`, `plan 81.70`, `reason 74.20->53.68`, `retrieve 100->75`, `understand 100->75`, `review 100`)
- **Publish Gate (`results/pi/gemma-4-26b-a4b/comparison.md`):** **`REVIEW_BEFORE_PUBLISH`**. Generated updated release cards locally (`results/pi/gemma-4-26b-a4b/release_cards/README_{lora,gguf}.md` with real metrics + fetched `training_summary.json`), did **not** upload or flip either HF repo public. Likely causes of regression: 4-bit QLoRA on a 128-expert sparse MoE + `lr=1e-4` over 2 epochs on narrow 4-tool `pi`-only traces without general tool-calling/safety replay (or unscaled `scale=1.0` merge). Mac Studio port `8000` restored to Muse Glimmer `llama-server` afterward.

---

## 2026-12-25 — `Muse-Glimmer-1.5-30B` `v2` (`r02`) MLX Training Completion, `gBench` (`PUBLISH`) & Public HF Release
- **Training (`scripts/03_train_mlx_studio.py` on M1 Max 64 GB, `$0` CU):**
  - Attempt 1 (2026-12-24): Completed steps `1–26/40`, evaluated step 20 (**`val_loss=0.2917`**, saving BF16 PEFT checkpoint `best_lora_adapter`), then hit macOS `kIOGPUCommandBufferCallbackErrorImpactingInteractivity` at step `27/40` when the display woke.
  - Hardening & Resume (2026-12-25): Added bidirectional PEFT resume (`--resume-from` / `--resume-step`), rolling checkpoints every `5` steps (`--save-steps 5`), Metal watchdog retry/backoff (`--metal-retries 5`), `MLX_MAX_OPS_PER_BUFFER=10`, `caffeinate -ims`, and `scripts/watchdog_mlx_studio.py` monitoring. Resumed cleanly from step 20 (`steps 21→40`, `320` unique multi-teacher rows total, `grad_accum=8`, `r=16`, `alpha=32`, `seq=6144`, `lr=2e-5` cosine, `seed=3407`).
  - **Final metrics:** Completed `40/40` steps in `441.94 min` (`7.37 hr` resumed leg; `peak_mem=29.60 GiB`, `0` Metal warnings). Step `20` `val_loss=0.2917` → Step `40` **`val_loss=0.2890`** (`0.28897`, exported `final`; avg resumed `train_loss=0.2957`, step 40 `loss=0.2768`).
  - Exported standalone F16 `--lora` GGUF (`Muse-Glimmer-1.5-30B-pi-lora-F16.gguf`, `199.93 MiB`) and published both repos publicly on HF Hub (`scripts/05_prepare_hf_release.py --upload --make-public`):
    - LoRA: `https://huggingface.co/CrowBe/Muse-Glimmer-1.5-30B-pi-v2-lora` (`private=False`)
    - GGUF (`--lora`): `https://huggingface.co/CrowBe/Muse-Glimmer-1.5-30B-pi-v2-GGUF` (`private=False`)
- **Mac Studio Apples-to-Apples `llama-server` `gBench` Evaluation (`http://169.254.188.150:8000/v1`, QAD `INT4-Q4_K` + `r02` `--lora` `scale=1.0` + DFlash-2 + `mmproj`, `--skip-campaign --thinking --max-output-tokens 8192 --eval-limit 25`):**
  - Run summary: `results/pi/muse-glimmer-1.5-30b/adapted_20261225T104615Z.json`
  - **`golden_set`:** **`13/13` passed (`0` failures!)** (`2` harness timeouts, `1` audio N/A — fixes both base failures `code_canonical` & `template_tool_response_twin`, matching `r01 s=1.0`).
  - **`gorilla_apibench`:** **`66.67%`** 0-shot headline (**`16/25` correct**, `0` failed, `0%` think-trap, `17.0 tok/s`, **`49.8 min` / `-19.8%` wall time**, avg **`1,923` completion tok / `-29.5%`** vs base `2,726` tok & `62.1 min`) — full recovery of base API accuracy with zero memorization regression!
  - **`t_eval`:** **`86.49%` EN (+3.68 pts vs base, new best!) / `77.29%` ZH (+6.23 pts vs base!)** (**`21/25` correct**, `0` errors, `0%` think-trap, **`24.2 tok/s` (+25%)**, **`15.9 min` / `-46.8%` wall time**, avg **`376` completion tok / `-59.4%`** vs base `927` tok & `29.9 min`; EN dims: **`instruct 100.0`, `retrieve 100.0` (+25), `understand 100.0` (+25), `review 100.0`, `plan 80.59` (`plan_json` 100%), `reason 38.32`**).
  - **Publish Gate (`results/pi/muse-glimmer-1.5-30b/comparison.md`):** **`PUBLISH`** — model cards uploaded and both HF repos switched public.

---

## 2026-12-29 — Repo Cleanup, `--save-best-lora` Export Fix & `MiniCPM5-15B-A2.5B` `v2` Gates 1–2
- **Housekeeping:** Fast-forwarded `main` to `origin/main` (`f68f55a`, including CI/ruff/`transformers>=5.25.0`), removed stale worktrees/branches (`eval/gemma4-r01`, `publish/muse-glimmer-r01`), logged and removed the partial `basequant_20261223T042205Z/` artifacts.
- **Trainer Fix & CI Tests:** Fixed `--save-best-lora` merged GGUF export in `scripts/03_train_unsloth_colab.py` (`_prepare_peft_model_for_export` unloads the final adapter and reloads `export_lora_dir` before merging/pushing; uses `export_lora_dir / "chat_template.jinja"`). Added `tests/test_best_lora_merge.py` (5 passing tests covering best-LoRA merge + `minicpm5`/`gemma4`/`muse_glimmer` response masking) and removed the empty-suite exit-5 allowance in `.github/workflows/ci.yml`.
- **`MiniCPM5-15B-A2.5B` `v2` Multi-Teacher Dataset (upgraded from single-teacher `v1`):**
  - **Gate 1 (Local, $0) → public `CrowBe/minicpm5-15b-a2.5b-pi-v2-sft`:** `1,316` cached input files (`harness-hub` manifest + `550` sampled `<=38 KiB` each from `Ox-Alpha`/`DeepSeek-v4-Pro` + `26` `<=38 KiB` from `GLM-5.2` + seed, `seed=3407`, `--max-tokens 5400`) → **`885` unique groups (`752` train / `133` val; `stealth/ox-alpha: 531`, `deepseek/deepseek-v4-pro: 324`, `z-ai/glm-5.2: 22`, `seed: 8`; `5,782` validated XML/CDATA tool calls, `0` parse/emitted errors, `est_tokens` min `957` / median `3,790` / max `5,386`)**.
  - **Gate 2 (Colab Free CPU, 0 GPU CU, session `run-c41b05`, `exit 0`, `1m10s`):** `transformers 5.24.1 -> >=5.25.0`, `model_type=minicpm5_moe`, `vocab_size=130560`, `HF auth verified (user=CrowBe)`, **all `885/885` rows validated with `parity_mismatches=0`**, real HF token lengths `min=880 / p50=4,224 / p95=5,937 / max=7,782` (`26/885` > `6144`). Zero lingering Colab VMs; ready for Gate 3 A100 confirmation.
  - **Dispatcher & Pre-Flight Hardening (`scripts/dispatch_minicpm5_colab.py` + `--dry-run-preflight`, 0 GPU CU):**
    - Added `~/.cache/huggingface/token` fallback, `--output-dir`, `--target-modules-regex`, hardened `bootstrap_trl_peft_env()`, and CPU-safe `--dry-run-preflight` to `scripts/03_train_unsloth_colab.py`; built single-shot zero-leak dispatcher `scripts/dispatch_minicpm5_colab.py` (HF completion guard, `colab usage` CU floor, duplicate-session guard `exit 74`, single-shot `503` `exit 75`, `0600` token upload, `colab ssh` streaming, guaranteed `colab stop`).
    - **Colab Free CPU Dry-Run #1** caught that `MiniCPM5MoeAttention` in `transformers 5.27.1` renames `q_proj` -> `q_gate_proj` (`168` vs `196` matched modules). Updated `minicpm5` regex to include `q_gate_proj|q_proj|k_proj|v_proj|o_proj` + `shared_experts` + layer 0 dense MLP (freezing all 160 routed experts).
    - **Colab Free CPU Dry-Run #2 (`minicpm5-v2-20261229-083501`, `exit 0`, `2m14s`, `0` CU):** Verified **`196/196` matched LoRA modules** (`0` routed experts, `13,213,696` trainable params, **`0.0738 GiB`** 8-bit LoRA VRAM), `supports_sdpa=True`, `logit_scaling_fwd=[]`, `752/752` train + `133/133` val rows (`0` zero-unmasked, `0` leaks), `TrainingArguments(optim='adamw_8bit')` OK, `225.07 GiB` free disk, `0` lingering Colab sessions (`results/pi/minicpm5-15b-a2.5b/preflight_report.json`). `18` unit tests passing (`ruff` + `pytest`).
- **`Muse-Glimmer-1.5-30B-pi-v2` Additional Tool-Use Eval (`seal_tools`, Mac Studio `http://169.254.188.150:8000/v1`, QAD `INT4-Q4_K` + `r02` `--lora` `scale=1.0`, `--eval-thinking --max-output-tokens 8192 --eval-limit 25`):**
  - Artifacts: `results/pi/muse-glimmer-1.5-30b/v2_seal_tools_20261229/12-29-151606/summary.json` (`38m53s`, `0` errors/truncations/empty/loops, `0.0%` think-trap, `18.6 tok/s` median decode).
  - Scores: **`format_accuracy 100.0%`**, **`tool_f1 95.65%`** (`out-domain 100.0%`, `in-domain 90.32%`), **`parameter_f1 90.76%`** headline (`out-domain 95.93%`, `in-domain 85.22%`), **`exact_match 64.0%`** (`16/25`: `out-domain 10/13`, `in-domain 6/12`).

---

## 2027-01-01 — `Muse-Glimmer-1.5-30B` `pi_codemode` `r01` (Mac Studio MLX `$0` CU + 14-Task Held-Out Eval Suite)
- **Harness & Executable Benchmark (`configs/harnesses/pi_codemode.yaml`, `harness_tuning/parsers/pi_codemode.py`, `harness_tuning/codemode_bench/`, `scripts/07_run_codemode_bench.py`, `scripts/08_prepare_codemode_dataset.py`):**
  - Built a strictly disjoint `pi` v1.12.0 QuickJS `codemode({ code })` + native MCP (`exposure: "codemode"`) evaluation & verified rollout suite across local MCP servers and isolated repo snapshots (`44/44` unit tests passing, `ruff` clean):
    - **Held-out `eval` split (`14` tasks, 6 categories):** uses unseen stdio MCP `ops_tracker` (`5` tasks), unseen repos `agent-evals` & `edge-agent-lab` (`3` tasks), `localmaxxing` stdio MCP, and ephemeral seeded `personal_kb` HTTP MCP.
    - **Disjoint `train` rollout pool (`49` tasks):** uses `harness-tuning`, `localmaxxing`, `personal-kb-mcp`, `agent-trace-hub`, `AgentFabric`, `weave`, plus `localmaxxing`, ephemeral `personal_kb`, and training-only `ci_hub` stdio MCP (zero overlap with `eval` repos or `ops_tracker`).
- **Verified Multi-Teacher Rollouts & Mixed Dataset (`CrowBe/muse-glimmer-1.5-30b-pi-codemode-sft`, private):**
  - Collected **`135` grader-verified clean passing traces** across 3 distinct teachers (`gpt-6.3-astra`: `48`, `gpt-6.2-sol`: `39`, `gpt-6.1-terra`: `34`; `48` leak-free task groups; `mode=on` + `mode=only`; `0` Node-API or hidden-MCP violations).
  - **Gate 1 (Local, $0):** Mixed `145` train / `26` val codemode rows + `140` train / `25` val multi-teacher `pi-v2` dual replay rows (`285` train / `51` val total, `616` validated codemode calls, `0` emitted errors).
  - **Gate 2 (Mac Studio pure-CPU, $0):** PEFT transpose parity `PASS` (`max_abs_diff = 6.10e-05`); all `285/285` train (`p50=4,044` tok) & `51/51` val (`p50=3,741` tok) rows verified with `0` leaked `<tool_output` tokens and `0` zero-unmasked rows.
- **Training (`scripts/03_train_mlx_studio.py` on Niki's Mac Studio M1 Max 64 GB via T3, `$0` CU):**
  - `Muse-Glimmer-1.5-30B-MLX-4bit` 4-bit QLoRA (`r=16`, `alpha=32`, `lr=2e-5` cosine, `grad_accum=8`, `seq=6144`, `25` steps / `200` sequences, `832` LoRA tensors / `104,792,064` params, vision frozen, `MLX_MAX_OPS_PER_BUFFER=10`, `caffeinate -ims`, `peak_mem=30.73 GiB`, `543.09 min` total).
  - **Validation loss:** Step `12` `0.27342` → Step `24` **`0.26371`** → Step `25` **`0.26371`** (avg `train_loss=0.28943`).
  - Exported standalone F16 `--lora` GGUF: `/Users/niki/models/muse-glimmer-1.5-codemode-work/r01_mlx/Muse-Glimmer-1.5-30B-pi_codemode-lora-F16.gguf` (`199.9 MiB`, `832` tensors).
- **Apples-to-Apples Held-Out `pi-codemode` Evaluation (`14` tasks, identical Mac Studio `llama-server` QAD `INT4-Q4_K` + DFlash-2 + `mmproj`, `results/pi_codemode/full_comparison.md`):**
  - **`Base (high)`:** `13/14 (92.9%)` (timed out `180.1s` on `eval_synth_kb_supersede`), `71.4%` codemode adoption, `50.0%` parallel batching, `1` sandbox err, median `6.0` turns, `1,196.5` output tok, `84.1s`/task.
  - **`pi-v2 (high)`:** `14/14 (100.0%)`, `71.4%` adoption, `50.0%` parallel, `5` sandbox err, median `5.0` turns, `1,325.5` output tok, `97.3s`/task (standard `pi` LoRA hurt codemode speed & error count).
  - **`pi-codemode-r01 s=1.0 (high)`:** `11/14 (78.6%)` (3 final-turn `180s` stalls), **`85.7%` adoption**, **`57.1%` parallel**, median **`4.0` turns (passed)**, **`567.0` output tok (`-53%`)**, **`48.9s` wall time (passed, `-40%`)**.
  - **`pi-codemode-r01 s=0.6 (high)` (BEST OVERALL):** **`14/14 (100.0%)`** (`+7.1 pts` vs Base; `100%` unseen MCP, `100%` unseen repos), **`57.1%` parallel batching (`+7.1 pts`)**, `0` Node-API / hidden-MCP violations, median **`721.5` output tok (`-39.7%` vs Base, `-45.6%` vs `pi-v2`)**, median **`64.5s`/task (`-23.3%` vs Base, `-33.7%` vs `pi-v2`)**.
  - **`low` thinking comparison:** `Base (low)` `14/14` (`60.5s`, `795` tok) vs `pi-v2 (low)` `13/14` (`64.3s`, `836` tok) vs `r01 s=1.0 (low)` `11/14` (`92.9%` adoption, `64.3%` parallel, `478` tok / `48.7s` passed, `100%` unseen MCP/repo, 38-repeat loop on `localmaxxing` JSON object-vs-array) vs `r01 s=0.6 (low)` `12/14` (`571` tok, `69.7s`, `100%` unseen MCP).
- **Key Takeaway for `r02`:** Live-scaled `s=0.6` at `thinking=high` is a clear Pareto win (`14/14` accuracy, `-40%` output tokens, `-23%` wall time vs Base, `-34%` vs `pi-v2`). The `s=1.0` failure mode came from `openai-codex` teachers omitting `to=self` reasoning (suppressing self-debugging on unexpected tool output shapes). Next iteration (`r02`) should include Muse Glimmer's own concise `to=self` rejection-sampled traces + `gBench` non-regression sweep before any public HF release (keeping `openai-codex`-derived `r01` private/local).

---

## Experiment Table (Template for Upcoming Runs)

| Run ID | Date | Base Model | Harness | Dataset Version / Size | LoRA Config | Colab GPU / Run Time | Train / Val Loss | `golden_set` | `mcp_atlas` | `gorilla_apibench` | `t_eval` | `terminal_bench` | Agentic tok/s | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ornith-base` | TBD | `Ornith-1.5-35B-A3B` | `pi` | N/A (Base Q4_K_M) | Base | N/A | N/A | TBD | TBD | TBD | TBD | TBD | TBD | Baseline |
| `ornith-pi-r01` | TBD | `Ornith-1.5-35B-A3B` | `pi` | `v1` (149 rows) | `bf16`, `r=16`, `a=32`, `seq=6144` | A100 80GB (TBD min) | TBD / TBD | TBD | TBD | TBD | TBD | TBD | TBD | Pending |
| `gemma4-base` | 2026-12-23 | `Gemma-4-26B-A4B-it` | `pi` | N/A (`llama-server` vanilla `Q4_K_M`, `--eval-limit 25`) | Base | N/A | N/A | `13/15` (`86.67%`; `1` fail, `1` vis err) | N/A (Docker off) | `16.67%` (10/25) | `92.65%` EN / `78.77%` ZH (22/25) | N/A (Docker off) | `41.3` / `40.4` tok/s | `llama-server` baseline |
| `gemma4-pi-r01` | 2026-12-23 | `Gemma-4-26B-A4B-it` | `pi` | `v1` (187 train / 33 val) | `4-bit QLoRA`, `r=16`, `a=32`, `seq=6144` | A100 40GB (51.0 min / 6.94 CU) | `0.6874` / `0.5547` | `12/15` (`80.00%`; `2` fail, `1` vis err) | N/A (Docker off) | `16.67%` (8/25) | `80.90%` EN / `78.60%` ZH (20/25) | N/A (Docker off) | `40.2` / `39.9` tok/s | `REVIEW_BEFORE_PUBLISH` |
| `minicpm5-base` | TBD | `MiniCPM5-15B-A2.5B` | `pi` | N/A (Base Q4_K_M / Q8_0) | Base | N/A | N/A | TBD | TBD | TBD | TBD | TBD | TBD | Baseline |
| `minicpm5-pi-r01` | TBD | `MiniCPM5-15B-A2.5B` | `pi` | `v2` (`752` train / `133` val; 885 multi-teacher groups: Ox-Alpha 531, DeepSeek 324, GLM-5.2 22, seed 8) | `bf16` TRL/PEFT, `r=16`, `a=32`, `seq=6144`, `lr=2e-5`, `--save-best-lora` | A100 40GB (TBD min) | TBD / TBD | TBD | TBD | TBD | TBD | TBD | TBD | `v2` Gate 1 & 2 passed; awaiting Gate 3 |
| `qwen4-base` | TBD | `Qwen4-35B-A3B` | `pi` | N/A (`UD-IQ4_XS` / `UD-Q4_K_XL`) | Base | N/A | N/A | TBD | TBD | TBD | TBD | TBD | TBD | Baseline bar |
| `qwen4-pi-think-r01` | TBD | `Qwen4-35B-A3B` | `pi` | `v1-dual` (204 train / 37 val; 192 think + 49 no-think) | `bf16` TRL/PEFT `gguf_lora`, `r=32`, `a=64`, `seq=8192` | H200 141GB (TBD min) | TBD / TBD | TBD | TBD | TBD | TBD | TBD | TBD | Gate 1 & 2 passed; awaiting H200 Gate 3 |
| `muse-glimmer-1.5-base` | 2026-12-21 | `Muse-Glimmer-1.5-30B` | `pi` | N/A (`llama-server` QAD `INT4-Q4_K` + DFlash-2, `--eval-limit 25`) | Base | N/A | N/A | `11/13` (`2` fail, `2` TO) | N/A (Docker off) | `66.67%` (16/25) | `82.81%` EN / `71.06%` ZH (19/25) | N/A (Docker off) | `20.5` / `19.3` tok/s | `llama-server` baseline |
| `muse-glimmer-1.5-pi-r01` | 2026-12-21 | `Muse-Glimmer-1.5-30B` | `pi` | `v1-dual` (180 train / 33 val; 169 `high` + 44 `low`) | `4-bit QLoRA`, `r=16`, `a=32`, `seq=6144`, standalone F16 `--lora` (`199.9 MiB`, `scale=1.0`) | A100 40GB (94.7 min; peak 35.1 GiB) | `0.3034` / `0.3125` | `13/13` (`0` fail, `2` TO) | N/A (Docker off) | `50.00%` (15/25; `-34%` len) | `72.36%` EN / `79.77%` ZH (18/25, 1 err; `-51%` len) | N/A (Docker off) | `17.3` / `26.4` tok/s | `REVIEW_BEFORE_PUBLISH` |
| `muse-glimmer-1.5-pi-r01-s06` | 2026-12-21 | `Muse-Glimmer-1.5-30B` | `pi` | `v1-dual` (same adapter, `--lora-scaled :0.6`) | Same F16 `--lora` (`scale=0.6`) | N/A (eval only) | `0.3034` / `0.3125` | `10/12` (`2` fail, `3` TO) | N/A (Docker off) | `33.33%` (13/25; `-16%` len) | **`85.53%` EN / `79.93%` ZH** (`21/25`; `-26%` len) | N/A (Docker off) | `18.0` / `18.8` tok/s | `REVIEW_BEFORE_PUBLISH` (best r01 T-Eval) |
| `muse-glimmer-1.5-pi-r02` | 2026-12-25 | `Muse-Glimmer-1.5-30B` | `pi` | `v2-dual` (`320/637` train / `115` val; 579 groups: Ox-Alpha 315, DeepSeek 237, GLM-5.2 19, seed 8) | MLX 4-bit QLoRA, `r=16`, `a=32`, `seq=6144`, `lr=2e-5`, 40 steps, standalone F16 `--lora` (`199.9 MiB`, `scale=1.0`) | M1 Max 64 GB (`$0` CU; peak 29.6 GiB) | `0.2957` / **`0.2890`** | **`13/13`** (`0` fail, `2` TO) | N/A (Docker off) | **`66.67%`** (`16/25`; `-30%` tok, `-20%` time) | **`86.49%` EN / `77.29%` ZH** (`21/25`, `0` err; `-59%` tok, `-47%` time) | N/A (Docker off) | `17.0` / **`24.2`** tok/s | **`PUBLISHED`** (public HF) |
