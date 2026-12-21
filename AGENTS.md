# Harness Tuning Agent Instructions

This repository implements a repeatable, harness-agnostic LoRA fine-tuning, `gBench` evaluation, and Hugging Face (`harness-hub`) publishing pipeline for sparse MoE base models:
- **`ornith-ai/Ornith-1.5-35B-A3B`** (`qwen3_5_moe`, default: `configs/base_model.yaml`, `--model-preset ornith`)
- **`google/gemma-4-26B-A4B-it`** (`gemma4`, `configs/models/gemma4_26b_a4b.yaml`, `--model-preset gemma4`)
- **`openbmb/MiniCPM5-15B-A2.5B`** (`minicpm5_moe`, `configs/models/minicpm5_15b_a2_5b.yaml`, `--model-preset minicpm5` — native BF16 LoRA on Colab A100 40GB via TRL/PEFT `transformers>=5.25.0`)
- **`Qwen/Qwen4-35B-A3B`** (`qwen4_moe`, `configs/models/qwen4_35b_a3b.yaml` — Option A single NVIDIA H200 141GB BF16 LoRA via `scripts/03_train_qwen4_h200.py`, dual thinking + non-thinking SFT via `Qwen4ChatEncoder.render_tokens_and_labels`, standalone F16 GGUF LoRA `--lora` for both 36GB MBP M3 Max `UD-IQ4_XS` and 64GB Mac Studio M1 Max `UD-Q4_K_XL` with Engram SSD offload)
- **`meta-models/Muse-Glimmer-1.5-30B`** (`muse_glimmer`, `configs/models/muse_glimmer_1_5_30b.yaml`, `--model-preset muse_glimmer` — dense 29.6B causal LM + ~1.8B frozen ViT-G/14, 1M+ context, dual `high` concise `to=self` + `low` direct SFT via `transformers>=5.27.0`, supports 4-bit QLoRA on Colab A100 40GB or BF16 LoRA on 80GB+, exports standalone F16 `--lora` GGUF stacking onto Meta's QAD `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + DFlash-2 + `mmproj`)

## Mandatory Skill Activation
Before running dataset preparation, Colab CPU/GPU jobs (`colab`), local `gBench` benchmarks (`gbench`), or Hugging Face releases, read and follow the workspace operator skill:
- [`.agents/skills/harness-tuning-operator/SKILL.md`](./.agents/skills/harness-tuning-operator/SKILL.md)
- Colab CLI reference: [`.agents/skills/harness-tuning-operator/references/colab-cli-reference.md`](./.agents/skills/harness-tuning-operator/references/colab-cli-reference.md)
- gBench reference: [`.agents/skills/harness-tuning-operator/references/gbench-reference.md`](./.agents/skills/harness-tuning-operator/references/gbench-reference.md)

## Non-Negotiable Guardrails
1. **Protect Colab compute units**: Never invoke `colab run --gpu A100` until Gate 1 (`scripts/01_prepare_dataset.py` exit `0`, 0 emitted errors), Gate 2 (`colab run scripts/02_smoke_test_colab.py ...` on free CPU, exit `0`), and Gate 3 (explicit user confirmation of repo names & compute estimate) have all passed.
2. **Exact CLI flags**:
   - `colab run` uses CPU by default (do **not** pass `--cpu`). Valid `--gpu` values: `T4`, `L4`, `G4`, `H100`, `A100` (unrecognized values silently fall back to `A100`).
   - `gbench` runs Golden Set via `--golden-only` (not `--evals golden_set`), serving campaigns via `--serving-only --campaign agentic --no-stress-test`, and academic/tool-use suites via `--evals-only --evals <suite> --max-output-tokens <N>`.
3. **Model integrity**: Keep `load_in_4bit: false` (BF16 LoRA) for sparse MoEs (`qwen3_5_moe`, `gemma4`, and `minicpm5_moe`), preserve each model's pinned `chat_template.jinja`, pass `--model-preset gemma4` for Gemma 4 so inline `<|tool_response>...<tool_response|>` spans inside model turns are masked out of loss, and pass `--min-p 0` when serving `MiniCPM5-15B-A2.5B` via `llama-server` (`>= b12847`).
4. **Never commit secrets or raw caches**: Keep `.env`, `data/raw/*`, `data/processed/*`, and `*.gguf` out of git.
