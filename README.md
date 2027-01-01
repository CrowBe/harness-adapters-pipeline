> **Moved:** This repository has been consolidated into **[CrowBe/applied-ai](https://github.com/CrowBe/applied-ai)** (`harnessing/`, `configs/`, and `results/harnessing/`). Live benchmarks: [evals.smartlikeacrow.com](https://evals.smartlikeacrow.com).

# Harness Adapters Pipeline

A repeatable, model- and harness-agnostic LoRA fine-tuning, `gBench` evaluation, and Hugging Face (`harness-hub`-style) release pipeline for sparse MoE base models:
- **[`ornith-ai/Ornith-1.5-35B-A3B`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B)** (`qwen3_5_moe`, 35B / 3B active — `configs/base_model.yaml`, `--model-preset ornith`)
- **[`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it)** (`gemma4`, 26B / 4B active — `configs/models/gemma4_26b_a4b.yaml`, `--model-preset gemma4`)
- **[`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)** (`minicpm5_moe`, 15B / 2.5B active — `configs/models/minicpm5_15b_a2_5b.yaml`, `--model-preset minicpm5`; fits native BF16 LoRA on Colab A100 40GB)
- **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (`qwen4_moe`, 35B MoE + 20B Engram / 3B active — `configs/models/qwen4_35b_a3b.yaml`; Mac Studio `gBench` baseline target, Colab training deferred)

- **First target harness:** `pi`
- **Training compute:** Google Colab (`A100 80GB`) via `google-colab-cli` (`colab run`) + Unsloth (`bf16` LoRA, `load_in_4bit: false`)
- **Local inference & evaluation:** Apple Mac Studio (M1 Max, 64GB unified RAM) serving `Q4_K_M` GGUF at `http://localhost:8000/v1`, benchmarked before/after via `gBench`

## Repository Layout

```text
harness-adapters-pipeline/
├── AGENTS.md                            # Agent entrypoint pointing to workspace operator skill
├── .agents/skills/harness-tuning-operator/
│   ├── SKILL.md                         # Unified operator skill (harness-tuning + colab + gbench)
│   └── references/
│       ├── colab-cli-reference.md       # Upstream google-colab-cli operator instructions & gotchas
│       └── gbench-reference.md          # Upstream gBench remote-endpoint, Golden Set & evals guide
├── configs/
│   ├── base_model.yaml                  # Default base model: Ornith-1.5-35B-A3B (qwen3_5_moe)
│   ├── models/
│   │   └── gemma4_26b_a4b.yaml          # Alternate base model: Gemma-4-26B-A4B-it (gemma4 MoE)
│   ├── templates/
│   │   ├── ornith_chat_template.jinja   # Pinned Ornith chat template (<think> + XML <tool_call>)
│   │   └── gemma4_chat_template.jinja   # Pinned Gemma 4 chat template (<|turn> + <|tool_call>)
│   └── harnesses/
│       └── pi.yaml                      # pi prompt, tool schemas, reasoning policy, gBench suites
├── harness_tuning/                      # Shared config, template, masking, HF sources & parsers
├── data/
│   ├── seed/pi_seed_trajectories.jsonl  # Validated seed SWE/tool-use trajectories for Gate 1
│   ├── raw/                             # Raw harness logs & HF cache (gitignored)
│   └── processed/                       # Prepared train/val JSONL + reports (gitignored)
├── scripts/
│   ├── 01_prepare_dataset.py            # Trace conversion, chat-template validation, masking check, split
│   ├── 02_smoke_test_colab.py           # Zero-GPU Colab CPU gate (colab run)
│   ├── 03_train_unsloth_colab.py        # Self-contained A100 BF16 LoRA train + HF safetensors/GGUF push
│   ├── 04_run_gbench.py                 # Identical baseline vs adapted gBench runner + delta report
│   └── 05_prepare_hf_release.py         # harness-hub style README.md model card generator
├── docs/
│   ├── RUNBOOK.md                       # Step-by-step execution guide & Colab credit guardrails
│   ├── ADAPTATION_GUIDE.md              # How to onboard opencode, claude-code, hermes, etc.
│   └── EXPERIMENT_LOG.md                # Timestamped experiment & benchmark delta log
└── results/                             # Raw gBench JSON outputs and markdown comparison reports
```

## Quick Start (Pull on Mac Studio & Kick Off)

1. Clone this repository on your Mac Studio and sync Python deps (`uv sync`). Any Antigravity/agent session opened in this folder will automatically discover `.agents/skills/harness-tuning-operator/SKILL.md` and `AGENTS.md`.
2. Prepare and validate the dataset locally from `harness-hub`'s curated `pi` trace manifest (**Gate 1**):
   ```bash
   uv run python scripts/01_prepare_dataset.py --harness pi --from-harness-hub --include-seed --push-to-hub "$HF_NAMESPACE/ornith-1.5-pi-sft"
   ```
3. Run the zero-GPU Colab CPU smoke test (**Gate 2** — CPU is default when `--gpu` is omitted):
   ```bash
   colab run scripts/02_smoke_test_colab.py --dataset-repo "$HF_NAMESPACE/ornith-1.5-pi-sft"
   ```
4. Only after Gates 1 & 2 pass and you confirm repo names + compute estimate (**Gate 3**), launch A100 training via `colab run --gpu A100 scripts/03_train_unsloth_colab.py ...`.
5. Run before/after `gBench` locally and generate the `harness-hub` release card via `scripts/04_run_gbench.py` and `scripts/05_prepare_hf_release.py`.

See [docs/ADAPTATION_GUIDE.md](docs/ADAPTATION_GUIDE.md) to adapt this pipeline to another coding harness.
