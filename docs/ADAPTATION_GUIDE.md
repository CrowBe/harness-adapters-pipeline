# Harness Adaptation Guide

This pipeline is intentionally **harness-agnostic**: `configs/base_model.yaml`, the Ornith chat template, the Unsloth A100 trainer, the `gBench` runner, and the `harness-hub` release card generator require **zero code edits** when adding a new coding or agent harness (such as `opencode`, `claude-code`, or `hermes`).

Only two files are required per new harness:
1. `configs/harnesses/<new_harness>.yaml`
2. `harness_tuning/parsers/<new_harness>.py` (only needed if the harness does not already export OpenAI-format JSONL; otherwise set `parser: "generic_openai"`).

---

## Step-by-Step Checklist for Onboarding a New Harness

### 1. Clone the Harness YAML Config
```bash
cp configs/harnesses/pi.yaml configs/harnesses/<new_harness>.yaml
```

Update the following sections in `configs/harnesses/<new_harness>.yaml`:
- **`harness.name` / `display_name` / `parser`**: Set `name` (e.g., `opencode`) and point `parser` to your new parser key (or `generic_openai`).
- **`system_prompt`**: Paste the harness's canonical core operating prompt (strip machine-specific working directories, secrets, or volatile date strings so the adapter generalizes cleanly).
- **`tools`**: Replace `pi`'s 4 tools (`read`, `bash`, `edit`, `write`) with the exact tool names, descriptions, and JSON parameter schemas used by your target harness.
  - Ensure every required parameter is listed under `parameters.required` so Gate 1 catches malformed tool calls.
- **`reasoning_policy`**:
  - Use `mode: "disabled"` for fast local coding agents where `<think>` tokens hurt latency/context budget.
  - Use `mode: "concise"` (`max_think_chars: 400`) if the target harness benefits from short planning traces before multi-file edits.
  - Use `mode: "preserve"` to keep full reasoning chains.
- **`dataset.raw_log_globs` / `seed_files` / `output_dir`**:
  - Point `raw_log_globs` to the harness's local session store (e.g., `~/.claude/projects/**/*.jsonl`, `~/.local/share/opencode/storage/**/*.json`, `~/.hermes/sessions/**/*.jsonl`).
  - Create a small seed file `data/seed/<new_harness>_seed_trajectories.jsonl` (6–10 clean trajectories) for instant Gate 1 verification.
  - Set `output_dir: "data/processed/<new_harness>"`.
- **`gbench`**:
  - Set `results_dir: "results/<new_harness>"` and align `thinking: true|false` with `reasoning_policy.mode`.

---

### 2. Implement a Custom Trace Parser (If Needed)
Create `harness_tuning/parsers/<new_harness>.py` subclassing `HarnessTraceParser`:

```python
from pathlib import Path
from typing import Any

from harness_tuning.parsers.base import (
    HarnessTraceParser,
    NormalizedTrajectory,
    apply_reasoning_policy,
    coerce_arguments_dict,
    truncate_tool_output,
)


class MyHarnessTraceParser(HarnessTraceParser):
    harness_name = "my_harness"

    def parse_file(
        self,
        path: Path,
        harness_cfg: dict[str, Any],
    ) -> list[NormalizedTrajectory]:
        # 1. Read raw harness session file (JSON / JSONL / SQLite export)
        # 2. Reconstruct linear message sequence: system, user, assistant, tool
        # 3. For every assistant turn:
        #      clean_text, clean_think = apply_reasoning_policy(text, thinking, harness_cfg["reasoning_policy"])
        #      coerce every tool_call.arguments with coerce_arguments_dict(...)
        # 4. Drop aborted/errored assistant turns so you never train on broken tool calls
        # 5. Truncate oversized tool outputs with truncate_tool_output(...)
        return []
```

Register it in `harness_tuning/parsers/__init__.py`:

```python
from harness_tuning.parsers.my_harness import MyHarnessTraceParser

_REGISTRY: dict[str, type[HarnessTraceParser]] = {
    "pi": PiTraceParser,
    "generic_openai": GenericOpenAITraceParser,
    "my_harness": MyHarnessTraceParser,
}
```

---

### 3. Validate End-to-End with Gates 1 & 2

```bash
# Gate 1: Local schema, Ornith chat_template.jinja, and response-only masking validation
uv run python scripts/01_prepare_dataset.py --harness <new_harness> --include-seed \
  --push-to-hub "$HF_NAMESPACE/ornith-1.5-<new_harness>-sft"

# Gate 2: Zero-GPU Colab CPU smoke test (CPU is default when --gpu is omitted)
colab run scripts/02_smoke_test_colab.py \
  --dataset-repo "$HF_NAMESPACE/ornith-1.5-<new_harness>-sft" \
  --lora-repo "$HF_NAMESPACE/Ornith-1.5-35B-A3B-<new_harness>-lora" \
  --gguf-repo "$HF_NAMESPACE/Ornith-1.5-35B-A3B-<new_harness>-GGUF" \
  --require-hf-auth
```

---

### 4. Train, Benchmark & Release
Every downstream command simply swaps `--harness pi` for `--harness <new_harness>`:
- `scripts/03_train_unsloth_colab.py --harness <new_harness> ...`
- `scripts/04_run_gbench.py --harness <new_harness> --label baseline|adapted`
- `scripts/05_prepare_hf_release.py --harness <new_harness> --namespace "$HF_NAMESPACE"`

---

## Harness-Specific Hints

| Target Harness | Typical Log Location / Format | Key Parser Notes |
| :--- | :--- | :--- |
| `pi` (implemented) | `~/.pi/agent/sessions/**/*.jsonl` (v3 tree JSONL) | Reconstruct active branch via `id`/`parentId`; map `toolCall` -> OpenAI `tool_calls` and `toolResult` -> `role: tool`. |
| `claude-code` | `~/.claude/projects/**/*.jsonl` | Map Anthropic `tool_use` / `tool_result` blocks; handle `thinking` blocks via `reasoning_policy`; reconstruct `uuid`/`parentUuid` chain. |
| `opencode` | `~/.local/share/opencode/storage/` | Join session, message, and part JSON records by `sessionID`/`messageID`; normalize tool arguments to dicts. |
| `hermes` | `~/.hermes/sessions/**/*.jsonl` | OpenAI-compatible tool call records; often compatible with `generic_openai` after filtering non-message metadata lines. |
