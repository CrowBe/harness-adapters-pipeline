"""Unit tests for best-LoRA export reloading and response-only loss masking."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

from harness_tuning.masking import verify_response_only_masking

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_train_module():
    script_path = REPO_ROOT / "scripts" / "03_train_unsloth_colab.py"
    spec = importlib.util.spec_from_file_location("train_unsloth_colab", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeBaseModel:
    def __init__(self, weight: float) -> None:
        self.weight = weight


class _FakePeftModel:
    def __init__(self, base_model: _FakeBaseModel, adapter_tag: str, delta: float) -> None:
        self.base_model = base_model
        self.adapter_tag = adapter_tag
        self.delta = delta
        self.unload_calls = 0

    def unload(self) -> _FakeBaseModel:
        self.unload_calls += 1
        return self.base_model

    def merge_and_unload(self) -> SimpleNamespace:
        return SimpleNamespace(weight=self.base_model.weight + self.delta)


class _FakePeftModelFactory:
    def __init__(self, delta_by_dir: dict[str, float]) -> None:
        self.delta_by_dir = delta_by_dir
        self.calls: list[tuple[_FakeBaseModel, str]] = []

    def from_pretrained(self, base_model: _FakeBaseModel, adapter_dir: str) -> _FakePeftModel:
        self.calls.append((base_model, adapter_dir))
        return _FakePeftModel(
            base_model=base_model,
            adapter_tag=Path(adapter_dir).name,
            delta=self.delta_by_dir[adapter_dir],
        )


def test_prepare_peft_model_for_export_keeps_final_model(tmp_path: Path) -> None:
    mod = _load_train_module()
    base = _FakeBaseModel(weight=10.0)
    final_model = _FakePeftModel(base, adapter_tag="final", delta=2.0)
    factory = _FakePeftModelFactory(delta_by_dir={})

    selected = mod._prepare_peft_model_for_export(
        final_model,
        export_lora_dir=tmp_path / "lora_adapter",
        exported_checkpoint="final",
        peft_model_cls=factory,
    )

    assert selected is final_model
    assert final_model.unload_calls == 0
    assert factory.calls == []
    assert selected.merge_and_unload().weight == 12.0


def test_prepare_peft_model_for_export_reloads_best_adapter(tmp_path: Path) -> None:
    mod = _load_train_module()
    base = _FakeBaseModel(weight=10.0)
    final_model = _FakePeftModel(base, adapter_tag="final", delta=2.0)
    best_dir = tmp_path / "best_lora_adapter"
    best_dir.mkdir()
    factory = _FakePeftModelFactory(delta_by_dir={str(best_dir): 0.5})

    selected = mod._prepare_peft_model_for_export(
        final_model,
        export_lora_dir=best_dir,
        exported_checkpoint="best",
        peft_model_cls=factory,
    )

    assert selected is not final_model
    assert final_model.unload_calls == 1
    assert factory.calls == [(base, str(best_dir))]
    assert selected.merge_and_unload().weight == 10.5


def test_masking_minicpm5_chatml_tool_response_in_user_turn() -> None:
    rendered = (
        "<|im_start|>system\nYou are a coding assistant.<|im_end|>\n"
        "<|im_start|>user\nInspect foo.py.<|im_end|>\n"
        "<|im_start|>assistant\n<think>Read foo.py</think>\n"
        '<function name="read_file"><param name="path">foo.py</param></function><|im_end|>\n'
        "<|im_start|>user\n<tool_response>print('hi')</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nIt prints hi.<|im_end|>\n"
    )
    report = verify_response_only_masking(
        rendered,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    assert report.valid, report.errors
    assert report.assistant_spans == 2
    assert report.user_or_tool_spans == 2
    unmasked = "".join(rendered[s.char_start : s.char_end] for s in report.spans if not s.masked)
    assert "You are a coding assistant." not in unmasked
    assert "Inspect foo.py." not in unmasked
    assert "<tool_response>" not in unmasked
    assert "read_file" in unmasked
    assert "It prints hi." in unmasked


def test_masking_gemma4_inline_tool_response() -> None:
    rendered = (
        "<|turn>system\nSystem prompt.<turn|>\n"
        "<|turn>user\nCheck README.<turn|>\n"
        "<|turn>model\n<|channel>thought\nCall read.<channel|>"
        "<|tool_call>call:read{path:README.md}<tool_call|>"
        "<|tool_response>README_SECRET_BODY<tool_response|>"
        "The README is short.<turn|>\n"
    )
    report = verify_response_only_masking(
        rendered,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
        inline_masked_spans=[("<|tool_response>", "<tool_response|>")],
    )

    assert report.valid, report.errors
    assert report.assistant_spans == 2
    inline_spans = [s for s in report.spans if s.role == "inline_tool_resp"]
    assert len(inline_spans) == 1 and inline_spans[0].masked
    unmasked = "".join(rendered[s.char_start : s.char_end] for s in report.spans if not s.masked)
    assert "README_SECRET_BODY" not in unmasked
    assert "<|tool_response>" not in unmasked
    assert "<|tool_call>call:read" in unmasked
    assert "The README is short." in unmasked

    unmasked_leak = verify_response_only_masking(
        rendered,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
    )
    assert not unmasked_leak.valid
    assert any("tool_response" in err for err in unmasked_leak.errors)


def test_masking_muse_glimmer_extra_instruction_parts() -> None:
    rendered = (
        "<|start|>system<|message|>Sys<|eot|>"
        "<|start|>developer<|message|>Dev<|eot|>"
        "<|start|>user<|message|>List files.<|eot|>"
        "<|start|>assistant to=self<|message|>Run ls.<|eom|>"
        "<|start|>assistant to=bash<|message|><atem:function_calls>"
        '<atem:invoke name="bash"><atem:parameter name="cmd">ls</atem:parameter>'
        "</atem:invoke></atem:function_calls><|eom|>"
        '<|start|>tool bash<|message|><tool_output name="bash">a.py\nb.py</tool_output><|eot|>'
        "<|start|>assistant to=user<|message|>Found a.py and b.py.<|eot|>"
    )
    extra_parts = [
        "<|start|>tool",
        "<|start|>developer<|message|>",
        "<|start|>system<|message|>",
    ]
    report = verify_response_only_masking(
        rendered,
        instruction_part="<|start|>user<|message|>",
        response_part="<|start|>assistant",
        extra_instruction_parts=extra_parts,
    )

    assert report.valid, report.errors
    assert report.assistant_spans == 3
    unmasked = "".join(rendered[s.char_start : s.char_end] for s in report.spans if not s.masked)
    assert "Sys" not in unmasked
    assert "Dev" not in unmasked
    assert "List files." not in unmasked
    assert "<tool_output" not in unmasked
    assert "a.py\nb.py" not in unmasked
    assert "to=self" in unmasked
    assert "Found a.py and b.py." in unmasked

    without_extra = verify_response_only_masking(
        rendered,
        instruction_part="<|start|>user<|message|>",
        response_part="<|start|>assistant",
    )
    assert not without_extra.valid
    assert any("tool_output" in err for err in without_extra.errors)


def test_resolve_hf_token_from_hf_token_path(monkeypatch, tmp_path: Path) -> None:
    mod = _load_train_module()
    token_file = tmp_path / "custom_hf_token"
    token_file.write_text("  hf_from_path_123\n", encoding="utf-8")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("HF_TOKEN_PATH", str(token_file))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "empty_home"))

    resolved = mod.resolve_hf_token()
    assert resolved == "hf_from_path_123"
    assert mod.os.environ.get("HF_TOKEN") == "hf_from_path_123"


def test_resolve_hf_token_from_default_cache(monkeypatch, tmp_path: Path) -> None:
    mod = _load_train_module()
    cache_token = tmp_path / ".cache" / "huggingface" / "token"
    cache_token.parent.mkdir(parents=True)
    cache_token.write_text("hf_from_cache_456\n", encoding="utf-8")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    resolved = mod.resolve_hf_token()
    assert resolved == "hf_from_cache_456"
    assert mod.os.environ.get("HF_TOKEN") == "hf_from_cache_456"


def test_minicpm5_target_modules_regex_freezes_routed_experts() -> None:
    mod = _load_train_module()
    regex = mod.MODEL_PRESETS["minicpm5"]["target_modules"]
    assert isinstance(regex, str)
    pattern = re.compile(regex)

    assert pattern.fullmatch("model.layers.0.mlp.gate_proj")
    assert pattern.fullmatch("model.layers.1.self_attn.q_gate_proj")
    assert pattern.fullmatch("model.layers.1.self_attn.q_proj")
    assert pattern.fullmatch("model.layers.1.mlp.shared_experts.down_proj")
    assert not pattern.fullmatch("model.layers.1.mlp.experts.0.gate_proj")
    assert not pattern.fullmatch("model.layers.1.mlp.gate")
    assert "</tool_response>" in mod.MODEL_PRESETS["minicpm5"]["required_markers"]
