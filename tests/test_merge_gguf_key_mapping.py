from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "06_merge_and_quantize_gguf.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("merge_and_quantize_gguf", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_exact_match_passes_through_unremapped():
    mod = _load_module()
    weight_map = {
        "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
        "model.layers.0.mlp.down_proj.weight": "model-00002-of-00002.safetensors",
    }
    key_map, remapped, missing = mod.resolve_lora_to_base_keys(
        list(weight_map.keys()), weight_map, model_type="minicpm5_moe"
    )
    assert key_map == {k: k for k in weight_map}
    assert remapped == []
    assert missing == []


def test_minicpm5_moe_remaps_q_gate_proj_to_q_proj():
    mod = _load_module()
    q_gate = "model.layers.0.self_attn.q_gate_proj.weight"
    q_base = "model.layers.0.self_attn.q_proj.weight"
    k_base = "model.layers.0.self_attn.k_proj.weight"
    weight_map = {
        q_base: "model-00001-of-00004.safetensors",
        k_base: "model-00001-of-00004.safetensors",
    }

    key_map, remapped, missing = mod.resolve_lora_to_base_keys(
        [q_gate, k_base], weight_map, model_type="minicpm5_moe"
    )
    assert key_map == {q_gate: q_base, k_base: k_base}
    assert remapped == [(q_gate, q_base)]
    assert missing == []


def test_minicpm5_moe_prefers_exact_match_when_q_gate_proj_exists():
    mod = _load_module()
    q_gate = "model.layers.0.self_attn.q_gate_proj.weight"
    q_base = "model.layers.0.self_attn.q_proj.weight"
    weight_map = {
        q_gate: "model-00001-of-00004.safetensors",
        q_base: "model-00001-of-00004.safetensors",
    }

    key_map, remapped, missing = mod.resolve_lora_to_base_keys(
        [q_gate], weight_map, model_type="minicpm5_moe"
    )
    assert key_map == {q_gate: q_gate}
    assert remapped == []
    assert missing == []


def test_minicpm5_moe_flags_q_gate_proj_missing_when_target_absent():
    mod = _load_module()
    q_gate = "model.layers.0.self_attn.q_gate_proj.weight"
    weight_map = {
        "model.layers.0.self_attn.k_proj.weight": "model-00001-of-00004.safetensors",
    }

    key_map, remapped, missing = mod.resolve_lora_to_base_keys(
        [q_gate], weight_map, model_type="minicpm5_moe"
    )
    assert key_map == {}
    assert remapped == []
    assert missing == [q_gate]


@pytest.mark.parametrize("model_type", ["muse_glimmer", "qwen3_5_moe", None])
def test_non_minicpm5_does_not_remap_q_gate_proj(model_type):
    mod = _load_module()
    q_gate = "model.layers.0.self_attn.q_gate_proj.weight"
    q_base = "model.layers.0.self_attn.q_proj.weight"
    weight_map = {q_base: "model-00001-of-00002.safetensors"}

    key_map, remapped, missing = mod.resolve_lora_to_base_keys(
        [q_gate], weight_map, model_type=model_type
    )
    assert key_map == {}
    assert remapped == []
    assert missing == [q_gate]


def test_collision_between_q_gate_proj_and_q_proj_raises():
    mod = _load_module()
    q_gate = "model.layers.0.self_attn.q_gate_proj.weight"
    q_base = "model.layers.0.self_attn.q_proj.weight"
    weight_map = {q_base: "model-00001-of-00004.safetensors"}

    with pytest.raises(ValueError, match="collision"):
        mod.resolve_lora_to_base_keys(
            [q_gate, q_base], weight_map, model_type="minicpm5_moe"
        )


def test_pattern_lookup_matches_original_q_gate_proj_module_path():
    mod = _load_module()
    orig_mod_path = "model.layers.0.self_attn.q_gate_proj"
    q_gate = f"{orig_mod_path}.weight"
    q_base = "model.layers.0.self_attn.q_proj.weight"
    weight_map = {q_base: "model-00001-of-00004.safetensors"}

    orig_module_paths = {q_gate: orig_mod_path}
    key_map, remapped, missing = mod.resolve_lora_to_base_keys(
        orig_module_paths.keys(), weight_map, model_type="minicpm5_moe"
    )
    assert remapped == [(q_gate, q_base)]
    assert missing == []

    resolved_module_paths = {
        resolved_key: orig_module_paths[orig_key]
        for orig_key, resolved_key in key_map.items()
    }
    assert resolved_module_paths[q_base] == orig_mod_path

    # Exact module path, suffix pattern, and regex pattern all resolve to q_gate_proj entry.
    assert (
        mod._lookup_pattern_value(
            {orig_mod_path: 64}, resolved_module_paths[q_base], default=16.0
        )
        == 64.0
    )
    assert (
        mod._lookup_pattern_value(
            {"q_gate_proj": 32}, resolved_module_paths[q_base], default=16.0
        )
        == 32.0
    )
    assert (
        mod._lookup_pattern_value(
            {r"model\.layers\.\d+\.self_attn\.q_gate_proj": 48},
            resolved_module_paths[q_base],
            default=16.0,
        )
        == 48.0
    )
