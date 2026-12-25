"""Model-agnostic chat_template.jinja loader, renderer, and strict validator (Ornith, Gemma 4, MiniCPM5, Qwen4, Muse Glimmer 1.5)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, ClassVar

from jinja2 import Undefined, nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from harness_tuning.config import resolve_repo_path


class _GenerationBlockExtension(Extension):
    """Support HF Transformers' `{% generation %}...{% endgeneration %}` chat_template tag."""

    tags: ClassVar[set[str]] = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(lineno)


class TemplateRenderError(RuntimeError):
    """Raised when a trajectory fails chat_template rendering or validation."""


def _raise_exception(message: str) -> None:
    raise TemplateRenderError(message)


def _jinja_tojson(value: Any, ensure_ascii: bool = False, **kwargs: Any) -> str:
    return json.dumps(value, ensure_ascii=ensure_ascii, **kwargs)


def _jinja_items(value: Any) -> list[tuple[Any, Any]]:
    if not isinstance(value, dict):
        raise TemplateRenderError(
            f"Expected dict for `|items` filter (tool_call.arguments must be a dict), got {type(value).__name__}"
        )
    return list(value.items())


def load_template_source(base_cfg: dict[str, Any]) -> str:
    template_path = resolve_repo_path(base_cfg["chat_template"]["pinned_template_path"])
    if not template_path.exists():
        raise FileNotFoundError(f"Pinned chat template missing: {template_path}")
    return template_path.read_text(encoding="utf-8")


# Backward-compatible alias
load_ornith_template_source = load_template_source


def verify_template_markers(template_source: str, base_cfg: dict[str, Any]) -> list[str]:
    required = base_cfg["chat_template"].get("required_markers", [])
    return [marker for marker in required if marker not in template_source]


def build_jinja_template(template_source: str):
    env = ImmutableSandboxedEnvironment(
        trim_blocks=False,
        lstrip_blocks=False,
        undefined=Undefined,
        extensions=[_GenerationBlockExtension],
    )
    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = _jinja_tojson
    env.filters["items"] = _jinja_items
    return env.from_string(template_source)


@dataclass
class ValidationResult:
    valid: bool
    rendered_text: str = ""
    errors: list[str] = field(default_factory=list)
    tool_call_count: int = 0
    assistant_turn_count: int = 0
    estimated_tokens: int = 0


def validate_tool_calls(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[str], int]:
    """Validate structural integrity of all tool_calls against declared tool schemas."""
    errors: list[str] = []
    tool_count = 0

    declared: dict[str, dict[str, Any]] = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        name = fn.get("name")
        if name:
            declared[name] = fn

    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls")
        if not tcs:
            continue
        if not isinstance(tcs, list):
            errors.append(f"message[{idx}]: tool_calls must be a list")
            continue
        for tc_idx, tc in enumerate(tcs):
            tool_count += 1
            if not isinstance(tc, dict):
                errors.append(f"message[{idx}].tool_calls[{tc_idx}]: expected dict")
                continue
            fn = tc.get("function", tc)
            if not isinstance(fn, dict):
                errors.append(f"message[{idx}].tool_calls[{tc_idx}].function: expected dict")
                continue
            name = fn.get("name")
            args = fn.get("arguments")
            if not isinstance(name, str) or not name.strip():
                errors.append(f"message[{idx}].tool_calls[{tc_idx}]: missing tool name")
                continue
            if not isinstance(args, dict):
                errors.append(
                    f"message[{idx}].tool_calls[{tc_idx}] ({name}): arguments must be dict, got {type(args).__name__}"
                )
                continue
            if declared and name not in declared:
                errors.append(
                    f"message[{idx}].tool_calls[{tc_idx}]: undeclared tool '{name}' (declared: {sorted(declared)})"
                )
            elif declared:
                params_schema = declared[name].get("parameters", {})
                required_keys = params_schema.get("required", [])
                for req in required_keys:
                    if req not in args or args[req] is None:
                        errors.append(
                            f"message[{idx}].tool_calls[{tc_idx}] ({name}): missing required argument '{req}'"
                        )
    return errors, tool_count


def render_and_validate_trajectory(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    template,
    reasoning_mode: str = "disabled",
    strict_tool_schema: bool = True,
    template_style: str = "ornith",
    bos_token: str = "",
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
) -> ValidationResult:
    """Render a conversation with the pinned chat_template.jinja and run strict model-aware checks."""
    errors: list[str] = []

    if not messages:
        return ValidationResult(valid=False, errors=["Empty messages list"])

    tc_errors, tool_count = validate_tool_calls(messages, tools if strict_tool_schema else None)
    errors.extend(tc_errors)

    assistant_turns = sum(1 for m in messages if m.get("role") == "assistant")
    if assistant_turns == 0:
        errors.append("Conversation has zero assistant turns")

    # Normalize optional keys for StrictUndefined Jinja safety across all templates
    render_messages: list[dict[str, Any]] = []
    for m in messages:
        copied = dict(m)
        if copied.get("role") == "assistant":
            copied.setdefault("reasoning_content", "")
            copied.setdefault("tool_calls", None)
        render_messages.append(copied)

    thinking_enabled = reasoning_mode != "disabled"
    resolved_effort: str | None = None
    if template_style == "qwen4":
        resolved_effort = "off" if not thinking_enabled else (reasoning_effort or "high")
    elif template_style == "muse_glimmer":
        # Muse Glimmer 1.5 accepts only: low (8), medium (32), high (256), xhigh (512).
        if not thinking_enabled or reasoning_effort in (None, "off"):
            resolved_effort = "low" if not thinking_enabled else "high"
        else:
            resolved_effort = reasoning_effort
    resolved_preserve = thinking_enabled if preserve_thinking is None else preserve_thinking

    rendered = ""
    if not errors:
        try:
            render_kwargs: dict[str, Any] = {
                "messages": render_messages,
                "tools": tools or [],
                "add_generation_prompt": False,
                "add_vision_id": False,
                "bos_token": bos_token,
                "enable_thinking": thinking_enabled,
                "reasoning_effort": resolved_effort,
                "preserve_thinking": resolved_preserve,
            }
            if template_style == "muse_glimmer":
                render_kwargs["current_date"] = None
            rendered = template.render(**render_kwargs)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Jinja template render failed: {exc}")

    if rendered:
        if template_style == "gemma4":
            open_turns = rendered.count("<|turn>")
            close_turns = rendered.count("<turn|>")
            if open_turns != close_turns:
                errors.append(f"Unbalanced Gemma 4 <|turn> ({open_turns}) vs <turn|> ({close_turns})")

            sys_end = rendered.find("<turn|>\n")
            body = rendered[sys_end:] if sys_end != -1 else rendered
            open_tc = body.count("<|tool_call>")
            close_tc = body.count("<tool_call|>")
            if open_tc != close_tc:
                errors.append(f"Unbalanced <|tool_call> ({open_tc}) vs <tool_call|> ({close_tc})")
            if open_tc != tool_count:
                errors.append(f"Rendered <|tool_call> count ({open_tc}) != structured tool_calls ({tool_count})")

            open_tr = body.count("<|tool_response>")
            close_tr = body.count("<tool_response|>")
            if open_tr != close_tr:
                errors.append(f"Unbalanced <|tool_response> ({open_tr}) vs <tool_response|> ({close_tr})")
            if "<|tool_response>response:unknown{" in body:
                errors.append("Unresolved tool_response name (`response:unknown{...}`): missing tool_call_id/name link")

            if reasoning_mode == "disabled":
                non_empty_thoughts = re.findall(r"<\|channel>thought\s*([^\s<][^<]*?)\s*<channel\|>", body)
                if non_empty_thoughts:
                    errors.append(
                        f"reasoning_mode='disabled' violated: found {len(non_empty_thoughts)} non-empty Gemma 4 thought block(s)"
                    )
        elif template_style == "qwen4":
            # Qwen4 (`qwen4_moe`) ChatML + Reasoning effort header + `<|im_start|>tool\n` turns +
            # XML `<tool_call>\n<function=...>\n<parameter=...>`.
            if rendered.count("<|im_start|>") != rendered.count("<|im_end|>"):
                errors.append("Unbalanced <|im_start|> / <|im_end|> markers in rendered text")

            expected_effort_hdr = f"Reasoning effort is set to {resolved_effort}."
            if expected_effort_hdr not in rendered[:200]:
                errors.append(f"Missing Qwen4 reasoning effort header ({expected_effort_hdr!r})")

            assistant_bodies = re.findall(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", rendered, flags=re.DOTALL)
            if len(assistant_bodies) != assistant_turns:
                errors.append(
                    f"Rendered assistant turns ({len(assistant_bodies)}) != structured assistant turns ({assistant_turns})"
                )

            combined_assistant = "\n".join(assistant_bodies)
            open_think = combined_assistant.count("<think>")
            close_think = combined_assistant.count("</think>")
            if open_think != close_think:
                errors.append(f"Unbalanced <think> ({open_think}) vs </think> ({close_think}) in assistant turns")
            if open_think < assistant_turns:
                errors.append(
                    f"Expected at least {assistant_turns} <think> blocks in assistant turns, found {open_think}"
                )

            open_tc = combined_assistant.count("<tool_call>")
            close_tc = combined_assistant.count("</tool_call>")
            open_fn = len(re.findall(r"<function=[^>]+>", combined_assistant))
            close_fn = combined_assistant.count("</function>")
            if open_tc != close_tc:
                errors.append(f"Unbalanced <tool_call> ({open_tc}) vs </tool_call> ({close_tc})")
            if open_fn != close_fn:
                errors.append(f"Unbalanced <function=...> ({open_fn}) vs </function> ({close_fn})")
            if open_tc != tool_count:
                errors.append(f"Rendered <tool_call> count ({open_tc}) != structured tool_calls ({tool_count})")

            if reasoning_mode == "disabled":
                non_empty_thinks = re.findall(r"<think>\s*([^\s<][^<]*?)\s*</think>", combined_assistant)
                if non_empty_thinks:
                    errors.append(
                        f"reasoning_mode='disabled' violated: found {len(non_empty_thinks)} non-empty <think> block(s)"
                    )
        elif template_style == "muse_glimmer":
            # Muse Glimmer 1.5 (`muse_glimmer`): `<|begin_of_text|><|start|>...<|message|>...<|eom|>`/`<|eot|>`,
            # `to=self` private reasoning, `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">`,
            # and `<|start|>tool <name><|message|><tool_output name="...">...</tool_output><|eot|>`.
            effort_map = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
            expected_strength = f"Reasoning strength: {effort_map.get(resolved_effort or 'high', 256)}."
            if expected_strength not in rendered:
                errors.append(f"Missing Muse Glimmer reasoning strength header ({expected_strength!r})")

            starts = rendered.count("<|start|>")
            ends = rendered.count("<|eot|>") + rendered.count("<|eom|>")
            if starts != ends:
                errors.append(
                    f"Unbalanced Muse Glimmer <|start|> ({starts}) vs <|eot|>+<|eom|> ({ends})"
                )

            sys_end = rendered.find("<|eot|>")
            body = rendered[sys_end + len("<|eot|>") :] if sys_end != -1 else rendered

            open_fc = body.count("<atem:function_calls>")
            close_fc = body.count("</atem:function_calls>")
            open_inv = len(re.findall(r'<atem:invoke name="[^"]+">', body))
            close_inv = body.count("</atem:invoke>")
            if open_fc != close_fc:
                errors.append(f"Unbalanced <atem:function_calls> ({open_fc}) vs </atem:function_calls> ({close_fc})")
            if open_inv != close_inv:
                errors.append(f"Unbalanced <atem:invoke> ({open_inv}) vs </atem:invoke> ({close_inv})")
            if open_inv != tool_count:
                errors.append(f"Rendered <atem:invoke> count ({open_inv}) != structured tool_calls ({tool_count})")

            tool_turns = sum(1 for m in messages if m.get("role") == "tool")
            open_to = len(re.findall(r'<tool_output name="[^"]+">', body))
            close_to = body.count("</tool_output>")
            if open_to != close_to:
                errors.append(f"Unbalanced <tool_output> ({open_to}) vs </tool_output> ({close_to})")
            if open_to != tool_turns:
                errors.append(f"Rendered <tool_output> count ({open_to}) != structured tool turns ({tool_turns})")

            if reasoning_mode == "disabled":
                self_blocks = re.findall(r"<\|start\|>assistant to=self<\|message\|>(.*?)<\|eom\|>", body, flags=re.DOTALL)
                if self_blocks:
                    errors.append(
                        f"reasoning_mode='disabled' violated: found {len(self_blocks)} Muse Glimmer `to=self` block(s)"
                    )
        elif template_style == "minicpm5":
            # MiniCPM5 (`minicpm5_moe`) ChatML + <think> + XML <function name="..."><param name="...">...</param></function>
            # (no outer <tool_call> wrapper; tool responses live in `<|im_start|>user\n<tool_response>...</tool_response>`).
            if rendered.count("<|im_start|>") != rendered.count("<|im_end|>"):
                errors.append("Unbalanced <|im_start|> / <|im_end|> markers in rendered text")

            assistant_bodies = re.findall(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", rendered, flags=re.DOTALL)
            if len(assistant_bodies) != assistant_turns:
                errors.append(
                    f"Rendered assistant turns ({len(assistant_bodies)}) != structured assistant turns ({assistant_turns})"
                )

            combined_assistant = "\n".join(assistant_bodies)
            open_think = combined_assistant.count("<think>")
            close_think = combined_assistant.count("</think>")
            if open_think != close_think:
                errors.append(f"Unbalanced <think> ({open_think}) vs </think> ({close_think}) in assistant turns")
            if open_think < assistant_turns:
                errors.append(
                    f"Expected at least {assistant_turns} <think> blocks in assistant turns, found {open_think}"
                )

            open_fn = len(re.findall(r'<function name="[^"]+">', combined_assistant))
            close_fn = combined_assistant.count("</function>")
            if open_fn != close_fn:
                errors.append(f'Unbalanced <function name="..."> ({open_fn}) vs </function> ({close_fn})')
            if open_fn != tool_count:
                errors.append(
                    f'Rendered <function name="..."> count ({open_fn}) != structured tool_calls ({tool_count})'
                )

            if reasoning_mode == "disabled":
                non_empty_thinks = re.findall(r"<think>\s*([^\s<][^<]*?)\s*</think>", combined_assistant)
                if non_empty_thinks:
                    errors.append(
                        f"reasoning_mode='disabled' violated: found {len(non_empty_thinks)} non-empty <think> block(s)"
                    )
        else:
            # Ornith (`qwen3_5_moe`) ChatML + XML <tool_call><function=...> checks
            if rendered.count("<|im_start|>") != rendered.count("<|im_end|>"):
                errors.append("Unbalanced <|im_start|> / <|im_end|> markers in rendered text")
            if rendered.count("<think>") != rendered.count("</think>"):
                errors.append("Unbalanced <think> / </think> tags in rendered text")
            if rendered.count("<think>") < assistant_turns:
                errors.append(
                    f"Expected at least {assistant_turns} <think> blocks, found {rendered.count('<think>')}"
                )

            system_end = rendered.find("<|im_end|>\n")
            body = rendered[system_end:] if system_end != -1 else rendered
            open_tc = body.count("<tool_call>")
            close_tc = body.count("</tool_call>")
            open_fn = len(re.findall(r"<function=[^>]+>", body))
            close_fn = body.count("</function>")
            if open_tc != close_tc:
                errors.append(f"Unbalanced <tool_call> ({open_tc}) vs </tool_call> ({close_tc})")
            if open_fn != close_fn:
                errors.append(f"Unbalanced <function=...> ({open_fn}) vs </function> ({close_fn})")
            if open_tc != tool_count:
                errors.append(f"Rendered <tool_call> count ({open_tc}) != structured tool_calls ({tool_count})")

            if reasoning_mode == "disabled":
                non_empty_thinks = re.findall(r"<think>\s*([^\s<][^<]*?)\s*</think>", body)
                if non_empty_thinks:
                    errors.append(
                        f"reasoning_mode='disabled' violated: found {len(non_empty_thinks)} non-empty <think> block(s)"
                    )

    estimated_tokens = max(1, len(rendered) // 4) if rendered else 0
    return ValidationResult(
        valid=(len(errors) == 0),
        rendered_text=rendered,
        errors=errors,
        tool_call_count=tool_count,
        assistant_turn_count=assistant_turns,
        estimated_tokens=estimated_tokens,
    )
