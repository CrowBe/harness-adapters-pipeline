"""Response-only loss masking verification mirroring Unsloth's train_on_responses_only + inline span masking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MaskSpan:
    role: str
    masked: bool
    char_start: int
    char_end: int
    preview: str


@dataclass
class MaskVerificationReport:
    valid: bool
    total_chars: int
    unmasked_chars: int
    masked_chars: int
    unmasked_ratio: float
    assistant_spans: int
    user_or_tool_spans: int
    spans: list[MaskSpan] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _split_inline_masked_spans(
    text: str,
    base_offset: int,
    inline_masked_spans: list[tuple[str, str]],
) -> tuple[list[MaskSpan], list[str]]:
    """
    Split an assistant response body around inline masked blocks (e.g. Gemma 4's
    `<|tool_response>...<tool_response|>` blocks embedded inside `<|turn>model\\n...<turn|>`).
    """
    if not inline_masked_spans:
        return (
            [
                MaskSpan(
                    role="assistant_body",
                    masked=False,
                    char_start=base_offset,
                    char_end=base_offset + len(text),
                    preview=text[:80].replace("\n", "\\n"),
                )
            ],
            [],
        )

    errors: list[str] = []
    # Collect non-overlapping (start, end) intervals inside `text` to mask
    intervals: list[tuple[int, int]] = []
    for start_tok, end_tok in inline_masked_spans:
        cursor = 0
        while True:
            s_idx = text.find(start_tok, cursor)
            if s_idx == -1:
                break
            e_idx = text.find(end_tok, s_idx + len(start_tok))
            if e_idx == -1:
                errors.append(
                    f"Unclosed inline masked span starting with {start_tok!r} at offset {base_offset + s_idx}"
                )
                break
            e_end = e_idx + len(end_tok)
            intervals.append((s_idx, e_end))
            cursor = e_end

    intervals.sort()
    spans: list[MaskSpan] = []
    pos = 0
    for s_idx, e_end in intervals:
        if s_idx > pos:
            chunk = text[pos:s_idx]
            spans.append(
                MaskSpan(
                    role="assistant_body",
                    masked=False,
                    char_start=base_offset + pos,
                    char_end=base_offset + s_idx,
                    preview=chunk[:80].replace("\n", "\\n"),
                )
            )
        masked_chunk = text[s_idx:e_end]
        spans.append(
            MaskSpan(
                role="inline_tool_resp",
                masked=True,
                char_start=base_offset + s_idx,
                char_end=base_offset + e_end,
                preview=masked_chunk[:80].replace("\n", "\\n"),
            )
        )
        pos = e_end

    if pos < len(text):
        tail = text[pos:]
        spans.append(
            MaskSpan(
                role="assistant_body",
                masked=False,
                char_start=base_offset + pos,
                char_end=base_offset + len(text),
                preview=tail[:80].replace("\n", "\\n"),
            )
        )

    return spans, errors


def verify_response_only_masking(
    rendered_text: str,
    instruction_part: str = "<|im_start|>user\n",
    response_part: str = "<|im_start|>assistant\n",
    inline_masked_spans: list[tuple[str, str]] | list[list[str]] | None = None,
    extra_instruction_parts: list[str] | None = None,
) -> MaskVerificationReport:
    """
    Simulate Unsloth's `train_on_responses_only(instruction_part, response_part)` plus optional
    `extra_instruction_parts` (e.g. Qwen4's `<|im_start|>tool\\n` turn header) and
    `inline_masked_spans` (required for Gemma 4's inline `<|tool_response>...<tool_response|>`)
    and verify that:
      1. System prompt / tool declarations before the first user/model delimiter are 100% masked.
      2. Every user prompt and every tool response block is 100% masked.
      3. Only model/assistant generations carry loss.
      4. Zero `<tool_response>`, `<|tool_response>`, or masked turn headers leak into any unmasked span.
    """
    errors: list[str] = []
    spans: list[MaskSpan] = []
    norm_inline: list[tuple[str, str]] = [
        (pair[0], pair[1]) for pair in (inline_masked_spans or []) if len(pair) == 2
    ]
    masked_headers: list[str] = [instruction_part]
    for part in extra_instruction_parts or []:
        if part and part not in masked_headers:
            masked_headers.append(part)

    if not rendered_text:
        return MaskVerificationReport(
            valid=False,
            total_chars=0,
            unmasked_chars=0,
            masked_chars=0,
            unmasked_ratio=0.0,
            assistant_spans=0,
            user_or_tool_spans=0,
            errors=["Empty rendered_text"],
        )

    events: list[tuple[int, str, int]] = []
    for needle in masked_headers:
        start = 0
        while True:
            idx = rendered_text.find(needle, start)
            if idx == -1:
                break
            events.append((idx, "user", len(needle)))
            start = idx + len(needle)

    start = 0
    while True:
        idx = rendered_text.find(response_part, start)
        if idx == -1:
            break
        events.append((idx, "assistant", len(response_part)))
        start = idx + len(response_part)

    events.sort(key=lambda item: item[0])

    if not events:
        return MaskVerificationReport(
            valid=False,
            total_chars=len(rendered_text),
            unmasked_chars=0,
            masked_chars=len(rendered_text),
            unmasked_ratio=0.0,
            assistant_spans=0,
            user_or_tool_spans=0,
            errors=[
                f"Neither instruction_part ({instruction_part!r}) nor response_part ({response_part!r}) found"
            ],
        )

    first_pos = events[0][0]
    if first_pos > 0:
        prefix = rendered_text[:first_pos]
        spans.append(
            MaskSpan(
                role="system_prefix",
                masked=True,
                char_start=0,
                char_end=first_pos,
                preview=prefix[:80].replace("\n", "\\n"),
            )
        )

    assistant_spans = 0
    user_or_tool_spans = 0
    unmasked_chars = 0
    masked_chars = first_pos

    for i, (pos, kind, needle_len) in enumerate(events):
        end = events[i + 1][0] if i + 1 < len(events) else len(rendered_text)
        if kind == "assistant":
            header_end = pos + needle_len
            masked_chars += needle_len
            body = rendered_text[header_end:end]
            sub_spans, sub_errs = _split_inline_masked_spans(body, header_end, norm_inline)
            errors.extend(sub_errs)

            for sp in sub_spans:
                spans.append(sp)
                chunk = rendered_text[sp.char_start : sp.char_end]
                if sp.masked:
                    masked_chars += len(chunk)
                    user_or_tool_spans += 1
                else:
                    unmasked_chars += len(chunk)
                    assistant_spans += 1
                    if "<tool_response>" in chunk or "<|tool_response>" in chunk or "<tool_output " in chunk:
                        errors.append(
                            f"CRITICAL: tool_response/tool_output leaked into unmasked assistant span [{sp.char_start}:{sp.char_end}]"
                        )
                    for hdr in masked_headers:
                        if hdr in chunk:
                            errors.append(
                                f"CRITICAL: {hdr!r} leaked into unmasked assistant span [{sp.char_start}:{sp.char_end}]"
                            )
        else:
            segment = rendered_text[pos:end]
            masked_chars += len(segment)
            user_or_tool_spans += 1
            spans.append(
                MaskSpan(
                    role="user_or_tool",
                    masked=True,
                    char_start=pos,
                    char_end=end,
                    preview=segment[:80].replace("\n", "\\n"),
                )
            )

    if assistant_spans == 0:
        errors.append("No unmasked assistant response spans found")
    if user_or_tool_spans == 0:
        errors.append("No masked user/tool instruction spans found")
    if unmasked_chars == 0:
        errors.append("Zero unmasked characters available for loss calculation")

    total_chars = len(rendered_text)
    ratio = unmasked_chars / total_chars if total_chars else 0.0
    return MaskVerificationReport(
        valid=(len(errors) == 0),
        total_chars=total_chars,
        unmasked_chars=unmasked_chars,
        masked_chars=masked_chars,
        unmasked_ratio=ratio,
        assistant_spans=assistant_spans,
        user_or_tool_spans=user_or_tool_spans,
        spans=spans,
        errors=errors,
    )
