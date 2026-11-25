"""Response-only loss masking verification mirroring Unsloth's train_on_responses_only."""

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


def verify_response_only_masking(
    rendered_text: str,
    instruction_part: str = "<|im_start|>user\n",
    response_part: str = "<|im_start|>assistant\n",
) -> MaskVerificationReport:
    """
    Simulate Unsloth's `train_on_responses_only(instruction_part, response_part)` at the
    turn-delimiter level and verify that:
      1. System prompt (before the first user/assistant delimiter) is 100% masked.
      2. Every user prompt and every `<tool_response>` block (wrapped in `<|im_start|>user`) is 100% masked.
      3. Every assistant response (after `response_part` up to the next `instruction_part` or EOF) is unmasked.
      4. Zero `<tool_response>` content leaks into unmasked loss spans.
    """
    errors: list[str] = []
    spans: list[MaskSpan] = []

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

    # Find all delimiter positions in order
    events: list[tuple[int, str, int]] = []  # (pos, kind, len)
    for kind, needle in (("user", instruction_part), ("assistant", response_part)):
        start = 0
        while True:
            idx = rendered_text.find(needle, start)
            if idx == -1:
                break
            events.append((idx, kind, len(needle)))
            start = idx + len(needle)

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

    # Prefix before first delimiter (typically <|im_start|>system\n...<|im_end|>\n) is always masked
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
            # Delimiter itself (`<|im_start|>assistant\n`) is masked; body after delimiter is unmasked
            header_end = pos + needle_len
            masked_chars += needle_len
            body = rendered_text[header_end:end]
            unmasked_chars += len(body)
            assistant_spans += 1
            spans.append(
                MaskSpan(
                    role="assistant_body",
                    masked=False,
                    char_start=header_end,
                    char_end=end,
                    preview=body[:80].replace("\n", "\\n"),
                )
            )
            if "<tool_response>" in body:
                errors.append(
                    f"CRITICAL: <tool_response> leaked into unmasked assistant span [{header_end}:{end}]"
                )
            if "<|im_start|>user" in body:
                errors.append(
                    f"CRITICAL: <|im_start|>user leaked into unmasked assistant span [{header_end}:{end}]"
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
