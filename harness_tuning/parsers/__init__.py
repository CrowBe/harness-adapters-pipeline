"""Pluggable registry of harness trace parsers."""

from __future__ import annotations

from harness_tuning.parsers.base import HarnessTraceParser
from harness_tuning.parsers.generic_openai import GenericOpenAITraceParser
from harness_tuning.parsers.pi import PiTraceParser
from harness_tuning.parsers.pi_codemode import PiCodemodeTraceParser

_REGISTRY: dict[str, type[HarnessTraceParser]] = {
    "pi": PiTraceParser,
    "pi_codemode": PiCodemodeTraceParser,
    "generic_openai": GenericOpenAITraceParser,
}


def register_parser(name: str, parser_cls: type[HarnessTraceParser]) -> None:
    _REGISTRY[name] = parser_cls


def get_parser(name: str) -> HarnessTraceParser:
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown harness parser '{name}'. Registered parsers: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[name]()


def list_parsers() -> list[str]:
    return sorted(_REGISTRY.keys())
