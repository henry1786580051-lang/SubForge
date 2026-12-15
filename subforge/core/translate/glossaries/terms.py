"""Shared format for the maintained English to Simplified Chinese termbases."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Term:
    source: str
    target: str
    aliases: tuple[str, ...] = ()
    usage: str = ""
    # A guarded sense requires one of these phrases close to the occurrence.
    nearby: tuple[str, ...] = ()
