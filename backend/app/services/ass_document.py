"""Edit ASS dialogue fields without flattening the script into an export template."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from subforge.core.utils.subtitle_parsing import parse_subtitle_text

_TAGS = re.compile(r"\{[^}]*\}")
_DIALOGUE = re.compile(r"^(\s*Dialogue\s*:\s*)(.*)$", re.I)
_DEFAULT_FIELDS = "Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text"


@dataclass
class Event:
    index: int
    prefix: str
    fields: dict[str, str]

    def row(self, number: int) -> dict:
        visible = _TAGS.sub("", self.fields["text"]).replace("\\N", "\n").replace("\\n", "\n")
        text, translated, speaker = parse_subtitle_text(visible)
        return dict(id=number, start=self.fields["start"].strip(), end=self.fields["end"].strip(),
                    text=text, translated=translated, speaker=speaker)


def events(lines: list[str]) -> list[Event]:
    result = []
    active = False
    names = []
    for i, raw in enumerate(lines):
        line = raw.strip()
        if line.startswith("["):
            active = line.lower() == "[events]"
            names = _DEFAULT_FIELDS.lower().split(",")
        if not active:
            continue
        if line.lower().startswith("format:"):
            names = [part.strip().lower() for part in line.split(":", 1)[1].split(",")]
        match = _DIALOGUE.match(raw.rstrip("\r\n"))
        if not match:
            continue
        values = match[2].split(",", len(names) - 1)
        if (not {"start", "end", "text"} <= set(names) or names[-1] != "text"
                or len(set(names)) != len(names) or len(values) != len(names)):
            raise ValueError(f"ASS 第 {i+1} 行的事件格式无法无损编辑，请检查 Format 字段。")
        result.append(Event(i, match[1], dict(zip(names, values))))
    return result


def _replace_text(raw: str, visible: str, number: int) -> str:
    # Keep edge overrides verbatim. Moving karaoke/drawing commands across
    # characters during a rewrite would silently change their meaning.
    leading = re.match(r"^(?:\{[^}]*\})*", raw)
    start = leading.end() if leading else 0
    trailing = re.search(r"(?:\{[^}]*\})+$", raw[start:])
    end = start + trailing.start() if trailing else len(raw)
    if _TAGS.search(raw[start:end]) or re.search(r"\\(?:k[fo]?|p)[1-9]", raw, re.I):
        raise ValueError(f"第 {number} 条包含行内特效，无法安全重排。请保留原稿并导出副本。")
    return raw[:start] + visible.replace("\n", "\\N") + raw[end:]


def patch_ass(source: Path, rows: list[dict], display, milliseconds, ass_time) -> bytes:
    raw = source.read_bytes()
    encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    try:
        script = raw.decode(encoding)
    except UnicodeDecodeError:
        encoding, script = "gbk", raw.decode("gbk")
    lines = script.splitlines(keepends=True)
    original = events(lines)
    if not original or len(original) != len(rows):
        raise ValueError("ASS 事件数量已变更，无法保留各条图层与样式。请导出副本。")
    for n, (event, row) in enumerate(zip(original, rows), 1):
        before = event.row(n)
        if row.get("id", n) != n:
            raise ValueError("ASS 事件顺序已变更，请导出副本。")
        for key in ("start", "end"):
            if milliseconds(before[key]) != milliseconds(row[key]):
                event.fields[key] = ass_time(row[key])
        old_text = _TAGS.sub("", event.fields["text"]).replace("\\N", "\n").replace("\\n", "\n")
        rendered = display(row)
        if parse_subtitle_text(old_text) != parse_subtitle_text(rendered):
            event.fields["text"] = _replace_text(event.fields["text"], rendered, n)
        line = lines[event.index]
        ending = line[len(line.rstrip("\r\n")):]
        lines[event.index] = event.prefix + ",".join(event.fields.values()) + ending
    return "".join(lines).encode(encoding)
