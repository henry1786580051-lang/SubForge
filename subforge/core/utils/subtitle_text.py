"""Pure text finalizers shared by subtitle import and export workflows."""

from __future__ import annotations

import re

_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CHINESE_PAUSES = "，。、；：！？…⋯—～｡､．﹐﹔﹕﹗﹖"
_CLOSING_MARKS = "”’」』）》】〕〉］｝)]}\"'"
# Read URLs as a unit so separators in the scheme and query stay intact.
_TOKEN = re.compile(r"(?:https?://|www\.)[!-~]*[a-z0-9/#=_~%-]|.", re.IGNORECASE)


def _format_line(line: str) -> str:
    marks = _CHINESE_PAUSES + (",.;:!?" if _HAN.search(line) else "")
    output: list[str] = []
    pending_gap = False
    for match in _TOKEN.finditer(line):
        token = match[0]
        i = match.start()
        if len(token) == 1 and token in marks:
            # Preserve decimal points, thousands separators, names, times and ratios.
            left = line[i - 1] if i else ""
            right = line[i + 1:i + 2]
            identifier = (
                token in ",." and left.isascii() and left.isalnum()
                and right.isascii() and right.isalnum()
            )
            numeric = token in ":：．～—" and left.isdigit() and right.isdigit()
            if not (identifier or numeric):
                while output and output[-1].isspace():
                    output.pop()
                pending_gap = True
                continue
        if pending_gap:
            if token.isspace():
                continue
            # Close a quote or title before deciding whether more speech follows.
            if token not in _CLOSING_MARKS:
                if output:
                    output.append("  ")
                pending_gap = False
        output.append(token)
    return "".join(output).strip()


def finalize_chinese_translation_punctuation(text: str) -> str:
    """Use two ASCII spaces for pauses within each line and none at its end."""
    return re.sub(r"[^\r\n]+", lambda match: _format_line(match[0]), str(text or "")).strip()
