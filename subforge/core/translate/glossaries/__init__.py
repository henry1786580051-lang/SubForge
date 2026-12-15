"""Select a document termbase and offer only terms in the current source window."""

import re
from collections.abc import Iterable, Iterator
from typing import Literal

from . import automotive, photography
from .terms import Term

GlossaryDomain = Literal["auto", "photography", "automotive", "off"]


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[-‐‑–—]", " ", text.casefold()).split())


def _phrases(values: Iterable[str]) -> re.Pattern[str]:
    # Longest first so “high ISO noise reduction” owns its whole occurrence.
    choices = sorted({_normalize(value) for value in values}, key=lambda s: (-len(s), s))
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, choices)) + r")(?!\w)")


class DomainGlossary:
    def __init__(
        self,
        name: str,
        anchors: tuple[str, ...],
        entries: tuple[Term, ...],
        *confirmed_names: Term,
    ):
        self.name = name
        self.anchors = _phrases(anchors)
        self.entries = entries + confirmed_names
        self.lookup = {
            _normalize(spelling): (term, spelling)
            for term in entries
            for spelling in (term.source, *term.aliases)
        }
        self.alias_names = {
            alias.casefold(): term for term in confirmed_names for alias in term.aliases
        }
        self.alias_pattern = None
        if self.alias_names:
            alternatives = "|".join(map(re.escape, sorted(self.alias_names, key=len, reverse=True)))
            self.alias_pattern = re.compile(rf"(?<![\w-])(?:{alternatives})(?![\w-])", re.I)
        for term in confirmed_names:
            self.lookup[_normalize(term.source)] = (term, term.source)
        self.pattern = _phrases(self.lookup)
        self.guards = {term: _phrases(term.nearby) for term in entries if term.nearby}

    def confirmed_matches(self, source: str) -> Iterator[tuple[re.Match[str], Term]]:
        if self.alias_pattern:
            for match in self.alias_pattern.finditer(source):
                if self.name == "photography" and re.search(
                    r"\b(?:Nikon|Canon|Sony|Panasonic|Olympus|Leica)\s+(?:model\s+)?$",
                    source[:match.start()], re.I,
                ):
                    continue
                yield match, self.alias_names[match[0].casefold()]

    def model_correction(self, source: str) -> tuple[str, str, str] | None:
        """Return the first heard/canonical pair plus input corrected for all occurrences."""
        matches = list(self.confirmed_matches(source))
        if not matches:
            return None
        corrected = source
        for match, term in reversed(matches):
            corrected = corrected[:match.start()] + term.target + corrected[match.end():]
        first, term = matches[0]
        return first[0], term.target, corrected

    def guidance(self, sources: Iterable[str]) -> str:
        sources = tuple(sources)
        lines = {}
        for source in sources:
            for match, term in self.confirmed_matches(source):
                lines[match[0]] = f"{match[0]} → {term.target}（{term.usage}）"
        text = _normalize(" ".join(sources))
        for match in self.pattern.finditer(text):
            term, spelling = self.lookup[match[0]]
            if guard := self.guards.get(term):
                # Stay close to the occurrence and inside the same spoken sentence.
                before = re.split(r"[,.:!?;]", text[max(0, match.start() - 64) : match.start()])[-1]
                after = re.split(r"[,.:!?;]", text[match.end() : match.end() + 64])[0]
                if not (guard.search(before) or guard.search(after)):
                    continue
            label = term.source
            if spelling != term.source:
                label += f" ({spelling})"
            lines[label] = f"{label} → {term.target}" + (f"（{term.usage}）" if term.usage else "")
        if not lines:
            return ""
        return (
            f"\n\n{self.name} glossary (English to Simplified Chinese). Use these subtitle "
            "preferences for the indicated sense only. Explicit user terminology or a verified "
            "model-specific menu label takes precedence. Preserve source names, numbers and cue ownership. Equivalent "
            "natural wording is acceptable in prose.\n" + "\n".join(lines.values())
        )


_GLOSSARIES = {
    "photography": DomainGlossary("photography", photography.ANCHORS, photography.TERMS),
    "automotive": DomainGlossary("automotive", automotive.ANCHORS, automotive.TERMS),
}


_TOYOTA_CONTEXT = _phrases(("Toyota",))
_TOYOTA_GLOSSARY = DomainGlossary(
    "automotive", automotive.ANCHORS, automotive.TERMS + automotive.TOYOTA_SAFETY_NAMES,
)
_GR_COROLLA_CONTEXT = _phrases(("GR Corolla", "GRMN Corolla"))
_GR_COROLLA_GLOSSARY = DomainGlossary(
    "automotive",
    automotive.ANCHORS,
    automotive.TERMS + automotive.TOYOTA_SAFETY_NAMES + automotive.GR_COROLLA_NAMES,
    automotive.GRMN_MODEL,
    automotive.GR_FOUR,
)


_FUJIFILM_GLOSSARY = DomainGlossary(
    "photography",
    photography.ANCHORS,
    photography.TERMS,
    photography.FUJIFILM_MODEL,
)
_FUJIFILM_CAMERAS = _phrases(photography.FUJIFILM_CAMERA_ANCHORS)
_BRANDED_MODEL = _phrases(
    f"{brand} {alias}"
    for brand in ("Fuji", "Fujifilm")
    for alias in photography.FUJIFILM_MODEL.aliases
)


def _automotive_glossary(text: str) -> DomainGlossary:
    if _GR_COROLLA_CONTEXT.search(text):
        return _GR_COROLLA_GLOSSARY
    return _TOYOTA_GLOSSARY if _TOYOTA_CONTEXT.search(text) else _GLOSSARIES["automotive"]


def select_glossary(
    sources: Iterable[str],
    target_language: str,
    domain: GlossaryDomain = "auto",
) -> DomainGlossary | None:
    if domain == "off" or target_language != "简体中文":
        return None
    text = _normalize(" ".join(sources))
    if domain == "automotive":
        return _automotive_glossary(text)
    camera_context = bool(
        _FUJIFILM_CAMERAS.search(text)
        or _BRANDED_MODEL.search(text)
        or (
            re.search(r"\bfujifilm\b", text)
            and re.search(r"\b(?:cameras?|photography|autofocus|shutter|lenses|viewfinder)\b", text)
        )
    )
    if domain == "auto":
        # Distinct domain markers outweigh repetition of one incidental reference.
        scores = {name: len(set(book.anchors.findall(text))) for name, book in _GLOSSARIES.items()}
        if camera_context:
            scores["photography"] = max(1, scores["photography"])
        best = max(scores.values())
        winners = [name for name, score in scores.items() if score == best]
        if not best or len(winners) != 1:
            return None
        if winners[0] == "automotive":
            return _automotive_glossary(text)
    return _FUJIFILM_GLOSSARY if camera_context else _GLOSSARIES["photography"]
