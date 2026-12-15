"""Bounded resegmentation of a spoken introduction with word provenance intact."""

from __future__ import annotations

import re
from copy import copy
from typing import Callable, Sequence

from subforge.core.asr.asr_data import ASRData, ASRDataSeg, ASRWord
from subforge.core.split.length_policy import resolve_length_policy
from subforge.core.split.vehicle_names import introduction_seam, vehicle_apposition, vehicle_names
from subforge.core.utils.text_utils import count_words


def _presentation_stop(segments: Sequence[ASRDataSeg], start: int) -> int:
    """Bound the vehicle presentation without consuming the following story."""
    stop = start
    while stop + 1 < len(segments) and stop - start < 6:
        text = " ".join(c.text for c in segments[start:stop + 1])
        if re.search(r"[.!?]$", segments[stop].text):
            break
        names = vehicle_names(text)
        following = segments[stop + 1].text
        if names:
            name = names[0]
            combined = text + " " + following
            extends_name = any(n.start == name.start and n.end > len(text) for n in vehicle_names(combined))
            suffix = text[name.end:].strip()
            apposition = vehicle_apposition(text[:name.end], (suffix + " " + following).strip())
            if not extends_name and not apposition:
                break
        stop += 1
    return stop


def mixed_opening_presentation(text: str) -> bool:
    """Detect an intro/presentation seam hidden inside one source cue."""
    return any(
        introduction_seam(text[:match.start()], text[match.end():])
        for match in list(re.finditer(r"\s+", text))[:24]
    )


def prepare_opening_presentations(
    data: ASRData, *, soft_max_words: int = 18, hard_max_words: int | None = None,
    diagnostics: list[dict] | None = None,
) -> ASRData:
    """Finish source-only opening repair before context, preview IDs and locks."""
    from subforge.core.split.boundary import _is_hard_boundary, _join_words, _make_cue

    if any(c.translated_text for c in data.segments):
        return data
    if hard_max_words is None:
        hard_max_words = resolve_length_policy(max_word_count_english=soft_max_words).english_hard_limit
    planned = plan_presentations(
        data.segments, hard_max_words=hard_max_words, join_words=_join_words,
        make_cue=_make_cue, hard_boundary=_is_hard_boundary,
    )
    if diagnostics is not None:
        diagnostics.extend(
            {"index": i, "start_ms": cue.start_time, "reason": "unresolved opening presentation"}
            for i, cue in enumerate(planned, 1)
            if cue.start_time <= 60_000 and mixed_opening_presentation(cue.text)
        )
    if all(a is b for a, b in zip(data.segments, planned)) and len(data.segments) == len(planned):
        return data
    prepared = copy(data)
    prepared.segments = planned
    return prepared


def opening_presentation_indices(segments: Sequence[ASRDataSeg]) -> tuple[int, ...]:
    """Locate one short, already separated introduction for translation polish."""
    for i, (left, right) in enumerate(zip(segments, segments[1:])):
        if left.start_time > 60_000 or not introduction_seam(left.text, right.text):
            continue
        end = max(i + 1, _presentation_stop(segments, i))
        window = segments[i : end + 1]
        if (
            len({c.speaker_id for c in window}) > 1
            or len({c.language_code for c in window}) > 1
            or any(not 0 <= b.start_time - a.end_time <= 1800 for a, b in zip(window, window[1:]))
        ):
            continue
        return tuple(range(i + 1, end + 2))
    return ()


def plan_presentations(
    segments: Sequence[ASRDataSeg],
    *,
    hard_max_words: int,
    join_words: Callable[[Sequence[ASRWord]], str],
    make_cue: Callable[[Sequence[ASRWord], str], ASRDataSeg],
    hard_boundary: Callable[[ASRDataSeg, ASRDataSeg], bool],
) -> list[ASRDataSeg]:
    """Permit a changed cue count only for an evidenced opening presentation.

    The planner cannot consume translated text, estimated timing, speaker turns,
    language switches, or pauses. Other sentence repair remains unchanged.
    """
    result = list(segments)
    for start in range(len(result)):
        first = result[start]
        if first.start_time > 60_000 or not re.match(
            r"^(?:hey|hi|hello|welcome|good\s+(?:morning|afternoon|evening))\b", first.text, re.I
        ):
            continue
        stop = _presentation_stop(result, start)
        cues = result[start : stop + 1]
        if any(hard_boundary(a, b) for a, b in zip(cues, cues[1:])):
            continue
        words = [w for c in cues for w in c.words]
        if not words or len(words) > 70 or any(not c.words or c.translated_text for c in cues):
            continue
        speakers = {w.speaker_id or c.speaker_id for c in cues for w in c.words} | {
            c.speaker_id for c in cues if c.speaker_id
        }
        languages = {w.language_code for w in words if w.language_code} | {
            c.language_code for c in cues if c.language_code
        }
        if (
            len(speakers) > 1
            or len(languages) > 1
            or any(w.end_time <= w.start_time or w.timing_source == "estimated" for w in words)
        ):
            continue
        if any(
            a.end_time > b.start_time or b.start_time - a.end_time > 1800
            for a, b in zip(words, words[1:])
        ):
            continue
        text = join_words(words)
        # Only a one-to-one text/timing projection is eligible. Optimized text
        # with deletions or replacements is handled by mapped_boundary instead.
        if re.findall(r"\w+", text.casefold()) != re.findall(
            r"\w+", " ".join(c.text for c in cues).casefold()
        ):
            continue
        seams = [
            p
            for p in range(1, len(words))
            if introduction_seam(join_words(words[:p]), join_words(words[p:]))
        ]
        if not seams:
            continue
        intro = seams[0]
        names = [n for n in vehicle_names(text) if n.start >= len(join_words(words[:intro]))]
        if not names:
            continue
        name = names[0]
        entity_end = next(
            (p for p in range(intro + 1, len(words) + 1) if len(join_words(words[:p])) == name.end),
            None,
        )
        if entity_end is None:
            continue
        cuts = [intro]
        if entity_end < len(words) and vehicle_apposition(
            join_words(words[:entity_end]), join_words(words[entity_end:])
        ):
            cuts.append(entity_end)
            # Coordinated descriptions can be separate cues; their shared
            # subject is the complete vehicle named in the preceding block.
            for p in range(entity_end + 2, len(words)):
                if (
                    words[p - 1].text.rstrip(",").casefold() == "generation"
                    and words[p].text.casefold() == "and"
                ):
                    cuts.append(p)
                    break
        parts = []
        previous = 0
        for cut in [*cuts, len(words)]:
            part = words[previous:cut]
            parts.append(part)
            previous = cut
        if any(
            not p
            or count_words(join_words(p)) > hard_max_words
            or not 600 <= p[-1].end_time - p[0].start_time <= 8000
            for p in parts
        ):
            continue
        original = [len(c.words) for c in cues]
        if original != [len(p) for p in parts]:
            result[start : stop + 1] = [make_cue(p, first.speaker_id) for p in parts]
            return result
    return result
