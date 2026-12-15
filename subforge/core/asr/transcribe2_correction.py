"""Recheck short, low-confidence turns already occupying native word times."""

from __future__ import annotations

import math
import statistics
from typing import TypedDict

from .transcribe2_review import MAX_REVIEWS, _gaps, _key
from .transcribe2_self_review import _consensus, _decode, _english_context, _proposal_key, _View

# The first two probes use unmodified samples. Require additional agreement
# after reducing low-frequency noise and after a small change of speech rate.
_CHECKS = (
    _View(0.10, 0.15, 0.12),
    _View(0.05, 0.15, 0.12),
    _View(0.12, 0.10, 0.18, highpass=210, gain=2),
    _View(0.10, 0.05, 0.24, stretch=11),
)
# At a touching boundary the long lead-in can be dominated by the previous
# speaker. Choose one family up front, never retry conflicting votes with
# different offsets until a preferred reading wins.
_TIGHT_CHECKS = (
    _View(0.02, 0.15, 0.12),
    _View(0.03, 0.15, 0.12),
    _View(0.05, 0.05, 0.24, highpass=210, gain=2),
    _View(0.04, 0.05, 0.24, stretch=11),
)
_PROTECTED = frozenset(
    "no not never none neither nor nothing nobody without cannot "
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
    "sixty seventy eighty ninety hundred thousand million billion point half quarter "
    "percent first second third".split()
)


class _CorrectionStats(TypedDict):
    scored: int
    windows: int
    probes: int
    replaced: list[dict]


def _protected(units):
    for i, unit in enumerate(units):
        text = unit["word"].rstrip(".,!?")
        if _key(text) in _PROTECTED or text.lower().endswith(("n't", "n’t")):
            return True
        # Digits and mixed-case identifiers, acronyms and likely proper names.
        if any(c.isdigit() for c in text):
            return True
        if text != "I" and any(c.isupper() for c in (text if i else text[1:])):
            return True
    return False


def _candidates(words, scores, language):
    if language not in {"auto", "en"} or len(scores) != len(words):
        return []
    candidates = []
    boundaries = [i + 1 for i, w in enumerate(words) if w["word"].endswith((".", "?", "!"))]
    for start, stop in zip(boundaries, boundaries[1:]):
        if stop >= len(words) or not 3 <= stop - start <= 12:
            continue
        left, right = words[start - 1], words[stop]
        a, b = words[start]["start"], words[stop - 1]["end"]
        if not (
            0.65 <= b - a <= 2.5 and 0 <= a - left["end"] < 0.65 and 0 <= right["start"] - b < 0.65
        ):
            continue
        if any(w.get("estimated") for w in words[start - 1 : stop + 1]):
            continue
        if any(words[i]["start"] - words[i - 1]["end"] >= 0.65 for i in range(start + 1, stop)):
            continue  # Leave genuine holes to the existing gap reviewer.
        if language == "auto" and not _english_context(words, start):
            continue
        local = scores[start - 1 : stop + 1]
        if any(p is None or not math.isfinite(p) or not 0 <= p <= 1 for p in local):
            continue
        # Require a reliable anchor on at least one side. An ambiguous onset
        # on the other side is acceptable unless it too is very uncertain.
        anchors = local[0], local[-1]
        if min(anchors) < 0.40 or max(anchors) < 0.80 or _protected(words[start:stop]):
            continue
        low, second = sorted(local[1:-1])[:2]
        # A very uncertain choice, or uncertainty at multiple lexical positions.
        if low < 0.40 or (low < 0.70 and second < 0.80):
            candidates.append((low, start, stop))
    return sorted(candidates)[:MAX_REVIEWS]


def _recheck(samples, network, language, words, scores, start, stop, stats):
    original = words[start:stop]
    a, b = original[0]["start"], original[-1]["end"]
    # Evaluate the occupied interval with the same speech, timing and echo
    # guards as an insertion. Neighbouring words are never moved or rewritten.
    left = words[max(0, start - 6) : start]
    right = words[stop : stop + 6]
    left[-1] = dict(left[-1], end=a)
    right[0] = dict(right[0], start=b)
    context, index = left + right, len(left) - 1
    source = _proposal_key(original, context, index)
    if not source or not _gaps(samples, [left[-1], right[0]]):
        return []

    uncertain = {key for key, p in zip(source, scores[start:stop]) if p < 0.70}
    votes = {}
    proposal = ()
    strong = 0
    baseline = statistics.mean(scores[start:stop])
    views = _TIGHT_CHECKS if a - words[start - 1]["end"] < 0.04 else _CHECKS
    for view in views:
        bounds = view.bounds(a, b, len(samples))
        if bounds in votes:
            return []
        units = _decode(network, samples, a, b, view, language, scored=True)
        stats["probes"] += 1
        key = _proposal_key(units, context, index)
        # A weak word cannot justify changing only the surrounding confident
        # words, or dropping a substantial part of a turn.
        if not key or abs(len(key) - len(source)) > 1 or not uncertain.difference(key):
            return []
        if _protected(units):
            return []
        if units[-1]["word"][-1] != original[-1]["word"][-1]:
            return []
        if abs(units[0]["start"] - a) > 0.18 or abs(units[-1]["end"] - b) > 0.18:
            return []
        if votes and key != proposal:
            return []
        proposal = key
        votes[bounds] = units
        probabilities = [w["confidence"] for w in units]
        if min(probabilities) >= 0.70 and statistics.mean(probabilities) >= baseline + 0.05:
            strong += 1
        if len(votes) == 2 and not strong:
            return []  # At least one unmodified crop must carry strong evidence.
    if strong < 3:
        return []
    return _consensus({proposal: votes}, a, b)


def review_low_confidence(samples, words, scores, network, language):
    """A correction needs unanimous evidence. Never feed a prior edit into a probe."""
    candidates = _candidates(words, scores, language)
    stats = _CorrectionStats(
        scored=sum(p is not None for p in scores), windows=len(candidates), probes=0, replaced=[]
    )
    replacements = []
    for pos, (low, start, stop) in enumerate(candidates, 1):
        print(
            f"SUBFORGE_T2_PROGRESS 78 Transcribe 2 正在复核低置信度短句 {pos}/{len(candidates)}",
            flush=True,
        )
        updated = _recheck(samples, network, language, words, scores, start, stop, stats)
        if updated:
            replacements.append((start, stop, updated))
            stats["replaced"].append(
                dict(
                    start=words[start]["start"],
                    end=words[stop - 1]["end"],
                    low=round(low, 4),
                    votes=len(_CHECKS),
                    words=len(updated),
                )
            )
    output = list(words)
    for start, stop, updated in sorted(replacements, reverse=True):
        output[start:stop] = updated
    return output, stats
