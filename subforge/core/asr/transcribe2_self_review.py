"""Recheck brief speech using only the already loaded Transcribe 2 network."""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass

from .transcribe2_review import RATE, _fit_to_gap, _gaps, _key, _numeric_fragment


@dataclass(frozen=True)
class _View:
    before: float
    after: float
    pad: float
    highpass: int = 0
    gain: int = 1
    stretch: int = 10  # tenths of the original duration

    def bounds(self, a, b, size):
        return max(0, round((a - self.before) * RATE)), min(size, round((b + self.after) * RATE))


# A normal turn, speech obscured by a loud preceding word, and a fast
# interruption beginning under that word. Decode only the first view of each
# group unconditionally. A plausible phrase earns two more checks.
_VIEWS = (
    (
        _View(0.18, 0.05, 0.24),
        _View(0.15, 0.15, 0.12, stretch=12),
        _View(0.16, 0.05, 0.36, highpass=210, gain=2),
    ),
    (
        _View(0, 0.10, 0.36, highpass=210, gain=2),
        _View(0, 0, 0.36, highpass=210, gain=2),
        _View(0, 0.04, 0.36, highpass=250, gain=3),
    ),
    (
        _View(0.48, 0.14, 0.24, highpass=160, stretch=12),
        _View(0.45, 0.10, 0.18, stretch=12),
        _View(0.50, 0.10, 0.18, highpass=160, stretch=12),
    ),
)


def _decode(network, samples, a, b, view, language, *, scored=False):
    import numpy as np
    from scipy.signal import butter, resample_poly, sosfilt

    start, stop = view.bounds(a, b, len(samples))
    clip = samples[start:stop]
    if view.highpass:
        filt = butter(3, view.highpass, btype="highpass", fs=RATE, output="sos")
        clip = np.asarray(sosfilt(filt, clip), dtype="float32")
    if view.gain != 1:
        lo, hi = round(a * RATE) - start, round(b * RATE) - start
        ramp = round(0.2 * RATE)
        gain = np.interp(
            np.arange(len(clip)), [lo - ramp, lo, hi, hi + ramp], [1, view.gain, view.gain, 1]
        )
        clip = np.clip(clip * gain.astype("float32"), -1, 1)
    if view.stretch != 10:
        clip = resample_poly(clip, view.stretch, 10)
    pad = round(view.pad * RATE)
    audio = np.pad(clip, (pad, pad))
    options = dict(
        sample_rate=RATE,
        language=language,
        transcript_mode="verbatim",
        word_timestamps=True,
        max_tokens=64,
    )
    if scored:
        from .transcribe2_confidence import generate_scored

        result, scores = generate_scored(network, audio, **options)
    else:
        result = network.generate(audio, **options)
    if result.unaligned_words or result.alignment_error:
        return []

    def original_time(t):
        # Alignment can assign silence padding to the first or last word.
        # Only the source samples can support timing evidence.
        time = start / RATE + (float(t) - pad / RATE) * 10 / view.stretch
        return min(max(time, start / RATE), stop / RATE) if math.isfinite(time) else time

    words = [
        dict(word=w["word"].strip(), start=original_time(w["start"]), end=original_time(w["end"]))
        for segment in result.segments
        for w in segment.get("words", [])
    ]
    if scored:
        if len(scores) != len(words) or None in scores:
            return []
        for w, score in zip(words, scores):
            w["confidence"] = score
    return words


def _proposal_key(units, words, i):
    """Reject truncated speech, echoes, and speech located mainly outside the gap."""
    a, b = words[i]["end"], words[i + 1]["start"]
    if not 3 <= len(units) <= min(14, round((b - a) * 9)):
        return ()
    if any(
        not math.isfinite(w["start"])
        or not math.isfinite(w["end"])
        or w["end"] <= w["start"]
        or not re.fullmatch(r"[A-Za-z]+(?:['’-][A-Za-z]+)*[.,!?]?", w["word"])
        for w in units
    ):
        return ()
    if any(w["word"].endswith((".", "!", "?")) for w in units[:-1]):
        return ()
    if any(left["end"] > right["start"] + 0.02 for left, right in zip(units, units[1:])):
        return ()
    start, end = units[0]["start"], units[-1]["end"]
    inside = min(end, b) - max(start, a)
    if start < a - 0.55 or end > b + 0.18 or inside < max(0.30, (end - start) / 2):
        return ()
    keys = tuple(_key(w["word"]) for w in units)
    left = [_key(w["word"]) for w in words[max(0, i - 5) : i + 1]]
    right = [_key(w["word"]) for w in words[i + 1 : i + 7]]
    if len(set(keys)) < 3 or keys[0] == left[-1] or keys[-1] == right[0]:
        return ()
    pairs = list(zip(keys, keys[1:]))
    context = set(zip(left, left[1:])) | set(zip(right, right[1:])) | {(left[-1], right[0])}
    if len(set(pairs)) < len(pairs) or context.intersection(pairs):
        return ()
    return keys


def _consensus(votes, a, b):
    # Filters on a single crop can repeat the same truncation. Only alternatives
    # heard across different boundaries can confirm or veto a phrase.
    repeated = [group for group in votes.values() if len(group) >= 2]
    if len(repeated) != 1 or len(repeated[0]) < 3:
        return []
    group = repeated[0]
    merged = []
    for column in zip(*group.values()):
        item = {"word": column[0]["word"]}
        for edge in ("start", "end"):
            times = [w[edge] for w in column]
            if max(times) - min(times) > 0.18:
                return []
            item[edge] = statistics.median(times)
        merged.append(item)
    return _fit_to_gap(merged, a, b)


_EN_CONTEXT = frozenset(
    "the this that those these it its you your we were they is are was of to for with "
    "in on from not have has and but so just like what how yeah yes".split()
)


def _english_context(words, i):
    # Auto mode has no per-word language label. Require local evidence for an
    # English review, and keep the original auto prompt for every probe.
    nearby = {_key(w["word"]) for w in words[max(0, i - 12) : i + 14]}
    return len(nearby & _EN_CONTEXT) >= 2


def review_native_gaps(samples, words, network, language):
    """Only insert corroborated utterances between original word positions."""
    candidates = [
        i
        for i in _gaps(samples, words)
        if not words[i].get("estimated")
        and not words[i + 1].get("estimated")
        and (language == "en" or language == "auto" and _english_context(words, i))
    ]
    inserts = {}
    probes = 0
    for pos, i in enumerate(candidates):
        a, b = words[i]["end"], words[i + 1]["start"]
        print(
            f"SUBFORGE_T2_PROGRESS {79 + int(pos * 18 / len(candidates))} "
            f"Transcribe 2 正在复核原声 {pos + 1}/{len(candidates)}",
            flush=True,
        )
        votes = defaultdict(dict)
        for group in _VIEWS:
            for index, view in enumerate(group):
                units = _decode(network, samples, a, b, view, language)
                probes += 1
                key = _proposal_key(units, words, i)
                if key:
                    votes[key][view.bounds(a, b, len(samples))] = units
                elif index == 0:
                    break
        confirmed = _consensus(votes, a, b)
        if confirmed and not _numeric_fragment(
            [w["word"] for w in confirmed], words[i], words[i + 1]
        ):
            inserts[i] = confirmed
    return [x for i, w in enumerate(words) for x in [w, *inserts.get(i, [])]], dict(
        engine="transcribe2",
        windows=len(candidates),
        probes=probes,
        recovered=[
            (words[i]["end"], words[i + 1]["start"], len(seq)) for i, seq in inserts.items()
        ],
    )
