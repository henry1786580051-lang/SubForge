"""Bounded second opinions for short speech hidden between native ASR words."""

from __future__ import annotations

import re
import statistics

RATE = 16000
MAX_REVIEWS = 32


def _key(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def trim_silent_tails(samples, words):
    """Trim only unusually long native words ending in sustained non-speech."""
    from . import silero_vad, ten_vad

    repaired = []
    for word in words:
        start, end = word["start"], word["end"]
        if word.get("estimated") or end - start < 2.5:
            continue
        if not ten_vad.is_available() or not silero_vad.is_available():
            break
        offset = max(0, start - 2)
        clip = samples[round(offset * RATE) : round((end + 2) * RATE)]
        edges = []
        for detector in (ten_vad, silero_vad):
            intervals = detector.run_vad_inference(
                clip,
                sample_rate=RATE,
                threshold=0.5,
                min_speech_ms=120,
                min_silence_ms=180,
                speech_pad_ms=0,
            )
            nearby = [
                (offset + x / 1000, offset + y / 1000)
                for x, y in intervals
                if offset + y / 1000 > start and offset + x / 1000 < end - 0.18
            ]
            # Do not shorten a sustained word or a span containing a second voice.
            if len(nearby) != 1 or nearby[0][0] > start + 0.15:
                break
            edges.append(nearby[0][1])
        if len(edges) != 2 or abs(edges[0] - edges[1]) > 0.12:
            continue
        stop = round(max(edges), 3)
        if start + 0.15 <= stop <= min(start + 1.6, end - 0.8):
            word.update(end=stop, estimated=True)
            repaired.append((start, end, stop))
    return repaired


def _gaps(samples, words):
    """Test only compact gaps. Long gaps are handled by final_coverage."""
    import numpy as np

    from . import silero_vad, ten_vad

    detect = ten_vad.run_vad_inference if ten_vad.is_available() else silero_vad.run_vad_inference
    candidates = []
    for i, (left, right) in enumerate(zip(words, words[1:])):
        a, b = left["end"], right["start"]
        if not 0.65 <= b - a <= 2.5 or not _key(left["word"]) or not _key(right["word"]):
            continue
        # Subtract a small baseline on either side so edge leakage alone can't
        # trigger a probe. Use the speech band to rank over steady road rumble.
        mid = samples[round((a + 0.07) * RATE) : round((b - 0.07) * RATE)]
        if len(mid) < RATE * 0.45:
            continue
        band = np.diff(mid)
        loudness = float(np.sqrt(np.mean(band**2)))
        if loudness < 0.00015:
            continue
        start = max(0, a - 0.8)
        clip = samples[round(start * RATE) : round((b + 0.4) * RATE)]
        speech = detect(
            clip,
            sample_rate=RATE,
            threshold=0.35,
            min_speech_ms=100,
            min_silence_ms=130,
            speech_pad_ms=0,
        )
        covered = sum(
            max(0, min(b - 0.07, start + y / 1000) - max(a + 0.07, start + x / 1000))
            for x, y in speech
        )
        ratio = covered / (b - a - 0.14)
        if covered >= 0.42 and ratio >= 0.62:
            candidates.append((ratio * loudness, i))
    return [i for _, i in sorted(candidates, reverse=True)[:MAX_REVIEWS]]


_DIGITS = {
    word: str(i)
    for i, word in enumerate("zero one two three four five six seven eight nine".split())
}


def _numeric_fragment(keys, left, right):
    """A short crop can decode the beginning of an already aligned number.

    Repeating the crop cannot disambiguate a bare number from the first
    syllables of a longer one. Only veto insertions, never native repetitions.
    """
    from .compound_numbers import number_to_english

    pieces = [part for key in keys for part in key.lower().strip(".,!?").split("-")]
    pieces = [part for part in pieces if part != "and"]
    if len(pieces) < 2:
        return False
    for anchor, before in ((right, True), (left, False)):
        raw = anchor.get("decimal") or anchor["word"].strip(".,!?$%£€")
        if not re.fullmatch(r"\d[\d,.]{0,17}", raw):
            continue
        for allow_year in (True, False):
            spoken = number_to_english(raw, allow_year=allow_year)
            if not spoken:
                continue
            parts = spoken.split()
            # The final syllable at the cut may be incomplete (four / forty).
            # Require two whole words in order at the shared boundary.
            for size in range(2, min(len(parts), len(pieces)) + 1):
                if not before and pieces[:size] == parts[-size:]:
                    return True
                if before:
                    prefix = pieces[-size:]
                    if prefix == parts[:size]:
                        return True
                    if (
                        size >= 3
                        and prefix[:-1] == parts[: size - 1]
                        and prefix[-1] in _DIGITS
                        and parts[size - 1] == number_to_english(_DIGITS[prefix[-1]] + "0")
                    ):
                        return True
    return False


def _right_anchor(words, index):
    """Compare a spoken fraction as a decimal without rewriting the native words."""
    anchor = words[index]
    if _key(anchor["word"]) != "point":
        return anchor
    digits = []
    end = anchor["end"]
    for token in words[index + 1 : index + 6]:
        key = _key(token["word"])
        if token["start"] - end > 0.35 or key not in _DIGITS:
            break
        digits.append(_DIGITS[key])
        end = token["end"]
    if digits:
        return {**anchor, "decimal": "0." + "".join(digits)}
    return anchor


def _anchor_key(raw):
    raw = raw.lower().strip(" !?;:")
    decimal = re.fullmatch(r"(\d*)[.](\d+)[.,]?", raw)
    if decimal:
        return (decimal[1] or "0") + "." + decimal[2]
    return _key(raw)


def _proposal(decoded, offset, left, right):
    """Require anchored words on both sides. Never overwrite native evidence."""
    a, b = left["end"], right["start"]
    units = []
    for segment in decoded["segments"]:
        for item in segment.get("words", []):
            raw = item["word"]
            start, end = float(item["start"]) + offset, float(item["end"]) + offset
            if not raw.strip() or end < a - 2 or start > b + 2:
                continue
            if units and not raw[0].isspace() and re.match(r"^[.,]\d", raw):
                units[-1]["word"] += raw
                units[-1]["end"] = end
            else:
                units.append(
                    dict(
                        word=raw.strip(), start=start, end=end, p=float(item.get("probability", 0))
                    )
                )

    def matches(w, anchor):
        key = _anchor_key(w["word"])
        return key == _anchor_key(anchor["word"]) or key == anchor.get("decimal")

    lows = [i for i, w in enumerate(units) if matches(w, left) and abs(w["end"] - a) < 0.65]
    highs = [i for i, w in enumerate(units) if matches(w, right) and abs(w["start"] - b) < 0.65]
    if not lows or not highs:
        return []
    # A pronoun can recur within a short reply. Prefer the boundary with
    # the closest timestamp so an internal repeat cannot cut off its start.
    lo = min(lows, key=lambda i: abs(units[i]["end"] - a))
    hi = min(highs, key=lambda i: abs(units[i]["start"] - b))
    new = units[lo + 1 : hi]
    # A weak single subtoken often precedes a decimal in Whisper's output.
    if (
        new
        and new[-1]["p"] < 0.25
        and new[-1]["start"] >= b - 0.32
        and (_key(right["word"]).isdigit() or "decimal" in right)
    ):
        new.pop()
    if not 3 <= len(new) <= min(14, round((b - a) * 9)):
        return []
    keys = [_key(w["word"]) for w in new]
    if (
        new[0]["start"] < a - 0.55
        or new[-1]["end"] > b + 0.35
        or new[-1]["end"] < a + 0.14
        or new[0]["start"] > b - 0.14
        or not all(k.isalpha() for k in keys)
        or len(set(keys)) < 3
        or statistics.mean(w["p"] for w in new) < 0.58
        or keys[0] == _key(left["word"])
        or keys[-1] == _key(right["word"])
        or _numeric_fragment([w["word"] for w in new], left, right)
    ):
        return []
    return new


def _confirmed(first, second, a, b):
    if not first or [_key(w["word"]) for w in first] != [_key(w["word"]) for w in second]:
        return []
    if (
        abs(first[0]["start"] - second[0]["start"]) > 0.38
        or abs(first[-1]["end"] - second[-1]["end"]) > 0.38
    ):
        return []
    best = max((first, second), key=lambda seq: sum(w["p"] for w in seq))
    return _fit_to_gap(best, a, b)


def _fit_to_gap(best, a, b):
    """Fit confirmed speech between untouched anchors. Its timing is estimated."""
    start, end = max(a, best[0]["start"]), min(b, best[-1]["end"] + 0.08)
    if end - start < 0.045 * len(best):
        return []
    lengths = [max(0.06, w["end"] - w["start"]) for w in best]
    result = []
    now = start
    for w, d in zip(best, lengths):
        stop = min(end, now + (end - start) * d / sum(lengths))
        result.append(dict(word=w["word"], start=round(now, 3), end=round(stop, 3), estimated=True))
        now = stop
    return result


def review_short_gaps(samples, words, path, language):
    import mlx_whisper
    import numpy as np
    from scipy.signal import butter, sosfilt

    candidates = _gaps(samples, words)
    recovered = []
    inserts = {}
    for pos, i in enumerate(candidates):
        left, right = words[i], _right_anchor(words, i + 1)
        a, b = left["end"], right["start"]
        print(
            f"SUBFORGE_T2_PROGRESS {79 + int(pos * 18 / len(candidates))} Whisper 正在复核原声 {pos + 1}/{len(candidates)}",
            flush=True,
        )

        def decode(before, after, boost):
            start = max(0, a - before)
            x = samples[round(start * RATE) : round((b + after) * RATE)]
            if boost:
                # Auxiliary speech-band track. Suppress low-frequency road
                # noise and apply a short tapered gain only to the gap.
                x = np.asarray(
                    sosfilt(butter(3, 210, btype="highpass", fs=RATE, output="sos"), x),
                    dtype="float32",
                )
                lo, hi = (a - start) * RATE, (b - start) * RATE
                x *= np.interp(np.arange(len(x)), [lo - 3200, lo, hi, hi + 3200], [1, 4, 4, 1])
                x = np.clip(x, -1, 1)
            result = mlx_whisper.transcribe(
                x,
                path_or_hf_repo=path,
                language=None if language == "auto" else language,
                condition_on_previous_text=False,
                temperature=0.0,
                word_timestamps=True,
            )
            if result.get("language", "en") != "en":
                return []
            return _proposal(result, start, left, right)

        # Trigger confirmation only for a plausible, complete intervening phrase.
        first = decode(4, 4, True)
        if not first:
            continue
        proposals = [first]
        for pre, post, boost in [(3, 2, False), (3, 2, True), (2, 2, True), (7, 7, True)]:
            other = decode(pre, post, boost)
            if not other:
                continue
            added = next(
                (match for previous in proposals if (match := _confirmed(previous, other, a, b))),
                [],
            )
            proposals.append(other)
            if added:
                inserts[i] = added
                recovered.append((a, b, len(added)))
                break
    return [x for i, w in enumerate(words) for x in [w, *inserts.get(i, [])]], dict(
        windows=len(candidates), recovered=recovered
    )
