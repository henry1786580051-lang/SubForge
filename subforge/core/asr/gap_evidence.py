"""Corroborate non-speech without treating a failed decode as acoustic evidence."""

import re
from typing import Any, Callable

from .speech_gap_repair import timed_words, word_key

ContextDecode = tuple[float, float, dict[str, Any]]


def confirm_non_speech_gap(
    start: float,
    end: float,
    segments: list[dict[str, Any]],
    contexts: list[ContextDecode],
    usable: Callable[[dict[str, Any]], bool],
    independent_vad: Callable[[float, float], list[tuple[int, int]]],
) -> dict[str, Any] | None:
    """Require two anchored empty decodes and a second detector's quiet interior.

    Decoder silence alone must never excuse a speech omission. Distinct windows
    must both reproduce the known words on each side with no intervening words.
    At most 250 ms of secondary VAD evidence is allowed, only at the edges, and
    those voiced edges are excluded from the returned non-speech interval.
    """
    if not 0 < end - start <= 15 or len(contexts) != 2:
        return None
    if len({(left, right) for left, right, _ in contexts}) != 2:
        return None
    before = [s for s in segments if float(s.get("end", end + 1)) <= start + 0.05]
    after = [s for s in segments if float(s.get("start", -1)) >= end - 0.05]
    if not before or not after:
        return None

    def tokens(text: str) -> list[str]:
        return [word_key({"word": t}) for t in re.findall(r"\w+(?:['’]\w+)*", text)]

    left_keys = tokens(str(before[-1].get("text") or ""))[-4:]
    right_keys = tokens(str(after[0].get("text") or ""))[:4]
    if min(len(left_keys), len(right_keys)) < 2:
        return None
    quiet_start, quiet_end = start, end
    for offset, _finish, result in contexts:
        decoded_segments = result.get("segments") or []
        if any(
            str(segment.get("text") or "").strip()
            and (not usable(segment) or not segment.get("words"))
            for segment in decoded_segments
        ):
            return None
        words = timed_words(result, offset, usable)
        expected_keys = [
            key for segment in decoded_segments for key in tokens(str(segment.get("text") or ""))
        ]
        if any(float(b["start"]) < float(a["start"]) for a, b in zip(words, words[1:])):
            return None
        keys = [word_key(w) for w in words]
        # Find unique adjacent anchor matches near the existing timeline edges.
        pairs: set[tuple[int, int]] = set()
        for left_length in range(2, len(left_keys) + 1):
            for right_length in range(2, len(right_keys) + 1):
                for split in range(left_length, len(words) - right_length + 1):
                    if (
                        keys[split - left_length : split] == left_keys[-left_length:]
                        and keys[split : split + right_length] == right_keys[:right_length]
                        and abs(float(words[split - 1]["end"]) - start) <= 0.8
                        and abs(float(words[split]["start"]) - end) <= 0.8
                    ):
                        anchor_keys = left_keys[-left_length:] + right_keys[:right_length]
                        # Check untimed text too: a recognized interior word may
                        # have been dropped by the timestamp parser. Missing
                        # times outside these anchors do not invalidate them.
                        text_matches = sum(
                            expected_keys[i : i + len(anchor_keys)] == anchor_keys
                            for i in range(len(expected_keys) - len(anchor_keys) + 1)
                        )
                        if text_matches == 1:
                            pairs.add((split - 1, split))
        if len(pairs) != 1:
            return None
        left_index, right_index = next(iter(pairs))
        quiet_start = max(quiet_start, float(words[left_index]["end"]) + 0.08)
        quiet_end = min(quiet_end, float(words[right_index]["start"]) - 0.08)

    speech = independent_vad(start, end)
    # Require near-silence, rather than allowing a second detector's sparse but
    # real utterance to be dismissed merely because the whole gap is long.
    voiced = sum(max(0, min(end - start, b / 1000) - max(0, a / 1000)) for a, b in speech)
    if voiced > 0.25:
        return None
    for lo, hi in speech:
        speech_start, speech_end = start + lo / 1000, start + hi / 1000
        if speech_end <= start + 0.6:
            quiet_start = max(quiet_start, speech_end + 0.08)
        elif speech_start >= end - 0.6:
            quiet_end = min(quiet_end, speech_start - 0.08)
        else:
            return None
    if quiet_end - quiet_start < 2.5:
        return None
    return {
        "start": quiet_start,
        "end": quiet_end,
        "reason": "dual_context_and_independent_vad",
        "context_decodes": 2,
        "secondary_speech_seconds": voiced,
    }
