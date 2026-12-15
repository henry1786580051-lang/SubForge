"""Corroborate laughter inside a word-timeline gap in the original recording."""

import logging
import re
import sys
import tempfile
from pathlib import Path

from .speech_gap_repair import subtract_non_speech_ranges

logger = logging.getLogger(__name__)


def same_gap_issue(issue, start, end):
    """Never waive a different failure (including a second gap in the window)."""
    return (
        issue.get("reason") in {"context_disagreement", "final_alignment_gap", "final_export_gap"}
        and abs(issue["start"] - start) <= 0.8
        and abs(issue["end"] - end) <= 0.8
    )


def _anchor_token(segment):
    return segment.text.strip().casefold().replace("’", "'").strip('.,!?;:"“”')


def _hits(sequence, phrase):
    return [
        i for i in range(len(sequence) - len(phrase) + 1) if sequence[i : i + len(phrase)] == phrase
    ]


def stretched_prefix_echoes(data):
    """Find a stretched, unscored copy immediately before a scored phrase."""
    words = data.segments
    tokens = [_anchor_token(word) for word in words]
    for i in range(3, len(words) - 3):
        if words[i].start_time - words[i - 1].end_time < 1200:
            continue
        for width in (2, 3, 4):
            j = i + width
            if tokens[i:j] != tokens[j : j + width] or not all(tokens[i:j]):
                continue
            first_duration = words[j - 1].end_time - words[i].start_time
            next_duration = words[j + width - 1].end_time - words[j].start_time
            if not 1400 <= first_duration <= 5500:
                continue
            if first_duration < 2400 and first_duration < 3 * next_duration:
                continue
            if not 0 <= words[j].start_time - words[j - 1].end_time <= 3000:
                continue
            if all(
                len(s.words) == 1
                and s.words[0].timing_source == "forced_alignment"
                and s.words[0].confidence is None
                and s.words[0].alignment_score is None
                for s in words[i:j]
            ) and all(
                len(s.words) == 1 and (s.words[0].confidence or 0) >= 0.5
                for s in words[j : j + width]
            ):
                yield i, j
                break


def laughter_boundary(original, decoded, start, end):
    """Return lexical evidence that a second unmodified-audio decode must reproduce."""
    if any(not same_gap_issue(issue, start, end) for issue in decoded.coverage_issues):
        return None
    lo, hi = round(start * 1000), round(end * 1000)
    words, candidates = original.segments, decoded.segments
    old = [_anchor_token(w) for w in words]
    new = [_anchor_token(w) for w in candidates]
    for i in range(3, len(words) - 2):
        # The final audit can flag a shadow gap inside a stretched subtitle.
        # Only an actual boundary between two exported words is eligible.
        if words[i - 1].end_time != lo or words[i].start_time != hi:
            continue
        keys = old[i - 3 : i + 3]
        if not all(re.search(r"\w", key) for key in keys):
            return None
        hits = _hits(new, keys)
        if hits:
            j = hits[0] + 3
            if (
                len(hits) == 1
                and abs(candidates[j - 1].end_time - lo) <= 1000
                and abs(candidates[j].start_time - hi) <= 1000
            ):
                return tuple(keys)
            return None

        return _preceding_word_boundary(words, old, i, candidates, new, lo, hi)
    return None


def _preceding_word_boundary(words, old, i, candidates, new, lo, hi):
    """Allow one disputed pre-gap word with an optional article, outside the silence."""
    articles = {"a", "an", "the"}
    right = old[i : i + 3]
    right_hits = _hits(new, right)
    if len(right_hits) != 1 or len(_hits(old, right)) != 1:
        return None
    j = right_hits[0]
    if j < 4 or abs(candidates[j].start_time - hi) > 200:
        return None
    if not lo - 1000 <= candidates[j - 1].end_time <= lo:
        return None

    # In both transcripts, the disputed ending must immediately follow the
    # same three words and finish before the gap. No intervening word is skipped.
    a = i - (2 if old[i - 2] in articles else 1)
    b = j - (2 if new[j - 2] in articles else 1)
    if min(a, b) < 3:
        return None
    left = old[a - 3 : a]
    if _hits(old, left) != [a - 3] or _hits(new, left) != [b - 3]:
        return None
    if abs(words[a - 1].end_time - candidates[b - 1].end_time) > 400:
        return None
    if not all(re.fullmatch(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", w) for w in (old[i - 1], new[j - 1])):
        return None
    if lo - words[a].start_time > 1500 or lo - candidates[b].start_time > 1500:
        return None
    return tuple(left), tuple(new[b:j]), tuple(right)


def _classified_ranges(frames, start, end):
    # Overlapping one-second frames must independently favor laughter over
    # speech. A speech-dominant frame vetoes its center even if neighbors laugh.
    positive = []
    strong_starts = []
    veto = []
    for offset, duration, laughter, speech in frames:
        left, right = max(start, start + offset), min(end, start + offset + duration)
        if right <= left:
            continue
        if laughter >= 0.6 and speech <= 0.35:
            positive.append((left, right))
            if laughter >= 0.7:
                strong_starts.append(left)
        if speech >= 0.7:
            center = start + offset + duration / 2
            veto.append({"start": center - 0.125, "end": center + 0.125})
    union = []
    for a, b in positive:
        if union and a <= union[-1][1]:
            union[-1] = (union[-1][0], max(b, union[-1][1]))
        else:
            union.append((a, b))
    confirmed = []
    for a, b in union:
        peaks = [t for t in strong_starts if a <= t < b]
        if peaks and peaks[-1] - peaks[0] >= 0.5:
            confirmed.append((round(a * 1000), round(b * 1000)))
    pieces = subtract_non_speech_ranges(confirmed, veto)
    return [{"start": a / 1000, "end": b / 1000, "reason": "confirmed_laughter"} for a, b in pieces]


def laughter_ranges(context, start, end):
    if sys.platform != "darwin":
        return []
    try:
        from .macos_sound import classify_laughter
        from .whisperx_asr import _detect_speech_in_mlx_gaps

        with tempfile.TemporaryDirectory(prefix="subforge-laughter-") as directory:
            wav = Path(directory) / "original.wav"
            context.audio_segment()[round(start * 1000) : round(end * 1000)].export(
                wav, format="wav"
            ).close()
            spans = _classified_ranges(classify_laughter(wav), start, end)
        if not spans:
            return []
        speech = _detect_speech_in_mlx_gaps(
            context.samples(), 16000, [(start, end)], threshold=0.75
        )
        residual = subtract_non_speech_ranges(speech, spans)
        # Unexplained interior speech, including a short interjection, retains
        # the original gate. Allow only short edge activity near known words.
        left_ms = right_ms = 0
        for a, b in residual:
            if b <= start * 1000 + 650:
                left_ms += b - a
            elif a >= end * 1000 - 650:
                right_ms += b - a
            else:
                return []
        if max(left_ms, right_ms) > 250:
            return []
        return spans
    except Exception:
        logger.warning(
            "Laughter evidence unavailable; retaining speech coverage check", exc_info=True
        )
        return []
