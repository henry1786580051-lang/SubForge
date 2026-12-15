"""Audit the exported word timeline and conservatively replace damaged neighborhoods."""

from __future__ import annotations

import copy
import json
import logging
import re
import tempfile
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .asr_data import ASRData, reasonable_word_duration_ms
from .laughter_review import (
    laughter_boundary,
    laughter_ranges,
    same_gap_issue,
    stretched_prefix_echoes,
)
from .speech_gap_repair import corroborates, subtract_non_speech_ranges, word_key

logger = logging.getLogger(__name__)
MAX_WINDOWS = 3
MAX_DECODE_SECONDS = 180
CONTEXT_MS = 10_000


def _words(data: ASRData) -> list[dict]:
    # Segment times are the final export contract, not possibly stale nested words.
    return [
        {"word": s.text, "start": s.start_time / 1000, "end": s.end_time / 1000}
        for s in data.segments
    ]


def _audit(data: ASRData, samples):
    from .whisperx_asr import (
        _critical_aligned_speech_gaps,
        _detect_speech_in_mlx_gaps,
        _find_uncovered_mlx_gaps,
        _gap_is_covered_by_foreign_range,
        _SpeechBackedGap,
    )

    words = _words(data)
    # Inspect a shadow timeline: a stretched lexical word is not evidence that
    # its entire interval was transcribed. Never truncate the user's data here.
    # Number compounds and non-Latin tokens need different duration models.
    for word in words:
        token = word["word"].strip().strip(".,;:!?()[]{}")
        if not re.fullmatch(r"[A-Za-z]+(?:['’][A-Za-z]+)?", token):
            continue
        allowance = max(900, reasonable_word_duration_ms(token)) / 1000
        if word["end"] - word["start"] > max(2.4, allowance * 2):
            word["end"] = word["start"] + allowance
    ranges = _find_uncovered_mlx_gaps(
        [{"text": w["word"], "start": w["start"], "end": w["end"]} for w in words],
        len(samples) / 16000,
        min_gap_seconds=0.8,
    )
    speech = _detect_speech_in_mlx_gaps(samples, 16000, [(a, b) for a, b in ranges if b - a >= 6])
    speech += _detect_speech_in_mlx_gaps(
        samples, 16000, [(a, b) for a, b in ranges if b - a < 6], threshold=0.75
    )
    # Subtract confirmed non-speech from VAD evidence, not entire uncovered gaps:
    # another real omitted utterance in the same gap must still be detected.
    speech = subtract_non_speech_ranges(speech, data.confirmed_non_speech_ranges)
    gaps = _critical_aligned_speech_gaps(
        {"segments": [{"words": words}]}, speech, len(samples) / 16000
    )
    # Truncating the shadow word can leave a real interjection under its first
    # syllable. Probe the full interval of a long, weakly aligned repeated word.
    # An unscored copy of several words can mask a different voice just as
    # a prolonged single word can. Keep this evidence until acoustic review.
    repeated = [
        (data.segments[i].start_time / 1000, data.segments[j - 1].end_time / 1000)
        for i, j in stretched_prefix_echoes(data)
    ]
    for prev, seg in zip(data.segments, data.segments[1:]):
        if (
            seg.end_time - seg.start_time >= 2400
            and 0 <= seg.start_time - prev.end_time <= 1500
            and re.fullmatch(r"[a-z]+", token := seg.text.casefold().strip(".,!?"))
            and prev.text.casefold().strip(".,!?") == token
            and all(
                len(s.words) == 1
                and s.words[0].timing_source == "forced_alignment"
                and s.words[0].alignment_score is not None
                and s.words[0].alignment_score < 0.35
                for s in (prev, seg)
            )
        ):
            repeated.append((seg.start_time / 1000, seg.end_time / 1000))
    if repeated:
        voices = _detect_speech_in_mlx_gaps(samples, 16000, repeated, threshold=0.75)
        voices = subtract_non_speech_ranges(voices, data.confirmed_non_speech_ranges)
        for start, end in repeated:
            voiced = sum(max(0, min(b / 1000, end) - max(a / 1000, start)) for a, b in voices)
            if voiced >= 0.5 and not any(g.start < end and g.end > start for g in gaps):
                gaps.append(_SpeechBackedGap(start, end, voiced, voiced / (end - start), True))
    # Candidate discovery is deliberately weaker than automatic replacement.
    # The old helper has a hidden 2.5-second floor and a 75% short-gap gate;
    # ordinary pauses within a missing sentence made both Vietnam examples pass.
    # A two-second voiced floor also hid short sentences (Lexus GX, 36:14).
    # Strict VAD nominates these regions; two anchored decodes still must agree.
    for start, end in ranges:
        if not (0.05 < start and end < len(samples) / 16000 - 0.05 and end - start < 6):
            continue
        voiced = sum(max(0, min(b / 1000, end) - max(a / 1000, start)) for a, b in speech)
        if voiced >= 1.0 and voiced / (end - start) >= 0.5:
            if not any(g.start < end and g.end > start for g in gaps):
                gaps.append(_SpeechBackedGap(start, end, voiced, voiced / (end - start), True))
    return sorted(
        [g for g in gaps if not _gap_is_covered_by_foreign_range(g, data.excluded_speech_ranges)],
        key=lambda g: g.start,
    )


def _quantity_evidence(words):
    """Compare equivalent number/unit spellings without rewriting source text.

    A number and its unit are one timed acoustic group, even when one decoder
    emits `1,541km` and the other emits `1541 kilometer`. Dollar amounts may
    use a thousand scale; values and an explicit `-ish` qualifier remain exact.
    """
    units = {"km", "kilometer", "kilometers", "kilometre", "kilometres"}
    result = []
    index = 0
    while index < len(words):
        word = words[index]
        text = str(word["word"]).strip().rstrip(".;:!?").casefold()
        money = re.fullmatch(r"\$(\d{1,3}(?:,\d{3})+|\d+)(-ish)?", text)
        scaled_money = re.fullmatch(r"(\d+)(-ish)?", text)
        if money:
            amount, approximate = money.groups()
            word = {**word, "word": "$" + amount.replace(",", "") + (approximate or "")}
        elif scaled_money and index + 2 < len(words):
            scale = str(words[index + 1]["word"]).strip().rstrip(".,;:!?").casefold()
            currency = str(words[index + 2]["word"]).strip().rstrip(".,;:!?").casefold()
            if (
                scale == "thousand"
                and currency in {"dollar", "dollars"}
                and 0 <= words[index + 1]["start"] - word["end"] <= 1.0
                and 0 <= words[index + 2]["start"] - words[index + 1]["end"] <= 1.0
            ):
                amount, approximate = scaled_money.groups()
                word = {
                    **word,
                    "word": f"${int(amount) * 1000}{approximate or ''}",
                    "end": words[index + 2]["end"],
                }
                index += 2
        match = re.fullmatch(r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)([a-z]*)", text)
        if match:
            number, unit = match.groups()
            end = word["end"]
            if not unit and index + 1 < len(words):
                following = words[index + 1]
                next_unit = str(following["word"]).strip().rstrip(".,;:!?").casefold()
                if next_unit in units and 0 <= following["start"] - end <= 1.0:
                    unit, end = next_unit, following["end"]
                    index += 1
            if unit in units:
                word = {**word, "word": number.replace(",", "") + "km", "end": end}
        result.append(word)
        index += 1
    return result


def _corroborates_repair(first, second):
    def numbers(words):
        text = " ".join(str(w["word"]) for w in words)
        values = re.findall(r"[+-]?\d+(?:[,.]\d+)*", text)
        return [
            value.replace(",", "")
            if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", value)
            else value
            for value in values
        ]

    # Generic word keys discard punctuation; decimals and signs are semantic.
    first_quantities, second_quantities = _quantity_evidence(first), _quantity_evidence(second)
    if numbers(first_quantities) != numbers(second_quantities):
        return False
    return corroborates(first, second) or corroborates(
        first_quantities, second_quantities
    )


def _checkpoint(config):
    event = getattr(config, "cancel_event", None)
    if event is not None and event.is_set():
        raise RuntimeError("Transcription cancelled")


def _matching_anchors(original: ASRData, decoded: ASRData):
    """Find unique three-word anchors outside the suspect neighborhood.

    Keep a two-second margin by default. If surrounding context disagrees,
    tight anchors must also match all acoustic edges within 200ms.
    """
    old, new = _words(original), _words(decoded)
    old_keys, new_keys = [word_key(w) for w in old], [word_key(w) for w in new]
    matches = []
    for i in range(len(old) - 2):
        key = old_keys[i : i + 3]
        if not all(key):
            continue
        hits = [
            j
            for j in range(len(new) - 2)
            if new_keys[j : j + 3] == key
            and abs(new[j]["start"] - old[i]["start"]) <= 1.5
            and abs(new[j + 2]["end"] - old[i + 2]["end"]) <= 1.5
        ]
        if len(hits) == 1:
            matches.append((i, hits[0]))
    return matches


def _anchors(original, decoded, start, end, allowed=None, *, tight=False):
    old, new = _words(original), _words(decoded)
    matches = _matching_anchors(original, decoded)
    if allowed is not None:
        matches = [m for m in matches if m[0] in allowed]

    def stable_edge(match):
        # Close anchors require acoustic agreement for all three words. A
        # stretched "I" must remain inside the repair, while an unchanged next
        # sentence can stop it before unrelated filler variations (uh / a).
        i, j = match
        return all(
            abs(old[i + k][edge] - new[j + k][edge]) <= 0.2
            for k in range(3)
            for edge in ("start", "end")
        )

    left = [
        m
        for m in matches
        if old[m[0] + 2]["end"] <= start
        and (old[m[0] + 2]["end"] <= start - 2 or (tight and stable_edge(m)))
        and m[1] + 3 < len(new)
        and new[m[1] + 3]["start"] >= old[m[0] + 2]["end"]
    ]
    right = [
        m
        for m in matches
        if old[m[0]]["start"] >= end
        and (old[m[0]]["start"] >= end + 2 or (tight and stable_edge(m)))
        and m[1] > 0
        and new[m[1] - 1]["end"] <= old[m[0]]["start"]
    ]
    if not left or not right:
        return None
    left_match, right_match = left[-1], right[0]
    if left_match[0] + 3 > right_match[0] or left_match[1] + 3 > right_match[1]:
        return None
    return left_match[0] + 3, right_match[0], left_match[1] + 3, right_match[1]


def _proposal(original, decoded, start, end, allowed=None, *, tight=False):
    match = _anchors(original, decoded, start, end, allowed, tight=tight)
    if match is None:
        return None
    lo, hi, dl, dr = match
    replacement = decoded.segments[dl:dr]
    if len(replacement) < 3:
        return None
    # Preserve outside anchors exactly; never clamp a mismatched splice to fit.
    if replacement[0].start_time < original.segments[lo - 1].end_time:
        return None
    if replacement[-1].end_time > original.segments[hi].start_time:
        return None
    return lo, hi, replacement


def _preserves_recurring_names(original, proposal):
    # Re-decoding a noisy gap can turn a repeatedly named place into ordinary
    # homophones, even in clear neighboring speech outside the gap.
    names = Counter()
    for prev, seg in zip(original.segments, original.segments[1:]):
        token = seg.text.strip(".,!?;:\" ")
        if re.fullmatch(r"[A-Z][a-z]{2,}", token) and not re.search(r"[.!?][\"']?$", prev.text):
            names[token.casefold()] += 1
    lo, hi, new = proposal
    old_counts = Counter(word_key({"word": s.text}) for s in original.segments[lo:hi])
    new_counts = Counter(word_key({"word": s.text}) for s in new)
    return all(new_counts[k] >= old_counts[k] for k, count in names.items() if count >= 2)


def _consensus_proposal(original, first, second, start, end):
    common = {i for i, _ in _matching_anchors(original, first)} & {
        i for i, _ in _matching_anchors(original, second)
    }
    # Prefer the broader repair so an incorrect neighboring word is corrected.
    # Localize only if context variations would otherwise veto the missing text.
    for tight in (False, True):
        proposal = _proposal(original, first, start, end, common, tight=tight)
        confirmed = _proposal(original, second, start, end, common, tight=tight)
        if (
            proposal is not None
            and confirmed is not None
            and proposal[:2] == confirmed[:2]
            and _preserves_recurring_names(original, proposal)
            and _preserves_recurring_names(original, confirmed)
            and _corroborates_repair(
                _words(ASRData(proposal[2])), _words(ASRData(confirmed[2]))
            )
        ):
            return proposal, tight
    return None


def _decode(context, left, right, config, factory, callback):
    _checkpoint(config)
    with tempfile.TemporaryDirectory(prefix="subforge-gap-") as temp:
        path = Path(temp) / "context.wav"
        context.audio_segment()[left:right].export(str(path), format="wav").close()
        decoded = factory(str(path), config).run(callback=lambda _p, _m: _checkpoint(config))
    _checkpoint(config)
    if not decoded.is_word_timestamp():
        raise ValueError("Local recognition still needs review")
    decoded.clip_to_media_duration(right - left)
    # Audit after transformations: native overlong words cannot hide the hole.
    decoded.cap_abnormal_word_durations()
    decoded.fix_boundary_overlaps()
    for seg in decoded.segments:
        seg.start_time += left
        seg.end_time += left
        for word in seg.words:
            word.start_time += left
            word.end_time += left
    decoded.coverage_issues = [
        {**issue, "start": issue["start"] + left / 1000, "end": issue["end"] + left / 1000}
        for issue in decoded.coverage_issues
    ]
    return decoded


def _save_evidence(records):
    """Retain at most twenty small reports; never retain audio or credentials."""
    from subforge.config import VERSION
    from subforge.core.utils.logger import get_active_log_file

    directory = get_active_log_file().parent / "speech-coverage"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid.uuid4().hex}.json"
    path.write_text(
        json.dumps(
            {"schema": 1, "app_version": VERSION, "records": records}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    for old in sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[20:]:
        old.unlink(missing_ok=True)
    logger.info("Final speech coverage evidence: %s", path)


def _apply_confirmed_laughter(data, gap, spans, samples):
    candidate = copy.copy(data)
    candidate.confirmed_non_speech_ranges = [*data.confirmed_non_speech_ranges, *spans]
    remaining = _audit(candidate, samples)
    if any(g.start < gap.end and g.end > gap.start for g in remaining):
        return None
    data.confirmed_non_speech_ranges = candidate.confirmed_non_speech_ranges
    data.coverage_issues = [
        issue
        for issue in data.coverage_issues
        if not (
            same_gap_issue(issue, gap.start, gap.end)
            and gap.start <= issue["start"] <= issue["end"] <= gap.end
        )
    ]
    return remaining


def _laughter_echo_replacement(original, prefix, width, start, stop, end, first, second):
    # Both decodes must leave the disputed words' entire interval empty.
    if any(d.coverage_issues for d in (first, second)) or any(
        s.start_time < stop and s.end_time > start for d in (first, second) for s in d.segments
    ):
        return None
    agreed = _consensus_proposal(original, first, second, start / 1000, end / 1000)
    if agreed is None:
        return None
    (lo, hi, replacement), _ = agreed
    if original.segments[lo] is not prefix or hi - lo < 2 * width:
        return None
    # Only the phantom prefix may disappear. The words after the laugh must
    # survive verbatim, including digits and punctuation in model names.
    restored_count = sum(s.end_time <= start for s in replacement)
    retained = original.segments[lo + width : hi]
    if not restored_count or [s.text.casefold() for s in replacement[restored_count:]] != [
        s.text.casefold() for s in retained
    ]:
        return None
    return hi - lo, replacement


def _review_laughter_echoes(data, context, config, factory, callback, gaps):
    """A forced-alignment echo can occupy laughter and hide a nearby omitted line."""
    duration = len(context.samples()) // 16
    for i, j in reversed(list(stretched_prefix_echoes(data))[:MAX_WINDOWS]):
        _checkpoint(config)
        start = data.segments[i].start_time
        stop = data.segments[j - 1].end_time
        end = data.segments[j].start_time
        spans = laughter_ranges(context, start / 1000, end / 1000)
        if not any(s["start"] * 1000 <= start + 250 and s["end"] * 1000 >= stop for s in spans):
            continue
        windows = [
            (max(0, start - pad), min(duration, end + pad))
            for pad in (CONTEXT_MS, CONTEXT_MS + 2000)
        ]
        if windows[0] == windows[1]:
            continue
        callback(95, "Checking a repeated phrase against original audio...")
        try:
            first, second = [_decode(context, a, b, config, factory, callback) for a, b in windows]
            local = ASRData(
                [
                    s
                    for s in data.segments
                    if windows[0][0] <= s.start_time and s.end_time <= windows[0][1]
                ],
                granularity="word",
            )
            proposal = _laughter_echo_replacement(
                local, data.segments[i], j - i, start, stop, end, first, second
            )
            if proposal is None:
                continue
            count, replacement = proposal
            existing = data.confirmed_non_speech_ranges + data.excluded_speech_ranges
            if any(
                s.start_time < r["end"] * 1000 and s.end_time > r["start"] * 1000
                for s in replacement
                for r in [*spans, *existing]
            ):
                continue
            candidate = copy.copy(data)
            candidate.segments = [*data.segments[:i], *replacement, *data.segments[i + count :]]
            candidate.confirmed_non_speech_ranges = [*data.confirmed_non_speech_ranges, *spans]
            after = _audit(candidate, context.samples())
            if any(
                not any(g.start >= prev.start - 0.05 and g.end <= prev.end + 0.05 for prev in gaps)
                for g in after
            ):
                continue
            data.segments = candidate.segments
            data.confirmed_non_speech_ranges = candidate.confirmed_non_speech_ranges
            gaps = after
        except Exception:
            _checkpoint(config)
            logger.warning("Could not verify suspected echo at %.3fs", start / 1000, exc_info=True)
    return gaps


def _recovery_context_bounds(data, gap):
    """Use neighboring cue edges when the reported gap occupies an entire word."""
    start, end = round(gap.start * 1000), round(gap.end * 1000)
    if gap.is_internal:
        # A fabricated phrase has no trustworthy internal boundaries. Give its
        # surrounding context whole seconds of audio, independent of the
        # aligner's arbitrary division between the repeated words.
        for i, j in stretched_prefix_echoes(data):
            if data.segments[i].start_time == start and data.segments[j - 1].end_time == end:
                return start // 1000 * 1000, (end + 999) // 1000 * 1000
        for i in range(1, len(data.segments) - 1):
            word = data.segments[i]
            if (word.start_time, word.end_time) == (start, end):
                # The forced word is the suspect, so its own edges are unreliable.
                # Bound the extra padding to avoid chasing long pauses.
                left = data.segments[i - 1].end_time
                right = data.segments[i + 1].start_time
                return max(start - 2000, min(start, left)), min(end + 2000, max(end, right))
    return start, end


def _recovered_utterance(replacement, gap):
    inside = [
        s
        for s in replacement
        if s.start_time >= round(gap.start * 1000) and s.end_time <= round(gap.end * 1000)
    ]
    if not 2 <= len(inside) <= 16 or any(len(s.words) != 1 for s in inside):
        return []
    if any(b.start_time - a.end_time > 300 for a, b in zip(inside, inside[1:])):
        return []
    return inside


def repair_final_coverage(data, audio_path, config, callback, factory, analysis_context=None):
    """Bounded local recovery, with unresolved regions propagated to existing UI."""
    if not data.is_word_timestamp():
        return data
    from .audio_analysis import AudioAnalysisContext

    _checkpoint(config)
    records = []
    try:
        # Always check original audio, even if earlier ASR used enhanced audio.
        context = analysis_context
        if context is None or context.audio_path != audio_path:
            context = AudioAnalysisContext(audio_path)
        samples = context.samples()
        gaps = _audit(data, samples)
        gaps = _review_laughter_echoes(data, context, config, factory, callback, gaps)
    except Exception:
        _checkpoint(config)
        logger.warning("Final speech coverage audit unavailable", exc_info=True)
        duration = (getattr(data, "media_duration_ms", None) or 0) / 1000
        data.coverage_issues.append(
            {"start": 0, "end": duration, "reason": "final_audit_unavailable"}
        )
        return data
    if not gaps:
        return data
    duration_ms = round(len(samples) / 16)
    decoded_seconds = 0
    attempts = 0
    current = gaps
    for gap in gaps:
        _checkpoint(config)
        # Previous accepted repair may have covered more than one original gap.
        if not any(g.start < gap.end and g.end > gap.start for g in current):
            continue
        context_start, context_end = _recovery_context_bounds(data, gap)
        left = max(0, context_start - CONTEXT_MS)
        right = min(duration_ms, context_end + CONTEXT_MS)
        confirm_left, confirm_right = max(0, left - 2000), min(duration_ms, right + 2000)
        if (confirm_left, confirm_right) == (left, right):
            # A whole-file window cannot be confirmed by decoding identical input.
            confirm_left = min(left + 1000, max(left, round(gap.start * 1000) - 3000))
            if confirm_left == left:
                continue
        cost = (right - left + confirm_right - confirm_left) / 1000
        record = {
            "gap": asdict(gap),
            "window": [left / 1000, right / 1000],
            "model": str(getattr(config, "whisperx_model", "")),
            "status": "budget_exhausted",
        }
        records.append(record)
        if attempts >= MAX_WINDOWS or decoded_seconds + cost > MAX_DECODE_SECONDS:
            continue
        attempts += 1
        decoded_seconds += cost
        callback(95, "Recovering missing speech with surrounding context...")
        original = ASRData(
            copy.deepcopy(
                [s for s in data.segments if s.start_time >= left and s.end_time <= right]
            ),
            granularity="word",
        )
        record["before"] = _words(original)
        try:
            first = _decode(context, left, right, config, factory, callback)
            record["decoded"] = _words(first)
            second = None
            boundary = (
                laughter_boundary(original, first, gap.start, gap.end)
                if gap.is_internal and 2 <= gap.end - gap.start < 6
                else None
            )
            if boundary:
                spans = laughter_ranges(context, gap.start, gap.end)
                if spans:
                    second = _decode(
                        context, confirm_left, confirm_right, config, factory, callback
                    )
                    record["confirmation"] = _words(second)
                    if laughter_boundary(original, second, gap.start, gap.end) == boundary:
                        after = _apply_confirmed_laughter(data, gap, spans, samples)
                        if after is not None:
                            current = after
                            record.update(status="confirmed_laughter", non_speech_ranges=spans)
                            continue
            if first.coverage_issues:
                raise ValueError("Local recognition still needs review")
            proposal = _proposal(original, first, gap.start, gap.end)
            if proposal is None:
                raise ValueError("No safe surrounding anchors")
            if second is None:
                second = _decode(context, confirm_left, confirm_right, config, factory, callback)
            if second.coverage_issues:
                raise ValueError("Local recognition still needs review")
            record["confirmation"] = _words(second)
            agreed = _consensus_proposal(original, first, second, gap.start, gap.end)
            if agreed is None:
                # A 22s clip read "80-ish thousand dollar" as "$80,000".
                # One wider independent decode can corroborate either reading;
                # never normalize away the approximation or a changed number.
                retry_left = max(0, context_start - CONTEXT_MS - 4000)
                retry_right = min(duration_ms, context_end + CONTEXT_MS + 4000)
                retry_window = (retry_left, retry_right)
                retry_cost = (retry_right - retry_left) / 1000
                if (
                    retry_window not in {(left, right), (confirm_left, confirm_right)}
                    and decoded_seconds + retry_cost <= MAX_DECODE_SECONDS
                ):
                    decoded_seconds += retry_cost
                    third = _decode(context, retry_left, retry_right, config, factory, callback)
                    if third.coverage_issues:
                        raise ValueError("Local recognition still needs review")
                    record["retry_window"] = [retry_left / 1000, retry_right / 1000]
                    record["retry"] = _words(third)
                    agreed = _consensus_proposal(original, second, third, gap.start, gap.end)
                    if agreed is None:
                        agreed = _consensus_proposal(original, first, third, gap.start, gap.end)
            if agreed is None:
                raise ValueError("Context decodes disagree on recovered words")
            (lo, hi, replacement), localized = agreed
            if localized:
                record["localized_consensus"] = True
            if any(
                seg.start_time / 1000 < span["end"] and seg.end_time / 1000 > span["start"]
                for seg in replacement
                for span in data.confirmed_non_speech_ranges
            ):
                raise ValueError("Recovery conflicts with confirmed non-speech evidence")
            begin, finish = original.segments[lo].start_time, original.segments[hi].start_time
            utterance = _recovered_utterance(replacement, gap)
            timing_verified = False
            if utterance and getattr(config, "speaker_diarization", "off") != "off":
                try:
                    verifier = factory(audio_path, config)
                    first_word = replacement.index(utterance[0])
                    last_word = first_word + len(utterance) - 1
                    lower, upper = round(gap.start * 1000), round(gap.end * 1000)
                    if first_word:
                        lower = max(lower, replacement[first_word - 1].end_time)
                    if last_word + 1 < len(replacement):
                        upper = min(upper, replacement[last_word + 1].start_time)
                    timing_verified = verifier.refine_recovered_word_times(
                        utterance,
                        samples,
                        (lower, upper),
                        lambda *_: _checkpoint(config),
                    )
                except Exception:
                    _checkpoint(config)
                    logger.warning("Could not refine recovered word times", exc_info=True)
            if (
                getattr(config, "speaker_diarization", "off") != "off"
                and any(
                    data.segments[i].start_time == round(gap.start * 1000)
                    and data.segments[j - 1].end_time == round(gap.end * 1000)
                    for i, j in stretched_prefix_echoes(data)
                )
                and not timing_verified
            ):
                raise ValueError("Unscored repeated phrase has no corroborated acoustic alignment")
            candidate = copy.deepcopy(data)
            candidate.segments = [
                s for s in candidate.segments if not begin <= s.start_time < finish
            ]
            candidate.segments.extend(copy.deepcopy(replacement))
            candidate.segments.sort(key=lambda s: s.start_time)
            after = _audit(candidate, samples)
            residual = [g for g in after if g.start < gap.end and g.end > gap.start]
            if residual and not (
                timing_verified
                and all(
                    g.end * 1000 <= utterance[0].start_time
                    or g.start * 1000 >= utterance[-1].end_time
                    for g in residual
                )
            ):
                raise ValueError("Recovered timeline still has missing speech")
            # Reject any newly introduced hole, including either splice edge.
            if any(
                not any(
                    g.start >= prev.start - 0.05 and g.end <= prev.end + 0.05 for prev in current
                )
                for g in after
            ):
                raise ValueError("Recovery introduced a new speech gap")
            data.segments = candidate.segments
            if utterance:
                data.recovered_speech_ranges.append(
                    (utterance[0].start_time, utterance[-1].end_time)
                )
            current = after
            data.coverage_issues = [
                i
                for i in data.coverage_issues
                if not (begin / 1000 <= i["start"] and i["end"] <= finish / 1000)
            ]
            record.update(
                status="partially_recovered" if residual else "recovered",
                replacement=[begin / 1000, finish / 1000],
                after=_words(ASRData(replacement)),
            )
        except Exception as exc:
            _checkpoint(config)
            record.update(status="needs_review", error=str(exc))
            logger.warning("Final speech recovery %.3f-%.3fs: %s", gap.start, gap.end, exc)
    # No timeline mutation may follow this check (speaker labels are safe).
    try:
        remaining = _audit(data, samples)
    except Exception:
        _checkpoint(config)
        logger.warning("Final recovery verification unavailable", exc_info=True)
        data.coverage_issues.append(
            {"start": 0, "end": duration_ms / 1000, "reason": "final_audit_unavailable"}
        )
        remaining = current
    for gap in remaining:
        if not any(i["start"] <= gap.start and i["end"] >= gap.end for i in data.coverage_issues):
            data.coverage_issues.append({**asdict(gap), "reason": "final_export_gap"})
    try:
        _save_evidence(records)
    except Exception:
        logger.warning("Unable to save speech coverage evidence", exc_info=True)
    return data


def record_alignment_evidence(native, aligned, gaps, model):
    """Keep bounded before/after evidence for suspicious alignment windows."""
    from .whisperx_asr import _alignment_word_coverage

    before = _alignment_word_coverage(native)
    after = _alignment_word_coverage(aligned)
    windows = [(g.start, g.end) for g in gaps]
    windows.extend((w["start"], w["end"]) for w in after if w["end"] - w["start"] >= 3)
    if not windows:
        return
    records = []
    for start, end in windows[:3]:
        left, right = max(0, start - 10), min(end + 10, start + 50)
        records.append(
            {
                "stage": "alignment_before_native_fallback",
                "model": model,
                "window": [left, right],
                "native": [w for w in before if left <= w["start"] < right][:300],
                "aligned": [w for w in after if left <= w["start"] < right][:300],
            }
        )
    try:
        _save_evidence(records)
    except Exception:
        logger.warning("Unable to retain suspicious alignment evidence", exc_info=True)
