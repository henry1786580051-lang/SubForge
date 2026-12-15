"""Recover a second voice only when the source has separable stereo evidence."""

from __future__ import annotations

import logging
import re
import statistics
from collections import defaultdict

from .dialogue_audio import separated_views, stereo_clip
from .transcribe2_review import _key
from .transcribe2_self_review import _decode, _english_context, _View

logger = logging.getLogger(__name__)
_VIEWS = (
    _View(0.22, 0.15, 0.25),
    _View(0.42, 0.42, 0.20, highpass=170),
    _View(0.08, 0.08, 0.27),
    _View(0.34, 0.19, 0.16),
)


def _windows(regions):
    merged = []
    for a, b in sorted(regions):
        if merged and 0 <= a - merged[-1][1] < 280 and b - merged[-1][0] <= 4500:
            merged[-1][1] = b
        elif 0 <= a < b:
            merged.append([a, b])
    usable = [pair for pair in merged if 850 <= pair[1] - pair[0] <= 4500]
    return sorted(usable, key=lambda p: p[0] - p[1])[:16]


def _match(item, original):
    return (
        _key(item["word"]) == _key(original["word"])
        and abs(item["start"] - original["start"]) <= 0.25
    )


def _novel(side, native, a, b):
    """An aligned lead-in must end in a new, complete phrase on the side track."""
    from .transcribe2_correction import _protected

    keys = [_key(w["word"]) for w in native]
    nearby = set(zip(keys, keys[1:], keys[2:]))
    votes = defaultdict(list)
    for seq in side:
        seen = set()
        for i in range(1, len(seq) - 2):
            anchor = i - 1
            if (
                seq[anchor]["confidence"] < 0.80
                and _key(seq[anchor]["word"]) in {"i", "it", "we", "they", "you", "he", "she"}
                and not any(_match(seq[anchor], w) for w in native)
            ):
                anchor -= 1
            if anchor < 0 or not any(_match(seq[anchor], w) for w in native):
                continue
            end = next(
                (j for j in range(i, len(seq)) if seq[j]["word"].endswith((".", "!", "?"))), None
            )
            if end is None or not 3 <= end + 1 - i <= 9:
                continue
            phrase = seq[i : end + 1]
            if not (a - 0.08 <= phrase[0]["start"] < phrase[-1]["end"] <= b + 0.25):
                continue
            if any(
                not re.fullmatch(r"[A-Za-z]+(?:['’-][A-Za-z]+)*[.,!?]?", w["word"])
                or w["end"] <= w["start"]
                or not 0.70 <= w["confidence"] <= 1
                for w in phrase
            ):
                continue
            if statistics.mean(w["confidence"] for w in phrase) < 0.86 or _protected(phrase):
                continue
            key = tuple(_key(w["word"]) for w in phrase)
            if (
                key[0] in {"i", "it", "we", "they", "you", "he", "she"}
                and phrase[0]["confidence"] < 0.80
            ):
                continue
            if len(set(key)) < 3 or key in seen or nearby.intersection(zip(key, key[1:], key[2:])):
                continue
            if any(_match(phrase[0], w) for w in native):
                continue
            votes[key].append(phrase)
            seen.add(key)
    strong = [(key, group) for key, group in votes.items() if len(group) >= 3]
    if len(strong) != 1 or any(
        len(group) >= 2 and key != strong[0][0] for key, group in votes.items()
    ):
        return []
    _, group = strong[0]
    confirmed = []
    for column in zip(*group):
        word = {"word": column[0]["word"]}
        for field in ("start", "end"):
            times = [w[field] for w in column]
            if max(times) - min(times) > 0.16:
                return []
            word[field] = round(statistics.median(times) * 1000)
        confirmed.append(word)
    return confirmed


def _confirm(phrase, center, native):
    # The other channel must independently confirm competing words already
    # present in the same interval, not an alternative reading of one voice.
    start, end = phrase[0]["start"], phrase[-1]["end"]
    agreeing = []
    for seq in center:
        hits = [w for w in seq if w["confidence"] >= 0.7 and any(_match(w, n) for n in native)]
        if len(hits) >= 3 and any(
            w["start"] * 1000 < end and w["end"] * 1000 > start for w in hits
        ):
            agreeing.append(seq)
    if len(agreeing) < 3:
        return []
    anchors = []
    for w in native:
        if sum(any(_match(z, w) and z["confidence"] >= 0.7 for z in seq) for seq in agreeing) >= 3:
            anchors.append([_key(w["word"]), round(w["start"] * 1000)])
    if len(anchors) < 3:
        return []
    return anchors


def review_overlaps(samples, words, network, language, request, *, progress=97):
    windows = _windows(request["regions"])
    proposals = []
    for pos, (a, b) in enumerate(windows, 1):
        native = [w for w in words if a - 1400 <= w["start"] * 1000 < b + 1500]
        if len(native) < 3 or (
            language == "auto" and not _english_context(native, len(native) // 2)
        ):
            continue
        lo, hi = max(0, a - 900), min(len(samples) // 16, b + 900)
        stereo = stereo_clip(request["source"], lo, hi, samples[lo * 16 : hi * 16])
        if stereo is None:
            continue
        print(f"SUBFORGE_T2_PROGRESS {progress} 正在复核双人叠说 {pos}/{len(windows)}", flush=True)
        side, center = separated_views(stereo)

        def decode(track, views):
            result = []
            for view in views:
                seq = _decode(
                    network, track, (a - lo) / 1000, (b - lo) / 1000, view, language, scored=True
                )
                for w in seq:
                    w["start"] += lo / 1000
                    w["end"] += lo / 1000
                result.append(seq)
            return result

        phrase = _novel(decode(side, _VIEWS), native, a / 1000, b / 1000)
        if not phrase:
            continue
        center_views = decode(center, _VIEWS[:3])
        anchors = _confirm(phrase, center_views, native)
        if anchors:
            proposals.append(
                dict(
                    start=a,
                    end=b,
                    phrase=phrase,
                    center=anchors,
                    reply=_reply(center_views, native, a),
                )
            )
    return proposals


def _reply(views, native, a):
    """Only accept a brief response preceding a corroborated longer turn."""
    if any(len(seq) < 5 for seq in views):
        return None
    first = [seq[0] for seq in views]
    key = _key(first[0]["word"])
    if key not in {"yeah", "yes", "yep", "okay", "right"} or any(
        _key(w["word"]) == key for w in native
    ):
        return None
    if any(
        _key(w["word"]) != key
        or not w["confidence"] >= 0.92
        or abs(w["start"] * 1000 - a) > 180
        or not 0.14 <= w["end"] - w["start"] <= 0.55
        for w in first
    ):
        return None
    if not all(all(any(_match(w, n) for n in native) for w in seq[1:5]) for seq in views):
        return None
    times = [w["start"] for w in first]
    if max(times) - min(times) > 0.08:
        return None
    return [key.capitalize() + ".", round(statistics.median(times) * 1000)]


def _estimated(text, start, end, label):
    from .asr_data import ASRDataSeg

    return ASRDataSeg(
        text,
        start,
        end,
        speaker_id=label,
        timestamp_granularity="word",
        timing_source="estimated",
        language_code="en",
    )


def _fit(items, start, end, label):
    weights = [max(80, b - a) for _, a, b in items]
    total = sum(weights)
    used = 0
    cursor = start
    for (text, _, _), weight in zip(items, weights):
        used += weight
        stop = start + round((end - start) * used / total)
        yield _estimated(text, cursor, stop, label)
        cursor = stop


def _insert_reply(segments, reply, layout):
    text, start = reply
    for i, (left, right) in enumerate(zip(segments, segments[1:])):
        if not left.start_time < start < right.start_time <= start + 180:
            continue
        if not all(
            s.speaker_id == layout["side"] and s.timing_source == "native" for s in (left, right)
        ):
            return
        a = max(start, left.start_time + 65)
        b = min(a + 240, right.end_time - 65)
        if b - a < 135:
            return
        segments[i : i + 2] = [
            _estimated(left.text, left.start_time, a, left.speaker_id),
            _estimated(text, a, b, layout["center"]),
            _estimated(right.text, b, right.end_time, right.speaker_id),
        ]
        return


def _insert(segments, proposal, layout, turns):
    a, b = proposal["start"], proposal["end"]
    phrase = proposal["phrase"]
    start, end = phrase[0]["start"], phrase[-1]["end"]
    # Require both actual diarization tracks, not just a noisy channel.
    for host in (layout["side"], layout["center"]):
        if not any(
            t.speaker_id == host
            and min(t.end_ms, end) - max(t.start_ms, start) >= (end - start) * 0.55
            for t in turns.regular_turns
        ):
            return False
    boundaries = [
        i + 1
        for i, w in enumerate(segments[:-1])
        if start - 350 <= w.end_time <= start + 600 and w.text.endswith((".", "!", "?"))
    ]
    if not boundaries:
        return False
    i = min(
        boundaries,
        key=lambda k: (segments[k - 1].end_time > start, abs(segments[k - 1].end_time - start)),
    )
    j = i
    while j < len(segments) and segments[j].start_time < b - 70 and segments[j].end_time <= b + 180:
        j += 1
    if j == i or j - i > 10 or not segments[j - 1].text.endswith((".", "!", "?")):
        return False
    existing = segments[i:j]
    if any(
        s.timing_source != "native" or s.speaker_id not in (layout["side"], layout["center"])
        for s in existing
    ):
        return False

    def anchored(s):
        return any(
            key == _key(s.text) and abs(t - s.start_time) <= 180 for key, t in proposal["center"]
        )

    if (
        not anchored(existing[0])
        or not anchored(existing[-1])
        or sum(map(anchored, existing)) < len(existing) - 1
    ):
        return False
    words = [_key(s.text) for s in segments if a - 1300 <= s.start_time <= b + 1300]
    ids = [_key(w["word"]) for w in phrase]
    if any(words[k : k + len(ids)] == ids for k in range(len(words))):
        return False
    # SRT has one timeline. Serialize only the competing words inside their
    # shared span and mark every changed time as estimated, including children.
    lo = max(segments[i - 1].end_time, start - 220)
    hi = existing[-1].end_time
    ratio = len(phrase) / (len(phrase) + len(existing))
    split = lo + round((hi - lo) * min(0.68, max(0.35, ratio)))
    if (
        split - lo < len(phrase) * 75
        or hi - split < len(existing) * 75
        or abs(lo - start) > 600
        or abs(split - end) > 850
        or abs(split - existing[0].start_time) > 850
    ):
        return False
    added = [(v["word"], v["start"], v["end"]) for v in phrase]
    old = [(s.text, s.start_time, s.end_time) for s in existing]
    replacement = [*_fit(added, lo, split, layout["side"]), *_fit(old, split, hi, layout["center"])]
    if any(w.end_time - w.start_time < 35 for w in replacement):
        return False
    segments[i:j] = replacement
    if (
        i >= 2
        and anchored(segments[i - 1])
        and anchored(segments[i - 2])
        and segments[i - 2].speaker_id == layout["center"]
    ):
        segments[i - 1].set_speaker_id(layout["center"])
    if proposal.get("reply"):
        _insert_reply(segments, proposal["reply"], layout)
    return True


def apply_overlaps(data, proposals, layout, turns):
    if not proposals or not data.is_word_timestamp() or data.coverage_issues:
        return
    import copy

    try:
        updated = copy.deepcopy(data.segments)
        count = sum(_insert(updated, p, layout, turns) for p in proposals)
        if not count or any(s.end_time <= s.start_time for s in updated):
            return
        if any(left.end_time > right.start_time for left, right in zip(updated, updated[1:])):
            return
        data.segments[:] = updated
        data.timing_source = "mixed"
        logger.info("Recovered %d corroborated overlapping phrases", count)
    except Exception:
        logger.warning("Keeping original dialogue after unavailable overlap review", exc_info=True)
