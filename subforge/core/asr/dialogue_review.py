"""Acoustic checks for short turns missed by exclusive speaker clustering."""

from __future__ import annotations

import logging
from collections import Counter
from math import ceil

from .dialogue_audio import center_share, spatial_host, stereo_clip
from .speaker_verification import _intersects, _runs, _speaker_centroids


def _hosts(segments, regions):
    # A short incidental voice must not compete with either main speaker.
    durations = Counter()
    references = Counter()
    for i, j, label in _runs(segments):
        if not label:
            continue
        a, b = segments[i].start_time, segments[j - 1].end_time
        durations[label] += sum(s.end_time - s.start_time for s in segments[i:j])
        if b - a >= 2000 and not _intersects(a, b, regions):
            references[label] += 1
    main = durations.most_common(3)
    if len(main) < 2 or (len(main) > 2 and main[2][1] > main[1][1] * 0.1):
        return ()
    labels = tuple(label for label, _ in main[:2])
    if any(references[label] < 3 for label in labels):
        return ()
    return labels


def _phrases(segments):
    start = 0
    for i, word in enumerate(segments):
        stop = i + 1
        if (
            word.text.rstrip().endswith((".", "!", "?"))
            or stop == len(segments)
            or segments[stop].start_time - word.end_time >= 800
        ):
            yield start, stop
            start = stop


def _voice_vote(clip, models, hosts, *, min_score=0.17, repeat=True):
    import numpy as np

    if len(clip) < 1600 or not np.isfinite(clip).all() or np.max(np.abs(clip)) < 1e-4:
        return None
    # Padding a 150 ms response with mostly silence biases both models. Match
    # the feature extractor's minimum length without borrowing adjacent speech.
    if repeat and len(clip) < 12000:
        clip = np.tile(clip, (12000 + len(clip) - 1) // len(clip))
    votes = []
    for embed, centers in models:
        vector = embed(clip)
        a, b = (float(np.dot(vector, centers[k])) for k in hosts)
        if not np.isfinite([a, b]).all() or max(a, b) < min_score:
            return None
        votes.append(a - b)
    if len(votes) != 2 or votes[0] * votes[1] <= 0:
        return None
    return hosts[0 if votes[0] > 0 else 1], abs(votes[0]), abs(votes[1])


def _short_turn(turns, a, b, target):
    return any(
        t.speaker_id == target
        and t.end_ms - t.start_ms <= b - a + 550
        and min(t.end_ms, b) - max(t.start_ms, a) >= (b - a) * 0.65
        for t in turns
    )


def _isolated_reply(turns, a, b, block):
    # The legacy smoothing pass sometimes folds both halves of a brief
    # response into the surrounding sentence, despite an exact isolated turn.
    if not 150 <= b - a <= 650 or len(block) > 2:
        return None
    active = [t for t in turns if min(t.end_ms, b) - max(t.start_ms, a) > 50]
    if len(active) == 1:
        turn = active[0]
        if abs(a - turn.start_ms) <= 90 and abs(b - turn.end_ms) <= 90:
            return turn.speaker_id
    return None


def _continuous_voice(block, winner, read_audio, models, hosts):
    """Resolve a fragmented turn only if its two halves independently agree."""
    start, stop = block[0].start_time, block[-1].end_time
    mid = (start + stop) // 2
    for lo, hi in ((start, mid), (mid, stop)):
        vote = _voice_vote(read_audio(lo, hi), models, hosts)
        if not vote or vote[0] != winner or min(vote[1:]) < 0.045:
            return False
    return True


def _stereo_reply(clip, a, b, models, hosts, current, stereo):
    """Break an inconclusive vote without using audio outside the reply."""
    import numpy as np
    from scipy.signal import butter, sosfilt

    source, layout = stereo
    if {layout["side"], layout["center"]} != set(hosts):
        return None
    # Trim uncertain word edges when there is enough speech. For very short
    # vowels keep every sample and suppress low-frequency background noise.
    if b - a >= 500:
        edge = ceil((b - a) * 0.05) * 16
        probe = clip[edge:-edge]
    else:
        highpass = butter(3, 150, btype="highpass", fs=16000, output="sos")
        probe = np.asarray(sosfilt(highpass, clip), dtype=np.float32)
    vote = _voice_vote(probe, models, hosts)
    if not vote or vote[0] == current or vote[1] < 0.10 or vote[2] < 0.06:
        return None
    winner = vote[0]
    audio = stereo_clip(source, a, b, clip)
    if audio is None:
        return None
    # A loud adjacent syllable must not decide the spatial match.
    margin = len(audio) // 8
    for view in (audio, audio[margin:-margin]):
        if spatial_host(center_share(view), layout) != winner:
            return None
    # A single channel may be weak. Require corroboration on at least one
    # untouched channel and veto any consensus for the original speaker.
    confirmed = False
    for channel in audio.T:
        other = _voice_vote(channel, models, hosts, min_score=0.05)
        if other and other[0] != winner:
            return None
        if other and other[1] >= 0.07 and other[2] >= 0.05:
            confirmed = True
    return winner if confirmed else None


def review_dialogue(data, read_audio, embeddings, regions, turns, *, stereo=None):
    """Verify missed dialogue turns without using an alternating-speaker prior."""
    segments = data.segments
    hosts = _hosts(segments, regions)
    if not hosts or not all(embeddings):
        return 0
    models = [
        (embed, _speaker_centroids(segments, read_audio, embed, regions, robust=True))
        for embed in embeddings
    ]
    if not all(set(hosts) <= centers.keys() for _, centers in models):
        return 0

    changes = []
    checked = 0
    rechecks = 0
    for i, j in _phrases(segments):
        block = segments[i:j]
        a, b = block[0].start_time, block[-1].end_time
        labels = {s.speaker_id for s in block}
        if not labels.issubset(hosts) or any(s.timing_source != "native" for s in block):
            continue
        runs = _runs(block)
        # An initial cluster can be assigned before the second voice has
        # appeared. Only revisit a split inside an incomplete opening clause.
        opening = (
            i == 0
            and len(runs) == 2
            and b - a <= 9000
            and block[runs[0][1] - 1].text.lower() in {"with", "of", "from", "the", "to"}
        )
        if b - a < 120 or (not opening and (b - a > 2200 or len(block) > 9)):
            continue
        left = segments[i - 1].speaker_id if i else None
        right = segments[j].speaker_id if j < len(segments) else None
        # Never merge an isolated reply back into the surrounding voice.
        if not labels.intersection((left, right)):
            continue
        overlap = _intersects(a, b, regions)
        if overlap and (len(block) > 3 or b - a > 800):
            continue
        if checked >= 384:
            break
        checked += 1
        pad = min(160, max(0, (800 - (b - a)) // 2)) if b - a < 600 else 0
        lo = max(a - pad, segments[i - 1].end_time if i else 0)
        hi = min(b + pad, segments[j].start_time if j < len(segments) else b)
        vote = _voice_vote(read_audio(lo, hi), models, hosts, min_score=0.05 if overlap else 0.17)
        if overlap and not vote:
            vote = _voice_vote(read_audio(a, b), models, hosts, min_score=0.08, repeat=False)
        if not vote and not overlap and 120 <= b - a <= 350 and left == right:
            retry = _voice_vote(read_audio(a, b), models, hosts)
            if retry and retry[1] >= 0.15 and retry[2] >= 0.09:
                vote = retry
        if not vote:
            reply = _isolated_reply(turns, a, b, block)
            if not overlap and reply in hosts and reply not in labels and left == right:
                changes.append((i, j, reply))
            elif (
                stereo
                and rechecks < 32
                and not overlap
                and i > 0
                and j < len(segments)
                and left == right
                and labels == {left}
                and b - a <= 900
                and len(block) <= 4
                and 0 <= a - segments[i - 1].end_time <= 400
                and 0 <= segments[j].start_time - b <= 400
            ):
                rechecks += 1
                try:
                    target = _stereo_reply(read_audio(a, b), a, b, models, hosts, left, stereo)
                except Exception:
                    # Failure of the optional decoder must not lose pending changes.
                    logging.getLogger(__name__).warning("Skipping stereo reply", exc_info=True)
                    stereo = None
                    continue
                if target:
                    changes.append((i, j, target))
            continue
        winner, primary, second = vote
        if labels == {winner}:
            continue
        supported = _short_turn(turns, a, b, winner)
        if overlap and not supported:
            continue
        if supported:
            if primary < 0.07 or second < 0.05:
                continue
        elif not ((primary >= 0.10 and second >= 0.06) or (primary >= 0.075 and second >= 0.15)):
            continue
        if len(labels) > 1:
            # A majority voice is insufficient to relabel a second voice.
            # Check the part that would move independently.
            if opening or len(runs) > 2:
                if min(primary, second) < 0.15 or not _continuous_voice(
                    block, winner, read_audio, models, hosts
                ):
                    continue
            abrupt = any(
                w.text.endswith((",", ":", ";")) or following.start_time - w.end_time > 120
                for w, following in zip(block, block[1:])
            )
            for first, last, label in runs:
                if label == winner and not opening:
                    continue
                start, end = block[first].start_time, block[last - 1].end_time
                other = _voice_vote(read_audio(start, end), models, hosts)
                if end - start >= 250 and other and other[0] == winner and min(other[1:]) >= 0.04:
                    continue
                if (
                    not opening
                    and not abrupt
                    and end - start < 450
                    and min(primary, second) >= 0.15
                    and not (other and other[0] != winner and min(other[1:]) >= 0.10)
                    and _continuous_voice(block, winner, read_audio, models, hosts)
                ):
                    continue
                break
            else:
                changes.append((i, j, winner))
            continue
        changes.append((i, j, winner))

    for i, j, label in changes:
        for segment in segments[i:j]:
            segment.set_speaker_id(label)
    return len(changes)
