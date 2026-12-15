"""Keep a brief device prompt distinct from the hosts' conversational replies."""

from __future__ import annotations

import logging
import re
from statistics import median

from .dialogue_audio import center_share, spatial_host, stereo_clip
from .dialogue_review import _phrases
from .transcribe2_review import _key

# Only use recognisable complete prompts to identify an existing incidental
# cluster. Never create a third voice from words alone, or rename that cluster.
_PROMPT = re.compile(
    r"^(?:sorry |im sorry )?(?:i (?:didnt|couldnt|did not|could not) "
    r"(?:get|catch|understand|hear) (?:that|you)|please (?:repeat|say) (?:that|your command)"
    r"|(?:turn|keep) (?:left|right) (?:in|onto|at) .+|you have (?:arrived at|reached) .+)$"
)
_RESPONSES = {"yeah", "yes", "yep", "okay", "right", "uhhuh", "mhm", "mmhmm"}


def _pitch(samples, *, fine=False):
    """Median periodicity of voiced frames after suppressing low road rumble."""
    import numpy as np
    from scipy.signal import butter, find_peaks, sosfilt

    filtered = np.asarray(
        sosfilt(butter(3, [165, 3000], btype="bandpass", fs=16000, output="sos"), samples)
    )
    pitches = []
    for offset in range(0, len(filtered) - 768, 80 if fine else 160):
        frame = filtered[offset : offset + 768]
        frame = frame - frame.mean()
        if np.std(frame) < 0.004:
            continue
        corr = np.correlate(frame, frame, "full")[767:] / np.dot(frame, frame)
        peaks = find_peaks(corr[:240], height=0.45)[0]
        peaks = peaks[peaks >= 42]
        if len(peaks):
            pitches.append(16000 / peaks[np.argmax(corr[peaks])])
    return median(pitches) if len(pitches) >= (6 if fine else 5) else None


def _short_pitch(clip, stereo):
    # A short vowel can straddle the 10 ms frame grid. Stay inside the word
    # and require the denser estimates on both channels and the mix to agree.
    estimates = []
    for track in (clip, *stereo.T):
        freq = _pitch(track, fine=True)
        if not freq:
            return None
        estimates.append(freq)
    if min(estimates) < 0.92 * max(estimates):
        return None
    return median(estimates)


def _proposals(segments, read, source, layout, overlaps):
    from .speaker_verification import _intersects

    main = {layout["side"], layout["center"]}
    prompts = []
    replies = []
    for i, j in _phrases(segments):
        block = segments[i:j]
        speaker = block[0].speaker_id
        if not speaker or speaker in main or any(s.speaker_id != speaker for s in block):
            continue
        a, b = block[0].start_time, block[-1].end_time
        if _intersects(a, b, overlaps):
            continue
        keys = [_key(s.text) for s in block]
        if 1000 <= b - a <= 6500 and _PROMPT.fullmatch(" ".join(keys)):
            pitch = _pitch(read(a, b))
            if pitch:
                prompts.append((speaker, keys[0], a, b, pitch))
        elif len(block) == 1 and 200 <= b - a <= 750 and block[0].timing_source == "native":
            replies.append(block[0])

    for reply in replies:
        start, end, key = reply.start_time, reply.end_time, _key(reply.text)
        for speaker, first, a, b, pitch in prompts:
            if reply.speaker_id != speaker or not (
                0 <= a - end <= 45000 or 0 <= start - b <= 45000
            ):
                continue
            if key not in _RESPONSES and not (key == first and 500 <= start - b <= 4000):
                continue
            clip = read(start, end)
            stereo = stereo_clip(source, start, end, clip)
            if stereo is None:
                continue
            freq = _pitch(clip) or _short_pitch(clip, stereo)
            if not freq or min(freq, pitch) / max(freq, pitch) > 0.84:
                continue
            # Neither a different pitch alone nor a conversational word alone
            # is sufficient. Demand a close match to one host's spatial profile.
            host = spatial_host(center_share(stereo), layout)
            if host:
                yield reply, host
            break


def verify_incidental(data, source, audio_path, layout, turns):
    import soundfile as sf

    if len({s.speaker_id for s in data.segments if s.speaker_id}) != 3:
        return
    try:
        with sf.SoundFile(audio_path) as audio:

            def read(a, b):
                audio.seek(a * 16)
                return audio.read((b - a) * 16, dtype="float32")

            changes = list(_proposals(data.segments, read, source, layout, turns.overlap_regions))
        for word, speaker in changes:
            word.set_speaker_id(speaker)
        logging.getLogger(__name__).info("Reattributed %d nearby responses", len(changes))
    except Exception:
        logging.getLogger(__name__).warning("Skipping incidental voice verification", exc_info=True)
