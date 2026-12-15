"""Read short stereo excerpts without changing the mono ASR clock."""

from __future__ import annotations

import subprocess
from pathlib import Path
from statistics import median


def stereo_clip(source, start_ms, end_ms, mono):
    import numpy as np

    if not source or not Path(source).is_file() or not 100 <= end_ms - start_ms <= 7000:
        return None
    pcm = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            str(start_ms / 1000),
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-t",
            str((end_ms - start_ms) / 1000),
            "-ar",
            "16000",
            "-ac",
            "2",
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
        timeout=12,
    )
    if pcm.returncode or not pcm.stdout or len(pcm.stdout) % 4:
        return None
    audio = np.frombuffer(pcm.stdout, dtype="<i2").reshape(-1, 2).astype("float32") / 32768
    if abs(len(mono) - len(audio)) > 16:
        return None
    n = min(len(mono), len(audio))
    mid = audio[:n].mean(axis=1)
    if not n or np.std(mid) < 1e-4 or np.std(mono[:n]) < 1e-4:
        return None
    # Reject dual mono, unrelated tracks and inaccurate container seeks.
    if np.std(audio[:, 0] - audio[:, 1]) < 0.015 * np.std(mid):
        return None
    if not np.corrcoef(mid, mono[:n])[0, 1] >= 0.94:
        return None
    return audio


def center_share(stereo):
    """Speech-band energy concentrated at the stereo center."""
    import numpy as np
    from scipy.signal import stft

    freq, _, (left, right) = stft(stereo.T, 16000, nperseg=512, noverlap=384)
    band = (freq >= 700) & (freq <= 5000)
    side = np.abs(left[band] - right[band]) ** 2
    energy = np.abs(left[band] + right[band]) ** 2 + side
    return float(np.average(1 / (1 + 25 * side / (energy + 1e-10)), weights=energy**0.65 + 1e-10))


def spatial_host(focus, layout):
    """Only accept energy close to one of this recording's two host profiles."""
    tolerance = 0.28 * (layout["high"] - layout["low"])
    if abs(focus - layout["low"]) < tolerance:
        return layout["side"]
    if abs(focus - layout["high"]) < tolerance:
        return layout["center"]
    return None


def stereo_layout(source, turns, read_audio):
    """Calibrate on this recording. Never assume which microphone is closer."""
    from collections import Counter

    from .speaker_verification import _intersects

    durations = Counter()
    for turn in turns:
        durations[turn.speaker_id] += turn.end_ms - turn.start_ms
    main = durations.most_common(3)
    if len(main) < 2 or (len(main) > 2 and main[2][1] > main[1][1] * 0.10):
        return None
    profiles = {}
    for speaker, _ in main[:2]:
        clean = [
            t
            for t in turns
            if t.speaker_id == speaker
            and t.end_ms - t.start_ms >= 2200
            and not _intersects(t.start_ms, t.end_ms, turns.overlap_regions)
        ]
        if len(clean) < 5:
            return None
        scores = []
        count = min(12, len(clean))
        for i in range(count):
            t = clean[(2 * i + 1) * len(clean) // (2 * count)]
            middle = (t.start_ms + t.end_ms) // 2
            lo, hi = middle - 900, middle + 900
            audio = stereo_clip(source, lo, hi, read_audio(lo, hi))
            if audio is None:
                return None
            scores.append(center_share(audio))
        profiles[speaker] = sorted(scores)
    side, center = sorted(profiles, key=lambda key: median(profiles[key]))
    low, high = profiles[side], profiles[center]
    if median(high) - median(low) < 0.12 or low[3 * len(low) // 4] >= high[len(high) // 4]:
        return None
    return {"center": center, "side": side, "low": median(low), "high": median(high)}


def separated_views(stereo):
    """Difference signal and a soft mask suppressing off-center energy."""
    import numpy as np
    from scipy.signal import istft, stft

    left, right = stereo.T
    side = left - right
    x = stft((left + right) / 2, fs=16000, nperseg=512, noverlap=384)[-1]
    y = stft(side / 2, fs=16000, nperseg=512, noverlap=384)[-1]
    mask = np.abs(x) ** 2 / (np.abs(x) ** 2 + 25 * np.abs(y) ** 2 + 1e-10)
    center = istft(x * mask, fs=16000, nperseg=512, noverlap=384)[1][: len(stereo)]
    return side, center


def calibrate(source, audio_path, turns):
    """Unusable channel separation must not prevent ordinary diarization."""
    import logging

    import soundfile as sf

    try:
        with sf.SoundFile(audio_path) as audio:
            if audio.samplerate != 16000 or audio.channels != 1:
                return None

            def read(lo, hi):
                audio.seek(lo * 16)
                return audio.read((hi - lo) * 16, dtype="float32")

            return stereo_layout(source, turns, read)
    except Exception:
        logging.getLogger(__name__).warning("Skipping stereo verification", exc_info=True)
        return None
