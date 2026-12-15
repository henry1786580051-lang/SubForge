"""Recover missing word evidence only at existing English speech-unit breaks."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path

from subforge.core.asr.asr_data import ASRData, ASRDataSeg, ASRWord
from subforge.core.split.boundary import MAX_RELOCATABLE_GAP_MS
from subforge.core.split.syntax_units import speech_unit_at_seam

logger = logging.getLogger(__name__)


def matching_media(subtitle: str, media: str | None) -> bool:
    """Accept numbered automatic outputs only when their source stem matches."""
    if not media:
        return False
    stem = Path(subtitle).stem
    target = Path(media).stem
    while stem:
        if stem == target:
            return True
        shorter = re.sub(r"(?:_(?:processed|recovery)| \([0-9]+\))$", "", stem)
        if shorter == stem:
            return False
        stem = shorter
    return False


def broken_units(data: ASRData) -> list[int]:
    """One-based left cue numbers, never across speaker or language changes."""
    return [
        i for i, (left, right) in enumerate(zip(data.segments, data.segments[1:]), 1)
        if not (left.speaker_id and right.speaker_id and left.speaker_id != right.speaker_id)
        and left.language_code in ("en", "") and right.language_code in ("en", "")
        and 0 <= right.start_time - left.end_time <= MAX_RELOCATABLE_GAP_MS
        and speech_unit_at_seam(left.text, right.text)
    ]


def _verified_words(cue: ASRDataSeg, aligned: list[dict]) -> list[ASRWord]:
    """Every word must be independently timed in the original cue, in order."""
    if not aligned or [str(w.get("word", "")).strip() for w in aligned] != cue.text.split():
        return []
    words = []
    previous = cue.start_time
    for item in aligned:
        if any(item.get(key) is None for key in ("start", "end", "score")):
            return []
        score = float(item["score"])
        start = cue.start_time + round(float(item["start"]) * 1000)
        end = cue.start_time + round(float(item["end"]) * 1000)
        if not (previous <= start < end <= cue.end_time and math.isfinite(score) and score >= 0.35):
            return []
        words.append(ASRWord(item["word"].strip(), start, end, cue.speaker_id,
                             alignment_score=score, timing_source="forced_alignment", language_code="en"))
        previous = end
    return words


def recover_source_timing(data: ASRData, media: str, models: Path, cancelled) -> int:
    """Use only the installed alignment model. No transcription or downloads."""
    if data.is_word_timestamp():
        return 0
    candidates = sorted({j for i in broken_units(data) for j in (i - 1, i)})
    cues = [data.segments[j] for j in candidates if not data.segments[j].words
            and 0 < data.segments[j].end_time - data.segments[j].start_time <= 12000]
    if not cues:
        return 0
    from subforge.core.asr.alignment_models import DEFAULT_EN_ALIGNMENT, is_alignment_model_ready

    if not is_alignment_model_ready(DEFAULT_EN_ALIGNMENT, models):
        return 0
    from subforge.core.asr.quantity_review import read_source_window
    from subforge.core.asr.whisperx_asr import (
        WhisperXASR,
        _install_offline_sentence_tokenizer,
        install_whisperx_runtime_stubs,
    )

    install_whisperx_runtime_stubs()
    import whisperx.alignment as alignment

    _install_offline_sentence_tokenizer(alignment)
    aligner = WhisperXASR(b"", model_dir=str(models), align_model=DEFAULT_EN_ALIGNMENT.model_name)
    count = 0
    for cue in cues:
        if cancelled():
            break
        try:
            audio = read_source_window(media, cue.start_time * 16, cue.end_time * 16, 16000)
            request = {"segments": [{"text": cue.text, "start": 0, "end": len(audio) / 16000}]}
            aligned = aligner._align_result(request, audio.copy(), "en", lambda *_: None, alignment)
            words = _verified_words(cue, aligned.get("word_segments", []))
        except (ValueError, OSError, RuntimeError) as exc:
            logger.warning("Source cue at %d ms left for review: %s", cue.start_time, exc)
            continue
        if words:
            cue.words = words
            cue.timing_source = "forced_alignment"
            cue.timestamp_granularity = "sentence"
            cue.language_code = "en"
            count += 1
    return count
