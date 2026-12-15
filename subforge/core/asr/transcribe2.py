"""Local Cohere Transcribe 2. Metal is initialized only inside the MLX worker."""

from __future__ import annotations

import logging
import math
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from . import transcribe2_model as model
from .asr_data import ASRData, ASRDataSeg
from .whisperx_asr import (
    MLXWorker,
    _prepare_mlx_model_path,
    is_valid_mlx_model_dir,
    resolve_mlx_model,
)

logger = logging.getLogger(__name__)


def local_reviewer(directory: Path, configured: str = "") -> str:
    """Never fetch an unconfigured Whisper model during a local review."""
    for value in dict.fromkeys([configured or "large-v3", "large-v3"]):
        path = Path(resolve_mlx_model(value, directory)).expanduser()
        if is_valid_mlx_model_dir(path):
            import json

            try:
                config = json.loads((path / "config.json").read_text(encoding="utf-8"))
                if config.get("n_mels") == 128 and config.get("n_text_layer") == 32:
                    return str(path.absolute())
            except (ValueError, OSError, AttributeError):
                continue
    return ""


def _data(payload, language: str) -> ASRData:
    """Keep native punctuation and word boundaries, including decimal units."""
    segments = []
    for item in payload["words"]:
        start = round(float(item["start"]) * 1000)
        end = round(float(item["end"]) * 1000)
        text = item["word"].strip()
        if text:
            segments.append(
                ASRDataSeg(
                    text,
                    max(0, start),
                    max(1, start + 1, end),
                    timestamp_granularity="word",
                    timing_source="estimated" if item.get("estimated") else "native",
                    language_code="" if language == "auto" else language,
                )
            )
    data = ASRData(segments)
    data.coverage_issues = list(payload.get("coverage_issues") or [])
    return data


class Transcribe2ASR(MLXWorker):
    def __init__(self, audio_path, config, segment_callback=None, *, review=True):
        self.audio = audio_path
        self.language = (config.transcribe_language or "auto").lower()
        self.cancel_event = config.cancel_event
        self.segment_callback = segment_callback
        self.folder = Path(config.faster_whisper_model_dir or "").expanduser()
        self.path = self.folder / model.MODEL_ID
        # A final-coverage probe also has no reviewer path. It must not launch
        # another round of short-gap searches inside that probe.
        self.review_short_gaps = review
        self.dialogue_candidates: list[dict] = []
        self.reviewer = local_reviewer(self.folder, config.whisperx_model or "") if review else ""

    def run(self, callback=None):
        if not model.supported():
            raise RuntimeError("Transcribe 2 需要 Apple Silicon Mac 和 Python 3.11 或更高版本")
        if self.language not in ("auto", *model.LANGUAGES):
            raise ValueError("Transcribe 2 不支持当前语言，请改用 WhisperX 或选择支持的语言")
        callback = callback or (lambda *_: None)
        callback(2, "正在校验 Transcribe 2 模型…")
        if not model.ready(self.path):
            raise RuntimeError("Transcribe 2 模型缺失或校验失败，请在识别模型中下载或修复")
        callback(6, "正在加载 Transcribe 2…")
        payload = self._run_mlx_process(
            self.audio,
            str(self.path),
            callback,
            transcribe2=True,
            reviewer=self.reviewer,
            review_short_gaps=self.review_short_gaps,
        )
        data = _data(payload, self.language)
        self.dialogue_candidates = payload.get("dialogue_candidates", [])
        if self.segment_callback and data.segments:
            self.segment_callback(data)
        logger.info(
            "Transcribe 2 native timeline: %d words, review: %s",
            len(data.segments),
            payload.get("review"),
        )
        return data


class _ChunkProgress:
    """MLX Audio emits one verbose line per completed 30–35 second block."""

    def __init__(self, duration):
        self.count = 0
        self.blocks = max(1, math.ceil(duration / 32.5))
        self.output = sys.stdout

    def write(self, message):
        if message == "\n":
            self.count += 1
            percent = 7 + min(70, int(70 * self.count / self.blocks))
            print(
                f"SUBFORGE_T2_PROGRESS {percent} Transcribe 2 正在识别原声 · 第 {self.count} 段",
                file=self.output,
                flush=True,
            )
        return len(message)

    def flush(self):
        self.output.flush()


def _timeline(result, duration):
    words = [
        dict(word=w["word"], start=w["start"], end=w["end"])
        for seg in result.segments
        for w in seg.get("words", [])
    ]
    # The aligner reports omitted tail tokens by global index. Do not silently
    # lose them. Keep the text, mark estimated times, and request review.
    issues = []
    missing = sorted(result.unaligned_words or [], key=lambda w: w["index"])
    pos = folded = 0
    while pos < len(missing):
        first = int(missing[pos]["index"])
        index = min(len(words), max(0, first - folded))
        start = words[index - 1]["end"] if index else 0
        stop = min(duration, words[index]["start"]) if index < len(words) else duration
        count = 1
        while pos + count < len(missing) and int(missing[pos + count]["index"]) == first + count:
            count += 1
        tokens = [item["text"].strip() for item in missing[pos:pos + count]]
        pos += count
        if round(stop * 1000) - round(start * 1000) < count and words:
            # No representable slot. Preserve the identified text in the
            # recovery cue without moving a native boundary beyond the media.
            anchor = words[index - 1] if index else words[0]
            start, stop = anchor["start"], min(duration, anchor["end"])
            parts = [anchor["word"].strip(), *tokens] if index else [*tokens, anchor["word"].strip()]
            anchor.update(word=" ".join(parts), estimated=True)
            folded += count
        else:
            span = (stop - start) / count
            words[index:index] = [
                dict(word=text, start=start + j * span, end=stop if j == count-1 else start + (j + 1) * span, estimated=True)
                for j, text in enumerate(tokens)
            ]
        issues.append(dict(start=start, end=stop, reason="unaligned_words", index=first, words=tokens))
    if result.text.strip() and not words:
        raise RuntimeError("Transcribe 2 未生成逐词时间，请检查模型文件或使用 WhisperX")
    return words, issues


def _publish_preview(segments):
    """Show the primary transcript while the local review is still running."""

    def stamp(seconds):
        minutes, ms = divmod(round(seconds * 1000), 60000)
        return f"{minutes // 60:02}:{minutes % 60:02}:{ms // 1000:02}.{ms % 1000:03}"

    for segment in segments:
        timed = segment.get("words")
        if timed and segment.get("text"):
            start, end = timed[0]["start"], timed[-1]["end"]
            text = " ".join(segment["text"].splitlines())
            print(f"[{stamp(start)} --> {stamp(end)}] {text}", flush=True)


def _source_samples(audio):
    """Preserve the existing mono PCM input without importing a second ASR runtime."""
    import numpy as np

    pcm = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(audio),
            "-threads",
            "0",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-",
        ],
        capture_output=True,
    )
    if pcm.returncode:
        raise RuntimeError(f"无法读取转录原声。{pcm.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(pcm.stdout, dtype="<i2").astype(np.float32) / 32768.0


def decode_worker(request):
    import mlx.core as mx
    from mlx_audio.stt import load

    path = request["model"]
    language = request.get("language") or "auto"
    samples = _source_samples(request["audio"])
    duration = len(samples) / 16000
    network: Any = load(path)
    mx.random.seed(42)
    review = request.get("review_short_gaps", True) and language in {"en", "auto"}
    options = dict(
        sample_rate=16000,
        language=language,
        transcript_mode="verbatim",
        word_timestamps=True,
        verbose=True,
    )
    scores = []
    with redirect_stdout(_ChunkProgress(duration)):
        if review:
            from .transcribe2_confidence import generate_scored

            result, scores = generate_scored(network, samples, **options)
        else:
            result = network.generate(samples, **options)
    words, issues = _timeline(result, duration)
    if request.get("preview"):
        _publish_preview(result.segments)
    del result
    from .transcribe2_review import review_short_gaps, trim_silent_tails

    stats = {}
    try:
        stats["trimmed"] = trim_silent_tails(samples, words)
    except Exception as exc:
        stats["timing_error"] = str(exc)[:300]
    reviewer = request.get("reviewer")
    review = review and words and not issues
    if review and scores:
        try:
            from .transcribe2_correction import review_low_confidence

            words, stats["corrections"] = review_low_confidence(
                samples, words, scores, network, language
            )
        except Exception as exc:
            stats["correction_error"] = str(exc)[:300]
    if review and not reviewer:
        # Reuse the primary network until all local views have been compared.
        # A failed optional review must leave the first pass intact.
        try:
            from .transcribe2_self_review import review_native_gaps

            words, details = review_native_gaps(samples, words, network, language)
            stats.update(details)
        except Exception as exc:
            stats["error"] = str(exc)[:300]
    dialogue = []
    if review and request.get("dialogue"):
        try:
            from .dialogue_overlap import review_overlaps

            dialogue = review_overlaps(
                samples,
                words,
                network,
                language,
                request["dialogue"],
                progress=78 if reviewer else 97,
            )
            stats["overlap_candidates"] = len(dialogue)
        except Exception as exc:
            stats["overlap_error"] = str(exc)[:300]
    del network
    mx.clear_cache()
    if review and reviewer:
        from tempfile import TemporaryDirectory

        try:
            with TemporaryDirectory(prefix="transcribe2-review-") as tmp:
                path = _prepare_mlx_model_path(reviewer, Path(tmp))
                words, details = review_short_gaps(samples, words, path, language)
                stats.update(details)
        except Exception as exc:
            # A failed optional second opinion must not erase a full transcript.
            stats["error"] = str(exc)[:300]
    print("SUBFORGE_T2_PROGRESS 99 正在整理逐词时间…", flush=True)
    payload = {"words": words, "coverage_issues": issues, "review": stats}
    if dialogue:
        payload["dialogue_candidates"] = dialogue
    return payload
