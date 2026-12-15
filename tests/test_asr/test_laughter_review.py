"""A real Nikon gap and lexical counterexamples through the final export gate."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from subforge.core.asr import final_coverage as fc
from subforge.core.asr.asr_data import ASRData, ASRDataSeg
from subforge.core.asr.laughter_review import _classified_ranges, laughter_boundary
from subforge.core.asr.whisperx_asr import _SpeechBackedGap


def read_clip(rows):
    return ASRData(
        [
            ASRDataSeg(word, round(a * 1000), round(b * 1000), timestamp_granularity="word")
            for word, a, b in rows
        ],
        granularity="word",
    )


@pytest.mark.parametrize(
    "fault", [None, "new_word", "missing_left", "ambiguous", "unrelated_warning", "no_classifier"]
)
def test_nikon_two_contexts_required_before_masking(monkeypatch, fault):
    evidence = json.loads(
        (Path(__file__).parents[1] / "fixtures/asr/nikon_laughter.json").read_text()
    )
    start, end = evidence["gap"]
    original = read_clip(evidence["before"])
    original.coverage_issues = [dict(start=start, end=end, reason="final_alignment_gap")]
    original.coverage_issues.append(dict(start=20, end=23, reason="final_export_gap"))
    initial = copy.deepcopy(fc._words(original))
    first, second = [read_clip(words) for words in evidence["decodes"]]
    for clip in (first, second):
        clip.coverage_issues = [
            dict(start=start + 0.14, end=end - 0.56, reason="context_disagreement")
        ]
    if fault == "new_word":
        second.segments.insert(3, ASRDataSeg("No!", 427000, 427240))
    if fault == "missing_left":
        second.segments.pop(2)
    if fault == "ambiguous":
        second.segments += copy.deepcopy(second.segments)
    if fault == "unrelated_warning":
        second.coverage_issues.append(
            dict(start=start + 2, end=start + 2.5, reason="context_disagreement")
        )
    decodes = iter((first, second))
    monkeypatch.setattr(fc, "_decode", lambda *a: next(decodes))
    monkeypatch.setattr(fc, "_save_evidence", lambda records: None)
    gaps = [_SpeechBackedGap(start, end, 3.264, 0.617, True)]
    monkeypatch.setattr(
        fc, "_audit", lambda data, samples: [] if data.confirmed_non_speech_ranges else gaps
    )
    ctx = SimpleNamespace(
        audio_path="original", samples=lambda: np.empty(445 * 16000, dtype=np.int8)
    )
    spans = _classified_ranges(evidence["sound_frames"], start, end)
    assert spans and spans[0]["start"] > start and spans[-1]["end"] < end
    monkeypatch.setattr(fc, "laughter_ranges", lambda *a: [] if fault == "no_classifier" else spans)
    result = fc.repair_final_coverage(
        original, "original", SimpleNamespace(), lambda *a: None, None, ctx
    )
    assert fc._words(result) == initial
    assert result.coverage_issues[-1]["start"] == 20
    assert result.confirmed_non_speech_ranges == (spans if fault is None else [])
    assert len(result.coverage_issues) == (1 if fault is None else 2)


def test_laughter_classifier_cannot_mask_a_speech_dominant_center():
    mixed = [(0, 1, 0.95, 0.02), (0.25, 1, 0.92, 0.90), (0.5, 1, 0.93, 0.04)]
    spans = _classified_ranges(mixed, 10, 12)
    assert spans and all(not (s["start"] <= 10.75 <= s["end"]) for s in spans)
    assert not _classified_ranges(mixed[:1], 10, 12)


def test_changed_numeric_anchor_cannot_excuse_a_gap():
    rows = [(w, i, i + 1) for i, w in enumerate(["at", "f", "5.6", "now", "it", "is"])]
    rows[3:] = [(w, a + 3, b + 3) for w, a, b in rows[3:]]
    original = read_clip(rows)
    decoded = copy.deepcopy(original)
    decoded.segments[2].text = "56"
    assert not laughter_boundary(original, decoded, 3, 6)


@pytest.mark.parametrize("interior_ms", [160, 400])
def test_residual_unexplained_speech_outside_laughter_retains_gap(monkeypatch, interior_ms):
    import sys

    from pydub import AudioSegment

    from subforge.core.asr import laughter_review, whisperx_asr

    ctx = SimpleNamespace(
        audio_segment=lambda: AudioSegment.silent(duration=6000),
        samples=lambda: np.zeros(6000 * 16),
    )
    classifier = SimpleNamespace(
        classify_laughter=lambda path: [(0, 1, 0.95, 0.02), (0.5, 1, 0.95, 0.02)]
    )
    monkeypatch.setitem(sys.modules, "subforge.core.asr.macos_sound", classifier)
    monkeypatch.setattr(laughter_review, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(whisperx_asr, "_detect_speech_in_mlx_gaps", lambda *a, **k: [(200, 1200)])
    assert laughter_review.laughter_ranges(ctx, 0, 5)
    monkeypatch.setattr(
        whisperx_asr,
        "_detect_speech_in_mlx_gaps",
        lambda *a, **k: [(200, 1200), (2700, 2700 + interior_ms)],
    )
    assert not laughter_review.laughter_ranges(ctx, 0, 5)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "speech_in_first",
        "speech_in_second",
        "extra_pre_gap_word",
        "different_ending",
        "repeated_anchor",
        "crosses_boundary",
        "unrelated_issue",
        "no_laughter",
        "residual_speech",
    ],
)
def test_excerpt_checks_two_original_audio_endings_before_masking(monkeypatch, fault):
    evidence = json.loads(
        (Path(__file__).parents[1] / "fixtures/asr/nikon_laughter_excerpt.json").read_text()
    )
    start, end = evidence["gap"]
    gap = _SpeechBackedGap(start, end, 3.024, 0.655, True)
    original = read_clip(evidence["before"])
    decodes = [read_clip(row["words"]) for row in evidence["decodes"]]
    for clip, row in zip(decodes, evidence["decodes"]):
        clip.coverage_issues = row["issues"]
    first, second = decodes
    if fault in {"speech_in_first", "speech_in_second", "extra_pre_gap_word"}:
        clip = first if fault == "speech_in_first" else second
        at = 10300 if fault == "extra_pre_gap_word" else 11200
        clip.segments.insert(4, ASRDataSeg("No!", at, at + 180))
    elif fault == "different_ending":
        second.segments[3].text = "problem."
    elif fault == "repeated_anchor":
        second.segments.extend(copy.deepcopy(second.segments[:3]))
    elif fault == "crosses_boundary":
        second.segments[3].end_time = round(start * 1000) + 90
    elif fault == "unrelated_issue":
        second.coverage_issues.append({"start": 12, "end": 12.3, "reason": "context_disagreement"})
    source_words = fc._words(original)
    monkeypatch.setattr(fc, "_decode", lambda *_: decodes.pop(0))
    monkeypatch.setattr(fc, "_save_evidence", lambda _: None)
    monkeypatch.setattr(
        fc, "laughter_ranges", lambda *_: [] if fault == "no_laughter" else evidence["laughter"]
    )
    monkeypatch.setattr(
        fc,
        "_audit",
        lambda data, _: (
            [gap] if not data.confirmed_non_speech_ranges or fault == "residual_speech" else []
        ),
    )
    context = SimpleNamespace(audio_path="clip", samples=lambda: np.zeros(25289 * 16))
    result = fc.repair_final_coverage(
        original, "clip", SimpleNamespace(), lambda *_: None, None, context
    )
    assert fc._words(result) == source_words
    assert bool(result.coverage_issues) == bool(fault)
    assert result.confirmed_non_speech_ranges == ([] if fault else evidence["laughter"])


@pytest.mark.parametrize("fault", [None, "speech_in_laugh", "different_words", "scored_echo", "no_laughter"])
def test_stretched_echo_hiding_a_line(monkeypatch, fault):
    left = [("we", 10, 10.2), ("said", 10.3, 10.6), ("yes", 11, 11.2)]
    echo = [("take", 17, 18), ("care", 18, 20.1)]
    right = [
        ("take", 20.6, 20.8),
        ("care", 21, 21.3),
        ("with", 21.4, 21.6),
        ("that", 23, 23.2),
        ("large", 23.3, 23.5),
        ("lens", 23.6, 23.9),
    ]
    recovered = [("oh", 15, 15.2), ("that", 15.3, 15.5), ("worked", 15.6, 16)]
    data = read_clip(left + echo + right)
    for s in data.segments:
        s.words[0].timing_source = "forced_alignment"
        if s.start_time < 17000 or s.start_time >= 20600 or fault == "scored_echo":
            s.words[0].confidence = 0.9
    first = read_clip(left + recovered + right)
    other = list(recovered)
    if fault == "speech_in_laugh":
        other.append(("yes", 18.2, 18.5))
    if fault == "different_words":
        other[0] = ("well", 15, 15.2)
    decodes = iter([first, read_clip(left + other + right)])
    spans = [dict(start=17, end=20.2, reason="confirmed_laughter")]
    monkeypatch.setattr(
        fc, "laughter_ranges", lambda *args: [] if fault == "no_laughter" else spans
    )
    monkeypatch.setattr(fc, "_decode", lambda *args: next(decodes))
    monkeypatch.setattr(fc, "_audit", lambda *args: [])
    ctx = SimpleNamespace(audio_path="audio.wav", samples=lambda: bytes(45_000 * 16))
    fc.repair_final_coverage(data, ctx.audio_path, None, lambda *args: None, None, ctx)
    assert [s.text for s in data.segments] == [
        r[0] for r in left + (echo if fault else recovered) + right
    ]
    assert data.confirmed_non_speech_ranges == ([] if fault else spans)
