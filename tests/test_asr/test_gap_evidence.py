import copy
from types import SimpleNamespace

import pytest

from subforge.core.asr import whisperx_asr as mlx
from subforge.core.asr.gap_evidence import confirm_non_speech_gap
from subforge.core.asr.speech_gap_repair import subtract_non_speech_ranges


def source_segments():
    return [
        {"text": "It is quite hot.", "start": 6.0, "end": 10.0},
        {"text": "Does it chime forever?", "start": 18.0, "end": 22.0},
    ]


def decode(offset=0.0):
    words = [
        {"word": " quite", "start": 9.0 - offset, "end": 9.5 - offset},
        {"word": " hot.", "start": 9.5 - offset, "end": 10.0 - offset},
        {"word": " Does", "start": 18.0 - offset, "end": 18.3 - offset},
        {"word": " it", "start": 18.3 - offset, "end": 18.5 - offset},
    ]
    return {"segments": [{"text": "quite hot. Does it", "words": words,
                          "start": 9.0 - offset, "end": 18.5 - offset,
                          "avg_logprob": -0.1, "no_speech_prob": 0.05}]}


def contexts():
    return [(8.0, 20.0, decode(8)), (0.0, 30.0, decode())]


def confirm(probes=None, speech=None, segments=None):
    return confirm_non_speech_gap(
        10, 18, segments or source_segments(), contexts() if probes is None else probes,
        lambda s: s.get("avg_logprob", 0) > -1, lambda *_: speech or [],
    )


def test_two_anchored_decodes_and_independent_silence_confirm_only_the_interior():
    quiet = confirm(speech=[(0, 200)])
    assert quiet["start"] == pytest.approx(10.28)
    assert quiet["end"] == pytest.approx(17.92)
    assert quiet["secondary_speech_seconds"] == 0.2


@pytest.mark.parametrize("fault", [
    "empty", "one_context", "same_context", "extra_word", "missing_left",
    "missing_right", "left_drift", "right_drift", "no_word_times", "low_confidence",
    "low_confidence_middle", "reordered_times", "invalid_word_times", "missing_word_payload",
])
def test_uncertain_decodes_cannot_clear_a_speech_gap(fault):
    probes = contexts()
    words = probes[0][2]["segments"][0]["words"]
    if fault == "empty":
        probes = []
    elif fault == "one_context":
        probes = probes[:1]
    elif fault == "same_context":
        probes = [probes[0], copy.deepcopy(probes[0])]
    elif fault == "extra_word":
        words.insert(2, {"word": " missing", "start": 4, "end": 5})
    elif fault == "missing_left":
        del words[:2]
    elif fault == "missing_right":
        del words[2:]
    elif fault == "left_drift":
        words[1]["end"] = 0.9
    elif fault == "right_drift":
        words[2]["start"] = 11.0
    elif fault == "no_word_times":
        del probes[0][2]["segments"][0]["words"]
    elif fault == "low_confidence":
        probes[0][2]["segments"][0]["avg_logprob"] = -2
    elif fault == "low_confidence_middle":
        probes[0][2]["segments"].append({"text": "uncertain words", "avg_logprob": -2})
    elif fault == "reordered_times":
        words[0]["start"] = 2.5
    elif fault == "invalid_word_times":
        probes[0][2]["segments"][0]["text"] = "quite hot. missing Does it"
        words.insert(2, {"word": " missing", "start": float("nan"), "end": 5})
    elif fault == "missing_word_payload":
        probes[0][2]["segments"][0]["text"] = "quite hot. missing Does it"
    assert confirm(probes=probes) is None


@pytest.mark.parametrize("speech", [[(1000, 6000)], [(3000, 3200)], [(0, 200), (7800, 8000)]])
def test_real_or_interior_speech_keeps_the_existing_coverage_gate(speech):
    assert confirm(speech=speech) is None


@pytest.mark.parametrize("segments", [source_segments()[:1], source_segments()[1:],
    [{"text": "hot", "start": 9, "end": 10}, source_segments()[1]]])
def test_both_sufficient_source_anchors_are_required(segments):
    assert confirm(segments=segments) is None


def test_non_speech_subtraction_retains_other_speech_in_the_same_gap():
    assert subtract_non_speech_ranges(
        [(1000, 10000)], [{"start": 2, "end": 4}, {"start": 6, "end": 8}],
    ) == [(1000, 2000), (4000, 6000), (8000, 10000)]


def test_invalid_exclusions_cannot_hide_speech():
    assert subtract_non_speech_ranges([(0, 10000)], [
        {"start": float("nan"), "end": 9}, {"start": 9, "end": 1}, {"end": 10},
    ]) == [(0, 10000)]


@pytest.mark.parametrize("detector,secondary", [
    ("ten-vad", []), ("ten-vad", [(1000, 6000)]),
    ("ten-vad", RuntimeError("secondary unavailable")), ("silero-vad", []),
])
def test_recovery_resolves_only_independently_verified_non_speech(monkeypatch, detector, secondary):
    original = {"segments": source_segments(), "language": "en"}
    calls = []

    def transcribe(clip):
        calls.append(clip)
        return decode(clip[0] / 10)

    def vad(*args, **kwargs):
        if isinstance(secondary, Exception):
            raise secondary
        return secondary

    monkeypatch.setattr("subforge.core.asr.silero_vad.run_vad_inference", vad)
    result = mlx._recover_mlx_speech_gaps(
        original, list(range(300)), 10, [(10000, 18000)], transcribe,
        speech_detector=detector,
    )
    assert len(calls) == 2
    assert result["segments"] == original["segments"]
    if detector == "ten-vad" and secondary == []:
        assert len(result["confirmed_non_speech_ranges"]) == 1
        assert not result.get("unresolved_speech_gaps")
    else:
        assert result["unresolved_speech_gaps"][0]["speech_seconds"] == 8
        assert not result.get("confirmed_non_speech_ranges")


def test_aligned_audit_excludes_only_the_verified_noise_interval(monkeypatch):
    monkeypatch.setattr(mlx, "_detect_speech_in_mlx_gaps", lambda *a, **k: [(10000, 18000), (25000, 31000)])
    aligned = {"segments": [{"words": [
        {"word": "before", "start": 0, "end": 10},
        {"word": "between", "start": 18, "end": 25},
        {"word": "after", "start": 31, "end": 35},
    ]}], "confirmed_non_speech_ranges": [{"start": 10.08, "end": 17.92}]}
    gaps = mlx._audit_aligned_speech_coverage(aligned, list(range(350)), 10)
    assert [(g.start, g.end) for g in gaps] == [(25, 31)]


@pytest.mark.parametrize("ten_available,ten_fails,expected", [
    (True, False, "ten-vad"), (True, True, "silero-vad"), (False, False, "silero-vad"),
])
def test_detector_provenance_survives_fallback(monkeypatch, ten_available, ten_fails, expected):
    from subforge.core.asr import silero_vad, ten_vad

    monkeypatch.setattr(ten_vad, "is_available", lambda: ten_available)
    def ten(*a, **k):
        if ten_fails:
            raise RuntimeError("TEN unavailable")
        return [(0, 1000)]
    monkeypatch.setattr(ten_vad, "run_vad_inference", ten)
    monkeypatch.setattr(silero_vad, "run_vad_inference", lambda *a, **k: [(0, 1000)])
    provenance = {}
    mlx._detect_speech_in_mlx_gaps(list(range(100)), 10, [(1, 2)], detector=provenance)
    assert provenance == {"backend": expected}


def test_verified_intervals_survive_asr_conversion_cache_and_chunk_offsets(monkeypatch, tmp_path):
    from subforge.core.asr import base
    from subforge.core.asr.asr_data import ASRDataSeg
    from subforge.core.asr.chunk_merger import ChunkMerger

    cache = {}
    monkeypatch.setattr(base, "get_asr_cache", lambda: SimpleNamespace(
        get=lambda key, default=None: cache.get(key, default),
        set=lambda key, value, **kw: cache.update({key: value}),
    ))
    monkeypatch.setattr(base, "is_cache_enabled", lambda: True)
    class EvidenceASR(base.BaseASR):
        def _run(self, callback=None, **kwargs):
            return {"confirmed_non_speech_ranges": [{"start": 1, "end": 2}]}
        def _make_segments(self, result):
            return [ASRDataSeg("word", 0, 500)]
    audio = tmp_path / "test.wav"
    import wave
    with wave.open(str(audio), "wb") as output:
        output.setparams((1, 2, 16000, 1600, "NONE", "not compressed"))
        output.writeframes(b"\0\0" * 1600)
    asr = EvidenceASR(str(audio), use_cache=True)
    fresh = asr.run()
    assert fresh.confirmed_non_speech_ranges == [{"start": 1, "end": 2}]
    cached = asr.run()
    assert cached.confirmed_non_speech_ranges == fresh.confirmed_non_speech_ranges
    merged = ChunkMerger().merge_chunks([fresh, cached], [0, 10000], 0)
    assert merged.confirmed_non_speech_ranges == [{"start": 1, "end": 2}, {"start": 11, "end": 12}]


@pytest.mark.parametrize("secondary,exit_code", [([], 0), ([(1000, 6000)], 1)])
def test_worker_only_exits_successfully_when_noise_has_independent_evidence(monkeypatch, tmp_path, secondary, exit_code):
    import json
    import sys

    request, output = tmp_path / "request.json", tmp_path / "output.json"
    request.write_text(json.dumps({"audio": "audio.wav", "model": "local", "language": "en", "word_timestamps": True}))
    monkeypatch.setenv(mlx._MLX_WORKER_REQUEST, str(request))
    monkeypatch.setenv(mlx._MLX_WORKER_OUTPUT, str(output))

    def transcribe(audio, **kwargs):
        if isinstance(audio, str):
            return {"segments": source_segments(), "language": "en"}
        return decode(audio[0] / 10)

    def detect(audio, rate, ranges, *, detector=None, **kwargs):
        if detector is not None:
            detector["backend"] = "ten-vad"
        return [(10000, 18000)]

    monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace(transcribe=transcribe))
    monkeypatch.setitem(sys.modules, "mlx_whisper.audio", SimpleNamespace(
        SAMPLE_RATE=10, load_audio=lambda _: list(range(300)),
    ))
    monkeypatch.setattr(mlx, "_detect_speech_in_mlx_gaps", detect)
    monkeypatch.setattr(mlx, "_recover_short_mlx_speech_gaps", lambda result, *a: result)
    monkeypatch.setattr("subforge.core.asr.silero_vad.run_vad_inference", lambda *a, **k: secondary)
    monkeypatch.setattr(mlx, "_exit_mlx_worker", lambda code: sys.exit(code))
    with pytest.raises(SystemExit) as stopped:
        mlx.run_packaged_mlx_whisper_worker()
    assert stopped.value.code == exit_code
    payload = json.loads(output.read_text())
    if exit_code == 0:
        assert payload["data"]["segments"] == source_segments()
        assert payload["data"]["confirmed_non_speech_ranges"]
    else:
        assert "left confirmed speech untranslated" in payload["error"]


@pytest.mark.parametrize("insert_speech", [False, True])
def test_real_bmw_chime_contexts_distinguish_noise_from_untimed_speech(insert_speech):
    import json
    import re
    from pathlib import Path

    fixture = json.loads((Path(__file__).parents[1] / "fixtures/asr/bmw_x5_chime_gap.json").read_text())
    if insert_speech:
        # Keep timestamped anchors unchanged while simulating a word whose
        # timing is unavailable: it must remain a possible omitted utterance.
        for _, _, result in fixture["contexts"]:
            for segment in result["segments"]:
                if re.search(r"\bdoes\b", segment["text"], re.I):
                    segment["text"] = re.sub(r"\bdoes\b", "Missing speech. Does", segment["text"], count=1, flags=re.I)
                    break
    quiet = confirm_non_speech_gap(
        fixture["start"], fixture["end"], fixture["segments"], fixture["contexts"],
        lambda segment: mlx._usable_mlx_recovery_segment(segment, speech_ratio=0.57),
        lambda *_: fixture["secondary_vad_ms"],
    )
    if insert_speech:
        assert quiet is None
    else:
        assert quiet["start"] == pytest.approx(10.92)
        assert quiet["end"] == pytest.approx(18.1)
