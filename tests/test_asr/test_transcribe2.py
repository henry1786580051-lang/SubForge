"""Native timing, conservative overlap review and isolated local execution."""

from types import SimpleNamespace

import numpy as np
import pytest

from subforge.core.asr import transcribe2 as engine
from subforge.core.asr import transcribe2_review as review
from subforge.core.asr.transcribe import (
    _create_asr_instance,
    _create_single_asr,
    _should_use_outer_vad,
)
from subforge.core.entities import TranscribeConfig, TranscribeModelEnum


def word(value, start, end, p=0.92):
    return dict(word=value, start=start, end=end, probability=p)


def test_local_worker_keeps_decimal_native_timing_and_review_source(tmp_path, monkeypatch):
    config = TranscribeConfig(
        transcribe_model=TranscribeModelEnum.TRANSCRIBE2,
        faster_whisper_model_dir=str(tmp_path),
        transcribe_language="en",
    )
    monkeypatch.setattr(engine.model, "supported", lambda: True)
    monkeypatch.setattr(engine.model, "ready", lambda p: p == tmp_path / engine.model.MODEL_ID)
    monkeypatch.setattr(engine, "local_reviewer", lambda *_: "local-v3")
    assert not _should_use_outer_vad(config)
    previews = []
    asr = _create_asr_instance("raw.wav", config, previews.append)

    def process(audio, folder, cb, **kw):
        assert audio == "raw.wav" and folder == str(tmp_path / engine.model.MODEL_ID)
        assert kw["transcribe2"] and kw["reviewer"] == "local-v3"
        assert kw["review_short_gaps"]
        return {
            "words": [
                word(" 3.48", 0.01, 0.42),
                word("seconds.", 0.42, 0.98),
                {**word("Hey!", 0.99, 1.18), "estimated": True},
            ]
        }

    monkeypatch.setattr(asr, "_run_mlx_process", process)
    data = asr.run()
    assert previews[-1] is data
    assert [(s.text, s.start_time, s.end_time, s.timing_source) for s in data.segments] == [
        ("3.48", 10, 420, "native"),
        ("seconds.", 420, 980, "native"),
        ("Hey!", 990, 1180, "estimated"),
    ]


def test_unaligned_tail_never_disappears_or_gets_marked_native():
    result = SimpleNamespace(
        text="Hi there friend",
        segments=[{"words": [word("Hi", 0, 0.25)]}],
        unaligned_words=[{"text": "there", "index": 1}, {"text": "friend", "index": 2}],
    )
    words, issues = engine._timeline(result, 1.25)
    assert [w["word"] for w in words] == ["Hi", "there", "friend"]
    assert words[1]["end"] == words[2]["start"] == 0.75
    assert words[2]["end"] == 1.25
    assert words[1]["estimated"] and words[2]["estimated"] and len(issues) == 1


@pytest.mark.parametrize("language,error", [("ru", ValueError), ("en", RuntimeError)])
def test_unavailable_model_or_language_never_launches_worker(
    tmp_path, monkeypatch, language, error
):
    monkeypatch.setattr(engine.model, "supported", lambda: True)
    asr = engine.Transcribe2ASR(
        "raw.wav",
        TranscribeConfig(transcribe_language=language, faster_whisper_model_dir=str(tmp_path)),
        review=False,
    )
    with pytest.raises(error):
        asr.run()


def test_secondary_pass_without_whisper_never_downloads_or_recurses(tmp_path, monkeypatch):
    import importlib

    module = importlib.import_module("subforge.core.asr.transcribe")
    monkeypatch.setattr(module, "local_reviewer", lambda *_: "")
    monkeypatch.setattr(engine, "local_reviewer", lambda *_: "")
    config = TranscribeConfig(
        transcribe_model=TranscribeModelEnum.TRANSCRIBE2,
        faster_whisper_model_dir=str(tmp_path),
        transcribe_language="en",
    )
    asr = _create_single_asr("gap.wav", config)
    assert isinstance(asr, engine.Transcribe2ASR) and not asr.reviewer
    assert not asr.review_short_gaps
    main = _create_asr_instance("full.wav", config)
    assert main.review_short_gaps and not main.reviewer


def test_only_confirm_matching_words_between_numeric_anchors():
    left, right = word("seconds.", 0, 1), word("0.8", 2, 2.3)

    def propose(verb):
        units = [
            word(" seconds!", 0, 0.88),
            word(" I", 0.9, 1),
            word(" love", 1, 1.15),
            word(" that", 1.15, 1.2),
            word(" it", 1.2, 1.28),
            word(verb, 1.28, 1.5),
            word(" you.", 1.5, 1.8),
            word(" .8", 1.95, 2.32),
        ]
        return review._proposal({"segments": [{"words": units}]}, 0, left, right)

    first = propose(" times")
    assert not review._confirmed(first, propose(" types"), 1, 2)
    assert not propose(" 48")
    result = review._confirmed(first, propose(" times"), 1, 2)
    assert " ".join(w["word"] for w in result) == "I love that it times you."
    assert all(w["estimated"] and 1 <= w["start"] < w["end"] <= 2 for w in result)
    assert all(a["end"] <= b["start"] for a, b in zip(result, result[1:]))


def test_repeated_pronoun_in_interjection_does_not_strip_the_start():
    units = [
        word(" you.", 0, 1),
        word(" Children", 1, 1.1),
        word(" that", 1.1, 1.25),
        word(" you", 1.25, 1.4),
        word(" want", 1.4, 1.55),
        word(" to", 1.55, 1.61),
        word(" separate.", 1.61, 2.15),
        word(" Yeah,", 2.4, 2.53),
    ]
    proposal = review._proposal({"segments": [{"words": units}]}, 0, units[0], units[-1])
    assert [w["word"] for w in proposal] == "Children that you want to separate.".split()


def test_silence_and_constant_road_noise_do_not_trigger_review():
    assert not review._gaps(
        np.full(4 * review.RATE, 0.05, dtype=np.float32),
        [word("here", 0, 1), word("now", 2.4, 2.7)],
    )


def test_spoken_decimal_can_anchor_without_matching_an_integer():
    right = [word("Point", 2, 2.18), word("eight", 2.18, 2.34), word("of", 2.34, 2.42)]
    anchor = review._right_anchor(right, 0)
    assert anchor["decimal"] == review._anchor_key(".8") == review._anchor_key("0.8")
    assert anchor["decimal"] != review._anchor_key("8")
    assert right[0]["word"] == "Point" and "decimal" not in right[0]


@pytest.mark.parametrize(
    "intervals,expected",
    [([(0, 2784)], 2.8), ([(0, 3100)], 10.81), ([(0, 2784), (4000, 4500)], 10.81)],
)
def test_long_tail_requires_two_consistent_speech_endings(monkeypatch, intervals, expected):
    from subforge.core.asr import silero_vad, ten_vad

    for detector in (silero_vad, ten_vad):
        monkeypatch.setattr(detector, "is_available", lambda: True)
    monkeypatch.setattr(ten_vad, "run_vad_inference", lambda *_a, **_k: [(0, 2800)])
    monkeypatch.setattr(silero_vad, "run_vad_inference", lambda *_a, **_k: intervals)
    words = [word("hander.", 2, 10.81)]
    review.trim_silent_tails(np.zeros(12 * review.RATE), words)
    assert words[0]["end"] == expected
    assert words[0]["word"] == "hander."


def test_preview_uses_native_word_bounds_and_one_line_per_chunk(capsys):
    from subforge.core.asr.whisperx_asr import _parse_mlx_preview_lines

    engine._publish_preview(
        [
            dict(
                text="Check\nthis.",
                words=[word("Check", 3600.321, 3600.7), word("this.", 3600.7, 3601.005)],
            )
        ]
    )
    preview = _parse_mlx_preview_lines(capsys.readouterr().out.splitlines())
    assert [(s.text, s.start_time, s.end_time) for s in preview] == [
        ("Check this.", 3600321, 3601005)
    ]


def test_whisper_reviewer_also_rejects_truncated_numeric_prefix():
    left, right = word("power?", 0, 1), word("245", 2.3, 3)
    units = [
        left,
        word(" Two", 1, 1.3),
        word(" hundred", 1.3, 1.6),
        word(" and", 1.6, 1.86),
        word(" four.", 1.86, 2.25),
        right,
    ]
    assert review._proposal({"segments": [{"words": units}]}, 0, left, right) == []


@pytest.mark.parametrize("end", [1.0, 0.9999, 0.999])
def test_unaligned_tail_without_room_survives_export_clipping(end):
    result = SimpleNamespace(
        text="one last word",
        segments=[{"words": [word("one", 0.1, end)]}],
        unaligned_words=[{"index": 1, "text": "last"}, {"index": 2, "text": "word"}],
    )
    words, issues = engine._timeline(result, 1.0)
    data = engine._data({"words": words, "coverage_issues": issues}, "en")
    data.clip_to_media_duration(1000)
    assert [s.text for s in data.segments] == ["one last word"]
    assert data.segments[0].timing_source == "estimated"
    assert data.segments[0].start_time == 100 and data.segments[0].end_time == round(end * 1000)
    assert issues[0]["words"] == ["last", "word"] and issues[0]["end"] <= 1.0
