"""A local Transcribe 2 review must be additive, time-bounded and optional."""

import copy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from subforge.core.asr import transcribe2 as engine
from subforge.core.asr import transcribe2_self_review as review


def word(text, start, end):
    return dict(word=text, start=start, end=end)


def utterance(text="I love that it times you.", start=1.0, step=0.14):
    return [word(t, start + i * step, start + (i + 1) * step) for i, t in enumerate(text.split())]


def anchors():
    return [
        word("3.48", 0.1, 0.7),
        word("seconds.", 0.7, 1.0),
        word("0.8", 2.0, 2.3),
        word("of", 2.3, 2.45),
        word("a", 2.45, 2.5),
        word("G.", 2.5, 2.7),
    ]


def review_with(monkeypatch, words, results, language="en"):
    stream = iter(results)
    monkeypatch.setattr(review, "_gaps", lambda *_: [1])
    monkeypatch.setattr(review, "_decode", lambda *_: next(stream, []))
    return review.review_native_gaps(np.zeros(3 * review.RATE), words, object(), language)


def test_overlap_fits_between_untouched_decimal_anchors(monkeypatch):
    words = anchors()
    original = copy.deepcopy(words)
    results = [utterance(start=0.78 + delta, step=0.16) for delta in (0, 0.02, -0.02)]
    out, stats = review_with(monkeypatch, words, results)
    assert stats["recovered"] == [(1.0, 2.0, 6)]
    assert stats["probes"] == 5
    assert words == original == [w for w in out if not w.get("estimated")]
    assert [w["word"] for w in out[2:8]] == "I love that it times you.".split()
    assert all(w["estimated"] and 1 <= w["start"] < w["end"] <= 2 for w in out[2:8])
    assert all(left["end"] <= right["start"] for left, right in zip(out, out[1:]))
    assert engine._data({"words": out}, "en").segments[2].timing_source == "estimated"


def test_same_crop_does_not_receive_extra_votes_for_filters(monkeypatch):
    one = review._View(0, 0, 0.3)
    two = review._View(0, 0, 0.3, highpass=210)
    three = review._View(0.2, 0.1, 0.1)
    monkeypatch.setattr(review, "_VIEWS", ((one, two, three),))
    out, stats = review_with(monkeypatch, anchors(), [utterance()] * 3)
    assert out == anchors() and not stats["recovered"]


@pytest.mark.parametrize(
    "results",
    [
        [utterance()] * 2,
        [utterance()] * 2 + [utterance("I love that it timed you.")],
        [utterance()] * 3 + [utterance("I love that it timed you.")] * 2,
        [utterance(), utterance(), utterance(start=1.22)],
        [utterance("seconds and more.")] * 3,
        [utterance("of a day.")] * 3,
        [utterance("Three seconds 0.8")] * 3,
        [utterance("Please. Take a look.")] * 3,
        [utterance("Well well well.")] * 3,
        [utterance("Right over here.", start=0.48)] * 3,
        [utterance("Right over here.", start=1.94)] * 3,
        [utterance("Right over here.", start=float("nan"))] * 3,
    ],
)
def test_weak_or_conflicting_evidence_does_not_insert(monkeypatch, results):
    out, stats = review_with(monkeypatch, anchors(), results)
    assert out == anchors() and not stats["recovered"]


def test_auto_uses_nearby_language_and_skips_estimated_boundaries(monkeypatch):
    words = anchors()
    out, stats = review_with(monkeypatch, words, [utterance()] * 3, "auto")
    assert out == words and stats["windows"] == 0
    words[0]["word"] = "This"
    out, stats = review_with(monkeypatch, words, [utterance()] * 3, "auto")
    assert stats["recovered"]
    words[1]["estimated"] = True
    out, stats = review_with(monkeypatch, words, [utterance()] * 3)
    assert out == words and stats["windows"] == 0


def test_resampling_maps_timing_to_source_and_discards_unaligned_words():
    samples = np.zeros(3 * review.RATE, dtype="float32")
    view = review._View(0.2, 0.1, 0.3, stretch=12)
    result = SimpleNamespace(
        segments=[dict(words=[word("Yes.", 0.54, 0.78)])],
        unaligned_words=[],
        alignment_error=None,
    )

    def generate(clip, **kw):
        assert kw["word_timestamps"] and kw["language"] == "auto"
        assert len(clip) == round((1.3 * 1.2 + 0.6) * review.RATE)
        return result

    net = SimpleNamespace(generate=generate)
    (item,) = review._decode(net, samples, 1, 2, view, "auto")
    assert (item["start"], item["end"]) == pytest.approx((1, 1.2))
    result.segments = [dict(words=[word("Yes.", 0.04, 2.15)])]
    (item,) = review._decode(net, samples, 1, 2, view, "auto")
    assert (item["start"], item["end"]) == pytest.approx((0.8, 2.1))
    result.unaligned_words = [{"text": "missing"}]
    assert not review._decode(net, samples, 1, 2, view, "auto")
    result.unaligned_words = []
    result.alignment_error = "timing unavailable"
    assert not review._decode(net, samples, 1, 2, view, "auto")


@pytest.mark.parametrize("enabled", [True, False])
def test_worker_reuses_loaded_model_and_preserves_result_on_failure(monkeypatch, enabled):
    loads = []
    reviews = []
    primary = SimpleNamespace(
        text="A sample.", segments=[dict(words=anchors())], unaligned_words=[]
    )
    network = SimpleNamespace(generate=lambda *a, **k: primary)

    def load(path):
        loads.append(path)
        return network

    def fail(samples, words, loaded, language):
        assert loaded is network
        reviews.append(language)
        raise RuntimeError("optional probe failed")

    core = SimpleNamespace(random=SimpleNamespace(seed=lambda *_: None), clear_cache=lambda: None)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", SimpleNamespace(load=load))
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    monkeypatch.setattr(engine, "_source_samples", lambda _: np.zeros(3 * review.RATE))
    monkeypatch.setattr(review, "review_native_gaps", fail)
    data = engine.decode_worker(
        dict(model="local", audio="test.wav", language="en", review_short_gaps=enabled)
    )
    assert loads == ["local"]
    assert data["words"] == anchors()
    assert reviews == (["en"] if enabled else [])
    assert ("error" in data["review"]) == enabled


@pytest.mark.parametrize(
    "digit,fragment",
    [
        ("245", "Two hundred and four."),
        ("371", "Three hundred and seven."),
        ("1,240", "One thousand two hundred."),
        ("0.85", "Zero point eight."),
    ],
)
def test_numeric_prefix_is_not_a_missing_reply(monkeypatch, digit, fragment):
    words = anchors()
    words[2]["word"] = digit
    out, stats = review_with(monkeypatch, words, [utterance(fragment)] * 7)
    assert out == words and not stats["recovered"]


def test_numeric_guard_preserves_complete_reply_and_native_same_number(monkeypatch):
    words = anchors()
    words[1]["word"] = words[2]["word"] = "245."
    out, stats = review_with(monkeypatch, words, [utterance("Two hundred miles away.")] * 3)
    assert stats["recovered"] and out[1] == words[1] and out[-4] == words[2]
