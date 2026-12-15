"""Existing native speech may only change on stronger, consistent audio evidence."""

import copy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from subforge.core.asr import transcribe2 as engine
from subforge.core.asr import transcribe2_confidence as confidence
from subforge.core.asr import transcribe2_correction as review
from subforge.core.asr import transcribe2_self_review as gaps

OLD = "A little bit of time too."
NEW = "I love that it times you."


def phrase(text, shift: float = 0, score=None):
    terms = text.split()
    edges = np.linspace(1 + shift, 2 + shift, len(terms) + 1).tolist()
    units = [dict(word=t, start=a, end=b) for t, a, b in zip(terms, edges, edges[1:])]
    if score is not None:
        for w in units:
            w["confidence"] = score
    return units


def native(text=OLD):
    words = [
        dict(word="3.48", start=0.1, end=0.65),
        dict(word="seconds.", start=0.65, end=1.0),
        *phrase(text),
        dict(word="Point", start=2.0, end=2.24),
        dict(word="eight", start=2.24, end=2.4),
    ]
    scores = [0.99] * len(words)
    scores[2], scores[-3] = 0.63, 0.36
    return words, scores


def check(monkeypatch, words, scores, answers, language="en", speech=True):
    results = iter(answers)
    original = copy.deepcopy(words)
    monkeypatch.setattr(review, "_gaps", lambda *_: [0] if speech else [])
    monkeypatch.setattr(review, "_decode", lambda *a, **k: next(results))
    output, stats = review.review_low_confidence(np.zeros(48000), words, scores, object(), language)
    assert words == original
    return output, stats


@pytest.mark.parametrize(
    "initial, correction",
    [
        (OLD, NEW),
        ("They went around there.", "We ran around here."),
        ("We rode up.", "The road goes up."),
    ],
)
def test_unanimous_stronger_reading_only_replaces_occupied_span(monkeypatch, initial, correction):
    words, scores = native(initial)
    answers = [phrase(correction, delta, score=0.99) for delta in (-0.07, 0.02, 0, 0.03)]
    answers[1][1]["confidence"] = 0.38
    out, stats = check(monkeypatch, words, scores, answers)
    assert stats["probes"] == 4 and len(stats["replaced"]) == 1
    assert out[:2] == words[:2] and out[-2:] == words[-2:]
    assert " ".join(w["word"] for w in out[2:-2]) == correction
    assert all(w["estimated"] and 1 <= w["start"] < w["end"] <= 2 for w in out[2:-2])
    assert all(left["end"] <= right["start"] for left, right in zip(out, out[1:]))
    assert all("confidence" not in w for w in out)


@pytest.mark.parametrize(
    "answer",
    [
        OLD,
        "A little bit of time, too.",
        "A little piece of time too.",
        "I love that it times you?",
        "I love that it takes 2.",
        "I love that it takes two.",
        "I love that it times Gary.",
        "I love that it times BMW.",
        "I don't think it times you.",
        "Point eight was a good time.",
        "I love it.",
        "I said I said it again.",
    ],
)
def test_consensus_cannot_rewrite_protected_or_unrelated_words(monkeypatch, answer):
    words, scores = native()
    out, stats = check(monkeypatch, words, scores, [phrase(answer, score=0.99)] * 4)
    assert out == words and not stats["replaced"]


@pytest.mark.parametrize(
    "variant",
    [
        [],
        phrase(OLD, score=0.99),
        phrase("I love that it timed you.", score=0.99),
        phrase(NEW, shift=0.2, score=0.99),
        phrase(NEW, shift=float("nan"), score=0.99),
    ],
)
def test_one_dissenting_crop_or_bad_alignment_vetoes_an_edit(monkeypatch, variant):
    words, scores = native()
    answers = [phrase(NEW, score=0.99)] * 3 + [variant]
    out, stats = check(monkeypatch, words, scores, answers)
    assert out == words and stats["probes"] == 4 and not stats["replaced"]


def test_no_edit_for_weak_support_reused_bounds_or_missing_speech(monkeypatch):
    words, scores = native()
    strong = phrase(NEW, score=0.99)
    for answers in ([phrase(NEW, score=0.82)] * 4, [strong] * 2 + [phrase(NEW, score=0.5)] * 2):
        assert check(monkeypatch, words, scores, answers)[0] == words
    assert check(monkeypatch, words, scores, [], speech=False)[0] == words
    monkeypatch.setattr(review, "_TIGHT_CHECKS", (review._TIGHT_CHECKS[0],) * 4)
    assert check(monkeypatch, words, scores, [strong])[0] == words


@pytest.mark.parametrize("gap", [0, 0.01, 0.06])
def test_lead_in_is_selected_before_listening_and_cannot_retry_on_disagreement(monkeypatch, gap):
    words, scores = native()
    words[1]["end"] -= gap
    seen = []

    def probe(net, samples, a, b, view, lang, *, scored):
        seen.append(view)
        return phrase(NEW if len(seen) == 1 else OLD, score=0.99)

    monkeypatch.setattr(review, "_gaps", lambda *_: [0])
    monkeypatch.setattr(review, "_decode", probe)
    result, stats = review.review_low_confidence(np.zeros(48000), words, scores, object(), "en")
    assert result == words and stats["probes"] == 2
    expected = review._TIGHT_CHECKS if gap < 0.04 else review._CHECKS
    assert seen == list(expected[:2])


def test_only_score_verified_english_turns_bounded_by_native_anchors():
    words, scores = native()
    for invalid in ([], scores[:-1], [0.99] * len(words)):
        assert not review._candidates(words, invalid, "en")
    for value in (None, -0.1, 1.1, float("nan")):
        assert not review._candidates(words, [*scores[:4], value, *scores[5:]], "en")
    assert not review._candidates(words, scores, "fr")
    assert not review._candidates(words, scores, "auto")
    words[0]["word"] = "This"
    assert review._candidates(words, scores, "auto")
    scores[-2] = 0.25
    assert not review._candidates(words, scores, "en")
    scores[-2] = 0.55
    words[4]["estimated"] = True
    assert not review._candidates(words, scores, "en")
    for sentence in (
        "We hit 3.48 seconds.",
        "We hit seven seconds.",
        "We had no problems.",
        "Try that XC90 today.",
    ):
        assert not review._candidates(*native(sentence), "en")


def test_internal_gap_is_reserved_for_insertion_and_review_budget_is_bounded():
    words, scores = native()
    words[-3]["end"] += 0.8
    words[-3]["start"] += 0.8
    words[-2]["start"] += 0.8
    assert not review._candidates(words, scores, "en")
    words, scores = native()
    assert len(review._candidates(words * 100, scores * 100, "en")) == review.MAX_REVIEWS


def test_confidence_uses_weakest_lexical_piece_and_ignores_punctuation():
    encoding = SimpleNamespace(ids=[1, 2, 3, 4], offsets=[(0, 2), (2, 6), (6, 10), (10, 11)])
    tok = SimpleNamespace(encode=lambda *_a, **_k: encoding)
    scores = confidence._lexical_scores(tok, "It stopped.", encoding.ids, [0.99, 0.95, 0.33, 0.1])
    assert scores == [0.99, 0.33]
    assert confidence._lexical_scores(tok, "It stopped.", [3, 2], [0.5, 0.6]) == [None, None]


@pytest.fixture
def fake_mlx(monkeypatch):
    core = SimpleNamespace(
        stack=np.stack,
        float32=np.float32,
        argmax=np.argmax,
        max=np.max,
        softmax=lambda x, axis: np.exp(x) / np.exp(x).sum(axis=axis, keepdims=True),
        eval=lambda *_: None,
        random=SimpleNamespace(seed=lambda *_: None),
        clear_cache=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    return core


class Decoder:
    config = SimpleNamespace(eos_token_id=2)

    def __init__(self):
        self._tokenizer = SimpleNamespace(encode=self.encode)

    def encode(self, text, **options):
        assert options == {"add_special_tokens": False}
        return SimpleNamespace(ids=[int(text == "there")], offsets=[(0, len(text))])

    def decode(self, ids, token):
        return np.eye(3)[token].reshape(1, 1, 3)

    def generate(self, *_args, **_kwargs):
        for k in (0, 1):
            assert self.decode(np.zeros((1, 4)), k).argmax() == k
            assert self.decode(np.zeros((1, 1)), 2).argmax() == 2
        # The timestamp aligner moved a word across the chunk boundary.
        return SimpleNamespace(
            segments=[
                dict(text="Hi", words=[dict(word="Hi"), dict(word="there")]),
                dict(text="there", words=[]),
            ],
            unaligned_words=[],
            alignment_error=None,
        )


def test_scoring_observes_only_one_call_and_never_reorders_segments(fake_mlx):
    net = Decoder()
    result, scores = confidence.generate_scored(net, None)
    assert scores == pytest.approx([np.e / (np.e + 2)] * 2)
    assert "decode" not in vars(net)
    result.segments[0]["words"].reverse()
    assert not confidence._word_scores(net, result, [([0], [0.9]), ([1], [0.2])])


def test_optional_score_failure_restores_instance_and_propagates_real_decode_errors(fake_mlx):
    net = Decoder()
    original = net.decode
    net.decode = original
    fake_mlx.stack = None
    assert confidence.generate_scored(net, None)[1] == []
    assert net.decode is original

    def fail(ids, token):
        raise RuntimeError("primary decoder error")

    net.decode = fail
    with pytest.raises(RuntimeError, match="primary decoder error"):
        confidence.generate_scored(net, None)
    assert net.decode is fail


@pytest.mark.parametrize("fallback", [False, True])
def test_worker_keeps_first_pass_on_failed_review_and_does_not_recurse(
    monkeypatch, fake_mlx, fallback
):
    words, scores = native()
    result = SimpleNamespace(
        segments=[dict(words=words)], unaligned_words=[], text=OLD, alignment_error=None
    )
    network = SimpleNamespace(generate=lambda *_a, **_k: result)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", SimpleNamespace(load=lambda _: network))
    monkeypatch.setattr(engine, "_source_samples", lambda _: np.zeros(48000))
    monkeypatch.setattr(gaps, "_gaps", lambda *_: [])
    calls = []

    def score(net, samples, **options):
        assert net is network
        calls.append(options["language"])
        return result, scores

    def fail(*args):
        raise RuntimeError("optional scoring probe failed")

    monkeypatch.setattr(confidence, "generate_scored", score)
    monkeypatch.setattr(review, "review_low_confidence", fail)
    data = engine.decode_worker(
        dict(model="local", audio="19.wav", language="en", review_short_gaps=not fallback)
    )
    assert data["words"] == words
    assert ("correction_error" in data["review"]) == (not fallback)
    assert calls == ([] if fallback else ["en"])
