"""End-to-end contracts at the boundary between speaker and word evidence."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from subforge.core.asr import dialogue_audio as audio
from subforge.core.asr import dialogue_overlap as overlap
from subforge.core.asr import dialogue_review as review
from subforge.core.asr import incidental_voice
from subforge.core.asr.asr_data import ASRData, ASRDataSeg
from subforge.core.asr.speaker_diarization import SpeakerTurn, SpeakerTurns


def segment(text, a, b, label="A"):
    return ASRDataSeg(
        text,
        a,
        b,
        speaker_id=label,
        timestamp_granularity="word",
        timing_source="native",
        language_code="en",
    )


def snapshot(data):
    return [
        (s.text, s.start_time, s.end_time, s.speaker_id, s.timing_source) for s in data.segments
    ]


@pytest.mark.parametrize(
    "case", ["strong", "different", "overlap", "supported", "weak", "one_model", "estimated"]
)
def test_same_label_response_requires_independent_evidence(monkeypatch, case):
    data = ASRData(
        [segment("Rain.", 0, 1000), segment("Yeah.", 1100, 1450), segment("Today.", 1540, 2700)]
    )
    if case == "estimated":
        data.segments[1].timing_source = "estimated"
    before = snapshot(data)
    monkeypatch.setattr(review, "_hosts", lambda *_: ("A", "B"))
    monkeypatch.setattr(
        review,
        "_speaker_centroids",
        lambda *a, **k: {"A": np.array([1.0, 0]), "B": np.array([0.0, 1.0])},
    )

    def read(a, b):
        # A is speaking on both sides of the short response.
        return np.full((b - a) * 16, 1.0 if 1000 <= a and b <= 1540 else 0.1, dtype=np.float32)

    def embed(clip):
        if clip[0] < 0.5:
            return np.array([0.9, 0.1])
        return np.array([0.69, 0.70]) if case == "weak" else np.array([0.1, 0.85])

    def second(_):
        return np.array([0.81, 0.1]) if case == "different" else embed(_)

    count = review.review_dialogue(
        data,
        read,
        (embed, None if case == "one_model" else second),
        [(1080, 1480)] if case in ("overlap", "supported") else [],
        [SpeakerTurn(1060, 1490, "B")] if case == "supported" else [],
    )
    want = case in ("strong", "supported")
    assert count == int(want)
    assert (
        data.segments[1].speaker_id
        == data.segments[1].words[0].speaker_id
        == ("B" if want else "A")
    )
    assert [s[:3] for s in before] == [s[:3] for s in snapshot(data)]


def test_no_automatic_alternation_and_no_relabel_when_three_regular_voices():
    words = [
        segment("Hello.", k * 3000, k * 3000 + 2600, label) for k, label in enumerate("ABC" * 5)
    ]
    assert not review._hosts(words, ())
    assert review._hosts([s for s in words if s.speaker_id != "C"], ()) == ("A", "B")
    assert not review._hosts(words[:4], ())


@pytest.mark.parametrize(
    "case",
    [
        "short",
        "long",
        "weak",
        "disagree",
        "no_channel",
        "wrong_clock",
        "wrong_host",
        "unstable_center",
        "decoder_error",
        "mono",
        "overlap",
        "pause",
        "estimated",
        "existing_vote",
    ],
)
def test_inconclusive_reply_needs_matching_original_channels(monkeypatch, case):
    # The same voice surrounds a complete sentence. No alternating-speaker
    # assumption, even if the transformed mix suggests a different voice.
    a = 1600 if case == "pause" else 1100
    b = a + (700 if case == "long" else 160)
    data = ASRData(
        [segment("One.", 0, 1000), segment("Two.", a, b), segment("Three.", b + 90, b + 1300)]
    )
    if case == "estimated":
        data.segments[1].timing_source = "estimated"
    before = snapshot(data)
    hosts = ("A", "B")
    layout = dict(center="A", side="B", low=0.10, high=0.30)
    monkeypatch.setattr(review, "_hosts", lambda *_: hosts)
    monkeypatch.setattr(review, "_speaker_centroids", lambda *a, **kw: dict.fromkeys(hosts))
    original = np.full((b - a) * 16, 0.4, dtype=np.float32)
    channels = np.column_stack([original + 0.1, original - 0.1])

    def read(start, end):
        return original if (start, end) == (a, b) else np.zeros((end - start) * 16)

    def decode(source, start, end, mono):
        assert source == "input.mp3" and (start, end) == (a, b) and mono is original
        if case == "decoder_error":
            raise OSError("decoder unavailable")
        return None if case == "wrong_clock" else channels

    def vote(clip, models, candidates, *, min_score=0.17, **kw):
        if np.shares_memory(clip, channels):
            if case == "no_channel":
                return None
            if clip[0] < 0.4:
                return ("A", 0.2, 0.1) if case == "disagree" else None
            return ("B", 0.15, 0.10)
        if clip is original or not clip.any():
            return ("A", 0.3, 0.3) if case == "existing_vote" else None
        assert min_score == 0.17
        if case == "long":
            assert np.array_equal(clip, original[35 * 16 : -35 * 16])
        else:
            assert len(clip) == len(original) and not np.array_equal(clip, original)
        return ("B", 0.13, 0.04 if case == "weak" else 0.09)

    def focus(view):
        if case == "wrong_host" or (case == "unstable_center" and len(view) < len(original)):
            return 0.30
        return 0.10

    monkeypatch.setattr(review, "_voice_vote", vote)
    monkeypatch.setattr(review, "stereo_clip", decode)
    monkeypatch.setattr(review, "center_share", focus)
    count = review.review_dialogue(
        data,
        read,
        (object(), object()),
        [(a, b)] if case == "overlap" else [],
        [],
        stereo=None if case == "mono" else ("input.mp3", layout),
    )
    accepted = case in ("short", "long")
    assert count == int(accepted)
    expected = list(before)
    if accepted:
        expected[1] = ("Two.", a, b, "B", "native")
    assert snapshot(data) == expected
    assert data.segments[1].words[0].speaker_id == expected[1][3]


@pytest.mark.parametrize("fault", ["dual_mono", "wrong_clock", "different_audio", "genuine"])
def test_check_stereo_against_actual_mono_samples(tmp_path, monkeypatch, fault):
    raw = np.random.default_rng(1).integers(-7000, 7000, (16000, 2), dtype=np.int16)
    if fault == "dual_mono":
        raw[:, 0] = raw[:, 1]
    mono = raw.mean(axis=1) / 32768
    if fault == "wrong_clock":
        mono = mono[500:]
    if fault == "different_audio":
        mono = mono[::-1]
    path = tmp_path / "input.wav"
    path.touch()
    monkeypatch.setattr(
        audio.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=raw.tobytes()),
    )
    out = audio.stereo_clip(path, 0, 1000, mono)
    assert (out is not None) == (fault == "genuine")


def unit(text, t, confidence=0.96):
    return dict(word=text, start=t, end=t + 0.13, confidence=confidence)


@pytest.mark.parametrize(
    "fault",
    [
        "good",
        "numeric",
        "negation",
        "uncertain",
        "two_votes",
        "unstable",
        "duplicate",
        "unanchored",
    ],
)
def test_overlap_needs_novel_anchored_consensus(fault):
    words = [unit("Great.", 0.9), unit("You", 1.1), unit("can", 1.3), unit("drive.", 1.5)]
    native = [unit("Great.", 0.9), unit("Have", 1.15), unit("a", 1.3), unit("seat.", 1.55)]
    if fault == "numeric":
        words[2]["word"] = "three"
    if fault == "negation":
        words[2]["word"] = "cannot"
    if fault == "uncertain":
        words[2]["confidence"] = 0.3
    if fault == "duplicate":
        native.extend(copy.deepcopy(words))
    if fault == "unanchored":
        native[0]["word"] = "Fine."
    views = [copy.deepcopy(words) for _ in range(2 if fault == "two_votes" else 3)]
    if fault == "unstable":
        views[-1][2]["end"] += 0.25
    phrase = overlap._novel(views, native, 1, 2)
    assert bool(phrase) == (fault == "good")
    if phrase:
        assert overlap._confirm(phrase, [native] * 3, native)
        assert not overlap._confirm(phrase, [native] * 2, native)
        assert not overlap._confirm(phrase, [words] * 3, native)


def test_overlap_window_budget_and_order():
    assert overlap._windows([(100, 600), (750, 1300), (1700, 1800)]) == [[100, 1300]]
    assert len(overlap._windows([(i * 5000, i * 5000 + 1000) for i in range(50)])) == 16


@pytest.mark.parametrize(
    "fault",
    ["good", "missing_voice", "missing_anchor", "coverage", "bad_payload", "not_enough_room"],
)
def test_overlap_preserves_original_words_and_labels_timing_estimates(fault):
    data = ASRData(
        [
            segment("Ready?", 0, 1000),
            segment("All", 1100, 1500),
            segment("right.", 1500, 1950),
            segment("Next.", 2300, 2700),
        ]
    )
    before = snapshot(data)
    turns = SpeakerTurns(regular_turns=[SpeakerTurn(0, 2000, "A")])
    if fault != "missing_voice":
        turns.regular_turns.append(SpeakerTurn(1000, 2100, "B"))
    plan = dict(
        start=1000,
        end=2000,
        center=[["all", 1100], ["right", 1500]],
        phrase=[
            dict(word=s, start=1100 + i * 200, end=1300 + i * 200)
            for i, s in enumerate(["Let", "me", "check."])
        ],
    )
    if fault == "missing_anchor":
        plan["center"] = []
    if fault == "coverage":
        data.coverage_issues = [{"start": 1000}]
    if fault == "not_enough_room":
        plan["end"] = 1200
    plans = [plan, {}] if fault == "bad_payload" else [plan]
    overlap.apply_overlaps(data, plans, dict(center="A", side="B"), turns)
    if fault != "good":
        assert snapshot(data) == before
        return
    assert [i.text for i in data.segments] == "Ready? Let me check. All right. Next.".split()
    assert [i.speaker_id for i in data.segments] == list("ABBBAAA")
    for word in data.segments[1:-1]:
        assert word.timing_source == word.words[0].timing_source == "estimated"
        assert (word.start_time, word.end_time) == (
            word.words[0].start_time,
            word.words[0].end_time,
        )
    assert all(
        i.start_time < i.end_time <= j.start_time for i, j in zip(data.segments, data.segments[1:])
    )
    assert snapshot(data)[::6] == before[::3]
    after = snapshot(data)
    overlap.apply_overlaps(data, plans, dict(center="A", side="B"), turns)
    assert after == snapshot(data)


@pytest.mark.parametrize(
    "fault",
    ["good", "same_voice", "ambiguous_channel", "other_dialogue", "outside", "ordinary_word"],
)
def test_device_prompt_is_not_a_third_host(monkeypatch, fault):
    prompt = (
        "Sorry, I didn't get that." if fault != "other_dialogue" else "I have something to add."
    )
    parts = [segment(t, i * 310, (i + 1) * 310, "C") for i, t in enumerate(prompt.split())]
    a = 51000 if fault == "outside" else 2600
    response = segment("Yeah." if fault != "ordinary_word" else "Friday.", a, a + 430, "C")
    monkeypatch.setattr(incidental_voice, "stereo_clip", lambda *_: np.zeros((16000, 2)))
    monkeypatch.setattr(
        incidental_voice, "center_share", lambda _: 0.2 if fault == "ambiguous_channel" else 0.11
    )
    monkeypatch.setattr(
        incidental_voice, "_pitch", lambda ms: 220 if ms > 1000 or fault == "same_voice" else 125
    )
    layout = dict(center="A", side="B", low=0.10, high=0.3)
    changes = list(
        incidental_voice._proposals([*parts, response], lambda a, b: b - a, "a", layout, [])
    )
    assert changes == ([(response, "B")] if fault == "good" else [])


@pytest.mark.parametrize("fault", ["none", "conflicting_pitch", "silence", "too_short"])
def test_dense_pitch_needs_consistent_voiced_frames(fault):
    seconds = np.arange(16 * (65 if fault == "too_short" else 80)) / 16000
    mono = 0.2 * np.sin(2 * np.pi * 170 * seconds)
    stereo = np.column_stack([mono * 0.9, mono * 1.1])
    if fault == "conflicting_pitch":
        stereo[:, 0] = 0.2 * np.sin(2 * np.pi * 220 * seconds)
    if fault == "silence":
        stereo[:, 1] = 0
    assert incidental_voice._pitch(mono) is None
    result = incidental_voice._short_pitch(mono, stereo)
    if fault == "none":
        assert result == pytest.approx(170, abs=2)
    else:
        assert result is None


@pytest.mark.parametrize("case", ["different", "device", "inconclusive", "overlap"])
def test_dense_pitch_stays_inside_response_and_protects_device(monkeypatch, case):
    parts = [
        segment(t, i * 300, (i + 1) * 300, "C") for i, t in enumerate("I didn't get that.".split())
    ]
    response = segment("Yes.", 1600, 1850, "C")
    layout = dict(center="B", side="A", low=0.11, high=0.30)
    intervals = []

    def read(a, b):
        intervals.append((a, b))
        return np.ones((b - a) * 16)

    def pitch(clip, *, fine=False):
        if len(clip) == 1200 * 16:
            return 220
        assert len(clip) == 250 * 16
        if fine and case != "inconclusive":
            return 211 if case == "device" else 130
        return None

    monkeypatch.setattr(incidental_voice, "_pitch", pitch)
    monkeypatch.setattr(incidental_voice, "stereo_clip", lambda *_: np.ones((4000, 2)))
    monkeypatch.setattr(incidental_voice, "center_share", lambda _: 0.30)
    regions = [(1600, 1850)] if case == "overlap" else []
    changes = list(incidental_voice._proposals([*parts, response], read, "in.mp3", layout, regions))
    assert changes == ([(response, "B")] if case == "different" else [])
    assert intervals == ([(0, 1200)] if case == "overlap" else [(0, 1200), (1600, 1850)])
