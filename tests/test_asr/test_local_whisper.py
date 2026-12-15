"""Independent MLX recognition, local model selection, and timing fallback."""

import json
import zipfile
from pathlib import Path
from threading import Event

import pytest

from subforge.core.asr import whisperx_asr as wx
from subforge.core.asr.transcribe2 import local_reviewer


def weight_dir(path: Path, *, layers=32):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"n_mels": 128, "n_text_layer": layers}))
    header = json.dumps({"tensor": {"data_offsets": [0, 10]}}).encode()
    (path / "weights.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header + bytes(10)
    )
    return path


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(wx, "_candidate_local_model_dirs", lambda: [])
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda *a, **k: pytest.fail("offline lookup contacted the Hub"),
    )
    return tmp_path / "models"


def test_custom_dir_and_missing_previous_path_resolve_same_model(local):
    path = weight_dir(local / "whisper-large-v3-fp16")
    obsolete = str(local.parent / "moved" / path.name)
    for alias in ("large-v3", "mlx-large-v3", "mlx-community/whisper-large-v3-mlx", obsolete):
        assert wx.resolve_mlx_model(alias, local) == str(path)
        assert local_reviewer(local, alias) == str(path)
    assert wx.resolve_mlx_model("tiny", local) == wx.MLX_WHISPER_MODELS["tiny"]
    assert not wx.is_valid_mlx_model_dir(local.parent / "moved" / path.name)


@pytest.mark.parametrize("configured", [True, False])
def test_hub_snapshot_discovery_uses_local_cache_and_skips_broken_entries(local, configured):
    root = local if configured else local.parent / "hub"
    repo = root / "models--mlx-community--whisper-large-v3-mlx"
    rev = "b" * 40
    good = weight_dir(repo / "snapshots" / rev)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(rev)
    bad = weight_dir(repo / "snapshots" / ("c" * 40))
    weights = bad / "weights.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1])
    assert wx.resolve_mlx_model("large-v3", local) == str(good)
    assert local_reviewer(local) == str(good)
    (repo / "refs" / "main").write_text("c" * 40)
    assert wx.resolve_mlx_model("large-v3", local) == str(good)
    assert not wx.is_valid_mlx_model_dir(bad)
    (good / "config.json").write_text("not-json")
    assert not local_reviewer(local)
    assert wx.resolve_mlx_model("large-v3", local) == wx.MLX_WHISPER_MODELS["large-v3"]


def test_smaller_whisper_cannot_be_used_as_large_v3_reviewer(local):
    small = weight_dir(local / "whisper-small-mlx", layers=12)
    assert wx.resolve_mlx_model("small", local) == str(small)
    assert local_reviewer(local, str(small)) == ""


def test_npz_requires_both_networks_and_tolerates_a_broken_cache_ref(local):
    repo = local / "models--mlx-community--whisper-tiny-mlx"
    path = repo / "snapshots" / ("a" * 40)
    path.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_bytes(b"\xff")
    (path / "config.json").write_text(json.dumps({"n_mels": 80, "n_text_layer": 4}))
    weights = path / "weights.npz"
    with zipfile.ZipFile(weights, "w") as archive:
        archive.writestr("encoder.conv1.weight.npy", b"tensor")
    assert not wx.is_valid_mlx_model_dir(path)
    with zipfile.ZipFile(weights, "a") as archive:
        archive.writestr("decoder.token_embedding.weight.npy", b"tensor")
    assert wx.resolve_mlx_model("tiny", local) == str(path)
    weights.write_bytes(weights.read_bytes()[:-15])
    assert not wx.is_valid_mlx_model_dir(path)


def native_payload():
    return dict(
        language="en",
        segments=[
            dict(
                text="3.48 seconds.",
                start=0,
                end=1,
                words=[
                    dict(word=" 3", start=0, end=0.15, probability=0.92),
                    dict(word=".48", start=0.15, end=0.63, probability=0.89),
                    dict(word=" seconds.", start=0.63, end=1, probability=0.97),
                ],
            )
        ],
    )


def local_asr(root):
    engine = wx.WhisperXASR.__new__(wx.WhisperXASR)
    engine.uses_mlx = True
    engine.model_dir = str(root)
    engine.align_model = ""
    engine.cancel_event = Event()
    engine.need_word_time_stamp = True
    return engine


@pytest.mark.parametrize("mode", ["missing", "continue", "broken"])
def test_native_fallback_preserves_decimal_timing_and_confidence(local, monkeypatch, mode):
    engine = local_asr(local)
    monkeypatch.setattr(wx, "is_alignment_model_ready", lambda *a: mode != "missing")

    def align(*args):
        if mode == "broken":
            raise RuntimeError("optional weights cannot load")
        pytest.fail("missing/skipped aligner must not load")

    engine._align_result = align
    original = native_payload()
    result = engine._align_multilingual_result(
        original, None, "en", lambda *a: None, None, {"en"} if mode == "continue" else None
    )
    segments = engine._make_segments(result)
    assert [(s.text, s.start_time, s.end_time, s.timing_source) for s in segments] == [
        ("3.48", 0, 630, "native"),
        ("seconds.", 630, 1000, "native"),
    ]
    assert segments[0].words[0].confidence == 0.89
    assert segments[0].words[0].alignment_score is None
    assert original == native_payload()


def test_alignment_is_preferred_and_cancellation_cannot_fall_back(local, monkeypatch):
    engine = local_asr(local)
    monkeypatch.setattr(wx, "is_alignment_model_ready", lambda *a: True)
    engine._align_result = lambda *args: {"align_model": "chosen"}
    result = engine._align_multilingual_result(native_payload(), None, "en", lambda *a: None, None)
    assert result["align_model"] == "chosen"

    def cancel(*args):
        engine.cancel_event.set()
        raise RuntimeError("cancel")

    engine._align_result = cancel
    with pytest.raises(RuntimeError, match="cancelled"):
        engine._align_multilingual_result(native_payload(), None, "en", lambda *a: None, None)


def test_separated_fraction_is_not_fused_across_pause_or_space():
    words = native_payload()["segments"][0]["words"]
    words[1]["start"] = 0.5
    assert len(wx._native_word_units(words)) == 3
    words[1].update(start=0.15, word=" .48")
    assert len(wx._native_word_units(words)) == 3


@pytest.mark.parametrize(
    ("pieces", "expected"),
    [
        ([" $55", ",000,", " $56", ",000"], ["$55,000,", "$56,000"]),
        ([" $1", ",234", ".56"], ["$1,234.56"]),
        ([" USB", "-C", " 20", "-inch"], ["USB-C", "20-inch"]),
        ([" under", "-the", "-skin"], ["under-the-skin"]),
        ([" 10", "-5", " well", " -known"], ["10", "-5", "well", "-known"]),
    ],
)
def test_native_currency_and_compound_boundaries(pieces, expected):
    words = [dict(word=text, start=i / 10, end=(i + 1) / 10) for i, text in enumerate(pieces)]
    units = wx._native_word_units(words)
    assert [item["word"].strip() for item in units] == expected
    assert units[0]["start"] == 0 and units[-1]["end"] == len(pieces) / 10
    assert [item["word"] for item in words] == pieces


@pytest.mark.parametrize(
    "spans",
    [
        [(0, 0), (0, 0.3), (0.3, 0.6)],
        [(0, 0.2), (0.2, 0.6), (0.6, 0.6)],
        [(0, 0.1), (0.1, 0.1), (0.1, 0.1), (0.1, 0.1), (0.1, 0.3)],
        [(0, 0.02), (0.02, 0.02), (0.02, 0.04)],
    ],
)
def test_native_zero_frame_words_survive_clipping_in_order(local, spans):
    engine = local_asr(local)
    tokens = [
        dict(word=f" word{i}", start=a, end=b, probability=0.8)
        for i, (a, b) in enumerate(spans)
    ]
    raw = dict(segments=[dict(start=0, end=spans[-1][1], words=tokens)])
    result = engine._align_multilingual_result(raw, None, "en", lambda *a: None, None)
    limit = round(spans[-1][1] * 1000)
    data = wx.ASRData(engine._make_segments(result)).clip_to_media_duration(limit)
    assert [s.text for s in data] == [w["word"].strip() for w in tokens]
    assert data.segments[0].start_time == 0 and data.segments[-1].end_time == limit
    for i, s in enumerate(data):
        word = s.words[0]
        assert 0 <= s.start_time == word.start_time < s.end_time == word.end_time <= limit
        assert word.confidence == 0.8 and word.alignment_score is None
        if spans[i][0] == spans[i][1]:
            assert word.timing_source == s.timing_source == "estimated"
        if i:
            assert data.segments[i - 1].end_time <= s.start_time
    assert [(w["start"], w["end"]) for w in tokens] == spans


def test_collapsed_word_uses_free_gap_without_retiming_anchors(local):
    segments = wx._words_to_segments(
        [
            dict(word="a", start=0, end=0.2),
            dict(word="b", start=0.4, end=0.4),
            dict(word="c", start=0.6, end=0.8),
        ],
        0, 0.8, "en", timing_source="native",
    )
    a, b, c = segments
    assert (a.end_time, c.start_time) == (200, 600)
    assert a.timing_source == c.timing_source == "native"
    assert 200 <= b.start_time < 400 < b.end_time <= 600
    assert b.timing_source == "estimated"


@pytest.mark.parametrize("missing", [[], [{"word": "251."}]])
def test_partial_alignment_failure_reuses_only_exact_native_utterance(local, monkeypatch, missing):
    engine = local_asr(local)
    monkeypatch.setattr(wx, "is_alignment_model_ready", lambda *args: True)
    short = dict(start=0, end=0.5, text=" 251.", words=[
        dict(word=" 251.", start=0.12, end=0.39, probability=0.81)
    ])
    other = dict(start=0.5, end=1, text="Yes.", words=[dict(word=" Yes.", start=0.5, end=1)])
    aligned = dict(segments=[
        dict(short, text="251.", words=missing),
        dict(other, words=[dict(word="Yes.", start=0.6, end=0.94, score=0.99)]),
    ])
    engine._align_result = lambda *args: aligned
    result = engine._align_multilingual_result(
        dict(segments=[short, other]), None, "en", lambda *a: None, None
    )
    a, b = engine._make_segments(result)
    assert (a.text, a.start_time, a.end_time, a.timing_source) == ("251.", 120, 390, "native")
    assert a.words[0].confidence == 0.81 and a.words[0].alignment_score is None
    assert (b.start_time, b.end_time, b.timing_source) == (600, 940, "forced_alignment")
    assert len(result["word_segments"]) == 2 and aligned["segments"][0]["words"] == missing
    for mismatch in [dict(short, end=0.7), dict(short, text="250."), dict(short, words=[])]:
        assert wx._restore_native_segment_times(aligned, dict(segments=[mismatch])) is aligned


def test_native_words_in_coverage_repair_keep_confidence_and_provenance(local):
    payload = native_payload()
    payload["segments"][0]["native_word_fallback"] = True
    first = local_asr(local)._make_segments(payload)[0]
    assert first.timing_source == "native" and first.text == "3.48"
    assert first.words[0].confidence == 0.89


@pytest.mark.parametrize(
    "text,probability,duration,keep",
    [
        ("That's", 0.74, 0.0, False),
        ("that's", 0.08, 0.18, True),
        ("her,", 0.01, 0.0, False),
        ("Like", 0.08, 0.0, True),
    ],
)
def test_native_boundary_echo_requires_no_independent_time(
    local, text, probability, duration, keep
):
    previous = dict(word=" that's", start=0, end=0.4, probability=0.98)
    token = dict(word=" " + text, start=0.4, end=0.4 + duration, probability=probability)
    following = dict(word=" right.", start=0.4 + duration, end=0.9, probability=0.99)
    result = local_asr(local)._make_segments(dict(segments=[
        dict(start=0, end=0.4, words=[previous], alignment_skipped=True),
        dict(start=0.4, end=0.9, words=[token, following], alignment_skipped=True),
    ]))
    assert [s.text for s in result] == ["that's", *([text] if keep else []), "right."]
    assert result[0].end_time == 400
    if not keep:
        assert result[-1].start_time == 400
