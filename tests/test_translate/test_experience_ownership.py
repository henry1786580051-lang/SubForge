"""Catch short semantic repetition using source ownership, not string similarity."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from subforge.core.entities import SubtitleProcessData
from subforge.core.llm.client import LLMRequestCancelled
from subforge.core.translate.llm_translator import LLMTranslator
from subforge.core.translate.quality.chinese_boundary_detectors.source_units import (
    repeats_source_experience,
)
from subforge.core.translate.types import TargetLanguage


@pytest.fixture
def translator():
    value = LLMTranslator(
        1, 20, TargetLanguage.SIMPLIFIED_CHINESE, "offline", "", False, None, use_cache=False
    )
    yield value
    value.stop()


@pytest.fixture
def reported(translator):
    data = json.loads(
        (Path(__file__).parents[1] / "fixtures/asr/ranger_experience_boundary.json").read_text()
    )
    cues = data["cues"][1:3]
    items = [SubtitleProcessData(c["index"], c["source"], c["translation"]) for c in cues]
    translator._all_source_by_index = {c.index: c.original_text for c in items}
    translator._gap_after_index = {475: 40}
    return items


def test_short_reported_pair_is_mandatory_without_reflection_or_similarity(translator, reported):
    sources = {str(c.index): c.original_text for c in reported}
    targets = {str(c.index): c.translated_text for c in reported}
    assert not translator.is_reflect
    valid, message = translator._validate_cross_key_boundaries(
        targets, sources, str, check_adjacent_repetition=False
    )
    assert not valid and "Suspicious pairs: 475-476" in message
    assert translator._has_dependent_source_boundary(reported)
    assert translator._has_repetitive_dependent_boundary(reported, targets)
    assert translator._is_open_source_boundary(*sources.values())
    assert translator._source_boundary_signal(*sources.values())
    assert translator._target_boundary_signal(475, *targets.values()) == (
        "source-backed Chinese syntax unit is split"
    )
    assert translator._mandatory_chinese_fluency_candidates(
        reported, {c.index: c for c in reported}
    ) == [475]


@pytest.mark.parametrize(
    "left,right",
    [
        ("这中央扶手是我这辈子摸过的", "最软的之一"),
        ("這中央扶手是我這輩子摸過的", "最軟的之一"),
        ("这是我摸过最软的", "之一"),
        ("这是最柔软的中央扶手之一", "我这辈子摸过的手感"),
        ("这是最柔软的中央扶手之一", "我这辈子摸过的里面"),
        ("这个中央扶手是我这辈子", "摸过最柔软的之一"),
    ],
)
def test_nonrepetitive_repair_cannot_strand_the_experience_modifier(
    translator, reported, monkeypatch, left, right
):
    candidate = [replace(reported[0], translated_text=left), replace(reported[1], translated_text=right)]
    if "過" in left:
        translator.target_language = TargetLanguage.TRADITIONAL_CHINESE
    assert translator._target_boundary_signal(475, left, right) == (
        "source-backed Chinese syntax unit is split"
    )
    fidelity = Mock()
    monkeypatch.setattr(translator, "_validate_chinese_window_fidelity", fidelity)
    with pytest.raises(ValueError, match="structural boundary"):
        translator._validate_chinese_fluency_repair(reported, candidate, candidate)
    fidelity.assert_not_called()


@pytest.mark.parametrize(
    "following,left,right",
    [
        ("I've ever felt in my life.", "我摸过最软的之一", "我这辈子接触过的里面"),
        ("we have ever tested.", "我们试过最软的之一", "在我们过去试用过的里面"),
        ("you've ever used.", "您用过最软的之一", "在您体验过的里面"),
        ("he has ever felt.", "他摸过最软的之一", "在他体验过的里面"),
        ("I've ever felt in my life.", "我摸過最軟的之一", "我這輩子接觸過的裡面"),
    ],
)
def test_aspect_frame_survives_paraphrases_and_lifetime_modifiers(following, left, right):
    assert repeats_source_experience("one of the softest consoles", following, left, right)


@pytest.mark.parametrize(
    "source,following,left,right",
    [
        ("the softest console", "I've ever felt.", "这是最软的中央扶手之一", "在我这辈子摸过的扶手中"),
        ("the softest console", "I've ever felt.", "我摸过的最软扶手", "你这辈子摸过的里面"),
        ("the softest console", "I've ever felt.", "我们摸过的最软扶手", "我们这辈子摸过的里面"),
        ("I have felt the softest console", "I've ever felt.", "我摸过最软的扶手", "我这辈子摸过的里面"),
        ("I've tried the softest console", "I've ever felt.", "我试过最软的扶手", "我这辈子摸过的里面"),
        ("the softest console.", "I've ever felt.", "我摸过最软的扶手", "我这辈子摸过的里面"),
        ("the softest console", "I've felt a similar console.", "我摸过最软的扶手", "我以前摸过类似的"),
        ("", "", "我摸过最软的扶手", "我这辈子摸过的里面"),
    ],
)
def test_single_assertions_genuine_repeats_and_unowned_experience_are_not_deleted(
    source, following, left, right
):
    assert not repeats_source_experience(source, following, left, right)


@pytest.mark.parametrize("guard", ["speaker", "language", "nonconsecutive", "missing"])
def test_repetition_evidence_cannot_cross_protected_or_missing_keys(translator, reported, guard):
    if guard == "speaker":
        translator._all_speaker_by_index = {475: "A", 476: "B"}
    elif guard == "language":
        translator._all_language_by_index = {475: "en", 476: "fr"}
    elif guard == "nonconsecutive":
        reported[1] = replace(reported[1], index=477)
    sources = {str(c.index): c.original_text for c in reported}
    targets = {str(c.index): c.translated_text for c in reported}
    if guard == "missing":
        targets.pop("476")
    assert translator._validate_cross_key_boundaries(
        targets, sources, str, check_adjacent_repetition=False
    )[0]
    assert not translator._has_repetitive_dependent_boundary(reported, targets)
    if guard in {"speaker", "language"}:
        assert translator._target_boundary_signal(475, *targets.values()) != (
            "source-backed Chinese syntax unit is split"
        )


@pytest.mark.parametrize("failure", ["no_op", "unavailable", "fidelity"])
def test_failed_local_repair_keeps_original_and_records_unresolved_boundary(
    translator, reported, monkeypatch, failure
):
    candidate = [
        replace(reported[0], translated_text="这中央扶手的柔软度"),
        replace(reported[1], translated_text="在我这辈子摸过的扶手中名列前茅"),
    ]
    rewrite = Mock(
        side_effect=RuntimeError("provider unavailable") if failure == "unavailable" else None,
        return_value=reported if failure == "no_op" else candidate,
    )
    monkeypatch.setattr(translator, "_deterministic_chinese_fluency_fallback", lambda *a, **kw: None)
    monkeypatch.setattr(translator, "_should_reason_about_chinese_fluency_window", lambda *a, **kw: False)
    monkeypatch.setattr(translator, "_rewrite_chinese_fluency_window", rewrite)
    monkeypatch.setattr(translator, "_rewrite_chinese_fluency_window_fresh", rewrite)
    fidelity = Mock(side_effect=ValueError("independent fidelity rejected rewrite"))
    monkeypatch.setattr(translator, "_validate_chinese_window_fidelity", fidelity)
    audit = Mock(side_effect=AssertionError("mandatory repair must bypass candidate audit"))
    monkeypatch.setattr(translator, "_request_chinese_fluency_flags", audit)
    current = {c.index: c for c in reported}
    translator._repair_chinese_boundary_fluency(reported, current, mandatory_only=True)
    translator._record_structure_review(reported, list(current.values()))
    assert current == {c.index: c for c in reported}
    assert 475 in translator.structure_review["unresolved_boundaries"]
    assert rewrite.called
    audit.assert_not_called()
    if failure == "fidelity":
        fidelity.assert_called()


def test_cancelled_experience_repair_stops_without_fresh_requests(translator, reported, monkeypatch):
    monkeypatch.setattr(translator, "_deterministic_chinese_fluency_fallback", lambda *a, **kw: None)
    monkeypatch.setattr(translator, "_should_reason_about_chinese_fluency_window", lambda *a, **kw: False)
    rewrite = Mock(side_effect=LLMRequestCancelled("cancelled"))
    fresh = Mock()
    monkeypatch.setattr(translator, "_rewrite_chinese_fluency_window", rewrite)
    monkeypatch.setattr(translator, "_rewrite_chinese_fluency_window_fresh", fresh)
    with pytest.raises(LLMRequestCancelled):
        translator._repair_chinese_fluency_window_with_retries(reported, reported)
    rewrite.assert_called_once()
    fresh.assert_not_called()


@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("guard", ["open", "closed", "speaker", "language"])
def test_actual_repair_requests_share_bounded_source_ownership_guidance(
    translator, reported, monkeypatch, fresh, guard
):
    if guard == "closed":
        reported[0] = replace(reported[0], original_text=reported[0].original_text + ".")
    elif guard == "speaker":
        translator._all_speaker_by_index = {475: "A", 476: "B"}
    elif guard == "language":
        translator._all_language_by_index = {475: "en", 476: "fr"}
    captured = []

    def respond(**kwargs):
        captured.append(json.loads(kwargs["messages"][-1]["content"]))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
            "translations": {"475": "中央扶手相当柔软", "476": "是我这辈子摸过最软的之一"}
        }, ensure_ascii=False)))])

    monkeypatch.setattr("subforge.core.translate.llm_translator.call_llm", respond)
    if fresh:
        result = translator._rewrite_chinese_fluency_window_fresh(reported)
    else:
        result = translator._rewrite_chinese_fluency_window(reported, reported)
    assert [c.index for c in result] == [475, 476]
    if guard == "open":
        constraints = captured[0]["boundary_constraints"]
        assert len(constraints) == 1
        assert constraints[0]["keys"] == ["475", "476"]
        assert constraints[0]["experience_owner"] == "476"
        assert constraints[0]["action"] == "felt"
    else:
        assert "boundary_constraints" not in captured[0]


def test_complete_local_qualification_does_not_trigger_new_structural_rules(translator, reported):
    left, right = "中央扶手相当柔软", "是我这辈子摸过最软的之一"
    assert translator._target_boundary_signal(475, left, right) != (
        "source-backed Chinese syntax unit is split"
    )
    assert translator._validate_cross_key_boundaries(
        {"475": left, "476": right},
        {str(c.index): c.original_text for c in reported}, str,
    )[0]
