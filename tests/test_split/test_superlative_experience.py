"""Keep one source-owned experience together before translation keys are locked."""

import copy
import json
from pathlib import Path

import pytest

from subforge.core.asr.asr_data import ASRDataSeg, ASRWord
from subforge.core.split.boundary import (
    _is_hard_boundary,
    _join_words,
    _make_cue,
    assess_english_boundary,
)
from subforge.core.split.mapped_boundary import normalize_mapped_boundaries
from subforge.core.split.syntax_units import superlative_relative_clause, unit_dependency
from subforge.core.split.unit_planner import plan_syntax_units


def reported_window():
    data = json.loads(
        (Path(__file__).parents[1] / "fixtures/asr/ranger_experience_boundary.json").read_text()
    )
    return [
        ASRDataSeg(
            c["source"], c["start_ms"], c["end_ms"],
            words=[
                ASRWord(*w, timing_source="imported", language_code="en") for w in c["words"]
            ],
            timing_source="imported", language_code="en",
        )
        for c in data["cues"]
    ]


def test_reported_felt_relative_is_merged_once_with_exact_word_provenance():
    original = reported_window()
    before = copy.deepcopy([c.__dict__ for c in original])
    result = normalize_mapped_boundaries(original)
    assert len(result) == 3
    assert result[1].text == (
        "which is one of the softest center consoles I've ever felt in my life."
    )
    assert (result[1].start_time, result[1].end_time) == (1623881, 1626914)
    assert result[0].__dict__ == before[0]
    assert result[2].__dict__ == before[3]
    assert [w for c in result for w in c.words] == [w for c in original for w in c.words]
    assert [c.__dict__ for c in original] == before
    assert [c.__dict__ for c in normalize_mapped_boundaries(result)] == [c.__dict__ for c in result]


@pytest.mark.parametrize(
    "left,right,actor,verb",
    [
        ("one of the softest center consoles", "I've ever felt in my life.", "i", "felt"),
        ("the most comfortable seat", "we have personally tested so far.", "we", "tested"),
        ("the best car", "you’ve driven on this road.", "you", "driven"),
        ("the worst ride", "he has ever experienced.", "he", "experienced"),
        ("the quietest cabin", "that she's heard in years.", "she", "heard"),
        ("the least expensive design", "which they've used before.", "they", "used"),
        ("the finest book", "I have read.", "i", "read"),
        ("the most genius integration of a wind deflector", "I've ever seen in any convertible.", "i", "seen"),
    ],
)
def test_shared_frame_covers_experiential_participles(left, right, actor, verb):
    assert superlative_relative_clause(left, right) == (actor, verb)
    assert unit_dependency(left, right)[0] == "superlative_relative"


@pytest.mark.parametrize(
    "left,right",
    [
        ("This is the softest console.", "I've ever felt in my life."),
        ("This is the softest console;", "I've ever felt in my life."),
        ("the softest console", "I've seen a similar console before."),
        ("the best car", "I have tested another car."),
        ("the honest reviewer", "I've ever seen."),
        ("the modest cabin", "we have ever used."),
        ("the fastest car is here", "I've ever driven."),
        ("the soft console", "I've ever felt in my life."),
        ("the softest console", "I felt it yesterday."),
    ],
)
def test_independent_sentences_and_non_superlatives_are_not_experience_relatives(left, right):
    assert superlative_relative_clause(left, right) is None


@pytest.mark.parametrize(
    "unsafe", ["speaker", "language", "estimated", "overlap", "missing", "replacement", "translated", "pause", "duration"]
)
def test_new_merge_respects_existing_evidence_and_presentation_limits(unsafe):
    cues = reported_window()[1:3]
    if unsafe == "speaker":
        cues[1].speaker_id = "other"
    elif unsafe == "language":
        cues[1].language_code = "fr"
    elif unsafe == "estimated":
        cues[1].words[0].timing_source = "estimated"
    elif unsafe == "overlap":
        cues[1].words[0].start_time = cues[0].words[-1].start_time
    elif unsafe == "missing":
        cues[1].words = []
    elif unsafe == "replacement":
        cues[1].text = "Unrelated replacement."
    elif unsafe == "translated":
        cues[0].translated_text = "保留已经锁定的译文"
    elif unsafe == "pause":
        cues[1].start_time += 3000
        cues[1].end_time += 3000
        for word in cues[1].words:
            word.start_time += 3000
            word.end_time += 3000
    elif unsafe == "duration":
        origin = cues[0].start_time
        for cue in cues:
            cue.start_time = origin + (cue.start_time - origin) * 4
            cue.end_time = origin + (cue.end_time - origin) * 4
            for word in cue.words:
                word.start_time = origin + (word.start_time - origin) * 4
                word.end_time = origin + (word.end_time - origin) * 4
    before = copy.deepcopy([c.__dict__ for c in cues])
    result = plan_syntax_units(
        cues, soft_max=18, hard_max=22, join_words=_join_words, make_cue=_make_cue,
        hard_boundary=_is_hard_boundary, assess=assess_english_boundary,
    )
    assert [c.__dict__ for c in result] == before


def test_bilingual_import_keeps_locked_cues_and_user_text():
    cues = reported_window()[1:3]
    cues[0].translated_text = "这中央扶手是我摸过最软的之一"
    cues[1].translated_text = "我这辈子摸过的里面"
    before = copy.deepcopy([c.__dict__ for c in cues])
    assert [c.__dict__ for c in normalize_mapped_boundaries(cues)] == before
