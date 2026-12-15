import copy
import json
from pathlib import Path

import pytest

from subforge.core.asr.asr_data import ASRData, ASRWord
from subforge.core.split.boundary import (
    _is_hard_boundary,
    _join_words,
    _make_cue,
    assess_english_boundary,
    normalize_boundaries,
)
from subforge.core.split.presentation import (
    mixed_opening_presentation,
    opening_presentation_indices,
    plan_presentations,
    prepare_opening_presentations,
)
from subforge.core.split.split import SubtitleSplitter
from subforge.core.split.vehicle_names import introduction_seam, splits_vehicle_name


def fixture(cuts):
    data = json.loads(
        (Path(__file__).parents[1] / "fixtures/asr/lexus_es_presentation.json").read_text()
    )
    words = [
        ASRWord(text, start, end, timing_source="imported", language_code="en")
        for text, start, end in data["words"]
    ]
    result, start = [], 0
    for stop in cuts:
        result.append(_make_cue(words[start:stop], ""))
        start = stop
    return result


@pytest.mark.parametrize("cuts", [[14, 21, 37], [17, 25, 37], [7, 21, 25, 37], [37]])
def test_lexus_intro_is_separate_and_full_vehicle_is_one_cue(cuts):
    original = fixture(cuts)
    words = [w for c in original for w in c.words]
    result = normalize_boundaries(original)
    assert [len(c.words) for c in result] == [7, 14, 4, 12]
    assert [w for c in result for w in c.words] == words
    assert "Topher Drives" in result[0].text and "Lexus" not in result[0].text
    assert "2026 Lexus ES350H Premium All-Wheel Drive," in result[1].text
    assert [(c.start_time, c.end_time) for c in result] == [
        (60, 2305),
        (2345, 8620),
        (8880, 10404),
        (10806, 15960),
    ]
    assert [c.__dict__ for c in normalize_boundaries(result)] == [c.__dict__ for c in result]
    assert opening_presentation_indices(result) == (1, 2, 3, 4)


@pytest.mark.parametrize(
    "left,right",
    [
        ("The 2026 Lexus", "ES350H Premium All-Wheel Drive,"),
        ("This is the 2026", "Lexus ES350H"),
        ("A Lexus ES", "350h Premium"),
        ("The Mercedes-AMG GLC", "53 is here"),
        ("A BMW", "iX5 is parked"),
        ("The Hyundai IONIQ", "5 XRT is here"),
        ("A Ford", "F-150 Lightning"),
        ("The GMC Sierra", "1500 AT4X"),
        ("A Porsche", "911 Turbo"),
        ("A Tesla Model", "3 Performance"),
        ("All-Wheel", "Drive"),
    ],
)
def test_identifier_is_a_hard_boundary_constraint(left, right):
    assert splits_vehicle_name(left, right)
    assessment = assess_english_boundary(left, right)
    assert "vehicle name or drive identifier split across cues" in assessment.reasons


@pytest.mark.parametrize(
    "left,right",
    [
        ("We visited Lexus.", "This is the next topic."),
        ("Lexus", "announced 350 sales today"),
        ("The Toyota", "Motor company opened a branch"),
        ("The showroom has BMW,", "Lexus and Toyota vehicles"),
        ("Here is a car.", "BMW iX5 is written on it."),
        ("The GMC Sierra,", "1500 people were there."),
    ],
)
def test_vehicle_detector_does_not_join_unrelated_brand_mentions(left, right):
    assert not splits_vehicle_name(left, right)


@pytest.mark.parametrize(
    "brand_model",
    [
        "2027 BMW iX5 xDrive",
        "2026 Mercedes-AMG GLC 53",
        "2026 Ford F-150",
        "2027 GMC Sierra 1500 Denali Ultimate",
    ],
)
def test_channel_intro_exception_is_not_specific_to_reported_model(brand_model):
    assert introduction_seam(
        "Hi everyone, welcome back to Daily Drives,",
        f"where today we're driving the {brand_model}.",
    )
    assert not introduction_seam(
        "We visited the showroom,", f"where today we're driving the {brand_model}."
    )


@pytest.mark.parametrize(
    "failure",
    [
        "speaker",
        "language",
        "pause",
        "estimated",
        "overlap",
        "missing",
        "text",
        "limit",
        "late",
        "translated",
    ],
)
def test_presentation_planner_declines_unsafe_retiming(failure):
    original = fixture([14, 21, 37])
    if failure == "speaker":
        original[1].speaker_id = "other"
    if failure == "language":
        original[1].language_code = "fr"
    if failure == "pause":
        original[1].words[0].start_time += 3000
    if failure == "estimated":
        original[1].words[0].timing_source = "estimated"
    if failure == "overlap":
        original[1].words[0].start_time = 3000
    if failure == "missing":
        original[1].words = []
    if failure == "text":
        original[1].text = "A different car was mentioned."
    if failure == "late":
        original[0].start_time = 65000
    if failure == "translated":
        original[1].translated_text = "保留已存在的译文"
    before = copy.deepcopy([c.__dict__ for c in original])
    result = plan_presentations(
        original,
        hard_max_words=5 if failure == "limit" else 22,
        join_words=_join_words,
        make_cue=_make_cue,
        hard_boundary=_is_hard_boundary,
    )
    assert [c.__dict__ for c in result] == before


def test_existing_bilingual_subtitles_are_never_rebuilt():
    cues = fixture([17, 25, 37])
    cues[0].translated_text = "用户保留的译文"
    assert normalize_boundaries(cues) == cues


@pytest.mark.parametrize("failure", ["speaker", "language", "pause", "late", "overlap"])
def test_translation_polish_window_preserves_turns_pauses_and_languages(failure):
    cues = fixture([7, 21, 25, 37])
    if failure == "speaker":
        cues[1].speaker_id = "other"
    if failure == "language":
        cues[1].language_code = "fr"
    if failure == "pause":
        cues[1].start_time += 3000
    if failure == "late":
        cues[0].start_time = 65000
    if failure == "overlap":
        cues[1].start_time = 1000
    assert opening_presentation_indices(cues) == ()


def ranger_fixture(cuts, *, story=False):
    data = json.loads(
        (Path(__file__).parents[1] / "fixtures/asr/ranger_raptor_presentation.json").read_text()
    )
    words = [ASRWord(text, start, end, timing_source="imported", language_code="en")
             for text, start, end in data["words"][:None if story else 22]]
    result, previous = [], 0
    for end in cuts:
        result.append(_make_cue(words[previous:end], ""))
        previous = end
    return result


@pytest.mark.parametrize("cuts", [[22], [7, 22], [12, 20, 22], [7, 20, 21, 22]])
def test_recorded_ranger_intro_survives_repeated_normalization_and_short_merges(cuts):
    original = ranger_fixture(cuts)
    words = [w for cue in original for w in cue.words]
    result = original
    splitter = SubtitleSplitter(1, "offline", max_word_count_cjk=16)
    try:
        for _ in range(3):
            result = normalize_boundaries(result)
            splitter.merge_short_segment(result)
            assert [len(c.words) for c in result] == [7, 15]
            assert [w for cue in result for w in cue.words] == words
    finally:
        splitter.stop()
    assert [(c.start_time, c.end_time) for c in result] == [(10222, 12392), (12432, 17412)]
    assert result[0].text == "Hey everyone, welcome back to Topher Drives,"
    assert result[1].text.endswith("2026 Ford Ranger Raptor,")
    assert not assess_english_boundary(result[0].text, result[1].text).unstable
    assert opening_presentation_indices(result) == (1, 2)
    assert not any(mixed_opening_presentation(cue.text) for cue in result)


@pytest.mark.parametrize("lead", [
    "where for the past few days I've been living with this",
    "where over the last couple of weeks we've been driving the",
    "where, for about two days I've been testing the",
    "where during these past three weeks we have been reviewing the",
    "and recently we've been experiencing the",
    "where I've been living with the",
    "today we are taking a look at the",
    "where this morning I'm driving the",
])
def test_presentation_frames_support_bounded_temporal_variation(lead):
    assert introduction_seam("Hello, welcome back to Daily Drives,", f"{lead} 2026 Ford Ranger Raptor,")


@pytest.mark.parametrize(("left", "right"), [
    ("We visited a dealership,", "where for the past few days I've been driving the Ford Ranger Raptor."),
    ("Hello, welcome back to Daily Drives,", "where the owner reviews the Ford Ranger Raptor."),
    ("Hello, welcome back to Daily Drives,", "where I work. Later we will review the Ford Ranger Raptor."),
    ("Hello, welcome back to Daily Drives,", "where for this reason I've been driving the Ford Ranger Raptor."),
    ("Hello, welcome back to Daily Drives,", "where I've been working with the Ford Ranger Raptor."),
    ("Hello, welcome back to Daily Drives,", "where today we're on the driveway near the Ford Ranger Raptor."),
    ("Hey, welcome back to the 2026 Ford Ranger Raptor,", "where today we're reviewing the Ford Bronco Raptor."),
])
def test_opening_exception_does_not_release_unrelated_relative_clauses(left, right):
    assert not introduction_seam(left, right)


@pytest.mark.parametrize("model", ["Ranger", "Bronco", "F-150"])
def test_spoken_raptor_variant_is_part_of_the_atomic_model(model):
    assert splits_vehicle_name(f"The 2026 Ford {model}", "Raptor is here.")
    assert not splits_vehicle_name(f"The 2026 Ford {model}", "is here.")


def test_lowercase_asr_preserves_the_known_model_variant_and_intro_seam():
    assert introduction_seam(
        "hey everyone, welcome back to topher drives,",
        "where for the past few days i've been living with this 2026 ford ranger raptor,",
    )
    assert splits_vehicle_name("the 2026 ford ranger", "raptor is here.")


@pytest.mark.parametrize("ending", ["", ",", ";", "."])
def test_missing_channel_punctuation_does_not_undo_the_semantic_boundary(ending):
    cues = ranger_fixture([7, 22])
    cues[0].words[-1].text = "Drives" + ending
    cues[0].text = _join_words(cues[0].words)
    assert introduction_seam(cues[0].text, cues[1].text)
    assert mixed_opening_presentation(cues[0].text + " " + cues[1].text)
    assert not assess_english_boundary(cues[0].text, cues[1].text).unstable
    result = normalize_boundaries(cues)
    assert [len(c.words) for c in result] == [7, 15]


@pytest.mark.parametrize("tail", ["where", "where for the past few days,"])
def test_presentation_exception_never_strands_its_connector_or_time_phrase(tail):
    assert not introduction_seam(
        "Hey everyone, welcome back to Topher Drives, " + tail,
        "I've been living with this 2026 Ford Ranger Raptor,",
    )


@pytest.mark.parametrize("already_split", [False, True])
def test_opening_window_stops_before_the_long_following_story(already_split):
    cuts = [7, 22, 41, 46, 56, 69, 74, 83] if already_split else [22, 41, 46, 56, 69, 74, 83]
    original = ranger_fixture(cuts, story=True)
    following = original[2 if already_split else 1:]
    data = ASRData(original)
    data.media_duration_ms = 90000
    data.timing_speech_segments = [(10222, 35856)]
    diagnostics = []
    prepared = prepare_opening_presentations(data, diagnostics=diagnostics)
    assert [len(c.words) for c in prepared.segments[:2]] == [7, 15]
    assert prepared.segments[2:] == following
    assert all(a is b for a, b in zip(prepared.segments[2:], following))
    assert opening_presentation_indices(prepared.segments) == (1, 2)
    assert prepared.media_duration_ms == data.media_duration_ms
    assert prepared.timing_speech_segments == data.timing_speech_segments
    assert diagnostics == []
    assert len(data.segments) == len(cuts)


@pytest.mark.parametrize("failure", ["estimated", "missing", "speaker", "language", "pause", "text", "limit"])
def test_single_cue_fallback_reports_unsafe_word_evidence_without_mutation(failure):
    cues = ranger_fixture([22])
    if failure == "estimated":
        cues[0].words[7].timing_source = "estimated"
    elif failure == "missing":
        cues[0].words = []
    elif failure == "speaker":
        cues[0].words[7].speaker_id = "other"
        cues[0].words[0].speaker_id = "first"
    elif failure == "language":
        cues[0].words[7].language_code = "fr"
    elif failure == "pause":
        for word in cues[0].words[7:]:
            word.start_time += 2000
            word.end_time += 2000
    elif failure == "text":
        cues[0].text = cues[0].text.replace("this 2026", "the 2026")
    data = ASRData(cues)
    before = copy.deepcopy([c.__dict__ for c in cues])
    diagnostics = []
    prepared = prepare_opening_presentations(data, hard_max_words=5 if failure == "limit" else 22, diagnostics=diagnostics)
    assert prepared is data
    assert [c.__dict__ for c in data.segments] == before
    assert diagnostics == [{"index": 1, "start_ms": 10222, "reason": "unresolved opening presentation"}]


def test_short_greeting_is_protected_from_the_independent_short_cue_merger():
    texts = ["Hello,", "I'm", "Alex,", "today", "we're", "driving", "the", "Ford", "Ranger", "Raptor,"]
    words = [ASRWord(text, i * 300, (i + 1) * 300, timing_source="imported", language_code="en")
             for i, text in enumerate(texts)]
    cues = [_make_cue(words[:3], ""), _make_cue(words[3:], "")]
    splitter = SubtitleSplitter(1, "offline")
    try:
        splitter.merge_short_segment(cues)
    finally:
        splitter.stop()
    assert [len(c.words) for c in cues] == [3, 7]


def test_pretranslation_fallback_keeps_existing_bilingual_cues_intact():
    data = ASRData(ranger_fixture([22]))
    data.segments[0].translated_text = "用户已确认的译文"
    diagnostics = []
    assert prepare_opening_presentations(data, diagnostics=diagnostics) is data
    assert diagnostics == []


@pytest.mark.parametrize("cuts", [[22], [7, 22]])
def test_splitter_public_entry_preserves_opening_through_all_cleanup_stages(monkeypatch, cuts):
    original = ranger_fixture(cuts)
    words = [w for cue in original for w in cue.words]
    splitter = SubtitleSplitter(1, "offline")
    monkeypatch.setattr(splitter, "_process_segments", lambda _parts: [original])
    result = splitter.split_subtitle(ASRData([_make_cue([word], "") for word in words]))
    assert [len(c.words) for c in result.segments] == [7, 15]
    assert [w for cue in result.segments for w in cue.words] == words
