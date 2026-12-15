import pytest

from subforge.core.asr.asr_data import ASRData, ASRDataSeg, ASRWord
from subforge.core.entities import SubtitleProcessData
from subforge.core.split.boundary import assess_english_boundary, normalize_boundaries
from subforge.core.split.split import SubtitleSplitter
from subforge.core.translate.llm_translator import LLMTranslator
from subforge.core.translate.types import TargetLanguage


SOURCE = [
    "we've got image quality priority. Let's",
    "try that. Image quality priority gives you one and a half stops",
    "better noise reduction while retaining sharpness.",
]
WORD_TIMES = [
    (82641, 82844), (82925, 83188), (83289, 83512), (83532, 83957), (83998, 84180),
    (84482, 84990), (85714, 86219), (86239, 87054), (87384, 87585), (87605, 87886),
    (87926, 88328), (88388, 88569), (88609, 88709), (88850, 88930), (88970, 89051),
    (89091, 89111), (89151, 89372), (89432, 89713), (89754, 90035), (90095, 90316),
    (90356, 90778), (90878, 91139), (91179, 91360), (91822, 92606),
]


def reported_cues():
    times = iter(WORD_TIMES)
    result = []
    for text in SOURCE:
        words = [ASRWord(token, *next(times)) for token in text.split()]
        result.append(ASRDataSeg(text, words[0].start_time, words[-1].end_time, words=words))
    return result


def test_two_broken_boundaries_choose_three_whole_sentences_and_word_times():
    cues = reported_cues()
    result = normalize_boundaries(cues)
    splitter = SubtitleSplitter(1, "offline")
    try:
        splitter.merge_short_segment(result)
    finally:
        splitter.stop()
    assert [(s.text, s.start_time, s.end_time) for s in result] == [
        ("we've got image quality priority.", 82641, 84180),
        ("Let's try that.", 84482, 87054),
        ("Image quality priority gives you one and a half stops better noise reduction "
         "while retaining sharpness.", 87384, 92606),
    ]
    assert [w for c in result for w in c.words] == [w for c in cues for w in c.words]
    assert [s.text for s in normalize_boundaries(result)] == [s.text for s in result]


@pytest.mark.parametrize("left,right,broken", [
    ("Here we are. Let’s", "try it.", True),
    ("It is 1.5 stops", "better noise reduction.", True),
    ("This is half a stop.", "Better than before.", False),
    ("It is one and a half stops better noise reduction.", "Next setting.", False),
    ("We made two stops", "and enjoyed lunch.", False),
    ("It has been pretty", "good, especially outdoors.", True),
    ("Fujifilm has been pretty good,", "it's just that faster subjects are harder.", False),
    ("I spent a short time on this", "so it's not an extensive test.", False),
    ("We looked here", "and there.", True),
    ("If you're taking continuous shots,", "you might think twice.", False),
])
def test_source_completeness(left, right, broken):
    assert assess_english_boundary(left, right).unstable is broken


@pytest.mark.parametrize("guard", ["speaker", "language", "estimated", "overlap", "gap"])
def test_repair_needs_compatible_word_evidence(guard):
    a, b = reported_cues()[:2]
    if guard == "speaker":
        a.speaker_id, b.speaker_id = "A", "B"
    elif guard == "language":
        a.language_code, b.language_code = "en", "fr"
    elif guard == "estimated":
        b.words[0].timing_source = "estimated"
    elif guard == "overlap":
        b.words[0].start_time = a.words[-1].end_time - 1
    else:
        for word in b.words:
            word.start_time += 3000
            word.end_time += 3000
        b.start_time += 3000
        b.end_time += 3000
    assert [s.text for s in normalize_boundaries([a, b])] == [a.text, b.text]


@pytest.mark.parametrize("targets,expected_mandatory", [
    (["有画质优先选项 我们", "来试试 画质优先能带来一档半", "更好的降噪 同时保留锐度"], [23, 24]),
    (["有画质优先选项", "我们来试试 画质优先能带来一档半更好的降噪", "同时还能保留锐度"], [23]),
])
def test_final_review_retains_source_defects_even_after_target_only_edit(targets, expected_mandatory):
    translator = LLMTranslator(1, 20, TargetLanguage.SIMPLIFIED_CHINESE, "offline", "", False, None, use_cache=False)
    items = [SubtitleProcessData(n, s, z) for n, (s, z) in enumerate(zip(SOURCE, targets), 23)]
    try:
        translator._all_source_by_index = {s.index: s.original_text for s in items}
        translator._gap_after_index = {23: 564, 24: 41}
        assert translator._mandatory_chinese_fluency_candidates(items, {s.index: s for s in items}) == expected_mandatory
        translator._record_structure_review(items, items)
        assert translator.structure_review["unresolved_boundaries"] == [23, 24]
    finally:
        translator.stop()


def test_music_markers_are_isolated_from_dialogue_even_on_model_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise TimeoutError("offline")

    monkeypatch.setattr("subforge.core.split.split.split_by_llm", fail)
    rows = [ASRDataSeg("Left column.", 0, 3000), ASRDataSeg("♪ ♪", 3100, 6100),
            ASRDataSeg("Right column.", 6200, 9200)]
    result = SubtitleSplitter(1, "offline").split_subtitle(ASRData(rows))
    assert [(s.text, s.start_time, s.end_time) for s in result.segments] == [
        ("Left column.", 0, 3000), ("♪ ♪", 3100, 6100), ("Right column.", 6200, 9200)
    ]
