import pytest

from subforge.core.asr.asr_data import ASRWord
from subforge.core.optimize.optimize import _cross_key_ownership_violations
from subforge.core.split.boundary import _make_cue, assess_english_boundary, normalize_boundaries
from subforge.core.split.syntax_units import is_atomic_seam


@pytest.mark.parametrize("span", [
    "for the past few days", "over the last three weeks", "an extended period of time",
    "one and a half stops", "24.3 mpg", "picked up on", "its own thing",
    "a little bit lower", "Series 2", "everything else",
])
def test_every_internal_cut_is_protected(span):
    words = span.split()
    for p in range(1, len(words)):
        left, right = " ".join(words[:p]), " ".join(words[p:])
        assert is_atomic_seam(left, right)
        assert assess_english_boundary(left, right).unstable


@pytest.mark.parametrize("cut", [7, 11, 12, 13])
def test_wraith_presentation_preserves_alignment_and_is_stable(cut):
    text = ("Hey everyone, welcome back to Topher Drives, where for the past few days "
            "I've been wafting around Palm Beach, Florida in this 2018 Rolls-Royce Wraith.")
    words = [ASRWord(t, i*330, i*330+280, timing_source="imported")
             for i, t in enumerate(text.split())]
    cues = [_make_cue(words[:cut], ""), _make_cue(words[cut:], "")]
    result = normalize_boundaries(cues)
    assert [c.words for c in result] == [words[:7], words[7:]]
    assert [c.words for c in normalize_boundaries(result)] == [c.words for c in result]


def test_channel_without_known_vehicle_and_genuine_relative_clause():
    left = "Hi everyone, welcome back to City Walks,"
    right = "where for the past few days we've been exploring a new city."
    assert not assess_english_boundary(left, right).risk
    assert assess_english_boundary("We visited the place,", right).risk
    assert not is_atomic_seam("I picked.", "Up on the hill we waited.")


def test_optimizer_cannot_hide_an_internal_cut_by_inserting_a_period():
    source = {"2": "that's what I picked", "3": "up on this week"}
    changed = {"2": "that's what I picked.", "3": "Up on this week"}
    assert {k for k, _ in _cross_key_ownership_violations(source, changed)} == {"2", "3"}
    assert not _cross_key_ownership_violations(changed, changed)
