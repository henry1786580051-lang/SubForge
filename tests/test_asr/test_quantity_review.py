from copy import deepcopy
from unittest.mock import Mock

import pytest

from subforge.core.asr.quantity_review import review_long_amounts, review_quantities


def transcript(tokens, uncertain=()):
    words = [
        {
            "word": word,
            "start": 1 + i / 5,
            "end": 1 + (i + 1) / 5,
            "probability": 0.4 if i in uncertain else 0.99,
        }
        for i, word in enumerate(tokens)
    ]
    text = "".join(tokens)
    return {
        "language": "en",
        "text": text,
        "segments": [{"text": text, "words": words, "tokens": [7]}],
    }


def review(source, *local_tokens, shift=0, confidence=0.99):
    reads = []

    def decode(first, last):
        local = transcript(local_tokens[len(reads)])
        reads.append((first, last))
        for w in local["segments"][0]["words"]:
            w["start"] += shift - first / 1000
            w["end"] += shift - first / 1000
            w["probability"] = confidence
        return local

    saved = deepcopy(source)
    result = review_quantities(source, 10000, 1000, decode)
    assert source == saved
    return result, reads


@pytest.mark.parametrize(
    "source, heard, uncertain",
    [
        ("Up to seven stop.", "Up to seven stops.", 3),
        ("offers one and a half stop of", "offers one and a half stops of", 5),
        ("with 310 horsepower", "with 300 horsepower", 1),
        ("about 285 pound-feet", "about 295 pound-feet", 1),
        ("about 300 kilowatts", "about 300 horsepower", 2),
        ("around 2,500 RPM", "around 2,000 RPM", 1),
        ("at 1.6 liters", "at 1.5 liters", 1),
        ("at 70mph", "at 60mph", 1),
        ("up to 1 1/2 stop.", "up to 1 1/2 stops.", 4),
    ],
)
def test_time_matched_votes_repair_one_uncertain_word(source, heard, uncertain):
    def tokens(text):
        return [" " + w for w in text.split()]

    data = transcript(tokens(source), [uncertain])
    result, windows = review(data, tokens(heard), tokens(heard))
    assert len(set(windows)) == 2
    assert result["text"] == heard
    corrected = result["segments"][0]
    assert corrected["text"].strip() == heard and "tokens" not in corrected
    words = corrected["words"]
    assert "probability" not in words[uncertain]
    assert [(w["start"], w["end"]) for w in words] == [
        (w["start"], w["end"]) for w in data["segments"][0]["words"]
    ]


@pytest.mark.parametrize(
    "source, votes, uncertain",
    [
        ("one stop less sensitive", "one stops less sensitive", 1),
        ("at 1.0 stop", "at 1.0 stops", 2),
        ("minus one stop", "minus one stops", 2),
        ("with 300 horsepower", "with 295 pound-feet", 1),
        ("with 300 horsepower", "with 295 horsepower", 2),
        ("with 300 horsepower", "with 300 hp", 2),
        ("at 300 hp", "at 300 RPM", 2),
        ("at 1.5 stops", "at one and a half stops", 1),
        ("at seven stop signs", "at seven stops", 2),
        ("count up to seven. Stop.", "count up to seven stops.", 4),
        ("up to seven-stop.", "up to seven stops.", 2),
        ("an X-106 mm", "an X-100 mm", 1),
    ],
)
def test_ambiguous_compound_equivalent_and_singular_are_preserved(source, votes, uncertain):
    data = transcript([" " + w for w in source.split()], [uncertain])
    local = [" " + w for w in votes.split()]
    result, _ = review(data, local, local)
    assert result is data


def test_disagreement_shifted_repetition_and_low_numeric_confidence_preserve_source():
    data = transcript([" 310", " horsepower"], [0])
    yes, no = [" 300", " horsepower"], [" 301", " horsepower"]
    for result, _ in (
        review(data, yes, no),
        review(data, yes, shift=1),
        review(data, yes, confidence=0.6),
    ):
        assert result is data


def test_split_thousands_and_compound_unit_retain_native_tokens():
    data = transcript([" 2", ",500", " RPM"], [1])
    local = [" 2", ",000", " RPM"]
    result, _ = review(data, local, local)
    assert [w["word"] for w in result["segments"][0]["words"]] == local
    torque = transcript([" 295", " pound", "-feet"], [2])
    result, _ = review(torque, [" 295", " pound", " feet"])
    assert result is torque


def test_missing_timing_missing_confidence_high_confidence_and_non_english_skip_decoding():
    data = transcript([" 310", " horsepower"], [0])
    missing = deepcopy(data)
    del missing["segments"][0]["words"][0]["start"]
    unknown = deepcopy(data)
    del unknown["segments"][0]["words"][0]["probability"]
    for item in (missing, unknown, transcript([" 310", " horsepower"]), {**data, "language": "de"}):
        decode = Mock()
        assert review_quantities(item, 4000, 1000, decode) is item
        decode.assert_not_called()
    assert review_quantities(data, 4000, 1000, Mock(side_effect=OSError)) is data


def _price_reading(mid, offset=0):
    left = [(" one", 14.4, 14.6), (" of", 14.6, 14.8), (" these", 14.8, 15)]
    right = [(" next", 17.8, 18), (" year", 18, 18.2), (" in", 18.2, 18.4)]
    words = [
        dict(word=t, start=a - offset, end=b - offset, probability=0.96)
        for t, a, b in left + mid + right
    ]
    text = "".join(w["word"] for w in words)
    return dict(language="en", text=text, segments=[dict(words=words, text=text)])


@pytest.mark.parametrize(
    "confirmation, accepted",
    [
        ((" 40", ",000", " or", " 45", ",000"), True),
        ((" 40", "", " or", " 45", ",000"), False),
        ((" €40", ",000", " or", " €45", ",000"), False),
        ((" 41", ",000", " or", " 45", ",000"), False),
        ((" 40", ",000", " or", " 45", ".000"), False),
        ((" 40", ",000", " to", " 45", ",000"), False),
        ((" 40", ",000", " not", " 45", ",000"), False),
    ],
)
def test_long_amount_requires_independent_matching_quantities(confirmation, accepted):
    source = _price_reading([(" $45", 15, 17.2), (",000", 17.2, 17.8)])
    untouched = deepcopy(source)
    windows = []

    def decode(first, last):
        windows.append((first, last))
        text = (" $40", ",000", " or", " $45", ",000") if len(windows) == 1 else confirmation
        edges = [15, 16.1, 16.5, 16.7, 17.3, 17.7]
        return _price_reading(list(zip(text, edges, edges[1:])), first / 1000)

    result = review_long_amounts(source, 30000, 1000, decode)
    assert len(set(windows)) == 2 and source == untouched
    if accepted:
        assert result["text"] == "one of these $40,000 or $45,000 next year in"
        assert result["segments"][0]["text"] == " " + result["text"]
        assert result["segments"][0]["words"][5]["start"] == 16.5
    else:
        assert result is source


def test_short_amount_and_unconfirmed_anchors_never_change():
    source = _price_reading([(" $45,000", 15, 16.1)])
    decode = Mock()
    assert review_long_amounts(source, 30000, 1000, decode) is source
    decode.assert_not_called()
    source = _price_reading([(" $45,000", 15, 17.8)])
    decode.return_value = _price_reading(
        [(" $40,000", 15, 16.4), (" or", 16.4, 16.7), (" $45,000", 16.7, 17.7)]
    )
    assert review_long_amounts(source, 30000, 1000, decode) is source
