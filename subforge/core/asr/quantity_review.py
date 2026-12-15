"""Re-decode uncertain English measurements before forced alignment."""

import logging
import math
import re
import subprocess
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from .asr_data import DEFAULT_NUMERIC_WORD_CAP_MS
from .compound_numbers import number_to_english
from .speech_gap_repair import corroborates, word_key

logger = logging.getLogger(__name__)

# Aliases identify equivalent units. Families delimit plausible unit alternatives.
_FAMILIES = {
    "exposure": ("stop",),
    "length": (
        "millimeter|mm|millimetre",
        "centimeter|cm|centimetre",
        "meter|m|metre",
        "kilometer|km|kilometre",
        "mile|mi",
        "inch|inches",
        "foot|feet|ft",
    ),
    "time": ("millisecond|ms", "second|sec", "minute|min", "hour|hr"),
    "speed": ("mph|miles per hour", "kph|km/h|kmh|kilometers per hour"),
    "power": ("horsepower|hp", "kilowatt|kw", "watt|w"),
    "torque": ("pound-feet|pound feet|lb-ft", "newton-meters|newton meters|nm"),
    "rotation": ("rpm|revolutions per minute",),
    "volume": ("liter|litre|l", "gallon|gal"),
    "mass": ("pound|lb|lbs", "kilogram|kg", "gram|g"),
    "image": ("megapixel|mp",),
    "rate": ("fps|frames per second",),
    "frequency": ("hertz|hz", "kilohertz|khz"),
    "ratio": ("percent|%",),
}
_COUNTABLE = set(
    "stop millimeter millimetre centimeter centimetre meter metre kilometer kilometre mile inch foot millisecond second minute hour kilowatt watt liter litre gallon pound kilogram gram megapixel".split()
)
_UNITS = {}
for _family, _forms in _FAMILIES.items():
    for _form in _forms:
        _aliases = _form.split("|")
        for _alias in _aliases:
            _number = "one" if _alias in _COUNTABLE else ""
            if _alias in ("feet", "inches"):
                _number = "many"
            _UNITS[_alias] = (_family, _aliases[0], _number)
            if _alias in _COUNTABLE and _alias not in ("foot", "inch"):
                _UNITS[_alias + "s"] = (_family, _aliases[0], "many")

_SMALL = "one two three four five six seven eight nine".split()
_SMALL_RE = "(?:" + "|".join(_SMALL) + ")"
_TENS = r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
_UNDER_100 = rf"(?:{_TENS}(?:[ -]{_SMALL_RE})?|{_SMALL_RE}|zero|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
_HUNDREDS = rf"(?:{_SMALL_RE} hundred(?: (?:and )?{_UNDER_100})?|{_UNDER_100})"
_CARDINAL = rf"(?:{_HUNDREDS} thousand(?: (?:and )?{_HUNDREDS})?|{_HUNDREDS})"
_DIGITS = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_FRACTION = r"(?:\d+ )?\d{1,4}/[1-9]\d{0,3}"
_QUANTITY = rf"(?:minus |negative |[+-])?(?:{_FRACTION}|{_DIGITS}|{_CARDINAL})(?: and (?:a|one) (?:half|quarter)| point (?:zero|{_SMALL_RE})(?: (?:zero|{_SMALL_RE}))*)?"
_UNIT_PATTERN = "|".join(re.escape(s) for s in sorted(_UNITS, key=len, reverse=True))
_MEASURE = re.compile(
    rf"(?<![\w./,+$%-])(?P<count>{_QUANTITY})\s*(?P<unit>{_UNIT_PATTERN})(?![\w/-])", re.I
)


def _value(text):
    text = text.lower().replace("negative ", "minus ")
    text = re.sub(r"^-(?=\d)", "minus ", text)
    text = text.removeprefix("+")

    def decimal_fraction(match):
        whole, ratio = match[0].split() if " " in match[0] else ("0", match[0])
        value = int(whole) + Fraction(ratio)
        return str(Decimal(value.numerator) / Decimal(value.denominator))

    text = re.sub(_FRACTION, decimal_fraction, text)
    text = re.sub(
        r"\d[\d,.]*",
        lambda m: number_to_english(
            m[0].rstrip("0").rstrip(".") if "." in m[0] else m[0], allow_year=False
        )
        or m[0],
        text,
    )
    text = re.sub(r" and (?:a|one) half$", " point five", text)
    text = re.sub(r" and (?:a|one) quarter$", " point two five", text)
    return text.replace("-", " ").replace(" and ", " ")


@dataclass(frozen=True)
class Field:
    text: str
    start: int  # character offset in the native segment
    first: int  # inclusive word indices
    last: int


@dataclass(frozen=True)
class Measurement:
    count: Field
    unit: Field

    @property
    def key(self):
        return _value(self.count.text), _UNITS[self.unit.text.lower()]


def _measurements(text, words):
    # MLX may emit "2" + ",000" or "pound" + "-feet". Preserve this mapping.
    raw = "".join(w.get("word", "") for w in words)
    if not raw.strip() or raw.strip() != text.strip():
        return
    ends = []
    pos = 0
    for word in words:
        pos += len(word["word"])
        ends.append(pos)

    for match in _MEASURE.finditer(raw):

        def field(name):
            a, b = match.span(name)
            return Field(match[name], a, bisect_right(ends, a), bisect_right(ends, b - 1))

        count, unit = field("count"), field("unit")
        # An adjective or command can legitimately be singular ("seven stop signs").
        following = raw[match.end() :]
        if (
            unit.text.lower() == "stop"
            and re.match(r"\s+\w", following)
            and not re.match(
                r"\s+(?:of|better|more|less|slower|faster|longer|shorter|lighter|darker)\b",
                following,
                re.I,
            )
        ):
            continue
        # Never take the tail of a range, model identifier or split fraction.
        if re.search(
            r"(?:\bpoint|\bminus|\bnegative|\d\s*[-–/]|\bhalf)\s*$", raw[: match.start()], re.I
        ):
            continue
        yield Measurement(count, unit)


def _uncertain(word):
    probability = word.get("probability")
    return isinstance(probability, (int, float)) and 0 <= probability < 0.8


def _low(words, field):
    return any(_uncertain(w) for w in words[field.first : field.last + 1])


def _bounds(words, field):
    a, b = words[field.first].get("start"), words[field.last].get("end")
    if all(isinstance(t, (float, int)) and math.isfinite(t) for t in (a, b)) and 0 <= a < b:
        return a, b
    return None


def _vote(decoded, offset, original, original_words):
    hits = []
    for segment in decoded.get("segments") or []:
        words = segment.get("words") or []
        for measure in _measurements(segment.get("text", ""), words):
            for left, right in ((original.count, measure.count), (original.unit, measure.unit)):
                a, b = _bounds(original_words, left)
                bounds = _bounds(words, right)
                if not bounds:
                    break
                overlap = min(b, bounds[1] + offset) - max(a, bounds[0] + offset)
                if overlap < 0.25 * min(b - a, bounds[1] - bounds[0]):
                    break
            else:
                hits.append((measure, words))
    return hits[0] if len(hits) == 1 else None


def _propose(original, words, heard, local_words):
    value, (family, unit, form) = original.key
    other, (other_family, other_unit, other_form) = heard.key
    if family != other_family:
        return None
    unit_changed = unit != other_unit or (form and other_form and form != other_form)
    if (value != other) == bool(unit_changed):
        return None  # Either already equivalent, or both parts changed.
    singular = other.removeprefix("minus ") == "one"
    if other_form and singular != (other_form == "one"):
        return None
    if unit_changed:
        field, evidence = original.unit, heard.unit
    else:
        field, evidence = original.count, heard.count
    if not _low(words, field):
        return None
    if value != other or unit != other_unit:
        if not all(
            w.get("probability", 0) >= 0.8 for w in local_words[evidence.first : evidence.last + 1]
        ):
            return None
    # Only change the interior of one low-confidence native word. Re-tokenizing
    # a phrase would invalidate its existing per-word timestamps.
    old, new = field.text, evidence.text
    if old.isupper():
        new = new.upper()
    elif old.istitle():
        new = new[:1].upper() + new[1:]
    prefix = 0
    while prefix < min(len(old), len(new)) and old[prefix] == new[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(len(old), len(new)) - prefix and old[-1 - suffix] == new[-1 - suffix]:
        suffix += 1
    start, end = field.start + prefix, field.start + len(old) - suffix
    replacement = new[prefix : len(new) - suffix]
    pos = sum(len(w["word"]) for w in words[: field.first])
    for i in range(field.first, field.last + 1):
        word = words[i]["word"]
        if pos <= start <= end <= pos + len(word) and _uncertain(words[i]):
            updated = word[: start - pos] + replacement + word[end - pos :]
            if len(updated.split()) == 1 and re.search(r"\w", updated):
                return i, updated
        pos += len(word)
    return None


def _review(sample_count, rate, decode_window, words, measure):
    count, unit = _bounds(words, measure.count), _bounds(words, measure.unit)
    if not count or not unit or not 0 < unit[1] - count[0] <= 5 or unit[1] > sample_count / rate:
        return None
    onset = count[0]
    if measure.count.first:
        prev = words[measure.count.first - 1].get("start")
        if isinstance(prev, (int, float)) and 0 <= onset - prev <= 0.30:
            onset = prev
    previous = proposal = None
    for lead, tail in ((0.15, 0.25), (0.25, 0.40)):
        window = (
            max(0, round((onset - lead) * rate)),
            min(sample_count, round((unit[1] + tail) * rate)),
        )
        if window == previous:
            return None
        first, last = window
        vote = _vote(decode_window(first, last), first / rate, measure, words)
        if not vote:
            return None
        edit = _propose(measure, words, *vote)
        if not edit or (previous is not None and edit != proposal):
            return None
        previous, proposal = window, edit
    return proposal


_GROUPED_AMOUNT = re.compile(r"([$€£])(\d{1,3}(?:,\d{3})+)")
_AMOUNT_ALTERNATIVES = re.compile(
    r"([$€£]?)(\d{1,3}(?:,\d{3})+) (or|to) ([$€£]?)(\d{1,3}(?:,\d{3})+)"
)


def _read_amounts(decoded, offset, before, after, currency, original):
    """Locate one reading between the same three words on each side."""
    if decoded.get("language", "en") != "en" or decoded.get("coverage_issues"):
        return None
    local = [
        dict(w, start=round(w["start"] + offset, 3), end=round(w["end"] + offset, 3))
        for segment in decoded.get("segments", [])
        for w in segment.get("words", [])
    ]

    def edge(anchor):
        hits = [
            i
            for i in range(len(local) - 2)
            if all(
                word_key(w)
                and word_key(w) == word_key(local[i + j])
                and abs(w["start"] - local[i + j]["start"]) <= 0.2
                and abs(w["end"] - local[i + j]["end"]) <= 0.2
                for j, w in enumerate(anchor)
            )
        ]
        return hits[0] if len(hits) == 1 else None

    left, right = edge(before), edge(after)
    if left is None or right is None or left + 3 >= right:
        return None
    phrase = local[left + 3:right]
    match = _AMOUNT_ALTERNATIVES.fullmatch("".join(w["word"] for w in phrase).strip())
    if not match:
        return None
    first, a, _, second, b = match.groups()
    if first != second or first not in ("", currency) or a == b or original not in (a, b):
        return None
    if any(w["end"] <= w["start"] for w in phrase) or any(
        x["end"] > y["start"] for x, y in zip(phrase, phrase[1:])
    ):
        return None
    return phrase, bool(first)


def review_long_amounts(result, sample_count, rate, decode_window):
    """Verify a stretched currency token before alignment can mask the speech gap."""
    if result.get("language") != "en":
        return result
    segments = list(result.get("segments") or [])
    # At most one pair of short independent reads per ASR chunk.
    for index, segment in enumerate(segments):
        words = segment.get("words") or []
        for i in range(3, len(words) - 3):
            # MLX may emit the thousands separator as a second token.
            stop = i + 1
            if str(words[stop].get("word", "")).startswith(","):
                stop += 1
            if stop + 3 > len(words):
                continue
            start, end = words[i].get("start"), words[stop - 1].get("end")
            if start is None or end is None:
                continue
            # Require at least a second of unexplained time beyond the normal cap.
            cap = start + DEFAULT_NUMERIC_WORD_CAP_MS / 1000
            if end - cap < 1 or end - start > 6:
                continue
            match = _GROUPED_AMOUNT.fullmatch("".join(w["word"] for w in words[i:stop]).strip())
            if not match or "".join(w["word"] for w in words).strip() != segment["text"].strip():
                continue
            before, after = words[i - 3:i], words[stop:stop + 3]
            reads = []
            windows = set()
            for padding in (6, 10):
                left = max(0, round((cap - padding) * rate))
                right = min(sample_count, round((end + padding) * rate))
                if (left, right) in windows:
                    return result
                windows.add((left, right))
                try:
                    vote = _read_amounts(
                        decode_window(left, right), left / rate, before, after, *match.groups()
                    )
                except Exception:
                    logger.warning("Amount audio check unavailable", exc_info=True)
                    return result
                if not vote:
                    return result
                reads.append(vote)
            if not corroborates(reads[0][0], reads[1][0]):
                return result
            for phrase, explicit in reads:
                if (
                    not explicit
                    or phrase[0]["start"] < before[-1]["end"]
                    or phrase[-1]["end"] > after[0]["start"]
                ):
                    continue
                revised = words[:i] + phrase + words[stop:]
                text = "".join(w["word"] for w in revised)
                segments[index] = dict(segment, words=revised, text=text)
                segments[index].pop("tokens", None)
                return {
                    **result,
                    "segments": segments,
                    "text": " ".join(s["text"].strip() for s in segments),
                }
            return result
    return result


def review_quantities(result, sample_count, sample_rate, decode_window):
    """Change one disputed field only when two unprompted, time-matched reads agree."""
    if result.get("language") != "en":
        return result
    segments = list(result.get("segments") or [])
    candidates = []
    for index, segment in enumerate(segments):
        words = segment.get("words") or []
        for measure in _measurements(segment.get("text", ""), words):
            if _low(words, measure.count) or _low(words, measure.unit):
                candidates.append((index, measure))

    # Check suspect agreement first so genuine low-confidence but grammatical
    # readings do not exhaust the budget before a noisy missing suffix.
    def priority(item):
        value, (_, _, form) = item[1].key
        return 0 if form == "one" and value != "one" else 1

    changes = {}
    budget = min(32, max(4, math.ceil(sample_count / sample_rate / 60) * 2)) if candidates else 0
    for index, measure in sorted(candidates, key=priority)[:budget]:
        words = segments[index]["words"]
        try:
            edit = _review(sample_count, sample_rate, decode_window, words, measure)
        except Exception:
            logger.warning("Quantity audio check unavailable", exc_info=True)
            break
        if edit:
            word_index, updated = edit
            changes.setdefault(index, {})[word_index] = updated
    for index, edits in changes.items():
        segment = segments[index]
        words = list(segment["words"])
        for i, updated in edits.items():
            words[i] = dict(words[i], word=updated)
            words[i].pop("probability", None)
        text = segment["text"]
        first = len(text) - len(text.lstrip())
        end = len(text.rstrip())
        revised = "".join(w["word"] for w in words).strip()
        segments[index] = dict(segment, words=words, text=text[:first] + revised + text[end:])
        segments[index].pop("tokens", None)
    if not changes:
        return result
    return {**result, "segments": segments, "text": " ".join(s["text"].strip() for s in segments)}


def read_source_window(path, first, last, sample_rate):
    """Read only the requested portion of the original, even for a retried subchunk."""
    import numpy as np

    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-ss",
            str(first / sample_rate),
            "-i",
            str(path),
            "-t",
            str((last - first) / sample_rate),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if len(samples) < last - first - 1:
        raise ValueError("Original audio does not cover the requested quantity window")
    return samples[: last - first]
