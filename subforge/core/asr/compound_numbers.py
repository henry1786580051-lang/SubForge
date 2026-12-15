"""Numeric forms shared by speech alignment, quantity review and duration safeguards."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TireSize:
    width: int
    aspect: int
    construction: str
    rim: int

    @property
    def part_units(self) -> tuple[int, int]:
        def short_number_units(value: int) -> int:
            return 1 if value < 20 or value % 10 == 0 else 2

        remainder = self.width % 100
        width_units = (
            2 if remainder == 0 else (3 if remainder < 10 else 1 + short_number_units(remainder))
        )
        return (
            width_units + short_number_units(self.aspect),
            len(self.construction) + short_number_units(self.rim),
        )

    @property
    def spoken_units(self) -> int:
        return sum(self.part_units)


def parse_tire_size(text: str) -> TireSize | None:
    """Require the full size syntax, so ranges, years and model IDs stay distinct."""
    core = text.strip().strip(".,;:!?()[]{}\"'，。！？；：")
    match = re.fullmatch(r"(\d{3})[/-](\d{2})\s*(ZR|R)(\d{2})", core, re.IGNORECASE)
    if not match:
        return None
    width, aspect, construction, rim = match.groups()
    size = TireSize(int(width), int(aspect), construction.upper(), int(rim))
    if not (
        125 <= size.width <= 395
        and size.width % 5 == 0
        and 20 <= size.aspect <= 95
        and size.aspect % 5 == 0
        and 10 <= size.rim <= 30
    ):
        return None
    return size


_SMALL_NUMBERS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def integer_to_english(value: int) -> str:
    if value < 0:
        return f"minus {integer_to_english(-value)}"
    if value < 20:
        return _SMALL_NUMBERS[value]
    if value < 100:
        tens, remainder = divmod(value, 10)
        return _TENS[tens] if not remainder else f"{_TENS[tens]} {_SMALL_NUMBERS[remainder]}"
    if value < 1000:
        hundreds, remainder = divmod(value, 100)
        result = f"{_SMALL_NUMBERS[hundreds]} hundred"
        return result if not remainder else f"{result} {integer_to_english(remainder)}"
    for scale, name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")):
        if value >= scale:
            leading, remainder = divmod(value, scale)
            result = f"{integer_to_english(leading)} {name}"
            return result if not remainder else f"{result} {integer_to_english(remainder)}"
    return " ".join(_SMALL_NUMBERS[int(digit)] for digit in str(value))


def number_to_english(value: str, *, allow_year: bool = True) -> str | None:
    compact = value.replace(",", "")
    if not re.fullmatch(r"\d+(?:\.\d+)?", compact):
        return None
    if "." in compact:
        whole, fraction = compact.split(".", 1)
        return f"{integer_to_english(int(whole))} point {' '.join(_SMALL_NUMBERS[int(d)] for d in fraction)}"
    number = int(compact)
    if allow_year and len(compact) == 4 and 1900 <= number <= 2099:
        first, second = divmod(number, 100)
        if second == 0:
            return f"{integer_to_english(first)} hundred"
        if number < 2000:
            return f"{integer_to_english(first)} {integer_to_english(second)}"
        if number < 2010:
            return f"two thousand {integer_to_english(second)}"
        return f"twenty {integer_to_english(second)}"
    return integer_to_english(number)
