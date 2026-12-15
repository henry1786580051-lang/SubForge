"""Strong Chinese defects with an independently visible source dependency."""

from __future__ import annotations

import re

from subforge.core.split.syntax_units import superlative_relative_clause, unit_dependency
from subforge.core.split.vehicle_names import splits_vehicle_name

from .visible_pause import BoundarySignalMatch, _match

_EXPERIENCE_SUBJECTS = {
    "i": r"我(?!们)", "we": "我们", "you": r"(?:你们|你|您)",
    "they": r"(?:他们|她们|它们)", "he": r"他(?!们)",
    "she": r"她(?!们)", "it": r"它(?!们)",
}


def repeats_source_experience(source: str, following: str, left: str, right: str) -> bool:
    """Shortlist two assertions of the one source-owned perfect experience.

    The actor and past-aspect frame survive intervening lifetime modifiers and
    paraphrases. This nominates a joint repair; it never deletes target words.
    """
    frame = superlative_relative_clause(source, following)
    if frame is None:
        return False
    actor, verb = frame
    # Preserve an experience that is itself spoken in the preceding source.
    if re.search(rf"\b{re.escape(verb)}\b", source, re.I) or re.search(
        rf"\b{actor}(?:['’](?:ve|s)|\s+(?:have|has))\b", source, re.I
    ):
        return False
    actor_pattern = _EXPERIENCE_SUBJECTS[actor]
    pattern = rf"{actor_pattern}[^，。！？；：,.!?;:]{{0,14}}[\u3400-\u9fff][过過]"
    return bool(re.search(pattern, left) and re.search(pattern, right))


def negated_exception(source: str, following: str) -> bool:
    """An exception followed by a judgment about an object, not physical inability."""
    return bool(
        re.search(r"\bnot (?:really )?(?:touching|seeing|finding) anything\b", source, re.I)
        and re.match(r"^(?:apart from|except for)\b.*\b(?:think|feel|believe)\b", following, re.I)
    )


def misplaced_exception_scope(source: str, following: str, left: str, right: str) -> bool:
    """A physical inability followed by an affirmative judgment reverses the scope."""
    return bool(
        negated_exception(source, following)
        and re.search(
            r"(?:(?:摸|碰|接触|看|找)不到|不[会會](?:真正|真的)?(?:碰到|摸到|接触到?|看到|找到))"
            r"(?:什[么麼]|任何)(?:[^，。！？,!?]{0,10})[，。！？,!? ]*$", left.strip()
        )
        and right.strip().startswith("除了")
    )


def detect_source_unit_boundary(
    source: str, following: str, left: str, right: str
) -> BoundarySignalMatch | None:
    a, b = (
        re.sub(r"[\s，。！？；：、,.!?;:…]+", "", left),
        re.sub(r"[\s，。！？；：、,.!?;:…]+", "", right),
    )
    unit = unit_dependency(source, following)
    kind = unit[0] if unit else ""
    frame = superlative_relative_clause(source, following)
    bare_experience = bool(
        frame
        and re.fullmatch(
            rf"{_EXPERIENCE_SUBJECTS[frame[0]]}.{{0,14}}[过過]的(?:(?!最)[\u3400-\u9fff]){{0,4}}",
            b,
        )
    )
    stranded_actor = bool(
        frame
        and not re.search(rf"\b{frame[0]}\b", source, re.I)
        and re.search(_EXPERIENCE_SUBJECTS[frame[0]], a)
        and not re.search(_EXPERIENCE_SUBJECTS[frame[0]], b)
        and re.match(r"^[\u3400-\u9fff]{1,4}[过過]", b)
    )
    broken = bool(
        repeats_source_experience(source, following, left, right)
        or misplaced_exception_scope(source, following, left, right)
        or (
            kind == "protected_phrase"
            and (
                (a.endswith(("接触", "接觸")) and b.startswith(("除了", "除去")))
                or (a.endswith(("上", "里", "裡")) and re.match(r"^很[长長][时時][间間][后後]", b))
                or (re.search(r"[让讓].{1,6}$", a) and re.match(r"^[高低快慢好差]一[些点點]", b))
            )
        )
        or (
            re.search(r"\bshare$", source, re.I)
            and re.match(r"^(?:a |the )?platform\b", following, re.I)
            and a.endswith("共用")
        )
        or (
            re.search(r"\bpicked\.?$", source, re.I)
            and re.match(r"^up on\b", following, re.I)
            and re.search(r"[选選](?:择|擇|中|了)?(?:它|这|這)", a)
        )
        or (kind == "invitation" and a.endswith(("我们", "我們", "咱们", "咱們")))
        or (
            kind == "measured_comparison"
            and re.search(r"(?:[档檔挡擋级級]|分[贝貝])半?$", a)
            and b.startswith(("更", "較", "较"))
        )
        or bare_experience
        or stranded_actor
        or (
            kind == "superlative_relative"
            and (
                (re.search(r"[过過]的$", a) and b.startswith("最"))
                or (re.search(r"最.{1,8}的$", a) and b.startswith("之一"))
            )
        )
        or (
            kind == "nominal_head"
            and a.endswith("的")
            and re.match(r"^(?:特点|做法|系统|设计|功能|方式)", b)
        )
        or (
            kind == "conditional_complement"
            and re.search(
                r"(?:如果|假如|要是|若)(?:你|您|我|我们|他们)?(?:想|希望|打算|要|需要)$", a
            )
        )
        or (kind == "trailing_qualification" and re.match(r"^(?:或)?(?:之类|什么的|等等)", b))
        or (
            kind in {"modal_adverb_predicate", "aspect_predicate"}
            and re.search(r"(?:会|将|已经|正在|开始|提前|预先|主动|自动|能够|可以)$", a)
            and re.match(r"^(?:开始|继续|抬升|升起|降下|降低|提升|移动|调整|打开|关闭)", b)
        )
        or (
            kind == "lexical_atom"
            and re.search(r"\bflat\b", source, re.I)
            and a.endswith("水平")
            and b.startswith("对置")
        )
        or (
            kind == "lexical_atom"
            and re.search(r"\bdoor$", source, re.I)
            and a.endswith("门")
            and b.startswith("袋")
        )
        or (
            kind == "lexical_atom"
            and re.search(r"\bhybrid$", source, re.I)
            and a.endswith(("跟", "与", "和", "比"))
        )
        or (
            kind == "lexical_atom"
            and re.search(r"\bfeel$", source, re.I)
            and a.endswith(("我觉得", "我感觉"))
            and b.startswith(("觉得", "感觉"))
        )
        or (
            splits_vehicle_name(source, following)
            and re.search(r"\b(?:Turbo|Carrera)\b", source, re.I)
            and re.match(r"^[ST](?![A-Za-z0-9])", right)
        )
    )
    if broken:
        return _match("source-backed Chinese syntax unit is split")
    return None
