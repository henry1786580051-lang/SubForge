"""Read-only source evidence for contextual subtitle readings."""

from __future__ import annotations

import re


def physical_motion_reference(
    index: int, source: str, sources: dict[int, str], gaps: dict[int, int]
) -> dict:
    motion = re.search(
        r"\b(?:this|that|it|them|windows?|roof|front)\s+(?:to\s+)?go(?:es)?\s+(down|up)\b",
        source,
        re.I,
    )
    if not motion or re.search(
        r"\bgo(?:es)?\s+down\s+(?:in\s+history|well|as\s+one)\b", source, re.I
    ):
        return {}
    if not re.search(
        r"\b(?:prematurely|automatically|manually|button)\b", source, re.I
    ) and not re.search(
        r"\b(?:windows?|roof|tailgate|front)\s+(?:to\s+)?go(?:es)?\s+(?:down|up)\b", source, re.I
    ):
        return {}
    anchors = []
    for i in range(max(1, index - 8), index + 9):
        if any(gaps.get(p, 0) > 20_000 for p in range(min(i, index), max(i, index))):
            continue
        text = sources.get(i, source if i == index else "")
        match = re.search(
            r"\b(?:front[- ](?:end\s+)?lift|front\s+end\s+lift|smart\s+lift|windows?|roof|tailgate)\b",
            text,
            re.I,
        )
        if match:
            anchors.append((abs(i - index), i > index, match.group()))
    if not anchors:
        return {}
    anchor = min(anchors)[2]
    direction = motion.group(1).lower()
    return {
        "source_anchor": anchor,
        "direction": direction,
        "instruction": (
            f"Nearby source explicitly discusses '{anchor}'. Here go {direction} is physical "
            f"{'lowering (下降/降下)' if direction == 'down' else 'raising (升起/抬升)'}, not an event happening. "
            "Resolve the pronoun from that local control context and retain the condition and timing qualifier."
        ),
    }


_REPLY = re.compile(r"^(?:no|nope|yeah|yes|right)(?:\s*[,!.?]|$)", re.I)
_BEGINNING = re.compile(r"\b(?:at the|the) beginning\b|\bat first\b", re.I)
_CHANGE = re.compile(r"\b(?:changed|updated|revised|used to|now offers?)\b", re.I)
_OPENING = re.compile(
    r"\b(?:movie|film|book|chapter|story|episode|video|song|scene|clip|track|speech|race|game|"
    r"recording|sequence|show|timeline|intro|opening)\b",
    re.I,
)


def dialogue_reading(
    index: int, source: str, sources: dict[int, str], gaps: dict[int, int], speakers: dict[int, str]
) -> dict:
    """Supply the nearby exchange for short replies and ambiguous time expressions."""
    reply = _REPLY.search(source)
    temporal = _BEGINNING.search(source)
    comparison = re.match(
        r"^(?:it|this|that)(?: is|['’]s| was) not like (?:the )?.{1,45}[.!?]?$", source, re.I
    )
    trailing_no = re.search(r"[.!?]\s+no[, …]*$", source, re.I)
    if not (reply or temporal or comparison or trailing_no):
        return {}
    nearby = {}
    for step in (-1, 1):
        for distance in range(1, 5):
            i = index + step * distance
            if i not in sources or gaps.get(min(i, i - step), 0) > 4000:
                break
            row = {"source": sources[i]}
            if speakers.get(i):
                row["speaker"] = speakers[i]
            nearby[i] = row
    if not nearby:
        return {}
    before = nearby.get(index - 1, {}).get("source", "")
    after = " ".join(nearby[i]["source"] for i in sorted(nearby) if i > index)
    instructions = []
    comparison_property = ""
    if comparison:
        for i in sorted((i for i in nearby if i < index), reverse=True):
            if re.search(
                r"\b(?:increments?|settings?|speeds?|rates?|levels?|options?|sizes?)\b",
                nearby[i]["source"],
                re.I,
            ):
                comparison_property = nearby[i]["source"]
                break
        instructions.append(
            "Identify the property being compared from the preceding cues. When it is explicit, "
            "repeat the property briefly so the Chinese comparison makes sense on screen. "
            "A bare 不像…那样 leaves out what is being compared. Name the setting, rate or "
            "other property if the previous speaker identified it. Do not invent a missing feature."
        )
    if trailing_no:
        instructions.append(
            "Use the next cue to distinguish a refusal from a restart or the onset of a negative "
            "clause. Preserve the intended negation once without stranding a bare 不 at a cut."
        )
    if reply:
        instructions.append(
            "Read the preceding claim and the continuation. An answer to a question, agreement "
            "with a negative statement, a refusal, and a self-correction can start with the same "
            "word. Express the speaker's stance naturally. Keep corrections and reversals."
        )
    if re.fullmatch(r"no[.!… ]*", source.strip(), re.I) and before:
        continuation = nearby.get(index + 1, {}).get("source", "")
        instructions.append(
            f"Decide what the reply does in this exchange: claim/question = {before!r}, "
            f"evidence immediately after the reply = {continuation!r}. First resolve whether "
            "that evidence supports or contradicts the proposition, including quantities and "
            "examples. If the first speaker denies a feature and the continuation demonstrates "
            "that feature, the reply rejects the denial (不对). If the continuation confirms "
            "the absence, it agrees (对). For a genuine yes/no question answer its predicate "
            "(e.g. 没有). Without decisive evidence keep the reply conservative."
        )
    fragment = re.fullmatch(
        r"(?:(?:no|yes|yeah)[,.!]\s*)?(?:at (?:the beginning|first)|the beginning)"
        r"(?: as well)?(?:[, ]+wasn['’]t it)?[?!. ]*",
        source.strip(),
        re.I,
    )
    history = bool(
        fragment
        and _CHANGE.search(after)
        and not _OPENING.search(" ".join([row["source"] for row in nearby.values()]))
    )
    agreeing_qualifier = bool(
        history
        and re.match(r"no[.!]", source, re.I)
        and re.search(r"\bas well\b", source, re.I)
        and re.search(r"\b(?:not|isn['’]t|wasn['’]t) like\b", before, re.I)
    )
    if agreeing_qualifier:
        instructions.append(
            "The previous comparison is negative. The reply qualifies when that comparison held. "
            "Express that limitation as a complete thought, such as 对，说的是最早那会儿. "
            "A literal 也是 incorrectly suggests a second item being compared."
        )
    if temporal:
        instructions.append(
            "The later change suggests an earlier state. Use a time expression if it modifies "
            "when the claim held. For a tag question, confirm the period in natural speech "
            "(说的是当时，对吧？). Keep each reply under its own key."
            if history
            else "Determine whether the speaker means an earlier state or the opening of a work or event."
        )
    return {
        "nearby_cues": {str(i): nearby[i] for i in sorted(nearby)},
        "instruction": " ".join(instructions),
        "comparison_property_source": comparison_property,
        "earlier_state": history,
        "qualifies_negative_comparison": agreeing_qualifier,
    }
