"""Parameter compatibility for the official OpenAI Chat Completions API."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse


def adapt_openai_request(
    model: str,
    base_url: str,
    request: dict[str, Any],
    *,
    reasoning_mode: str,
    max_output_tokens: int | None,
) -> dict[str, Any]:
    """Adapt official requests without changing other providers' contracts.

    Output limits include reasoning tokens. Keep the caller's budget rather
    than dropping it to work around a rejected legacy parameter.
    """
    if (urlparse(str(base_url)).hostname or "").lower() != "api.openai.com":
        return request

    adapted = dict(request)
    legacy_limit = adapted.pop("max_tokens", None)
    if max_output_tokens is not None:
        adapted["max_completion_tokens"] = max(1, int(max_output_tokens))
    elif legacy_limit is not None:
        adapted.setdefault("max_completion_tokens", legacy_limit)

    name = str(model).strip().lower()
    if name.startswith("ft:"):
        name = name.split(":", 2)[1]
    if not re.match(r"(?:gpt-[56](?:[.\-]|$)|o[134](?:-|$))", name):
        return adapted

    # Apply only documented effort controls. Older preview/chat/codex/pro
    # variants can have a different contract; leave their effort unspecified.
    floor = None
    if re.match(r"gpt-5(?:-(?:mini|nano))?(?:-\d{4}-\d{2}-\d{2})?$", name):
        floor = "minimal"
    elif re.match(r"gpt-5\.(?:1|2|4|5|6)(?:-\d{4}-\d{2}-\d{2})?$", name):
        floor = "none"
    elif re.match(r"gpt-6(?:\.1)?-(?:astra|sol|terra|luna)(?:-\d{4}-\d{2}-\d{2})?$", name):
        floor = "low" if name.startswith(("gpt-6-astra", "gpt-6.1-sol")) else "none"
    elif re.match(r"(?:o1|o3(?:-mini)?|o4-mini)(?:-\d{4}-\d{2}-\d{2})?$", name):
        floor = "low"

    if floor is not None:
        if reasoning_mode == "disabled":
            adapted["reasoning_effort"] = floor
        elif reasoning_mode == "enabled":
            adapted.setdefault("reasoning_effort", "high")

    # With unspecified effort a model can default to thinking. Sampling fields
    # then fail, including the temperature=0 used by the old connection probe.
    if floor != "none" or adapted.get("reasoning_effort") != "none":
        for parameter in ("temperature", "top_p", "logprobs", "top_logprobs"):
            adapted.pop(parameter, None)
    return adapted
