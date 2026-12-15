"""Read greedy decoder scores without changing the Transcribe 2 token stream."""

from __future__ import annotations

import logging
import math
import re
from typing import Any

logger = logging.getLogger(__name__)


def _lexical_scores(tokenizer, text, ids, probabilities):
    """Map subwords to words only when the tokenizer reproduces the observed IDs."""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if tokens.ids != ids or len(tokens.offsets) != len(probabilities):
        return [None] * len(text.split())
    scores = []
    index = 0
    for match in re.finditer(r"\S+", text):
        parts = []
        while index < len(tokens.offsets) and tokens.offsets[index][0] < match.end():
            left, right = tokens.offsets[index]
            if right > match.end() and text[match.end() : right].strip():
                return [None] * len(text.split())
            if any(c.isalnum() for c in text[left:right]):
                parts.append(probabilities[index])
            index += 1
        valid = parts and all(math.isfinite(p) and 0 <= p <= 1 for p in parts)
        scores.append(min(parts) if valid else None)
    return scores


def _word_scores(network, result, chunks):
    if len(result.segments) != len(chunks) or result.unaligned_words or result.alignment_error:
        return []
    # The aligner can move words across adjacent chunk boundaries. Verify the
    # entire ordered transcript before pairing any low score with a time span.
    native = [w["word"] for s in result.segments for w in s.get("words", [])]
    if native != [w for s in result.segments for w in s["text"].split()]:
        return []
    scores = []
    for segment, (ids, probabilities) in zip(result.segments, chunks):
        if ids and ids[-1] == network.config.eos_token_id:
            ids, probabilities = ids[:-1], probabilities[:-1]
        scores.extend(_lexical_scores(network._tokenizer, segment["text"], ids, probabilities))
    return scores


def generate_scored(network, samples, **options):
    """Observe the worker's one private network for just this generate call.

    MLX Audio returns timings but no probabilities. Keep logits for at most
    one decoder chunk, then retain just its IDs and conditional probabilities.
    An unsupported decoder or token mapping disables edits, never transcription.
    """
    import mlx.core as mx

    decode = getattr(network, "decode", None)
    if not callable(decode) or not hasattr(network, "_tokenizer"):
        return network.generate(samples, **options), []
    chunks = []
    pending = []
    failed = False

    def flush():
        if pending:
            logits = mx.stack(pending).astype(mx.float32)
            ids = mx.argmax(logits, axis=-1)
            peaks = mx.max(mx.softmax(logits, axis=-1), axis=-1)
            mx.eval(ids, peaks)
            chunks.append((ids.tolist(), peaks.tolist()))
            pending.clear()

    def observe(*args, **kwargs):
        nonlocal failed
        output: Any = decode(*args, **kwargs)
        if not failed:
            try:
                if args[0].shape[1] > 1:  # A fresh language/mode prompt.
                    flush()
                pending.append(output[0, -1])
            except Exception:
                failed = True
                pending.clear()
                logger.warning("Transcribe 2 decoder scores unavailable", exc_info=True)
        return output

    try:
        overridden = "decode" in vars(network)
        network.decode = observe
    except (AttributeError, TypeError):
        return network.generate(samples, **options), []
    try:
        result = network.generate(samples, **options)
    finally:
        if overridden:
            network.decode = decode
        else:
            del network.decode
    if not failed:
        try:
            flush()
            return result, _word_scores(network, result, chunks)
        except Exception:
            logger.warning("Transcribe 2 token mapping unavailable", exc_info=True)
    return result, []
