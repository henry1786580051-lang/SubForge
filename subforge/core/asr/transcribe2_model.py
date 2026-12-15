"""Pinned, local-only MLX Transcribe 2 model identity and integrity checks."""

from __future__ import annotations

import hashlib
import platform
import sys
from functools import lru_cache
from pathlib import Path

MODEL_ID = "cohere-transcribe-2.0-bf16"
REPO = f"mlx-community/{MODEL_ID}"
REVISION = "238024eb52ebbcdda2d2aa90dc5c6bc8f178106b"
LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")

# Bytes and SHA-256 for every runtime resource in this specific MLX conversion.
FILES = {
    "alignment_tokenizer/tokenizer.json": (
        1639617,
        "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587",
    ),
    "alignment_tokenizer/tokenizer_config.json": (
        269,
        "0c661b8af99274bf302673793b8e85ae90050d330a8be42cf121f61c64c75f68",
    ),
    "chat_template.jinja": (
        1921,
        "54a355aeca36937a3152140f93316847497717c68bdcbd534ec0db154812746c",
    ),
    "config.json": (2219, "f989e33a0a032cf1a0b7a8dceedfb9d11cda1c574fe18aa2f166b4ad399b9f64"),
    "generation_config.json": (
        250,
        "66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4",
    ),
    "model.safetensors": (
        4337240906,
        "3aea0f0a85df41caa8b7d44f9d684fa350a1cf2c6aac21327c8976c26561c0b3",
    ),
    "model.safetensors.index.json": (
        144011,
        "1a3405606c020c4f01f697621b085d576df1fa028cc1c7af1c782b2201c8c1aa",
    ),
    "processor_config.json": (
        1187,
        "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773",
    ),
    "special_tokens_map.json": (
        4086,
        "d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf",
    ),
    "tokenizer.json": (1816684, "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"),
    "tokenizer_config.json": (
        4238,
        "9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3",
    ),
}


def supported() -> bool:
    return (
        sys.version_info >= (3, 11)
        and platform.system() == "Darwin"
        and platform.machine() == "arm64"
    )


@lru_cache(maxsize=64)
def _digest(path: Path, identity: tuple[int, ...]) -> str:
    # The stat identity is part of the key so replacing even a same-size weight
    # invalidates verification, without rehashing 4 GB on each UI refresh.
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def verified_file(root: Path, name: str) -> bool:
    size, digest = FILES[name]
    path = root / name
    try:
        info = path.stat()
        return (
            path.is_file()
            and info.st_size == size
            and _digest(
                path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            )
            == digest
        )
    except OSError:
        return False


def ready(root: Path) -> bool:
    return all(verified_file(root, name) for name in FILES)
