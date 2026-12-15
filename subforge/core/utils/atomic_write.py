"""Small atomic file-write helpers for durable user-facing outputs."""

from __future__ import annotations

import errno
import os
import stat
import tempfile
from pathlib import Path


def atomic_write_bytes(path: str | Path, data: bytes, *, exclusive: bool = False) -> None:
    """Replace *path* atomically after fully flushing a sibling temp file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing_mode = stat.S_IMODE(destination.stat().st_mode) if not exclusive and destination.exists() else None
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if existing_mode is not None:
            os.chmod(temp_path, existing_mode)
        if exclusive:
            # Publish the fully flushed file only if the name is still free,
            # even when another task/process created it during the write.
            try:
                os.link(temp_path, destination)
            except OSError as exc:
                if exc.errno not in (errno.ENOTSUP, errno.EPERM, errno.ENOSYS):
                    raise
                # Volumes without hard links (e.g. exFAT) still support
                # exclusive creation. Never fall back to replacing a file.
                with destination.open("xb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
        else:
            temp_path.replace(destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf-8") -> None:
    """Encode and atomically replace a text file."""
    atomic_write_bytes(path, text.encode(encoding))


def encode_srt_text(text: str) -> bytes:
    """Encode SRT for broad desktop-editor compatibility.

    Word does not reliably detect BOM-less UTF-8 subtitle files, especially on
    Windows. A UTF-8 BOM and CRLF line endings keep the file unambiguous while
    remaining valid SRT for players and subtitle editors.
    """
    normalized = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    return normalized.replace("\n", "\r\n").encode("utf-8-sig")


def atomic_write_srt(path: str | Path, text: str, *, exclusive: bool = False) -> None:
    """Atomically write a Word-compatible UTF-8 SRT file."""
    atomic_write_bytes(path, encode_srt_text(text), exclusive=exclusive)
