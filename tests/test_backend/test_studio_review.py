"""Checks for the editable speaker labels and short local audio previews."""

import asyncio
import io
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.api import files, subtitles


@pytest.mark.parametrize("suffix", ["srt", "vtt", "ass"])
def test_saved_roles_survive_edit_and_reload(tmp_path, suffix):
    path = tmp_path / f"edit.{suffix}"
    path.touch()
    parts = [
        {"id": 1, "start": "00:00:01.000", "end": "00:00:01.820",
         "text": "Hey!", "translated": "", "speaker": "Speaker 2"},
        {"id": 2, "start": "00:00:02.000", "end": "00:00:03.020",
         "text": "What's up?", "translated": "最近怎么样？", "speaker": "Speaker 1"},
        {"id": 3, "start": "00:00:03.200", "end": "00:00:04.460",
         "text": "Turn left.", "translated": "左转。", "speaker": "Navigation"},
    ]
    for _ in range(2):
        request = subtitles.SaveRequest(file_path=str(path), segments=parts)
        asyncio.run(subtitles.save_subtitle(request))
        assert asyncio.run(subtitles.load_subtitle(str(path)))["segments"] == parts
        assert request.segments == parts
    assert "[Speaker" not in subtitles.segments_to_srt(parts)


@pytest.mark.parametrize("start,duration", [(-1, 100), (100, 0), (0, 30001)])
def test_unbounded_audio_is_rejected(start, duration):
    with pytest.raises(ValidationError):
        files.PreviewRequest(file_path="clip.mp3", start_ms=start, duration_ms=duration)


def test_local_preview_is_bounded_and_decodable(tmp_path, monkeypatch):
    original = tmp_path / "two speakers.mp3"
    original.touch()

    def ffmpeg(cmd, **opts):
        assert opts["timeout"] <= 12
        assert cmd[cmd.index("-i") + 1] == str(original)
        assert cmd[cmd.index("-protocol_whitelist") + 1] == "file"
        assert cmd[cmd.index("-ss") + 1] == "71.780"
        assert cmd[cmd.index("-t") + 1] == "0.690"
        return SimpleNamespace(returncode=0, stdout=bytes(16560 * 2))

    monkeypatch.setattr(files.subprocess, "run", ffmpeg)
    result = files.preview_audio(
        files.PreviewRequest(file_path=str(original), start_ms=71780, duration_ms=690)
    )
    assert result.media_type == "audio/wav"
    with wave.open(io.BytesIO(result.body)) as clip:
        assert clip.getframerate() == 24000
        assert clip.getnframes() == 16560
    assert list(tmp_path.iterdir()) == [original]


def test_preview_without_audio_or_permission(tmp_path, monkeypatch):
    path = tmp_path / "subs.srt"
    path.touch()
    req = files.PreviewRequest(file_path=str(path), start_ms=0, duration_ms=600)
    with pytest.raises(HTTPException) as err:
        files.preview_audio(req)
    assert err.value.status_code == 415

    def reject(_path):
        raise ValueError("denied")

    monkeypatch.setattr(files, "validate_path", reject)
    with pytest.raises(HTTPException) as err:
        files.preview_audio(req)
    assert err.value.status_code == 403
