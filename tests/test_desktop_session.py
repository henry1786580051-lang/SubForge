"""Desktop working copies and crash snapshots use only isolated temporary files."""

import json
import sys
from pathlib import Path

import pytest

from desktop_session import DesktopDocuments, DraftJournal, write_copy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
ROW = {
    "id": 1,
    "text": "Greetings",
    "translated": "你好",
    "speaker": "Speaker 2",
    "start": "00:00:00,310",
    "end": "00:00:02,500",
}


def test_only_latest_checkpoint_survives_and_old_writes_cannot_resurrect_it(tmp_path):
    journal = DraftJournal(tmp_path)
    assert journal.write(4, "/not/an/authorized/path/edit.srt", [ROW])
    assert not journal.write(2, "old.srt", [])
    doc = json.loads(journal.path.read_text())
    assert doc == {"name": "edit.srt", "segments": [ROW]}
    assert journal.write(5, "edit.srt", None)
    assert not journal.write(4, "edit.srt", [ROW])
    assert not journal.path.exists()


def test_recovery_requires_a_choice_and_does_not_restore_a_destination(tmp_path):
    old = DraftJournal(tmp_path)
    old.write(1, "clip.srt", [ROW])
    old_path = tmp_path / "draft-98765432-stale.json"
    old.path.rename(old_path)
    new = DraftJournal(tmp_path)
    assert new.restore(lambda _: "cancel") is None
    assert old_path.exists()
    assert new.restore(lambda _: "restore") == {"name": "clip.srt", "segments": [ROW]}
    assert new.path.is_file() and not old_path.exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS process check")
def test_live_editor_drafts_are_private_to_their_own_session(tmp_path):
    active = DraftJournal(tmp_path)
    active.write(1, "clip.srt", [ROW])
    (tmp_path / "draft-98765432-invalid.json").write_text('{"name":"/bad.srt","segments":[{}]}')
    assert DraftJournal(tmp_path).restore(lambda _: pytest.fail("invalid recovery")) is None
    assert active.path.exists()


@pytest.mark.parametrize("ext", ["srt", "vtt", "ass"])
def test_save_copy_serializes_bilingual_roles_without_altering_input(tmp_path, ext):
    target = tmp_path / f"review.{ext}"
    assert write_copy(target, [dict(ROW)]) == target.resolve()
    result = target.read_text(encoding="utf-8-sig")
    assert "[Speaker 2] 你好" in result and "Greetings" in result


def test_save_copy_preserves_destination_on_invalid_type_or_timing(tmp_path):
    target = tmp_path / "original.srt"
    target.write_text("previous")
    from fastapi import HTTPException

    with pytest.raises(HTTPException):
        write_copy(target, [{**ROW, "start": "invalid"}])
    with pytest.raises(ValueError):
        write_copy(target.with_suffix(".mp3"), [ROW])
    assert target.read_text() == "previous"


def test_close_approval_cannot_be_prearmed_from_web_content(tmp_path, monkeypatch):
    api = DesktopDocuments()
    api._journal = DraftJournal(tmp_path)
    api._ready = True
    api.finish_close(True)
    assert not api._permit_close
    if sys.platform == "darwin":
        import desktop_macos

        attempts = []
        monkeypatch.setattr(desktop_macos, "request_close", attempts.append)
        assert not api._should_close()
        assert not api._should_close()
        assert attempts == [api]
        api.finish_close(False)
        assert not api._closing and not api._permit_close
