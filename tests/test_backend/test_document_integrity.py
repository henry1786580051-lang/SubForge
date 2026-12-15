"""Exercise real editor and disk boundaries with disposable documents."""

import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.api import subtitles

from desktop_session import write_copy
from subforge.core.asr.asr_data import ASRData, ASRDataSeg, ASRWord
from subforge.core.entities import SubtitleLayoutEnum
from subforge.core.utils.cache import get_subtitle_language_cache


def load(path):
    return asyncio.run(subtitles.load_subtitle(str(path)))["segments"]


def save(path, rows):
    return asyncio.run(subtitles.save_subtitle(subtitles.SaveRequest(file_path=str(path), segments=rows)))


@pytest.mark.parametrize("suffix", ["", "_processed", "_recovery"])
def test_concurrent_automatic_results_never_replace_manual_file(tmp_path, suffix):
    path = tmp_path / f"take{suffix}.srt"
    original = b"MANUAL EDIT"
    path.write_bytes(original)

    def publish(i):
        result = ASRData([ASRDataSeg(f"take {i}", 5, 1000)])
        return result.save_new_srt(path)

    with ThreadPoolExecutor(max_workers=5) as pool:
        files = list(pool.map(publish, range(8)))
    assert path.read_bytes() == original
    assert len(set(files)) == 8
    assert [load(item)[0]["text"] for item in files] == [f"take {i}" for i in range(8)]
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(FileExistsError):
        ASRData([]).save_new_srt(path, numbered=False)


def test_no_clobber_when_another_writer_wins_the_race(tmp_path, monkeypatch):
    import os

    path = tmp_path / "take.srt"
    link = os.link

    def race(temp, target):
        if target == path:
            path.write_text("another process")
        return link(temp, target)

    monkeypatch.setattr(os, "link", race)
    result = ASRData([ASRDataSeg("new result", 0, 1000)]).save_new_srt(path)
    assert result.name == "take (2).srt" and path.read_text() == "another process"


def make_file(path, who="Speaker 1", first=120, labels=False):
    rows = []
    for offset, text, translated in [(0, "Seven stops.", "七档。"), (2000, "Fuji X-T5.", "富士 X-T5。")]:
        words = [
            ASRWord(word, offset+a, offset+b, who, 0.96, 0.89, "forced_alignment", "en")
            for word, (a, b) in zip(text.split(), [(first, 336), (772, 960)])
        ]
        rows.append(ASRDataSeg(text, offset+100, offset+1200, translated, who, words,
                               "sentence", "forced_alignment", "en"))
    data = ASRData(rows)
    data.save(str(path), layout=SubtitleLayoutEnum.TRANSLATE_ON_TOP, speaker_style="label" if labels else "none")
    data.save_timing_metadata(str(path), [(120, 1120)], 3520)
    return data


@pytest.mark.parametrize("copy", [False, True])
def test_hidden_timing_survives_target_edit_save_and_reopen(tmp_path, copy):
    path = tmp_path / "a.srt"
    original = make_file(path)
    rows = load(path)
    assert rows[0]["speaker"] == "Speaker 1"
    rows[0]["translated"] = "七挡。"
    rows[1]["speaker"] = "Speaker 2"
    if copy:
        path = write_copy(tmp_path / "copy.srt", rows, path)
    else:
        save(path, rows)
    assert "[Speaker 1]" not in path.read_text(encoding="utf-8-sig")
    assert ASRData.load_timing_metadata(str(path)) == ([(120, 1120)], 3520)
    get_subtitle_language_cache().clear()
    reopened = ASRData.from_subtitle_file(str(path))
    assert reopened.segments[0].words == original.segments[0].words
    assert reopened.segments[0].translated_text == "七挡。"
    assert [(w.text, w.start_time, w.speaker_id) for w in reopened.segments[1].words] == [
        ("Fuji", 2120, "Speaker 2"), ("X-T5.", 2772, "Speaker 2")
    ]
    rows[0]["text"] = "Eight stops."
    save(path, rows)
    reopened = ASRData.from_subtitle_file(str(path))
    assert not reopened.segments[0].words
    assert reopened.segments[1].words[0].timing_source == "forced_alignment"


def test_identical_srt_different_recordings_and_external_replacement(tmp_path):
    a, b = tmp_path / "a.srt", tmp_path / "b.srt"
    make_file(a)
    make_file(b, "Speaker 2", 220)
    assert a.read_bytes() == b.read_bytes()
    assert load(a)[0]["speaker"] == "Speaker 1" and load(b)[0]["speaker"] == "Speaker 2"
    assert ASRData.from_subtitle_file(str(a)).segments[0].words[0].start_time == 120
    b.replace(a)
    assert not ASRData.from_subtitle_file(str(a)).segments[0].words
    assert ASRData.load_timing_metadata(str(a)) == ([], None)


def test_repeated_speaker_labels_do_not_leak_into_the_english_line(tmp_path):
    path = tmp_path / "labels.srt"
    make_file(path, labels=True)
    assert load(path)[0]["text"] == "Seven stops."
    assert ASRData.from_subtitle_file(str(path)).segments[0].words[0].start_time == 120


@pytest.mark.parametrize("gap", ["\n\n", "\r\n\r\n", "\n \t\n"])
@pytest.mark.parametrize("field", ["text", "translated"])
def test_bad_internal_srt_line_cannot_truncate_a_document(tmp_path, gap, field):
    path = tmp_path / "a.srt"
    make_file(path)
    before = path.read_bytes()
    rows = load(path)
    rows[0][field] = "one" + gap + "second half"
    with pytest.raises(HTTPException, match="第 1 条") as error:
        save(path, rows)
    assert error.value.status_code == 422 and path.read_bytes() == before


@pytest.mark.parametrize("copy", [False, True])
def test_ass_preserves_overlap_styles_comments_tags_and_encoding(tmp_path, copy):
    path = tmp_path / "example.ass"
    content = (
        "[Script Info]\r\nPlayResX: 1280\r\nPlayResY: 720\r\n"
        "[V4+ Styles]\r\nFormat: Name, Fontname, Fontsize\r\nStyle: Caption,Arial,42\r\n"
        "[Events]\r\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\r\n"
        "Comment: 0,0:00:00.00,0:00:01.00,Caption,,0,0,0,,Keep me\r\n"
        "Dialogue: 0,0:00:01.00,0:00:06.00,Caption,Alice,0,0,0,,{\\an8}Scene title\r\n"
        "Dialogue: 1,0:00:02.00,0:00:03.00,Default,Bob,0,0,0,,{\\i1}Hello{\\i0}\r\n"
    ).encode("utf-8-sig")
    path.write_bytes(content)
    rows = load(path)
    assert rows[1]["start"] == "00:00:02.000" and rows[0]["end"] == "00:00:06.000"
    rows[1]["text"] = "Hello, there"
    if copy:
        new = write_copy(tmp_path / "copy.ass", rows, path)
        assert path.read_bytes() == content
    else:
        save(path, rows)
        new = path
    assert new.read_bytes() == content.replace(b"Hello", b"Hello, there")
    with pytest.raises(HTTPException):
        save(new, rows[:1])
    assert new.read_bytes() == content.replace(b"Hello", b"Hello, there")


def test_fuji_resplit_after_target_edit_and_ordinary_srt_advisory(tmp_path, monkeypatch):
    from app.api.subtitle import _add_unresolved_units

    from subforge.core.split.split import SubtitleSplitter
    from tests.test_split.test_speech_units import reported_cues

    def timeout(*args, **kwargs):
        raise TimeoutError("offline")

    monkeypatch.setattr("subforge.core.split.split.split_by_llm", timeout)
    path = tmp_path / "fuji.srt"
    data = ASRData(reported_cues())
    data.save(str(path), speaker_style="none")
    rows = load(path)
    rows[0]["translated"] = "有画质优先选项"
    save(path, rows)
    fixed = SubtitleSplitter(1, "offline").split_subtitle(str(path))
    assert [(cue.text, cue.start_time, cue.end_time) for cue in fixed.segments][1] == (
        "Let's try that.", 84482, 87054
    )
    assert "one and a half stops better noise reduction" in fixed.segments[-1].text
    # No source audio, no verified metadata. Mark both unresolved dependencies.
    raw = ASRData.from_srt(path.read_text(encoding="utf-8-sig"))
    raw_result = SubtitleSplitter(1, "offline").split_subtitle(raw)
    result = {"quality_review": {"structure": {"unresolved_boundaries": [22]}}}
    _add_unresolved_units(result, raw_result)
    assert result["quality_review"]["structure"] == {
        "status": "needs_review", "unresolved_boundaries": [1, 2, 22]
    }


def test_editing_subtitles_falls_back_safely_on_exfat(tmp_path, monkeypatch):
    import errno
    import os

    def no_links(*args):
        raise OSError(errno.ENOTSUP, "hard links not supported")

    monkeypatch.setattr(os, "link", no_links)
    path = tmp_path / "take.srt"
    result = ASRData([ASRDataSeg("Hello", 0, 1000)])
    assert result.save_new_srt(path) == path
    with pytest.raises(FileExistsError):
        result.save_new_srt(path, numbered=False)
    assert load(path)[0]["text"] == "Hello"


def test_unconfirmed_alignment_cannot_change_cue_or_other_speaker():
    from subforge.core.split.source_timing import _verified_words, broken_units, matching_media

    cue = ASRDataSeg("Let's", 100, 700, speaker_id="Speaker 1")
    assert not _verified_words(cue, [dict(word="Let's", start=0, end=0.4, score=0.12)])
    assert not _verified_words(cue, [dict(word="Let's", start=0, end=0.7, score=0.97)])
    assert not _verified_words(cue, [dict(word="Let", start=0, end=0.5, score=0.97)])
    assert _verified_words(cue, [dict(word="Let's", start=0, end=0.5, score=0.97)])[0].end_time == 600
    following = ASRDataSeg("try that.", 710, 1290, speaker_id="Speaker 2")
    assert not broken_units(ASRData([cue, following]))
    assert matching_media("/project/test (2)_processed (3).srt", "/project/test.mp3")
    assert not matching_media("/project/first.srt", "/project/second.mp3")
