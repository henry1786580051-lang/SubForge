"""Download recovery and desktop engine configuration, without real model files."""

import asyncio
import hashlib
import sys
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.api import config, transcribe
from app.services import transcribe2_download as service

from subforge.core.asr import transcribe2_model as model
from subforge.core.entities import TranscribeModelEnum


@pytest.fixture
def local(tmp_path, monkeypatch):
    data = b"verified model"
    values = dict(
        transcribe_model="transcribe2",
        whisper_model_dir=str(tmp_path),
        whisper_model_size="medium",
        source_language="en",
        enable_audio_enhancement=True,
        detect_additional_languages=True,
    )
    monkeypatch.setattr(config, "get_config_value", lambda k, default=None: values.get(k, default))
    monkeypatch.setattr(model, "supported", lambda: True)
    monkeypatch.setattr(
        model, "FILES", {"model.safetensors": (len(data), hashlib.sha256(data).hexdigest())}
    )
    return tmp_path / model.MODEL_ID, data


def test_engine_configuration_is_local_and_preserves_whisper_choice(local, monkeypatch):
    monkeypatch.setattr(config, "_IS_APPLE_SILICON", True)
    assert (
        config._effective_config({"transcribe_model": "transcribe2"})["transcribe_model"]
        == "transcribe2"
    )
    result = transcribe._build_transcribe_config("transcribe2", "en", need_word_time_stamp=False)
    assert result.transcribe_model == TranscribeModelEnum.TRANSCRIBE2
    assert result.whisperx_model == "medium"
    assert result.need_word_time_stamp and not result.detect_additional_languages
    assert not result.enable_audio_enhancement
    monkeypatch.setattr(config, "_IS_APPLE_SILICON", False)
    assert (
        config._effective_config({"transcribe_model": "transcribe2"})["transcribe_model"]
        != "transcribe2"
    )


def test_missing_corrupt_repaired_and_already_downloaded(local):
    path, data = local

    def state():
        return transcribe._transcribe2_entry(path.parent, "transcribe2")

    assert state()["state"] == "missing"
    path.mkdir()
    weight = path / "model.safetensors"
    weight.write_bytes(data)
    assert state()["downloaded"]
    req = transcribe.DownloadModelRequest(model_id=model.MODEL_ID)
    assert asyncio.run(transcribe.download_whisper_model(req))["status"] == "already_exists"
    weight.write_bytes(b"X" * len(data))
    assert state()["state"] == "invalid"
    asyncio.run(
        service.download(
            path,
            lambda *_: None,
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=data)),
        )
    )
    assert state()["state"] == "ready" and weight.read_bytes() == data
    assert len(list(path.parent.glob(".*-incomplete-*"))) == 1


@pytest.mark.parametrize("response", ["range", "entire", "wrong-range", "damaged"])
def test_integrity_and_resume(local, response):
    path, data = local
    stage = path.with_name(f".{path.name}-{model.REVISION[:12]}.part")
    stage.mkdir()
    (stage / "model.safetensors").write_bytes(data[:4])
    progress = []

    def get(req):
        assert model.REVISION in str(req.url) and req.headers["Range"] == "bytes=4-"
        if response == "entire":
            return httpx.Response(200, content=data)
        start = 2 if response == "wrong-range" else 4
        tail = b"!" * (len(data) - 4) if response == "damaged" else data[4:]
        return httpx.Response(
            206,
            headers={"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"},
            content=tail,
        )

    def run():
        asyncio.run(
            service.download(
                path,
                lambda m, d: progress.append(d["downloaded_bytes"]),
                transport=httpx.MockTransport(get),
            )
        )

    if response in ("wrong-range", "damaged"):
        with pytest.raises(ValueError):
            run()
        assert not path.exists()
    else:
        run()
        assert model.ready(path) and not stage.exists()
        assert progress[0] == 4 and progress[-1] == len(data)


def test_cancel_leaves_partial_weights_and_no_ready_model(local):
    path, _ = local

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield bytes(512 * 1024)
            raise asyncio.CancelledError

    model.FILES["model.safetensors"] = (1024 * 1024, "not verified")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            service.download(
                path,
                lambda *_: None,
                transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Stream())),
            )
        )
    assert not path.exists()
    assert next(path.parent.glob(".*.part/model.safetensors")).stat().st_size == 512 * 1024


def test_shared_download_id_survives_view_change_until_cancel(local, monkeypatch):
    path, _ = local

    async def pending(*_):
        await asyncio.Event().wait()

    monkeypatch.setattr(service, "download", pending)

    async def run():
        req = transcribe.DownloadModelRequest(model_id=model.MODEL_ID)
        a, b = await asyncio.gather(
            transcribe.download_whisper_model(req), transcribe.download_whisper_model(req)
        )
        identifier = a["task_id"]
        assert (
            identifier
            == b["task_id"]
            == transcribe._transcribe2_entry(path.parent, "transcribe2")["download_task_id"]
        )
        assert transcribe.task_manager.cancel_task(identifier)
        await asyncio.gather(*list(transcribe._background_tasks), return_exceptions=True)
        assert path not in transcribe._local_asr_downloads

    asyncio.run(run())


def test_reject_unsupported_platform_and_language(local, monkeypatch):
    path, _ = local
    source = path.parent / "sample.wav"
    source.touch()
    monkeypatch.setattr(transcribe, "validate_path", lambda _: source)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            transcribe.start_transcription(
                transcribe.TranscribeRequest(
                    model="transcribe2", language="ru", file_path=str(source)
                )
            )
        )
    assert exc.value.status_code == 400 and "语言" in exc.value.detail
    monkeypatch.setattr(model, "supported", lambda: False)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            transcribe.download_whisper_model(
                transcribe.DownloadModelRequest(model_id=model.MODEL_ID)
            )
        )
    assert exc.value.status_code == 400
