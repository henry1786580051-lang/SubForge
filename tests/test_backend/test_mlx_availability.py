"""The two desktop engines have explicit downloads and independent readiness."""

import asyncio
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.api import config
from app.api import transcribe as api

from subforge.core.asr import whisperx_asr as wx
from subforge.core.utils import model_download
from tests.test_asr.test_local_whisper import weight_dir


@pytest.fixture
def setup_models(monkeypatch, tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    settings = {
        "transcribe_model": "whisperx",
        "source_language": "en",
        "whisper_model_size": "large-v3",
        "whisper_model_dir": str(folder),
    }
    monkeypatch.setattr(
        config, "get_config_value", lambda key, default=None: settings.get(key, default)
    )
    monkeypatch.setattr(api, "_apple_mlx", lambda: True)
    monkeypatch.setattr(api.t2, "supported", lambda: True)
    monkeypatch.setattr(wx, "_candidate_local_model_dirs", lambda: [])
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(api.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(api, "validate_path", lambda name: Path(name))
    return settings, folder


def whisper_entry():
    return next(m for m in asyncio.run(api.list_whisper_models()) if m["id"] == "mlx-large-v3")


@pytest.mark.parametrize("old_path", [False, True])
def test_missing_model_is_blocked_before_task_or_download(setup_models, monkeypatch, old_path):
    settings, folder = setup_models
    if old_path:
        settings["whisper_model_size"] = str(folder.parent / "obsolete" / "whisper-large-v3-fp16")
    source = folder.parent / "source.wav"
    source.touch()
    monkeypatch.setattr(
        api, "schedule_background_task", lambda **_: pytest.fail("task should not start")
    )
    monkeypatch.setattr(
        model_download,
        "run_cancellable_model_download",
        lambda *a, **kw: pytest.fail("no implicit downloads"),
    )
    entry = whisper_entry()
    status = api._current_model_status()
    assert entry["selected"] and entry["downloadable"] and not entry["downloaded"]
    assert entry["state"] == status["model_state"] == "missing"
    assert not status["testable"]
    assert not asyncio.run(api.test_current_model())["ok"]
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            api.start_transcription(
                api.TranscribeRequest(model="whisperx", language="en", file_path=str(source))
            )
        )
    assert exc.value.status_code == 400 and "主模型" in exc.value.detail
    path = weight_dir(folder / "whisper-large-v3-fp16")
    status = api._current_model_status()
    assert status["testable"] and status["model_ready"] and not status["alignment_ready"]
    assert status["model_path"] == whisper_entry()["path"] == str(path)
    assert "原生" in status["model_message"]
    assert api._transcribe2_entry(folder, "transcribe2")["reviewer_ready"]


def test_explicit_whisper_download_publishes_once_across_views(setup_models, monkeypatch):
    _, folder = setup_models
    calls = []

    async def exercise():
        entered = asyncio.Event()
        finish = asyncio.Event()

        async def download(_func, operation, options, _cancel, **kwargs):
            calls.append((operation, options))
            entered.set()
            await finish.wait()
            path = weight_dir(api._mlx_cache_dir(folder, "large-v3") / "snapshots" / ("a" * 40))
            return str(path)

        monkeypatch.setattr(api, "run_blocking", download)
        request = api.DownloadModelRequest(model_id="mlx-large-v3")
        first = await api.download_whisper_model(request)
        await asyncio.wait_for(entered.wait(), timeout=2)
        second = await api.download_whisper_model(request)
        entry = next(m for m in await api.list_whisper_models() if m["id"] == "mlx-large-v3")
        assert first["task_id"] == entry["download_task_id"] == second["task_id"]
        finish.set()
        await asyncio.gather(*list(api._background_tasks))
        assert api.task_manager.get_task(first["task_id"]).status == "completed"
        assert api._current_model_status()["model_ready"]
        assert (await api.download_whisper_model(request))["status"] == "already_exists"

    asyncio.run(exercise())
    assert len(calls) == 1
    operation, opts = calls[0]
    assert operation == "huggingface_snapshot"
    assert opts["repo_id"] == wx.MLX_WHISPER_MODELS["large-v3"]
    assert opts["cache_dir"] == str(folder)
    assert "weights.npz" in opts["allow_patterns"]


def test_incomplete_download_does_not_enable_recognition(setup_models, monkeypatch):
    _, folder = setup_models

    async def bad_download(*a, **kw):
        return str(folder)

    monkeypatch.setattr(api, "run_blocking", bad_download)

    async def exercise():
        request = api.DownloadModelRequest(model_id="mlx-large-v3")
        task = await api.download_whisper_model(request)
        await asyncio.gather(*list(api._background_tasks))
        assert api.task_manager.get_task(task["task_id"]).status == "failed"

    asyncio.run(exercise())
    assert not api._current_model_status()["testable"]
    assert not whisper_entry()["download_task_id"]


@pytest.mark.parametrize("value", ["mlx-../example", "mlx-other", "mlx-custom"])
def test_mlx_download_must_be_a_catalog_model(setup_models, value):
    with pytest.raises(HTTPException) as exc:
        asyncio.run(api.download_whisper_model(api.DownloadModelRequest(model_id=value)))
    assert exc.value.status_code == 400
