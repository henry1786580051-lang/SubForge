import asyncio
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

import app.api.config as config_module
import app.api.transcribe as transcribe_api

import subforge.config as subforge_config

transcribe_module = importlib.import_module("subforge.core.asr.transcribe")


def _config_values(tmp_path: Path) -> dict:
    return {
        "transcribe_model": "whisperx",
        "whisper_model_size": "large-v3",
        "whisperx_align_model": "WAV2VEC2_ASR_LARGE_LV60K_960H",
        "whisper_model_dir": str(tmp_path / "models"),
    }


def test_whisper_cpp_download_urls_are_pinned_to_an_immutable_revision():
    for model in transcribe_api.WHISPER_CPP_MODELS.values():
        assert "/resolve/main/" not in model["url"]
        assert transcribe_api.WHISPER_CPP_REVISION in model["url"]


def test_model_status_reports_detected_local_mlx_model(tmp_path, monkeypatch):
    values = _config_values(tmp_path)
    local_model = tmp_path / "whisper-large-v3-fp16"
    local_model.mkdir()
    values["whisper_model_size"] = str(local_model)

    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: values.get(key, default),
    )
    monkeypatch.setattr(
        transcribe_api,
        "resolve_mlx_model",
        lambda model, model_dir=None: str(local_model) if model in {str(local_model), "large-v3"} else model,
    )
    monkeypatch.setattr(
        transcribe_api, "is_valid_mlx_model_dir", lambda path: Path(path) == local_model
    )
    monkeypatch.setattr(transcribe_api.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(transcribe_api.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(transcribe_api.platform, "machine", lambda: "arm64")

    status = transcribe_api._current_model_status()

    assert status["engine"] == "whisperx"
    assert status["model_id"] == "mlx-large-v3"
    assert status["model_value"] == "large-v3"
    assert status["model_name"] == "MLX Whisper Large V3 FP16"
    assert status["model_path"] == str(local_model)
    assert status["model_ready"] is True
    assert status["testable"] is True


def test_model_list_uses_stable_mlx_ids_and_selection(tmp_path, monkeypatch):
    values = _config_values(tmp_path)
    local_model = tmp_path / "whisper-large-v3-fp16"
    local_model.mkdir()
    values["whisper_model_size"] = str(local_model)

    monkeypatch.setattr(transcribe_api.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(transcribe_api.platform, "machine", lambda: "arm64")

    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: values.get(key, default),
    )
    monkeypatch.setattr(
        transcribe_api,
        "resolve_mlx_model",
        lambda model, model_dir=None: str(local_model)
        if model in {str(local_model), "large-v3"}
        else f"mlx-community/{model}",
    )
    monkeypatch.setattr(
        transcribe_api,
        "is_valid_mlx_model_dir",
        lambda path: Path(path) == local_model,
    )

    models = asyncio.run(transcribe_api.list_whisper_models())
    large_v3 = next(model for model in models if model["id"] == "mlx-large-v3")

    assert large_v3["value"] == "large-v3"
    assert large_v3["downloaded"] is True
    assert large_v3["selected"] is True
    assert large_v3["path"] == str(local_model)


def test_windows_lists_standard_whisperx_and_downloadable_tool_models(tmp_path, monkeypatch):
    values = _config_values(tmp_path)
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: values.get(key, default),
    )
    monkeypatch.setattr(transcribe_api.platform, "system", lambda: "Windows")
    monkeypatch.setattr(transcribe_api.platform, "machine", lambda: "AMD64")

    models = asyncio.run(transcribe_api.list_whisper_models())
    whisperx_model = next(model for model in models if model["id"] == "whisperx-large-v3")
    alignment = next(model for model in models if model["type"] == "alignment")
    diarization = next(model for model in models if model["type"] == "diarization")
    verifier = next(model for model in models if model["type"] == "speaker_verification")

    assert whisperx_model["type"] == "ctranslate2"
    assert whisperx_model["selected"] is True
    assert whisperx_model["state"] == "on_demand"
    assert alignment["downloadable"] is True
    assert diarization["downloadable"] is True
    assert verifier["downloadable"] is True
    assert verifier["downloaded"] is False


def test_windows_reports_managed_whisperx_model_as_ready(tmp_path, monkeypatch):
    values = _config_values(tmp_path)
    model_dir = tmp_path / "models" / "faster-whisper-large-v3"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}" * 100, encoding="utf-8")
    (model_dir / "model.bin").write_bytes(b"x" * (1024 * 1024))
    (model_dir / "tokenizer.json").write_text("{}" * 1024, encoding="utf-8")
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: values.get(key, default),
    )
    monkeypatch.setattr(transcribe_api.platform, "system", lambda: "Windows")
    monkeypatch.setattr(transcribe_api.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(transcribe_api.importlib.util, "find_spec", lambda _name: object())

    status = transcribe_api._current_model_status()
    models = asyncio.run(transcribe_api.list_whisper_models())
    listed = next(model for model in models if model["id"] == "whisperx-large-v3")

    assert status["model_ready"] is True
    assert status["model_path"] == str(model_dir)
    assert status["model_state"] == "ready"
    assert listed["downloaded"] is True
    assert listed["path"] == str(model_dir)


def test_model_list_exposes_language_specific_alignment_models(tmp_path, monkeypatch):
    values = _config_values(tmp_path)
    values.update(
        {
            "source_language": "ko",
            "whisperx_alignment_strategy": "auto",
        }
    )
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: values.get(key, default),
    )

    models = asyncio.run(transcribe_api.list_whisper_models())
    alignment_models = [model for model in models if model["type"] == "alignment"]
    korean = next(model for model in alignment_models if model["language"] == "ko")
    chinese = next(model for model in alignment_models if model["language"] == "zh")

    assert len(alignment_models) >= 40
    assert korean["align_model"] == "kresnik/wav2vec2-large-xlsr-korean"
    assert korean["selected"] is True
    assert korean["source"] == "huggingface"
    assert chinese["selected"] is False


def test_huggingface_alignment_cache_is_reported_ready(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    model_id = "whisperx-align-ko"
    cache_path = transcribe_api._alignment_model_path(model_id, models_dir)
    snapshot = cache_path / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"weights")

    assert not transcribe_api._alignment_model_ready(model_id, models_dir)
    monkeypatch.setattr("subforge.core.asr.alignment_models._MIN_TORCH_BYTES", 1)
    assert transcribe_api._alignment_model_ready(model_id, models_dir) is True


def test_japanese_alignment_model_uses_configured_model_root(tmp_path):
    models_dir = tmp_path / "model"

    path = transcribe_api._alignment_model_path("whisperx-align-ja", models_dir)

    assert path.parent == models_dir
    assert path.name == "models--jonatasgrosman--wav2vec2-large-xlsr-53-japanese"


def test_huggingface_alignment_download_uses_whisperx_cache_layout(tmp_path, monkeypatch):
    monkeypatch.setattr("subforge.core.asr.alignment_models._MIN_TORCH_BYTES", 1)
    models_dir = tmp_path / "models"
    model_id = "whisperx-align-ko"
    completed = {}

    def fake_snapshot_download(repo_id, cache_dir, allow_patterns):
        assert repo_id == "kresnik/wav2vec2-large-xlsr-korean"
        assert "*.bin" in allow_patterns
        assert "*.safetensors" in allow_patterns
        assert "*.msgpack" not in allow_patterns
        cache_path = Path(cache_dir) / "models--kresnik--wav2vec2-large-xlsr-korean"
        snapshot = cache_path / "snapshots" / "revision"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        (snapshot / "pytorch_model.bin").write_bytes(b"weights")
        return str(snapshot)

    def fake_cancellable_download(operation, kwargs, cancel_event, *, progress_callback):
        assert callable(progress_callback)
        assert operation == "huggingface_snapshot"
        assert not cancel_event.is_set()
        return fake_snapshot_download(**kwargs)

    monkeypatch.setattr(
        "subforge.core.utils.model_download.run_cancellable_model_download",
        fake_cancellable_download,
    )
    monkeypatch.setattr(transcribe_api, "_get_models_dir", lambda: models_dir)
    monkeypatch.setattr(
        transcribe_api.task_manager, "update_progress", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        transcribe_api.task_manager,
        "complete_task",
        lambda task_id, result: completed.update({"task_id": task_id, **result}),
    )

    asyncio.run(transcribe_api._download_huggingface_alignment_model("task-1", model_id))

    assert completed["task_id"] == "task-1"
    assert transcribe_api._alignment_model_ready(model_id, models_dir) is True


def test_speaker_verification_download_is_pinned_and_public(tmp_path, monkeypatch):
    model_id = "whisperx-speaker-verification-ecapa512-lm"
    dest = tmp_path / transcribe_api.LOCAL_SPEAKER_VERIFICATION_DIR
    completed = {}

    def fake_snapshot_download(repo_id, revision, local_dir, allow_patterns):
        assert repo_id == "Wespeaker/wespeaker-ecapa-tdnn512-LM"
        assert revision == transcribe_api.SPEAKER_VERIFICATION_MODEL_REVISION
        assert transcribe_api.SPEAKER_VERIFICATION_MODEL_FILE in allow_patterns
        model_path = Path(local_dir) / transcribe_api.SPEAKER_VERIFICATION_MODEL_FILE
        model_path.parent.mkdir(parents=True)
        with model_path.open("wb") as model_file:
            model_file.truncate(20 * 1024 * 1024)
        return local_dir

    def fake_cancellable_download(operation, kwargs, cancel_event, *, progress_callback):
        assert callable(progress_callback)
        assert operation == "huggingface_snapshot"
        assert not cancel_event.is_set()
        return fake_snapshot_download(**kwargs)

    monkeypatch.setattr(
        "subforge.core.utils.model_download.run_cancellable_model_download",
        fake_cancellable_download,
    )
    monkeypatch.setattr(
        transcribe_api.task_manager, "update_progress", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        transcribe_api.task_manager,
        "complete_task",
        lambda task_id, result: completed.update({"task_id": task_id, **result}),
    )

    asyncio.run(transcribe_api._download_speaker_verification_model("task-2", model_id, dest))

    assert completed == {"task_id": "task-2", "path": str(dest)}
    assert transcribe_api.is_speaker_verification_model_ready(tmp_path)


def test_build_transcribe_config_uses_auto_or_manual_alignment(tmp_path, monkeypatch):
    values = _config_values(tmp_path)
    values["whisperx_alignment_strategy"] = "auto"
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: values.get(key, default),
    )

    automatic = transcribe_api._build_transcribe_config("whisperx", "ko")
    values["whisperx_alignment_strategy"] = "manual"
    values["whisperx_align_model"] = "example/custom-alignment"
    manual = transcribe_api._build_transcribe_config("whisperx", "ko")

    assert automatic.whisperx_align_model == ""
    assert manual.whisperx_align_model == "example/custom-alignment"


def test_auto_source_language_never_forces_manual_alignment_model(tmp_path, monkeypatch):
    values = _config_values(tmp_path)
    values["whisperx_alignment_strategy"] = "manual"
    values["whisperx_align_model"] = "example/english-only-alignment"
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: values.get(key, default),
    )

    config = transcribe_api._build_transcribe_config("whisperx", "auto")

    assert config.transcribe_language == "auto"
    assert config.whisperx_align_model == ""


def test_build_transcribe_config_defaults_to_managed_model_root(tmp_path, monkeypatch):
    values = _config_values(tmp_path)
    values.pop("whisper_model_dir")
    managed_root = tmp_path / "managed-models"
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: values.get(key, default),
    )
    monkeypatch.setattr(transcribe_api, "_get_models_dir", lambda: managed_root)

    config = transcribe_api._build_transcribe_config("whisperx", "en")

    assert config.faster_whisper_model_dir == str(managed_root)


def test_build_transcribe_config_enables_fixed_language_supplement(tmp_path, monkeypatch):
    values = _config_values(tmp_path)
    values["detect_additional_languages"] = True
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: values.get(key, default),
    )

    config = transcribe_api._build_transcribe_config("whisperx", "en")

    assert config.detect_additional_languages is True
    assert config.faster_whisper_model_dir == str(tmp_path / "models")


def test_mixed_language_source_mode_keeps_fixed_mode_opt_in():
    assert transcribe_api._mixed_language_source_mode("auto", False) == "auto"
    assert transcribe_api._mixed_language_source_mode("en", True) == "hybrid"
    assert transcribe_api._mixed_language_source_mode("en", False) is None


def test_model_self_test_returns_real_transcript_metadata(tmp_path, monkeypatch):
    audio = tmp_path / "en.mp3"
    audio.write_bytes(b"test")
    status = {
        "engine": "whisperx",
        "engine_name": "WhisperX",
        "model_id": "mlx-large-v3",
        "model_value": "large-v3",
        "model_name": "MLX Whisper Large V3 FP16",
        "resolved_model": str(tmp_path / "model"),
        "model_path": str(tmp_path / "model"),
        "model_ready": True,
        "model_state": "ready",
        "model_message": "本地模型已验证",
        "alignment_model": "WAV2VEC2_ASR_LARGE_LV60K_960H",
        "alignment_path": "",
        "alignment_ready": False,
        "platform_supported": True,
        "runtime_ready": True,
        "testable": True,
    }

    class Segment:
        text = "model test passed"

    class Result:
        segments = [Segment()]

    monkeypatch.setattr(transcribe_api, "_current_model_status", lambda: status)
    monkeypatch.setattr(
        transcribe_api, "_build_transcribe_config", lambda *_args, **_kwargs: object()
    )
    monkeypatch.setattr(subforge_config, "ASSETS_PATH", tmp_path)
    monkeypatch.setattr(transcribe_module, "transcribe", lambda *_args, **_kwargs: Result())

    result = asyncio.run(transcribe_api.test_current_model())

    assert result["ok"] is True
    assert result["transcript"] == "model test passed"
    assert result["segment_count"] == 1


def test_http_model_download_reports_bytes_then_clears_eta(tmp_path, monkeypatch):
    import httpx
    from app.core.task_manager import TaskManager

    manager = TaskManager()
    task = manager.create_task("download_model")
    monkeypatch.setattr(transcribe_api, "task_manager", manager)
    seen = []
    manager.add_listener(lambda *_args: seen.append(manager.get_task(task.id)))

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"x" * 65536
            await asyncio.sleep(0.02)
            yield b"y" * 65536

    original_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(
        200, headers={"content-length": str(131072)}, stream=Stream()
    ))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original_client(transport=transport, **kwargs))
    destination = tmp_path / "model.bin"
    asyncio.run(transcribe_api._download_model(task.id, "tiny", destination))
    assert destination.stat().st_size == 131072
    assert any(item.download and item.download["downloaded_bytes"] == 65536 for item in seen)
    assert any(item.message == "正在校验模型文件…" and item.download is None for item in seen)
    assert manager.get_task(task.id).status == "completed"
    assert not list(tmp_path.glob("*.part"))


def test_desktop_alignment_probe_uses_active_model_root(tmp_path, monkeypatch, capsys):
    import launcher

    values = _config_values(tmp_path)
    values.update(whisper_model_dir="  ~/custom models  ", source_language="en")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(config_module, "get_config_value", values.get)
    monkeypatch.setattr(subforge_config, "APPDATA_PATH", tmp_path / "managed")
    root = tmp_path / "custom models"
    filename = transcribe_api.DEFAULT_EN_ALIGNMENT.filename
    (tmp_path / "managed/models").mkdir(parents=True)
    (tmp_path / "managed/models" / filename).write_bytes(b"other root")

    launcher._print_asr_model_diagnostics()
    assert "(unavailable)" in capsys.readouterr().out
    assert not root.exists()
    config = transcribe_api._build_transcribe_config("whisperx", "en")
    assert config.faster_whisper_model_dir == config.diarization_model_dir == str(root)
    path = root / filename
    path.touch()
    launcher._print_asr_model_diagnostics()
    assert f"{path} (unavailable)" in capsys.readouterr().out
    import zipfile

    monkeypatch.setattr("subforge.core.asr.alignment_models._MIN_TORCH_BYTES", 1)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", b"header")
        archive.writestr("archive/data/0", b"weights")
    launcher._print_asr_model_diagnostics()
    log = capsys.readouterr().out
    assert f"{path} (ready)" in log and "Transcribe 2 timing:" in log
    status = transcribe_api._current_model_status()
    assert status["alignment_path"] == str(path) and status["alignment_ready"]
    values["whisper_model_dir"] = "  "
    assert transcribe_api.configured_models_dir() == tmp_path / "managed/models"


def test_alignment_alias_and_automatic_language_match_runtime_and_catalog(tmp_path, monkeypatch):
    values = _config_values(tmp_path)
    spec = transcribe_api.DEFAULT_EN_ALIGNMENT
    values.update(whisperx_alignment_strategy="manual", whisperx_align_model=spec.id)
    monkeypatch.setattr(config_module, "get_config_value", values.get)
    for language, expected in [("en", spec.id), ("auto", ""), ("ko", "whisperx-align-ko")]:
        values["source_language"] = language
        config = transcribe_api._build_transcribe_config("whisperx", language)
        status = transcribe_api._current_model_status()
        models = asyncio.run(transcribe_api.list_whisper_models())
        selected = [m["id"] for m in models if m["type"] == "alignment" and m["selected"]]
        assert selected == ([expected] if expected else [])
        assert status["alignment_model_id"] == expected
        assert status["alignment_strategy"] == ("manual" if language == "en" else "auto")
        assert config.whisperx_align_model == ("" if language == "auto" else spec.model_name)
    values.update(source_language="en", whisperx_align_model=str(tmp_path / spec.filename))
    assert transcribe_api._current_model_status()["alignment_model_id"] == spec.id


def test_corrupt_alignment_download_is_verified_and_serialized(tmp_path, monkeypatch):
    import io
    import zipfile

    import httpx
    from app.core.task_manager import TaskManager

    manager = TaskManager()
    monkeypatch.setattr(transcribe_api, "task_manager", manager)
    monkeypatch.setattr(transcribe_api, "_get_models_dir", lambda: tmp_path)
    monkeypatch.setattr("subforge.core.asr.alignment_models._MIN_TORCH_BYTES", 1)
    spec = transcribe_api.DEFAULT_EN_ALIGNMENT
    destination = tmp_path / spec.filename
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("archive/data.pkl", b"header")
        archive.writestr("archive/data/0", b"weights")
    good = stream.getvalue()
    damaged = good.replace(b"weights", b"damaged")
    responses = [damaged, good]
    client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=responses.pop(0)))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=transport, **kw))

    async def run():
        request = transcribe_api.DownloadModelRequest(model_id=spec.id)
        destination.touch()
        task = await transcribe_api.download_whisper_model(request)
        await asyncio.gather(*list(transcribe_api._background_tasks))
        assert manager.get_task(task["task_id"]).status == "failed"
        assert destination.read_bytes() == b""
        destination.write_bytes(b"x")
        assert not transcribe_api._alignment_model_ready(spec.id, tmp_path)
        tasks = [manager.create_task("download_model") for _ in range(2)]
        await asyncio.gather(*(transcribe_api._download_model(t.id, spec.id, destination) for t in tasks))
        assert all(manager.get_task(t.id).status == "completed" for t in tasks)
        assert (await transcribe_api.download_whisper_model(request))["status"] == "already_exists"
        assert not responses and destination.read_bytes() == good
        assert not list(tmp_path.glob("*.part"))

    asyncio.run(run())
