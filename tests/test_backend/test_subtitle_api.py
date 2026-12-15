import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

import app.api.config as config_module
from app.api.subtitle import (
    SubtitleRequest,
    _apply_translation_preview,
    _pipeline_result_path,
    _resolve_custom_prompt,
    _run_subtitle,
    _validate_expected_llm_config,
    _write_candidate_telemetry,
)
from app.api.subtitles import parse_srt
from app.core.task_manager import task_manager

import subforge.core.llm as llm_module
import subforge.core.split.split as split_module
from subforge.core.asr.asr_data import ASRData, ASRDataSeg
from subforge.core.entities import SubtitleProcessData
from subforge.core.llm.telemetry import LLMTaskTelemetry
from subforge.core.translate.factory import TranslatorFactory
from subforge.core.translate.quality.pipeline_identity import (
    QUALITY_PIPELINE_FLAG,
    QUALITY_PIPELINE_REVISION,
    resolve_translation_pipeline_identity,
)
from subforge.settings import LlmRuntimeConfig, detect_llm_provider


def _mock_llm_runtime(monkeypatch, settings):
    base_url = str(settings.get("llm_base_url", ""))
    monkeypatch.setattr(
        config_module,
        "get_llm_runtime_config",
        lambda: LlmRuntimeConfig(
            provider=detect_llm_provider(base_url),
            base_url=base_url,
            api_key=str(settings.get("llm_api_key", "")),
            model=str(settings.get("llm_model", "gpt-4o-mini")),
        ),
    )


@pytest.fixture
def passthrough_optimizer(monkeypatch):
    import subforge.core.optimize.optimize as optimize_module

    class Optimizer:
        def __init__(self, **kwargs):
            pass

        def optimize_subtitle(self, data):
            return data

    monkeypatch.setattr(optimize_module, "SubtitleOptimizer", Optimizer)
    monkeypatch.setattr(llm_module, "create_client", lambda **kwargs: SimpleNamespace(close=lambda: None))


def test_subtitle_request_does_not_default_to_stale_llm_model():
    req = SubtitleRequest(subtitle_file="/tmp/example.srt")

    assert req.llm_model == ""
    assert req.custom_prompt is None


def test_translation_preview_counts_unique_valid_indices():
    data = ASRData(
        [
            ASRDataSeg("one", 0, 500),
            ASRDataSeg("two", 600, 1_000),
        ]
    )
    translated_indices: set[int] = set()
    first = SubtitleProcessData(index=1, original_text="one", translated_text="一")
    revised = SubtitleProcessData(index=1, original_text="one", translated_text="第一条")
    placeholder = SubtitleProcessData(
        index=2,
        original_text="two",
        translated_text="（此句合并至上一句）",
    )

    assert _apply_translation_preview(data, [first], translated_indices) == 1
    assert _apply_translation_preview(data, [revised, placeholder], translated_indices) == 1
    assert data.segments[0].translated_text == "第一条"
    assert data.segments[1].translated_text == ""


@pytest.mark.parametrize("enabled", [True, False])
def test_translation_preview_preserves_raw_result_and_original(enabled):
    data = ASRData([ASRDataSeg("Okay, ready?", 0, 1000)])
    item = SubtitleProcessData(index=1, original_text="Okay, ready?", translated_text="好，准备好了吗？")
    assert _apply_translation_preview(data, [item], set(), format_chinese=enabled) == 1
    assert data.segments[0].translated_text == ("好  准备好了吗" if enabled else "好，准备好了吗？")
    assert item.translated_text == "好，准备好了吗？"
    assert data.segments[0].text == "Okay, ready?"


def test_explicitly_cleared_prompt_does_not_restore_stale_setting():
    assert _resolve_custom_prompt("", "stale task-specific prompt") == ""
    assert _resolve_custom_prompt(None, "persisted default prompt") == (
        "persisted default prompt"
    )


def test_stale_task_profile_is_rejected_before_llm_call():
    req = SubtitleRequest(
        subtitle_file="/tmp/example.srt",
        llm_provider="mimo",
        llm_model="mimo-v2.5-pro",
    )
    runtime = LlmRuntimeConfig(
        provider="deepseek",
        base_url="https://api.deepseek.com/v1",
        api_key="test-key",
        model="deepseek-chat",
    )

    with pytest.raises(ValueError, match="LLM 服务已从 mimo 切换为 deepseek"):
        _validate_expected_llm_config(req, runtime)


def test_result_path_moves_session_uploads_to_durable_work_dir(tmp_path, monkeypatch):
    import app.api.files as files_module
    import app.api.subtitle as subtitle_module

    import subforge.config as subforge_config

    upload_root = tmp_path / "uploads"
    uploaded = upload_root / "session-test" / "input.srt"
    uploaded.parent.mkdir(parents=True)
    uploaded.write_text("", encoding="utf-8")
    durable = tmp_path / "work"
    monkeypatch.setattr(files_module, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(subforge_config, "WORK_PATH", durable)

    result = subtitle_module._result_path(str(uploaded), "_processed")

    assert result == durable / "input_processed.srt"


def test_candidate_result_path_is_task_scoped_and_refuses_overwrite(tmp_path):
    source = tmp_path / "input.srt"
    source.write_text("", encoding="utf-8")
    identity = resolve_translation_pipeline_identity(
        {
            QUALITY_PIPELINE_FLAG: "1",
            QUALITY_PIPELINE_REVISION: "phase8-r1",
        }
    )

    result = _pipeline_result_path(
        str(source),
        "processed",
        identity,
        task_id="abc-123",
    )

    assert result == tmp_path / "input_candidate_phase8-r1_abc-123_processed.srt"
    result.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        _pipeline_result_path(
            str(source),
            "processed",
            identity,
            task_id="abc-123",
        )

    result.unlink()
    result.with_suffix(".telemetry.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="telemetry artifact already exists"):
        _pipeline_result_path(
            str(source),
            "processed",
            identity,
            task_id="abc-123",
        )


def test_backend_parse_srt_preserves_bilingual_fields():
    srt = """1
00:00:00,000 --> 00:00:02,000
你肯定还认得出这辆1986年的梅赛德斯-奔驰420 SEL
you should also recognize this 1986 Mercedes-Benz 420 SEL
"""

    segments = parse_srt(srt)

    assert segments == [
        {
            "id": 1,
            "start": "00:00:00.000",
            "end": "00:00:02.000",
            "text": "you should also recognize this 1986 Mercedes-Benz 420 SEL",
            "translated": "你肯定还认得出这辆1986年的梅赛德斯-奔驰420 SEL",
            "speaker": "",
        }
    ]


def test_subtitle_pipeline_uses_explicit_llm_client_without_env_mutation(
    tmp_path,
    monkeypatch,
    passthrough_optimizer,
):
    import asyncio
    import os

    subtitle_path = tmp_path / "input.srt"
    subtitle_path.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nHello world\n",
        encoding="utf-8",
    )

    settings = {
        "custom_prompt": "",
        "llm_model": "mimo-v2.5",
        "llm_api_key": "task-key",
        "llm_base_url": "https://example.test/v1",
        "thread_num": 1,
        "batch_size": 1,
        "max_word_count_cjk": 31,
        "max_word_count_english": 16,
    }

    monkeypatch.setattr(
        config_module, "get_config_value", lambda key, default=None: settings.get(key, default)
    )
    _mock_llm_runtime(monkeypatch, settings)

    created = {}
    class Client:
        def close(self):
            created["closed"] = True

    client = Client()

    def fake_create_client(base_url: str, api_key: str):
        created["base_url"] = base_url
        created["api_key"] = api_key
        return client

    monkeypatch.setattr(llm_module, "create_client", fake_create_client)

    class FakeSplitter:
        def __init__(self, thread_num, model, llm_client=None, **_kwargs):
            created["splitter_client"] = llm_client
            created["splitter_limits"] = (
                _kwargs.get("max_word_count_cjk"),
                _kwargs.get("max_word_count_english"),
            )
            created["splitter_target_language"] = _kwargs.get("target_language")
            created["splitter_cache_namespace"] = _kwargs.get("cache_namespace")

        def split_subtitle(self, asr_data):
            return asr_data

    monkeypatch.setattr(split_module, "SubtitleSplitter", FakeSplitter)
    monkeypatch.setenv("OPENAI_API_KEY", "original-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://original.test/v1")

    task = task_manager.create_task("subtitle")
    req = SubtitleRequest(
        subtitle_file=str(subtitle_path),
        llm_provider="custom",
        llm_model="mimo-v2.5",
        need_optimize=True,
        need_translate=False,
    )

    asyncio.run(_run_subtitle(task.id, req))

    assert created == {
        "base_url": "https://example.test/v1",
        "api_key": "task-key",
        "splitter_client": client,
        "splitter_limits": (31, 16),
        "splitter_target_language": "",
        "splitter_cache_namespace": "",
        "closed": True,
    }
    assert os.environ["OPENAI_API_KEY"] == "original-key"
    assert os.environ["OPENAI_BASE_URL"] == "https://original.test/v1"


def test_candidate_subtitle_pipeline_writes_isolated_output_and_metadata(
    tmp_path,
    monkeypatch,
    passthrough_optimizer,
):
    import asyncio

    subtitle_path = tmp_path / "input.srt"
    subtitle_path.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nHello world\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: {"thread_num": 1, "batch_size": 1}.get(key, default),
    )
    _mock_llm_runtime(monkeypatch, {"llm_api_key": "test-key", "llm_base_url": "https://example.test/v1"})
    created = {}

    class FakeSplitter:
        def __init__(self, **kwargs):
            created["cache_namespace"] = kwargs.get("cache_namespace")

        def split_subtitle(self, asr_data):
            return asr_data

    monkeypatch.setattr(split_module, "SubtitleSplitter", FakeSplitter)
    identity = resolve_translation_pipeline_identity(
        {
            QUALITY_PIPELINE_FLAG: "1",
            QUALITY_PIPELINE_REVISION: "phase8-r1",
        }
    )
    task = task_manager.create_task("subtitle")

    asyncio.run(
        _run_subtitle(
            task.id,
            SubtitleRequest(
                subtitle_file=str(subtitle_path),
                need_optimize=True,
                need_translate=False,
            ),
            identity,
        )
    )

    output_path = tmp_path / f"input_candidate_phase8-r1_{task.id}_processed.srt"
    result = task_manager.get_task(task.id).result
    assert output_path.is_file()
    assert not subtitle_path.with_stem("input_processed").exists()
    assert created["cache_namespace"] == identity.cache_namespace
    assert result["subtitle_file"] == str(output_path)
    assert result["pipeline"] == {"variant": "candidate", "revision": "phase8-r1"}


def test_candidate_subtitle_pipeline_writes_task_scoped_efficiency_snapshot(
    tmp_path,
    monkeypatch,
):
    import asyncio
    import json

    subtitle_path = tmp_path / "input.srt"
    subtitle_path.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nHello world\n",
        encoding="utf-8",
    )
    settings = {
        "llm_model": "deepseek-v4-flash",
        "llm_api_key": "task-key",
        "llm_base_url": "https://api.deepseek.com/v1",
        "thread_num": 1,
        "batch_size": 1,
    }
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: settings.get(key, default),
    )
    _mock_llm_runtime(monkeypatch, settings)

    class Client:
        _subforge_telemetry = LLMTaskTelemetry()

        def close(self):
            pass

    monkeypatch.setattr(llm_module, "create_client", lambda **_kwargs: Client())

    class FakeSplitter:
        def __init__(self, **_kwargs):
            pass

        def split_subtitle(self, asr_data):
            return asr_data

    monkeypatch.setattr(split_module, "SubtitleSplitter", FakeSplitter)
    identity = resolve_translation_pipeline_identity(
        {
            QUALITY_PIPELINE_FLAG: "1",
            QUALITY_PIPELINE_REVISION: "phase8-r1",
        }
    )
    task = task_manager.create_task("subtitle")

    asyncio.run(
        _run_subtitle(
            task.id,
            SubtitleRequest(
                subtitle_file=str(subtitle_path),
                llm_provider="deepseek",
                llm_model="deepseek-v4-flash",
                need_optimize=False,
                need_translate=False,
            ),
            identity,
        )
    )

    result = task_manager.get_task(task.id).result
    telemetry_path = Path(result["telemetry_file"])
    payload = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert telemetry_path.name.endswith("_processed.telemetry.json")
    assert payload["task_id"] == task.id
    assert len(payload["workload_id"]) == 64
    assert payload["pipeline"] == {
        "variant": "candidate",
        "revision": "phase8-r1",
    }
    assert payload["metrics"]["request_attempts"] == 0


def test_candidate_telemetry_includes_text_free_repair_shadow(tmp_path):
    identity = resolve_translation_pipeline_identity(
        {
            QUALITY_PIPELINE_FLAG: "1",
            QUALITY_PIPELINE_REVISION: "phase8-r1",
        }
    )

    class Client:
        _subforge_telemetry = LLMTaskTelemetry()

    class Summary:
        @staticmethod
        def to_dict():
            return {
                "schema_version": 1,
                "counts": {"recorded_plan_observations": 0},
            }

    class Translator:
        @staticmethod
        def shadow_repair_summary():
            return Summary()

        @staticmethod
        def canonical_evidence_summary():
            return CanonicalSummary()

    class CanonicalSummary:
        @staticmethod
        def to_dict():
            return {
                "schema_version": 1,
                "counts": {
                    "terminology_line_count": 2,
                    "asr_labeled_line_count": 1,
                    "parseable_mapping_count": 1,
                    "mapping_with_source_match_count": 1,
                    "source_mapping_match_count": 1,
                    "supported_source_mapping_match_count": 0,
                    "rejected_source_mapping_match_count": 1,
                },
            }

    telemetry_path = _write_candidate_telemetry(
        tmp_path / "candidate.srt",
        Client(),
        identity,
        Translator(),
    )

    assert telemetry_path is not None
    payload = json.loads(telemetry_path.read_text(encoding="utf-8"))
    assert payload["repair_shadow"] == {
        "schema_version": 1,
        "counts": {"recorded_plan_observations": 0},
    }
    assert payload["canonical_evidence"] == CanonicalSummary.to_dict()
    assert set(payload["canonical_evidence"]) == {"schema_version", "counts"}
    assert all(
        isinstance(value, int)
        for value in payload["canonical_evidence"]["counts"].values()
    )
@pytest.mark.parametrize("enabled", [True, False])
def test_subtitle_pipeline_cleans_chinese_translation_punctuation(tmp_path, monkeypatch, enabled):
    import asyncio

    created = {}
    subtitle_path = tmp_path / "input.srt"
    subtitle_path.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nHello, world.\n",
        encoding="utf-8",
    )
    settings = {
        "thread_num": 1,
        "batch_size": 1,
        "replace_chinese_punctuation": enabled,
    }
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: settings.get(key, default),
    )
    _mock_llm_runtime(monkeypatch, settings)

    class FakeSplitter:
        def __init__(self, **_kwargs):
            created["target_language"] = _kwargs.get("target_language")

        def split_subtitle(self, asr_data):
            return asr_data

    class FakeTranslator:
        def translate_subtitle(self, asr_data):
            asr_data.segments[0].translated_text = "你好，世界。准备好了吗？"
            return asr_data

    monkeypatch.setattr(split_module, "SubtitleSplitter", FakeSplitter)
    monkeypatch.setattr(
        TranslatorFactory,
        "create_translator",
        staticmethod(lambda **_kwargs: FakeTranslator()),
    )

    task = task_manager.create_task("subtitle")
    asyncio.run(
        _run_subtitle(
            task.id,
            SubtitleRequest(
                subtitle_file=str(subtitle_path),
                target_language="chinese",
                translator="bing",
                need_optimize=False,
                need_translate=True,
            ),
        )
    )

    output = subtitle_path.with_stem("input_processed").read_text(encoding="utf-8")
    assert created == {}  # Disabling smart splitting must not call the splitter.
    expected = "你好  世界  准备好了吗" if enabled else "你好，世界。准备好了吗？"
    assert output.splitlines()[-2:] == [expected, "Hello, world."]
    assert task_manager.get_task(task.id).result["segments"][0]["translated"] == expected


@pytest.mark.parametrize("unresolved", [[], [1]])
def test_pipeline_forwards_cjk_budget_and_reports_faithful_overflow(tmp_path, monkeypatch, unresolved):
    import asyncio

    import subforge.core.translate.context as context_module

    source = tmp_path / "input.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:06,000\nThe 2026 Lexus ES350H Premium All-Wheel Drive.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config_module, "get_config_value", lambda key, default=None: {
        "thread_num": 1, "batch_size": 1, "max_word_count_cjk": 16,
    }.get(key, default))
    _mock_llm_runtime(monkeypatch, {"llm_api_key": "test-key", "llm_base_url": "https://example.test/v1"})
    monkeypatch.setattr(llm_module, "create_client", lambda **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(context_module, "build_translation_context", lambda *a, **kw: context_module.TranslationContext())
    received = {}

    class Translator:
        readability_issues = [{"id": 1, "units": 18, "limit": 16}]
        structure_review = {"status": "needs_review" if unresolved else "passed", "unresolved_boundaries": unresolved}

        def translate_subtitle(self, data):
            data.segments[0].translated_text = "2026款雷克萨斯ES350H Premium全轮驱动版"
            return data

    def factory(**kwargs):
        received.update(kwargs)
        return Translator()

    monkeypatch.setattr(TranslatorFactory, "create_translator", staticmethod(factory))
    task = task_manager.create_task("subtitle")
    asyncio.run(_run_subtitle(task.id, SubtitleRequest(
        subtitle_file=str(source), translator="llm", need_optimize=False,
    )))
    done = task_manager.get_task(task.id)
    assert done.status.value == "completed"
    assert received["max_word_count_cjk"] == 16
    assert "reading budget" in done.result["warnings"][0]
    assert "ES350H Premium全轮驱动版" in Path(done.result["subtitle_file"]).read_text()
    assert done.result["quality_review"]["structure"] == Translator.structure_review
    assert any("字幕结构仍需复核" in w for w in done.result["warnings"]) == bool(unresolved)


@pytest.mark.parametrize("unsafe", [False, True])
def test_opening_preparation_precedes_context_preview_ids_and_source_lock(tmp_path, monkeypatch, unsafe):
    import asyncio

    import subforge.core.translate.context as context_module
    from subforge.core.asr.asr_data import ASRWord
    from subforge.core.split.boundary import _make_cue

    fixture = json.loads((Path(__file__).parents[1] / "fixtures/asr/ranger_raptor_presentation.json").read_text())
    words = [ASRWord(text, start, end, timing_source="estimated" if unsafe else "imported", language_code="en")
             for text, start, end in fixture["words"][:22]]
    original = ASRData([_make_cue(words, "")])
    source = tmp_path / "input.srt"
    source.write_text("1\n00:00:10,222 --> 00:00:17,412\n" + original.segments[0].text + "\n")
    monkeypatch.setattr(ASRData, "from_subtitle_file", staticmethod(lambda _path: original))
    monkeypatch.setattr(config_module, "get_config_value", lambda key, default=None: {
        "thread_num": 1, "batch_size": 2, "max_word_count_cjk": 16,
    }.get(key, default))
    _mock_llm_runtime(monkeypatch, {"llm_api_key": "test-key", "llm_base_url": "https://example.test/v1"})
    monkeypatch.setattr(llm_module, "create_client", lambda **_kw: SimpleNamespace(close=lambda: None))
    received = {}
    expected_count = 1 if unsafe else 2

    def context(data, **_kwargs):
        received["context_count"] = len(data.segments)
        return context_module.TranslationContext()

    monkeypatch.setattr(context_module, "build_translation_context", context)

    class Translator:
        def __init__(self, callback):
            self.callback = callback

        def translate_subtitle(self, data):
            assert len(data.segments) == expected_count
            received["sources"] = [cue.text for cue in data.segments]
            items = [SubtitleProcessData(i, cue.text, "这几天体验2026款福特 Ranger Raptor")
                     for i, cue in enumerate(data.segments, 1)]
            self.callback(items)
            assert all(cue.translated_text for cue in data.segments)
            return data

    monkeypatch.setattr(TranslatorFactory, "create_translator", staticmethod(lambda **kw: Translator(kw["update_callback"])))
    task = task_manager.create_task("subtitle")
    asyncio.run(_run_subtitle(task.id, SubtitleRequest(
        subtitle_file=str(source), translator="llm", need_optimize=False,
        need_translate=True, need_reflect=False,
    )))
    done = task_manager.get_task(task.id)
    assert done.status.value == "completed", done.error
    assert received["context_count"] == expected_count
    assert len(original.segments) == 1
    assert any("vehicle presentation require review" in warning for warning in done.result.get("warnings", [])) is unsafe
    if not unsafe:
        assert "Ford" not in received["sources"][0]
        assert received["sources"][1].endswith("2026 Ford Ranger Raptor,")


def test_subtitle_pipeline_finalizes_word_backed_sentence_timing(tmp_path, monkeypatch, passthrough_optimizer):
    import asyncio

    subtitle_path = tmp_path / "input.srt"
    subtitle_path.write_text(
        "1\n00:00:00,000 --> 00:00:00,400\nHello\n\n"
        "2\n00:00:00,420 --> 00:00:01,000\nworld.\n\n"
        "3\n00:00:02,000 --> 00:00:02,400\nNext\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: {"thread_num": 1, "batch_size": 1}.get(key, default),
    )
    _mock_llm_runtime(monkeypatch, {"llm_api_key": "test-key", "llm_base_url": "https://example.test/v1"})

    class FakeSplitter:
        def __init__(self, **_kwargs):
            pass

        def split_subtitle(self, asr_data):
            return ASRData(
                [
                    ASRDataSeg.from_segments(
                        asr_data.segments[:2],
                        text="Hello world.",
                    ),
                    ASRDataSeg.from_segments(
                        asr_data.segments[2:],
                        text="Next",
                    ),
                ]
            )

    monkeypatch.setattr(split_module, "SubtitleSplitter", FakeSplitter)

    task = task_manager.create_task("subtitle")
    asyncio.run(
        _run_subtitle(
            task.id,
            SubtitleRequest(
                subtitle_file=str(subtitle_path),
                need_optimize=True,
                need_translate=False,
            ),
        )
    )

    output = subtitle_path.with_stem("input_processed").read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:01,160" in output
    assert "00:00:02,000 --> 00:00:02,400" in output


def test_subtitle_pipeline_hides_speaker_markers_in_final_output(tmp_path, monkeypatch):
    import asyncio

    subtitle_path = tmp_path / "input.srt"
    subtitle_path.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n[Speaker 1] Hello world\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: {
            "speaker_diarization": "auto",
            "thread_num": 1,
            "batch_size": 1,
            "replace_chinese_punctuation": True,
        }.get(key, default),
    )
    _mock_llm_runtime(monkeypatch, {})

    class FakeSplitter:
        def __init__(self, **_kwargs):
            pass

        def split_subtitle(self, asr_data):
            return asr_data

    class FakeTranslator:
        def translate_subtitle(self, asr_data):
            asr_data.segments[0].translated_text = "你好世界"
            return asr_data

    monkeypatch.setattr(split_module, "SubtitleSplitter", FakeSplitter)
    monkeypatch.setattr(
        TranslatorFactory,
        "create_translator",
        staticmethod(lambda **_kwargs: FakeTranslator()),
    )

    task = task_manager.create_task("subtitle")
    asyncio.run(
        _run_subtitle(
            task.id,
            SubtitleRequest(
                subtitle_file=str(subtitle_path),
                target_language="chinese",
                translator="bing",
                need_optimize=False,
                need_translate=True,
            ),
        )
    )

    output = subtitle_path.with_stem("input_processed").read_text(encoding="utf-8")
    result = task_manager.get_task(task.id).result
    assert "Speaker 1" not in output
    assert not any(line.startswith("- ") for line in output.splitlines())
    assert "你好世界" in output
    assert "Hello world" in output
    assert result["segments"][0]["speaker"] == "Speaker 1"


def test_backend_parse_srt_exposes_speaker_as_metadata():
    segments = parse_srt(
        "1\n00:00:00,000 --> 00:00:01,000\n[Speaker 2] Yes, exactly.\n"
    )

    assert segments[0]["text"] == "Yes, exactly."
    assert segments[0]["speaker"] == "Speaker 2"


def test_subtitle_pipeline_does_not_split_bilingual_cues_after_translation(
    tmp_path,
    monkeypatch,
):
    import asyncio

    subtitle_path = tmp_path / "input.srt"
    source = (
        "I don't really think there's any point in going into sport, "
        "especially since we're trying to be efficient."
    )
    subtitle_path.write_text(
        f"1\n00:00:00,000 --> 00:00:04,000\n{source}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: {
            "thread_num": 1,
            "batch_size": 1,
            "replace_chinese_punctuation": True,
        }.get(key, default),
    )
    _mock_llm_runtime(monkeypatch, {})

    class FakeSplitter:
        def __init__(self, **_kwargs):
            pass

        def split_subtitle(self, asr_data):
            return asr_data

    class FakeTranslator:
        def translate_subtitle(self, asr_data):
            asr_data.segments[
                0
            ].translated_text = "我觉得没必要切到运动模式 毕竟咱们现在是奔着省油去的"
            return asr_data

    monkeypatch.setattr(split_module, "SubtitleSplitter", FakeSplitter)
    monkeypatch.setattr(
        TranslatorFactory,
        "create_translator",
        staticmethod(lambda **_kwargs: FakeTranslator()),
    )

    task = task_manager.create_task("subtitle")
    asyncio.run(
        _run_subtitle(
            task.id,
            SubtitleRequest(
                subtitle_file=str(subtitle_path),
                target_language="chinese",
                translator="bing",
                need_optimize=False,
                need_translate=True,
            ),
        )
    )

    output_path = subtitle_path.with_stem("input_processed")
    output = output_path.read_text(encoding="utf-8")
    assert output.count(" --> ") == 1
    assert source in output
    assert "我觉得没必要切到运动模式 毕竟咱们现在是奔着省油去的" in output


@pytest.mark.parametrize("candidate", [False, True])
def test_failed_translation_saves_punctuation_cleaned_recovery_file(
    tmp_path,
    monkeypatch,
    candidate,
):
    import asyncio

    subtitle_path = tmp_path / "input.srt"
    subtitle_path.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nFirst source.\n\n"
        "2\n00:00:01,100 --> 00:00:02,000\nSecond source.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        config_module,
        "get_config_value",
        lambda key, default=None: {
            "thread_num": 1,
            "batch_size": 2,
            "replace_chinese_punctuation": True,
        }.get(key, default),
    )
    _mock_llm_runtime(monkeypatch, {})

    class FakeSplitter:
        def __init__(self, **_kwargs):
            pass

        def split_subtitle(self, asr_data):
            return asr_data

    class FakeTranslator:
        def __init__(self, update_callback):
            self.update_callback = update_callback

        recovery_review = {"status": "partial", "missing_indices": [2], "reviewed_indices": [1], "unchecked_indices": []}

        def translate_subtitle(self, _asr_data):
            self.update_callback(
                [
                    SubtitleProcessData(
                        index=1,
                        original_text="First source.",
                        translated_text="第一条，已经完成。",
                    )
                ]
            )
            raise RuntimeError("second item failed")

    monkeypatch.setattr(split_module, "SubtitleSplitter", FakeSplitter)
    monkeypatch.setattr(
        TranslatorFactory,
        "create_translator",
        staticmethod(lambda **kwargs: FakeTranslator(kwargs["update_callback"])),
    )

    task = task_manager.create_task("subtitle")
    identity = (
        resolve_translation_pipeline_identity(
            {
                QUALITY_PIPELINE_FLAG: "1",
                QUALITY_PIPELINE_REVISION: "phase8-r1",
            }
        )
        if candidate
        else None
    )
    asyncio.run(
        _run_subtitle(
            task.id,
            SubtitleRequest(
                subtitle_file=str(subtitle_path),
                target_language="chinese",
                translator="bing",
                need_optimize=False,
                need_translate=True,
            ),
            identity,
        )
    )

    recovery_path = (
        subtitle_path.with_stem(f"input_candidate_phase8-r1_{task.id}_recovery")
        if candidate
        else subtitle_path.with_stem("input_recovery")
    )
    recovery = recovery_path.read_text(encoding="utf-8")
    task_result = task_manager.get_task(task.id)

    assert "第一条  已经完成" in recovery.splitlines()
    assert "第二条" not in recovery
    assert task_result.status.value == "failed"
    expected_result = {"recovery_file": str(recovery_path), "quality_review": {"recovery": FakeTranslator.recovery_review}}
    if candidate:
        expected_result["pipeline"] = {
            "variant": "candidate",
            "revision": "phase8-r1",
        }
    assert task_result.result == expected_result
    assert task_result.subtitle_file == str(recovery_path)


@pytest.mark.parametrize("failure", ["cancel", "readonly", "save_failed", "all_outputs_failed"])
def test_lifecycle_preserves_usable_translation_on_cancel_or_output_error(tmp_path, monkeypatch, failure):
    import asyncio
    import tempfile

    import subforge.config as paths

    source = tmp_path / "input.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\nFirst source.\n", encoding="utf-8")
    work = tmp_path / "durable"
    monkeypatch.setattr(paths, "WORK_PATH", work)
    monkeypatch.setattr(config_module, "get_config_value", lambda key, default=None: {
        "thread_num": 1, "batch_size": 1, "replace_chinese_punctuation": True,
    }.get(key, default))
    _mock_llm_runtime(monkeypatch, {})
    original_save = ASRData.save
    named_temporary_file = tempfile.NamedTemporaryFile
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", lambda **kwargs: named_temporary_file(**{"dir": tmp_path, **kwargs}))

    def save(data, path, *args, **kwargs):
        path = Path(path)
        if (
            path.name.endswith("_processed.srt")
            or (failure == "readonly" and path.parent == tmp_path and path.name == "input_recovery.srt")
            or (failure == "all_outputs_failed" and not path.name.endswith("_partial.srt"))
        ):
            raise PermissionError("output folder is read-only")
        return original_save(data, str(path), *args, **kwargs)

    monkeypatch.setattr(ASRData, "save", save)
    task = task_manager.create_task("subtitle")

    class Translator:
        def __init__(self, **kwargs):
            self.callback = kwargs["update_callback"]

        def translate_subtitle(self, data):
            self.callback([SubtitleProcessData(index=1, original_text="First source.", translated_text="第一条，已经完成。")])
            if failure == "cancel":
                task_manager.cancel_task(task.id)
                raise asyncio.CancelledError()
            if failure == "readonly":
                raise RuntimeError("provider stopped")
            return data

    monkeypatch.setattr(TranslatorFactory, "create_translator", staticmethod(lambda **kw: Translator(**kw)))
    req = SubtitleRequest(subtitle_file=str(source), translator="bing", need_optimize=False)
    if failure == "cancel":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(_run_subtitle(task.id, req))
    else:
        asyncio.run(_run_subtitle(task.id, req))

    info = task_manager.get_task(task.id)
    assert info.status.value == ("cancelled" if failure == "cancel" else "failed")
    assert info.result and info.result.get("recovery_file")
    output = Path(info.result["recovery_file"])
    assert output.is_file()
    assert "第一条  已经完成" in output.read_text(encoding="utf-8-sig").splitlines()
    assert "First source." in source.read_text()
    if failure == "readonly":
        assert output.is_relative_to(work)
        assert info.result.get("warnings")
    elif failure == "all_outputs_failed":
        assert output.name.endswith("_partial.srt")
        assert info.result.get("warnings")
    else:
        assert output == source.with_stem("input_recovery")
