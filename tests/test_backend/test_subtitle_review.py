"""Exercise editor snapshot repair with real structural gates and no paid calls."""

import asyncio
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.api import config, subtitle_review
from app.api.subtitle_review import ReviewRequest, _run_review, start_review
from app.core.task_manager import TaskManager, TaskResourceBusyError

from subforge.core import llm
from subforge.core.translate.llm_translator import LLMTranslator
from subforge.settings import LlmRuntimeConfig


@pytest.fixture
def review_request(tmp_path):
    path = tmp_path / "original.srt"
    path.write_text("Keep the original file unchanged.")
    return ReviewRequest(subtitle_file=str(path), llm_provider="deepseek", llm_model="deepseek-flash", segments=[
        {"id": 475, "start": "00:27:03.881", "end": "00:27:05.849", "text": "which is one of the softest center consoles", "translated": "这中央扶手是我摸过最软的之一"},
        {"id": 476, "start": "00:27:05.889", "end": "00:27:06.914", "text": "I've ever felt in my life.", "translated": "我这辈子摸过的里面"},
    ])


@pytest.fixture
def runtime():
    return LlmRuntimeConfig(provider="deepseek", base_url="https://api.deepseek.com/v1", api_key="test-key", model="deepseek-flash")


@pytest.fixture
def worker(monkeypatch):
    manager = TaskManager()
    monkeypatch.setattr(subtitle_review, "task_manager", manager)
    client = SimpleNamespace(close=Mock())
    monkeypatch.setattr(llm, "create_client", lambda **kwargs: client)
    close = Mock()
    monkeypatch.setattr(llm, "close_client", close)
    fidelity = Mock()
    monkeypatch.setattr(LLMTranslator, "_validate_chinese_window_fidelity", fidelity)

    def candidate(self, source, current):
        return source, [replace(source[0], translated_text="中央扶手相当柔软"), replace(source[1], translated_text="是我这辈子摸过最软的之一")], None

    monkeypatch.setattr(LLMTranslator, "_repair_chinese_fluency_window_with_retries", candidate)
    return manager, close, fidelity


@pytest.mark.parametrize("enabled", [True, False])
def test_local_repair_respects_punctuation_setting(review_request, runtime, worker, monkeypatch, enabled):
    manager, _, fidelity = worker
    monkeypatch.setattr(config, "get_config_value", lambda key, default=None: enabled)
    raw = ["中央扶手，相当柔软。", "是我这辈子摸过最软的之一！"]

    def candidate(self, source, current):
        return source, [replace(s, translated_text=t) for s, t in zip(source, raw)], None

    monkeypatch.setattr(LLMTranslator, "_repair_chinese_fluency_window_with_retries", candidate)
    task = manager.create_task("subtitle-review")
    asyncio.run(_run_review(task.id, review_request, runtime))
    done = manager.get_task(task.id)
    assert done.status.value == "completed", done.error
    assert fidelity.called
    expected = ["中央扶手  相当柔软", "是我这辈子摸过最软的之一"] if enabled else raw
    assert [s["translated"] for s in done.result["repaired_segments"]] == expected


def test_local_repair_validates_and_returns_only_fixed_translations(review_request, runtime, worker):
    manager, close, fidelity = worker
    before = Path(review_request.subtitle_file).read_bytes()
    first = review_request.segments[0]
    previous = first.model_copy(update={"id": first.id - 1, "speaker": "other", "start": "00:27:00.000", "end": first.start})
    review_request = ReviewRequest(**{**review_request.model_dump(), "previous_context": [previous.model_dump()]})
    task = manager.create_task("subtitle-review")
    asyncio.run(_run_review(task.id, review_request, runtime))
    done = manager.get_task(task.id)
    assert done.status.value == "completed"
    assert done.preview_segments is None  # The window must never replace the full editor.
    result = done.result["repaired_segments"]
    assert [s["id"] for s in result] == [s.id for s in review_request.segments]
    for original, fixed in zip(review_request.segments, result):
        assert {k: v for k, v in fixed.items() if k != "translated"} == {k: v for k, v in original.model_dump().items() if k != "translated"}
    assert result[1]["translated"] == "是我这辈子摸过最软的之一"
    assert Path(review_request.subtitle_file).read_bytes() == before
    fidelity.assert_called_once()
    close.assert_called_once()


def test_unrepaired_repetition_is_rejected_before_fidelity(review_request, runtime, worker, monkeypatch):
    manager, close, fidelity = worker
    monkeypatch.setattr(LLMTranslator, "_repair_chinese_fluency_window_with_retries", lambda self, a, b: (a, b, None))
    task = manager.create_task("subtitle-review")
    asyncio.run(_run_review(task.id, review_request, runtime))
    done = manager.get_task(task.id)
    assert done.status.value == "failed" and "repeat" in done.error
    assert not done.result
    fidelity.assert_not_called()
    close.assert_called_once()


def test_fidelity_failure_retains_original_and_closes_client(review_request, runtime, worker):
    manager, close, fidelity = worker
    fidelity.side_effect = ValueError("Dropped lifetime qualification")
    task = manager.create_task("subtitle-review")
    asyncio.run(_run_review(task.id, review_request, runtime))
    assert manager.get_task(task.id).status.value == "failed"
    assert manager.get_task(task.id).result is None
    close.assert_called_once()


def test_cancelled_job_never_requests_a_rewrite(review_request, runtime, worker, monkeypatch):
    manager, close, _ = worker
    rewrite = Mock()
    monkeypatch.setattr(LLMTranslator, "_repair_chinese_fluency_window_with_retries", rewrite)
    task = manager.create_task("subtitle-review")
    manager.cancel_task(task.id)
    asyncio.run(_run_review(task.id, review_request, runtime))
    assert manager.get_task(task.id).status.value == "cancelled"
    rewrite.assert_not_called()
    close.assert_called_once()


def test_cancellation_during_validation_drains_worker_and_retains_original(review_request, runtime, worker):
    manager, close, fidelity = worker
    entered, release = threading.Event(), threading.Event()

    def validating(*args):
        entered.set()
        assert release.wait(5)

    fidelity.side_effect = validating
    before = Path(review_request.subtitle_file).read_bytes()

    async def run():
        task = manager.create_task("subtitle-review")
        running = asyncio.create_task(_run_review(task.id, review_request, runtime))
        manager.register_running_task(task.id, running)
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            manager.cancel_task(task.id)
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert manager.get_task(task.id).result is None
        assert manager.get_task(task.id).status.value == "cancelled"

    asyncio.run(run())
    assert Path(review_request.subtitle_file).read_bytes() == before
    close.assert_called_once()


@pytest.mark.parametrize("invalid", ["speaker", "ids", "empty", "time", "size", "language"])
def test_repair_request_bounds_and_turn_guards(review_request, invalid):
    data = review_request.model_dump()
    if invalid == "speaker":
        data["segments"][0]["speaker"] = "A"
        data["segments"][1]["speaker"] = "B"
    elif invalid == "ids":
        data["segments"][1]["id"] = 477
    elif invalid == "empty":
        data["segments"][0]["text"] = ""
    elif invalid == "time":
        data["segments"][0]["end"] = data["segments"][0]["start"]
    elif invalid == "size":
        data["segments"] *= 4
    else:
        data["target_language"] = "english"
    with pytest.raises(ValidationError):
        ReviewRequest(**data)


def test_start_uses_the_same_document_lock_and_checks_config(review_request, runtime, monkeypatch):
    monkeypatch.setattr(subtitle_review, "validate_path", Path)
    monkeypatch.setattr(config, "get_llm_runtime_config", lambda: runtime)
    schedule = Mock(return_value="review-task")
    monkeypatch.setattr(subtitle_review, "schedule_background_task", schedule)
    assert asyncio.run(start_review(review_request))["task_id"] == "review-task"
    assert schedule.call_args.kwargs["resource_key"] == f"subtitle:{Path(review_request.subtitle_file).resolve()}"
    review_request.llm_model = "a-stale-model"
    with pytest.raises(HTTPException) as error:
        asyncio.run(start_review(review_request))
    assert error.value.status_code == 409
    assert schedule.call_count == 1


def test_start_reports_an_existing_document_job(review_request, runtime, monkeypatch):
    monkeypatch.setattr(subtitle_review, "validate_path", Path)
    monkeypatch.setattr(config, "get_llm_runtime_config", lambda: runtime)
    monkeypatch.setattr(subtitle_review, "schedule_background_task", Mock(side_effect=TaskResourceBusyError("busy")))
    with pytest.raises(HTTPException) as error:
        asyncio.run(start_review(review_request))
    assert error.value.status_code == 409


def test_review_accepts_other_speaker_only_as_readonly_neighbor(review_request):
    data = review_request.model_dump()
    last = data["segments"][-1]
    after = dict(last, id=last["id"]+1, start=last["end"], end="00:27:15,000", speaker="other")
    request = ReviewRequest(**{**data, "next_context": [after]})
    assert request.next_context[0].speaker == "other"
    assert after["id"] not in [s.id for s in request.segments]
    with pytest.raises(ValidationError):
        ReviewRequest(**{**data, "previous_context": [after]})


@pytest.mark.parametrize("variant", ["fill", "inflate", "wrong_number"])
def test_missing_translation_is_not_measured_against_empty_text(runtime, worker, monkeypatch, variant):
    manager, close, fidelity = worker
    req = ReviewRequest(subtitle_file="example.srt", segments=[
        dict(id=1, start="00:00:00.000", end="00:00:01.000", text="Yes.", translated="对"),
        dict(id=2, start="00:00:01.000", end="00:00:04.000",
             text="This camera has seven stops of stabilization.", translated=""),
        dict(id=3, start="00:00:04.000", end="00:00:05.000", text="Okay.", translated="好"),
    ])
    fixed = ["对", "这台相机有七档防抖", "好"]
    if variant == "inflate":
        fixed[0] = "这件事确实完全正确"
    if variant == "wrong_number":
        fixed[1] = "这台相机有九档防抖"
        fidelity.side_effect = ValueError("changed the number of stops")

    def candidate(self, source, current):
        return source, [replace(s, translated_text=t) for s, t in zip(source, fixed)], None

    monkeypatch.setattr(LLMTranslator, "_repair_chinese_fluency_window_with_retries", candidate)
    task = manager.create_task("subtitle-review")
    asyncio.run(_run_review(task.id, req, runtime))
    done = manager.get_task(task.id)
    if variant == "fill":
        assert done.status == "completed" and fidelity.called
        assert [s["translated"] for s in done.result["repaired_segments"]] == fixed
    else:
        assert done.status == "failed" and not done.result
    close.assert_called_once()
