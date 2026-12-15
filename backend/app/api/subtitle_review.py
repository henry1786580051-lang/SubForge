"""Bounded, cancellable repair of an editor snapshot without touching its file."""

import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from app.api.subtitles import SegmentData, _timestamp_to_ms
from app.core.blocking import run_blocking
from app.core.task_manager import TaskResourceBusyError, task_manager
from app.security import validate_path
from app.services.task_runtime import schedule_background_task
from subforge.core.translate.glossaries import GlossaryDomain

router = APIRouter()
_background_tasks: set[asyncio.Task] = set()


class ReviewRequest(BaseModel):
    subtitle_file: str = Field(max_length=4096)
    segments: list[SegmentData] = Field(min_length=1, max_length=6)
    previous_context: list[SegmentData] = Field(default_factory=list, max_length=4)
    next_context: list[SegmentData] = Field(default_factory=list, max_length=4)
    glossary_domain: GlossaryDomain = Field(
        default="auto", description="Domain termbase for English to Simplified Chinese LLM translation.",
    )
    target_language: Literal["chinese", "cantonese"] = "chinese"
    llm_provider: str = Field(default="", max_length=64)
    llm_model: str = Field(default="", max_length=256)
    custom_prompt: str = Field(default="", max_length=100_000)

    @model_validator(mode="after")
    def check_window(self):
        timeline = [*self.previous_context, *self.segments, *self.next_context]
        if sum(len(s.text) + len(s.translated) for s in self.segments) > 16000:
            raise ValueError("局部修复窗口过长，请选择更小的片段")
        if sum(len(s.text) + len(s.translated) for s in [*self.previous_context, *self.next_context]) > 16000:
            raise ValueError("只读上下文过长")
        if any(s.id <= 0 or not s.text.strip() for s in timeline):
            raise ValueError("局部修复需要有效编号和完整原文")
        if any(b.id != a.id + 1 for a, b in zip(timeline, timeline[1:])):
            raise ValueError("局部修复仅支持连续字幕")
        if len({s.speaker for s in self.segments if s.speaker}) > 1:
            raise ValueError("局部修复不能跨越不同说话人")
        for s in timeline:
            if _timestamp_to_ms(s.end, strict=True) <= _timestamp_to_ms(s.start, strict=True):
                raise ValueError("局部修复需要有效的显示时间")
        for a, b in zip(timeline, timeline[1:]):
            if _timestamp_to_ms(b.start, strict=True) < _timestamp_to_ms(a.start, strict=True):
                raise ValueError("局部修复的时间顺序无效")
        return self


@router.post("/repair")
async def start_review(req: ReviewRequest):
    from app.api.config import get_llm_runtime_config
    from app.api.subtitle import SubtitleRequest, _validate_expected_llm_config

    try:
        path = validate_path(req.subtitle_file)
    except ValueError as exc:
        raise HTTPException(403, "Access denied") from exc
    if not path.is_file():
        raise HTTPException(404, "字幕文件不存在")
    try:
        runtime = get_llm_runtime_config()
        _validate_expected_llm_config(SubtitleRequest(
            subtitle_file=str(path), translator="llm", llm_provider=req.llm_provider,
            llm_model=req.llm_model,
        ), runtime)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    try:
        task_id = schedule_background_task(
            task_type="subtitle-review", resource_key=f"subtitle:{path.resolve()}",
            runner=lambda current_id: _run_review(current_id, req, runtime),
            background_tasks=_background_tasks,
        )
    except TaskResourceBusyError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"task_id": task_id, "status": "started"}


async def _run_review(task_id, req, runtime):
    from app.api.config import get_config_value
    from subforge.core.entities import SubtitleProcessData
    from subforge.core.llm import cancel_client_requests, close_client, create_client
    from subforge.core.llm.client import LLMRequestCancelled
    from subforge.core.translate.llm_translator import LLMTranslator
    from subforge.core.translate.types import TargetLanguage
    from subforge.core.utils.subtitle_text import finalize_chinese_translation_punctuation

    resources = {}

    def cancel():
        if resources.get("translator") is not None:
            resources["translator"].stop()
        if resources.get("client") is not None:
            cancel_client_requests(resources["client"])

    task_manager.register_cancel_callback(task_id, cancel)

    def repair():
        client = create_client(base_url=runtime.base_url, api_key=runtime.api_key)
        resources["client"] = client
        translator = None
        try:
            translator = LLMTranslator(
                1, 6, TargetLanguage.CANTONESE if req.target_language == "cantonese" else TargetLanguage.SIMPLIFIED_CHINESE,
                runtime.model, req.custom_prompt, False, None, use_cache=False, llm_client=client,
                glossary_domain=req.glossary_domain,
            )
            timeline = [*req.previous_context, *req.segments, *req.next_context]
            translator.prepare_domain_glossary(s.text for s in timeline)
            resources["translator"] = translator
            if task_manager.is_cancelled(task_id):
                raise LLMRequestCancelled("Local review cancelled")
            source = [SubtitleProcessData(s.id, s.text, s.translated) for s in req.segments]
            translator._all_source_by_index = {s.id: s.text for s in timeline}
            translator._all_speaker_by_index = {s.id: s.speaker for s in timeline}
            translator._gap_after_index = {
                a.id: _timestamp_to_ms(b.start, strict=True) - _timestamp_to_ms(a.end, strict=True)
                for a, b in zip(timeline, timeline[1:])
            }
            task_manager.update_progress(task_id, 15, "正在联合修复所选片段")
            _, repaired, error = translator._repair_chinese_fluency_window_with_retries(source, source)
            if repaired is None:
                raise ValueError(f"局部修复未通过校验，原译文已保留：{str(error)[:400]}")
            task_manager.update_progress(task_id, 85, "正在验证结构与忠实度")
            translator._validate_chinese_fluency_repair(source, source, repaired)
            if task_manager.is_cancelled(task_id):
                raise LLMRequestCancelled("Local review cancelled")
            targets = {s.index: s.translated_text for s in repaired}
            if set(targets) != {s.id for s in req.segments} or len(repaired) != len(req.segments):
                raise ValueError("修复结果改变了字幕编号，原译文已保留")
            if get_config_value("replace_chinese_punctuation", True):
                targets = {key: finalize_chinese_translation_punctuation(value) for key, value in targets.items()}
            return {"repaired_segments": [
                {**s.model_dump(), "translated": targets[s.id]} for s in req.segments
            ]}
        finally:
            if translator is not None:
                translator.stop()
            close_client(client)

    try:
        result = await run_blocking(repair, on_cancel=cancel)
        if not task_manager.is_cancelled(task_id):
            task_manager.complete_task(task_id, result)
    except asyncio.CancelledError:
        cancel()
        raise
    except (LLMRequestCancelled, InterruptedError):
        if not task_manager.is_cancelled(task_id):
            task_manager.fail_task(task_id, "局部复核已停止，原译文已保留")
    except Exception as exc:
        task_manager.fail_task(task_id, str(exc))
