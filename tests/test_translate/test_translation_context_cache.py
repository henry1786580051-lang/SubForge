"""Context-sensitive translation caching through the production request builders."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from diskcache import Cache

from subforge.core.asr.asr_data import ASRData, ASRDataSeg
from subforge.core.entities import SubtitleProcessData
from subforge.core.translate import context, llm_translator, web_research
from subforge.core.translate.types import TargetLanguage
from subforge.core.utils import cache as cache_utils

ZH = TargetLanguage.SIMPLIFIED_CHINESE


@pytest.mark.parametrize("changed_index", [1, 3])
def test_one_changed_neighbor_misses_and_same_context_hits_disk_cache(tmp_path, monkeypatch, changed_index):
    cache_utils.enable_cache()
    seen = []
    progress = []

    def reply(*, messages, **kwargs):
        payload = json.loads(messages[-1]["content"])
        neighbors = payload["previous_context"] + payload["next_context"]
        seen.append([item["source"] for item in neighbors])
        rendered = "很轻。" if "weight" in seen[-1] else "很亮。"
        message = SimpleNamespace(content=json.dumps({"2": rendered}))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(llm_translator, "call_llm", reply)
    with Cache(tmp_path) as cache:
        for hint, expected in [("weight", "很轻。"), ("brightness", "很亮。"), ("weight", "很轻。")]:
            translator = llm_translator.LLMTranslator(
                1, 1, ZH, "offline", "", False, progress.extend, use_cache=True
            )
            try:
                translator._cache = cache
                translator._all_source_by_index = {1: "before", 2: "It was light.", 3: "after"}
                translator._all_source_by_index[changed_index] = hint
                row = SubtitleProcessData(2, "It was light.", translated_text="先前的译文")
                assert translator._safe_translate_chunk([row])[0].translated_text == expected
                assert translator._safe_translate_chunk([replace(row, translated_text="")])[0].translated_text == expected
            finally:
                translator.stop()
    assert len(seen) == 2
    assert [item.translated_text for item in progress] == ["很轻。", "很轻。", "很亮。", "很亮。", "很轻。", "很轻。"]


def test_document_context_reuses_only_successful_extraction_and_research(tmp_path, monkeypatch):
    cache_utils.enable_cache()
    client = SimpleNamespace(base_url="https://api.deepseek.com", api_key="test")
    source = ASRData([ASRDataSeg("It was light.", 0, 500)])
    status = iter(["unavailable", "verified", "verified", "verified"])
    calls = []

    def extract(data, *args):
        calls.append(data.segments[0].text)
        return context.TranslationContext(summary="a test summary")

    def research(ctx, **kwargs):
        return replace(ctx, research_notes="verified notes", research_report={"status": next(status), "requests": 2})

    monkeypatch.setattr(context, "_build_translation_context", extract)
    monkeypatch.setattr(web_research, "research_translation_terms", research)
    with Cache(tmp_path) as cache:
        monkeypatch.setattr(context, "get_translate_cache", lambda: cache)

        def build(**kwargs):
            return context.build_translation_context(
                source, "test", ZH, llm_client=client, reuse_document_context=True, **kwargs
            )

        assert build().research_report["status"] == "unavailable"
        good = build()
        hit = build()
        assert hit.fingerprint() == good.fingerprint()
        assert hit.research_report["context_cache_hit"] and hit.research_report["requests"] == 0
        build(use_cache=False)
        source.segments[0].text = "How heavy was it?"
        assert build().research_report["status"] == "verified"
        assert calls == ["It was light."] * 3 + ["How heavy was it?"]


def test_dialogue_uses_both_sides_of_batch_and_keeps_true_negation(tmp_path):
    translator = llm_translator.LLMTranslator(1, 1, ZH, "offline", "", False, None, use_cache=False)
    try:
        translator._all_source_by_index = {
            35: "It has several burst rates.", 36: "120, 60, 30, 20.",
            37: "It's not like the Panasonic.", 38: "No. The beginning as well.",
            39: "At the beginning, wasn't it?", 40: "They've changed it since.",
            41: "Yeah, they changed it.",
        }
        translator._all_speaker_by_index = {37: "A", 38: "B"}
        src = translator._all_source_by_index[38]
        row = SubtitleProcessData(38, src)
        cache_key = translator._get_cache_key([row])
        payload = translator._current_subtitles_payload({"38": src})["38"]
        evidence = payload["read_only_dialogue_context"]
        assert evidence["nearby_cues"]["37"]["speaker"] == "A"
        assert evidence["nearby_cues"]["40"]["source"] == "They've changed it since."
        assert evidence["qualifies_negative_comparison"]
        for target in ("不，最早那会儿。", "对，开头也是。", "对。一开始也是。"):
            ok, _ = translator._validate_llm_response({"38": target}, {"38": src}, require_reflect=False)
            assert not ok
        assert not translator._dialogue_translation_error("38", src, "对，说的是最早那会儿。")
        translator._gap_after_index = {39: 6000}
        assert not translator._dialogue_reading("38", src)["earlier_state"]
        assert cache_key != translator._get_cache_key([row])
        translator._gap_after_index.clear()
        translator._all_source_by_index = {37: "Did you change the film?", 38: "No.", 39: "At the beginning.", 40: "They've changed the ending."}
        for i, zh in ((38, "没有。"), (39, "在开头。")):
            assert not translator._dialogue_translation_error(str(i), translator._all_source_by_index[i], zh)
    finally:
        translator.stop()
