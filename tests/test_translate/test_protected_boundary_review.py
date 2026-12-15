from dataclasses import replace

import pytest

from subforge.core.entities import SubtitleProcessData
from subforge.core.translate.llm_translator import LLMTranslator
from subforge.core.translate.types import TargetLanguage


@pytest.fixture
def translator():
    return LLMTranslator(1, 10, TargetLanguage.SIMPLIFIED_CHINESE, "offline", "", False, None, use_cache=False)


@pytest.mark.parametrize("en,zh", [
    (("welcome back, where for the past", "few days we've been driving"), ("欢迎回来 过去", "几天我们开着车")),
    (("an extended", "period of time"), ("坐在这些座椅上", "很长时间后")),
    (("what I picked.", "Up on this week"), ("这正是我选它的原因", "这周注意到的是")),
    (("anything you leave", "it in"), ("放手时的", "任何位置")),
    (("you're not really touching anything in here,", "apart from this knob that you would think"), ("基本摸不到什么", "除了旋钮 你会想")),
    (("because I wanted", "him to talk"), ("因为我想", "让他聊聊")),
])
def test_joint_review_is_mandatory_even_without_reflection(translator, en, zh):
    items = [SubtitleProcessData(index=i, original_text=e, translated_text=z)
             for i, (e, z) in enumerate(zip(en, zh), 1)]
    by_id = {v.index: v for v in items}
    translator._all_source_by_index = dict(enumerate(en, 1))
    assert translator._mandatory_chinese_fluency_candidates(items, by_id) == [1]
    translator._all_speaker_by_index = {1: "A", 2: "B"}
    translator._gap_after_index = {1: 2000}
    assert not translator._mandatory_chinese_fluency_candidates(items, by_id)


def test_pause_and_direction_are_not_temporal_breaks(translator):
    assert not translator._chinese_boundary_signal("我们能挤过去", "几天后再说")
    a = SubtitleProcessData(index=1, original_text="So I should...", translated_text="那我应该……")
    b = SubtitleProcessData(index=2, original_text="I like the switch.", translated_text="这开关好用")
    translator._gap_after_index = {1: 13861}
    for select in (translator._mandatory_chinese_fluency_candidates, translator._chinese_fluency_candidates):
        assert not select([a,b], {1:a,2:b})


def test_neighbor_regression_aborts_commit(translator, monkeypatch):
    items = [SubtitleProcessData(index=i, original_text=e, translated_text=z)
             for i, (e,z) in enumerate([("Hello,", "你好"), ("for the past", "过去几天"),
                                         ("few days I drove.", "几天来我都在开车")], 1)]
    translator._all_source_by_index = {v.index:v.original_text for v in items}
    current = {v.index:v for v in items}
    monkeypatch.setattr(translator, "_request_chinese_fluency_flags", lambda *a: [1])
    monkeypatch.setattr(translator, "_chinese_fluency_windows", lambda *a, **k: [items[:2]])
    monkeypatch.setattr(translator, "_repair_chinese_fluency_group",
                        lambda *a: {1:items[0], 2:replace(items[1],translated_text="过去")})
    translator._repair_chinese_boundary_fluency(items,current)
    assert current[2].translated_text == "过去几天"
    assert 1 in translator._structure_failures


def test_engine_plural_and_indirect_question_ownership(translator):
    check = translator._validate_cross_key_boundaries
    zh = {"1":"宝马不再提供V12", "2":"劳斯莱斯仍有V12"}
    assert check(zh, {"1":"BMW dropped the V12.", "2":"Rolls-Royce offers V12s."},str)[0]
    assert not check(zh, {"1":"BMW dropped the V12.", "2":"Rolls-Royce offers V8s."},str)[0]
    assert "x100" not in translator._context_ownership_tokens("X100S")
    en = {"1":"I didn't know if it was rear-wheel drive,", "2":"if it was all-wheel drive."}
    zh = {"1":"我不知道它是后驱", "2":"还是四驱"}
    assert check(zh,en,str)[0]
    assert not check(zh,{**en,"1":"We drove it."},str)[0]
    translator._all_source_by_index = {1:"Listen to these.", 2:"Now open the hood."}
    assert translator._validate_contextual_demonstration_medium(
        {"3":"看看发动机"}, {"3":"Let's go under the hood and show you what that is all about."}, str
    )[0]


def test_negated_relative_scope_stays_negative_and_keeps_exception(translator):
    items = [
        SubtitleProcessData(index=1, original_text="It's distinct, you're not really touching anything in here,",
                            translated_text="两者差别很大，你在这里基本摸不到什么"),
        SubtitleProcessData(index=2, original_text="apart from that knob that you would think,",
                            translated_text="除了那个旋钮，你会想，"),
        SubtitleProcessData(index=3, original_text="it's the same car.", translated_text="这其实是同一辆车"),
    ]
    result = translator._reorder_negated_exception(items, items)
    assert "摸得到" in result[0].translated_text
    assert "除了那个旋钮，几乎没有什么会让你觉得" == result[1].translated_text
    assert result[2] == items[2]
    translator._gap_after_index = {1: 1900}
    assert translator._reorder_negated_exception(items, items) is None


def test_fidelity_auditor_sees_negated_clause_as_one_statement(translator, monkeypatch):
    import json
    source = [SubtitleProcessData(index=i, original_text=en, translated_text=zh)
              for i, (en, zh) in enumerate([
                  ("You are not really touching anything here,", "摸起来很不一样"),
                  ("apart from the knob that you would think,", "除了旋钮 几乎没什么会让你觉得"),
                  ("I am in the same car.", "自己还在原来那辆车里"),
              ], 1)]
    calls = []
    monkeypatch.setattr(translator, "_request_chinese_window_fidelity", calls.append)
    translator._validate_chinese_window_fidelity(source, source)
    sent = json.loads(calls[0][-1]["content"])
    assert sent["whole_source"] == " ".join(item.original_text for item in source)
    assert sent["whole_translation"] == " ".join(item.translated_text for item in source)
    assert list(sent["timed_cues"]) == ["1","2","3"]
    translator._all_source_by_index = {item.index:item.original_text for item in source}
    assert translator._target_boundary_signal(1, "车里几乎碰不到任何相同的东西，", "除了旋钮，你会觉得")
