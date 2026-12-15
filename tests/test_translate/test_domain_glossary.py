import json
from types import SimpleNamespace

import pytest

from subforge.core.asr.asr_data import ASRData, ASRDataSeg
from subforge.core.entities import SubtitleProcessData
from subforge.core.translate.factory import TranslatorFactory
from subforge.core.translate.glossaries import select_glossary
from subforge.core.translate.types import TargetLanguage, TranslatorType


def test_domain_selection_and_window_scope():
    photo = select_glossary(["Fujifilm street photography."], "简体中文")
    car = select_glossary(["The gearbox and steering wheel."], "简体中文")
    assert photo.name == "photography" and car.name == "automotive"
    window = ["Compare the tripod mount, lens mount and engine mount."]
    assert "脚架座" in photo.guidance(window) and "镜头卡口" in photo.guidance(window)
    assert "发动机支座" not in photo.guidance(window) and "降噪" not in photo.guidance(window)
    assert "发动机支座" in car.guidance(window) and "脚架座" not in car.guidance(window)
    assert not photo.guidance(["Please mount it. We have two stops left."])


def test_match_across_cues_and_disambiguate_units():
    book = select_glossary([], "简体中文", "photography")
    text = book.guidance(["Image quality priority gives you one and a half stops",
                          "better noise reduction while retaining sharpness."])
    for expected in ("画质优先", "一档半", "降噪", "锐度"):
        assert expected in text
    assert "一档半" not in book.guidance(["Test the exposure.", "One and a half stops from home."])
    assert "in-body image stabilization (IBIS)" in book.guidance(["IBIS"])
    assert book.guidance(["high-ISO noise", "reduction"]).count("→") == 1
    assert not book.guidance(["AF-Something and autofocusers."])


def test_ambiguous_auto_selection_and_language_opt_out():
    mixed = ["The steering wheel and an electronic viewfinder."]
    assert select_glossary(mixed, "简体中文") is None
    assert select_glossary(mixed, "简体中文", "automotive").name == "automotive"
    assert select_glossary(mixed, "简体中文", "off") is None
    assert select_glossary(mixed, "粤语", "photography") is None
    assert select_glossary(["Wait two stops then mount it."], "简体中文") is None


def test_llm_entry_point_and_review_receive_the_same_matching_terms(monkeypatch):
    prompts = []
    source = "I like this Fujifilm film simulation."
    target = "我喜欢富士的这款胶片模拟"
    item = SubtitleProcessData(1, source, target)

    def reply(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        prompts.append(prompt)
        if "subtitle-window fidelity validator" in prompt:
            data = {"valid": True, "issues": []}
        elif "subtitle fidelity auditor" in prompt:
            data = {"alignment": {"1": True}, "misaligned_keys": []}
        elif "syntax break" in prompt or "from scratch" in prompt:
            data = {"translations": {"1": target}}
        else:
            data = {"1": target}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)))])

    monkeypatch.setattr("subforge.core.translate.llm_translator.call_llm", reply)
    translator = TranslatorFactory.create_translator(
        TranslatorType.OPENAI, target_language=TargetLanguage.SIMPLIFIED_CHINESE,
        model="offline", thread_num=1, use_cache=False,
    )
    key_without_glossary = translator._get_cache_key([item])
    result = translator.translate_subtitle(ASRData([ASRDataSeg(source, 0, 2100)]))
    assert result.segments[0].translated_text == target
    assert prompts and "film simulation → 胶片模拟" in prompts[0]

    # Independent local review runs on a fresh translator and an editor snapshot.
    translator = TranslatorFactory.create_translator(
        TranslatorType.OPENAI, model="offline", use_cache=False, glossary_domain="photography",
    )
    try:
        translator.prepare_domain_glossary([source])
        assert translator._get_cache_key([item]) != key_without_glossary
        prompts.clear()
        translator._rewrite_chinese_fluency_window([item], [item])
        translator._rewrite_chinese_fluency_window_fresh([item])
        translator._validate_chinese_window_fidelity([item], [item])
        translator._request_alignment_flags({"1": {"source": source, "translation": target}})
        assert len(prompts) == 4
        assert all("film simulation → 胶片模拟" in prompt for prompt in prompts)
    finally:
        translator.stop()


@pytest.mark.parametrize("domain", ["photography", "automotive"])
def test_published_spellings_all_resolve_to_their_entry(domain):
    book = select_glossary([], "简体中文", domain)
    for term in book.entries:
        for spelling in (term.source, *term.aliases):
            local = f"{spelling} {term.nearby[0]}" if term.nearby else spelling
            assert term.target in book.guidance([local]), spelling


def test_metadata_aliases_keep_distinct_quantities_and_bracketing_modes():
    book = select_glossary(["FocalLengthIn35mmFormat"], "简体中文")
    for source, target in [
        ("Aperture-priority AE", "光圈优先"), ("Shutter speed priority AE", "快门优先"),
        ("FocalLengthIn35mmFormat", "35 毫米等效焦距"), ("FocalLength", "焦距"),
        ("ExposureTime", "曝光时间"), ("ExposureCompensation", "曝光补偿"),
        ("HighISONoiseReduction", "高 ISO 降噪"), ("AE BKT", "自动曝光包围"),
    ]:
        assert target in book.guidance([source])
    assert not book.guidance(["ShutterSpeedValue, Auto bracket, and ISO BKT"])


def test_xt6_menu_in_speech_and_postprocessing_scope():
    book = select_glossary(["area optimal dynamic range"], "简体中文")
    assert "区域优化动态范围" in book.guidance(["Area Optimal", "Dynamic Range"])
    assert "夜景" not in book.guidance(["Area Optimal Dynamic Range"])
    assert "区域优化动态范围（夜景）" in book.guidance(["AREA OPTIMAL D RANGE (Night)"])
    assert "三脚架环" in book.guidance(["No tripod mount on the lens itself."])
    assert "三脚架环" not in book.guidance(["Use the tripod socket on the body."])
    post = select_glossary(["In darktable, use highlight reconstruction and adjust local contrast."], "简体中文")
    assert post is book
    assert "高光重建" in post.guidance(["highlight reconstruction"])
    assert "局部对比度" in post.guidance(["local contrast"])
    assert not book.guidance(["the highlights of the trip, the saturated market and a soft voice"])
    assert not book.guidance(["Forte SP, X106 and X-106"])

def test_confirmed_fujifilm_model_uses_document_context_for_distant_cues():
    sources = {1: "A Fujifilm camera review.", 105: "I'm a user of the X106",
               132: "The X-106 looks cool, but this is a great tool."}
    t = TranslatorFactory.create_translator(TranslatorType.OPENAI, model="offline", use_cache=False)
    try:
        t._all_source_by_index = sources
        t.prepare_domain_glossary(sources.values())
        for index, alias in ((105, "X106"), (132, "X-106")):
            source = sources[index]
            normalized = t._source_for_translation(source)
            assert normalized == source.replace(alias, "X100VI")
            assert t._confirmed_context_canonical(source) == "X100VI"
            key = str(index)
            for spelling in ("X106", "X-106", "x100vi", "X100VII"):
                assert not t._validate_preserved_tokens({key: spelling}, {key: normalized}, str)[0]
            assert t._validate_preserved_tokens({key: "我用X100VI"}, {key: normalized}, str)[0]
        assert t._source_for_translation("X106 and X-106") == "X100VI and X100VI"
        assert t._source_for_translation("Sony X106, X-106B, X106-2") == "Sony X106, X-106B, X106-2"
        assert t._source_for_translation("X-T6 and X100V") == "X-T6 and X100V"
        assert sources[105].endswith("X106")
    finally:
        t.stop()


@pytest.mark.parametrize("domain,text", [
    ("auto", "A Nikon camera for street photography on Mount Fuji."),
    ("photography", "I tested a new camera."),
    ("automotive", "Fujifilm camera. The gearbox and steering wheel."),
    ("off", "A Fujifilm camera."),
    ("auto", "Replace the X106 relay."),
])
def test_model_alias_requires_fujifilm_camera_context(domain, text):
    book = select_glossary([text, "X-106"], "简体中文", domain)
    assert book is None or not book.model_correction("X-106")


def test_automotive_register_and_manufacturer_scope():
    gr = select_glossary(["A US GR Corolla."], "简体中文")
    toyota = select_glossary(["The Toyota's manual transmission."], "简体中文")
    other = select_glossary(["Another hot hatch."], "简体中文")
    assert "智能车道循迹系统" in toyota.guidance(["Lane Tracing Assist"])
    assert not toyota.guidance(["Premium Plus or GR4"])
    assert not other.guidance(["LTA, ASC, DAT or Premium Plus"])
    assert not gr.guidance(["normal service on a gravel track"])
    assert "动态雷达巡航控制系统" not in gr.guidance(["adaptive cruise"])
    for term in gr.entries:
        for spelling in (term.source, *term.aliases):
            sample = " ".join([spelling, *term.nearby[:1]])
            assert term.target in gr.guidance([sample]), sample
    for source, expected in [("short-shifting", "提前升挡"), ("throws on the shifter", "换挡杆行程"),
                             ("short shift kit", "短行程换挡套件")]:
        prompt = other.guidance([source])
        assert expected in prompt and prompt.count("→") == 1 and "试驾口语" in prompt


def test_gr_corolla_retranslation_preserves_all_confirmed_names():
    sources = {1: "A GR Corolla review.", 2: "The Grimina GR Corolla also uses GR4."}
    translator = TranslatorFactory.create_translator(TranslatorType.OPENAI, model="offline", use_cache=False)
    try:
        translator._all_source_by_index = sources
        translator.prepare_domain_glossary(sources.values())
        normalized = translator._source_for_translation(sources[2])
        assert normalized == "The GRMN Corolla also uses GR-FOUR."
        validate = translator._validate_preserved_tokens
        assert not validate({"2": "GRMN Corolla 也有 GR4"}, {"2": normalized}, str)[0]
        assert not validate({"2": "GR4 使用 GR-FOUR"}, {"2": normalized}, str)[0]
        assert validate({"2": "GRMN Corolla 也有 GR-FOUR"}, {"2": normalized}, str)[0]
        assert validate({"3": "侧裙上印着 GR-FOUR"}, {"3": "GR-FOUR molded onto our side skirt."}, str)[0]
        assert not validate({"3": "GR-FOUR 侧裙"}, {"3": "GR-FOUR on four side skirts."}, str)[0]
        assert translator._source_for_translation("GR40, GR4-X and AGR4") == "GR40, GR4-X and AGR4"
    finally:
        translator.stop()
