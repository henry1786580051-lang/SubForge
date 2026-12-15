"""subtitle command — optimize and/or translate subtitle files."""

from argparse import Namespace
from pathlib import Path

from subforge.cli import exit_codes as EXIT
from subforge.cli import output
from subforge.cli.config import get

# BCP 47 → TargetLanguage.value (Chinese label) mapping for internal use
_LANG_MAP = {
    "zh-Hans": "简体中文", "zh-Hant": "繁体中文",
    "en": "英语", "en-US": "英语(美国)", "en-GB": "英语(英国)",
    "ja": "日本語", "ko": "韩语", "yue": "粤语",
    "th": "泰语", "vi": "越南语", "id": "印尼语", "ms": "马来语", "tl": "菲律宾语",
    "fr": "法语", "de": "德语", "es": "西班牙语", "es-419": "西班牙语(拉丁美洲)",
    "ru": "俄语", "pt": "葡萄牙语", "pt-BR": "葡萄牙语(巴西)", "pt-PT": "葡萄牙语(葡萄牙)",
    "it": "意大利语", "nl": "荷兰语", "pl": "波兰语", "tr": "土耳其语",
    "el": "希腊语", "cs": "捷克语", "sv": "瑞典语", "da": "丹麦语",
    "fi": "芬兰语", "nb": "挪威语", "hu": "匈牙利语", "ro": "罗马尼亚语",
    "bg": "保加利亚语", "uk": "乌克兰语", "ar": "阿拉伯语",
    "he": "希伯来语", "fa": "波斯语",
}


def _resolve_target_language(code: str):
    """Resolve a BCP 47 code to a TargetLanguage enum value (case-insensitive)."""
    from subforge.core.translate.types import TargetLanguage

    # Case-insensitive lookup in _LANG_MAP
    code_lower = code.lower()
    label = next((v for k, v in _LANG_MAP.items() if k.lower() == code_lower), None)
    if label:
        for lang in TargetLanguage:
            if lang.value == label:
                return lang

    # Fallback: try direct match against enum values
    for lang in TargetLanguage:
        if lang.value == code or lang.name.lower() == code.lower():
            return lang

    output.error(f"Unknown target language: {code}")
    output.hint(f"Supported codes: {', '.join(_LANG_MAP.keys())}")
    return None


def _validate_source(input_path: Path) -> int | None:
    if not input_path.exists():
        output.error(f"Input file not found: {input_path}")
        return EXIT.FILE_NOT_FOUND

    from subforge.cli.validators import validate_subtitle_input
    return validate_subtitle_input(input_path)


def _output_path(args: Namespace, input_path: Path, out_fmt: str, suffix: str) -> str:
    # Build output path
    if args.output:
        out = Path(args.output)
        if out.is_dir() or str(args.output).endswith("/"):
            out.mkdir(parents=True, exist_ok=True)
            output_path = str(out / f"{input_path.stem}{suffix}.{out_fmt}")
        else:
            # If -o has no extension, auto-append from --format
            if not out.suffix:
                output_path = f"{args.output}.{out_fmt}"
            else:
                output_path = args.output
                ext = out.suffix.lstrip(".")
                if ext != out_fmt and out_fmt != "srt":
                    output.warn(f"--format {out_fmt} ignored; output format determined by -o extension (.{ext})")
    else:
        output_path = str(input_path.with_stem(input_path.stem + suffix).with_suffix(f".{out_fmt}"))

    return str(output_path)


def run(args: Namespace, config: dict) -> int:
    input_path = Path(args.input)
    err = _validate_source(input_path)
    if err is not None:
        return err

    from subforge.settings import app_settings_from_cli

    runtime_settings = app_settings_from_cli(config)
    need_optimize = runtime_settings.need_optimize
    need_translate = runtime_settings.need_translate
    need_split = get(config, "subtitle.split", True)

    # If user explicitly specified translator or target language, enable translation
    explicitly_wants_translate = getattr(args, "translator", None) or getattr(args, "target_language", None)
    explicitly_no_translate = getattr(args, "no_translate", False)
    if explicitly_wants_translate and explicitly_no_translate:
        output.warn("--no-translate conflicts with --translator/--target-language; translation will be skipped")
    elif explicitly_wants_translate:
        need_translate = True
    translator_service = runtime_settings.translator
    if need_translate and translator_service == "bing" and not runtime_settings.azure_translator_key:
        output.error("Microsoft Azure Translator API key is missing")
        output.hint(
            "Set translate.azure_key in config.toml or AZURE_TRANSLATOR_KEY in the environment"
        )
        return EXIT.USAGE_ERROR

    # Validate AFTER resolving the actual need_translate / need_optimize state
    needs_llm = need_optimize or (need_translate and translator_service == "llm")
    if needs_llm:
        from subforge.cli.validators import validate_llm
        if not validate_llm(config):
            return EXIT.USAGE_ERROR
    target_lang_code = runtime_settings.target_language
    need_reflect = runtime_settings.need_reflect
    if need_reflect and translator_service in ("bing", "google"):
        output.warn("--reflect only works with LLM translator, ignored for " + translator_service)
        need_reflect = False

    # Warn on conflicting/ignored options
    if not need_translate and getattr(args, "layout", None):
        output.warn("--layout has no effect without translation (no bilingual output)")
    prompt_arg = getattr(args, "prompt", None)
    prompt_file_arg = getattr(args, "prompt_file", None)
    if (prompt_arg or prompt_file_arg) and not needs_llm:
        output.warn("--prompt/--prompt-file only works with LLM optimizer/translator")

    thread_num = runtime_settings.thread_num
    batch_size = runtime_settings.batch_size
    max_cjk = runtime_settings.max_word_count_cjk
    max_english = runtime_settings.max_word_count_english

    # Validate numeric ranges
    if thread_num < 1:
        output.error("--thread-num must be at least 1")
        return EXIT.USAGE_ERROR
    if batch_size < 1:
        output.error("--batch-size must be at least 1")
        return EXIT.USAGE_ERROR
    if max_cjk < 1 or max_english < 1:
        output.error("--max-cjk and --max-english must be at least 1")
        return EXIT.USAGE_ERROR
    out_fmt = get(config, "output.format", "srt")
    layout_str = get(config, "subtitle.layout", "target-above")
    verbose = getattr(args, "verbose", False)
    quiet = getattr(args, "quiet", False)

    suffix = f"_{target_lang_code}" if need_translate else "_optimized"
    output_path = _output_path(args, input_path, out_fmt, suffix)

    # Validate output format
    from subforge.cli.validators import validate_output_format
    err = validate_output_format(Path(output_path))
    if err is not None:
        return err

    # Setup LLM environment
    llm_api_key = get(config, "llm.api_key", "")
    llm_api_base = get(config, "llm.api_base", "")
    llm_model = get(config, "llm.model", "")
    llm_client = None
    if needs_llm:
        from subforge.settings import (
            LlmRuntimeConfig,
            detect_llm_provider,
            validate_llm_runtime_config,
        )

        try:
            validate_llm_runtime_config(
                LlmRuntimeConfig(
                    provider=detect_llm_provider(llm_api_base),
                    base_url=llm_api_base,
                    api_key=llm_api_key,
                    model=llm_model,
                )
            )
        except ValueError as exc:
            output.error(str(exc))
            return EXIT.USAGE_ERROR
        from subforge.core.llm import create_client
        from subforge.core.llm.client import set_client_log_context

        llm_client = create_client(base_url=llm_api_base, api_key=llm_api_key)
        set_client_log_context(llm_client, file_name=input_path.name)

    # Load custom prompt (only if LLM features are needed)
    custom_prompt = getattr(args, "prompt", None) or ""
    prompt_file = getattr(args, "prompt_file", None)
    if prompt_file and needs_llm:
        p = Path(prompt_file)
        if not p.exists():
            output.error(f"Prompt file not found: {prompt_file}")
            return EXIT.FILE_NOT_FOUND
        custom_prompt = p.read_text(encoding="utf-8")


    if verbose:
        output.info(f"Optimize: {need_optimize}, Translate: {need_translate}")
        if need_translate:
            output.info(f"Translator: {translator_service}, Target: {target_lang_code}")
        if needs_llm and llm_model:
            output.info(f"LLM: {llm_model} @ {llm_api_base}")

    # Load subtitle data
    from subforge.core.asr.asr_data import ASRData
    asr_data = ASRData.from_subtitle_file(str(input_path))

    if len(asr_data.segments) == 0 and not quiet:
        output.warn(f"Input file contains 0 subtitle segments: {input_path}")

    progress = None if quiet else output.ProgressLine("Processing subtitles").start()
    _done_count = 0
    _total_count = max(len(asr_data.segments), 1)

    def callback(result):
        nonlocal _done_count
        if progress:
            _done_count += len(result) if hasattr(result, '__len__') else 1
            pct = min(int(_done_count / _total_count * 100), 95)
            progress.update(pct)

    try:
        # 1. Split (if word-level timestamps available)
        if need_split and asr_data.is_word_timestamp():
            if progress:
                progress.update(5, "Splitting subtitles...")
            from subforge.core.split.split import SubtitleSplitter
            splitter = SubtitleSplitter(
                thread_num=thread_num,
                model=llm_model,
                target_language=target_lang_code if need_translate else "",
                max_word_count_cjk=max_cjk,
                max_word_count_english=max_english,
                llm_client=llm_client,
            )
            asr_data = splitter.split_subtitle(asr_data)

        # 2. Optimize
        if need_optimize:
            if progress:
                progress.update(20, "Optimizing subtitles...")
            from subforge.core.optimize.optimize import SubtitleOptimizer
            optimizer = SubtitleOptimizer(
                thread_num=thread_num,
                batch_num=batch_size,
                model=llm_model,
                custom_prompt=custom_prompt,
                update_callback=callback,
                use_cache=False,
                llm_client=llm_client,
            )
            asr_data = optimizer.optimize_subtitle(asr_data)
            asr_data.remove_punctuation()

        # 3. Translate
        if need_translate:
            from subforge.core.split.presentation import prepare_opening_presentations

            asr_data = prepare_opening_presentations(asr_data, soft_max_words=max_english)
            if progress:
                progress.update(60, f"Translating to {target_lang_code}...")

            target_language = _resolve_target_language(target_lang_code)
            if not target_language:
                if progress:
                    progress.finish()  # Clean spinner without duplicate error
                return EXIT.USAGE_ERROR

            from subforge.core.subtitle.validation import (
                lock_source_segments,
                validate_bilingual_result,
            )
            from subforge.core.translate.context import (
                TranslationContext,
                build_translation_context,
            )
            from subforge.core.translate.factory import TranslatorFactory
            from subforge.core.translate.types import TargetLanguage, TranslatorType

            type_map = {"llm": TranslatorType.OPENAI, "bing": TranslatorType.BING, "google": TranslatorType.GOOGLE}
            translator_type = type_map.get(translator_service, TranslatorType.OPENAI)
            translation_context = TranslationContext(custom_prompt=custom_prompt)
            if translator_type == TranslatorType.OPENAI:
                if progress:
                    progress.update(63, "Generating translation context...")
                translation_context = build_translation_context(
                    asr_data,
                    model=llm_model,
                    target_language=target_language,
                    custom_prompt=custom_prompt,
                    use_cache=False,
                    llm_client=llm_client,
                )
                if progress:
                    progress.update(65, f"Translating to {target_lang_code}...")

            source_lock = lock_source_segments(asr_data)
            translator = TranslatorFactory.create_translator(
                translator_type=translator_type,
                thread_num=thread_num,
                batch_num=batch_size,
                target_language=target_language,
                model=llm_model,
                custom_prompt=custom_prompt,
                is_reflect=need_reflect,
                update_callback=callback,
                use_cache=False,
                translation_context=translation_context,
                llm_client=llm_client,
                azure_translator_key=runtime_settings.azure_translator_key,
                azure_translator_region=runtime_settings.azure_translator_region,
                azure_translator_endpoint=runtime_settings.azure_translator_endpoint,
            )
            asr_data = translator.translate_subtitle(asr_data)
            validate_bilingual_result(asr_data, source_lock)
            if runtime_settings.replace_chinese_punctuation and target_language in {
                TargetLanguage.SIMPLIFIED_CHINESE, TargetLanguage.TRADITIONAL_CHINESE, TargetLanguage.CANTONESE,
            }:
                asr_data.replace_chinese_translation_punctuation()
            validate_bilingual_result(asr_data)
            review = getattr(translator, "structure_review", {})
            if isinstance(review, dict) and review.get("unresolved_boundaries"):
                indices = ", ".join(map(str, review["unresolved_boundaries"]))
                output.warn(f"Review subtitle boundaries after cues {indices}")

        asr_data.extend_sentence_tails_conservatively()

        # 4. Save
        from subforge.cli.validators import resolve_layout
        layout = resolve_layout(layout_str)
        if Path(output_path).suffix == ".srt" and (not args.output or Path(args.output).is_dir()):
            output_path = str(asr_data.save_new_srt(Path(output_path), layout=layout, speaker_style="none"))
        else:
            asr_data.save(save_path=output_path, layout=layout, speaker_style="none")

        if progress:
            n = len(asr_data.segments)
            progress.finish(f"Done -> {output_path} ({n} segment{'' if n == 1 else 's'})")
        if quiet:
            print(output_path)
        return EXIT.SUCCESS

    except Exception as e:
        if progress:
            progress.fail(output.clean_error(str(e)))
        else:
            output.error(output.clean_error(str(e)))
        if verbose:
            import traceback
            traceback.print_exc()
        return EXIT.RUNTIME_ERROR
