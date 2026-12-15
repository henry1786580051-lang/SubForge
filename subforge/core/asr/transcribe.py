import logging
from pathlib import Path

from subforge.core.asr.asr_data import ASRData
from subforge.core.asr.chunked_asr import ChunkedASR
from subforge.core.asr.faster_whisper import FasterWhisperASR
from subforge.core.asr.transcribe2 import Transcribe2ASR, local_reviewer
from subforge.core.asr.whisper_api import WhisperAPI
from subforge.core.asr.whisper_cpp import WhisperCppASR
from subforge.core.asr.whisperx_asr import WhisperXASR, _compound_timing_candidates
from subforge.core.entities import TranscribeConfig, TranscribeModelEnum

logger = logging.getLogger(__name__)


def _noop_callback(x, y):
    pass


def _audio_duration_ms(audio_path: str) -> int | None:
    """Read source duration without decoding the complete waveform."""
    try:
        import soundfile as sf

        info = sf.info(audio_path)
        if info.frames > 0 and info.samplerate > 0:
            return round(info.frames * 1000 / info.samplerate)
    except Exception as exc:
        logger.debug("Unable to read source audio duration: %s", exc)
    return None


def transcribe(
    audio_path: str, config: TranscribeConfig, callback=None, on_segment=None
) -> ASRData:
    """Transcribe audio file using specified configuration.

    Args:
        audio_path: Path to audio file
        config: Transcription configuration
        callback: Progress callback function(progress: int, message: str)
        on_segment: Optional callback(ASRData) for partial results during VAD-segmented transcription

    Returns:
        ASRData: Transcription result data
    """
    if callback is None:
        callback = _noop_callback

    if config.transcribe_model is None:
        raise ValueError("Transcription model not set")

    diarization_mode = getattr(config, "speaker_diarization", "off")
    diarization_turns = None
    num_speakers = None
    if diarization_mode != "off":
        from subforge.core.asr.speaker_diarization import (
            diarize_audio,
            require_local_diarization_model,
        )

        try:
            require_local_diarization_model(
                getattr(config, "diarization_model", ""),
                getattr(config, "diarization_model_dir", "") or None,
            )
            callback(2, "Analyzing speakers from the original audio...")
            if diarization_mode == "fixed":
                num_speakers = max(2, min(10, int(getattr(config, "speaker_count", 2))))
            else:
                num_speakers = None

            if diarization_mode == "two":
                min_speakers, max_speakers = 2, 4
            elif num_speakers is None:
                # A two-speaker floor forces a solo narrator into artificial clusters.
                min_speakers, max_speakers = 1, 10
            else:
                min_speakers = max_speakers = None

            def _diarization_progress(_progress: int, message: str) -> None:
                callback(4, message)

            diarization_turns = diarize_audio(
                audio_path,
                model=getattr(config, "diarization_model", ""),
                token=getattr(config, "diarization_token", ""),
                model_dir=getattr(config, "diarization_model_dir", "") or None,
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                callback=_diarization_progress,
            )
            detected_speakers = len({turn.speaker_id for turn in diarization_turns})
            callback(5, f"Detected {detected_speakers} speakers...")
        except Exception as exc:
            if diarization_mode != "auto":
                raise
            logger.warning(
                "Automatic speaker analysis is unavailable; continuing without labels: %s",
                exc,
                exc_info=True,
            )
            callback(5, "Speaker analysis unavailable; continuing without speaker labels...")
            diarization_mode = "off"
            diarization_turns = None

    # Enhance single-language, single-speaker audio when the optional denoise
    # stack is installed. Preserve the original signal for speaker diarization
    # and WhisperX language-switch detection: production A/B tests showed that
    # denoising can suppress quieter speakers and short foreign-language turns.
    enhanced_path = None
    audio_for_asr = audio_path
    preserve_multiple_speakers = diarization_mode != "off"
    preserve_language_switches = config.transcribe_model == TranscribeModelEnum.WHISPERX and (
        str(config.transcribe_language or "").strip().lower() in {"", "auto"}
        or bool(getattr(config, "detect_additional_languages", False))
    )
    native_transcribe2 = config.transcribe_model == TranscribeModelEnum.TRANSCRIBE2
    dialogue = bool(diarization_turns) and native_transcribe2 and (
        diarization_mode == "two" or num_speakers == 2
    ) and (config.transcribe_language or "auto").lower() in {"en", "auto"}
    stereo = None
    dialogue_engine: Transcribe2ASR | None = None
    source_media = getattr(config, "source_media_path", "") or audio_path
    preserve_original_signal = native_transcribe2 or preserve_multiple_speakers or preserve_language_switches
    if native_transcribe2:
        callback(6, "Transcribe 2 使用原声，保留低声对白和叠说…")
        audio_for_asr = audio_path
    elif preserve_multiple_speakers:
        logger.info("Multi-speaker mode retains original audio and skips enhancement")
        callback(22, "Using original audio to preserve all speakers...")
    elif preserve_language_switches:
        logger.info(
            "WhisperX language-switch detection retains original audio and skips enhancement"
        )
        callback(8, "Using original audio to preserve language switches...")
    elif config.enable_audio_enhancement:
        try:
            from subforge.core.asr.audio_enhancer import enhance_audio, is_available

            if is_available():
                callback(6, "Enhancing audio with DeepFilterNet3...")
                logger.info("Enhancing audio with DeepFilterNet3...")

                def _enhancement_progress(progress: int, message: str) -> None:
                    callback(6 + int(max(0, min(100, progress)) * 0.18), message)

                enhanced_path = enhance_audio(
                    audio_path,
                    cancel_event=getattr(config, "cancel_event", None),
                    progress_callback=_enhancement_progress,
                )
                audio_for_asr = enhanced_path
                logger.info("Using enhanced audio: %s", enhanced_path)
            else:
                logger.info("DeepFilterNet3 not available, using original audio")
        except Exception as e:
            logger.warning("Audio enhancement failed, using original: %s", e, exc_info=True)
            callback(24, "Audio enhancement unavailable; continuing with original audio...")
            audio_for_asr = audio_path
    else:
        logger.info("Audio enhancement disabled, using original audio")
        audio_for_asr = audio_path

    try:
        # Try Silero VAD preprocessing to skip silence
        asr_data = None
        try:
            from subforge.core.asr.silero_vad import detect_speech_segments
            from subforge.core.asr.silero_vad import is_available as vad_available

            if _should_use_outer_vad(config) and vad_available():
                speech_segments = detect_speech_segments(audio_for_asr)
                if speech_segments and len(speech_segments) > 1:
                    asr_data = _transcribe_segments(
                        audio_for_asr, speech_segments, config, callback, on_segment=on_segment
                    )
        except Exception as e:
            logger.warning(
                f"Silero VAD preprocessing failed, using full transcription: {e}", exc_info=True
            )

        # Fallback: transcribe full audio
        if asr_data is None:
            callback(25 if preserve_multiple_speakers else 10, "Preparing transcription...")
            asr = _create_asr_instance(
                audio_for_asr, config, on_segment=on_segment,
                review_audio_path=audio_path if audio_for_asr != audio_path else None,
            )
            if dialogue and isinstance(asr, Transcribe2ASR):
                from subforge.core.asr.dialogue_audio import calibrate

                stereo = calibrate(source_media, audio_path, diarization_turns)
                if stereo:
                    dialogue_engine = asr
                    asr.dialogue_request = {
                        "source": source_media,
                        "regions": diarization_turns.overlap_regions,
                    }
            callback(30, "Sending audio to ASR engine...")

            def _asr_progress(progress: int, message: str) -> None:
                bounded = max(0, min(100, int(progress)))
                callback(30 + int(bounded * 0.6), message)

            asr_data = asr.run(callback=_asr_progress)
            callback(90, "Processing results...")

        source_duration_ms = _audio_duration_ms(audio_path)
        if source_duration_ms is not None:
            before_clip = len(asr_data.segments)
            asr_data.clip_to_media_duration(source_duration_ms)
            removed = before_clip - len(asr_data.segments)
            if removed:
                logger.warning(
                    "Removed %d ASR segments outside the media or with non-positive duration",
                    removed,
                )

        # Remove obviously inflated alignment spans before VAD refinement.  A
        # later cap would undo a valid acoustic extension on a short final word.
        asr_data.cap_abnormal_word_durations()

        if config.transcribe_model == TranscribeModelEnum.WHISPERX and _compound_timing_candidates(
            asr_data
        ):
            callback(91, "Checking compact number timing against original audio...")
            try:
                # The normal factory returns a ChunkedASR wrapper. This check
                # only aligns local contexts; it must not launch another decode.
                timing_asr = WhisperXASR(
                    audio_path, **_build_whisperx_kwargs(config, use_cache=False)
                )
                timing_asr.realign_compound_word_gaps(asr_data, audio_path)
            except Exception:
                if (
                    getattr(config, "cancel_event", None) is not None
                    and config.cancel_event.is_set()
                ):
                    raise
                logger.warning("Original-audio compound timing check unavailable", exc_info=True)

        analysis_context = None
        word_speech_segments: list[tuple[int, int]] | None = None
        high_confidence_speech: list[tuple[int, int]] = []
        corroborating_speech: list[tuple[int, int]] | None = None
        if asr_data.is_word_timestamp():
            try:
                from subforge.core.asr.audio_analysis import AudioAnalysisContext
                from subforge.core.asr.speech_vad import detect_speech_segments
                from subforge.core.asr.speech_vad import is_available as vad_available

                if vad_available():
                    analysis_path = audio_path if preserve_original_signal else audio_for_asr
                    try:
                        analysis_context = AudioAnalysisContext(analysis_path)
                    except FileNotFoundError:
                        analysis_context = None
                    speech_segments = detect_speech_segments(
                        analysis_path,
                        analysis_context=analysis_context,
                        threshold=0.5,
                        min_speech_ms=160,
                        min_silence_ms=180,
                        speech_pad_ms=0,
                    )
                    word_speech_segments = speech_segments
                    asr_data.refine_word_edges_with_speech_segments(speech_segments)

                    # The regular pass intentionally repairs only nearby edges.
                    # A second, stricter pass handles the rarer WhisperX fallback
                    # where a final word can end several seconds before the
                    # acoustic utterance.  Requiring higher-confidence speech and
                    # a following pause keeps continuous narration untouched.
                    if analysis_context is not None:
                        high_confidence_speech = detect_speech_segments(
                            analysis_path,
                            analysis_context=analysis_context,
                            threshold=0.75,
                            min_speech_ms=120,
                            min_silence_ms=200,
                            speech_pad_ms=0,
                        )
                        asr_data.refine_word_edges_with_speech_segments(
                            high_confidence_speech,
                            max_adjustment_ms=3200,
                        )

                        # TEN-VAD is fast and accurate on dialogue, but some
                        # music transients can look briefly speech-like. A
                        # sensitive Silero pass supplies independent evidence
                        # used only for isolated word groups below.
                        from subforge.core.asr import silero_vad, ten_vad

                        if ten_vad.is_available() and silero_vad.is_available():
                            corroborating_speech = silero_vad.run_vad_inference(
                                analysis_context.samples(),
                                sample_rate=16000,
                                threshold=0.35,
                                min_speech_ms=100,
                                min_silence_ms=180,
                                speech_pad_ms=0,
                                audio_len_ms=len(analysis_context.audio_segment()),
                            )
            except Exception as e:
                logger.debug("Word-edge VAD refinement skipped: %s", e, exc_info=True)

        # Fix boundary overlaps before text/energy post-processing sees the data.
        asr_data.fix_boundary_overlaps()

        # Filter hallucinated segments using audio energy analysis
        filter_audio_path = audio_path if preserve_original_signal else audio_for_asr
        asr_data.filter_hallucinations(
            audio_path=filter_audio_path,
            analysis_context=analysis_context,
            speech_segments=word_speech_segments,
            strict_speech_segments=(
                high_confidence_speech if word_speech_segments is not None else None
            ),
            corroborating_speech_segments=corroborating_speech,
            media_duration_ms=source_duration_ms,
            defer_short_groups=native_transcribe2 or config.transcribe_model == TranscribeModelEnum.WHISPERX,
        )

        # Remove duplicate text emitted around VAD/chunk boundaries before the
        # final timing pass, so exports do not keep short repeated fragments.
        asr_data.deduplicate_alignment_echoes()
        asr_data.deduplicate_adjacent_text()

        # whisper.cpp sometimes cuts a spoken sentence into adjacent subtitle
        # fragments. Merge conservative mid-phrase splits before timing export,
        # but never collapse word-level timelines used by smart splitting.
        if not asr_data.is_word_timestamp():
            asr_data.merge_sentence_fragments()

        # Follow the data the engine actually returned. Some backends may
        # conservatively fall back to sentence timestamps even when word
        # timestamps were requested.
        if not asr_data.is_word_timestamp():
            asr_data.optimize_timing()

        # Keep the final exported timeline monotonic even if a post-processor
        # changed segment boundaries.
        asr_data.fix_boundary_overlaps()
        asr_data.timing_speech_segments = high_confidence_speech
        asr_data.media_duration_ms = source_duration_ms

        if native_transcribe2 or config.transcribe_model == TranscribeModelEnum.WHISPERX:
            from subforge.core.asr.final_coverage import repair_final_coverage
            from subforge.core.asr.non_speech_review import review_non_speech
            from subforge.core.asr.repetition_review import review_repetitions

            asr_data = review_repetitions(
                asr_data,
                audio_path,
                config,
                callback,
                _create_single_asr,
                analysis_context=analysis_context,
            )

            asr_data = review_non_speech(
                asr_data,
                audio_path,
                config,
                callback,
                _create_single_asr,
                analysis_context=analysis_context,
            )

            if diarization_turns and analysis_context is not None:
                from subforge.core.asr.speaker_diarization import review_isolated_speaker_timing

                review_isolated_speaker_timing(
                    asr_data, diarization_turns, analysis_context, config, _create_single_asr,
                    lambda *_: callback(94, "Verifying isolated speaker timing..."),
                )
            callback(94, "Checking final subtitles against original speech...")
            asr_data = repair_final_coverage(
                asr_data,
                audio_path,
                config,
                callback,
                _create_single_asr,
                analysis_context=analysis_context,
            )

        if diarization_turns:
            from subforge.core.asr.speaker_diarization import (
                acoustically_verify_speakers,
                assign_speakers,
            )

            callback(96, "Assigning speaker turns...")
            assign_speakers(asr_data, diarization_turns)
            callback(98, "Verifying uncertain speaker changes...")
            acoustically_verify_speakers(
                asr_data,
                audio_path,
                diarization_turns,
                model=getattr(config, "diarization_model", ""),
                token=getattr(config, "diarization_token", ""),
                model_dir=getattr(config, "diarization_model_dir", "") or None,
                review_dialogue=dialogue,
                dialogue_stereo=(source_media, stereo) if stereo else None,
            )
            if stereo and dialogue_engine is not None:
                from subforge.core.asr.dialogue_overlap import apply_overlaps
                from subforge.core.asr.incidental_voice import verify_incidental

                verify_incidental(asr_data, source_media, audio_path, stereo, diarization_turns)
                apply_overlaps(
                    asr_data, dialogue_engine.dialogue_candidates, stereo, diarization_turns
                )

        return asr_data
    finally:
        if enhanced_path:
            try:
                Path(enhanced_path).unlink(missing_ok=True)
            except Exception:
                pass


def _should_use_outer_vad(config: TranscribeConfig) -> bool:
    """Return whether SubForge should split audio before invoking ASR.

    whisper.cpp already has its own VAD and can process long audio with Metal
    after loading the model once. Running SubForge's outer VAD around
    whisper.cpp is expensive because it starts a new whisper-cli process for
    every speech segment, repeatedly loading large models and creating
    duplicate boundary text from overlap context.
    """
    return config.transcribe_model not in {
        TranscribeModelEnum.WHISPER_CPP,
        TranscribeModelEnum.TRANSCRIBE2,
        TranscribeModelEnum.WHISPERX,
    }


def _transcribe_segments(
    audio_path: str,
    speech_segments: list,
    config: TranscribeConfig,
    callback=None,
    on_segment=None,
    overlap_ms: int = 1500,
) -> ASRData:
    """Transcribe only speech segments detected by VAD.

    Each segment is extended by `overlap_ms` on both sides before sending to
    Whisper, giving the model full context at segment boundaries. After
    transcription, results are clipped back to the original VAD boundaries so
    the overlap audio does not appear in the final output.

    Args:
        on_segment: Optional callback(ASRData) called after each segment is transcribed,
                    used for saving partial results during processing.
        overlap_ms: Milliseconds of context overlap on each side (default 1500).
    """
    import tempfile

    from subforge.core.asr.audio_io import export_audio_file, load_audio_file

    if callback is None:
        callback = _noop_callback

    audio = load_audio_file(audio_path)
    audio_len_ms = len(audio)
    all_segments = []
    total = len(speech_segments)

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, (start_ms, end_ms) in enumerate(speech_segments):
            # Extend segment boundaries for Whisper context
            ext_start = max(0, start_ms - overlap_ms)
            ext_end = min(audio_len_ms, end_ms + overlap_ms)

            chunk_audio = audio[ext_start:ext_end]
            chunk_path = str(Path(tmp_dir) / f"vad_{idx:04d}.wav")
            export_audio_file(chunk_audio, chunk_path, format="wav")

            logger.info(
                f"Transcribing segment {idx + 1}/{total}: "
                f"{start_ms / 1000:.1f}s - {end_ms / 1000:.1f}s "
                f"(context: {ext_start / 1000:.1f}s - {ext_end / 1000:.1f}s)"
            )

            asr = _create_single_asr(chunk_path, config)
            chunk_result = asr.run()

            # Shift timestamps back to original timeline
            for seg in chunk_result.segments:
                seg.start_time += ext_start
                seg.end_time += ext_start
                for word in seg.words:
                    word.start_time += ext_start
                    word.end_time += ext_start
                # For models without timestamps (e.g. mimo-omni), use VAD boundaries
                if seg.end_time <= seg.start_time:
                    seg.end_time = end_ms
                # Clip to original VAD boundary — discard overlap context
                seg.start_time = max(seg.start_time, start_ms)
                seg.end_time = min(seg.end_time, end_ms)
                if seg.timestamp_granularity == "word" and seg.words:
                    seg.words[0].start_time = seg.start_time
                    seg.words[-1].end_time = seg.end_time
            all_segments.extend(chunk_result.segments)

            progress = int((idx + 1) / total * 100)
            callback(progress, f"Transcribing segment {idx + 1}/{total}")

            # Notify with partial results
            if on_segment:
                on_segment(ASRData(list(all_segments)))

    callback(100, "All segments transcribed")
    return ASRData(all_segments)


# --- ASR factory: shared kwargs builders ---


def _build_whisper_cpp_kwargs(
    config: TranscribeConfig,
    use_vad: bool = True,
    use_cache: bool = False,
    segment_callback=None,
) -> dict:
    # whisper.cpp VAD trims audio before decoding and then maps the compacted
    # audio back to the original timeline. In quiet intros this can either drop
    # speech or shift the first sentence several seconds late. Decode the full
    # audio and let JSON token timestamps plus post-processing preserve gaps.
    effective_use_vad = False
    return {
        "use_cache": use_cache,
        "need_word_time_stamp": config.need_word_time_stamp,
        "language": config.transcribe_language,
        "whisper_cpp_path": config.whisper_cpp_path or None,
        "whisper_model": config.whisper_model.value if config.whisper_model else None,
        "model_dir": config.faster_whisper_model_dir or "",
        "n_threads": getattr(config, "whisper_n_threads", 4),
        "use_vad": effective_use_vad,
        "segment_callback": segment_callback,
    }


def _build_whisper_api_kwargs(config: TranscribeConfig, use_cache: bool = True) -> dict:
    return {
        "use_cache": use_cache,
        "need_word_time_stamp": config.need_word_time_stamp,
        "language": config.transcribe_language,
        "whisper_model": config.whisper_api_model or "whisper-1",
        "api_key": config.whisper_api_key or "",
        "base_url": config.whisper_api_base or "",
        "prompt": config.whisper_api_prompt or "",
    }


def _build_faster_whisper_kwargs(config: TranscribeConfig, use_cache: bool = True) -> dict:
    return {
        "use_cache": use_cache,
        "need_word_time_stamp": config.need_word_time_stamp,
        "faster_whisper_program": config.faster_whisper_program or "",
        "language": config.transcribe_language,
        "whisper_model": (
            config.faster_whisper_model.value if config.faster_whisper_model else "base"
        ),
        "model_dir": config.faster_whisper_model_dir or "",
        "device": config.faster_whisper_device,
        "vad_filter": config.faster_whisper_vad_filter,
        "vad_threshold": config.faster_whisper_vad_threshold,
        "vad_method": (
            config.faster_whisper_vad_method.value if config.faster_whisper_vad_method else ""
        ),
        "ff_mdx_kim2": config.faster_whisper_ff_mdx_kim2,
        "one_word": config.faster_whisper_one_word,
        "prompt": config.faster_whisper_prompt,
        "compute_type": getattr(config, "faster_whisper_compute_type", "default"),
        "cancel_event": getattr(config, "cancel_event", None),
    }


def _build_whisperx_kwargs(
    config: TranscribeConfig,
    use_cache: bool = True,
    segment_callback=None,
) -> dict:
    model = config.whisperx_model or (
        config.faster_whisper_model.value if config.faster_whisper_model else ""
    )
    return {
        "use_cache": use_cache,
        "need_word_time_stamp": config.need_word_time_stamp,
        "language": config.transcribe_language,
        "whisper_model": model,
        "model_dir": config.faster_whisper_model_dir or "",
        "device": config.faster_whisper_device,
        "compute_type": getattr(config, "faster_whisper_compute_type", "default"),
        "align_model": getattr(config, "whisperx_align_model", ""),
        "batch_size": getattr(config, "whisperx_batch_size", 4),
        "segment_callback": segment_callback,
        "missing_alignment_model_callback": getattr(
            config, "missing_alignment_model_callback", None
        ),
        "detect_additional_languages": getattr(config, "detect_additional_languages", False),
        "cancel_event": getattr(config, "cancel_event", None),
    }


# --- ASR instance creation ---


def _create_single_asr(audio_path: str, config: TranscribeConfig):
    """Create a single ASR instance (no chunking) for a short audio segment."""
    model_type = config.transcribe_model

    if model_type == TranscribeModelEnum.TRANSCRIBE2:
        # Short second opinions use an already installed large-v3. With no
        # local reviewer, re-decode just this window, never recurse or download.
        reviewer = local_reviewer(
            Path(config.faster_whisper_model_dir or ""), config.whisperx_model or ""
        )
        if not reviewer:
            return Transcribe2ASR(audio_path, config, review=False)
        kwargs = _build_whisperx_kwargs(config, use_cache=False)
        kwargs.update(whisper_model=reviewer, align_model="", detect_additional_languages=False)
        return WhisperXASR(audio_path, **kwargs)
    if model_type == TranscribeModelEnum.WHISPER_CPP:
        return WhisperCppASR(
            audio_path, **_build_whisper_cpp_kwargs(config, use_vad=False, use_cache=False)
        )
    elif model_type == TranscribeModelEnum.WHISPERX:
        return WhisperXASR(audio_path, **_build_whisperx_kwargs(config, use_cache=False))
    elif model_type == TranscribeModelEnum.WHISPER_API:
        return WhisperAPI(audio_path, **_build_whisper_api_kwargs(config, use_cache=False))
    elif model_type == TranscribeModelEnum.FASTER_WHISPER:
        kwargs = _build_faster_whisper_kwargs(config, use_cache=False)
        kwargs["vad_filter"] = False  # VAD already done
        return FasterWhisperASR(audio_path, **kwargs)
    else:
        raise ValueError(f"Invalid transcription model: {model_type}")


def _create_asr_instance(
    audio_path: str, config: TranscribeConfig, on_segment=None, *, review_audio_path=None
) -> ChunkedASR | Transcribe2ASR:
    """Create appropriate ASR instance based on configuration."""
    model_type = config.transcribe_model

    if model_type == TranscribeModelEnum.TRANSCRIBE2:
        # Cohere splits at quiet boundaries internally and aligns across them.
        return Transcribe2ASR(audio_path, config, on_segment)
    if model_type == TranscribeModelEnum.WHISPER_CPP:
        return ChunkedASR(
            asr_class=WhisperCppASR,
            audio_path=audio_path,
            asr_kwargs=_build_whisper_cpp_kwargs(
                config,
                use_cache=False,
                segment_callback=on_segment,
            ),
            chunk_concurrency=1,
            chunk_length=60 * 60,
        )

    elif model_type == TranscribeModelEnum.WHISPERX:
        return ChunkedASR(
            asr_class=WhisperXASR,
            audio_path=audio_path,
            asr_kwargs={
                **_build_whisperx_kwargs(config, use_cache=False, segment_callback=on_segment),
                # Long clips are split into MP3 chunks even without enhancement.
                # Quantity verification must listen to the original PCM timeline.
                "review_audio_path": review_audio_path or audio_path,
            },
            chunk_concurrency=1,
            chunk_length=30 * 60,
            chunk_overlap=15,
            retry_failed_chunks=True,
            retry_min_chunk_length=2 * 60,
            retry_max_depth=4,
        )

    elif model_type == TranscribeModelEnum.WHISPER_API:
        return ChunkedASR(
            asr_class=WhisperAPI,
            audio_path=audio_path,
            asr_kwargs=_build_whisper_api_kwargs(config),
        )

    elif model_type == TranscribeModelEnum.FASTER_WHISPER:
        return ChunkedASR(
            asr_class=FasterWhisperASR,
            audio_path=audio_path,
            asr_kwargs=_build_faster_whisper_kwargs(config),
            chunk_concurrency=1,
            chunk_length=60 * 20,
        )

    else:
        raise ValueError(f"Invalid transcription model: {model_type}")
