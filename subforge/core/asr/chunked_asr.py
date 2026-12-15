"""音频分块 ASR 装饰器

为任何 BaseASR 实现添加音频分块转录能力，适用于长音频处理。
使用装饰器模式实现关注点分离。
"""

import io
import math
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from typing import Callable, List, Optional, Tuple, Union

from pydub import AudioSegment

from ..utils.logger import setup_logger
from .asr_data import ASRData
from .base import BaseASR
from .chunk_merger import ChunkMerger

logger = setup_logger("chunked_asr")

# 常量定义
MS_PER_SECOND = 1000
DEFAULT_CHUNK_LENGTH_SEC = 60 * 10  # 10 minutes
DEFAULT_CHUNK_OVERLAP_SEC = 10  # 10秒重叠
DEFAULT_CHUNK_CONCURRENCY = 3  # 3个并发
DEFAULT_RETRY_MIN_CHUNK_LENGTH_SEC = 5 * 60
DEFAULT_RETRY_MAX_DEPTH = 2

_RETRYABLE_COVERAGE_ERRORS = (
    "left confirmed speech untranslated",
    "left vad-confirmed speech without aligned words",
)


class ChunkedASR:
    """音频分块 ASR 包装器

    为任何 BaseASR 子类添加音频分块能力。
    适用于长音频的分块转录，避免 API 超时或内存溢出。

    工作流程:
        1. 将长音频切割为多个重叠的块
        2. 为每个块创建独立的 ASR 实例并发转录
        3. 使用 ChunkMerger 合并结果，消除重叠区域的重复内容

    示例:
        >>> # 使用 ASR 类和参数创建分块转录器
        >>> chunked_asr = ChunkedASR(
        ...     asr_class=WhisperAPI,
        ...     audio_path="long_audio.mp3",
        ...     asr_kwargs={"need_word_time_stamp": True},
        ...     chunk_length=1200
        ... )
        >>> result = chunked_asr.run(callback)

    Args:
        asr_class: ASR 类（非实例），如 WhisperAPI, WhisperCppASR
        audio_path: 音频文件路径
        asr_kwargs: 传递给 ASR 构造函数的参数字典
        chunk_length: 每块长度（秒），默认 480 秒（8分钟）
        chunk_overlap: 块之间重叠时长（秒），默认 10 秒
        chunk_concurrency: 并发转录数量，默认 3
    """

    def __init__(
        self,
        asr_class: type[BaseASR],
        audio_path: Union[str, bytes],
        asr_kwargs: Optional[dict] = None,
        chunk_length: int = DEFAULT_CHUNK_LENGTH_SEC,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP_SEC,
        chunk_concurrency: int = DEFAULT_CHUNK_CONCURRENCY,
        retry_failed_chunks: bool = False,
        retry_min_chunk_length: int = DEFAULT_RETRY_MIN_CHUNK_LENGTH_SEC,
        retry_max_depth: int = DEFAULT_RETRY_MAX_DEPTH,
        _retry_depth: int = 0,
    ):
        if chunk_length <= 0:
            raise ValueError("chunk_length must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if chunk_overlap >= chunk_length:
            raise ValueError("chunk_overlap must be smaller than chunk_length")
        if chunk_concurrency <= 0:
            raise ValueError("chunk_concurrency must be positive")
        if retry_min_chunk_length <= 0:
            raise ValueError("retry_min_chunk_length must be positive")
        if retry_max_depth < 0:
            raise ValueError("retry_max_depth must be non-negative")

        self.asr_class = asr_class
        self.audio_path = audio_path
        self.asr_kwargs = asr_kwargs or {}
        self.chunk_length_ms = chunk_length * MS_PER_SECOND
        self.chunk_overlap_ms = chunk_overlap * MS_PER_SECOND
        self.chunk_concurrency = chunk_concurrency
        self.retry_failed_chunks = retry_failed_chunks
        self.retry_min_chunk_length_ms = retry_min_chunk_length * MS_PER_SECOND
        self.retry_max_depth = retry_max_depth
        self._retry_depth = _retry_depth

    def run(self, callback: Optional[Callable[[int, str], None]] = None) -> ASRData:
        """执行分块转录

        Args:
            callback: 进度回调函数(progress: int, message: str)

        Returns:
            ASRData: 合并后的转录结果
        """
        # 1. 分块音频
        chunks = self._split_audio()

        # 2. 如果只有一块，直接创建单个 ASR 实例转录
        if len(chunks) == 1:
            logger.debug("Audio shorter than chunk length, direct transcription")
            single_asr = self.asr_class(self.audio_path, **self.asr_kwargs)
            try:
                return single_asr.run(callback)
            except Exception as exc:
                if self._can_retry_chunk(exc, chunks[0][0]):
                    return self._retry_failed_chunk(chunks[0][0], callback, exc)
                raise

        logger.debug(f"Audio split into {len(chunks)}  chunks, starting parallel transcription")

        # 3. 并发转录All块
        chunk_results = self._transcribe_chunks(chunks, callback)

        # 4. 合并结果
        merged_result = self._merge_results(chunk_results, chunks)

        logger.debug(f"Chunk transcription complete, {len(merged_result.segments)}  segments")
        return merged_result

    def _split_audio(self) -> List[Tuple[bytes, int]]:
        """使用 pydub 将音频切割为重叠的块

        Returns:
            List[(chunk_bytes, offset_ms), ...]
            每个元素包含音频块的字节数据和时间偏移（毫秒）
        """
        try:
            if isinstance(self.audio_path, bytes):
                audio = AudioSegment.from_file(io.BytesIO(self.audio_path))
            else:
                from subforge.core.asr.audio_io import load_audio_file

                audio = load_audio_file(self.audio_path)
        except Exception:
            logger.warning("Failed to load audio by path, falling back to in-memory bytes")
            if isinstance(self.audio_path, bytes):
                audio = AudioSegment.from_file(io.BytesIO(self.audio_path))
            else:
                with open(self.audio_path, "rb") as audio_file:
                    audio = AudioSegment.from_file(io.BytesIO(audio_file.read()))
        total_duration_ms = len(audio)

        logger.debug(
            f"音频总时长: {total_duration_ms / 1000:.1f}s, "
            f"分块长度: {self.chunk_length_ms / 1000:.1f}s, "
            f"重叠: {self.chunk_overlap_ms / 1000:.1f}s"
        )

        chunks = []
        start_ms = 0

        while start_ms < total_duration_ms:
            end_ms = min(start_ms + self.chunk_length_ms, total_duration_ms)
            # Do not create a tiny tail chunk when the current chunk already
            # reaches into the configured overlap window at the media end.
            if total_duration_ms - end_ms <= self.chunk_overlap_ms:
                end_ms = total_duration_ms
            chunk = audio[start_ms:end_ms]

            buffer = io.BytesIO()
            chunk.export(buffer, format="mp3")
            chunk_bytes = buffer.getvalue()

            chunks.append((chunk_bytes, start_ms))
            logger.debug(
                f"切割 chunk {len(chunks)}: "
                f"{start_ms / 1000:.1f}s - {end_ms / 1000:.1f}s ({len(chunk_bytes)} bytes)"
            )

            # 下一个块的起始位置（有重叠）
            start_ms += self.chunk_length_ms - self.chunk_overlap_ms

            # 如果已到末尾，停止
            if end_ms >= total_duration_ms:
                break

        # logger.debug(f"音频切割完成，共 {len(chunks)} 个块")
        return chunks

    def _transcribe_chunks(
        self,
        chunks: List[Tuple[bytes, int]],
        callback: Optional[Callable[[int, str], None]],
    ) -> List[ASRData]:
        """并发转录多个音频块

        Args:
            chunks: 音频块列表 [(chunk_bytes, offset_ms), ...]
            callback: 进度回调

        Returns:
            List[ASRData]: 每个块的转录结果
        """
        results: List[Optional[ASRData]] = [None] * len(chunks)
        total_chunks = len(chunks)

        # 进度追踪: 记录每个 chunk 的进度，确保整体进度单调递增
        chunk_progress = [0] * total_chunks
        last_overall = 0
        progress_lock = threading.Lock()
        segment_callback = self.asr_kwargs.get("segment_callback")
        previews: dict[int, ASRData] = {}
        preview_lock = threading.Lock()

        def publish_chunk(idx: int, data: ASRData):
            if not callable(segment_callback):
                return
            # Keep snapshots in chunk-local time. Merge on copies so preview
            # offsets cannot leak back into the final transcription or retries.
            with preview_lock:
                previews[idx] = deepcopy(data)
                last_index = max(previews)
                snapshot = self._merge_results(
                    [previews.get(i, ASRData([])) for i in range(last_index + 1)],
                    chunks[:last_index + 1],
                )
                try:
                    segment_callback(deepcopy(snapshot))
                except Exception:
                    logger.warning("Unable to publish chunk preview", exc_info=True)

        def transcribe_single_chunk(
            idx: int, chunk_bytes: bytes, offset_ms: int
        ) -> Tuple[int, ASRData]:
            """转录单个音频块 - 为每个块创建独立的 ASR 实例"""
            nonlocal last_overall
            logger.debug(f"Transcribing chunk {idx + 1}/{total_chunks} (offset={offset_ms}ms)")

            def chunk_callback(progress: int, message: str):
                nonlocal last_overall
                if not callback:
                    return
                with progress_lock:
                    chunk_progress[idx] = progress
                    overall = sum(chunk_progress) // total_chunks
                    # 只允许进度单调递增
                    if overall > last_overall:
                        last_overall = overall
                        callback(overall, f"{idx + 1}/{total_chunks}: {message}")

            # 为当前 chunk 创建独立的 ASR 实例
            # 使用 chunk_bytes 作为音频输入
            asr_kwargs = dict(self.asr_kwargs)
            if asr_kwargs.get("review_audio_path"):
                asr_kwargs["review_offset_ms"] = asr_kwargs.get("review_offset_ms", 0) + offset_ms
            if callable(segment_callback):
                asr_kwargs["segment_callback"] = lambda data: publish_chunk(idx, data)
            chunk_asr = self.asr_class(chunk_bytes, **asr_kwargs)

            # 调用 ASR 的 run() 方法转录
            try:
                asr_data = chunk_asr.run(chunk_callback)
            except Exception as exc:
                if not self._can_retry_chunk(exc, chunk_bytes):
                    raise
                asr_data = self._retry_failed_chunk(
                    chunk_bytes, chunk_callback, exc, asr_kwargs=asr_kwargs
                )

            publish_chunk(idx, asr_data)

            logger.debug(
                f"Chunk {idx + 1}/{total_chunks} 转录完成，获得 {len(asr_data.segments)}  segments"
            )
            return idx, asr_data

        # A single-worker executor still queues every later chunk. If the first
        # chunk fails, executor shutdown waits for those queued jobs and makes a
        # long-video failure appear only after the remaining audio is processed.
        if self.chunk_concurrency == 1:
            for i, (chunk_bytes, offset) in enumerate(chunks):
                idx, asr_data = transcribe_single_chunk(i, chunk_bytes, offset)
                results[idx] = asr_data
            logger.debug(f"All {total_chunks} chunks transcription complete")
            return [r for r in results if r is not None]

        # 使用 ThreadPoolExecutor 并发转录
        with ThreadPoolExecutor(max_workers=self.chunk_concurrency) as executor:
            futures = {
                executor.submit(transcribe_single_chunk, i, chunk_bytes, offset): i
                for i, (chunk_bytes, offset) in enumerate(chunks)
            }

            for future in as_completed(futures):
                idx, asr_data = future.result()
                results[idx] = asr_data

        logger.debug(f"All {total_chunks}  chunks transcription complete")
        return [r for r in results if r is not None]  # 过滤 None

    def _can_retry_chunk(self, exc: Exception, chunk_bytes: bytes) -> bool:
        if not self.retry_failed_chunks or self._retry_depth >= self.retry_max_depth:
            return False
        message = str(exc).lower()
        if not any(marker in message for marker in _RETRYABLE_COVERAGE_ERRORS):
            return False
        try:
            duration_ms = len(AudioSegment.from_file(io.BytesIO(chunk_bytes)))
        except Exception:
            return False
        return duration_ms > self.retry_min_chunk_length_ms + self.chunk_overlap_ms

    def _retry_failed_chunk(
        self,
        chunk_bytes: bytes,
        callback: Optional[Callable[[int, str], None]],
        exc: Exception,
        *,
        asr_kwargs: Optional[dict] = None,
    ) -> ASRData:
        audio = AudioSegment.from_file(io.BytesIO(chunk_bytes))
        duration_ms = len(audio)
        retry_length_ms = max(
            self.retry_min_chunk_length_ms,
            math.ceil((duration_ms + self.chunk_overlap_ms) / 2),
        )
        if retry_length_ms >= duration_ms:
            raise exc

        logger.warning(
            "ASR coverage audit failed for a %.1fs chunk; retrying it as smaller %.1fs chunks "
            "(depth %d/%d): %s",
            duration_ms / MS_PER_SECOND,
            retry_length_ms / MS_PER_SECOND,
            self._retry_depth + 1,
            self.retry_max_depth,
            exc,
        )
        if callback:
            callback(0, "Retrying an incomplete audio section in smaller chunks...")

        retry = ChunkedASR(
            asr_class=self.asr_class,
            audio_path=chunk_bytes,
            asr_kwargs=self.asr_kwargs if asr_kwargs is None else asr_kwargs,
            chunk_length=max(1, math.ceil(retry_length_ms / MS_PER_SECOND)),
            chunk_overlap=max(0, self.chunk_overlap_ms // MS_PER_SECOND),
            chunk_concurrency=1,
            retry_failed_chunks=True,
            retry_min_chunk_length=max(
                1,
                self.retry_min_chunk_length_ms // MS_PER_SECOND,
            ),
            retry_max_depth=self.retry_max_depth,
            _retry_depth=self._retry_depth + 1,
        )
        return retry.run(callback)

    def _merge_results(
        self, chunk_results: List[ASRData], chunks: List[Tuple[bytes, int]]
    ) -> ASRData:
        """使用 ChunkMerger 合并转录结果

        Args:
            chunk_results: 每个块的 ASRData 结果
            chunks: 原始音频块信息（用于获取 offset）

        Returns:
            合并后的 ASRData
        """
        merger = ChunkMerger(min_match_count=2, fuzzy_threshold=0.7)

        # 提取每个 chunk 的时间偏移
        chunk_offsets = [offset for _, offset in chunks]

        # 合并
        merged = merger.merge_chunks(
            chunks=chunk_results,
            chunk_offsets=chunk_offsets,
            overlap_duration=self.chunk_overlap_ms,
        )
        return merged
