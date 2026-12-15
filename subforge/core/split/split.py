import difflib
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, List, Optional, Union

from subforge.core.asr.asr_data import ASRData, ASRDataSeg
from subforge.core.llm.client import LLMRequestCancelled
from subforge.core.split.boundary import finalize_japanese_boundaries, normalize_boundaries
from subforge.core.split.length_policy import (
    DEFAULT_CJK_HARD_LIMIT,
    DEFAULT_ENGLISH_SOFT_LIMIT,
    resolve_length_policy,
)
from subforge.core.split.split_by_llm import split_by_llm
from subforge.core.split.vehicle_names import introduction_seam
from subforge.core.utils.logger import setup_logger
from subforge.core.utils.text_utils import (
    count_words,
    is_mainly_cjk,
    is_pure_punctuation,
    is_space_separated_language,
)

logger = setup_logger("subtitle_splitter")

# ==================== 配置常量 ====================

# 字数限制
MAX_WORD_COUNT_CJK = DEFAULT_CJK_HARD_LIMIT  # CJK文本单行硬上限
MAX_WORD_COUNT_ENGLISH = DEFAULT_ENGLISH_SOFT_LIMIT  # 英文文本目标单词数

# Segments阈值
SEGMENT_WORD_THRESHOLD = 250  # 长文本Segments阈值(字数)

# 时间间隔
MAX_GAP = 1500  # 允许的最大时间间隔(毫秒)
MERGE_SHORT_GAP = 200  # 短Segments合并时间阈值(毫秒)
MERGE_VERY_SHORT_GAP = 500  # 极短Segments合并时间阈值(毫秒)

# 短Segments合并阈值
MERGE_MIN_WORDS = 5  # 短Segments最小字数阈值
MERGE_VERY_SHORT_WORDS = 3  # 极短Segments字数阈值

# 分割相关
SPLIT_SEARCH_RANGE = 30  # 分割点前后搜索范围
TIME_GAP_WINDOW_SIZE = 5  # 时间间隔窗口大小
TIME_GAP_MULTIPLIER = 3  # 大间隔判断倍数
MIN_GROUP_SIZE = 5  # 最小分组大小

# 规则分割
RULE_SPLIT_GAP = 500  # 规则分割时间间隔阈值(毫秒)
RULE_MIN_SEGMENT_SIZE = 4  # 规则分割最小Segments大小

# 常见词分割
PREFIX_WORD_RATIO = 0.6  # 前缀词分割比例
SUFFIX_WORD_RATIO = 0.4  # 后缀词分割比例

# 匹配相关
MATCH_SIMILARITY_THRESHOLD = 0.5  # 文本匹配相似度阈值
MATCH_MAX_SHIFT = 30  # 匹配滑动窗口最大偏移
MATCH_MAX_UNMATCHED = 5  # 允许的最大未匹配句子数
MATCH_LARGE_SHIFT = 100  # 未匹配时的大偏移量


_NO_SPACE_BEFORE = set(",.;:!?)]}，。！？；：、）】》")
_NO_SPACE_AFTER = set("([{（【《")
_DANGLING_TAIL_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "but",
    "by",
    "for",
    "from",
    "in",
    "into",
    "of",
    "on",
    "or",
    "over",
    "that",
    "the",
    "these",
    "this",
    "those",
    "to",
    "under",
    "with",
}


def _join_texts(texts: List[str]) -> str:
    """Join token/word texts without losing spaces after punctuation."""
    result = ""
    for raw_text in texts:
        text = raw_text.strip()
        if not text:
            continue

        if not result:
            result = text
            continue

        if (
            text[0] in _NO_SPACE_BEFORE
            or result[-1] in _NO_SPACE_AFTER
            or is_mainly_cjk(result[-1])
            or is_mainly_cjk(text[0])
        ):
            result += text
        else:
            result += f" {text}"

    result = re.sub(r"\s+([,.;:!?，。！？；：、])", r"\1", result)
    result = re.sub(r"([;!?]|(?<!\d)[,:]|[,:](?!\d))(?=\S)", r"\1 ", result)
    return result.strip()


def _join_segment_text(segments: List[ASRDataSeg]) -> str:
    return _join_texts([seg.text for seg in segments])


def _dominant_speaker(segments: List[ASRDataSeg]) -> str:
    """Choose the best-supported known speaker for a merged word group."""
    scores: dict[str, tuple[int, int]] = {}
    for segment in segments:
        if not segment.speaker_id:
            continue
        duration, count = scores.get(segment.speaker_id, (0, 0))
        scores[segment.speaker_id] = (
            duration + max(1, segment.end_time - segment.start_time),
            count + 1,
        )
    if not scores:
        return ""
    return max(scores, key=lambda speaker: scores[speaker])


def _material_language_run(
    segments: List[ASRDataSeg],
    start: int,
    step: int,
) -> bool:
    language = segments[start].language_code
    if not language or language == "mixed":
        return False
    count = 0
    earliest = segments[start].start_time
    latest = segments[start].end_time
    index = start
    while 0 <= index < len(segments) and segments[index].language_code == language:
        count += 1
        earliest = min(earliest, segments[index].start_time)
        latest = max(latest, segments[index].end_time)
        index += step
    return count >= 3 or latest - earliest >= 800


def _is_material_language_switch(segments: List[ASRDataSeg], index: int) -> bool:
    if index <= 0 or index >= len(segments):
        return False
    left = segments[index - 1].language_code
    right = segments[index].language_code
    if not left or not right or left == right or "mixed" in {left, right}:
        return False
    return _material_language_run(segments, index - 1, -1) and _material_language_run(
        segments, index, 1
    )


def _is_dangling_tail(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) == 1 and stripped.isupper():
        return False
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    return bool(words and words[-1] in _DANGLING_TAIL_WORDS)


def preprocess_segments(segments: List[ASRDataSeg], need_lower: bool = True) -> List[ASRDataSeg]:
    """预处理ASRSegments

    1. 移除纯标点符号的Segments
    2. 为需要空格分隔的语言添加空格（英语、俄语、阿拉伯语等，不包括CJK）

    Args:
        segments: ASR数据Segments列表
        need_lower: 是否转小写（仅对拉丁和西里尔字母有效）

    Returns:
        处理后的Segments列表
    """
    new_segments = []
    for seg in segments:
        if not is_pure_punctuation(seg.text):
            text = seg.text.strip()
            # 检查是否为需要空格分隔的语言（不包括CJK）
            if is_space_separated_language(text):
                if need_lower:
                    text = text.lower()
                seg.text = text + " "
            new_segments.append(seg)
    return new_segments


class SubtitleSplitter:
    """字幕智能分割器

    使用LLM进行语义Segments,支持缓存、并发处理和规则降级。
    """

    def __init__(
        self,
        thread_num,
        model,
        max_word_count_cjk: int = MAX_WORD_COUNT_CJK,
        max_word_count_english: int = MAX_WORD_COUNT_ENGLISH,
        update_callback: Optional[Callable[[List[ASRDataSeg]], None]] = None,
        llm_client: Any = None,
        target_language: str = "",
        cache_namespace: str = "",
    ):
        """初始化分割器

        Args:
            thread_num: 并发线程数
            model: LLM模型名称
            max_word_count_cjk: CJK硬上限字数
            max_word_count_english: 英文目标单词数（软限制）
        """
        self.thread_num = thread_num
        self.model = model
        length_policy = resolve_length_policy(
            max_word_count_cjk=max_word_count_cjk,
            max_word_count_english=max_word_count_english,
        )
        self.max_word_count_cjk = length_policy.cjk_hard_limit
        self.max_word_count_english = length_policy.english_soft_limit
        self.hard_max_word_count_english = length_policy.english_hard_limit
        self.update_callback = update_callback
        self.llm_client = llm_client
        self.target_language = str(target_language or "").strip()
        self.cache_namespace = str(cache_namespace or "").strip()
        self.is_running = True
        self.fallback_count = 0
        self._fallback_lock = threading.Lock()
        self._executor_lock = threading.Lock()
        self._init_thread_pool()

    def _init_thread_pool(self):
        """初始化线程池"""
        self.executor = ThreadPoolExecutor(max_workers=self.thread_num)

    def split_subtitle(self, subtitle_data: Union[str, ASRData]) -> ASRData:
        """分割字幕(主入口)

        处理流程:
        1. Reading并预处理字幕
        2. 按字数Segments
        3. 并发调用LLM处理
        4. 合并结果并优化

        Args:
            subtitle_data: 字幕文件路径或ASRData对象

        Returns:
            分割后的ASRData对象

        Raises:
            RuntimeError: Raised on split failure
        """
        try:
            # 1. Reading字幕
            if isinstance(subtitle_data, str):
                asr_data = ASRData.from_subtitle_file(subtitle_data)
            else:
                asr_data = subtitle_data

            # Music cues are timeline boundaries, not tokens for the LLM.
            # Processing each adjacent dialogue run also prevents merges across music.
            markers = [i for i, cue in enumerate(asr_data.segments)
                       if re.fullmatch(r"[\s♪♫♬♩🎵🎶]+", cue.text)]
            if not markers:
                return self._split_dialogue(asr_data)
            result: list[ASRDataSeg] = []
            start = 0
            for boundary in [*markers, len(asr_data.segments)]:
                if start < boundary:
                    part = ASRData(asr_data.segments[start:boundary], granularity=asr_data.granularity)
                    result.extend(self._split_dialogue(part).segments)
                if boundary < len(asr_data.segments):
                    result.append(asr_data.segments[boundary])
                start = boundary + 1
            return ASRData(result)

        except Exception as e:
            logger.error(f"Split failed:{str(e)}")
            raise RuntimeError(f"Split failed:{str(e)}")
        finally:
            self.stop()

    def _split_dialogue(self, asr_data: ASRData) -> ASRData:
        if asr_data.is_word_timestamp() and any(
            segment.speaker_id for segment in asr_data.segments
        ):
            from subforge.core.asr.speaker_diarization import (
                smooth_speaker_assignments,
            )

            smooth_speaker_assignments(asr_data)

        # Imported word timelines can contain suffix echoes introduced by
        # forced alignment.  Remove only timing-supported atomic echoes
        # before the splitter turns them into sentence cues.
        asr_data.deduplicate_alignment_echoes()

        if not asr_data.is_word_timestamp() or any(len(s.words) > 1 for s in asr_data.segments):
            asr_data = asr_data.split_to_word_segments()

        # 2. 预处理
        asr_data.segments = preprocess_segments(asr_data.segments, need_lower=False)
        txt = _join_segment_text(asr_data.segments)

        # 3. 确定Segments数并分割
        total_word_count = count_words(txt)
        num_segments = self._determine_num_segments(total_word_count)
        logger.debug(
            f"Based on word count {total_word_count},determined segment count: {num_segments}"
        )

        asr_data_list = self._split_asr_data(asr_data, num_segments)

        # 4. 并发处理
        processed_segments = self._process_segments(asr_data_list)

        # 5. 合并并优化
        final_segments = self._merge_processed_segments(processed_segments)
        final_segments = normalize_boundaries(
            final_segments,
            soft_max_words=self.max_word_count_english,
            hard_max_words=self.hard_max_word_count_english,
            hard_max_cjk_chars=self.max_word_count_cjk,
        )
        self.merge_short_segment(final_segments)
        # Short-cue merging changes neighboring pairs and can expose a
        # dependency that did not exist during the first global pass.
        final_segments = normalize_boundaries(
            final_segments,
            soft_max_words=self.max_word_count_english,
            hard_max_words=self.hard_max_word_count_english,
            hard_max_cjk_chars=self.max_word_count_cjk,
        )
        # Boundary normalization may move a connector such as ``And,``
        # back into a standalone cue. Run the conservative short-cue merge
        # once more after the final boundary pass so translation never sees
        # a one-word connective that belongs to the following utterance.
        self.merge_short_segment(final_segments)
        # The last merge can expose a new boundary between the merged cue
        # and its next neighbor. Finish with an idempotent repair pass, but
        # do not merge again, so Japanese lexical units and English
        # dependencies are stable without creating a repair loop.
        final_segments = normalize_boundaries(
            final_segments,
            soft_max_words=self.max_word_count_english,
            hard_max_words=self.hard_max_word_count_english,
            hard_max_cjk_chars=self.max_word_count_cjk,
        )
        final_segments = finalize_japanese_boundaries(
            final_segments,
            hard_max_chars=self.max_word_count_cjk,
        )

        return ASRData(final_segments)

    def _determine_num_segments(
        self, word_count: int, threshold: int = SEGMENT_WORD_THRESHOLD
    ) -> int:
        """Based on word count确定Segments数

        Args:
            word_count: 总字数
            threshold: 每段目标字数

        Returns:
            Segments数(最小为1)
        """
        num_segments = word_count // threshold
        if word_count % threshold > 0:
            num_segments += 1
        return max(1, num_segments)

    def _split_asr_data(self, asr_data: ASRData, num_segments: int) -> List[ASRData]:
        """按时间间隔智能分割长文本

        策略:
        1. 计算平均分割点
        2. 在分割点附近寻找最大时间间隔
        3. 在间隔处切分以保证语义完整

        Args:
            asr_data: ASR数据对象
            num_segments: 目标Segments数

        Returns:
            分割后的ASRData列表
        """
        total_segs = len(asr_data.segments)
        total_word_count = count_words(asr_data.to_txt())
        words_per_segment = total_word_count // num_segments

        if num_segments <= 1 or total_segs <= num_segments:
            return [asr_data]

        # 计算初始分割点
        split_indices = [i * words_per_segment for i in range(1, num_segments)]

        # 调整分割点:在附近寻找最大时间间隔
        adjusted_split_indices = []
        for split_point in split_indices:
            start = max(0, split_point - SPLIT_SEARCH_RANGE)
            end = min(total_segs - 1, split_point + SPLIT_SEARCH_RANGE)

            # 寻找最大间隔点
            max_gap = -1
            best_index = split_point

            for j in range(start, end):
                gap = asr_data.segments[j + 1].start_time - asr_data.segments[j].end_time
                if gap > max_gap:
                    max_gap = gap
                    best_index = j

            adjusted_split_indices.append(best_index)

        # 去重并排序
        adjusted_split_indices = sorted(list(set(adjusted_split_indices)))

        # 执行分割
        segments = []
        prev_index = 0
        for index in adjusted_split_indices:
            part = ASRData(asr_data.segments[prev_index : index + 1])
            segments.append(part)
            prev_index = index + 1

        if prev_index < total_segs:
            part = ASRData(asr_data.segments[prev_index:])
            segments.append(part)

        return segments

    def _process_segments(self, asr_data_list: List[ASRData]) -> List[List[ASRDataSeg]]:
        """并发处理AllSegments"""
        future_inputs = {}
        for index, asr_data in enumerate(asr_data_list):
            if not self.executor:
                raise ValueError("Thread pool not initialized")
            future = self.executor.submit(self._process_single_segment, asr_data)
            future_inputs[future] = (index, asr_data)

        processed_by_index: dict[int, List[ASRDataSeg]] = {}
        for future in as_completed(future_inputs):
            if not self.is_running:
                break
            index, original = future_inputs[future]
            try:
                result = future.result()
                processed_by_index[index] = result
                if self.update_callback:
                    partial = [processed_by_index[i] for i in sorted(processed_by_index)]
                    self.update_callback(self._merge_processed_segments(partial))
            except Exception as e:
                logger.error(f"Segment processing failed:{str(e)}")
                if original is not None:
                    processed_by_index[index] = original.segments

        return [processed_by_index[i] for i in range(len(asr_data_list)) if i in processed_by_index]

    def _process_single_segment(self, asr_data_part: ASRData) -> List[ASRDataSeg]:
        """处理单个Segments(带重试和降级)"""
        if not asr_data_part.segments:
            return []
        try:
            return self._process_by_llm(asr_data_part.segments)
        except Exception as e:
            if isinstance(e, LLMRequestCancelled) or not self.is_running:
                raise
            with self._fallback_lock:
                self.fallback_count += 1
            logger.warning(f"LLM processing failed, falling back to rules: {str(e)}")
            return self._process_by_rules(asr_data_part.segments)

    def _process_by_llm(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        """使用LLM进行智能Segments

        Args:
            segments: ASRSegments列表

        Returns:
            处理后的Segments列表
        """
        txt = _join_segment_text(segments)
        logger.debug(f"Calling API for segmentation,text length: {count_words(txt)}")

        sentences = split_by_llm(
            text=txt,
            model=self.model,
            max_word_count_cjk=self.max_word_count_cjk,
            max_word_count_english=self.max_word_count_english,
            hard_max_word_count_english=self.hard_max_word_count_english,
            llm_client=self.llm_client,
            target_language=self.target_language,
            cache_namespace=self.cache_namespace,
        )

        return self._merge_segments_based_on_sentences(segments, sentences)

    def _process_by_rules(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        """使用规则进行基础分割(LLM降级方案)

        规则:
        1. Grouped by time gaps
        2. 按常见词分割长句
        3. 拆分超长Segments

        Args:
            segments: ASRSegments列表

        Returns:
            处理后的Segments列表
        """
        logger.debug(f"Segments: {len(segments)}")

        # 1. Grouped by time gaps
        segment_groups = self._group_by_time_gaps(
            segments, max_gap=RULE_SPLIT_GAP, check_large_gaps=True
        )
        logger.debug(f"Grouped by time gaps: {len(segment_groups)}")

        # 2. 按常见词分割长句
        common_result_groups = []
        for group in segment_groups:
            max_word_count = (
                self.max_word_count_cjk
                if is_mainly_cjk(_join_segment_text(group))
                else self.max_word_count_english
            )
            if count_words(_join_segment_text(group)) > max_word_count:
                split_groups = self._split_by_common_words(group)
                common_result_groups.extend(split_groups)
            else:
                common_result_groups.append(group)

        # 3. 拆分超长Segments
        result_segments = []
        for group in common_result_groups:
            result_segments.extend(self._split_long_segment(group))

        return result_segments

    def _group_by_time_gaps(
        self,
        segments: List[ASRDataSeg],
        max_gap: int = MAX_GAP,
        check_large_gaps: bool = False,
    ) -> List[List[ASRDataSeg]]:
        """Grouped by time gaps

        Args:
            segments: Segments列表
            max_gap: 最大允许间隔(ms)
            check_large_gaps: 是否检查异常大间隔

        Returns:
            分组后的列表
        """
        if not segments:
            return []

        result = []
        current_group = [segments[0]]
        recent_gaps = []
        last_known_speaker = segments[0].speaker_id

        for i in range(1, len(segments)):
            time_gap = segments[i].start_time - segments[i - 1].end_time

            if _is_material_language_switch(segments, i):
                result.append(current_group)
                current_group = [segments[i]]
                recent_gaps = []
                last_known_speaker = segments[i].speaker_id or last_known_speaker
                continue

            current_speaker = segments[i].speaker_id
            if last_known_speaker and current_speaker and last_known_speaker != current_speaker:
                result.append(current_group)
                current_group = [segments[i]]
                recent_gaps = []
                last_known_speaker = current_speaker
                continue
            if current_speaker:
                last_known_speaker = current_speaker

            # 检查异常大间隔
            if check_large_gaps:
                recent_gaps.append(time_gap)
                if len(recent_gaps) > TIME_GAP_WINDOW_SIZE:
                    recent_gaps.pop(0)
                if len(recent_gaps) == TIME_GAP_WINDOW_SIZE:
                    avg_gap = sum(recent_gaps) / len(recent_gaps)
                    if (
                        time_gap > avg_gap * TIME_GAP_MULTIPLIER
                        and len(current_group) > MIN_GROUP_SIZE
                    ):
                        result.append(current_group)
                        current_group = [segments[i]]
                        recent_gaps = []
                        continue

            # 超过最大间隔则分组
            if time_gap > max_gap:
                if (
                    current_group
                    and _is_dangling_tail(current_group[-1].text)
                    and time_gap <= max(max_gap * 3, 1600)
                ):
                    current_group.append(segments[i])
                    continue
                if current_group:
                    result.append(current_group)
                current_group = []
                recent_gaps = []

            current_group.append(segments[i])

        if current_group:
            result.append(current_group)

        return result

    def _split_by_common_words(self, segments: List[ASRDataSeg]) -> List[List[ASRDataSeg]]:
        """在常见连接词处分割

        Args:
            segments: ASRSegments列表

        Returns:
            分割后的分组列表
        """
        # 前缀分割词(在这些词前面分割)
        prefix_split_words = {
            # 英文
            "and",
            "or",
            "but",
            "if",
            "then",
            "because",
            "as",
            "until",
            "while",
            "what",
            "when",
            "where",
            "nor",
            "yet",
            "so",
            "for",
            "however",
            "moreover",
            # 中文
            "和",
            "及",
            "与",
            "但",
            "而",
            "或",
            "因",
            "我",
            "你",
            "他",
            "她",
            "它",
            "咱",
            "您",
            "这",
            "那",
            "哪",
        }

        # 后缀分割词(在这些词后面分割)
        suffix_split_words = {
            # 标点
            ".",
            ",",
            "!",
            "?",
            "。",
            "，",
            "！",
            "？",
            # 中文语气词
            "的",
            "了",
            "着",
            "过",
            "吗",
            "呢",
            "吧",
            "啊",
            "呀",
            "嘛",
            "啦",
            # 英文代词
            "mine",
            "yours",
            "hers",
            "its",
            "ours",
            "theirs",
            "either",
            "neither",
        }

        result = []
        current_group = []

        for i, seg in enumerate(segments):
            max_word_count = (
                self.max_word_count_cjk if is_mainly_cjk(seg.text) else self.max_word_count_english
            )

            # 前缀词分割
            if any(seg.text.lower().startswith(word) for word in prefix_split_words) and len(
                current_group
            ) >= int(max_word_count * PREFIX_WORD_RATIO):
                result.append(current_group)
                logger.debug(f"Split before prefix word {seg.text} ")
                current_group = []

            # 后缀词分割
            if (
                i > 0
                and any(segments[i - 1].text.lower().endswith(word) for word in suffix_split_words)
                and len(current_group) >= int(max_word_count * SUFFIX_WORD_RATIO)
            ):
                result.append(current_group)
                logger.debug(f"Split after suffix word {segments[i - 1].text} ")
                current_group = []

            current_group.append(seg)

        if current_group:
            result.append(current_group)

        return result

    def _split_long_segment(self, segments: List[ASRDataSeg]) -> List[ASRDataSeg]:
        """拆分超长Segments

        策略:寻找最大时间间隔点进行拆分

        Args:
            segments: Segments列表

        Returns:
            拆分后的Segments列表
        """
        result_segs = []
        segments_to_process = [segments]

        while segments_to_process:
            current_segments = segments_to_process.pop(0)

            if not current_segments:
                continue

            merged_text = _join_segment_text(current_segments)
            max_word_count = (
                self.max_word_count_cjk
                if is_mainly_cjk(merged_text)
                else self.max_word_count_english
            )
            n = len(current_segments)

            # Segments足够短或无法继续拆分
            if count_words(merged_text) <= max_word_count or n < RULE_MIN_SEGMENT_SIZE:
                merged_seg = ASRDataSeg.from_segments(
                    current_segments,
                    text=merged_text.strip(),
                    speaker_id=_dominant_speaker(current_segments),
                )
                result_segs.append(merged_seg)
                continue

            # 检查时间间隔
            gaps = [
                current_segments[i + 1].start_time - current_segments[i].end_time
                for i in range(n - 1)
            ]
            all_equal = all(abs(gap - gaps[0]) < 1e-6 for gap in gaps)

            if all_equal:
                # 间隔相等:中间分割
                split_index = n // 2
            else:
                # 间隔不等:寻找最大间隔点
                start_idx = max(n // 6, 1)
                end_idx = min((5 * n) // 6, n - 2)
                split_index = max(
                    range(start_idx, end_idx),
                    key=lambda i: current_segments[i + 1].start_time - current_segments[i].end_time,
                    default=n // 2,
                )
                if split_index == 0 or split_index == n - 1:
                    split_index = n // 2

            # A local pause can occur immediately after the first words of the
            # next sentence. Prefer a nearby completed sentence boundary so the
            # translator does not receive fragments such as "The issue" attached
            # to the previous cue and then borrow meaning from the next cue.
            sentence_boundaries = [
                index
                for index in range(max(1, split_index - 6), min(n - 1, split_index + 5))
                if re.search(r"[.!?][\"')\]]*$", current_segments[index].text.strip())
            ]
            if sentence_boundaries:
                split_index = min(
                    sentence_boundaries,
                    key=lambda index: (abs(index - split_index), index > split_index),
                )

            while split_index < n - 2 and _is_dangling_tail(current_segments[split_index].text):
                split_index += 1

            # 分割并加入处理队列
            first_segs = current_segments[: split_index + 1]
            second_segs = current_segments[split_index + 1 :]
            segments_to_process.extend([first_segs, second_segs])

        # 按时间排序
        result_segs.sort(key=lambda seg: seg.start_time)
        return result_segs

    def _merge_processed_segments(
        self, processed_segments: List[List[ASRDataSeg]]
    ) -> List[ASRDataSeg]:
        """合并All处理后的Segments并排序"""
        final_segments = []
        for segments in processed_segments:
            final_segments.extend(segments)

        final_segments.sort(key=lambda seg: seg.start_time)
        return final_segments

    def merge_short_segment(self, segments: List[ASRDataSeg]) -> None:
        """deprecated
        合并短Segments优化

        合并条件:
        1. 时间间隔小 + 字数少
        2. 合并后不超过最大字数限制

        Args:
            segments: Segments列表(原地修改)
        """
        if not segments:
            return

        i = 0
        while i < len(segments) - 1:
            current_seg = segments[i]
            next_seg = segments[i + 1]

            time_gap = abs(next_seg.start_time - current_seg.end_time)
            current_words = count_words(current_seg.text)
            next_words = count_words(next_seg.text)
            total_words = current_words + next_words
            max_word_count = (
                self.max_word_count_cjk
                if is_mainly_cjk(current_seg.text)
                else self.max_word_count_english
            )
            same_speaker = current_seg.speaker_id == next_seg.speaker_id
            same_language_context = (
                not current_seg.language_code
                or not next_seg.language_code
                or current_seg.language_code == next_seg.language_code
                or "mixed" in {current_seg.language_code, next_seg.language_code}
            )
            current_text = current_seg.text.strip()
            next_text = next_seg.text.strip()
            if introduction_seam(current_text, next_text):
                i += 1
                continue
            if re.search(r"[.!?]$", current_text) and any(
                re.fullmatch(r"let['’]s\s+[^.!?]+[.!?]", text, re.I)
                for text in (current_text, next_text)
            ):
                i += 1
                continue
            current_first_word = next(
                iter(re.findall(r"[A-Za-z']+", current_text.lower())), ""
            )
            has_continuation_shape = (
                (bool(next_text) and next_text[0].islower())
                or current_text.endswith((",", ";", ":"))
                or current_first_word in {"and", "but", "or", "so"}
                or current_text == "I"
            )
            current_is_short_continuation = (
                current_words <= 3
                and time_gap <= 1200
                and not re.search(r"[.!?。！？]\s*$", current_text)
                and bool(next_text)
                and has_continuation_shape
                and total_words <= max_word_count
            )
            connector_handoff = (
                current_words == 1
                and current_text.rstrip(",;:").lower() in {"and", "but", "or", "so"}
                and current_text.endswith((",", ";", ":"))
                and time_gap <= 1200
                and total_words <= max_word_count
            )
            discourse_bridge = (
                same_speaker
                and current_words <= 4
                and bool(
                    re.fullmatch(
                        r"(?:and|but|so)(?:\s+so)?(?:,?\s+(?:you\s+know|i\s+mean))?[,]?",
                        current_text,
                        re.IGNORECASE,
                    )
                )
                and time_gap <= 1200
                and total_words <= self.hard_max_word_count_english
            )

            # 判断是否合并
            should_merge = same_language_context and (
                connector_handoff
                or discourse_bridge
                or same_speaker
                and (
                    (
                        time_gap < MERGE_SHORT_GAP
                        and (current_words < MERGE_MIN_WORDS or next_words < MERGE_MIN_WORDS)
                        and total_words <= max_word_count
                    )
                    or (
                        time_gap < MERGE_VERY_SHORT_GAP
                        and (
                            current_words < MERGE_VERY_SHORT_WORDS
                            or next_words < MERGE_VERY_SHORT_WORDS
                        )
                        and total_words <= max_word_count
                    )
                    or current_is_short_continuation
                )
            )

            if should_merge:
                logger.debug(
                    f"合并短Segments: {current_seg.text} + {next_seg.text} (间隔:{time_gap}ms)"
                )

                # 合并文本和原子词时间轴
                if is_mainly_cjk(current_seg.text):
                    merged_text = current_seg.text + next_seg.text
                else:
                    merged_text = current_seg.text + " " + next_seg.text

                segments[i] = ASRDataSeg.from_segments(
                    [current_seg, next_seg],
                    text=merged_text,
                    translated_text=" ".join(
                        text
                        for text in (
                            current_seg.translated_text,
                            next_seg.translated_text,
                        )
                        if text
                    ),
                    speaker_id=(
                        next_seg.speaker_id
                        if connector_handoff
                        else current_seg.speaker_id or next_seg.speaker_id
                    ),
                )

                segments.pop(i + 1)
            else:
                i += 1

    def _merge_segments_based_on_sentences(
        self,
        segments: List[ASRDataSeg],
        sentences: List[str],
        max_unmatched: int = MATCH_MAX_UNMATCHED,
    ) -> List[ASRDataSeg]:
        """基于LLM返回的句子列表合并ASRSegments

        使用滑动窗口匹配算法:
        1. 对每个LLM句子,寻找最佳匹配的ASRSegments序列
        2. 使用相似度算法进行匹配
        3. 合并匹配的Segments
        4. 未匹配或间隙的ASR片段保守落回结果,保证不丢词

        Args:
            segments: ASRSegments列表
            sentences: LLM返回的句子列表
            max_unmatched: 允许的最大未匹配句子数

        Returns:
            合并后的Segments列表

        Raises:
            ValueError: Unmatched sentences exceeded threshold时
        """

        def preprocess_text(s: str) -> str:
            """文本标准化:小写+空格规范化"""
            return " ".join(s.lower().split())

        def _add_original_segments(start: int, end: int, reason: str) -> None:
            """将原始ASR片段以原样加入结果,保证不丢词"""
            for i in range(start, min(end, asr_len)):
                logger.warning(f"Fallback segment [{reason}]: index={i}, text={segments[i].text!r}")
                new_segments.append(segments[i])

        asr_texts = [seg.text for seg in segments]
        asr_len = len(asr_texts)
        asr_index = 0
        threshold = MATCH_SIMILARITY_THRESHOLD
        max_shift = MATCH_MAX_SHIFT
        unmatched_count = 0

        new_segments = []

        for sentence in sentences:
            logger.debug("==========")
            logger.debug(f"Processing sentence: {sentence}")
            logger.debug("Next sentences: :" + _join_texts(asr_texts[asr_index : asr_index + 10]))

            sentence_proc = preprocess_text(sentence)
            word_count = count_words(sentence_proc)
            best_ratio = 0.0
            best_pos = None
            best_window_size = 0

            # 滑动窗口大小
            max_window_size = min(word_count * 2, asr_len - asr_index)
            min_window_size = max(1, word_count // 2)
            window_sizes = sorted(
                range(min_window_size, max_window_size + 1),
                key=lambda x: abs(x - word_count),
            )

            # 滑动窗口匹配
            for window_size in window_sizes:
                max_start = min(asr_index + max_shift + 1, asr_len - window_size + 1)
                for start in range(asr_index, max_start):
                    substr = _join_texts(asr_texts[start : start + window_size])
                    substr_proc = preprocess_text(substr)
                    ratio = difflib.SequenceMatcher(None, sentence_proc, substr_proc).ratio()

                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_pos = start
                        best_window_size = window_size
                    if ratio == 1.0:
                        break
                if best_ratio == 1.0:
                    break

            # 处理匹配结果
            if best_ratio >= threshold and best_pos is not None:
                start_seg_index = best_pos
                end_seg_index = best_pos + best_window_size - 1

                # 间隙片段保守落回:匹配位置之前有未覆盖的ASR片段
                if start_seg_index > asr_index:
                    _add_original_segments(asr_index, start_seg_index, "gap before match")

                segs_to_merge = segments[start_seg_index : end_seg_index + 1]

                # 按时间切分避免跨度过大
                seg_groups = self._group_by_time_gaps(segs_to_merge, max_gap=MAX_GAP)

                for group in seg_groups:
                    merged_text = _join_segment_text(group)
                    logger.debug(f"Merged segments: {merged_text}")

                    # 拆分超长Segments
                    split_segs = self._split_long_segment(group)
                    new_segments.extend(split_segs)

                max_shift = MATCH_MAX_SHIFT
                asr_index = end_seg_index + 1
            else:
                logger.warning(f"Cannot match sentence: {sentence}")
                unmatched_count += 1
                # 未匹配的句子:将当前ASR片段以原样保留
                _add_original_segments(asr_index, asr_index + 1, "unmatched sentence")
                if unmatched_count > max_unmatched:
                    raise ValueError(
                        f"Unmatched sentences exceeded threshold {max_unmatched},processing aborted"
                    )
                max_shift = MATCH_LARGE_SHIFT
                asr_index = min(asr_index + 1, asr_len - 1)

        # 尾部片段保守落回:最后一个匹配之后还有未消费的ASR片段
        if asr_index < asr_len:
            _add_original_segments(asr_index, asr_len, "trailing segments")

        return new_segments

    def cancel(self) -> None:
        """Request prompt cancellation without blocking the caller thread."""
        self.is_running = False
        with self._executor_lock:
            executor = self.executor
        if executor is not None:
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                logger.error(f"Error closing thread pool:{str(e)}")

    def stop(self):
        """Stop the splitter and wait until its worker threads have exited."""
        self.is_running = False
        with self._executor_lock:
            executor = self.executor
            self.executor = None
        if executor is not None:
            try:
                executor.shutdown(wait=True, cancel_futures=True)
            except Exception as e:
                logger.error(f"Error closing thread pool:{str(e)}")
