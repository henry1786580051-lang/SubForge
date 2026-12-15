"use client";

import { useEffect, useState } from "react";
import { formatReviewTime } from "@/lib/subtitleNavigation";
import { useAppStore } from "@/store/appStore";
import { SpeakerPicker, Listen, useSpeakerChoices } from "./CueControls";
import type { CueAudio } from "@/lib/useCueAudio";
import { localRepairWindow, priorityOf, PRIORITIES, PRIORITY_LABELS, type Priority, REVIEW_LABELS, type ReviewIssue, type ReviewKind } from "@/lib/subtitleReview";
import type { TaskStarter } from "@/lib/useTaskMonitor";

export function SubtitleReviewPanel({ issues, selected, onChoose, startTask, audio }: {
  audio: CueAudio;
  issues: ReviewIssue[];
  selected: string | null;
  onChoose: (key: string | null) => void;
  startTask: TaskStarter;
}) {
  const { subtitles, documentReview, acknowledgeIssue, isProcessing, subtitleFile, config } = useAppStore();
  const choices = useSpeakerChoices();
  const [severity, setSeverity] = useState<Priority | null>(null);
  const [showReviewed, setShowReviewed] = useState(false);
  const [category, setCategory] = useState<ReviewKind | "all">("all");
  const [limit, setLimit] = useState(60);
  const visible = issues.filter((issue) => issue.acknowledged === showReviewed && (!severity || priorityOf(issue.kind) === severity) && (category === "all" || issue.kind === category));
  const index = Math.max(0, visible.findIndex((issue) => issue.key === selected));
  const active = visible[index];
  const activeKey = active?.key ?? null;
  useEffect(() => {
    if (selected !== activeKey) onChoose(activeKey);
  }, [selected, activeKey, onChoose]);

  const pending = issues.filter((issue) => !issue.acknowledged).length;
  const repairWindow = active ? localRepairWindow(subtitles, active.ids) : [];
  const windowStart = repairWindow.length ? subtitles.findIndex((sub) => sub.id === repairWindow[0].id) : 0;
  const windowEnd = windowStart + repairWindow.length;
  const positions = active?.ids.map((id) => subtitles.findIndex((s) => s.id === id)).filter((i) => i >= 0) || [];
  const context = positions.length ? subtitles.slice(Math.max(0, positions[0] - 1), positions[positions.length - 1] + 2) : [];
  const canRepair = subtitles.some(s => s.translated?.trim()) && !!repairWindow.length && ["missing","unchecked","structure","reading","long"].includes(active?.kind) && new Set(repairWindow.map((sub) => sub.speaker).filter(Boolean)).size <= 1
    && ["chinese", "cantonese"].includes(config.targetLanguage) && !!config.llmModel && !isProcessing;
  const navigate = (direction: number) => { audio.stop(); onChoose(visible[(index + direction + visible.length) % visible.length].key); };
  return <div className="review-panel">
    <div className="priority-selector" role="group" aria-label="审校优先级">
      {PRIORITIES.map((level) => {
        const count = issues.filter((issue) => !issue.acknowledged && priorityOf(issue.kind) === level).length;
        return <button key={level} data-priority={level} aria-pressed={severity === level} onClick={() => {
          setCategory("all"); setShowReviewed(false); setSeverity(level === severity ? null : level); setLimit(60); audio.stop();
        }}><b>{count}</b>{PRIORITY_LABELS[level]}</button>;
      })}
    </div>
    {active ? <section className="review-current" data-priority={priorityOf(active.kind)} aria-label="当前核对项">
      <div className="review-navigation">
        <strong>{active.label}</strong><span>{index + 1} / {visible.length}</span>
        <button disabled={visible.length < 2} onClick={() => navigate(-1)}>上一项</button>
        <button disabled={visible.length < 2} onClick={() => navigate(1)}>下一项</button>
      </div>
      <h3>{active.ids.length ? `第 ${active.ids.join("、")} 条` : `原第 ${active.originalId} 条（未定位）`}</h3>
      <p>{active.reason}</p>
      {active.range && <button className="inline-setting" onClick={() => {
        const range = active.range!;
        void audio.play({ id: -1, start: formatReviewTime(range.start), end: formatReviewTime(range.end) });
      }}>{!audio.media ? "关联原声" : audio.playing === -1 ? "停止回听" : "回听标记区间"} · {formatReviewTime(active.range.start)}–{formatReviewTime(active.range.end)}</button>}
      {context.length > 0 && <div className="context-window" aria-label="前后文对照">
        {context.map((cue) => <div key={cue.id} data-target={active.ids.includes(cue.id)}>
          <div><Listen audio={audio} cue={cue} /><span>{cue.start}</span><SpeakerPicker cue={cue} choices={choices} /></div>
          <p>{cue.text}</p>{cue.translated && <p lang="zh">{cue.translated}</p>}
        </div>)}
      </div>}
      <div className="review-context-actions">
        <button disabled={isProcessing || !active.ids.length} onClick={() => {
          audio.stop();
          acknowledgeIssue(active.key, active.fingerprint, !active.acknowledged);
          onChoose(visible.length > 1 ? visible[(index + 1) % visible.length].key : null);
        }}>{active.acknowledged ? "重新列为待处理" : "标记已核对"}</button>
        {canRepair && <button disabled={!canRepair} title="核验通过后将修订译文写入编辑区" onClick={() => void startTask("subtitle-review", {
          subtitle_file: subtitleFile, segments: repairWindow,
          previous_context: subtitles.slice(Math.max(0, windowStart - 4), windowStart),
          next_context: subtitles.slice(windowEnd, windowEnd + 4),
        })}>局部修复</button>}
      </div>
    </section> : <div className="review-empty"><strong>{showReviewed ? "暂无已核对条目" : "当前没有待处理提示"}</strong></div>}
    {documentReview.status !== "checked" && <p className="review-caption">{documentReview.status === "partial" ? "恢复稿含未复核片段" : "尚无后台结构复核记录"}</p>}
    {!!issues.length && <details className="review-all">
      <summary>问题清单 · {issues.length}</summary>
      <div className="review-tabs" aria-label="问题处理状态">
        <button aria-pressed={!showReviewed} onClick={() => { setSeverity(null); setShowReviewed(false); setLimit(60); }}>待处理 <b>{pending}</b></button>
        <button aria-pressed={showReviewed} onClick={() => { setSeverity(null); setShowReviewed(true); setLimit(60); }}>已核对 <b>{issues.length - pending}</b></button>
      </div>
      <label className="review-category">类别<select aria-label="筛选问题类别" value={category} onChange={(event) => { setSeverity(null); setCategory(event.target.value as typeof category); setLimit(60); }}>
        <option value="all">全部问题</option>
        {Object.entries(REVIEW_LABELS).map(([key,label]) => <option key={key} value={key}>{label}</option>)}
      </select></label>
      <ol className="review-issue-list" aria-label="字幕问题清单">
        {visible.slice(0, limit).map((issue) => <li key={issue.key}><button className="review-issue" aria-current={issue.key === activeKey ? "true" : undefined} onClick={() => onChoose(issue.key)}>
          <span data-priority={priorityOf(issue.kind)} className="review-issue-heading"><strong>{issue.ids.length ? `第 ${issue.ids.join("、")} 条` : `原第 ${issue.originalId} 条（未定位）`}</strong><small>{issue.label}</small></span>
        </button></li>)}
      </ol>
      {visible.length > limit && <button className="review-more" onClick={() => setLimit(limit + 60)}>再显示 60 项</button>}
    </details>}
  </div>;
}
