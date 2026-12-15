import type { SubtitleSegment } from "./api";
import type { SubtitleQuality } from "@/features/workflow/quality";
import { timestampSeconds } from "./subtitleNavigation";

type Anchor = Pick<SubtitleSegment, "start" | "end" | "text">;
export type ReviewKind = "structure" | "unchecked" | "missing" | "timeline" | "reading" | "long" | "coverage" | "uncertain" | "speaker";
export interface ReviewFinding {
  key: string; kind: "structure" | "unchecked" | "missing" | "coverage" | "uncertain" | "speaker"; range?: { start: number; end: number }; originalId: number; anchors: Anchor[];
}
export interface DocumentReview {
  status: "not_run" | "checked" | "partial";
  findings: ReviewFinding[];
  acknowledgements: Record<string, string>;
}
export interface ReviewIssue {
  key: string; kind: ReviewKind; range?: { start: number; end: number }; label: string; reason: string; ids: number[];
  originalId: number; fingerprint: string; acknowledged: boolean;
}
export const REVIEW_LABELS: Record<ReviewKind, string> = {
  structure: "结构待复核", unchecked: "恢复稿未复核", missing: "待补译", timeline: "时间轴异常", reading: "阅读速度", long: "显示较长", coverage: "疑似漏词", uncertain: "原声待核对", speaker: "说话人待核对",
};
export const PRIORITIES = ["critical", "check", "advice"] as const;
export type Priority = typeof PRIORITIES[number];
export const PRIORITY_LABELS = { critical: "优先处理", check: "待核对", advice: "建议" };
export function priorityOf(kind: ReviewKind): Priority {
  if (kind === "coverage" || kind === "missing" || kind === "timeline") return "critical";
  if (kind === "reading" || kind === "long") return "advice";
  return "check";
}

function object(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}
function indices(value: unknown): number[] {
  return Array.isArray(value) ? [...new Set(value.filter((id): id is number => Number.isSafeInteger(id) && id > 0))] : [];
}
const anchorKey = (sub: Anchor) => JSON.stringify([timestampSeconds(sub.start), timestampSeconds(sub.end), sub.text]);

export function captureDocumentReview(result: Record<string, unknown> | null | undefined, segments: SubtitleSegment[]): DocumentReview {
  const review = object(result?.quality_review), structure = object(review.structure), recovery = object(review.recovery);
  const byId = new Map(segments.map((sub) => [sub.id, sub]));
  const findings: ReviewFinding[] = [];
  const add = (kind: ReviewFinding["kind"], id: number, ids: number[]) => findings.push({
    key: `${kind}:${id}`, kind, originalId: id,
    anchors: ids.flatMap((key) => { const sub = byId.get(key); return sub ? [{ start: sub.start, end: sub.end, text: sub.text }] : []; }),
  });
  if (Array.isArray(result?.coverage_issues)) {
    for (const item of result.coverage_issues) {
      const {start, end, reason} = object(item);
      if (typeof start !== "number" || typeof end !== "number" || !Number.isFinite(start + end) || start < 0 || end <= start) continue;
      const kind = reason === "uncertain_speaker_timing" ? "speaker"
        : reason === "suspected_non_speech_text" || reason === "suspected_repetition" || reason === "low_confidence" ? "uncertain" : "coverage";
      // Silent gaps often have no words. Anchor both neighbouring cues and
      // keep the original acoustic window for playback after renumbering.
      const hit = segments.filter((s) => (timestampSeconds(s.start) ?? Infinity) < end && (timestampSeconds(s.end) ?? -1) > start);
      const after = segments.findIndex((s) => (timestampSeconds(s.start) ?? -1) >= end);
      const index = after < 0 ? segments.length : after;
      const cues = hit.length ? hit : segments.slice(Math.max(0,index - 1), index + 1);
      if (!cues.length || findings.some((f) => f.key === `${kind}:${start}:${end}`)) continue;
      findings.push({kind, key: `${kind}:${start}:${end}`, range: {start, end}, originalId: cues[0].id,
        anchors: cues.map(({ start, end, text }) => ({start, end, text}))});
    }
  }
  if (structure.status === "needs_review") for (const id of indices(structure.unresolved_boundaries)) add("structure", id, [id, id + 1]);
  if (recovery.status === "partial") {
    const missing = new Set(indices(recovery.missing_indices));
    for (const id of missing) if (!byId.has(id)) add("missing", id, []);
    for (const id of indices(recovery.unchecked_indices)) if (!missing.has(id)) add("unchecked", id, [id]);
  }
  return { status: recovery.status === "partial" ? "partial" : structure.status === "passed" || structure.status === "needs_review" ? "checked" : "not_run", findings, acknowledgements: {} };
}

export function issueFingerprint(segments: SubtitleSegment[]): string {
  return JSON.stringify(segments.map((sub) => [sub.id, sub.start, sub.end, sub.text, sub.translated, sub.speaker || ""]));
}

export function buildReviewIssues(segments: SubtitleSegment[], quality: SubtitleQuality, review: DocumentReview): ReviewIssue[] {
  const issues: ReviewIssue[] = [];
  const hideMissing = !quality.translated && review.status === "not_run";
  if (hideMissing && !review.findings.length && !quality.ids.timeline.length &&
      !quality.ids.reading.length && !quality.ids.long.length) return [];
  const byId = new Map(segments.map((sub) => [sub.id, sub]));
  const positions = new Map(segments.map((sub, index) => [sub.id, index]));
  const byAnchor = new Map<string, number[]>();
  for (const sub of segments) byAnchor.set(anchorKey(sub), [...(byAnchor.get(anchorKey(sub)) || []), sub.id]);
  const add = (key: string, kind: ReviewKind, originalId: number, ids: number[], reason: string, range?: ReviewIssue["range"]) => {
    const cues = ids.flatMap((id) => byId.has(id) ? [byId.get(id)!] : []);
    const fingerprint = issueFingerprint(cues);
    issues.push({ key, kind, originalId, ids, reason, range, label: REVIEW_LABELS[kind], fingerprint, acknowledged: !!ids.length && review.acknowledgements[key] === fingerprint });
  };
  for (const finding of review.findings) {
    const ids = new Set<number>();
    for (const anchor of finding.anchors) {
      const exact = byAnchor.get(anchorKey(anchor));
      if (exact?.length === 1) { ids.add(exact[0]); continue; }
      // Structural edits can renumber cues. Follow the original time interval,
      // never attach a finding to an unrelated cue just because its id matches.
      const start = timestampSeconds(anchor.start), end = timestampSeconds(anchor.end);
      if (start === null || end === null) continue;
      for (const sub of segments) {
        const a = timestampSeconds(sub.start), b = timestampSeconds(sub.end);
        if (a !== null && b !== null && a < end && b > start) ids.add(sub.id);
      }
    }
    add(finding.key, finding.kind, finding.originalId, [...ids].sort((a,b) => a-b), finding.kind === "structure"
      ? "后台仍有未通过的结构复核，请检查本条与下一条是否重复、缺词或断句残缺。"
      : finding.kind === "coverage" ? "这段原声可能有未转出的对白，请结合前后句回听。"
      : finding.kind === "speaker" ? "这段语音的说话人边界不确定，请回听并核对归属。"
      : finding.kind === "uncertain" ? "原声复核未能可靠确认该片段，请核对是否有误听或重复。"
      : finding.kind === "missing" ? "后台报告此编号缺译，恢复稿中也没有可定位的原文条目。请结合原稿检查缺失片段。"
      : "此片段来自异常恢复稿，尚未完成独立复核。请结合原文与前后文核对。", finding.range);
  }
  for (const kind of ["missing", "timeline", "reading", "long"] as const) {
    if (kind === "missing" && hideMissing) continue;
    for (const id of quality.ids[kind]) {
      const cue = byId.get(id);
      if (!cue) continue;
      const neighbour = kind === "timeline" ? segments[positions.get(id)! + 1] : null;
      add(`${kind}:${anchorKey(cue)}`, kind, id, neighbour ? [id, neighbour.id] : [id], quality.reasons[kind][id]);
    }
  }
  return issues;
}

export function localRepairWindow(segments: SubtitleSegment[], ids: number[]): SubtitleSegment[] {
  const positions = ids.map((id) => segments.findIndex((sub) => sub.id === id)).filter((index) => index >= 0);
  if (!positions.length) return [];
  const first = Math.min(...positions), last = Math.max(...positions);
  if (last - first > 3) return [];
  const window = segments.slice(Math.max(0, first - 1), Math.min(segments.length, last + 2));
  const speakers = new Set(window.map((sub) => sub.speaker || "").filter(Boolean));
  return speakers.size > 1 ? segments.slice(first, last + 1) : window;
}

export function applyLocalRepair(current: SubtitleSegment[], before: SubtitleSegment[], repaired: SubtitleSegment[]): SubtitleSegment[] | null {
  if (!before.length || before.length !== repaired.length) return null;
  const live = current.filter((sub) => before.some((old) => old.id === sub.id));
  if (issueFingerprint(live) !== issueFingerprint(before)) return null;
  for (let i = 0; i < before.length; i++) {
    const a = before[i], b = repaired[i];
    if (!b || a.id !== b.id || a.text !== b.text || a.start !== b.start || a.end !== b.end || (a.speaker || "") !== (b.speaker || "") || typeof b.translated !== "string" || !b.translated.trim()) return null;
  }
  const byId = new Map(repaired.map((sub) => [sub.id, sub.translated]));
  return current.map((sub) => byId.has(sub.id) ? { ...sub, translated: byId.get(sub.id)! } : sub);
}
