import type { SubtitleSegment } from "./api";

export function timestampSeconds(value: string): number | null {
  const match = /^(?:(\d+):)?(\d{1,2}):([0-5]\d)(?:[.,](\d{1,3}))?$/.exec(value.trim());
  if (!match || (match[1] && +match[2] > 59)) return null;
  return +(match[1] || 0) * 3600 + +match[2] * 60 + +match[3] + +(match[4] || "0").padEnd(3, "0") / 1000;
}

export function locateSubtitle(subtitles: SubtitleSegment[], value: string): number | null {
  const query = value.trim();
  if (/^#?\d+$/.test(query)) {
    const id = +query.replace("#", "");
    return subtitles.some((sub) => sub.id === id) ? id : null;
  }
  const time = timestampSeconds(query);
  if (time === null) return null;
  const containing = subtitles.find((sub) => {
    const start = timestampSeconds(sub.start), end = timestampSeconds(sub.end);
    return start !== null && end !== null && start <= time && time < end;
  });
  if (containing) return containing.id;
  // A silent gap goes to the next cue; a time beyond the document is an error.
  return subtitles.find((sub) => (timestampSeconds(sub.start) ?? -1) >= time)?.id ?? null;
}

export function searchSubtitles(subtitles: SubtitleSegment[], query: string): number[] {
  const needle = query.trim().toLocaleLowerCase();
  if (!needle) return [];
  return subtitles.filter((sub) => [sub.text, sub.translated].some((value) => value.toLocaleLowerCase().includes(needle))).map((sub) => sub.id);
}

export function replaceSubtitleText(subtitles: SubtitleSegment[], query: string, replacement: string, field: "text" | "translated", ids?: Set<number>): SubtitleSegment[] {
  if (!query.trim()) return subtitles;
  const pattern = new RegExp(query.trim().replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi");
  return subtitles.map((sub) => {
    if (ids && !ids.has(sub.id)) return sub;
    const value = sub[field].replace(pattern, () => replacement);
    return value === sub[field] ? sub : { ...sub, [field]: value };
  });
}

export function isTextComposition(event: { isComposing?: boolean; keyCode?: number }): boolean {
  return !!event.isComposing || event.keyCode === 229;
}

export function navigationShortcut(event: Pick<KeyboardEvent, "key" | "metaKey" | "ctrlKey" | "shiftKey" | "altKey"> & { isComposing?: boolean; keyCode?: number }): "find" | "jump" | "next" | "previous" | "merge" | "undo" | "redo" | null {
  if (isTextComposition(event)) return null;
  if (!(event.metaKey || event.ctrlKey) || event.altKey) return null;
  const key = event.key.toLowerCase();
  if (key === "f" && !event.shiftKey) return "find";
  if (key === "j" && !event.shiftKey) return "jump";
  if (key === "g") return event.shiftKey ? "previous" : "next";
  if (key === "m" && event.shiftKey) return "merge";
  if (key === "z") return event.shiftKey ? "redo" : "undo";
  return null;
}

/** Audio markers are elapsed media time and can exceed 24 hours. */
export function formatReviewTime(seconds: number): string {
  const ms = Math.round(seconds * 1000);
  return [Math.floor(ms / 3600000), Math.floor(ms / 60000) % 60, Math.floor(ms / 1000) % 60]
    .map(value => String(value).padStart(2, "0")).join(":") + "." + String(ms % 1000).padStart(3, "0");
}

export function cueRange(cue: Pick<SubtitleSegment, "start" | "end">) {
  const start = timestampSeconds(cue.start), end = timestampSeconds(cue.end);
  if (start === null || end === null || end <= start) return null;
  return { start_ms: Math.round(start * 1000), duration_ms: Math.min(30000, Math.round((end - start) * 1000)) };
}
