"use client";
import { useMemo } from "react";
import { Icon } from "@/components/Icon";
import type { SubtitleSegment } from "@/lib/api";
import type { CueAudio } from "@/lib/useCueAudio";
import { useAppStore } from "@/store/appStore";

export function useSpeakerChoices() {
  const cues = useAppStore((s) => s.subtitles);
  return useMemo(() => {
    const known = new Set(cues.map((cue) => cue.speaker).filter((s): s is string => !!s));
    const prefix = [...known].some((s) => s.startsWith("说话人")) ? "说话人" : "Speaker ";
    for (let i = 1; i <= 10; i++) known.add(prefix + i);
    known.add("Navigation");
    return [...known];
  }, [cues]);
}

export function SpeakerPicker({ cue, choices, inTable }: { inTable?:boolean; cue: SubtitleSegment; choices: string[] }) {
  const disabled = useAppStore((s) => s.isProcessing || s.documentLoading || s.subtitleSaving);
  const label = cue.speaker || "";
  const number = label.match(/(\d+)$/)?.[1];
  const tag = number ? "S" + number : label === "Navigation" ? "导航" : label || "角色";
  return <label className="speaker-picker" data-voice={number || label} title={`更改说话人 · ${label || "未标记"}`}
    onClick={(e) => e.stopPropagation()} onDoubleClick={(e) => e.stopPropagation()}>
    {tag}
    <select tabIndex={inTable ? -1 : 0} disabled={disabled} aria-label={`第 ${cue.id} 条说话人`} value={label} onChange={(e) => {
      const speaker = e.target.value;
      const { subtitles, commitSubtitles } = useAppStore.getState();
      if (speaker !== label) commitSubtitles(subtitles.map((c) => c.id === cue.id ? { ...c, speaker } : c));
    }}>
      <option value="">未标记</option>
      {choices.map((s) => <option value={s} key={s}>{s === "Navigation" ? "导航" : s.replace("Speaker ", "说话人 ")}</option>)}
    </select>
  </label>;
}

export function Listen({cue, audio, inTable}: {inTable?:boolean;cue: SubtitleSegment; audio: CueAudio}) {
  const active = audio.playing === cue.id;
  const label = (audio.media ? (active ? "停止" : "回听") : "关联原声以回听") + "第 " + cue.id + " 条";
  return <button tabIndex={inTable ? -1 : 0} className="cue-listen" title={label} aria-label={label} aria-pressed={active}
    onClick={(e) => {e.stopPropagation(); void audio.play(cue);}}>
    <Icon icon={active ? "solar:stop-circle-linear" : "solar:play-circle-linear"} width={18} />
  </button>;
}
