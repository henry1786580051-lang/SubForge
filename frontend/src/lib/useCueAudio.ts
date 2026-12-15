"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE, filesApi, openNativeFile, type SubtitleSegment } from "./api";
import { cueRange } from "./subtitleNavigation";
import { useAppStore } from "@/store/appStore";

export async function readAudioPreview(path:string, range:{start_ms:number;duration_ms:number}, signal:AbortSignal) {
  const response = await fetch(API_BASE + "/api/files/preview", {
    method:"POST", signal, headers:{"Content-Type":"application/json"},
    body:JSON.stringify({file_path:path,...range}),
  });
  if (!response.ok) throw new Error((await response.json()).detail || "无法回听，请重新关联音频");
  return response.arrayBuffer();
}

export type CueAudio = ReturnType<typeof useCueAudio>;
export function useCueAudio() {
  const media = useAppStore((s) => s.reviewMedia);
  const revision = useAppStore((s) => s.subtitleDocumentRevision);
  const [duration,setDuration] = useState(0);
  const [playing, setPlaying] = useState<number | null>(null);
  const context = useRef<AudioContext | null>(null);
  const active = useRef<{ request: AbortController; source?: AudioBufferSourceNode } | null>(null);
  const stop = useCallback(() => {
    const current = active.current;
    active.current = null;
    current?.request.abort();
    current?.source?.stop();
    setPlaying(null); setDuration(0);
  }, []);
  useEffect(() => () => {
    stop();
    void context.current?.close();
    context.current = null;
  }, [stop, media, revision]);

  const link = async (path: string) => {
    const info = await filesApi.info(path);
    if (!info.audio_tracks.length) throw new Error("素材没有音轨，请选择其他文件");
    if (useAppStore.getState().subtitleDocumentRevision !== revision) return;
    stop();
    useAppStore.setState({ reviewMedia: path });
  };
  const attach = async () => {
    try {
      const chosen = await openNativeFile("media");
      if (chosen.path) await link(chosen.path);
      else if (!chosen.available) {
        const input = document.createElement("input");
        input.type = "file";
        input.accept = "audio/*,video/*";
        input.onchange = async () => {
          try {
            const file = input.files?.[0];
            if (file) await link((await filesApi.upload(file)).file_path);
          } catch (error) { useAppStore.getState().setError(String(error)); }
        };
        input.click();
      }
    } catch (error) { useAppStore.getState().setError(error instanceof Error ? error.message : "无法关联原声"); }
  };
  const play = async (cue: Pick<SubtitleSegment, "start" | "end" | "id">) => {
    if (!media) return attach();
    stop();
    if (playing === cue.id) return;
    const range = cueRange(cue);
    if (!range) { useAppStore.getState().setError("字幕时间无效，无法回听"); return; }
    const request = new AbortController();
    active.current = { request };
    setPlaying(cue.id);
    try {
      const audio = context.current ??= new AudioContext();
      await audio.resume();
      if (request.signal.aborted) return;
      const bytes = await readAudioPreview(media,range,request.signal);
      const buffer = await audio.decodeAudioData(bytes);
      if (active.current?.request !== request) return;
      const source = audio.createBufferSource();
      source.buffer = buffer;
      source.connect(audio.destination);
      active.current.source = source;
      source.onended = () => {
        source.disconnect();
        if (active.current?.request === request) { active.current = null; setPlaying(null); }
      };
      setDuration(buffer.duration);
      source.start();
    } catch (error) {
      if (request.signal.aborted) return;
      stop();
      useAppStore.getState().setError(error instanceof Error ? error.message : "无法回听原声");
    }
  };
  return { media, duration, playing, play, stop, attach };
}
