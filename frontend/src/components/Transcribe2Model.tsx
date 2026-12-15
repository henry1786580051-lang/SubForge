"use client";

import { useEffect, useEffectEvent, useState } from "react";
import { tasksApi, transcribeApi, type AsrModelInfo, type TaskInfo } from "@/lib/api";
import { downloadLabel } from "@/lib/downloadProgress";
import { SOURCE_LANGUAGES } from "@/features/workflow/catalog";

export function Transcribe2Languages({ model, value }: { model?: AsrModelInfo; value: string }) {
  const languages = SOURCE_LANGUAGES.filter(([id]) => id === "auto" || !model?.languages || model.languages.includes(id));
  return <>
    {!languages.some(([id]) => id === value) && <option disabled value={value}>请更换源语言</option>}
    {languages.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
  </>;
}

type Props = { model?: AsrModelInfo; language: string; onRefresh: () => Promise<void> };

export function Transcribe2Model(props: Props) {
  return <LocalModelCard {...props} key={props.model?.path} />;
}

export function WhisperDownload({ model, onRefresh }: Pick<Props, "model" | "onRefresh">) {
  return <LocalModelCard key={model?.id} model={model} language="" onRefresh={onRefresh} whisper />;
}

// Keep non-MLX downloads attached when moving between settings and the workspace.
// The server also reports active MLX downloads after a window reload.
const transfers = new Map<string, string>();
export function useModelDownload(model: AsrModelInfo | undefined, onRefresh: Props["onRefresh"]) {
  const [id, setId] = useState<string | null>(() => model ? transfers.get(model.id) ?? null : null);
  const [task, setTask] = useState<TaskInfo | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [paused, setPaused] = useState(false);
  const refresh = useEffectEvent(onRefresh);
  const taskId = id ?? model?.download_task_id;
  const ready = model?.downloaded;


  useEffect(() => {
    if (!taskId || ready) return;
    let stopped = false;
    let timer: number;
    async function poll() {
      try {
        const next = await tasksApi.get(taskId!);
        if (stopped) return;
        setTask(next);
        setError("");
        if (next.status === "running" || next.status === "pending") {
          timer = window.setTimeout(poll, 700);
          return;
        }
        setPaused(next.status === "cancelled");
        if (next.status === "failed") setError(next.error || next.message || "下载失败，请重试");
        if (model && transfers.get(model.id) === taskId) transfers.delete(model.id);
        await refresh();
        if (!stopped) setId(null);
      } catch (err) {
        if (!stopped) {
          setError(String(err));
          timer = window.setTimeout(poll, 3000);
        }
      }
    }
    void poll();
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [taskId, ready, model]);

  async function transfer() {
    setError("");
    setBusy(true);
    try {
      if (taskId) {
        await tasksApi.cancel(taskId);
      } else if (model) {
        setTask(null);
        setPaused(false);
        const response = await transcribeApi.downloadModel(model.id);
        if (response.task_id) { transfers.set(model.id, response.task_id); setId(response.task_id); }
        else await onRefresh();
      } else {
        await onRefresh();
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  }

  return { task, taskId, busy, error, paused, transfer, ready, percent: task?.progress ?? 0 };
}

function LocalModelCard({ model, language, onRefresh, whisper = false }: Props & { whisper?: boolean }) {
  const name = whisper ? "Whisper " + (model?.value || "") : "Transcribe 2";
  const { task, taskId, busy, error, paused, transfer, ready, percent } = useModelDownload(model, onRefresh);
  const english = language === "en" || language === "auto";
  return (
    <div className="min-w-0 space-y-2.5 rounded-lg border border-border p-3 text-[12px]" data-testid={whisper ? "whisper-download" : "transcribe2-model"}>
      <div className="flex flex-wrap items-center justify-between gap-1">
        <strong className="font-medium">{whisper ? name : "Transcribe 2 · BF16"}</strong>
        {ready ? <span className="flex items-center gap-1.5 text-emerald-600"><span className="size-1.5 rounded-full bg-emerald-500" />本地已校验</span>
          : !taskId && <span className="text-text-muted">{model?.size || "正在检查模型…"}</span>}
      </div>
      <div className="text-[11px] leading-5 text-text-muted">
        <p>{whisper ? "主模型尚未安装，下载后即可离线转录。" : "原声逐字识别 · 原生逐词时间"}</p>
        {model && ready && english && <p>{model.reviewer_ready ? "已启用 Whisper large-v3 英语漏词复核" : "独立转录 · 使用 Transcribe 2 复核原声"}</p>}
        {!whisper && model?.languages && language !== "auto" && !model.languages.includes(language) &&
          <p className="text-amber-600">不支持当前源语言，请选择其他语言或引擎。</p>}
      </div>
      {!ready && <>
        {taskId && <div className="space-y-1.5" role="status">
          <div className="h-1.5 overflow-hidden rounded-full bg-accent-dim" role="progressbar" aria-label={name + " 下载进度"} aria-valuenow={percent}>
            <div className="h-full rounded-full bg-accent transition-all" style={{ width: percent + "%" }} />
          </div>
          <div className="text-[11px] text-text-muted">{percent}% · {task?.message.includes("校验") ? task.message : downloadLabel(task, true)}</div>
        </div>}
        {error && <p role="alert" className="break-words text-[11px] text-red-500">{error}</p>}
        <button type="button" className="w-full rounded-md bg-accent-dim px-3 py-2 font-medium text-accent transition-colors hover:bg-accent/15 disabled:opacity-40" disabled={busy || model?.downloadable === false} onClick={transfer}>
          {taskId ? "取消下载" : !model ? "刷新模型状态" : error ? "重试下载" : paused ? "继续下载" : model.state === "invalid" ? "修复模型" : "下载 " + name}
        </button>
        {model && <p className="text-[11px] text-text-muted">{model.state === "invalid" ? "模型文件未通过校验，修复后可使用。" : "支持断点续传，下载后自动校验。"}</p>}
      </>}
      {model?.path && <details className="text-[11px] text-text-muted">
        <summary className="cursor-pointer">模型位置</summary>
        <p className="mt-1 select-text break-all">{model.path}</p>
      </details>}
    </div>
  );
}
