"use client";

import { useState } from "react";
import { useAppStore } from "@/store/appStore";
import type { AsrModelInfo } from "@/lib/api";
import { downloadLabel } from "@/lib/downloadProgress";
import { modelPresentation } from "@/lib/modelPresentation";
import { useModelDownload } from "./Transcribe2Model";

type Props = {
  models: AsrModelInfo[];
  settings: Record<string, unknown>;
  save: (key: string, value: string) => Promise<boolean>;
  refresh: () => Promise<void>;
};

const engineNames: Record<string, string> = {
  transcribe2: "Transcribe 2", whisperx: "WhisperX", whisper_cpp: "Whisper.cpp", faster_whisper: "Faster Whisper",
};
function group(model: AsrModelInfo) {
  if (model.type === "diarization" || model.type === "speaker_verification") return "说话人";
  if (model.type === "alignment") return "词级对齐";
  return "语音识别";
}
function title(model: AsrModelInfo) {
  if (model.type === "alignment") return model.language_name || model.name;
  if (model.category === "transcribe2" || group(model) === "说话人") return model.name;
  if (model.type === "mlx" || model.type === "ggml") return modelPresentation({ ...model, name: model.value || model.name }).title;
  return model.name;
}
function detail(model: AsrModelInfo) {
  if (model.type === "diarization") return "双人和多人模式需要";
  if (model.type === "speaker_verification") return "可选 · 复核短句的说话人";
  if (model.type === "alignment") return model.align_model || model.name;
  if (model.category === "transcribe2") return "Apple Silicon · 原生逐词时间";
  return engineNames[model.category] + (model.type === "mlx" ? " · MLX" : "");
}

function ModelItem({ model, refresh, active, disabled, select }: {
  model: AsrModelInfo;
  refresh: Props["refresh"];
  active: boolean;
  disabled: boolean;
  select: () => Promise<void>;
}) {
  const { task, taskId, transfer, busy, ready, error, paused, percent } = useModelDownload(model, refresh);
  const name = title(model);
  const pending = !!taskId && !ready;
  const downloadable = !ready && model.downloadable !== false;
  return <div className="library-item">
    <div className="library-detail">
      <details>
        <summary title="查看模型详情">{name}{active && <span>当前</span>}</summary>
        <div className="library-meta">
          <div>{model.name} · {model.type.toUpperCase()}</div>
          <div>{model.path || model.resolved_model || model.value || model.id}</div>
          {model.detail && <div>{model.detail}</div>}
        </div>
      </details>
      <p title={detail(model)}>{detail(model)}{model.size ? " · " + model.size : ""}</p>
      {pending && <>
        <progress value={percent} max="100" aria-label={name + " 下载进度"} />
        <p role="status">{percent}% · {downloadLabel(task, true)}</p>
      </>}
      {error && <div role="alert">{error}</div>}
    </div>
    {pending || downloadable ? <button className="toolbar-button" disabled={busy} onClick={() => void transfer()}>
      {pending ? "取消下载" : error ? "重试" : paused ? "继续下载" : model.state === "invalid" ? "修复" : "下载"}
    </button> : <>
      <span className="library-state" data-ready={!!ready}>{ready ? "已安装" : model.state === "on_demand" ? "按需下载" : "不可用"}</span>
      {group(model) !== "说话人" && !active && (ready || model.state === "on_demand") &&
        <button className="toolbar-button" disabled={disabled} onClick={select}>{model.type === "alignment" ? "指定" : "设为默认"}</button>}
    </>}
  </div>;
}

export function ModelLibrary({ models, settings, save, refresh }: Props) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("常用");
  const [changing, setChanging] = useState(false);
  const [token, setToken] = useState("");
  const search = query.trim().toLowerCase();
  const language = String(settings.source_language || "auto").replace(/^nb$/, "no");
  const active = (m: AsrModelInfo) => Boolean(m.selected && (group(m) === "说话人" || settings.transcribe_model === m.category));
  const matches = models.filter(m => {
    if (search) return [m.id, title(m), detail(m), m.language, m.name, m.value].some(v => v?.toLowerCase().includes(search));
    if (filter === "已安装") return m.downloaded;
    if (filter === "全部") return true;
    if (m.downloaded || m.selected || m.download_task_id || group(m) === "说话人") return true;
    if (m.type === "alignment") return (language === "auto" ? ["en","zh","ja","ko"] : [language]).includes(m.language || "");
    return m.category === "transcribe2" || (m.type === "mlx" && m.value === "large-v3") ||
      (m.category === settings.transcribe_model && (m.value || m.id) === settings.whisper_model_size);
  }).sort((a,b) => Number(active(b)) - Number(active(a)) || Number(b.downloaded) - Number(a.downloaded));

  async function select(m: AsrModelInfo) {
    setChanging(true);
    try {
      if (m.type === "alignment") {
        if (await save("whisperx_align_model", m.align_model || m.value || m.id)) await save("whisperx_alignment_strategy", "manual");
      } else {
        if (m.category !== "transcribe2" && !(await save("whisper_model_size", m.value || m.id))) return;
        if (m.category !== settings.transcribe_model) await save("transcribe_model", m.category);
      }
    } finally { setChanging(false); }
  }
  async function reload() {
    try { await refresh(); } catch { useAppStore.getState().setError("无法读取本地模型，请重试"); }
  }

  return <div className="model-library">
    <div className="library-filters">
      <div role="group" aria-label="模型范围">
        {["常用","已安装","全部"].map(label => <button key={label} aria-pressed={!search && filter === label}
          onClick={() => { setQuery(""); setFilter(label); }}>{label}</button>)}
      </div>
      <input type="search" aria-label="搜索全部模型" placeholder="搜索全部模型或语言" className="input-field" value={query} onChange={e => setQuery(e.target.value)} />
      <button className="inline-setting" onClick={reload}>刷新</button>
    </div>
    {!matches.length && <p className="form-note" role="status">{models.length ? "没有符合条件的模型" : "暂未读取到模型，可刷新重试。"}</p>}
    {["语音识别", "说话人", "词级对齐"].map(label => {
      const items = matches.filter(m => group(m) === label);
      if (!items.length) return null;
      return <section key={label}>
        <h3>{label}</h3>
        <div className="library-group">
          {items.map(model => <ModelItem key={model.id} model={model} refresh={refresh} select={() => select(model)} active={active(model)}
            disabled={changing || (model.category === "whisperx" && settings.whisperx_supported === false)} />)}
        </div>
        {label === "说话人" && <details className="library-secret" open={items.some(m => m.type === "diarization" && !m.downloaded) && !settings.huggingface_token_configured}>
          <summary>Hugging Face 授权{settings.huggingface_token_configured ? " · 已配置" : ""}</summary>
          <p className="form-note">首次下载 Community-1 前，请使用已接受该模型使用条款的账号创建读取令牌。</p>
          <form onSubmit={async e => {
            e.preventDefault();
            if (token.trim() && await save("huggingface_token", token.trim())) setToken("");
          }}>
            <input className="input-field" type="password" aria-label="Hugging Face 读取令牌" value={token}
              placeholder={settings.huggingface_token_configured ? "填写新令牌以更换" : "hf_…"} onChange={e => setToken(e.target.value)} autoComplete="off" />
            <button type="submit" className="toolbar-button" disabled={!token.trim()}>保存令牌</button>
          </form>
        </details>}
        {label === "词级对齐" && <p className="form-note">仅用于 WhisperX。指定模型后改为手动匹配，可在「语音识别」中恢复自动匹配。</p>}
      </section>;
    })}
    <label className="library-location">模型存储目录
      <input className="input-field" defaultValue={String(settings.whisper_model_dir || "")}
        placeholder="~/SubForge/models" onBlur={e => {
          const next = e.currentTarget.value.trim();
          if (next !== (settings.whisper_model_dir || "")) void save("whisper_model_dir", next);
        }} />
    </label>
  </div>;
}
