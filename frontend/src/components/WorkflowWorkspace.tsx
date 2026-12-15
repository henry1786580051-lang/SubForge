"use client";

import { Transcribe2Languages, Transcribe2Model, WhisperDownload } from "@/components/Transcribe2Model";

import { downloadLabel } from "@/lib/downloadProgress";
import type { TaskInfo } from "@/lib/api";
import { Panel, ToggleLine, TaskActionCard } from "@/components/WorkspaceControls";
import { openSettings } from "@/lib/desktopChrome";
import { sessionBridge } from "@/lib/documentSession";
import { importSubtitleDocument } from "@/lib/documentOperations";
import { modelPresentation } from "@/lib/modelPresentation";
import { InspectorDisclosure } from "@/components/InspectorDisclosure";
import { useUiStore } from "@/store/uiStore";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { MediaStack, MediaPreview } from "./MediaPreview";
import { Icon } from "@/components/Icon";
import { useAppStore, type WorkflowStep } from "@/store/appStore";
import {
  configApi,
  filesApi,
  openNativeFile,
  subtitlesApi,
  tasksApi,
  transcribeApi,
  type AsrModelInfo,
  type SubtitleSegment,
} from "@/lib/api";
import { formatDuration, formatSize } from "@/lib/format";
import type { TaskStarter } from "@/lib/useTaskMonitor";
import { SubtitleChecks } from "@/components/SubtitleChecks";
import { SubtitlePanel } from "@/components/SubtitlePanel";
import { useCueAudio } from "@/lib/useCueAudio";
import { buildReviewIssues, priorityOf, PRIORITIES } from "@/lib/subtitleReview";
import { SubtitleReviewPanel } from "@/components/SubtitleReviewPanel";
import { useResizeHandle } from "@/lib/useResizeHandle";
import {
  ASR_ENGINES,
  SOURCE_LANGUAGES,
  STEP_META,
  TARGET_LANGUAGES,
  TRANSLATORS,
} from "@/features/workflow/catalog";
import {
  analyzeSubtitleQuality,
  type QualityKey,
  QUALITY_LABELS,
} from "@/features/workflow/quality";
import { LLM_PROVIDERS } from "@/features/settings/catalog";

type AppConfig = ReturnType<typeof useAppStore.getState>["config"];

interface WorkflowWorkspaceProps {
  startTask: TaskStarter;
  cancelTask: () => Promise<void>;
}

export function WorkflowWorkspace({ startTask, cancelTask }: WorkflowWorkspaceProps) {
  const { step } = useAppStore();

  return (
    <main className="flex-1 min-h-0">
      {step === "import" && <ImportWorkspace />}
      {step === "transcribe" && (
        <TranscribeWorkspace startTask={startTask} cancelTask={cancelTask} />
      )}
      {step === "subtitle" && (
        <SubtitleWorkspace startTask={startTask} cancelTask={cancelTask} />
      )}
    </main>
  );
}

function ImportWorkspace() {
  const {
    fileInfo,
    setFileInfo,
    setVideoFile,
    subtitleFile,
    subtitles,
    videoFile,
  } = useAppStore();
  const [dragType, setDragType] = useState<"media" | "subtitle" | null>(null);
  const [uploading, setUploading] = useState<"media" | "subtitle" | null>(null);
  const mediaInputRef = useRef<HTMLInputElement>(null);
  const subtitleInputRef = useRef<HTMLInputElement>(null);

  const loadMedia = useCallback(
    async (file: File) => {
      setUploading("media");
      try {
        if (
          file.size > 1024 * 1024 * 1024 &&
          typeof window !== "undefined" &&
          "pywebview" in window
        ) {
          throw new Error("大于 1GB 的素材请使用“选择素材”按钮导入，避免在应用内复制整份文件");
        }
        const uploaded = await filesApi.upload(file);
        setVideoFile(uploaded.file_path);
        const info = await filesApi.info(uploaded.file_path);
        setFileInfo(info);
      } catch (err) {
        useAppStore
          .getState()
          .setError(err instanceof Error ? err.message : "素材导入失败");
      } finally {
        setUploading(null);
      }
    },
    [setFileInfo, setVideoFile]
  );

  const loadSubtitle = useCallback(
    async (file: File) => {
      setUploading("subtitle");
      try {
        await importSubtitleDocument(async () => {
          const uploaded = await filesApi.upload(file);
          return subtitlesApi.load(uploaded.file_path);
        });
      } catch (err) {
        useAppStore
          .getState()
          .setError(err instanceof Error ? err.message : "字幕导入失败");
      } finally {
        setUploading(null);
      }
    },
    []
  );

  const chooseMedia = useCallback(async (kind: "media" | "any" = "media") => {
    try {
      const selected = await openNativeFile(kind);
      if (!selected.available) {
        mediaInputRef.current?.click();
        return;
      }
      if (!selected.path) return;
      if (/\.(srt|vtt|ass)$/i.test(selected.path)) {
        setUploading("subtitle");
        await importSubtitleDocument(() => subtitlesApi.load(selected.path!));
        return;
      }
      setUploading("media");
      const info = await filesApi.info(selected.path);
      setVideoFile(selected.path);
      void sessionBridge()?.opened_document?.(selected.path).catch(()=>{});
      setFileInfo(info);
    } catch (err) {
      useAppStore
        .getState()
        .setError(err instanceof Error ? err.message : "素材导入失败");
    } finally {
      setUploading(null);
    }
  }, [setFileInfo, setVideoFile]);

  const chooseSubtitle = useCallback(async () => {
    try {
      const selected = await openNativeFile("subtitle");
      if (!selected.available) {
        subtitleInputRef.current?.click();
        return;
      }
      if (!selected.path) return;
      setUploading("subtitle");
      await importSubtitleDocument(() => subtitlesApi.load(selected.path!));
    } catch (err) {
      useAppStore
        .getState()
        .setError(err instanceof Error ? err.message : "字幕导入失败");
    } finally {
      setUploading(null);
    }
  }, []);

  const handleDrop = useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      const file = event.dataTransfer.files[0];
      setDragType(null);
      if (!file) return;
      if (/\.(srt|vtt|ass)$/i.test(file.name)) {
        void loadSubtitle(file);
      } else {
        void loadMedia(file);
      }
    },
    [loadMedia, loadSubtitle]
  );

  const openRequested = useUiStore((state) => state.openRequested);
  useEffect(() => {
    if (!openRequested) return;
    useUiStore.getState().consumeOpen();
    // This effect consumes an application command and opens the native file dialog.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void chooseMedia("any");
  }, [openRequested, chooseMedia]);

  return (
    <WorkspaceFrame meta={STEP_META.import}>
      <div className="import-workspace">
        <section className={`import-drop ${dragType ? "is-dragging" : ""}`}
          onDragOver={(event) => { event.preventDefault(); setDragType("media"); }}
          onDragLeave={() => setDragType(null)} onDrop={handleDrop} aria-busy={!!uploading}>
          <input ref={mediaInputRef} type="file" accept="video/*,audio/*" className="hidden" onChange={(event) => { const file = event.target.files?.[0]; if (file) void loadMedia(file); event.target.value = ""; }} />
          <input ref={subtitleInputRef} type="file" accept=".srt,.vtt,.ass" className="hidden" onChange={(event) => { const file = event.target.files?.[0]; if (file) void loadSubtitle(file); event.target.value = ""; }} />
          <MediaStack/>
          <h1 aria-live="polite">{uploading ? "正在读取文件…" : videoFile || subtitleFile ? "素材已准备好" : "导入素材"}</h1>
          <p className="import-description">将视频、音频或字幕拖到这里</p>
          <div className="flex flex-wrap justify-center gap-3 mt-7">
            <button className="primary-button" disabled={!!uploading} onClick={() => void chooseMedia()}><Icon icon="solar:folder-open-linear" width={18} />选择视频或音频 <kbd>⌘O</kbd></button>
            <button className="toolbar-button" disabled={!!uploading} onClick={() => void chooseSubtitle()}><Icon icon="solar:document-text-linear" width={18}/>导入已有字幕</button>
          </div>
          <p className="mt-5 text-[12px] text-text-muted">MP4、MOV、MP3、WAV · SRT、VTT、ASS</p>
        </section>
        {(videoFile || subtitleFile) && <div className="import-files">
          {videoFile && <div className="import-file-row"><Icon icon="solar:video-library-bold-duotone" width={24} className="text-accent shrink-0" /><div className="min-w-0 flex-1"><strong>{fileInfo?.filename || videoFile.split("/").pop()}</strong><p>{fileInfo ? `${formatDuration(fileInfo.duration)} · ${formatSize(fileInfo.size)} · ${fileInfo.audio_tracks.length} 条音轨` : "正在读取媒体信息"}</p></div><button className="toolbar-button" disabled={!fileInfo} onClick={() => useAppStore.getState().setStep("transcribe")}>前往转录<Icon icon="solar:arrow-right-linear" width={16} /></button></div>}
          {subtitleFile && <div className="import-file-row"><Icon icon="solar:document-text-linear" width={24} className="text-accent shrink-0" /><div className="min-w-0 flex-1"><strong>{subtitleFile.split("/").pop()}</strong><p>{subtitles.length} 条字幕 · 可直接编辑与翻译</p></div><button className="toolbar-button" onClick={() => useAppStore.getState().setStep("subtitle")}>打开字幕<Icon icon="solar:arrow-right-linear" width={16} /></button></div>}
        </div>}
      </div>
    </WorkspaceFrame>
  );
}

function TranscribeWorkspace({ startTask, cancelTask }: WorkflowWorkspaceProps) {
  const {
    config,
    configLoaded,
    fileInfo,
    isProcessing,
    setConfig,
    setError,
    setStep,
    subtitles,
    taskMessage,
    taskAttention,
    taskProgress,
    taskStatus,
    videoFile,
    currentTaskId,
    addToast,
  } = useAppStore();
  const [hardware, setHardware] = useState<{
    platform: string;
    arch: string;
  } | null>(null);
  const [models, setModels] = useState<AsrModelInfo[]>([]);
  const [downloadingModel, setDownloadingModel] = useState<string | null>(null);
  const downloadActive = useRef(false);
  const [downloadTask, setDownloadTask] = useState<TaskInfo | null>(null);
  const [downloadProgress, setDownloadProgress] = useState<Record<string, number | undefined>>({});
  const [resolvingAlignment, setResolvingAlignment] = useState(false);

  useEffect(() => {
    void transcribeApi.hardware().then(setHardware).catch(() => {});
    void transcribeApi.listModels().then(setModels).catch(() => setError("无法读取本地模型列表，请重新打开转录面板。"));
  }, [setError]);

  const refreshModels = useCallback(async () => {
    setModels(await transcribeApi.listModels());
  }, []);

  const saveConfig = useCallback(
    async (key: string, value: string | number | boolean) => {
      const map: Record<string, keyof AppConfig> = {
        transcribe_model: "transcribeModel",
        source_language: "sourceLanguage",
        whisper_model_size: "whisperModelSize",
        whisperx_alignment_strategy: "whisperxAlignmentStrategy",
        whisperx_align_model: "whisperxAlignModel",
        whisperx_batch_size: "whisperxBatchSize",
        detect_additional_languages: "detectAdditionalLanguages",
        enable_audio_enhancement: "enableAudioEnhancement",
        speaker_diarization: "speakerDiarization",
        speaker_count: "speakerCount",
      };
      const mapped = map[key];
      try {
        await configApi.update(key, value);
        if (mapped) setConfig({ [mapped]: value });
        if (key === "transcribe_model" || key === "whisper_model_size") await refreshModels();
        return true;
      } catch (err) {
        setError(err instanceof Error ? err.message : "配置保存失败");
        return false;
      }
    },
    [setConfig, setError, refreshModels]
  );

  const startTranscribe = useCallback(async () => {
    if (!configLoaded || !config.transcribeModel) {
      setError("转录配置仍在加载，请稍后重试");
      return;
    }
    if (!videoFile) {
      setError("请先导入视频或音频文件");
      setStep("import");
      return;
    }
    await startTask("transcribe", {
      file_path: videoFile,
      model: config.transcribeModel,
      language: config.sourceLanguage,
    });
  }, [config.sourceLanguage, config.transcribeModel, configLoaded, setError, setStep, startTask, videoFile]);

  useEffect(()=>{
    const refresh = (e:Event) => { if (!(e as CustomEvent).detail) void refreshModels(); };
    window.addEventListener("subforge:preferences",refresh);
    return () => window.removeEventListener("subforge:preferences",refresh);
  },[refreshModels]);
  const openModels = (tab:"models"|"asr") => openSettings(tab);
  const isTranscribe2 = config.transcribeModel === "transcribe2";
  const transcribe2 = models.find((model) => model.category === "transcribe2");
  const transcribe2Blocked = isTranscribe2 && (!transcribe2?.downloaded ||
    (config.sourceLanguage !== "auto" && !transcribe2.languages?.includes(config.sourceLanguage)));
  const currentModels = useMemo(() => {
    if (config.transcribeModel === "whisper_cpp" || config.transcribeModel === "faster_whisper") {
      return models.filter((model) => model.category === config.transcribeModel);
    }
    if (config.transcribeModel === "whisperx") {
      return models.filter(
        (model) => model.category === "whisperx" && ["mlx", "ctranslate2"].includes(model.type)
      );
    }
    return [];
  }, [config.transcribeModel, models]);

  const alignmentModels = useMemo(
    () => models.filter((model) => model.category === "whisperx" && model.type === "alignment"),
    [models]
  );
  const speakerModels = useMemo(
    () => models.filter(
      (model) => model.category === "whisperx" && ["diarization", "speaker_verification"].includes(model.type)
    ),
    [models]
  );
  const diarizationModels = useMemo(
    () => speakerModels.filter((model) => model.type === "diarization"),
    [speakerModels]
  );
  const diarizationReady =
    config.speakerDiarization === "off" ||
    diarizationModels.some((model) => model.downloaded);
  const selectedModel = currentModels.find(
    (model) => (model.value || model.id) === config.whisperModelSize || model.path === config.whisperModelSize
  ) ?? currentModels.find((model) => model.selected);
  const localWhisper = config.transcribeModel === "whisperx" &&
    (selectedModel?.type === "mlx" || (hardware?.platform === "Darwin" && hardware.arch === "arm64"));
  const whisperBlocked = config.transcribeModel === "whisperx" && (
    !selectedModel || (localWhisper && !selectedModel.downloaded)
  );
  const checking = !models.length;
  const multi = config.speakerDiarization !== "off";
  const verificationReady = speakerModels.some((m) => m.type === "speaker_verification" && m.downloaded);
  const speakerCaption = { off: "单人", two: "双人", auto: "自动区分", fixed: config.speakerCount + " 人" }[config.speakerDiarization];
  const selectedEngine = ASR_ENGINES.find((item) => item.id === config.transcribeModel)?.name;
  const availableWhisper = models.find((m) => m.category === "whisperx" && m.type === "mlx" && m.downloaded &&
    (m.value === config.whisperModelSize || m.path === config.whisperModelSize)) ??
    models.find((m) => m.category === "whisperx" && m.type === "mlx" && m.downloaded);
  const sourceCode = config.sourceLanguage.toLowerCase().split(/[-_]/)[0];
  const alignmentLanguage = sourceCode === "nb" ? "no" : sourceCode === "yue" ? "zh" : sourceCode;
  const alignValue = config.whisperxAlignModel.trim();
  const manualModel = alignmentModels.find((model) =>
    model.align_model === alignValue || model.id === alignValue ||
    (model.path && model.path.split("/").pop() === alignValue.split("/").pop() && model.source === "torchaudio")
  );
  const manualAlignment = config.whisperxAlignmentStrategy === "manual" && !!alignValue &&
    alignmentLanguage !== "auto" && !(manualModel?.language === "en" && alignmentLanguage !== "en");
  const selectedAlignModel = manualAlignment ? manualModel :
    alignmentModels.find((model) => model.language === alignmentLanguage);
  const whisperTiming = selectedAlignModel?.downloaded
    ? (selectedAlignModel.language_name || "指定模型") + "对齐"
    : alignmentLanguage === "auto" ? "自动匹配"
    : manualAlignment && !selectedAlignModel ? "自定义对齐"
    : localWhisper ? "Whisper 原生" : "按需对齐";
  const quality = useMemo(() => analyzeSubtitleQuality(subtitles), [subtitles]);

  const downloadModel = useCallback(async (modelId: string): Promise<boolean> => {
    if (downloadActive.current) return false;
    downloadActive.current = true;
    setDownloadingModel(modelId);
    setDownloadTask(null);
    setDownloadProgress((prev) => ({ ...prev, [modelId]: undefined }));
    try {
      const result = await transcribeApi.downloadModel(modelId);
      if (result.status === "already_exists") {
        await refreshModels();
        return true;
      }
      const downloadTaskId = result.task_id;
      if (downloadTaskId) {
        while (true) {
          await new Promise((resolve) => setTimeout(resolve, 1000));
          const task = await tasksApi.get(downloadTaskId);
          setDownloadTask(task);
          setDownloadProgress((prev) => ({ ...prev, [modelId]: task.download?.progress ?? undefined }));
          if (task.status === "completed") {
            await refreshModels();
            return true;
          }
          if (task.status === "failed" || task.status === "cancelled") {
            throw new Error(task.error || "模型下载失败");
          }
        }
      }
      return result.status === "completed";
    } catch (err) {
      setError(err instanceof Error ? err.message : "模型下载失败");
      return false;
    } finally {
      downloadActive.current = false;
      setDownloadingModel(null);
    }
  }, [setError, refreshModels]);

  const resolveAlignmentDecision = useCallback(async (action: "continue" | "ignore") => {
    if (!currentTaskId || resolvingAlignment) return;
    setResolvingAlignment(true);
    try {
      await transcribeApi.resolveAlignmentDecision(currentTaskId, action);
      addToast(
        action === "continue"
          ? "已保留该语种转录，并使用原生时间轴继续"
          : "已忽略缺少对齐模型的语种",
        "info"
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "无法继续转录任务");
    } finally {
      setResolvingAlignment(false);
    }
  }, [addToast, currentTaskId, resolvingAlignment, setError]);

  const downloadMissingAlignmentModels = useCallback(async () => {
    if (
      !currentTaskId ||
      resolvingAlignment ||
      taskAttention?.type !== "missing_alignment_models" ||
      !["auto", "hybrid"].includes(taskAttention.source_mode || "")
    ) return;
    setResolvingAlignment(true);
    try {
      for (const model of taskAttention.models) {
        const downloaded = await downloadModel(model.model_id);
        if (!downloaded) return;
      }
      await transcribeApi.resolveAlignmentDecision(currentTaskId, "retry");
      const refreshed = await transcribeApi.listModels();
      setModels(refreshed);
      addToast("对齐模型已就绪，正在继续生成词级时间轴", "success");
    } catch (err) {
      setError(err instanceof Error ? err.message : "模型下载完成后无法恢复任务");
    } finally {
      setResolvingAlignment(false);
    }
  }, [addToast, currentTaskId, downloadModel, resolvingAlignment, setError, taskAttention]);

  const missingAlignmentModels =
    taskAttention?.type === "missing_alignment_models" &&
    ["auto", "hybrid"].includes(taskAttention.source_mode || "")
      ? taskAttention.models
      : [];
  const hybridLanguageAttention = taskAttention?.source_mode === "hybrid";
  const canIgnoreMissingLanguages =
    missingAlignmentModels.length > 0 &&
    missingAlignmentModels.every((model) => model.ranges.length > 0);

  return (
    <WorkspaceFrame meta={STEP_META.transcribe}>
      <div className="workspace-layout">
        <section className="transcript-area">
          {!subtitles.length && !isProcessing ? (
            <div className="media-overview">
              <div className="media-symbol"><Icon icon={fileInfo?.video ? "solar:video-library-bold-duotone" : "solar:soundwave-linear"} width={35} /></div>
              <h2>{fileInfo?.filename || (videoFile ? "正在读取素材…" : "选择转录素材")}</h2>
              {fileInfo && <p>{[formatDuration(fileInfo.duration), formatSize(fileInfo.size), fileInfo.video && `${fileInfo.video.width} × ${fileInfo.video.height}`, fileInfo.audio_tracks[0]?.codec?.toUpperCase(), fileInfo.audio_tracks[0]?.channels === 2 ? "立体声" : fileInfo.audio_tracks[0]?.channels === 1 ? "单声道" : null].filter(Boolean).join("　·　")}</p>}
              {fileInfo?.audio_tracks.length && videoFile ? <MediaPreview key={videoFile} path={videoFile} seconds={fileInfo.duration} /> : null}
              <button className="inline-setting" onClick={() => setStep("import")}>{videoFile ? "更换素材" : "前往导入"}</button>
            </div>
          ) : <>

          <Panel
            title={subtitles.length ? `转录结果 · ${subtitles.length} 条` : "实时转录结果"}
            icon="solar:playlist-bold-duotone"
            fill
          >
            <LiveSubtitleList subtitles={subtitles} isLive={taskStatus === "running"} />
          </Panel>
          {!!subtitles.length && <Panel title="时间轴质量" icon="solar:shield-warning-bold-duotone">
            <SubtitleChecks quality={quality} processing={isProcessing} />
          </Panel>}
          </>}
        </section>

        <Inspector title="转录设置" description="" footer={
          <TaskActionCard
            title="转录任务"
            description={!configLoaded ? "正在读取设置…" : videoFile ? [selectedEngine, SOURCE_LANGUAGES.find(([id]) => id === config.sourceLanguage)?.[1], speakerCaption].filter(Boolean).join("  ·  ") : "请先导入素材"}
            primaryLabel={taskStatus === "running" ? "转录中" : "开始转录"}
            disabled={!videoFile || !configLoaded || !config.transcribeModel || transcribe2Blocked || whisperBlocked || isProcessing || !diarizationReady}
            progress={taskProgress}
            message={taskMessage}
            running={isProcessing}

            currentStage={taskMessage}
            onPrimary={startTranscribe}
            onCancel={cancelTask}
          />
        }>
      {downloadingModel && <div className="download-status" role="status">
        <strong>模型下载</strong><span>{downloadLabel(downloadTask)}</span>
      </div>}
          <div className="recording-form">
            <label className="inspector-field">识别引擎
              <select className="input-field" disabled={isProcessing} value={config.transcribeModel} onChange={(e) => void saveConfig("transcribe_model", e.target.value)}>
                {ASR_ENGINES.filter((e) => e.id !== "transcribe2" || transcribe2 || isTranscribe2).map((e) =>
                  <option value={e.id} key={e.id} disabled={e.id === "whisperx" && !config.whisperxSupported}>{e.name}</option>)}
              </select>
            </label>
            <label className="inspector-field">源语言
              <select disabled={isProcessing} value={config.sourceLanguage} className="input-field" onChange={(event) => void saveConfig("source_language", event.target.value)}>
                {isTranscribe2 ? <Transcribe2Languages model={transcribe2} value={config.sourceLanguage} /> :
                  SOURCE_LANGUAGES.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
              </select>
            </label>
          </div>
          <div className="voice-mode">
            <h3>说话人</h3>
              <div className="inspector-segments" role="group" aria-label="多人语音识别模式">
                <span aria-hidden="true" className="inspector-segment-selection" style={{ transform: `translateX(${["off", "two", "auto", "fixed"].indexOf(config.speakerDiarization) * 100}%)` }} />
                {([["off", "单人"], ["two", "双人"], ["auto", "自动"], ["fixed", "指定"]] as const).map(([value, label]) => (
                  <button
                    key={value} disabled={isProcessing}
                    onClick={() => void saveConfig("speaker_diarization", value)}
                    aria-pressed={config.speakerDiarization === value}
                    className="inspector-segment"
                  >
                    {label}
                  </button>
                ))}
              </div>

              {config.speakerDiarization === "auto" && (
                <p className="rounded-md bg-background px-3 py-2 text-[10px] leading-4 text-text-muted">
                  自动识别 1–10 位说话人
                </p>
              )}

              {config.speakerDiarization === "two" && (
                <p className="rounded-md bg-background px-3 py-2 text-[10px] leading-4 text-text-muted">
                  以两位主讲人为主，保留短暂的第三方声音。
                </p>
              )}

              {config.speakerDiarization === "fixed" && (
                <label className="flex items-center justify-between rounded-md border border-border bg-background px-3 py-2">
                  <span>
                    <span className="block text-[11px] font-semibold text-text-primary">说话人数</span>
                    <span className="mt-0.5 block text-[9px] text-text-muted">严格按指定人数聚类，适合人数确定且无插播的素材</span>
                  </span>
                  <input
                    type="number"
                    min={2}
                    max={10}
                    step={1}
                    value={config.speakerCount}
                    onChange={(event) => {
                      const count = Math.max(2, Math.min(10, Number(event.target.value) || 2));
                      void saveConfig("speaker_count", count);
                    }}
                    className="input-field h-9 w-20 text-center"
                    aria-label="说话人数"
                  />
                </label>
              )}

          </div>
          <div className="readiness" aria-label="本次转录能力">
            <div><h3>本次转录</h3><button className="inline-setting" onClick={() => openModels("models")}>管理模型<Icon icon="solar:alt-arrow-right-linear" width={13}/></button></div>
            {config.transcribeModel === "whisper_api"
              ? <button className="inline-setting" onClick={() => openModels("asr")}>配置云端识别服务</button>
              : <ReadinessLine label="识别模型" ready={!checking && !transcribe2Blocked && !whisperBlocked && !!(isTranscribe2 || selectedModel?.downloaded)}
                  value={checking ? "检查中" : transcribe2Blocked && transcribe2?.downloaded ? "语言不支持" : whisperBlocked && availableWhisper ? "所选模型未安装" : transcribe2Blocked || whisperBlocked ? "需要模型" : isTranscribe2 ? "已就绪" : selectedModel?.downloaded ? modelPresentation(selectedModel).title : "按需加载"} />}
            {config.transcribeModel === "whisperx" && !whisperBlocked && !checking &&
              <ReadinessLine label="逐词时间" value={whisperTiming} ready />}
            {isTranscribe2 && !transcribe2Blocked && !checking &&
              <ReadinessLine label="逐词时间" value="Transcribe 2 原生" ready />}
            {multi && <>
              <ReadinessLine label="说话人区分" value={checking ? "检查中" : diarizationReady ? "已就绪" : "需要模型"} ready={diarizationReady} />
              <ReadinessLine label="声纹复核" value={checking ? "检查中" : !diarizationReady ? "等待主模型" : verificationReady ? "ECAPA 已就绪" : "基础复核"} ready={diarizationReady} />
            </>}
            {isTranscribe2 && !transcribe2Blocked && ["en","auto"].includes(config.sourceLanguage) &&
              <ReadinessLine label={config.sourceLanguage === "auto" ? "英语漏词复核" : "漏词复核"} value={transcribe2?.reviewer_ready ? "Whisper large-v3" : "Transcribe 2"} ready />}
            {!diarizationReady && !checking && <button className="inline-setting" onClick={() => openModels("models")}>安装说话人模型</button>}
          </div>
          {isTranscribe2 && !transcribe2Blocked ? (
            <InspectorDisclosure title="高级设置">
              <button className="inline-setting" onClick={() => openModels("asr")}>语音识别设置</button>
              <p className="form-note">使用原始音轨和原生逐词时间。说话人区分由独立模型提供。</p>
            </InspectorDisclosure>
          ) : isTranscribe2 ? (
              <div className="space-y-2">
                <Transcribe2Model model={transcribe2} language={config.sourceLanguage} onRefresh={refreshModels} />
                {transcribe2Blocked && availableWhisper &&
                  <button className="text-[12px] text-accent" onClick={async () => {
                    if (availableWhisper.path !== config.whisperModelSize &&
                        !await saveConfig("whisper_model_size", availableWhisper.value || availableWhisper.id)) return;
                    await saveConfig("transcribe_model", "whisperx");
                  }}>使用已安装的 {modelPresentation(availableWhisper).title}</button>}
              </div>
          ) : config.transcribeModel !== "whisper_api" && (
            <>
              {whisperBlocked && availableWhisper &&
                <button className="inline-setting" onClick={() =>
                  void saveConfig("whisper_model_size", availableWhisper.value || availableWhisper.id)
                }>使用已安装的 {modelPresentation(availableWhisper).title}</button>}
              {localWhisper && selectedModel && !selectedModel.downloaded && selectedModel.downloadable &&
                <WhisperDownload model={selectedModel} onRefresh={refreshModels} />}
                  {whisperBlocked && transcribe2?.downloaded &&
                    (config.sourceLanguage === "auto" || transcribe2.languages?.includes(config.sourceLanguage)) &&
                    <button className="mt-2 text-[12px] text-accent" onClick={() => void saveConfig("transcribe_model", "transcribe2")}>
                      使用已安装的 Transcribe 2
                    </button>}
              <InspectorDisclosure title="高级设置">
                <button className="inline-setting" onClick={() => openModels("asr")}>语音识别设置</button>
                {config.transcribeModel === "whisperx" && (
                  <div>
                    <FieldLabel label="时间轴对齐" value={manualAlignment ? "手动指定" : "按源语言自动匹配"} />
                    <div className="mt-2 flex items-center justify-between gap-3 rounded-lg border border-border bg-background/70 p-3">
                      <div className="flex min-w-0 items-center gap-3">
                        <span className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-md ${
                          selectedAlignModel?.downloaded ? "bg-emerald-50 text-emerald-600" : "bg-accent-dim text-accent"
                        }`}>
                          <Icon icon="solar:align-bottom-linear" className="h-4 w-4" />
                        </span>
                        <div className="min-w-0">
                          <p className="text-[11px] font-semibold text-text-primary">
                            {manualAlignment
                              ? selectedAlignModel?.language_name || "手动指定模型"
                              : config.sourceLanguage === "auto"
                                ? "识别语言后自动匹配"
                                : selectedAlignModel?.language_name || "该语言暂无默认模型"}
                          </p>
                          <p className="mt-0.5 truncate text-[9px] text-text-muted">
                            {selectedAlignModel
                              ? `${selectedAlignModel.downloaded ? "本地已就绪" : "尚未下载"} · ${selectedAlignModel.align_model}`
                              : config.sourceLanguage === "auto"
                                ? "可以选择使用原生时间轴"
                                : manualAlignment ? alignValue : "当前语言没有推荐模型，可使用原生时间轴"}
                          </p>
                        </div>
                      </div>
                      {selectedAlignModel && !selectedAlignModel.downloaded && (
                        <button
                          onClick={() => void downloadModel(selectedAlignModel.id)}
                          disabled={downloadingModel === selectedAlignModel.id}
                          className="shrink-0 rounded-md bg-accent px-2.5 py-1.5 text-[10px] font-semibold text-white transition-colors hover:bg-accent-hover disabled:opacity-60"
                        >
                          {downloadingModel === selectedAlignModel.id
                            ? (downloadProgress[selectedAlignModel.id] == null ? "下载中" : `${downloadProgress[selectedAlignModel.id]}%`)
                            : "下载"}
                        </button>
                      )}
                    </div>
                  </div>
                )}

                <div className="inspector-form-rows">
                  <label className="inspector-field">
                    <span className="text-[11px] font-medium text-text-muted">批处理</span>
                    <select value={config.whisperxBatchSize}
                      onChange={(event) => void saveConfig("whisperx_batch_size", Number(event.target.value))}
                      className="input-field">
                      {Array.from({ length: 16 }, (_, index) => index + 1).map((size) => <option key={size} value={size}>{size}</option>)}
                    </select>
                  </label>
                </div>

                <ToggleLine
                  label="自动补录其他语言"
                  description={
                    config.sourceLanguage === "auto"
                      ? "自动语言模式已经包含多语言检测与按需对齐"
                      : hardware === null
                        ? "正在确认设备是否支持 MLX 多语言补录"
                      : hardware.platform !== "Darwin" || hardware.arch !== "arm64"
                        ? "当前仅支持 Apple Silicon 的 MLX Whisper"
                        : "保留所选主语言，并对稳定检测到的其他语言局部重识别"
                  }
                  checked={
                    config.sourceLanguage !== "auto" &&
                    hardware?.platform === "Darwin" &&
                    hardware.arch === "arm64" &&
                    config.detectAdditionalLanguages
                  }
                  disabled={
                    config.sourceLanguage === "auto" ||
                    hardware === null ||
                    hardware.platform !== "Darwin" ||
                    hardware.arch !== "arm64"
                  }
                  onChange={(value) => void saveConfig("detect_additional_languages", value)}
                />

                <ToggleLine
                  label="DeepFilterNet 音频增强"
                  description={
                    config.speakerDiarization === "off"
                      ? "适用于单人录音；多人模式会自动跳过"
                      : "多人模式已自动跳过，以保护所有说话人"
                  }
                  checked={
                    config.speakerDiarization === "off" && config.enableAudioEnhancement
                  }
                  disabled={config.speakerDiarization !== "off"}
                  onChange={(value) => void saveConfig("enable_audio_enhancement", value)}
                />
              </InspectorDisclosure>
            </>
          )}
          {missingAlignmentModels.length > 0 && (
            <section
              className="rounded-lg border border-amber-200 bg-amber-50 p-4"
              aria-live="polite"
              aria-label="缺少语言对齐模型"
            >
              <div className="flex items-start gap-3">
                <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-amber-100 text-amber-700">
                  <Icon icon="solar:download-minimalistic-bold-duotone" width={20} />
                </span>
                <div className="min-w-0 flex-1">
                  <h3 className="text-[13px] font-semibold text-amber-950">
                    {hybridLanguageAttention ? "主语言之外检测到新的语种" : "自动检测到新的语种"}
                  </h3>
                  <p className="mt-1 text-[10px] leading-4 text-amber-800">
                    {hybridLanguageAttention
                      ? "主语言转录已经保留。下载对应模型后，将只补录这些外语区间并生成词级时间轴。"
                      : "转录内容已经保留。下载对应的对齐模型可生成更准确的词级时间轴；直接继续将保留原生时间轴。"}
                  </p>
                </div>
              </div>

              <div className="mt-3 space-y-2">
                {missingAlignmentModels.map((model) => {
                  const confidence = Math.round(Math.max(0, Math.min(1, model.confidence)) * 100);
                  const ranges = model.ranges.slice(0, 3).map(
                    (range) => `${formatDuration(range.start)}–${formatDuration(range.end)}`
                  );
                  return (
                    <div
                      key={model.model_id}
                      className="rounded-md border border-amber-200 bg-white/75 px-3 py-2.5"
                    >
                      <div className="flex items-center justify-between gap-3">
                        <div className="min-w-0">
                          <p className="truncate text-[11px] font-semibold text-text-primary">
                            {model.language_name}
                            <span className="ml-1.5 font-normal text-text-muted">{model.language.toUpperCase()}</span>
                          </p>
                          <p className="mt-0.5 truncate text-[9px] text-text-muted">
                            {model.model_name} · {model.size || "大小未知"}
                          </p>
                        </div>
                        <span className="shrink-0 text-[10px] font-semibold text-amber-700">
                          {model.ranges.length > 0 && confidence > 0
                            ? `${confidence}%`
                            : "主要语言"}
                        </span>
                      </div>
                      <p className="mt-1.5 text-[9px] leading-4 text-text-muted">
                        {ranges.length > 0
                          ? `${ranges.join("、")}${model.ranges.length > ranges.length ? ` 等 ${model.ranges.length} 处` : ""}`
                          : "主要语言的完整时间轴对齐"}
                      </p>
                      {downloadingModel === model.model_id && (
                        <div className={`model-download-track${downloadProgress[model.model_id] == null ? " is-indeterminate" : ""}`}
                          role="progressbar" aria-label="对齐模型下载进度" aria-valuemin={0} aria-valuemax={100} aria-valuenow={downloadProgress[model.model_id]}>
                          <span style={{ width: downloadProgress[model.model_id] == null ? "35%" : `${downloadProgress[model.model_id]}%` }} />
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              <div className="mt-3 grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={resolvingAlignment}
                  onClick={() => void downloadMissingAlignmentModels()}
                  className="h-9 rounded-md bg-amber-700 px-3 text-[10px] font-semibold text-white transition-colors hover:bg-amber-800 disabled:cursor-wait disabled:opacity-60"
                >
                  {resolvingAlignment && downloadingModel ? "正在下载" : "下载并继续"}
                </button>
                <button
                  type="button"
                  disabled={resolvingAlignment}
                  onClick={() => void resolveAlignmentDecision("continue")}
                  className="h-9 rounded-md border border-amber-300 bg-white px-3 text-[10px] font-semibold text-amber-900 transition-colors hover:bg-amber-100 disabled:cursor-wait disabled:opacity-60"
                >
                  使用原生时间轴
                </button>
                {canIgnoreMissingLanguages && (
                  <button
                    type="button"
                    disabled={resolvingAlignment}
                    onClick={() => void resolveAlignmentDecision("ignore")}
                    className="col-span-2 h-8 text-[9px] font-medium text-text-muted transition-colors hover:text-amber-900 disabled:cursor-wait disabled:opacity-60"
                  >
                    忽略这些外语片段
                  </button>
                )}
              </div>
            </section>
          )}




        </Inspector>
      </div>
    </WorkspaceFrame>
  );
}

function SubtitleWorkspace({ startTask, cancelTask }: WorkflowWorkspaceProps) {
  const {
    config,
    isProcessing,
    setConfig,
    setError,
    setStep,
    subtitleFile,
    subtitles,
    taskMessage,
    taskProgress,
    taskStatus,
  } = useAppStore();
  const { subtitleInspector, setSubtitleInspector } = useUiStore();
  const audio = useCueAudio();
  const documentReview = useAppStore((state) => state.documentReview);
  useEffect(() => () => setSubtitleInspector(null), [subtitleFile, setSubtitleInspector]);
  const { preset, setPreset } = useUiStore();
  const split = preset ? preset === "split" || preset === "both" : config.needOptimize;
  const translate = preset ? preset === "translate" || preset === "both" : config.needTranslate;
  const showProcess = (next: "split" | "translate") => {
    if (subtitleInspector === "processing" && preset === next) { setSubtitleInspector(null); return; }
    setPreset(next);
    setSubtitleInspector("processing");
  };
  const [reviewKey, setReviewKey] = useState<string | null>(null);
  const [promptFocused, setPromptFocused] = useState(false);
  const [subtitleFocusRequest, setSubtitleFocusRequest] = useState<{
    id: number;
    token: number;
  } | null>(null);
  const promptTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const focusTokenRef = useRef(0);
  const quality = useMemo(() => analyzeSubtitleQuality(subtitles), [subtitles]);
  const llmProviderName = useMemo(
    () =>
      LLM_PROVIDERS.find((provider) => provider.id === config.llmProvider)?.name ||
      config.llmProvider,
    [config.llmProvider]
  );
  const issues = useMemo(() => {
    const all = buildReviewIssues(subtitles, quality, documentReview)
      .sort((a,b) => PRIORITIES.indexOf(priorityOf(a.kind)) - PRIORITIES.indexOf(priorityOf(b.kind)) || a.originalId - b.originalId);
    return all;
  }, [subtitles, quality, documentReview]);
  const pending = issues.filter((issue) => !issue.acknowledged);
  const urgent = pending.filter((issue) => priorityOf(issue.kind) !== "advice");
  const reviewIssue = subtitleInspector === "review" ? issues.find((issue) => issue.key === reviewKey) : undefined;
  const target = TARGET_LANGUAGES.find(([id]) => id === config.targetLanguage)?.[1] || config.targetLanguage;
  const service = config.translator === "llm" ? llmProviderName : TRANSLATORS.find(([id]) => id === config.translator)?.[1] || config.translator;
  const model = config.translator === "llm" ? config.llmModel || service : service;
  const processingLabel = config.needTranslate ? `${target} · ${model}` : config.needOptimize ? "仅优化断句" : "选择处理步骤";
  const [checkSelection, setCheckSelection] = useState<{ key: QualityKey; file: string | null } | null>(null);
  const activeCheck = checkSelection?.file === subtitleFile ? checkSelection?.key : null;
  const checkIds = activeCheck ? quality.ids[activeCheck] : null;
  const navigateCheck = (direction: number, key = activeCheck) => {
    if (!key || !quality.ids[key].length) return;
    const ids = quality.ids[key];
    const current = subtitleFocusRequest ? ids.indexOf(subtitleFocusRequest.id) : -1;
    const index = current < 0 ? 0 : (current + direction + ids.length) % ids.length;
    setSubtitleFocusRequest({ id: ids[index], token: ++focusTokenRef.current });
  };
  const focusIssue = (key: string | null) => {
    setReviewKey(key);
    setCheckSelection(null);
    const id = issues.find((issue) => issue.key === key)?.ids[0];
    setSubtitleFocusRequest(id === undefined ? null : { id, token: ++focusTokenRef.current });
  };
  const openReview = () => {
    if (subtitleInspector === "review") { setSubtitleInspector(null); return; }
    focusIssue(pending[0]?.key ?? null);
    setSubtitleInspector("review");
  };
  const selectCheck = (key: QualityKey) => {
    setSubtitleInspector(null);
    useAppStore.getState().deselectAll();
    setCheckSelection({ key, file: subtitleFile });
    const id = quality.ids[key][0];
    if (id !== undefined) setSubtitleFocusRequest({ id, token: ++focusTokenRef.current });
  };

  useEffect(
    () => () => {
      if (promptTimerRef.current) clearTimeout(promptTimerRef.current);
    },
    []
  );

  const saveConfig = useCallback(
    async (key: string, value: string | boolean) => {
      const map: Record<string, keyof AppConfig> = {
        target_language: "targetLanguage",
        translator: "translator",
        need_optimize: "needOptimize",
        need_translate: "needTranslate",
        need_reflect: "needReflect",
        custom_prompt: "customPrompt",
      };
      const mapped = map[key];
      try {
        await configApi.update(key, value);
        if (mapped) setConfig({ [mapped]: value });
      } catch (err) {
        setError(err instanceof Error ? err.message : "配置保存失败");
      }
    },
    [setConfig, setError]
  );

  const startSubtitle = useCallback(async () => {
    try { await configApi.flush(); }
    catch (err) { setError(err instanceof Error ? err.message : "配置保存失败"); return; }
    const { config, subtitleFile, videoFile, reviewMedia } = useAppStore.getState();
    if (!subtitleFile) {
      setError("请先导入或生成字幕文件");
      setStep("import");
      return;
    }
    await startTask("subtitle", {
      subtitle_file: subtitleFile,
      media_file: reviewMedia || videoFile || undefined,
      target_language: config.targetLanguage,
      translator: config.translator,
      llm_provider: config.llmProvider,
      llm_model: config.llmModel,
      need_optimize: split,
      need_translate: translate,
      need_reflect: translate && config.needReflect,
      custom_prompt: config.customPrompt,
    });
  }, [setError, setStep, startTask, split, translate]);

  return (
    <WorkspaceFrame meta={STEP_META.subtitle} compact>
      <div className="workspace-layout">
        <section className="min-h-0 overflow-hidden rounded-2xl border border-border bg-surface shadow-sm">
          <SubtitlePanel
            audio={audio} reviewIds={reviewIssue?.ids} reviewPriority={reviewIssue && priorityOf(reviewIssue.kind)}
            workspaceActions={!!subtitles.length && <div role="group" className="workflow-actions" aria-label="字幕处理">
              <button type="button" disabled={isProcessing} aria-expanded={subtitleInspector === "processing" && split && !translate} data-command="split" onClick={() => showProcess("split")}><Icon icon="solar:scissors-linear" width={16}/>断句</button>
              <button type="button" disabled={isProcessing} aria-expanded={subtitleInspector === "processing" && translate}
                title={`翻译设置 · ${processingLabel}`} data-command="translate" onClick={() => showProcess("translate")}><svg width="17" height="17" viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.55">
                  <path d="M2 5h10M7 2.4V5m3 0a15 15 0 0 1-7.5 9.5M4.2 8.4a14 14 0 0 0 5.4 5M10.5 17.4 14 8.7l3.5 8.7m-5.8-2.9h4.6"/>
                </svg>翻译</button>
              <button type="button" className="review-entry" data-command="review" aria-expanded={subtitleInspector === "review"} onClick={openReview}><Icon icon="solar:checklist-linear" width={16}/>
                审校{!!urgent.length && <span data-priority={priorityOf(urgent[0].kind)}>{urgent.length}</span>}
              </button>
            </div>}
            startTask={startTask}
            focusRequest={subtitleFocusRequest}
            checkFilter={activeCheck && !isProcessing ? {
              label: QUALITY_LABELS[activeCheck], ids: checkIds || [],
              reasons: quality.reasons[activeCheck],
              onPrevious: () => navigateCheck(-1), onNext: () => navigateCheck(1),
              onClear: () => { setCheckSelection(null); setSubtitleFocusRequest(null); },
            } : null}
          />
        </section>

        <Inspector subtitle title={subtitleInspector === "review" ? "字幕审校" : "处理选项"}
          description={subtitleInspector === "review" ? "" : "确认本次步骤后开始处理"}
          footer={subtitleInspector === "review" ? null :
          <TaskActionCard
            title="字幕处理任务"
            description={subtitleFile ? subtitleFile.split("/").pop() || subtitleFile : "请先导入或生成字幕"}
            primaryLabel={taskStatus === "running" ? "处理中" : translate ? (split ? "断句并翻译" : "开始翻译") : "开始断句"}
            disabled={!subtitleFile || isProcessing || (!split && !translate)}
            progress={taskProgress}
            message={taskMessage}
            running={isProcessing}

            currentStage={taskMessage}
            onPrimary={startSubtitle}
            onCancel={cancelTask}
          />
        }>
          {subtitleInspector === "review" ? <>
            <SubtitleReviewPanel audio={audio} issues={issues} selected={reviewKey} onChoose={focusIssue} startTask={startTask} />
            <InspectorDisclosure title="本地检查明细">
              <SubtitleChecks quality={quality} active={activeCheck} onSelect={selectCheck} processing={isProcessing} />
            </InspectorDisclosure>
          </> : <>
          <Panel title="处理步骤" icon="solar:magic-stick-3-bold-duotone">
            <div className="inspector-rows">
              <ToggleLine label="优化断句" description="按语义调整分段和字幕长度" checked={split} onChange={(value) => setPreset(value ? (translate ? "both" : "split") : (translate ? "translate" : "none"))} />
              <ToggleLine label="翻译" description="生成目标语言字幕" checked={translate} onChange={(value) => setPreset(value ? (split ? "both" : "translate") : (split ? "split" : "none"))} />
              <div>
                <ToggleLine
                  label="翻译复核"
                  description="完成初译后再次检查完整性和表达"
                  disabled={!translate}
                  checked={config.needReflect}
                  onChange={(value) => void saveConfig("need_reflect", value)}
                />
              </div>
            </div>
          </Panel>

          {preset && (split || translate) && (split !== config.needOptimize || translate !== config.needTranslate) &&
            <button className="inline-setting" onClick={async () => {
              try {
                await configApi.update("need_optimize", split);
                setConfig({ needOptimize: split });
                await configApi.update("need_translate", translate);
                setConfig({ needTranslate: translate });
                useAppStore.getState().addToast("已保存默认处理步骤", "success");
              } catch (error) { setError(error instanceof Error ? error.message : "默认步骤未保存"); }
            }}>将当前步骤设为默认</button>}
          <div className={`inspector-reveal ${translate ? "is-open" : ""}`} inert={!translate} aria-hidden={!translate}>
            <div className="inspector-reveal-content">
          <Panel title="翻译配置" icon="solar:chat-round-like-bold-duotone">
            <div className="inspector-rows">
              <label className="inspector-field">
                <span className="text-[11px] font-medium text-text-muted">目标语言</span>
                <select
                  value={config.targetLanguage}
                  onChange={(event) => void saveConfig("target_language", event.target.value)}
                  className="input-field"
                >
                  {TARGET_LANGUAGES.map(([id, label]) => (
                    <option key={id} value={id}>
                      {label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="inspector-field">
                <span className="text-[11px] font-medium text-text-muted">翻译服务</span>
                <select
                  value={config.translator}
                  onChange={(event) => void saveConfig("translator", event.target.value)}
                  className="input-field"
                >
                  {TRANSLATORS.map(([id, label]) => (
                    <option key={id} value={id}>
                      {label}
                    </option>
                  ))}
                </select>
              </label>
              <div className="inspector-field">
                <span className="text-[11px] font-medium text-text-muted">当前 LLM</span>
                <div className="inspector-current-model" title={config.llmModel}>
                  <strong>{llmProviderName}</strong>
                  <small>{config.llmModel || "未选择模型"}</small>
                </div>
              </div>

            </div>
          </Panel>

          <InspectorDisclosure title={<>翻译要求<span className="inspector-summary-value">{config.customPrompt.trim() ? "已自定义" : "默认"}</span></>}>
          <Panel title="翻译要求" icon="solar:pen-new-square-bold-duotone">
            <textarea
              value={config.customPrompt}
              onFocus={() => setPromptFocused(true)}
              onBlur={(event) => {
                setPromptFocused(false);
                void saveConfig("custom_prompt", event.target.value);
              }}
              onChange={(event) => {
                const value = event.target.value;
                setConfig({ customPrompt: value });
                if (promptTimerRef.current) clearTimeout(promptTimerRef.current);
                promptTimerRef.current = setTimeout(() => {
                  void configApi.update("custom_prompt", value);
                }, 700);
              }}
              placeholder="例如：保留汽车品牌、车型和技术名词；中文表达自然，不遗漏限定信息。"
              className={`h-28 w-full resize-none rounded-xl border bg-background p-3 text-[12px] leading-5 text-text-primary outline-none transition ${
                promptFocused ? "border-border-active shadow-[0_0_0_3px_rgba(37,99,235,0.08)]" : "border-border"
              }`}
            />
          </Panel>
          </InspectorDisclosure>

            </div>
          </div>

          </>}
        </Inspector>
      </div>
    </WorkspaceFrame>
  );
}

function Inspector({ children, title, footer, description = "修改后自动保存为后续任务默认值", subtitle = false }: { children: React.ReactNode; title: string; footer: React.ReactNode; description?: string; subtitle?: boolean }) {
  const { inspectorOpen, toggleInspector, subtitleInspector, setSubtitleInspector, inspectorWidth, setInspectorWidth } = useUiStore();
  const open = subtitle ? !!subtitleInspector : inspectorOpen;
  const resize = useResizeHandle();
  const panel = useRef<HTMLElement>(null);
  useEffect(() => {
    const aside = panel.current;
    const layout = aside?.parentElement;
    const editor = layout?.querySelector<HTMLElement>(":scope > section");
    if (!open || !subtitle || !aside || !layout || !editor) return;
    const opener = editor.querySelector<HTMLElement>(".workflow-actions [aria-expanded=true]");
    const adjust = () => {
      const floating = getComputedStyle(aside).position === "absolute";
      if (floating === editor.inert) return;
      editor.inert = floating;
      if (floating) {
        aside.setAttribute("role", "dialog");
        aside.setAttribute("aria-modal", "true");
        aside.querySelector<HTMLButtonElement>(".inspector-close")?.focus({ preventScroll: true });
      } else {
        aside.removeAttribute("role");
        aside.removeAttribute("aria-modal");
      }
    };
    const observer = new ResizeObserver(adjust);
    observer.observe(layout);
    adjust();
    const close = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !e.defaultPrevented && !e.isComposing && !(e.target instanceof HTMLElement && e.target.closest("textarea, input, select"))) {
        setSubtitleInspector(null);
        if (!editor.inert) opener?.focus();
      }
    };
    window.addEventListener("keydown", close);
    return () => {
      window.removeEventListener("keydown", close);
      observer.disconnect();
      if (editor.inert) {
        editor.inert = false;
        aside.removeAttribute("role");
        aside.removeAttribute("aria-modal");
        opener?.focus({ preventScroll: true });
      }
    };
  }, [open, subtitle, title, setSubtitleInspector]);
  useEffect(() => { if (open) panel.current?.querySelector(".inspector-scroll")?.scrollTo(0, 0); }, [open, title]);
  return <>
  {subtitle && open && <button tabIndex={-1} aria-label="关闭浮动侧栏" className="panel-scrim" onClick={() => setSubtitleInspector(null)} />}
  <aside ref={panel} className="workspace-inspector" inert={!open} aria-label={title}>
    <div className="inspector-resizer" role="separator" aria-label="调整侧栏宽度" aria-orientation="vertical" aria-valuemin={260} aria-valuemax={440} aria-valuenow={Math.round(inspectorWidth)} tabIndex={0}
      onClick={(event) => event.currentTarget.focus({ preventScroll: true })}
      onPointerDown={(event) => resize(event, (delta) => setInspectorWidth(inspectorWidth - delta))}
      onKeyDown={(event) => { if (event.key === "ArrowLeft" || event.key === "ArrowRight") { event.preventDefault(); setInspectorWidth(inspectorWidth + (event.key === "ArrowLeft" ? 12 : -12)); } }} />
    <header className="inspector-header">
      <div><h2>{title}</h2>{description && <p>{description}</p>}</div>
      <button type="button" className="inspector-close" onClick={() => { if (subtitle) setSubtitleInspector(null); else toggleInspector(); (document.querySelector<HTMLElement>('[aria-label="搜索字幕"]') || document.querySelector<HTMLElement>(".workspace-heading h1"))?.focus(); }} aria-label={"收起" + title} title={"收起" + title}><Icon icon="solar:alt-arrow-right-linear" width={16} /></button>
    </header>
    <div className="inspector-scroll">{children}</div>
    {footer && <footer className="inspector-footer">{footer}</footer>}
  </aside></>;
}

function WorkspaceFrame({ children, meta, compact = false }: { children: React.ReactNode; meta: (typeof STEP_META)[WorkflowStep]; compact?: boolean }) {
  const inspectorOpen = useUiStore((state) => compact ? !!state.subtitleInspector : state.inspectorOpen);
  const inspectorWidth = useUiStore((state) => state.inspectorWidth);
  return <div style={{ "--inspector-width": `${inspectorWidth}px` } as React.CSSProperties} className={`workspace-frame ${compact ? "subtitle-workspace" : ""} ${inspectorOpen ? "" : "inspector-hidden"}`}>
    {meta !== STEP_META.import && <div className="workspace-heading"><h1 tabIndex={-1}>{meta.title}</h1><p>{meta.description}</p></div>}
    <div className="min-h-0 flex-1 workspace-content">{children}</div>
  </div>;
}

function EmptyState({
  icon,
  minHeight = "min-h-[140px]",
  title,
}: {
  icon: string;
  minHeight?: string;
  title: string;
}) {
  return (
    <div className={`flex h-full ${minHeight} flex-col items-center justify-center rounded-xl border border-dashed border-border bg-background/70 p-6 text-center`}>
      <Icon icon={icon} width={28} className="text-text-muted" />
      <p className="mt-2 text-[12px] text-text-muted">{title}</p>
    </div>
  );
}

function FieldLabel({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-3">
      <span className="text-[11px] font-semibold text-text-secondary">{label}</span>
      <span className="shrink-0 rounded-md bg-background px-2 py-1 text-[10px] font-medium text-text-muted">{value}</span>
    </div>
  );
}

function ReadinessLine({ label, ready, value }: { label: string; ready: boolean; value: string }) {
  return <div className="readiness-line" data-ready={ready}>
    <Icon icon={ready ? "solar:check-circle-linear" : "solar:info-circle-linear"} width={16} />
    <span>{label}</span><strong>{value}</strong>
  </div>;
}

function LiveSubtitleList({
  isLive = false,
  subtitles,
}: {
  isLive?: boolean;
  subtitles: SubtitleSegment[];
}) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const followTailRef = useRef(true);

  useEffect(() => {
    const container = scrollRef.current;
    if (!container || !followTailRef.current) return;
    container.scrollTop = container.scrollHeight;
  }, [subtitles.length]);

  if (!subtitles.length) {
    return <EmptyState icon="solar:playlist-bold-duotone" title="转录开始后会显示实时字幕" />;
  }
  return (
    <div
      ref={scrollRef}
      className="h-full min-h-0 overflow-auto pr-1"
      onScroll={(event) => {
        const target = event.currentTarget;
        followTailRef.current = target.scrollHeight - target.scrollTop - target.clientHeight < 80;
      }}
    >
      <div className="space-y-2">
        {subtitles.map((sub) => (
          <div key={sub.id} className="rounded-xl border border-border bg-background p-3">
            <div className="mb-1 flex items-center gap-2 font-mono text-[10px] text-text-muted">
              <span>{String(sub.id).padStart(3, "0")}</span>
              <span>{sub.start}</span>
              <span>→</span>
              <span>{sub.end}</span>
            </div>
            <div className="flex items-start gap-2">
              {sub.speaker && (
                <span className="mt-0.5 shrink-0 rounded bg-accent-dim px-1.5 py-0.5 font-mono text-[10px] font-semibold text-accent">
                  {sub.speaker.match(/(\d+)\s*$/)?.[1]
                    ? `S${sub.speaker.match(/(\d+)\s*$/)?.[1]}`
                    : sub.speaker}
                </span>
              )}
              <p className="text-[12px] leading-5 text-text-primary">{sub.text}</p>
            </div>
          </div>
        ))}
        {isLive && (
          <div className="flex h-9 items-center justify-center gap-2 text-[11px] text-text-muted">
            <span className="h-1.5 w-1.5 rounded-full bg-accent animate-pulse" />
            正在接收转录结果
          </div>
        )}
      </div>
    </div>
  );
}
