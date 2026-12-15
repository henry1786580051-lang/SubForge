"use client";

import { WorkspaceGallery } from "@/components/WorkspaceGallery";
import { useDesktopChrome, openSettings } from "@/lib/desktopChrome";
import { Icon } from "@/components/Icon";
import { useUiStore } from "@/store/uiStore";
import { SETTINGS_VIEWS } from "@/features/settings/catalog";
import { sessionBridge, watchDocuments } from "@/lib/documentSession";
import { observeAppearance, type WindowColors } from "@/lib/appearance";
import { useEffect, useSyncExternalStore } from "react";
import { Sidebar } from "@/components/Sidebar";
import { SettingsPanel } from "@/components/SettingsPanel";
import { LlmLogsPanel } from "@/components/LlmLogsPanel";
import { ToastContainer } from "@/components/Toast";
import { WorkflowWorkspace } from "@/components/WorkflowWorkspace";
import { useTaskMonitor } from "@/lib/useTaskMonitor";
import { useAppStore } from "@/store/appStore";
import { healthApi, configApi } from "@/lib/api";

const subscribe = () => () => {};
const getMode = () => new URLSearchParams(window.location.search).has("preferences") ? "settings" : "main";

export default function Home() {
  const mode = useSyncExternalStore(subscribe, getMode, () => "boot");
  const appearance = useUiStore(s => s.appearance);
  useEffect(() => {
    try {
      const saved = localStorage.getItem("subforge.appearance");
      if (saved === "light" || saved === "dark") useUiStore.getState().setAppearance(saved);
      const width = Number(localStorage.getItem("subforge.inspectorWidth"));
      const share = Number(localStorage.getItem("subforge.sourceShare"));
      if (width >= 260 && width <= 440) useUiStore.getState().setInspectorWidth(width);
      if (share >= 25 && share <= 75) useUiStore.getState().setSourceShare(share);
      const compact = localStorage.getItem("subforge.compactRows");
      if (compact !== null) useUiStore.getState().setCompactRows(compact === "1");
    } catch { /* Appearance can still follow the system without storage access. */ }
  }, []);
  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const root = document.documentElement;
    let frame = 0;
    const apply = () => {
      const next = appearance === "system" ? (media.matches ? "dark" : "light") : appearance;
      if (root.dataset.appearance===next) return;
      // Hidden WKWebViews can suspend a color transition half way through a theme change.
      // Apply surface, foreground and control colors together for a full paint.
      root.dataset.switchingTheme = "true";
      root.dataset.appearance = next;
      cancelAnimationFrame(frame);
      frame=requestAnimationFrame(()=>{ frame=requestAnimationFrame(()=>{delete root.dataset.switchingTheme;}); });
    };
    apply();
    media.addEventListener("change", apply);
    return () => { media.removeEventListener("change", apply); cancelAnimationFrame(frame); delete root.dataset.switchingTheme; };
  }, [appearance]);
  if (mode === "boot") return null;
  return mode === "settings" ? <PreferencesWindow/> : <MainWorkspace/>;
}

function PreferencesWindow() {
  useEffect(()=>{
    const root = document.documentElement;
    root.dataset.preferences = "true";
    const colors = observeAppearance();
    const showTab = (tab: unknown) => {
      const view = SETTINGS_VIEWS.find(v=>v.id===tab);
      if (view) useUiStore.getState().setSettingsView(view.id);
    };
    showTab(new URLSearchParams(location.search).get("preferences"));
    const change = (e:Event) => showTab((e as CustomEvent).detail);
    const palette = (e:Event) => colors.apply((e as CustomEvent<WindowColors>).detail);
    const connect = () => {
      const api = sessionBridge() as {get_desktop_state?:()=>Promise<WindowColors>} | undefined;
      void api?.get_desktop_state?.().then(colors.apply).catch(()=>{});
    };
    const keyDown = (e:KeyboardEvent) => {
      if (e.key==="Escape" && !e.defaultPrevented && !e.isComposing && !(e.target instanceof HTMLElement && e.target.matches("input,textarea,select"))) void sessionBridge()?.close_preferences?.(false);
    };
    connect();
    window.addEventListener("pywebviewready",connect);
    window.addEventListener("subforge:desktop",palette);
    window.addEventListener("subforge:tab",change);
    window.addEventListener("keydown",keyDown);
    return ()=>{
      colors.stop(); delete root.dataset.preferences;
      window.removeEventListener("pywebviewready",connect);
      window.removeEventListener("subforge:desktop",palette);
      window.removeEventListener("subforge:tab",change);
      window.removeEventListener("keydown",keyDown);
    };
  },[]);
  return <main className="pref-window h-dvh overflow-hidden"><SettingsPanel/><ToastContainer/></main>;
}

function MainWorkspace() {
  const {
    step,
    videoFile,
    subtitleFile,
    activeView,
    backendOnline,
    setBackendOnline,
    setConfigLoaded,
    taskStatus,
    taskMessage,
    error,
    setError,
  } = useAppStore();
  const taskControls = useTaskMonitor();
  useDesktopChrome(taskControls.cancelTask);

  useEffect(watchDocuments, []);
  const { inspectorOpen, toggleInspector, nativeToolbar } = useUiStore();
  const filename = (subtitleFile || videoFile)?.split(/[\\/]/).pop();
  useEffect(() => {
    const keyDown = (event: KeyboardEvent) => {
      if (event.isComposing || !(event.metaKey || event.ctrlKey)) return;
      if (event.key === ",") { event.preventDefault(); openSettings(); }
      if (event.key.toLowerCase() === "o") {
        event.preventDefault();
        useAppStore.getState().setActiveView("workflow");
        useAppStore.getState().setStep("import");
        useUiStore.getState().requestOpen();
      }
    };
    window.addEventListener("keydown", keyDown);
    return () => window.removeEventListener("keydown", keyDown);
  }, []);

  useEffect(() => {
    const check = () => {
      healthApi
        .check()
        .then((data) => {
          setBackendOnline(true);
          useAppStore.getState().setFfmpegOk(data.ffmpeg && data.ffprobe);
        })
        .catch(() => setBackendOnline(false));
    };
    check();
    const interval = setInterval(check, 10000);
    return () => clearInterval(interval);
  }, [setBackendOnline]);

  // Load backend config on startup to sync with store
  useEffect(() => {
    const reload = () => configApi
      .get()
      .then((data: Record<string, unknown>) => {
        useAppStore.getState().setConfig({
          transcribeModel: (data.transcribe_model as string) || "whisper_cpp",
          sourceLanguage: (data.source_language as string) || "auto",
          targetLanguage: (data.target_language as string) || "chinese",
          translator: (data.translator as string) || "bing",
          llmProvider: (data.llm_provider as string) || "custom",
          llmModel: (data.llm_model as string) || "",
          needOptimize: (data.need_optimize as boolean) ?? true,
          needTranslate: (data.need_translate as boolean) ?? true,
          needReflect: (data.need_reflect as boolean) ?? false,
          customPrompt: (data.custom_prompt as string) || "",
          whisperModelSize: (data.whisper_model_size as string) || "large-v3",
          whisperxAlignmentStrategy:
            (data.whisperx_alignment_strategy as "auto" | "manual") || "auto",
          whisperxAlignModel:
            (data.whisperx_align_model as string) || "WAV2VEC2_ASR_LARGE_LV60K_960H",
          whisperxBatchSize: Number(data.whisperx_batch_size || 8),
          whisperxSupported: (data.whisperx_supported as boolean) ?? true,
          detectAdditionalLanguages:
            (data.detect_additional_languages as boolean) ?? false,
          enableAudioEnhancement: (data.enable_audio_enhancement as boolean) ?? true,
          speakerDiarization:
            (data.speaker_diarization as "off" | "two" | "auto" | "fixed") || "off",
          speakerCount: Number(data.speaker_count || 2),
        });
        setConfigLoaded(true);
      })
      .catch(() => {
        setConfigLoaded(false);
        useAppStore.getState().setError("无法读取转录配置，请确认后端服务正常");
      });
    const changed = (e: Event) => {
      const mode = (e as CustomEvent).detail;
      if (mode==="dark" || mode==="light" || mode==="system") {
        useUiStore.getState().setAppearance(mode);
        try { localStorage.setItem("subforge.appearance",mode); } catch { /* Session only. */ }
      } else void reload();
    };
    void reload();
    window.addEventListener("subforge:preferences",changed);
    return () => window.removeEventListener("subforge:preferences",changed);
  }, [setConfigLoaded]);

  return (
    <div className="app-shell flex h-dvh overflow-hidden">
      <Sidebar />
      <ToastContainer />

      <main className="app-main min-w-0 flex-1 flex flex-col overflow-hidden" aria-label="字幕工作室">
        {!nativeToolbar && <header className="app-toolbar glass-surface">
          <div className="flex min-w-0 items-center gap-3">
            <Icon icon="solar:document-text-linear" width={19} className="shrink-0 text-text-muted" />
            <span className="truncate text-[13px] font-medium" title={filename}>{filename || "未命名项目"}</span>
          </div>
          <div className="flex shrink-0 items-center gap-3">
            <span className="toolbar-status" role="status">
              <span className={`status-dot ${backendOnline ? "bg-emerald-500" : "bg-amber-500"}`} />
              {taskStatus === "running" ? (taskMessage || "处理中") : taskStatus === "failed" ? "任务未完成" : taskStatus === "completed" ? "任务已完成" : backendOnline ? "就绪" : "正在连接服务"}
            </span>
            {taskStatus === "running" && <button className="subtle-button" onClick={() => void taskControls.cancelTask()}>取消任务</button>}
            {activeView === "workflow" && step === "transcribe" && <button className="toolbar-button" onClick={toggleInspector} aria-pressed={inspectorOpen} title="显示或隐藏处理选项">
              <Icon icon="solar:sidebar-minimalistic-linear" width={18} />处理选项
            </button>}
          </div>
        </header>}

        {process.env.NODE_ENV === "development" && <WorkspaceGallery />}
        {error && <div className="workspace-error" role="alert">
          <div><strong>操作未完成</strong><p>{error}</p></div>
          <button type="button" aria-label="关闭错误提示" onClick={() => setError(null)}><Icon icon="solar:close-circle-linear" width={18} /></button>
        </div>}
        {/* Main content */}
        {activeView === "settings" ? (
          <div className="flex-1 overflow-hidden">
            <SettingsPanel />
          </div>
        ) : activeView === "llm-logs" ? (
          <div className="flex-1 overflow-hidden">
            <LlmLogsPanel />
          </div>
        ) : (
          <WorkflowWorkspace {...taskControls} />
        )}
      </main>
    </div>
  );
}
