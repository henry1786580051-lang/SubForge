"use client";

import { useEffect } from "react";
import { useAppStore } from "../store/appStore";
import { useUiStore } from "../store/uiStore";

import { observeAppearance, type WindowColors } from "./appearance";
import { commitPending, documentDirty, saveDocument, sessionBridge } from "./documentSession";
import { filesApi, subtitlesApi } from "./api";
import { importSubtitleDocument } from "./documentOperations";
import type { SettingsView } from "../features/settings/catalog";

export type DesktopCapabilities = WindowColors & {
  commands?: boolean;
  preferences?: boolean;
  toolbar: boolean;
  liquid_glass?: boolean;
  native_sidebar?: boolean;
};
type DesktopApi = {
  get_desktop_state?: () => Promise<DesktopCapabilities>;
  sync_desktop_state?: (state: ReturnType<typeof desktopState>) => Promise<DesktopCapabilities>;
};

export function openSettings(tab?:SettingsView) {
  const ui = useUiStore.getState();
  const fallback = () => {
    if (tab) ui.setSettingsView(tab);
    useAppStore.getState().setActiveView("settings");
  };
  const native = sessionBridge();
  if (native?.open_preferences) {
    void native.open_preferences(tab || ui.settingsView).then(open => { if (!open) fallback(); },fallback);
  } else fallback();
}

async function openFromFinder(event:Event) {
  const path = (event as CustomEvent<string>).detail;
  const app = useAppStore.getState();
  if (app.isProcessing || app.documentLoading || app.subtitleSaving) {
    app.addToast("请等待当前任务完成后再打开文件","info"); return;
  }
  try {
    if (/\.(srt|vtt|ass)$/i.test(path)) {
      if (await importSubtitleDocument(() => subtitlesApi.load(path))) {
        app.setActiveView("workflow"); app.setStep("subtitle");
      }
    } else {
      const info = await filesApi.info(path);
      if (useAppStore.getState().isProcessing) return;
      app.setVideoFile(path); app.setFileInfo(info);
      app.setActiveView("workflow"); app.setStep("transcribe");
      void sessionBridge()?.opened_document?.(path).catch(()=>{});
    }
  } catch(e) { app.setError(e instanceof Error ? e.message : "文件打开失败"); }
}

export function desktopState(app = useAppStore.getState(), ui = useUiStore.getState()) {
  return {
    title: (app.subtitleFile || app.videoFile)?.split(/[\\/]/).pop() || "SubForge",
    status: app.taskStatus === "running" ? (app.taskMessage || "处理中") : app.taskStatus === "failed" ? "任务未完成" : app.taskStatus === "completed" ? "任务已完成" : app.backendOnline ? "字幕工作室 · 就绪" : "正在连接服务",
    appearance: ui.appearance,
    modified: !app.isProcessing && documentDirty(app),
    can_save: !!app.subtitleFile && !app.subtitleSaving && !app.documentLoading && !app.isProcessing,
    can_merge: app.selectedIds.size>1,
    can_undo: !!app.subtitleHistory.length && !app.isProcessing,
    can_redo: !!app.subtitleFuture.length && !app.isProcessing,
    text_input: typeof document !== "undefined" && !!document.activeElement?.matches("textarea, input, [contenteditable=true]"),
    compact: ui.compactRows,
    progress: Math.round(app.taskProgress || 0),
    can_export: !!app.subtitleFile && app.subtitles.length > 0 && !app.isProcessing,
    can_inspect: app.activeView === "workflow" && app.step !== "import",
    inspector_open: app.step === "subtitle" ? !!ui.subtitleInspector : ui.inspectorOpen,
    running: app.taskStatus === "running",
    sidebar_collapsed: app.sidebarCollapsed,
    navigation: app.activeView === "workflow" ? app.step : app.activeView,
  };
}

export function handleDesktopCommand(command: unknown, cancelTask: () => Promise<void>) {
  const app = useAppStore.getState();
  const ui = useUiStore.getState();
  if (typeof command !== "string") return;
  if (command.startsWith("navigate:") || command === "import") commitPending();
  if (command === "navigate:import" || command === "navigate:transcribe" || command === "navigate:subtitle") {
    app.setStep(command.slice(9) as "import" | "transcribe" | "subtitle");
    app.setActiveView("workflow");
    return;
  }
  switch (command) {
    case "navigate:settings": openSettings(); break;
    case "navigate:llm-logs": app.setActiveView("llm-logs"); break;
    case "help": openSettings("general"); break;
    case "save": case "save-as": void saveDocument(command==="save-as"); break;
    case "undo": app.undoSubtitleEdit(); break;
    case "redo": app.redoSubtitleEdit(); break;
    case "compact": ui.setCompactRows(!ui.compactRows); break;
    case "listen": case "edit": case "merge": case "delete":
    case "find": case "jump": case "replace": case "review": case "translate": case "split":
      if (!desktopState().can_export || typeof window === "undefined") break;
      app.setActiveView("workflow"); app.setStep("subtitle");
      requestAnimationFrame(()=>window.dispatchEvent(new CustomEvent("subforge:editor",{detail:command})));
      break;
    case "sidebar": app.toggleSidebar(); break;
    case "import": app.setActiveView("workflow"); app.setStep("import"); ui.requestOpen(); break;
    case "inspector":
      if (app.activeView !== "workflow") break;
      if (app.step === "subtitle") ui.setSubtitleInspector(ui.subtitleInspector ? null : "processing");
      if (app.step === "transcribe") ui.toggleInspector();
      break;
    case "export":
      if (!desktopState().can_export) break;
      app.setActiveView("workflow"); app.setStep("subtitle"); ui.requestExport(); break;
    case "cancel": if (app.taskStatus === "running") void cancelTask(); break;
  }
}

export function useDesktopChrome(cancelTask: () => Promise<void>) {
  useEffect(() => {
    let disposed = false;
    const colors = observeAppearance();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let previous = "";
    let connected = false;
    const api = () => (window as unknown as { pywebview?: { api?: DesktopApi } }).pywebview?.api;
    const apply = (caps: DesktopCapabilities) => {
      if (disposed) return;
      connected = caps.toolbar;
      useUiStore.getState().setNativeToolbar(caps.toolbar);
      const root = document.documentElement;
      root.dataset.nativeToolbar = String(caps.toolbar);
      root.dataset.nativeSidebar = String(!!caps.native_sidebar && caps.toolbar);
      colors.apply(caps);
    };
    const sync = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        if (!connected || disposed) return;
        const state = desktopState();
        const serialized = JSON.stringify(state);
        if (serialized === previous) return;
        previous = serialized;
        api()?.sync_desktop_state?.(state).then(apply).catch(() => { previous = ""; });
      }, 80);
    };
    const connect = () => {
      api()?.get_desktop_state?.().then((caps) => { apply(caps); if (caps.toolbar) { previous = ""; sync(); } }).catch(() => {});
    };
    const command = (event: Event) => handleDesktopCommand((event as CustomEvent).detail, cancelTask);
    const changed = (event: Event) => apply((event as CustomEvent<DesktopCapabilities>).detail);
    window.addEventListener("subforge:command", command);
    window.addEventListener("subforge:desktop", changed);
    window.addEventListener("pywebviewready", connect);
    const drag = (e: Event) => { document.documentElement.dataset.dragging = String(!!(e as CustomEvent).detail); };
    const error = (e: Event) => useAppStore.getState().setError((e as CustomEvent<string>).detail);
    const events: [string, (e:Event)=>void][] = [["focusin",sync],["focusout",sync],["subforge:file",openFromFinder],["subforge:drag",drag],["subforge:error",error]];
    for (const [key,cb] of events) window.addEventListener(key,cb);
    const unsubscribeApp = useAppStore.subscribe(sync);
    const unsubscribeUi = useUiStore.subscribe(sync);
    connect();
    // The first bridge-ready event can precede React hydration.
    const retry = window.setInterval(() => { if (!connected) connect(); }, 1500);
    return () => {
      disposed = true; clearTimeout(timer); clearInterval(retry);
      colors.stop();
      for (const [key,cb] of events) window.removeEventListener(key,cb);
      unsubscribeApp(); unsubscribeUi();
      window.removeEventListener("subforge:command", command);
      window.removeEventListener("subforge:desktop", changed);
      window.removeEventListener("pywebviewready", connect);
    };
  }, [cancelTask]);
}
