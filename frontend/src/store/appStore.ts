import { create } from "zustand";
import type { FileInfo, SubtitleSegment, TaskAttention } from "@/lib/api";
import { captureDocumentReview, type DocumentReview } from "../lib/subtitleReview";

export type WorkflowStep = "import" | "transcribe" | "subtitle";

export interface Toast {
  id: number;
  message: string;
  type: "success" | "error" | "info";
}
export type ActiveView = "workflow" | "settings" | "llm-logs";

interface AppState {
  // Current workflow step
  step: WorkflowStep;
  setStep: (step: WorkflowStep) => void;

  // Active view
  activeView: ActiveView;
  setActiveView: (view: ActiveView) => void;

  // Video file
  reviewMedia: string | null;
  videoFile: string | null;
  setVideoFile: (path: string | null) => void;
  fileInfo: FileInfo | null;
  setFileInfo: (info: FileInfo | null) => void;

  // Subtitle data
  subtitleFile: string | null;
  setSubtitleFile: (path: string | null) => void;
  subtitles: SubtitleSegment[];
  setSubtitles: (segments: SubtitleSegment[], result?: Record<string, unknown> | null,
    document?: { subtitleFile: string; reviewMedia?: string | null }) => void;
  previewOrigin: Pick<AppState, "subtitleFile" | "subtitles" | "subtitleHistory" |
    "subtitleFuture" | "documentReview" | "selectedIds"> | null;
  documentReview: DocumentReview;
  acknowledgeIssue: (key: string, fingerprint: string, acknowledged: boolean) => void;
  documentLoading: boolean;
  subtitleSaving: boolean;
  setPreviewSubtitles: (segments: SubtitleSegment[]) => void;
  savedSubtitles: SubtitleSegment[];
  subtitleDocumentRevision: number;
  draftChanged: boolean;
  recoveredDocument: boolean;
  markSubtitlesSaved: (segments: SubtitleSegment[], revision: number, path?: string) => void;
  subtitleHistory: SubtitleSegment[][];
  subtitleFuture: SubtitleSegment[][];
  commitSubtitles: (segments: SubtitleSegment[]) => void;
  undoSubtitleEdit: () => void;
  redoSubtitleEdit: () => void;
  updateSubtitle: (id: number, field: "text" | "translated", value: string) => void;
  selectedIds: Set<number>;
  toggleSelect: (id: number) => void;
  selectAll: () => void;
  deselectAll: () => void;

  // Current task
  currentTaskId: string | null;
  setCurrentTaskId: (id: string | null) => void;
  taskProgress: number;
  taskMessage: string;
  taskStatus: "idle" | "running" | "completed" | "failed";
  setTaskState: (progress: number, message: string, status: AppState["taskStatus"]) => void;
  taskAttention: TaskAttention | null;
  setTaskAttention: (attention: TaskAttention | null) => void;

  // Processing state
  isProcessing: boolean;
  setIsProcessing: (v: boolean) => void;

  // Config
  config: {
    transcribeModel: string;
    sourceLanguage: string;
    targetLanguage: string;
    translator: string;
    llmProvider: string;
    llmModel: string;
    needOptimize: boolean;
    needTranslate: boolean;
    needReflect: boolean;
    customPrompt: string;
    whisperModelSize: string;
    whisperxAlignmentStrategy: "auto" | "manual";
    whisperxAlignModel: string;
    whisperxBatchSize: number;
    whisperxSupported: boolean;
    detectAdditionalLanguages: boolean;
    enableAudioEnhancement: boolean;
    speakerDiarization: "off" | "two" | "auto" | "fixed";
    speakerCount: number;
  };
  setConfig: (config: Partial<AppState["config"]>) => void;
  configLoaded: boolean;
  setConfigLoaded: (loaded: boolean) => void;

  // Backend status
  backendOnline: boolean;
  setBackendOnline: (v: boolean) => void;

  // Sidebar
  sidebarCollapsed: boolean;
  toggleSidebar: () => void;

  // Error
  error: string | null;
  setError: (msg: string | null) => void;

  // Toast
  toasts: Toast[];
  _toastId: number;
  addToast: (msg: string, type?: "success" | "error" | "info") => void;
  removeToast: (id: number) => void;

  // FFmpeg status
  ffmpegOk: boolean;
  setFfmpegOk: (v: boolean) => void;

}

export const useAppStore = create<AppState>((set) => ({
  step: "import",
  setStep: (step) => set({ step }),

  activeView: "workflow",
  setActiveView: (view) => set({ activeView: view }),

  reviewMedia: null,
  videoFile: null,
  setVideoFile: (path) => set({ videoFile: path }),
  fileInfo: null,
  setFileInfo: (info) => set({ fileInfo: info }),

  subtitleFile: null,
  setSubtitleFile: (path) => set((state) => ({ subtitleFile: path, subtitleDocumentRevision: state.subtitleDocumentRevision + 1 })),
  subtitles: [],
  subtitleHistory: [],
  subtitleFuture: [],
  documentReview: captureDocumentReview(null, []),
  acknowledgeIssue: (key, fingerprint, acknowledged) => set((state) => {
    if (state.isProcessing || state.documentLoading) return state;
    const acknowledgements = { ...state.documentReview.acknowledgements };
    if (acknowledged) acknowledgements[key] = fingerprint;
    else delete acknowledgements[key];
    return { documentReview: { ...state.documentReview, acknowledgements } };
  }),
  documentLoading: false,
  subtitleSaving: false,
  previewOrigin: null,
  // A preview has no writable path. Restore the whole view on exit unless
  // setSubtitles commits a persisted result in one store transition.
  setPreviewSubtitles: (segments) => set((state) => ({
    previewOrigin: state.previewOrigin ?? {
      subtitleFile: state.subtitleFile, subtitles: state.subtitles, subtitleHistory: state.subtitleHistory,
      subtitleFuture: state.subtitleFuture, documentReview: state.documentReview, selectedIds: state.selectedIds,
    },
    subtitleFile: null, subtitles: segments, subtitleHistory: [], subtitleFuture: [],
    documentReview: captureDocumentReview(null, []), selectedIds: new Set(),
  })),
  savedSubtitles: [],
  subtitleDocumentRevision: 0,
  draftChanged: false, recoveredDocument: false,
  markSubtitlesSaved: (segments, revision, path) => set((state) => revision === state.subtitleDocumentRevision ? { savedSubtitles: segments, recoveredDocument: false, ...(path ? { subtitleFile: path } : {}) } : state),
  setSubtitles: (segments, result, document) => set((state) => ({ ...document, previewOrigin: null, subtitles: segments, savedSubtitles: segments, recoveredDocument: false, draftChanged: false, documentReview: captureDocumentReview(result, segments), subtitleDocumentRevision: state.subtitleDocumentRevision + 1, subtitleHistory: [], subtitleFuture: [], selectedIds: new Set() })),
  commitSubtitles: (segments) => set((state) => (state.isProcessing || state.documentLoading) ? state : ({
    subtitles: segments,
    subtitleHistory: [...state.subtitleHistory.slice(-29), state.subtitles],
    subtitleFuture: [],
    selectedIds: new Set(),
  })),
  undoSubtitleEdit: () => set((state) => !state.isProcessing && !state.documentLoading && state.subtitleHistory.length ? ({
    subtitles: state.subtitleHistory[state.subtitleHistory.length - 1],
    subtitleHistory: state.subtitleHistory.slice(0, -1),
    subtitleFuture: [state.subtitles, ...state.subtitleFuture].slice(0, 30),
    selectedIds: new Set(),
  }) : state),
  redoSubtitleEdit: () => set((state) => !state.isProcessing && !state.documentLoading && state.subtitleFuture.length ? ({
    subtitles: state.subtitleFuture[0],
    subtitleFuture: state.subtitleFuture.slice(1),
    subtitleHistory: [...state.subtitleHistory.slice(-29), state.subtitles],
    selectedIds: new Set(),
  }) : state),
  updateSubtitle: (id, field, value) =>
    set((state) => {
      if (state.isProcessing || state.documentLoading) return state;
      if (!state.subtitles.some((s) => s.id === id && s[field] !== value)) return state;
      return {
        subtitleHistory: [...state.subtitleHistory.slice(-29), state.subtitles],
        subtitleFuture: [],
        subtitles: state.subtitles.map((s) => s.id === id ? { ...s, [field]: value } : s),
      };
    }),
  selectedIds: new Set(),
  toggleSelect: (id) =>
    set((state) => {
      const next = new Set(state.selectedIds);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return { selectedIds: next };
    }),
  selectAll: () =>
    set((state) => ({
      selectedIds: new Set(state.subtitles.map((s) => s.id)),
    })),
  deselectAll: () => set({ selectedIds: new Set() }),

  currentTaskId: null,
  setCurrentTaskId: (id) => set({ currentTaskId: id }),
  taskProgress: 0,
  taskMessage: "",
  taskStatus: "idle",
  setTaskState: (progress, message, status) =>
    set({ taskProgress: progress, taskMessage: message, taskStatus: status }),
  taskAttention: null,
  setTaskAttention: (attention) => set({ taskAttention: attention }),

  isProcessing: false,
  setIsProcessing: (v) => set((state) => v ? { isProcessing: true } : {
    ...state.previewOrigin, previewOrigin: null, isProcessing: false,
  }),

  config: {
    transcribeModel: "",
    sourceLanguage: "auto",
    targetLanguage: "chinese",
    translator: "bing",
    llmProvider: "custom",
    llmModel: "",
    needOptimize: true,
    needTranslate: true,
    needReflect: false,
    customPrompt: "",
    whisperModelSize: "large-v3",
    whisperxAlignmentStrategy: "auto",
    whisperxAlignModel: "WAV2VEC2_ASR_LARGE_LV60K_960H",
    whisperxBatchSize: 8,
    whisperxSupported: false,
    detectAdditionalLanguages: false,
    enableAudioEnhancement: true,
    speakerDiarization: "off",
    speakerCount: 2,
  },
  setConfig: (partial) =>
    set((state) => ({ config: { ...state.config, ...partial } })),
  configLoaded: false,
  setConfigLoaded: (loaded) => set({ configLoaded: loaded }),

  backendOnline: false,
  setBackendOnline: (v) => set({ backendOnline: v }),

  sidebarCollapsed: false,
  toggleSidebar: () =>
    set((state) => ({ sidebarCollapsed: !state.sidebarCollapsed })),

  error: null,
  setError: (msg) => set({ error: msg }),

  toasts: [],
  _toastId: 0,
  addToast: (message, type = "info") =>
    set((state) => {
      const id = state._toastId + 1;
      setTimeout(() => {
        useAppStore.getState().removeToast(id);
      }, 4000);
      return { toasts: [...state.toasts, { id, message, type }], _toastId: id };
    }),
  removeToast: (id) =>
    set((state) => ({ toasts: state.toasts.filter((t) => t.id !== id) })),

  ffmpegOk: false,
  setFfmpegOk: (v) => set({ ffmpegOk: v }),
}));
