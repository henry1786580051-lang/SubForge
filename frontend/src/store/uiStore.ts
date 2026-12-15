"use client";
import type { SettingsView } from "@/features/settings/catalog";
export type ProcessingPreset = "split" | "translate" | "both" | "none" | null;
import { create } from "zustand";
function saveEditorPreference(key: string, value: string | number) {
  try { localStorage.setItem(`subforge.${key}`, String(value)); } catch { /* Optional view preferences. */ }
}
export const useUiStore = create<{
  settingsView: SettingsView;
  setSettingsView: (page: SettingsView) => void;
  preset: ProcessingPreset;
  setPreset: (preset: ProcessingPreset) => void;
  nativeToolbar: boolean;
  setNativeToolbar: (value: boolean) => void;
  exportRequested: boolean;
  requestExport: () => void;
  consumeExport: () => void;
  appearance: "system" | "light" | "dark";
  setAppearance: (value: "system" | "light" | "dark") => void;
  subtitleInspector: "review" | "processing" | null;
  setSubtitleInspector: (mode: "review" | "processing" | null) => void;
  inspectorOpen: boolean;
  toggleInspector: () => void;
  openRequested: boolean;
  requestOpen: () => void;
  consumeOpen: () => void;
  inspectorWidth: number;
  setInspectorWidth: (value: number) => void;
  sourceShare: number;
  setSourceShare: (value: number) => void;
  compactRows: boolean;
  setCompactRows: (value: boolean) => void;
}>((set) => ({
  settingsView: "general",
  setSettingsView: (settingsView) => set({ settingsView }),
  preset: null,
  setPreset: (preset) => set({ preset }),
  nativeToolbar: false,
  setNativeToolbar: (nativeToolbar) => set((state) => state.nativeToolbar === nativeToolbar ? state : { nativeToolbar }),
  exportRequested: false,
  requestExport: () => set({ exportRequested: true }),
  consumeExport: () => set({ exportRequested: false }),
  appearance: "system",
  setAppearance: (appearance) => set({ appearance }),
  subtitleInspector: null,
  setSubtitleInspector: (subtitleInspector) => set({ subtitleInspector, ...(subtitleInspector !== "processing" ? { preset: null } : {}) }),
  inspectorOpen: true,
  toggleInspector: () => set((s) => ({ inspectorOpen: !s.inspectorOpen })),
  openRequested: false,
  requestOpen: () => set({ openRequested: true }),
  consumeOpen: () => set({ openRequested: false }),
  inspectorWidth: 312,
  setInspectorWidth: (value) => { const width = Math.max(260, Math.min(440, value)); saveEditorPreference("inspectorWidth", width); set({ inspectorWidth: width }); },
  sourceShare: 50,
  setSourceShare: (value) => { const share = Math.max(25, Math.min(75, value)); saveEditorPreference("sourceShare", share); set({ sourceShare: share }); },
  compactRows: true,
  setCompactRows: (compactRows) => { saveEditorPreference("compactRows", compactRows ? 1 : 0); set({ compactRows }); },
}));
