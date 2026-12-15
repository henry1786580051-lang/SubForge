import { beforeEach, expect, it, vi } from "vitest";
import { desktopState, handleDesktopCommand } from "./desktopChrome";
import { useAppStore } from "../store/appStore";
import { useUiStore } from "../store/uiStore";

beforeEach(() => {
  useAppStore.setState(useAppStore.getInitialState());
  useUiStore.setState(useUiStore.getInitialState());
});

it("does not export an empty or processing document", () => {
  const cancel = vi.fn();
  handleDesktopCommand("export", cancel);
  expect(useUiStore.getState().exportRequested).toBe(false);
  useAppStore.setState({ subtitleFile: "/private/example.srt", subtitles: [{ id: 1, start: "0", end: "1", text: "Hello", translated: "你好" }], isProcessing: true });
  handleDesktopCommand("export", cancel);
  expect(useUiStore.getState().exportRequested).toBe(false);
  useAppStore.setState({ isProcessing: false, activeView: "settings" });
  handleDesktopCommand("export", cancel);
  expect(useAppStore.getState().step).toBe("subtitle");
  expect(useAppStore.getState().activeView).toBe("workflow");
  expect(useUiStore.getState().exportRequested).toBe(true);
  expect(desktopState().title).toBe("example.srt");
});

it("only cancels running tasks and ignores unknown commands", () => {
  const cancel = vi.fn().mockResolvedValue(undefined);
  handleDesktopCommand("cancel", cancel);
  handleDesktopCommand("execute", cancel);
  expect(cancel).not.toHaveBeenCalled();
  useAppStore.setState({ taskStatus: "running" });
  handleDesktopCommand("cancel", cancel);
  expect(cancel).toHaveBeenCalledOnce();
});

it("routes import from settings and keeps the inspector disabled on import", () => {
  useAppStore.setState({ activeView: "settings", step: "subtitle" });
  handleDesktopCommand("import", vi.fn());
  expect(useAppStore.getState().activeView).toBe("workflow");
  expect(useAppStore.getState().step).toBe("import");
  expect(useUiStore.getState().openRequested).toBe(true);
  handleDesktopCommand("inspector", vi.fn());
  expect(useUiStore.getState().inspectorOpen).toBe(true);
});

it("opens subtitle options on demand independently of the transcription inspector", () => {
  useAppStore.setState({ activeView: "workflow", step: "subtitle" });
  expect(desktopState().inspector_open).toBe(false);
  handleDesktopCommand("inspector", vi.fn());
  expect(useUiStore.getState().subtitleInspector).toBe("processing");
  useUiStore.getState().setSubtitleInspector("review");
  handleDesktopCommand("inspector", vi.fn());
  expect(desktopState().inspector_open).toBe(false);
  useAppStore.getState().setStep("transcribe");
  expect(desktopState().inspector_open).toBe(true);
});

it("synchronizes native navigation without opening files or losing the document", () => {
  useAppStore.setState({ subtitleFile: "/demo.srt", activeView: "settings" });
  for (const step of ["import", "transcribe", "subtitle"] as const) {
    handleDesktopCommand(`navigate:${step}`, vi.fn());
    expect(useAppStore.getState().step).toBe(step);
    expect(desktopState().navigation).toBe(step);
  }
  for (const view of ["settings", "llm-logs"] as const) {
    handleDesktopCommand(`navigate:${view}`, vi.fn());
    expect(desktopState().navigation).toBe(view);
  }
  handleDesktopCommand("navigate:execute", vi.fn());
  expect(desktopState().navigation).toBe("llm-logs");
  expect(useAppStore.getState().subtitleFile).toBe("/demo.srt");
  expect(useUiStore.getState().openRequested).toBe(false);
  handleDesktopCommand("sidebar", vi.fn());
  expect(desktopState().sidebar_collapsed).toBe(true);
});
