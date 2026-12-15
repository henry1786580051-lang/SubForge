import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { SubtitleFile, SubtitleSegment, TaskInfo } from "./api";

// Exercise the hook's transport callbacks without mounting a browser or opening
// a real backend connection. Effects are installed in the same order as React.
const harness = vi.hoisted(() => ({
  effects: [] as Array<() => void | (() => void)>,
  refs: [] as Array<{ current: unknown }>,
  store: {
    reviewMedia: null as string | null,
    subtitleFile: null as string | null,
    previous: null as SubtitleSegment[] | null,
    currentTaskId: "task-1" as string | null,
    subtitles: [] as SubtitleSegment[],
    savedSubtitles: [] as SubtitleSegment[],
    config: { transcribeModel: "whisper_cpp", sourceLanguage: "auto" },
    documentLoading: false, subtitleSaving: false,
    subtitleDocumentRevision: 1,
    status: "idle",
    taskStatus: "idle", isProcessing: false,
    setCurrentTaskId: vi.fn(), setTaskState: vi.fn(), setTaskAttention: vi.fn(),
    setSubtitleFile: vi.fn(), setSubtitles: vi.fn(), commitSubtitles: vi.fn(), setPreviewSubtitles: vi.fn(), setError: vi.fn(), setIsProcessing: vi.fn(),
  },
  flush: vi.fn(), load: vi.fn(), getTask: vi.fn(), cancel: vi.fn(), start: vi.fn(), repair: vi.fn(),
}));

vi.mock("react", () => ({
  useRef: (current: unknown) => {
    const ref = { current };
    harness.refs.push(ref);
    return ref;
  },
  useEffect: (effect: () => void | (() => void)) => harness.effects.push(effect),
  useCallback: (callback: unknown) => callback,
}));
vi.mock("@/store/appStore", () => ({
  useAppStore: Object.assign(() => harness.store, { getState: () => harness.store, setState: (patch: object) => Object.assign(harness.store, patch) }),
}));
vi.mock("@/lib/api", () => ({
  API_BASE: "http://localhost:8000",
  configApi: { flush: harness.flush },
  tasksApi: { get: harness.getTask, cancel: harness.cancel },
  subtitlesApi: { load: harness.load, repair: harness.repair },
  transcribeApi: { start: harness.start }, subtitleApi: { start: harness.start },
}));
vi.mock("@/lib/taskPreview", async () => import("./taskPreview"));

import { useTaskMonitor } from "./useTaskMonitor";
import { hasUnsavedSubtitles } from "./subtitleEdits";

const segment = (text: string): SubtitleSegment => ({
  id: 1, start: "00:00:00.000", end: "00:00:01.000", text, translated: "",
});
const task = (patch: Partial<TaskInfo> = {}): TaskInfo => ({
  id: harness.store.currentTaskId!, type: "subtitle", status: "running", progress: 50,
  message: "working", ...patch,
});
function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((done, fail) => { resolve = done; reject = fail; });
  return { promise, resolve, reject };
}
const subtitleFile = (text: string): SubtitleFile => ({
  file_path: "/tmp/file.srt", format: "srt", count: 1, segments: [segment(text)],
});

const sockets: TestWebSocket[] = [];
class TestWebSocket {
  static OPEN = 1;
  readyState = TestWebSocket.OPEN;
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;
  send = vi.fn();
  close = vi.fn();
  constructor() { sockets.push(this); }
}

describe("useTaskMonitor ordering", () => {
  let dispatch: (update: TaskInfo) => void;
  let cleanup: Array<() => void>;
  let controls: ReturnType<typeof useTaskMonitor>;
  beforeEach(() => {
    vi.useFakeTimers();
    vi.clearAllMocks();
    harness.flush.mockReset();
    harness.flush.mockResolvedValue(undefined);
    harness.store.reviewMedia = null;
    harness.store.subtitleFile = null;
    harness.store.previous = null;
    harness.store.documentLoading = false;
    harness.store.subtitleSaving = false;
    harness.store.setPreviewSubtitles.mockImplementation((segments) => {
      harness.store.previous ??= harness.store.subtitles;
      harness.store.subtitles = segments;
    });
    harness.load.mockReset();
    harness.getTask.mockReset();
    harness.cancel.mockReset();
    harness.start.mockReset();
    harness.effects.length = 0;
    harness.refs.length = 0;
    sockets.length = 0;
    vi.stubGlobal("WebSocket", TestWebSocket);
    harness.store.currentTaskId = "task-1";
    harness.store.subtitles = [];
    harness.store.savedSubtitles = [];
    harness.store.status = "idle";
    harness.store.taskStatus = "idle";
    harness.store.isProcessing = false;
    harness.store.setCurrentTaskId.mockImplementation((id) => { harness.store.currentTaskId = id; });
    harness.store.setIsProcessing.mockImplementation((value) => {
      if (!value && harness.store.previous) {
        harness.store.subtitles = harness.store.previous;
        harness.store.previous = null;
      }
      harness.store.isProcessing = value;
    });
    harness.store.setSubtitles.mockImplementation((segments, _result, document) => {
      Object.assign(harness.store, document, { subtitles: segments, savedSubtitles: segments, previous: null });
    });
    harness.store.commitSubtitles.mockImplementation((segments) => { harness.store.subtitles = segments; });
    harness.store.subtitleDocumentRevision = 1;
    harness.repair.mockReset();
    harness.store.setTaskState.mockImplementation((_progress, _message, status) => {
      harness.store.status = status; harness.store.taskStatus = status;
    });
    controls = useTaskMonitor();
    cleanup = harness.effects.map((effect) => effect()).filter((result): result is () => void => typeof result === "function");
    dispatch = harness.refs.find((ref) => typeof ref.current === "function")!.current as typeof dispatch;
  });
  afterEach(() => {
    cleanup.forEach((effect) => effect());
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it.each(["transcribe", "subtitle"] as const)("blocks %s without losing unsaved edits", async (type) => {
    harness.store.subtitles = [segment("unsaved correction")];
    const before = harness.store.subtitles;
    await controls.startTask(type, { file_path: "/tmp/video.mp4", subtitle_file: "/tmp/file.srt" });
    expect(harness.start).not.toHaveBeenCalled();
    expect(harness.flush).not.toHaveBeenCalled();
    expect(harness.store.currentTaskId).toBe("task-1");
    expect(harness.store.subtitles).toBe(before);
    expect(harness.store.setSubtitles).not.toHaveBeenCalled();
    expect(harness.store.setPreviewSubtitles).not.toHaveBeenCalled();
    expect(harness.store.setError).toHaveBeenCalledWith(expect.stringContaining("请先保存"));
    expect(harness.store.isProcessing).toBe(false);
  });

  it.each(["transcribe", "subtitle"] as const)("allows %s after the edited document is saved", async (type) => {
    harness.store.subtitles = [segment("saved correction")];
    harness.store.savedSubtitles = harness.store.subtitles;
    harness.start.mockResolvedValue({ task_id: "new-task" });
    await controls.startTask(type, { file_path: "/tmp/video.mp4", subtitle_file: "/tmp/file.srt" });
    expect(harness.flush).toHaveBeenCalledOnce();
    expect(harness.start).toHaveBeenCalledOnce();
    expect(harness.store.currentTaskId).toBe("new-task");
  });

  it("allows transcription when undo has restored saved contents with a new array", async () => {
    harness.store.subtitles = [segment("original")];
    harness.store.savedSubtitles = [segment("original")];
    harness.start.mockResolvedValue({ task_id: "new-task" });
    await controls.startTask("transcribe", { file_path: "/tmp/video.mp4" });
    expect(harness.start).toHaveBeenCalledOnce();
    expect(harness.store.currentTaskId).toBe("new-task");
  });

  it("repairs a current unsaved snapshot without replacing the whole document or marking it saved", async () => {
    const before = segment("current source");
    harness.store.subtitles = [before, { ...before, id: 2, text: "untouched neighbour" }];
    harness.store.savedSubtitles = [segment("saved source")];
    harness.repair.mockResolvedValue({ task_id: "repair" });
    await controls.startTask("subtitle-review", { segments: [before], subtitle_file: "/tmp/file.srt" });
    dispatch(task({ type: "subtitle-review", status: "completed", result: { repaired_segments: [{ ...before, translated: "已修复" }] } }));
    expect(harness.repair).toHaveBeenCalledOnce();
    expect(harness.store.subtitles).toHaveLength(2);
    expect(harness.store.subtitles[0].translated).toBe("已修复");
    expect(harness.store.subtitles[1].text).toBe("untouched neighbour");
    expect(hasUnsavedSubtitles(harness.store)).toBe(true);
    expect(harness.store.setSubtitles).not.toHaveBeenCalled();
  });

  it.each(["edited", "reopened"])("discards a local repair when the document was %s", async (change) => {
    const before = segment("source");
    harness.store.subtitles = [before];
    harness.store.savedSubtitles = [before];
    harness.repair.mockResolvedValue({ task_id: "repair" });
    await controls.startTask("subtitle-review", { segments: [before] });
    if (change === "edited") harness.store.subtitles = [{ ...before, translated: "人工修改" }];
    else harness.store.subtitleDocumentRevision++;
    dispatch(task({ type: "subtitle-review", status: "completed", result: { repaired_segments: [{ ...before, translated: "旧请求结果" }] } }));
    expect(harness.store.commitSubtitles).not.toHaveBeenCalled();
    expect(harness.store.setError).toHaveBeenCalledWith(expect.stringContaining("未写入"));
  });
  it("does not create an undo step for a valid unchanged local review", async () => {
    const before = { ...segment("source"), translated: "已有译文" };
    harness.store.subtitles = [before];
    harness.store.savedSubtitles = [before];
    harness.repair.mockResolvedValue({ task_id: "repair" });
    await controls.startTask("subtitle-review", { segments: [before] });
    dispatch(task({ type: "subtitle-review", status: "completed", result: { repaired_segments: [before] } }));
    expect(harness.store.commitSubtitles).not.toHaveBeenCalled();
    expect(harness.store.setTaskState).toHaveBeenCalledWith(100, expect.stringContaining("无需修改"), "completed");
  });

  it("forwards structured task review metadata with the matching final document", () => {
    const result = { subtitle_file: "/tmp/final.srt", segments: [segment("final")], quality_review: { structure: { status: "needs_review", unresolved_boundaries: [1] } } };
    dispatch(task({ status: "completed", result }));
    expect(harness.store.setSubtitles).toHaveBeenCalledWith(result.segments, result, { subtitleFile: "/tmp/final.srt" });
  });

  it("restores the persisted input after cancellation", async () => {
    harness.store.subtitles = [segment("original")];
    harness.store.savedSubtitles = harness.store.subtitles;
    dispatch(task({ preview_revision: 1, preview_segments: [segment("partial")] }));
    await controls.cancelTask();
    expect(harness.store.subtitles).toEqual([segment("original")]);
    expect(hasUnsavedSubtitles(harness.store)).toBe(false);
  });

  it.each(["transcribe", "subtitle"] as const)("can translate saved %s recovery delivered with its preview", async (type) => {
    dispatch(task({ type, preview_revision: 1, preview_segments: [segment("partial")] }));
    dispatch(task({ type, status: "failed", preview_revision: 2,
      preview_segments: [segment("saved recovery")], error: "needs review",
      result: { recovery_file: "/tmp/recovery.srt", segments: [segment("saved recovery")] },
    }));
    expect(harness.store.subtitles).toEqual([segment("saved recovery")]);
    expect(hasUnsavedSubtitles(harness.store)).toBe(false);
    harness.start.mockResolvedValue({ task_id: "translation" });
    await controls.startTask("subtitle", { subtitle_file: "/tmp/recovery.srt" });
    expect(harness.start).toHaveBeenCalledWith({ subtitle_file: "/tmp/recovery.srt" });
  });

  it("establishes the saved baseline from a recovery snapshot without result segments", () => {
    dispatch(task({ status: "failed", preview_revision: 2, preview_segments: [segment("recovery")],
      result: { recovery_file: "/tmp/recovery.srt" },
    }));
    expect(harness.store.subtitles).toEqual([segment("recovery")]);
    expect(hasUnsavedSubtitles(harness.store)).toBe(false);
    expect(harness.load).not.toHaveBeenCalled();
  });

  it("discards a failed preview without a recovery file", () => {
    dispatch(task({ status: "failed", preview_revision: 2, preview_segments: [segment("unsaved partial")] }));
    expect(harness.store.subtitles).toEqual([]);
    expect(hasUnsavedSubtitles(harness.store)).toBe(false);
  });

  it.each(["completed", "failed"] as const)("links the correct source for %s transcription", async status => {
    harness.start.mockResolvedValue({ task_id: "task-1" });
    await controls.startTask("transcribe", { file_path: "/tmp/two.mp3" });
    dispatch(task({ type: "transcribe", status, result: {
      ...(status === "completed" ? { subtitle_file: "/tmp/two.srt" } : { recovery_file: "/tmp/recovery.srt" }),
      segments: [segment("preview")],
    } }));
    expect(harness.store.reviewMedia).toBe("/tmp/two.mp3");
  });

  it("shows an advisory after successful transcription without blocking translation", async () => {
    dispatch(task({ type: "transcribe", status: "completed", result: {
      subtitle_file: "/tmp/final.srt", segments: [segment("final")], warning: "请复核 00:34:24，可继续翻译。",
    } }));
    expect(harness.store.setTaskState).toHaveBeenLastCalledWith(100, "请复核 00:34:24，可继续翻译。", "completed");
    expect(harness.store.setError).not.toHaveBeenCalled();
    harness.start.mockResolvedValue({ task_id: "translation" });
    await controls.startTask("subtitle", { subtitle_file: "/tmp/final.srt" });
    expect(harness.start).toHaveBeenCalled();
  });

  it("shows unresolved structure review after completion and keeps the saved output", () => {
    dispatch(task({ status: "completed", result: {
      subtitle_file: "/tmp/final.srt", segments: [segment("final")],
      quality_review: { structure: { status: "needs_review", unresolved_boundaries: [19] } },
    } }));
    expect(harness.store.setTaskState).toHaveBeenLastCalledWith(100, expect.stringContaining("第 19 条附近"), "completed");
    expect(harness.store.subtitleFile).toBe("/tmp/final.srt");
    expect(harness.store.subtitles).toEqual([segment("final")]);
    expect(harness.store.setError).not.toHaveBeenCalled();
  });

  it("keeps recovery review counts visible beside the failure reason", () => {
    dispatch(task({ status: "failed", error: "provider unavailable", result: {
      recovery_file: "/tmp/recovery.srt", segments: [segment("saved recovery")],
      quality_review: { recovery: {
        status: "partial", missing_indices: [3], reviewed_indices: [1, 2], unchecked_indices: [4, 5],
      } },
    } }));
    expect(harness.store.setError).toHaveBeenCalledWith(expect.stringContaining("provider unavailable"));
    expect(harness.store.setError).toHaveBeenCalledWith(expect.stringContaining("1 条缺译（3），已复核 2 条，未复核 2 条"));
    expect(harness.store.subtitles).toEqual([segment("saved recovery")]);
    expect(harness.store.status).toBe("failed");
  });

  it("marks a persisted final preview clean when completion contains only its revision", () => {
    dispatch(task({ preview_revision: 3, preview_segments: [segment("final preview")] }));
    dispatch(task({ status: "completed", result: { subtitle_file: "/tmp/final.srt", preview_revision: 3 } }));
    expect(harness.store.subtitles).toEqual([segment("final preview")]);
    expect(hasUnsavedSubtitles(harness.store)).toBe(false);
    expect(harness.load).not.toHaveBeenCalled();
  });
  it("blocks task start while a document is loading", async () => {
    harness.store.documentLoading = true;
    await controls.startTask("subtitle", {});
    expect(harness.start).not.toHaveBeenCalled();
  });
  it("does not start when configuration persistence fails", async () => {
    harness.flush.mockRejectedValue(new Error("configuration failed"));
    await controls.startTask("subtitle", {});
    expect(harness.start).not.toHaveBeenCalled();
    expect(harness.store.isProcessing).toBe(false);
  });

  it("reads confirmed transcription choices after pending configuration writes", async () => {
    const pending = deferred<void>();
    harness.flush.mockReturnValue(pending.promise);
    harness.start.mockResolvedValue({ task_id: "confirmed" });
    const starting = controls.startTask("transcribe", { file_path: "audio.wav", model: "old", language: "old" });
    expect(harness.start).not.toHaveBeenCalled();
    harness.store.config = { transcribeModel: "whisperx", sourceLanguage: "en" };
    pending.resolve();
    await starting;
    expect(harness.start).toHaveBeenCalledWith({ file_path: "audio.wav", model: "whisperx", language: "en" });
  });
  it("cancels safely while configuration writes are still pending", async () => {
    const pending = deferred<void>();
    harness.flush.mockReturnValue(pending.promise);
    const starting = controls.startTask("subtitle", {});
    await controls.cancelTask();
    pending.resolve();
    await starting;
    expect(harness.start).not.toHaveBeenCalled();
    expect(harness.store.isProcessing).toBe(false);
  });

  it("never replaces the final editor with a late partial file or running poll", async () => {
    const pending = deferred<SubtitleFile>();
    harness.load.mockReturnValue(pending.promise);
    dispatch(task({ subtitle_file: "/tmp/partial.srt" }));
    dispatch(task({ status: "completed", result: { subtitle_file: "/tmp/final.srt", segments: [segment("final")] } }));
    pending.resolve(subtitleFile("stale"));
    await Promise.resolve();
    dispatch(task({ progress: 80 }));
    expect(harness.store.subtitles).toEqual([segment("final")]);
    expect(harness.store.status).toBe("completed");
    expect(harness.load).toHaveBeenCalledTimes(1);
  });

  it("does not read partial files when delta previews are available", () => {
    dispatch(task({ subtitle_file: "/tmp/partial.srt", preview_revision: 1,
      preview_delta: { mode: "replace", total: 1, segments: [segment("live")] } }));
    dispatch(task({ subtitle_file: "/tmp/partial.srt", preview_revision: 1, progress: 60 }));
    expect(harness.load).not.toHaveBeenCalled();
    expect(harness.store.subtitles).toEqual([segment("live")]);
  });

  it("keeps an older backend file read valid across identical polls", async () => {
    const pending = deferred<SubtitleFile>();
    harness.load.mockReturnValue(pending.promise);
    dispatch(task({ subtitle_file: "/tmp/partial.srt" }));
    dispatch(task({ subtitle_file: "/tmp/partial.srt" }));
    pending.resolve(subtitleFile("legacy live"));
    await Promise.resolve();
    expect(harness.store.subtitles).toEqual([segment("legacy live")]);
    expect(harness.load).toHaveBeenCalledTimes(1);
  });

  it("drops partial reads when a newer revision arrives", async () => {
    const pending = deferred<SubtitleFile>();
    harness.load.mockReturnValue(pending.promise);
    dispatch(task({ subtitle_file: "/tmp/partial.srt" }));
    dispatch(task({ preview_revision: 2, preview_segments: [segment("new preview")] }));
    pending.resolve(subtitleFile("stale"));
    await Promise.resolve();
    expect(harness.store.subtitles).toEqual([segment("new preview")]);
  });

  it("resets revision tracking on task switches outside startTask", () => {
    dispatch(task({ preview_revision: 99, preview_segments: [segment("old task")] }));
    harness.store.currentTaskId = "task-2";
    dispatch(task({ preview_revision: 1, preview_segments: [segment("new task")] }));
    expect(harness.store.subtitles).toEqual([segment("new task")]);
  });

  it("ignores repeated completion after a user edits the result", () => {
    const done = task({ status: "completed", result: { subtitle_file: "/tmp/final.srt", segments: [segment("final")] } });
    dispatch(done);
    harness.store.subtitles = [segment("user edit")];
    dispatch(done);
    expect(harness.store.subtitles).toEqual([segment("user edit")]);
  });

  it("shows the actual saved path with completion warnings", () => {
    dispatch(task({ status: "completed", result: {
      subtitle_file: "/work/Volvo_processed.srt", segments: [segment("final")], warning: "请复核",
    } }));
    expect(harness.store.setTaskState).toHaveBeenLastCalledWith(
      100, "字幕已保存到 /work/Volvo_processed.srt；请复核", "completed");
  });

  it.each(["failed", "completed"] as const)("keeps the previous document when a %s result cannot be read", async status => {
    harness.store.subtitleFile = "/tmp/A.srt";
    harness.store.subtitles = harness.store.savedSubtitles = [segment("original A")];
    dispatch(task({preview_revision: 1, preview_segments: [segment("preview B")]}));
    harness.load.mockRejectedValueOnce(new Error("deleted"));
    dispatch(task({status, result: status === "failed" ? {recovery_file:"/tmp/B.srt"} : {subtitle_file:"/tmp/B.srt"}}));
    await vi.waitFor(() => expect(harness.store.setError).toHaveBeenCalledWith(expect.stringContaining("已保留原文档")));
    expect(harness.store.subtitleFile).toBe("/tmp/A.srt");
    expect(harness.store.subtitles).toEqual([segment("original A")]);
    expect(hasUnsavedSubtitles(harness.store)).toBe(false);
  });

  it("does not apply an old task's recovery after switching tasks", async () => {
    const pending = deferred<SubtitleFile>();
    harness.load.mockReturnValue(pending.promise);
    dispatch(task({ status: "failed", result: { recovery_file: "/tmp/recovery.srt" } }));
    harness.store.currentTaskId = "task-2";
    dispatch(task({ preview_revision: 1, preview_segments: [segment("new task")] }));
    pending.resolve(subtitleFile("old recovery"));
    await Promise.resolve();
    expect(harness.store.subtitles).toEqual([segment("new task")]);
  });

  it("does not apply a final file load after the user has edited the preview", async () => {
    const pending = deferred<SubtitleFile>();
    harness.load.mockReturnValue(pending.promise);
    dispatch(task({ status: "completed", result: { subtitle_file: "/tmp/final.srt" } }));
    harness.store.subtitles = [segment("user correction")];
    pending.resolve(subtitleFile("machine final"));
    await Promise.resolve();
    expect(harness.store.subtitles).toEqual([segment("user correction")]);
  });

  it("does not clear a new task when an old cancellation returns late", async () => {
    const pending = deferred<unknown>();
    harness.cancel.mockReturnValue(pending.promise);
    const cancelling = controls.cancelTask();
    harness.store.currentTaskId = "task-2";
    dispatch(task({ preview_revision: 1, preview_segments: [segment("new task")] }));
    pending.resolve({ status: "cancelled" });
    await cancelling;
    expect(harness.store.currentTaskId).toBe("task-2");
    expect(harness.store.status).toBe("running");
  });

  it("cancels a newly created backend task if the user cancelled during startup", async () => {
    harness.store.currentTaskId = null;
    const pending = deferred<{ task_id: string }>();
    harness.start.mockReturnValue(pending.promise);
    const starting = controls.startTask("subtitle", {});
    await Promise.resolve();
    expect(harness.start).toHaveBeenCalled();
    await controls.cancelTask();
    pending.resolve({ task_id: "late-task" });
    await starting;
    expect(harness.cancel).toHaveBeenCalledWith("late-task");
    expect(harness.store.currentTaskId).toBeNull();
    expect(harness.store.isProcessing).toBe(false);
  });

  it("does not submit duplicate starts while the first request is pending", async () => {
    harness.store.currentTaskId = null;
    const pending = deferred<{ task_id: string }>();
    harness.start.mockReturnValue(pending.promise);
    const first = controls.startTask("subtitle", {});
    const second = controls.startTask("subtitle", {});
    pending.resolve({ task_id: "one-task" });
    await first;
    await second;
    expect(harness.start).toHaveBeenCalledTimes(1);
  });

  it("keeps monitoring a task when cancellation was not acknowledged", async () => {
    dispatch(task());
    harness.store.isProcessing = true;
    harness.cancel.mockRejectedValue(new Error("connection lost"));
    harness.getTask.mockResolvedValue(task());
    await controls.cancelTask();
    expect(harness.store.currentTaskId).toBe("task-1");
    expect(harness.store.isProcessing).toBe(true);
    expect(harness.store.setError).toHaveBeenCalledWith(expect.stringContaining("connection lost"));
  });

  it("keeps a completed result when completion races with cancellation", async () => {
    const pending = deferred<unknown>();
    harness.cancel.mockReturnValue(pending.promise);
    const cancelling = controls.cancelTask();
    dispatch(task({ status: "completed", result: { subtitle_file: "/tmp/final.srt", segments: [segment("complete")] } }));
    pending.reject(new Error("task already finished"));
    await cancelling;
    expect(harness.store.status).toBe("completed");
    expect(harness.store.subtitles).toEqual([segment("complete")]);
    expect(harness.store.currentTaskId).toBe("task-1");
    expect(harness.store.setError).not.toHaveBeenCalled();
  });

  it("reads the terminal result if a late cancellation is rejected", async () => {
    harness.cancel.mockRejectedValue(new Error("task already finished"));
    harness.getTask.mockResolvedValue(task({ status: "completed", result: { subtitle_file: "/tmp/final.srt", segments: [segment("complete")] } }));
    await controls.cancelTask();
    expect(harness.store.status).toBe("completed");
    expect(harness.store.subtitles).toEqual([segment("complete")]);
    expect(harness.store.setError).not.toHaveBeenCalled();
  });

  it("does not reconnect when an old socket closes after its replacement opens", async () => {
    const old = sockets[0];
    const connect = harness.refs.filter((ref) => typeof ref.current === "function")[1].current as () => void;
    connect();
    expect(sockets).toHaveLength(2);
    old.onclose?.();
    await vi.advanceTimersByTimeAsync(3000);
    expect(sockets).toHaveLength(2);
    sockets[1].onclose?.();
    await vi.advanceTimersByTimeAsync(3000);
    expect(sockets).toHaveLength(3);
  });

  it("ignores the previous completed task while a new task is starting", async () => {
    dispatch(task({ status: "completed", result: { subtitle_file: "/tmp/old.srt", segments: [segment("old")] } }));
    const pending = deferred<{ task_id: string }>();
    harness.start.mockReturnValue(pending.promise);
    const starting = controls.startTask("subtitle", {});
    expect(harness.store.currentTaskId).toBeNull();
    dispatch(task({ id: "task-1", status: "completed", result: { subtitle_file: "/tmp/old.srt", segments: [segment("stale")] } }));
    pending.resolve({ task_id: "new-task" });
    await starting;
    expect(harness.store.currentTaskId).toBe("new-task");
    expect(harness.store.status).toBe("running");
  });
});
