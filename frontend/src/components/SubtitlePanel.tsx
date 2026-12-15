"use client";

import { importSubtitleDocument } from "@/lib/documentOperations";
import { sessionBridge, bindEditor, documentDirty, pendingEdit, saveDocument } from "@/lib/documentSession";

import { useState, useCallback, useEffect, useRef, useMemo } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { useUiStore } from "@/store/uiStore";
import { SpeakerPicker, Listen, useSpeakerChoices } from "./CueControls";
import type { CueAudio } from "@/lib/useCueAudio";
import type { Priority } from "@/lib/subtitleReview";
import { Icon } from "@/components/Icon";
import { useAppStore } from "@/store/appStore";
import { subtitlesApi, filesApi, openNativeFile, revealSubtitle } from "@/lib/api";
import type { TaskStarter } from "@/lib/useTaskMonitor";
import { locateSubtitle, searchSubtitles, replaceSubtitleText, navigationShortcut, isTextComposition } from "@/lib/subtitleNavigation";
import { useResizeHandle } from "@/lib/useResizeHandle";

export function SubtitlePanel({
  startTask,
  focusRequest = null,
  checkFilter = null,
  workspaceActions,
  reviewIds = [], audio, reviewPriority,
}: {
  startTask: TaskStarter;
  focusRequest?: { id: number; token: number } | null;
  workspaceActions?: React.ReactNode;
  reviewIds?: number[];
  audio: CueAudio;
  reviewPriority?: Priority;
  checkFilter?: { label: string; ids: number[]; reasons: Record<number, string>; onPrevious: () => void; onNext: () => void; onClear: () => void } | null;
}) {
  const { subtitles, commitSubtitles, subtitleHistory, subtitleFuture, undoSubtitleEdit, redoSubtitleEdit, updateSubtitle, selectedIds, toggleSelect, selectAll, deselectAll, subtitleFile, videoFile, config, setError, isProcessing } = useAppStore();
  const choices = useSpeakerChoices();
  const filterIds = checkFilter?.ids;
  const visibleSubtitles = useMemo(() => { const ids = filterIds ? new Set(filterIds) : null; return ids ? subtitles.filter((sub) => ids.has(sub.id)) : subtitles; }, [subtitles, filterIds]);
  const { nativeToolbar, exportRequested, consumeExport, compactRows, setCompactRows, sourceShare, setSourceShare } = useUiStore();
  const resize = useResizeHandle();
  const revision = useAppStore((state) => state.subtitleDocumentRevision);
  const [manualColumns, setManualColumns] = useState<number | null>(null);
  const translatedCount = useMemo(() => subtitles.filter((cue) => cue.translated.trim()).length, [subtitles]);
  const dual = translatedCount > 0 || manualColumns === revision;
  const columnTemplate = `32px 42px 138px ${dual ? `minmax(0,${sourceShare}fr) minmax(0,${100-sourceShare}fr)` : "minmax(0,1fr)"}`;
  const unsaved = useAppStore(documentDirty);
  const recovered = useAppStore(s => s.recoveredDocument);
  const saving = useAppStore((state) => state.subtitleSaving);
  const loading = useAppStore((state) => state.documentLoading);
  const exportMenuRef = useRef<HTMLDivElement>(null);
  const exportMenuAnchor = useRef<HTMLDivElement>(null);
  const [editingCell, setEditingCell] = useState<{ id: number; field: "text" | "translated"; token: number } | null>(null);
  const [editValue, setEditValue] = useState("");
  const editToken = useRef(0);
  const editDraft = useRef<{ id: number; field: "text" | "translated"; token: number; value: string } | null>(null);
  const editInputRef = useRef<HTMLTextAreaElement>(null);
  const [query, setQuery] = useState("");
  const [jumpValue, setJumpValue] = useState("");
  const [navigationMessage, setNavigationMessage] = useState("");
  const [showReplace, setShowReplace] = useState(false);
  const [replacement, setReplacement] = useState("");
  const [replaceField, setReplaceField] = useState<"text" | "translated">("translated");
  const searchInputRef = useRef<HTMLInputElement>(null);
  const jumpInputRef = useRef<HTMLInputElement>(null);
  const matches = useMemo(() => searchSubtitles(subtitles, query), [subtitles, query]);
  const matchIds = useMemo(() => new Set(matches), [matches]);
  const [navigationRequest, setNavigationRequest] = useState<{ id: number; token: number } | null>(null);
  const navigationToken = useRef(0);
  const focusCue = useCallback((id: number) => setNavigationRequest({ id, token: ++navigationToken.current }), []);
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number; id: number | null } | null>(null);
  const [isTranslating, setIsTranslating] = useState(false);
  const [focusedRowId, setFocusedRowId] = useState<number | null>(null);
  const importInputRef = useRef<HTMLInputElement>(null);
  const tableScrollRef = useRef<HTMLDivElement>(null);
  const rowRefs = useRef(new Map<number, HTMLTableRowElement>());
  // TanStack Virtual intentionally exposes mutable measurement helpers.
  // eslint-disable-next-line react-hooks/incompatible-library
  const rowVirtualizer = useVirtualizer({
    count: visibleSubtitles.length,
    getScrollElement: () => tableScrollRef.current,
    estimateSize: () => 64,
    getItemKey: (index) => visibleSubtitles[index]?.id ?? index,
    measureElement: (element) => element.getBoundingClientRect().height,
    overscan: 8,
  });

  useEffect(() => {
    if (focusRequest) focusCue(focusRequest.id);
  }, [focusRequest, focusCue]);
  useEffect(() => {
    if (!navigationRequest) return;
    const rowIndex = visibleSubtitles.findIndex((subtitle) => subtitle.id === navigationRequest.id);
    if (rowIndex < 0) return;
    rowVirtualizer.scrollToIndex(rowIndex, { align: "center" });
    setFocusedRowId(navigationRequest.id);
    let attempts = 0;
    let focusFrame = 0;
    const focusRow = () => {
      const row = rowRefs.current.get(navigationRequest.id);
      if (row) {
        if (editDraft.current?.id === navigationRequest.id) editInputRef.current?.focus({ preventScroll: true });
        else if (!document.activeElement?.closest(".workspace-inspector")) row.focus({ preventScroll: true });
        return;
      }
      attempts += 1;
      if (attempts < 12) focusFrame = window.requestAnimationFrame(focusRow);
    };
    focusFrame = window.requestAnimationFrame(focusRow);
    return () => {
      window.cancelAnimationFrame(focusFrame);
    };
  }, [navigationRequest, rowVirtualizer, visibleSubtitles]);

  const commitEdit = useCallback((token?: number) => {
    const draft = editDraft.current;
    if (!draft || (token !== undefined && token !== draft.token)) return;
    editDraft.current = null;
    updateSubtitle(draft.id, draft.field, draft.value);
    pendingEdit(null);
    setEditingCell(null);
  }, [updateSubtitle]);
  useEffect(() => bindEditor(commitEdit), [commitEdit]);
  const startEdit = useCallback((id: number, field: "text" | "translated", value: string) => {
    if (useAppStore.getState().isProcessing || useAppStore.getState().documentLoading) return;
    commitEdit();
    const token = ++editToken.current;
    editDraft.current = { id, field, value, token };
    setEditingCell({ id, field, token }); setEditValue(value); setFocusedRowId(id);
  }, [commitEdit]);
  useEffect(() => {
    const input = editInputRef.current;
    if (input) { input.style.height = "auto"; input.style.height = `${input.scrollHeight}px`; }
  }, [editValue, editingCell]);
  const navigateMatch = useCallback((direction: number) => {
    if (!matches.length) { setNavigationMessage(query.trim() ? "没有匹配的字幕" : "先输入要查找的文字"); return; }
    const index = matches.indexOf(focusedRowId ?? -1);
    const next = index < 0 ? (direction > 0 ? 0 : matches.length - 1) : (index + direction + matches.length) % matches.length;
    if (checkFilter && !visibleSubtitles.some((sub) => sub.id === matches[next])) checkFilter.onClear();
    focusCue(matches[next]);
    setNavigationMessage("");
  }, [matches, focusedRowId, query, focusCue, checkFilter, visibleSubtitles]);
  const jumpToCue = () => {
    const id = locateSubtitle(subtitles, jumpValue);
    if (id === null) { setNavigationMessage("未找到该编号或时间码，例如 475 或 27:03.881"); return; }
    if (!visibleSubtitles.some((sub) => sub.id === id)) { checkFilter?.onClear(); }
    focusCue(id); setNavigationMessage("");
  };
  const replaceMatches = (all: boolean) => {
    if (isProcessing || loading) return;
    const id = focusedRowId && matchIds.has(focusedRowId) ? focusedRowId : matches[0];
    const updated = replaceSubtitleText(subtitles, query, replacement, replaceField, all ? undefined : new Set(id ? [id] : []));
    const changed = updated.filter((sub, i) => sub !== subtitles[i]).length;
    if (changed) { commitSubtitles(updated); setNavigationMessage(`已替换 ${changed} 条字幕，可撤销`); }
    else setNavigationMessage(`当前${replaceField === "translated" ? "译文" : "原文"}没有可替换内容`);
  };
  const editKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (isTextComposition(event.nativeEvent)) return;
    const draft = editDraft.current;
    if (!draft) return;
    if (event.key === "Escape") { event.preventDefault(); editDraft.current = null; pendingEdit(null); setEditingCell(null); focusCue(draft.id); }
    if ((event.key === "Enter" && !event.shiftKey) || event.key === "Tab") {
      event.preventDefault();
      const index = visibleSubtitles.findIndex((sub) => sub.id === draft.id);
      const direction = event.shiftKey ? -1 : 1;
      const sameRow = dual && event.key === "Tab" && (direction > 0 ? draft.field === "text" : draft.field === "translated");
      const next = visibleSubtitles[sameRow ? index : index + direction];
      const field = dual && event.key === "Tab" ? (draft.field === "text" ? "translated" : "text") : draft.field;
      commitEdit(draft.token);
      if (next) { focusCue(next.id); startEdit(next.id, field, next[field]); }
      else focusCue(draft.id);
    }
  };

  const deleteSelected = useCallback(() => {
    const ids = useAppStore.getState().selectedIds;
    if (ids.size === 0) return;
    const updated = subtitles
      .filter((s) => !ids.has(s.id))
      .map((s, i) => ({ ...s, id: i + 1 }));
    commitSubtitles(updated);
    deselectAll();
  }, [subtitles, commitSubtitles, deselectAll]);

  const mergeSelected = useCallback(() => {
    const ids = useAppStore.getState().selectedIds;
    if (ids.size < 2) return;
    const selected = subtitles.filter((s) => ids.has(s.id));
    if (selected.some((sub, index) => index > 0 && sub.id !== selected[index - 1].id + 1)) { setError("请选择连续字幕进行合并"); return; }
    const speakers = new Set(selected.map((s) => s.speaker || ""));
    if (speakers.size > 1) {
      setError("不能合并不同说话人的字幕");
      return;
    }
    const others = subtitles.filter((s) => !ids.has(s.id));
    const joinText = (values: string[]) => values.filter(Boolean).join(" ").replace(/\s+([,.;:!?，。！？；：、])/g, "$1");
    const merged = {
      id: selected[0].id,
      start: selected[0].start,
      end: selected[selected.length - 1].end,
      text: joinText(selected.map((s) => s.text)),
      translated: joinText(selected.map((s) => s.translated)),
      speaker: selected[0].speaker || "",
    };
    const result = [...others, merged].sort((a, b) => a.id - b.id).map((s, i) => ({ ...s, id: i + 1 }));
    commitSubtitles(result);
    deselectAll();
  }, [subtitles, commitSubtitles, deselectAll, setError]);

  const runTranslation = useCallback(async (needOptimize: boolean) => {
    if (!subtitleFile || useAppStore.getState().isProcessing) return;
    setIsTranslating(true);
    try {
      await startTask("subtitle", {
        subtitle_file: subtitleFile,
        media_file: useAppStore.getState().reviewMedia || videoFile || undefined,
        target_language: config.targetLanguage,
        translator: config.translator,
        llm_provider: config.llmProvider,
        llm_model: config.llmModel,
        need_optimize: needOptimize,
        need_translate: true,
        need_reflect: config.needReflect,
        custom_prompt: config.customPrompt,
      });
    } finally { setIsTranslating(false); }
  }, [subtitleFile, videoFile, config, startTask]);

  const translateAll = useCallback(() => runTranslation(false), [runTranslation]);

  const [exportFormat, setExportFormat] = useState<"srt" | "vtt" | "ass" | "txt" | "json">("srt");
  const [exportMode, setExportMode] = useState<"original" | "translated" | "bilingual">("bilingual");
  const [showExportMenu, setShowExportMenu] = useState(false);
  useEffect(() => {
    if (!exportRequested) return;
    consumeExport();
    if (exportMenuAnchor.current?.closest("[inert]")) useUiStore.getState().setSubtitleInspector(null);
    // A native toolbar command opens this editor's existing export controls.
    setShowExportMenu(true);
  }, [exportRequested, consumeExport]);
  useEffect(() => {
    if (showExportMenu) exportMenuRef.current?.querySelector<HTMLButtonElement>("button")?.focus();
  }, [showExportMenu]);
  const getExportFilename = useCallback((format: string) => {
    const source = subtitleFile?.split(/[\\/]/).pop() || "subtitles.srt";
    return source.replace(/\.[^.]+$/, `.${format}`);
  }, [subtitleFile]);
  const handleExport = useCallback(async (format?: string, mode?: string) => {
    if (!subtitleFile) return;
    const f = format || exportFormat;
    const m = mode || exportMode;
    const defaultName = getExportFilename(f);
    try {
      // pywebview: use POST endpoint + native save dialog
      if (typeof window !== "undefined" && "pywebview" in window) {
        const pywin = window as unknown as { pywebview?: { api?: { save_file?: (b: string, n: string) => Promise<{ ok: boolean; path?: string; error?: string }> } } };
        // Wait for API to be ready (max 3s)
        if (!pywin.pywebview?.api?.save_file) {
          for (let i = 0; i < 30; i++) {
            await new Promise(r => setTimeout(r, 100));
            if (pywin.pywebview?.api?.save_file) break;
          }
        }
        if (!pywin.pywebview?.api?.save_file) {
          useAppStore.getState().setError("原生保存 API 未就绪，请重启应用");
          return;
        }
        const blob = await subtitlesApi.exportPost(subtitles, f, m, defaultName);
        const reader = new FileReader();
        reader.onerror = () => { useAppStore.getState().setError("文件读取失败"); };
        reader.onload = async () => {
          const base64 = (reader.result as string).split(",")[1];
          try {
            const result = await pywin.pywebview!.api!.save_file!(base64, defaultName);
            if (result?.ok) useAppStore.getState().addToast(result.path ? "已导出到 " + result.path : "字幕已导出", "success");
            if (result && !result.ok && result.error) {
              useAppStore.getState().setError(`保存失败: ${result.error}`);
            }
          } catch (e) {
            console.error("pywebview save_file failed:", e);
            useAppStore.getState().setError("保存失败: " + String(e));
          }
        };
        reader.readAsDataURL(blob);
      } else {
        // Browser: use blob download
        const blob = await subtitlesApi.exportPost(subtitles, f, m, defaultName);
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = defaultName;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(a.href);
      }
      setShowExportMenu(false);
    } catch (err) {
      useAppStore.getState().setError(err instanceof Error ? err.message : "Export failed");
    }
  }, [subtitleFile, subtitles, exportFormat, exportMode, getExportFilename]);
  const chooseSubtitle = async () => {
    try {
      const selected = await openNativeFile("subtitle");
      if (!selected.available) importInputRef.current?.click();
      else if (selected.path) await importSubtitleDocument(() => subtitlesApi.load(selected.path!));
    } catch (err) { setError(err instanceof Error ? err.message : "字幕导入失败"); }
  };
  const handleSave = useCallback(() => { void saveDocument(); }, []);

  const handleContextMenu = (e: React.MouseEvent, id: number) => {
    if (e.target instanceof HTMLElement && e.target.closest("textarea,select,input")) return;
    e.preventDefault(); e.stopPropagation();
    setFocusedRowId(id);
    if (!selectedIds.has(id)) useAppStore.setState({selectedIds:new Set([id])});
    const fallback = () => setContextMenu({ x:e.clientX, y:e.clientY, id });
    const native = sessionBridge();
    if (native?.subtitle_menu) void native.subtitle_menu().catch(fallback);
    else fallback();
  };
  useEffect(()=>{
    const command = (e:Event)=>{
      const key = (e as CustomEvent<string>).detail;
      const row = visibleSubtitles.find(c=>c.id===focusedRowId) ?? visibleSubtitles[0];
      switch (key) {
        case "listen": if (row) void audio.play(row); break;
        case "edit": if (row) startEdit(row.id,"text",row.text); break;
        case "merge": mergeSelected(); break;
        case "delete": deleteSelected(); break;
        case "find": searchInputRef.current?.select(); break;
        case "jump": jumpInputRef.current?.select(); break;
        case "replace": setShowReplace(true); searchInputRef.current?.select(); break;
        case "split": case "translate": case "review": {
          const action = document.querySelector<HTMLButtonElement>('[data-command="'+key+'"]');
          if (action?.getAttribute("aria-expanded")!=="true") action?.click();
          break;
        }
      }
    };
    window.addEventListener("subforge:editor",command);
    return () => window.removeEventListener("subforge:editor",command);
  },[visibleSubtitles, focusedRowId, audio, startEdit, mergeSelected, deleteSelected]);
  const exportReturn = useRef<HTMLElement | null>(null);
  useEffect(()=>{
    if (!showExportMenu) return;
    exportReturn.current = document.activeElement instanceof HTMLElement && document.activeElement!==document.body ? document.activeElement : null;
    exportMenuRef.current?.querySelector<HTMLElement>("button:not(:disabled),select")?.focus();
  },[showExportMenu]);
  const returnToDocument = () => {
    const target = exportReturn.current;
    requestAnimationFrame(()=>{
      if (target?.isConnected) target.focus();
      else if (visibleSubtitles.length) focusCue(focusedRowId ?? visibleSubtitles[0].id);
    });
  };

  useEffect(() => { const close = () => { setContextMenu(null); setShowExportMenu(false); }; window.addEventListener("click", close); return () => window.removeEventListener("click", close); }, []);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (isTextComposition(e) || exportMenuAnchor.current?.closest("[inert]")) return;
      if (e.key === "Escape") { setShowReplace(false); setContextMenu(null); setShowExportMenu(false); }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") { e.preventDefault(); if (e.shiftKey) void saveDocument(true); else handleSave(); return; }
      const action = navigationShortcut(e);
      if (action === "find" || action === "jump") { e.preventDefault(); (action === "find" ? searchInputRef : jumpInputRef).current?.focus(); return; }
      if (action === "next" || action === "previous") { e.preventDefault(); navigateMatch(action === "next" ? 1 : -1); return; }
      if (editingCell || (e.target instanceof HTMLElement && (e.target.closest("input, textarea, select, [contenteditable=true]")))) return;
      if (useAppStore.getState().isProcessing || useAppStore.getState().documentLoading) return;
      if (action === "undo" || action === "redo") { e.preventDefault(); (action === "undo" ? undoSubtitleEdit : redoSubtitleEdit)(); }
      if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); deleteSelected(); }
      if (action === "merge") { e.preventDefault(); mergeSelected(); }
      if ((e.metaKey || e.ctrlKey) && e.key === "t") { e.preventDefault(); translateAll(); }
      if ((e.metaKey || e.ctrlKey) && e.key === "a" && !(e.target instanceof HTMLInputElement)) { e.preventDefault(); selectAll(); }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [editingCell, deleteSelected, mergeSelected, translateAll, selectAll, handleSave, undoSubtitleEdit, redoSubtitleEdit, navigateMatch]);

  const allSelected = subtitles.length > 0 && selectedIds.size === subtitles.length;

  return (
    <div className={`subtitle-editor ${compactRows ? "compact-rows" : ""} flex flex-col h-full bg-surface relative`}>
      <div className="editor-toolbar">
        <div className="doc-title">
          <button disabled={!subtitleFile || recovered} title={recovered ? "首次保存会选择新位置" : subtitleFile ? "在访达中显示 · " + subtitleFile : "字幕编辑"}
            aria-label={recovered ? "未保存的恢复稿" : subtitleFile ? "显示文件位置" : "字幕编辑"} onClick={() => {
              if (subtitleFile) void revealSubtitle(subtitleFile).catch((err: Error) => setError(err.message));
            }}>
            <Icon icon="solar:document-text-linear" width={17} />
            <strong>{subtitleFile?.split(/[\\/]/).pop() || "字幕编辑"}</strong>
          </button>
          <span className={unsaved || editingCell ? "document-unsaved" : "editor-save-state"} role="status">
            {loading ? "读取中" : saving ? "保存中" : editingCell ? "编辑中" : unsaved ? "未保存" : subtitleFile ? "已保存" : ""}
          </span>
        </div>
        <div className="editor-document-actions">
          {workspaceActions}
          {!nativeToolbar && <button type="button" onClick={chooseSubtitle} title="导入字幕" aria-label="导入字幕" className="doc-open"><Icon icon="solar:folder-open-linear" width={17} /></button>}
            <input ref={importInputRef} type="file" accept=".srt,.vtt,.ass" className="hidden" onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (file) void importSubtitleDocument(async () => {
                const uploaded = await filesApi.upload(file);
                return subtitlesApi.load(uploaded.file_path);
              }).catch((err) => setError(err instanceof Error ? err.message : "字幕导入失败"));
            }} />
          <button type="button" disabled={!subtitleFile || saving || loading || isProcessing || (!unsaved && !editingCell)} onClick={handleSave}
            title="保存字幕 ⌘S" className="save-action" data-changed={unsaved || !!editingCell}>{recovered ? "另存为…" : "保存"}</button>
          <div className="relative" ref={exportMenuAnchor}>
            {!nativeToolbar && <button className="export-action" aria-expanded={showExportMenu} disabled={!subtitleFile || loading || isProcessing}
              onClick={(e) => { e.stopPropagation(); setShowExportMenu(!showExportMenu); }}>
              <Icon icon="solar:export-linear" width={15} />导出
            </button>}
            {showExportMenu && (
              <div ref={exportMenuRef} role="dialog" aria-label="导出字幕" onKeyDown={(event) => { if (event.key === "Escape") { setShowExportMenu(false); returnToDocument(); event.stopPropagation(); } }} onClick={(e) => e.stopPropagation()} className={`export-popover glass-surface ${nativeToolbar ? "native-export" : ""}`}>
                <div className="flex items-center justify-between"><strong className="text-[13px] font-medium">导出字幕</strong><button aria-label="关闭导出选项" className="popover-close" onClick={() => setShowExportMenu(false)}><Icon icon="solar:close-circle-linear" width={18} /></button></div>
                {/* Format */}
                <div>
                  <label className="text-[11px] text-text-muted uppercase tracking-wider font-medium block mb-1.5">格式</label>
                  <div className="grid grid-cols-5 gap-1">
                    {(["srt", "vtt", "ass", "txt", "json"] as const).map((fmt) => (
                      <button key={fmt} onClick={() => setExportFormat(fmt)}
                        className={`py-1 rounded text-[11px] font-medium transition-all btn-press ${
                          exportFormat === fmt ? "bg-accent-dim text-accent" : "text-text-muted hover:text-text-secondary hover:bg-[rgba(0,0,0,0.03)]"
                        }`}>
                        {fmt.toUpperCase()}
                      </button>
                    ))}
                  </div>
                </div>
                {/* Language mode */}
                <div>
                  <label className="text-[11px] text-text-muted uppercase tracking-wider font-medium block mb-1.5">语言</label>
                  <div className="space-y-0.5">
                    {([
                      { id: "bilingual" as const, label: "双语字幕", desc: "原文 + 译文" },
                      { id: "original" as const, label: "仅原文", desc: "原始语言字幕" },
                      { id: "translated" as const, label: "仅译文", desc: "翻译后的字幕" },
                    ]).map((m) => (
                      <button key={m.id} onClick={() => setExportMode(m.id)}
                        className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-md text-left transition-all ${
                          exportMode === m.id ? "bg-accent-dim text-accent" : "text-text-secondary hover:bg-[rgba(0,0,0,0.03)]"
                        }`}>
                        <span className="text-[12px] font-medium">{m.label}</span>
                        <span className="text-[10px] text-text-muted">{m.desc}</span>
                      </button>
                    ))}
                  </div>
                </div>
                {/* Export button */}
                <button onClick={() => handleExport()}
                  className="w-full py-1.5 rounded-md bg-accent text-white text-[12px] font-medium hover:bg-accent-hover transition-all btn-press shadow-md">
                  导出 {exportFormat.toUpperCase()}
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      {!!subtitles.length && <div className="editor-navigation" aria-label="查找和跳转字幕">
        <div className="edit-history">
          <button aria-label="撤销" title="撤销 ⌘Z" onClick={undoSubtitleEdit} disabled={isProcessing || !subtitleHistory.length}><Icon icon="solar:undo-left-linear" width={17} /></button>
          <button aria-label="重做" title="重做 ⇧⌘Z" onClick={redoSubtitleEdit} disabled={isProcessing || !subtitleFuture.length}><Icon icon="solar:undo-right-linear" width={17} /></button>
        </div>
        <div className="editor-search">
          <Icon icon="solar:magnifier-linear" width={16} />
          <input ref={searchInputRef} type="search" value={query} aria-label="搜索字幕" placeholder={dual ? "搜索原文或译文" : "搜索原文"} onChange={(event) => { setQuery(event.target.value); setNavigationMessage(""); }} onKeyDown={(event) => { if (event.key === "Enter" && !isTextComposition(event.nativeEvent)) { event.preventDefault(); navigateMatch(event.shiftKey ? -1 : 1); } }} />
          {!query && <kbd>⌘F</kbd>}
          <span aria-live="polite">{query.trim() ? `${matches.length} 条匹配` : ""}</span>
          <button disabled={!matches.length} onClick={() => navigateMatch(-1)} aria-label="上一条搜索结果">↑</button>
          <button disabled={!matches.length} onClick={() => navigateMatch(1)} aria-label="下一条搜索结果">↓</button>
          <button aria-expanded={showReplace} onClick={() => { if (!dual) setReplaceField("text"); setShowReplace(!showReplace); }}>替换</button>
        </div>
        <form className="editor-jump" onSubmit={(event) => { event.preventDefault(); jumpToCue(); }}>
          <input ref={jumpInputRef} value={jumpValue} aria-label="字幕编号或时间码" placeholder="编号或时间码" onChange={(event) => setJumpValue(event.target.value)} />
          {!jumpValue && <kbd>⌘J</kbd>}
          <button type="submit">跳转</button>
        </form>
        {!translatedCount && <button className="editor-density" aria-pressed={dual} title="手动编辑译文" onClick={() => setManualColumns(dual ? null : revision)}>双栏</button>}
        <button className="editor-density" title="切换行距" aria-label="紧凑行距" aria-pressed={compactRows} onClick={() => setCompactRows(!compactRows)}><Icon icon="solar:align-vertical-spacing-linear" width={16}/>{compactRows ? "紧凑" : "舒适"}</button>
      </div>}
      {showReplace && <div className="editor-replace">
        <input aria-label="替换为" placeholder="替换为（按文字匹配）" value={replacement} onChange={(event) => setReplacement(event.target.value)} />
        <select aria-label="替换范围" value={replaceField} onChange={(event) => setReplaceField(event.target.value as typeof replaceField)}><option value="translated">仅译文</option><option value="text">仅原文</option></select>
        <button disabled={isProcessing || loading || !matches.length} onClick={() => replaceMatches(false)}>替换当前</button>
        <button disabled={isProcessing || loading || !matches.length} onClick={() => replaceMatches(true)}>全部替换</button>
      </div>}
      {navigationMessage && <p className="editor-navigation-message" role="status">{navigationMessage}</p>}

      {/* Context menu */}
      {contextMenu && (
        <div className="fixed bg-surface border border-border rounded-lg z-50 py-1 min-w-[140px] shadow-md" style={{ left: Math.min(contextMenu.x, window.innerWidth - 160), top: Math.min(contextMenu.y, window.innerHeight - 172) }}>
          <button onClick={() => { deleteSelected(); setContextMenu(null); }} className="w-full px-3 py-1.5 text-left text-[12px] text-text-secondary hover:text-red-600 hover:bg-red-50 flex items-center gap-2">
            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" /></svg>
            删除
          </button>
          <button onClick={() => { mergeSelected(); setContextMenu(null); }} disabled={isProcessing || selectedIds.size < 2} className="w-full px-3 py-1.5 text-left text-[12px] text-text-secondary hover:text-text-primary hover:bg-[rgba(0,0,0,0.03)] flex items-center gap-2 disabled:opacity-30">
            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 7h12m0 0l-4-4m4 4l-4 4m0 6H4m0 0l4 4m-4-4l4-4" /></svg>
            合并
          </button>
          <div className="h-px bg-border my-1" />
          <button onClick={() => { translateAll(); setContextMenu(null); }} disabled={!subtitleFile || isTranslating || isProcessing} className="w-full px-3 py-1.5 text-left text-[12px] text-accent hover:bg-accent-dim flex items-center gap-2 disabled:opacity-30">
            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M3 5h12M9 3v2m1.048 9.5A18.022 18.022 0 016.412 9m6.088 9h7M11 21l5-10 5 10M12.751 5C11.783 10.77 8.07 15.61 3 18.129" /></svg>
            翻译全部
          </button>
          <button onClick={() => { if (contextMenu.id) { const sub = subtitles.find((s) => s.id === contextMenu.id); if (sub) startEdit(sub.id, "text", sub.text); } setContextMenu(null); }}
            className="w-full px-3 py-1.5 text-left text-[12px] text-text-secondary hover:text-text-primary hover:bg-[rgba(0,0,0,0.03)] flex items-center gap-2">
            <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z" /></svg>
            编辑
          </button>
        </div>
      )}

      {checkFilter && <div className="check-filter" aria-label="检查结果筛选">
        <div><strong>{checkFilter.label} · {checkFilter.ids.length.toLocaleString()} 条</strong><p>{focusedRowId ? checkFilter.reasons[focusedRowId] || "此条已不在当前检查结果中" : "选择字幕查看原因"}</p></div>
        <div className="check-filter-actions"><button disabled={!checkFilter.ids.length} onClick={checkFilter.onPrevious}>上一条</button><button disabled={!checkFilter.ids.length} onClick={checkFilter.onNext}>下一条</button><button onClick={checkFilter.onClear}>清除筛选</button></div>
      </div>}
      {checkFilter && !visibleSubtitles.length && <p className="check-note p-4">当前没有匹配项，可以清除筛选查看全部字幕。</p>}
      {/* Table */}
      <div ref={tableScrollRef} className="flex-1 overflow-auto">
        {subtitles.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full text-center px-8">
            <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-accent-dim to-[rgba(37,99,235,0.04)] flex items-center justify-center mb-4 border border-accent/10">
              <svg className="w-7 h-7 text-accent/50" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" /></svg>
            </div>
            <p className="text-[13px] text-text-secondary mb-1 font-medium">暂无字幕数据</p>
            <p className="text-[13px] text-text-muted">导入字幕即可编辑，或先从视频中转录。</p><button className="toolbar-button mt-5" onClick={() => useAppStore.getState().setStep("import")}>导入素材</button>
          </div>
        ) : (
          <table aria-label={dual ? "双语字幕" : "原文字幕"} aria-rowcount={subtitles.length + 1} className="subtitle-table grid w-full text-[15px] leading-6">
            <thead className="sticky top-0 z-10 grid">
              <tr style={{ gridTemplateColumns: columnTemplate }} className="grid bg-surface border-b border-border">
                <th className="text-left px-3 py-2 text-[11px] text-text-muted font-medium w-10"><input type="checkbox" checked={checkFilter ? visibleSubtitles.length > 0 && visibleSubtitles.every((sub) => selectedIds.has(sub.id)) : allSelected} onChange={() => { if (checkFilter) { const ids = visibleSubtitles.map((sub) => sub.id); const clear = ids.every((id) => selectedIds.has(id)); ids.forEach((id) => { if (selectedIds.has(id) === clear) toggleSelect(id); }); } else { (allSelected ? deselectAll : selectAll)(); } }} aria-label="选择字幕" className="accent-accent w-3.5 h-3.5" /></th>
                <th className="text-left px-3 py-2 text-[11px] text-text-muted font-medium w-10">#</th>
                <th className="text-left px-3 py-2 text-[11px] text-text-muted font-medium w-36">时间</th>
                <th className="editor-source-heading text-left px-3 py-2 text-[11px] text-text-muted font-medium">原文
                  {dual && <span role="separator" aria-label="调整原文与译文列宽" aria-orientation="vertical" aria-valuemin={25} aria-valuemax={75} aria-valuenow={Math.round(sourceShare)} tabIndex={0}
                    onClick={(event) => event.currentTarget.focus({ preventScroll: true })}
                    onPointerDown={(event) => resize(event, (delta) => setSourceShare(sourceShare + delta / Math.max(100, (tableScrollRef.current?.clientWidth || 700) - 212) * 100))}
                    onKeyDown={(event) => { if (event.key === "ArrowLeft" || event.key === "ArrowRight") { event.preventDefault(); setSourceShare(sourceShare + (event.key === "ArrowLeft" ? -3 : 3)); } }} />}
                </th>
                {dual && <th className="text-left px-3 py-2 text-[11px] text-text-muted font-medium">译文</th>}
              </tr>
            </thead>
            <tbody
              className="relative grid"
              style={{ height: `${rowVirtualizer.getTotalSize()}px` }}
            >
              {rowVirtualizer.getVirtualItems().map((virtualRow) => {
                const sub = visibleSubtitles[virtualRow.index];
                const idx = virtualRow.index;
                return (
                <tr
                  key={sub.id}
                  data-index={virtualRow.index}
                  ref={(row) => {
                    if (row) {
                      rowRefs.current.set(sub.id, row);
                      rowVirtualizer.measureElement(row);
                    } else {
                      rowRefs.current.delete(sub.id);
                    }
                  }}
                  tabIndex={focusedRowId === sub.id || (!focusedRowId && idx === 0) ? 0 : -1}
                  onFocus={()=>setFocusedRowId(sub.id)}
                  aria-keyshortcuts="Space Shift+Space ArrowUp ArrowDown Enter F2"
                  data-editing={editingCell?.id === sub.id || undefined}
                  data-review={reviewIds.includes(sub.id) ? reviewPriority : undefined}
                  data-playing={audio.playing === sub.id || undefined}
                  data-audible={audio.playing === sub.id && !!audio.duration || undefined}
                  aria-rowindex={checkFilter ? subtitles.findIndex((item) => item.id === sub.id) + 2 : idx + 2}
                  aria-selected={selectedIds.has(sub.id)}
                  onKeyDown={(event) => {
                    if (event.target !== event.currentTarget) return;
                    if (isTextComposition(event.nativeEvent)) return;
                    if (event.key === " ") {
                      event.preventDefault();
                      if (!event.repeat) { if (event.shiftKey) toggleSelect(sub.id); else void audio.play(sub); }
                    }
                    if (event.key === "ArrowLeft" || (event.key === "ArrowRight" && dual)) {
                      event.preventDefault();
                      const field = event.key==="ArrowLeft" ? "text" : "translated";
                      startEdit(sub.id,field,sub[field]);
                    }
                    if (event.key === "F2") {
                      event.preventDefault();
                      event.currentTarget.querySelector("select")?.focus();
                    }
                    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                      event.preventDefault(); const next = visibleSubtitles[idx + (event.key === "ArrowDown" ? 1 : -1)]; if (next) focusCue(next.id);
                    }
                    if (event.key === "Enter") { event.preventDefault(); startEdit(sub.id, dual ? "translated" : "text", dual ? sub.translated : sub.text); }
                  }}
                  className={`subtitle-row group absolute left-0 top-0 grid w-full  cursor-pointer transition-[background-color,box-shadow] duration-300 focus:outline-none ${selectedIds.has(sub.id) ? "selected" : ""} ${
                    focusedRowId === sub.id
                      ? "editor-focused-row"
                      : idx % 2 === 0
                        ? ""
                        : "bg-[rgba(0,0,0,0.015)]"
                  }`}
                  style={{ transform: `translateY(${virtualRow.start}px)`, gridTemplateColumns: columnTemplate,
                    ...(audio.playing===sub.id ? {"--play-duration":audio.duration+"s"} : {}) }}
                  onClick={(event) => { if (event.target instanceof HTMLElement && !event.target.closest("input,button,select,textarea,label")) event.currentTarget.focus({preventScroll:true}); setFocusedRowId(sub.id); if (event.metaKey || event.ctrlKey) toggleSelect(sub.id); }} onContextMenu={(e) => handleContextMenu(e, sub.id)}>
                  <td className="px-3 py-2 border-b border-[rgba(0,0,0,0.04)]">
                    <input type="checkbox" tabIndex={-1} checked={selectedIds.has(sub.id)} onChange={() => toggleSelect(sub.id)} onClick={(e) => e.stopPropagation()} aria-label={`选择字幕 ${sub.id}`} className="accent-accent w-3.5 h-3.5" />
                  </td>
                  <td className="px-3 py-2 text-[12px] text-text-muted font-mono border-b border-[rgba(0,0,0,0.04)]">{sub.id}</td>
                  <td className="min-w-0 overflow-hidden px-3 py-2 border-b border-[rgba(0,0,0,0.04)]">
                    <div className="cue-times">
                      <Listen inTable cue={sub} audio={audio}/>
                      <div className="flex flex-col gap-0.5 leading-tight">
                      <span className="text-[12px] text-text-muted font-mono">{sub.start}</span>
                      <span className="text-[12px] text-text-muted font-mono">{sub.end}</span>
                      </div>
                    </div>
                  </td>
                  <td className="min-w-0 overflow-hidden px-3 py-2 border-b border-[rgba(0,0,0,0.04)]" tabIndex={-1} aria-label={`字幕 ${sub.id} 原文，按回车编辑`} onKeyDown={(event) => { if (event.key === "Enter" && event.target === event.currentTarget) { event.preventDefault(); startEdit(sub.id, "text", sub.text); } }} onDoubleClick={(e) => { e.stopPropagation(); startEdit(sub.id, "text", sub.text); }}>
                    {editingCell?.id === sub.id && editingCell?.field === "text" ? (
                      <textarea ref={editInputRef} autoFocus rows={1} aria-label={`编辑字幕 ${sub.id} 原文`} className="inline-edit text-text-primary" value={editValue} onChange={(e) => { setEditValue(e.target.value); if (editDraft.current) { editDraft.current.value = e.target.value; pendingEdit(editDraft.current); } }} onBlur={() => commitEdit(editingCell.token)} onKeyDown={editKeyDown} onClick={(e) => e.stopPropagation()} />
                    ) : (
                      <span className="flex items-start gap-2 text-text-primary group-hover:text-text-primary transition-colors">
                        {sub.speaker && <SpeakerPicker inTable cue={sub} choices={choices} />}
                        <span className="min-w-0 break-words whitespace-pre-wrap"><HighlightedText text={sub.text} query={query} /></span>
                      </span>
                    )}
                  </td>
                  {dual && <td className="min-w-0 overflow-hidden px-3 py-2 border-b border-[rgba(0,0,0,0.04)]" tabIndex={-1} aria-label={`字幕 ${sub.id} 译文，按回车编辑`} onKeyDown={(event) => { if (event.key === "Enter" && event.target === event.currentTarget) { event.preventDefault(); startEdit(sub.id, "translated", sub.translated); } }} onDoubleClick={(e) => { e.stopPropagation(); startEdit(sub.id, "translated", sub.translated); }}>
                    {editingCell?.id === sub.id && editingCell?.field === "translated" ? (
                      <textarea ref={editInputRef} autoFocus rows={1} aria-label={`编辑字幕 ${sub.id} 译文`} className="inline-edit text-accent" value={editValue} onChange={(e) => { setEditValue(e.target.value); if (editDraft.current) { editDraft.current.value = e.target.value; pendingEdit(editDraft.current); } }} onBlur={() => commitEdit(editingCell.token)} onKeyDown={editKeyDown} onClick={(e) => e.stopPropagation()} />
                    ) : (
                      <span className="block min-w-0 break-words whitespace-pre-wrap text-text-primary transition-colors">
                        {sub.translated.trim() ? <HighlightedText text={sub.translated} query={query} /> : <span className="text-text-muted text-[13px]">待翻译</span>}
                      </span>
                    )}
                  </td>}
                </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>

      {selectedIds.size > 0 && <div className="selection-dock glass-surface" role="region" aria-label="选中字幕操作">
        <span>已选 <strong>{selectedIds.size}</strong> 条</span>
        <div className="flex items-center gap-2"><button onClick={mergeSelected} disabled={isProcessing || selectedIds.size < 2}>合并</button><button onClick={deleteSelected}>删除</button><button onClick={deselectAll} aria-label="取消选择"><Icon icon="solar:close-circle-linear" width={16} />取消选择</button></div>
      </div>}

      {/* Status bar */}
      {subtitles.length > 0 && (
        <div className="flex items-center justify-between subtitle-status px-4 py-2 border-t border-border bg-[rgba(0,0,0,0.015)]">
          <div className="flex items-center gap-3">
            <span className="text-[11px] text-text-muted">{subtitles.length} 条字幕</span>
            {dual && <span>{translatedCount} 已翻译</span>}
            <button className="attach-sound" title={audio.media || "选择与字幕时间轴对应的音视频文件"} onClick={() => void audio.attach()}>
              <Icon icon="solar:headphones-round-linear" width={14} />{audio.media ? "更换原声" : "关联原声"}
            </button>
            {subtitleFile && !recovered && <button title={subtitleFile} onClick={() => void revealSubtitle(subtitleFile).catch((err: Error) => setError(err.message))}>显示文件位置</button>}
          </div>
          <div className="flex items-center gap-4">
            <span className="text-[11px] text-text-muted">空格 回听　⇧空格 选择　↩ 编辑　⇧↩ 换行</span>
            <div className="flex items-center gap-2">
              {!dual ? <span>原文</span> : translatedCount === subtitles.length ? (
                <><span className="w-1.5 h-1.5 rounded-full bg-emerald-500" /><span className="text-[11px] text-emerald-600">译文已填满</span></>
              ) : (
                <><span className="w-1.5 h-1.5 rounded-full bg-amber-400" /><span className="text-[11px] text-text-muted">待翻译</span></>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function HighlightedText({ text, query }: { text: string; query: string }) {
  const needle = query.trim();
  if (!needle) return text;
  const escaped = needle.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return text.split(new RegExp(`(${escaped})`, "gi")).map((part, index) => index % 2
    ? <mark key={index}>{part}</mark> : part);
}
