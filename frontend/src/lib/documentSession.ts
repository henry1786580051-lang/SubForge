import { useAppStore } from "../store/appStore";
import { subtitlesApi, type SubtitleSegment } from "./api";
import { hasUnsavedSubtitles } from "./subtitleEdits";
import { captureDocumentReview } from "./subtitleReview";

type Draft = { id:number; field:"text"|"translated"; value:string };
type SessionBridge = {
  checkpoint?: (seq:number, name:string, rows:SubtitleSegment[] | null) => Promise<boolean>;
  open_preferences?: (tab:string) => Promise<boolean>;
  preferences_changed?: (appearance:string) => Promise<void>;
  close_preferences?: (logs:boolean) => Promise<void>;
  subtitle_menu?: () => Promise<void>;
  show_error?: (message:string) => Promise<boolean>;
  restore_draft?: () => Promise<{name:string; segments:SubtitleSegment[]} | null>;
  confirm_document?: (action:string, title:string) => Promise<"save"|"discard"|"cancel">;
  save_as_subtitle?: (name:string, rows:SubtitleSegment[], source?:string | null) => Promise<{file_path?:string; error?:string; cancelled?:boolean}>;
  finish_close?: (approved:boolean) => Promise<void>;
  desktop_ready?: () => Promise<void>;
  opened_document?: (path:string) => Promise<void>;
};

export function sessionBridge() {
  if (typeof window === "undefined") return;
  return (window as unknown as {pywebview?:{api?:SessionBridge}}).pywebview?.api;
}
const state = useAppStore.getState;
const set = useAppStore.setState;
const nameOf = (path:string | null) => path?.split(/[\\/]/).pop() || "字幕.srt";
let committing: (()=>void) | undefined;
let draft: Draft | null = null;
let revision = -1;
let journalTimer: ReturnType<typeof setTimeout> | undefined;
let lastSeq = 0;
let wrote = false;
let deciding = false;

export function bindEditor(commit:()=>void) {
  committing = commit;
  return () => {
    if (committing === commit) {
      if (revision === state().subtitleDocumentRevision) commit();
      committing = undefined;
      pendingEdit(null);
    }
  };
}
export function pendingEdit(edit:Draft | null) {
  draft = edit ? {...edit} : null;
  revision = state().subtitleDocumentRevision;
  const changed = !!edit && state().subtitles.some(s=>s.id===edit.id && s[edit.field]!==edit.value);
  if (state().draftChanged !== changed) set({draftChanged:changed});
  scheduleJournal();
}
export function commitPending() { committing?.(); }
export function documentDirty(s = state()) {
  return !!(s.draftChanged || s.recoveredDocument || (!s.previewOrigin && hasUnsavedSubtitles(s)));
}
function scheduleJournal() {
  if (!sessionBridge()?.checkpoint || journalTimer !== undefined) return;
  // Bound the time at risk even when continuously typing.
  journalTimer = setTimeout(() => { void checkpoint(); }, 350);
}
export async function checkpoint(discard = false, s = state()) {
  clearTimeout(journalTimer);
  journalTimer = undefined;
  const native = sessionBridge();
  if (!native?.checkpoint) return false;
  if (!discard && (s.isProcessing || s.documentLoading)) return false;
  const edit = revision === s.subtitleDocumentRevision ? draft : null;
  const keep = !discard && !!s.subtitleFile && documentDirty(s);
  if (!keep && !wrote) return true;
  const rows = keep ? (edit ? s.subtitles.map(c=>c.id===edit.id ? {...c,[edit.field]:edit.value} : c) : s.subtitles) : null;
  wrote = keep;
  try {
    return await native.checkpoint(++lastSeq,nameOf(s.subtitleFile),rows);
  } catch {
    wrote = true;
    state().setError("恢复稿写入失败，请手动保存字幕。");
    return false;
  }
}

export async function saveDocument(copy = false): Promise<boolean> {
  commitPending();
  const s = state();
  if (!s.subtitleFile || s.subtitleSaving || s.documentLoading || s.isProcessing) return false;
  set({subtitleSaving:true});
  try {
    const native = sessionBridge();
    let path: string;
    if (copy || s.recoveredDocument) {
      if (!native?.save_as_subtitle) throw new Error("请使用导出功能另存字幕。");
      const result = await native.save_as_subtitle(nameOf(s.subtitleFile),s.subtitles,s.recoveredDocument ? null : s.subtitleFile);
      if (result.cancelled) return false;
      if (!result.file_path) throw new Error(result.error || "另存字幕失败");
      path = result.file_path;
    } else {
      path = (await subtitlesApi.save(s.subtitleFile,s.subtitles)).file_path || s.subtitleFile;
    }
    if (s.subtitleDocumentRevision !== state().subtitleDocumentRevision) return false;
    state().markSubtitlesSaved(s.subtitles,s.subtitleDocumentRevision,path);
    void native?.opened_document?.(path).catch(()=>{});
    await checkpoint();
    state().addToast(path === s.subtitleFile ? "字幕已保存" : "已保存到 " + nameOf(path),"success");
    return !documentDirty();
  } catch (error) {
    const message = error instanceof Error ? error.message : "字幕保存失败";
    if (!await sessionBridge()?.show_error?.(message).catch(()=>false)) state().setError(message);
    return false;
  } finally { set({subtitleSaving:false}); }
}

// Nothing is discarded until the next document has loaded, or the close was approved.
export async function allowReplacement(closing=false): Promise<boolean> {
  commitPending();
  const s = state();
  if (deciding || s.documentLoading || s.subtitleSaving) return false;
  if (!documentDirty(s)) return true;
  const native = sessionBridge();
  if (!native?.confirm_document) throw new Error("请先保存当前字幕的修改，再导入新字幕。");
  deciding = true;
  try {
    const choice = await native.confirm_document(closing?"close":"replace",nameOf(s.subtitleFile));
    if (s.subtitles !== state().subtitles || state().draftChanged || s.subtitleDocumentRevision !== state().subtitleDocumentRevision) return false;
    return choice === "discard" || (choice === "save" && await saveDocument());
  } finally { deciding = false; }
}

export function watchDocuments() {
  const host = window as Window & {
    __pywebview_ready?: boolean;
    __subforgeConfirmClose?: () => Promise<boolean>;
  };
  let connected = false;
  const connect = async () => {
    const native = sessionBridge();
    if (connected || !host.__pywebview_ready || !native?.desktop_ready) return;
    connected = true;
    try {
      if (!state().subtitleFile && !state().isProcessing && !state().documentLoading) {
        const restore = await native.restore_draft?.();
        if (restore && !state().subtitleFile && !state().isProcessing && !state().documentLoading) {
          wrote = true;
          const title = nameOf(restore.name).replace(/(?: · 恢复稿)?(\.(?:srt|vtt|ass))$/i," · 恢复稿$1");
          set({subtitleFile:title,subtitles:restore.segments,savedSubtitles:[],recoveredDocument:true,
            subtitleDocumentRevision:state().subtitleDocumentRevision+1,subtitleHistory:[],subtitleFuture:[],
            documentReview:captureDocumentReview(null,restore.segments),selectedIds:new Set(),reviewMedia:null,
            activeView:"workflow",step:"subtitle"});
        }
      }
    } catch { state().setError("未能读取恢复稿，原文件未改动。"); }
    finally { await native.desktop_ready(); }
  };
  // Local subtitle review may start from unsaved edits. Other tasks create
  // provisional output that must never overwrite a user's recovery snapshot.
  let enteredWithEdits = false;
  let beforeTask: Promise<boolean> | undefined;
  const confirmClose = async () => {
    const native = sessionBridge();
    let approved=false;
    try {
      if (state().documentLoading || state().subtitleSaving) { state().addToast("请等待文件读写完成","info"); return false; }
      if (state().isProcessing) {
        approved = await native?.confirm_document?.("task","") === "discard" && state().isProcessing;
      } else approved = await allowReplacement(true);
      if (approved) {
        if (state().isProcessing && enteredWithEdits) {
          const protectedEdits = await beforeTask;
          // If the task completed while we waited, confirm its new edits separately.
          if (!state().isProcessing || !protectedEdits) return false;
        } else await checkpoint(true);
      }
    } catch (e) { state().setError(String(e)); }
    return approved;
  };
  host.__subforgeConfirmClose = confirmClose;
  const close = async () => {
    const approved = await confirmClose();
    await sessionBridge()?.finish_close?.(approved);
  };
  const unsubscribe = useAppStore.subscribe((s,prev)=>{
    if (s.isProcessing && !prev.isProcessing) {
      enteredWithEdits = documentDirty(prev) && !!prev.subtitleFile;
      beforeTask = enteredWithEdits ? checkpoint(false,prev) : undefined;
    }
    if (s.subtitleFile !== (prev.previewOrigin?.subtitleFile ?? prev.subtitleFile) && s.subtitleFile && !s.recoveredDocument)
      void sessionBridge()?.opened_document?.(s.subtitleFile).catch(()=>{});
    if (s.subtitles!==prev.subtitles || s.savedSubtitles!==prev.savedSubtitles ||
        s.documentLoading!==prev.documentLoading || s.isProcessing!==prev.isProcessing) scheduleJournal();
  });
  window.addEventListener("subforge:close",close);
  window.addEventListener("pywebviewready",connect);
  void connect();
  return () => {
    delete host.__subforgeConfirmClose;
    unsubscribe();
    window.removeEventListener("subforge:close",close);
    window.removeEventListener("pywebviewready",connect);
  };
}
