import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useAppStore } from "../store/appStore";
import { subtitlesApi } from "./api";
import { importSubtitleDocument } from "./documentOperations";
import {
  allowReplacement, checkpoint, documentDirty, pendingEdit, saveDocument, watchDocuments,
} from "./documentSession";
import { desktopState } from "./desktopChrome";

const segment = {id:1,start:"00:00:00,300",end:"00:00:03,001",text:"Greetings",translated:"你好",speaker:"Speaker 2"};
const state = useAppStore.getState;
const native = {
  checkpoint: vi.fn().mockResolvedValue(true),
  confirm_document: vi.fn().mockResolvedValue("cancel"),
  save_as_subtitle: vi.fn().mockResolvedValue({cancelled:true}),
  restore_draft: vi.fn().mockResolvedValue(null),
  desktop_ready: vi.fn().mockResolvedValue(true),
  finish_close: vi.fn().mockResolvedValue(true),
};
beforeEach(()=>{
  useAppStore.setState(useAppStore.getInitialState());
  state().setSubtitleFile("first.srt"); state().setSubtitles([segment]);
  vi.stubGlobal("window",Object.assign(new EventTarget(),{__pywebview_ready:true,pywebview:{api:native}}));
});
afterEach(async ()=>{
  pendingEdit(null);
  await checkpoint(true);
  vi.restoreAllMocks(); vi.clearAllMocks(); vi.unstubAllGlobals();
});

it("checkpoints an uncommitted field, then removes the checkpoint on Escape",async()=>{
  pendingEdit({id:1,field:"text",value:"Editing"});
  expect(desktopState().modified).toBe(true);
  await checkpoint();
  expect(native.checkpoint).toHaveBeenCalledWith(expect.any(Number),"first.srt",[{...segment,text:"Editing"}]);
  expect(state().subtitles[0].text).toBe("Greetings");
  pendingEdit(null); await checkpoint();
  expect(native.checkpoint).toHaveBeenLastCalledWith(expect.any(Number),"first.srt",null);
  expect(documentDirty()).toBe(false);
});

it("keeps the old path and dirty state on cancelled Save As, and switches both on success",async()=>{
  state().updateSubtitle(1,"text","Changed");
  expect(await saveDocument(true)).toBe(false);
  expect(state().subtitleFile).toBe("first.srt");
  expect(documentDirty()).toBe(true);
  native.save_as_subtitle.mockResolvedValueOnce({file_path:"copy.vtt"});
  expect(await saveDocument(true)).toBe(true);
  expect(state().subtitleFile).toBe("copy.vtt");
  expect(documentDirty()).toBe(false);
});

it("never marks a newer edit as saved while a write is still in flight",async()=>{
  state().updateSubtitle(1,"text","Snapshot");
  let complete!: ()=>void;
  vi.spyOn(subtitlesApi,"save").mockImplementationOnce(()=>new Promise(resolve=>{
    complete=()=>resolve({status:"ok",count:1,file_path:"first.srt"});
  }));
  const saving=saveDocument();
  state().updateSubtitle(1,"text","Newer");
  complete();
  expect(await saving).toBe(false);
  expect(state().savedSubtitles[0].text).toBe("Snapshot");
  expect(documentDirty()).toBe(true);
});

it("discards only after a replacement opened successfully",async()=>{
  state().updateSubtitle(1,"text","Unsaved");
  expect(await allowReplacement()).toBe(false);
  native.confirm_document.mockResolvedValueOnce("discard");
  await expect(importSubtitleDocument(async()=>{throw new Error("invalid");})).rejects.toThrow("invalid");
  expect(state().subtitles[0].text).toBe("Unsaved");
  expect(documentDirty()).toBe(true);
});

it("restores into a separate unsaved copy and never overwrites the original",async()=>{
  useAppStore.setState(useAppStore.getInitialState());
  native.restore_draft.mockResolvedValueOnce({name:"original.srt",segments:[segment]});
  const save=vi.spyOn(subtitlesApi,"save");
  const stop = watchDocuments();
  try {
    await vi.waitFor(()=>expect(native.desktop_ready).toHaveBeenCalledOnce());
    expect(state().recoveredDocument).toBe(true);
    expect(state().subtitleFile).toBe("original · 恢复稿.srt");
    expect(await saveDocument()).toBe(false);
    expect(save).not.toHaveBeenCalled();
    expect(documentDirty()).toBe(true);
  } finally { stop(); }
});

it("honors a cancelled close and removes the handler on teardown",async()=>{
  state().updateSubtitle(1,"text","Changed");
  const stop=watchDocuments();
  window.dispatchEvent(new Event("subforge:close"));
  await vi.waitFor(()=>expect(native.finish_close).toHaveBeenCalledWith(false));
  expect(native.confirm_document).toHaveBeenCalledWith("close","first.srt");
  stop();
  window.dispatchEvent(new Event("subforge:close"));
  expect(native.finish_close).toHaveBeenCalledOnce();
});

it("preserves pre-review edits on task interruption without journaling provisional results",async()=>{
  const stop = watchDocuments();
  try {
    state().updateSubtitle(1,"text","Original user edit");
    state().setIsProcessing(true);
    state().setPreviewSubtitles([{...segment,text:"Provisional output"}]);
    native.confirm_document.mockResolvedValueOnce("discard");
    window.dispatchEvent(new Event("subforge:close"));
    await vi.waitFor(()=>expect(native.finish_close).toHaveBeenCalledWith(true));
    expect(native.checkpoint).toHaveBeenCalledExactlyOnceWith(expect.any(Number),"first.srt",[{...segment,text:"Original user edit"}]);
  } finally { stop(); }
});

it("keeps the window open if a pre-review recovery write fails",async()=>{
  const stop=watchDocuments();
  try {
    state().updateSubtitle(1,"text","Edited");
    native.checkpoint.mockRejectedValueOnce(new Error("unavailable"));
    state().setIsProcessing(true);
    native.confirm_document.mockResolvedValueOnce("discard");
    window.dispatchEvent(new Event("subforge:close"));
    await vi.waitFor(()=>expect(native.finish_close).toHaveBeenCalledWith(false));
  } finally { stop(); }
});

it("detaches previews and restores the previous file, clean baseline and history",async()=>{
  state().updateSubtitle(1, "text", "Revised");
  const saved = state();
  saved.markSubtitlesSaved(saved.subtitles, saved.subtitleDocumentRevision);
  state().setIsProcessing(true);
  state().setPreviewSubtitles([{...segment,text:"B preview"}]);
  state().setPreviewSubtitles([{...segment,text:"B preview #2"}]);
  expect(state().subtitleFile).toBeNull();
  expect(await saveDocument()).toBe(false);
  state().setIsProcessing(false);
  expect(state().subtitleFile).toBe(saved.subtitleFile);
  expect(state().subtitles).toBe(saved.subtitles);
  expect(state().subtitleHistory).toBe(saved.subtitleHistory);
  expect(documentDirty()).toBe(false);
});
