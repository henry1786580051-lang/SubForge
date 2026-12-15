import { describe, expect, it } from "vitest";
import { analyzeSubtitleQuality } from "../features/workflow/quality";
import { priorityOf, applyLocalRepair, buildReviewIssues, captureDocumentReview, localRepairWindow } from "./subtitleReview";
const cues = [
  { id: 475, start: "00:27:03.881", end: "00:27:05.849", text: "one of the softest consoles", translated: "我摸过最软的之一" },
  { id: 476, start: "00:27:05.889", end: "00:27:06.914", text: "I've ever felt in my life.", translated: "我这辈子摸过的里面" },
];
const report = { quality_review: { structure: { status: "needs_review", unresolved_boundaries: [475, 475, -1, "476"] } } };
describe("document-bound review findings", () => {
  it("keeps an imported file distinct from a reviewed result", () => {
    expect(captureDocumentReview(null, cues).status).toBe("not_run");
    expect(captureDocumentReview({ quality_review: { structure: { status: "passed" } } }, cues).status).toBe("checked");
  });
  it("creates one actionable source-backed pair from actual backend metadata", () => {
    const state = captureDocumentReview(report, cues);
    const issues = buildReviewIssues(cues, analyzeSubtitleQuality(cues), state);
    expect(state.findings).toHaveLength(1);
    expect(issues[0]).toMatchObject({ kind: "structure", ids: [475,476], acknowledged: false });
  });
  it("invalidates a manual acknowledgement when either side is edited", () => {
    const state = captureDocumentReview(report, cues);
    const before = buildReviewIssues(cues, analyzeSubtitleQuality(cues), state)[0];
    state.acknowledgements[before.key] = before.fingerprint;
    expect(buildReviewIssues(cues, analyzeSubtitleQuality(cues), state)[0].acknowledged).toBe(true);
    const changed = [cues[0], { ...cues[1], translated: "新的译文" }];
    expect(buildReviewIssues(changed, analyzeSubtitleQuality(changed), state)[0].acknowledged).toBe(false);
  });
  it("follows source and timing after renumbering rather than attaching to the old id", () => {
    const state = captureDocumentReview(report, cues);
    const changed = cues.map((sub, index) => ({ ...sub, id: index + 3 }));
    expect(buildReviewIssues(changed, analyzeSubtitleQuality(changed), state)[0].ids).toEqual([3,4]);
  });
  it("retains a finding after merge and keeps a deleted interval unlocated", () => {
    const state = captureDocumentReview(report, cues);
    const merged = [{ ...cues[0], id: 1, end: cues[1].end, text: cues.map(s => s.text).join(" ") }];
    expect(buildReviewIssues(merged, analyzeSubtitleQuality(merged), state)[0].ids).toEqual([1]);
    const unrelated = [{ ...cues[0], start: "00:40:00.000", end: "00:40:02.000" }];
    const issue = buildReviewIssues(unrelated, analyzeSubtitleQuality(unrelated), state)[0];
    expect(issue.ids).toEqual([]);
    expect(issue.acknowledged).toBe(false);
  });
  it("surfaces unrechecked recovery cues without duplicating missing-translation findings", () => {
    const state = captureDocumentReview({ quality_review: { recovery: { status: "partial", unchecked_indices: [475,476], missing_indices: [476] } } }, cues);
    expect(state.status).toBe("partial");
    expect(state.findings.map(s => s.originalId)).toEqual([475]);
  });
  it("retains a reported missing cue even when it is absent from the recovery file", () => {
    const state = captureDocumentReview({quality_review:{recovery:{status:"partial",missing_indices:[999]}}}, cues);
    const issue = buildReviewIssues(cues, analyzeSubtitleQuality(cues), state)[0];
    expect(issue).toMatchObject({kind:"missing",originalId:999,ids:[],acknowledged:false});
  });
});
describe("safe local repair", () => {
  it("updates translations only and leaves neighbours and the saved snapshot alone", () => {
    const fixed = cues.map((sub, index) => ({ ...sub, translated: index ? "是我这辈子摸过最软的之一" : "中央扶手相当柔软" }));
    expect(applyLocalRepair(cues, cues, fixed)).toEqual(fixed);
    expect(cues[1].translated).toBe("我这辈子摸过的里面");
  });
  it.each(["text", "start", "speaker", "translated"] as const)("rejects a stale %s snapshot", (field) => {
    const live = [{ ...cues[0], [field]: "changed" }, cues[1]];
    expect(applyLocalRepair(live, cues, cues)).toBeNull();
  });
  it("rejects changed ownership, missing or malformed result rows", () => {
    expect(applyLocalRepair(cues, cues, [cues[1], cues[0]])).toBeNull();
    expect(applyLocalRepair(cues, cues, [cues[0]])).toBeNull();
    expect(applyLocalRepair(cues, cues, [{ ...cues[0], translated: "" }, cues[1]])).toBeNull();
    expect(applyLocalRepair(cues, cues, [{ ...cues[0], translated: null } as never, cues[1]])).toBeNull();
  });
  it("bounds context and preserves a known speaker turn", () => {
    const all = Array.from({length:10}, (_,i) => ({ ...cues[0], id:i+1, speaker:i<5?"A":"B" }));
    expect(localRepairWindow(all, [3,4])).toHaveLength(4);
    expect(localRepairWindow(all, [5])).toEqual([all[4]]);
    expect(localRepairWindow(all, [1,10])).toEqual([]);
  });
});

describe("acoustic review", () => {
  it("keeps both neighbours and the exact gap after reindexing", () => {
    const gap = { start: 1625.85, end: 1625.88, reason: "final_export_gap" };
    const review = captureDocumentReview({coverage_issues:[gap, gap, {start: 3, end: 2}]}, cues);
    expect(review.findings).toHaveLength(1);
    const renumbered = cues.map((c,i) => ({ ...c, id: i+1 }));
    const issues = buildReviewIssues(renumbered, analyzeSubtitleQuality(renumbered), review);
    expect(issues[0]).toMatchObject({ kind:"coverage", ids:[1,2], range:{ start:1625.85,end:1625.88 } });
  });

  it("separates uncertain speakers and text from missing speech and reading advice", () => {
    const review = captureDocumentReview({ coverage_issues: [
      { start:1624, end:1624.9, reason:"uncertain_speaker_timing" },
      { start:1626, end:1626.2, reason:"suspected_non_speech_text" },
    ] }, cues);
    expect(review.findings.map(x => x.kind)).toEqual(["speaker","uncertain"]);
    expect(review.findings.map(x => priorityOf(x.kind))).toEqual(["check","check"]);
    expect(priorityOf("reading")).toBe("advice");
    expect(priorityOf("coverage")).toBe("critical");
  });
});

it("omits per-row missing findings for new transcripts but retains recovery gaps", () => {
  const source = cues.map(s => ({...s, translated:""}));
  const quality = analyzeSubtitleQuality(source);
  const imported = buildReviewIssues(source, quality, captureDocumentReview(null, source));
  expect(imported.filter(x => x.kind === "missing")).toEqual([]);
  const recovery = captureDocumentReview({quality_review:{recovery:{status:"partial", missing_indices:[477]}}},source);
  expect(buildReviewIssues(source, quality, recovery).some(x => x.originalId === 477 && !x.ids.length)).toBe(true);
});
