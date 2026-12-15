import { describe, expect, it } from "vitest";
import { isTextComposition, locateSubtitle, navigationShortcut, replaceSubtitleText, searchSubtitles, timestampSeconds } from "./subtitleNavigation";
const cues = [
  { id: 1, start: "00:00:01.000", end: "00:00:02.000", text: "Ford Ranger Raptor", translated: "福特 Ranger Raptor" },
  { id: 475, start: "00:27:03,881", end: "00:27:06,914", text: "one of the softest consoles I've felt", translated: "我摸过最软的中央扶手之一" },
];
describe("direct subtitle navigation", () => {
  it.each(["475", "#475", "27:03.881", "00:27:03,881", "27:05"])("locates the reported cue with %s", (value) => expect(locateSubtitle(cues, value)).toBe(475));
  it.each(["0", "476", "27:99", "-1", "27:03.1234", "1e3", "<script>", "28:00"])("rejects missing or invalid destinations %s", (value) => expect(locateSubtitle(cues, value)).toBeNull());
  it("navigates a real gap to the next cue and preserves millisecond precision", () => {
    expect(locateSubtitle(cues, "00:03")).toBe(475);
    expect(timestampSeconds("27:03.8")).toBe(1623.8);
    expect(timestampSeconds("01:27:03.008")).toBe(5223.008);
    expect(timestampSeconds("01:60:00")).toBeNull();
  });
  it("searches both languages without interpreting expressions", () => {
    expect(searchSubtitles(cues, "rApToR")).toEqual([1]);
    expect(searchSubtitles(cues, "摸过")).toEqual([475]);
    expect(searchSubtitles(cues, ".*")).toEqual([]);
    expect(searchSubtitles(cues, " ")).toEqual([]);
  });
  it("replaces only the requested field and treats replacement syntax literally", () => {
    const before = [{ ...cues[0], translated: "$5 + $5" }];
    const result = replaceSubtitleText(before, "$5", "$&", "translated");
    expect(result[0].translated).toBe("$& + $&");
    expect(result[0].text).toBe(cues[0].text);
    expect(before[0].translated).toBe("$5 + $5");
    expect(replaceSubtitleText(cues, "Ranger", "Bronco", "text", new Set([475]))).toEqual(cues);
  });
  it("respects the system minimize shortcut and distinguishes redo", () => {
    const event = { metaKey: true, ctrlKey: false, altKey: false, shiftKey: false, key: "m" };
    expect(navigationShortcut(event)).toBeNull();
    expect(navigationShortcut({ ...event, shiftKey: true })).toBe("merge");
    expect(navigationShortcut({ ...event, key: "Z", shiftKey: true })).toBe("redo");
    expect(navigationShortcut({ ...event, key: "f" })).toBe("find");
    expect(navigationShortcut({ ...event, key: "f", isComposing: true })).toBeNull();
  });
  it.each([{isComposing:true}, {keyCode:229}])("does not interrupt a composing input: %j", (event) => expect(isTextComposition(event)).toBe(true));
});
