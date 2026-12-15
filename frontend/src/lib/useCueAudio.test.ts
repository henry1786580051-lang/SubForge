import { describe, expect, it } from "vitest";
import { cueRange, formatReviewTime, timestampSeconds } from "./subtitleNavigation";

describe("cue audition", () => {
  it("rounds milliseconds and caps individual requests", () => {
    expect(cueRange({start:"00:01:11,780",end:"00:01:12.470"})).toEqual({start_ms:71780,duration_ms:690});
    expect(cueRange({start:"01:11.780",end:"02:12.470"})).toEqual({start_ms:71780,duration_ms:30000});
  });
  it("ignores invalid and reversed intervals", () => {
    expect(cueRange({start:"?",end:"02:12.470"})).toBeNull();
    expect(cueRange({start:"02:12.470",end:"02:12.470"})).toBeNull();
    expect(cueRange({start:"02:13.470",end:"02:12.470"})).toBeNull();
  });
  it("does not wrap elapsed time at midnight", () => {
    expect(timestampSeconds(formatReviewTime(90061.789))).toBe(90061.789);
  });
});
