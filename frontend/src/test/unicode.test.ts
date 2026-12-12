import { describe, expect, it } from "vitest";
import {
  buildHighlightSegments,
  codePointLength,
  computeWordHighlights,
  detectTextDirection,
  sliceByCodePoints,
} from "../utils/unicode";

describe("Unicode code-point offsets and direction helpers", () => {
  it("slices surrogate-pair emojis identically to Python code-point indexing", () => {
    const sample = "😊 meeting";
    // UTF-16 `.slice(2, 9)` would break at surrogate boundary (`m` corrupted);
    // Python offsets treat "😊" as length 1 -> "meeting" is [2, 9)
    expect(codePointLength(sample)).toBe(9);
    expect(sliceByCodePoints(sample, 0, 1)).toBe("😊");
    expect(sliceByCodePoints(sample, 2, 9)).toBe("meeting");
  });

  it("handles NFD combining marks accurately in highlight segments", () => {
    const raw = "Cafe\u0301 review";
    const segments = buildHighlightSegments(raw, [
      {
        text: "Cafe\u0301",
        start: 0,
        end: 5,
        category: "ENGLISH",
        is_uncertain: false,
        possible_categories: [],
        evidence: ["lexicon"],
      },
      {
        text: "review",
        start: 6,
        end: 12,
        category: "ENGLISH",
        is_uncertain: false,
        possible_categories: [],
        evidence: ["lexicon"],
      },
    ]);
    expect(segments.map((s) => s.text).join("")).toBe(raw);
    expect(segments).toHaveLength(3);
    expect(segments[0].span?.category).toBe("ENGLISH");
    expect(segments[1].span).toBeNull();
    expect(segments[2].span?.text).toBe("review");
  });

  it("detects reading direction from strong script character and word diff highlights", () => {
    expect(detectTextDirection("انا مبسوطة")).toBe("rtl");
    expect(detectTextDirection("ana 3andy meeting")).toBe("ltr");
    const diffs = computeWordHighlights("انا عايزه القلم", "أنا عايزة القلم");
    expect(diffs.filter((d) => d.changed).map((d) => d.text)).toEqual(["أنا", "عايزة"]);
  });
});
