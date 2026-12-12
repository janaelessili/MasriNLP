import type { LanguageSpan } from "../types/masrinlp";

const ARABIC_CHAR_RE = /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]/;
const LATIN_CHAR_RE = /[A-Za-z]/;

/**
 * Determine reading direction (`rtl` vs `ltr`) from the first strong script character.
 */
export function detectTextDirection(text: string): "rtl" | "ltr" {
  for (const ch of Array.from(text)) {
    if (ARABIC_CHAR_RE.test(ch)) return "rtl";
    if (LATIN_CHAR_RE.test(ch)) return "ltr";
  }
  return "ltr";
}

/**
 * Count Unicode code points consistently with Python `len(str)`.
 */
export function codePointLength(text: string): number {
  return Array.from(text).length;
}

/**
 * Slice a JS string using Python-originating Unicode code-point offsets
 * so emojis (surrogate pairs) and combining characters align accurately.
 */
export function sliceByCodePoints(text: string, startCp: number, endCp: number): string {
  const cps = Array.from(text);
  const s = Math.max(0, Math.min(cps.length, startCp));
  const e = Math.max(s, Math.min(cps.length, endCp));
  return cps.slice(s, e).join("");
}

export interface HighlightSegment {
  text: string;
  span: LanguageSpan | null;
}

/**
 * Partition `originalText` into exact, ordered, non-overlapping segments using API code-point spans.
 */
export function buildHighlightSegments(
  originalText: string,
  spans: LanguageSpan[]
): HighlightSegment[] {
  if (!originalText || !spans.length) {
    return originalText ? [{ text: originalText, span: null }] : [];
  }
  const cps = Array.from(originalText);
  const sorted = [...spans]
    .filter((s) => Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start)
    .sort((a, b) => a.start - b.start);

  const segments: HighlightSegment[] = [];
  let cursor = 0;

  for (const sp of sorted) {
    const start = Math.max(cursor, Math.min(cps.length, sp.start));
    const end = Math.max(start, Math.min(cps.length, sp.end));
    if (start > cursor) {
      segments.push({ text: cps.slice(cursor, start).join(""), span: null });
    }
    if (end > start) {
      segments.push({ text: cps.slice(start, end).join(""), span: sp });
      cursor = end;
    }
  }
  if (cursor < cps.length) {
    segments.push({ text: cps.slice(cursor).join(""), span: null });
  }
  return segments;
}

export interface DiffPart {
  text: string;
  changed: boolean;
}

/**
 * Compute lightweight token-level additions/normalizations between original and normalized Arabic.
 */
export function computeWordHighlights(originalText: string, normalizedText: string): DiffPart[] {
  if (!normalizedText) return [];
  const origSet = new Set(originalText.trim().split(/\s+/).filter(Boolean));
  const normWords = normalizedText.trim().split(/(\s+)/);
  return normWords.map((token) => {
    if (!token.trim()) return { text: token, changed: false };
    return { text: token, changed: !origSet.has(token) };
  });
}

export async function copyToClipboard(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      return false;
    }
  }
  return false;
}
