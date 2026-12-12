import { AlertTriangle, HelpCircle, Info, ShieldCheck, Sparkles } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import type { LanguageSpan, ProtectedToken } from "../types/masrinlp";
import { buildHighlightSegments, detectTextDirection } from "../utils/unicode";
import { cn } from "../utils/cn";

const CATEGORY_COLORS: Record<string, string> = {
  ARABIC: "bg-emerald-100 text-emerald-950 border-emerald-300 dark:bg-emerald-950/60 dark:text-emerald-200 dark:border-emerald-700",
  FRANCO: "bg-sky-100 text-sky-950 border-sky-300 dark:bg-sky-950/60 dark:text-sky-200 dark:border-sky-700",
  ENGLISH: "bg-indigo-100 text-indigo-950 border-indigo-300 dark:bg-indigo-950/60 dark:text-indigo-200 dark:border-indigo-700",
  URL: "bg-amber-100 text-amber-950 border-amber-300 dark:bg-amber-950/60 dark:text-amber-200 dark:border-amber-700",
  EMAIL: "bg-amber-100 text-amber-950 border-amber-300 dark:bg-amber-950/60 dark:text-amber-200 dark:border-amber-700",
  NUMBER: "bg-slate-200 text-slate-950 border-slate-300 dark:bg-slate-700 dark:text-slate-100 dark:border-slate-600",
  MENTION: "bg-teal-100 text-teal-950 border-teal-300 dark:bg-teal-950/60 dark:text-teal-200 dark:border-teal-700",
  HASHTAG: "bg-teal-100 text-teal-950 border-teal-300 dark:bg-teal-950/60 dark:text-teal-200 dark:border-teal-700",
  EMOJI: "bg-purple-100 text-purple-950 border-purple-300 dark:bg-purple-950/60 dark:text-purple-200 dark:border-purple-700",
  AMBIGUOUS: "bg-rose-100 text-rose-950 border-rose-300 dark:bg-rose-950/60 dark:text-rose-200 dark:border-rose-700",
  UNKNOWN: "bg-rose-100 text-rose-950 border-rose-300 dark:bg-rose-950/60 dark:text-rose-200 dark:border-rose-700",
};

const CATEGORY_LABELS_AR: Record<string, string> = {
  ARABIC: "خط عربي",
  ARABIC_SCRIPT: "خط عربي",
  FRANCO: "فرانكو",
  ENGLISH: "إنجليزي",
  MIXED_TOKEN: "مختلط",
  URL: "رابط",
  EMAIL: "بريد",
  NUMBER: "رقم",
  MENTION: "إشارة",
  HASHTAG: "وسم",
  EMOJI: "إيموجي",
  AMBIGUOUS: "غامض",
  UNKNOWN: "غير معروف",
};

export function TokenHighlighter({
  originalText,
  detectedLanguage,
  spans,
  protectedTokens,
  compact = false,
}: {
  originalText: string;
  detectedLanguage: string;
  spans: LanguageSpan[];
  protectedTokens: ProtectedToken[];
  compact?: boolean;
}) {
  const { prefs } = useAppContext();
  const segments = buildHighlightSegments(originalText, spans);

  // Partition uncertainty strictly by genuine backend behavior (never claim transliterated tokens were retained)
  const ambiguousRetained = spans.filter((s) => s.category === "AMBIGUOUS");
  const unknownRetained = spans.filter((s) => s.category === "UNKNOWN");
  const contextFrancoTransliterated = spans.filter((s) => s.is_uncertain && s.category === "FRANCO");
  const contextEnglishPreserved = spans.filter((s) => s.is_uncertain && s.category === "ENGLISH");

  const isArabicDominant = detectedLanguage.includes("arabic") && !detectedLanguage.includes("franco");

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-600 dark:text-slate-300">
            {prefs.locale === "ar" ? "التصنيف العام:" : "Detected Profile:"}
          </span>
          <span
            dir="ltr"
            className="px-2.5 py-0.5 rounded-full text-xs font-mono font-semibold bg-slate-100 dark:bg-navy-900 text-slate-800 dark:text-slate-200 border border-slate-200 dark:border-slate-700"
          >
            {detectedLanguage}
          </span>
          {protectedTokens.length > 0 && (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium bg-indigo-50 dark:bg-indigo-950/40 text-indigo-800 dark:text-indigo-200 border border-indigo-200 dark:border-indigo-800">
              <ShieldCheck className="w-3.5 h-3.5" aria-hidden="true" />
              <span>
                {protectedTokens.length}{" "}
                {prefs.locale === "ar" ? "رموز محمية" : "protected tokens"}
              </span>
            </span>
          )}
        </div>
      </div>

      {/* Exact offset rendering without HTML injection */}
      <div
        dir={detectTextDirection(originalText)}
        className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3.5 text-base leading-relaxed flex flex-wrap gap-y-2 items-baseline"
      >
        {segments.map((seg, idx) =>
          seg.span ? (
            <span
              key={`${seg.span.start}-${seg.span.end}-${idx}`}
              title={`${seg.span.category} [${seg.span.start}:${seg.span.end}] — ${seg.span.evidence.join(", ")}`}
              className={cn(
                "inline-flex items-center gap-1.5 px-2 py-0.5 rounded border text-xs sm:text-sm mx-0.5",
                CATEGORY_COLORS[seg.span.category] ??
                  "bg-slate-100 text-slate-800 border-slate-300 dark:bg-navy-800 dark:text-slate-200 dark:border-slate-600"
              )}
            >
              <span>{seg.text}</span>
              <span className="text-[10px] font-mono opacity-80 uppercase">
                {prefs.locale === "ar"
                  ? CATEGORY_LABELS_AR[seg.span.category] ?? seg.span.category
                  : seg.span.category}
              </span>
            </span>
          ) : (
            <span key={`gap-${idx}`} className="whitespace-pre-wrap text-slate-700 dark:text-slate-300">
              {seg.text}
            </span>
          )
        )}
      </div>

      {isArabicDominant && (
        <div className="flex items-start gap-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900/60 px-3 py-2 text-xs text-slate-600 dark:text-slate-300">
          <Info className="w-4 h-4 shrink-0 mt-0.5 text-slate-500 dark:text-slate-400" aria-hidden="true" />
          <span>
            {prefs.locale === "ar"
              ? "تنويه علمي: التعرف على الخط العربي يحدد نظام الكتابة ولا يُثبت بالضرورة أن اللهجة مصرية دون قرائن معجمية."
              : "Linguistic caveat: Arabic script detection identifies script family and does not by itself prove Egyptian dialect."}
          </span>
        </div>
      )}

      {/* Honest, granular resolution status notices */}
      {contextFrancoTransliterated.length > 0 && (
        <div className="flex items-start gap-2 rounded-lg border border-sky-300 dark:border-sky-700 bg-sky-50 dark:bg-sky-950/30 px-3 py-2 text-xs text-sky-950 dark:text-sky-200">
          <Sparkles className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <div>
            <span className="font-semibold">
              {prefs.locale === "ar"
                ? "رموز فرانكو مُستنتَجة سياقيًا (صُنِّفت وأُرسلت للتحويل):"
                : "Contextually inferred Franco tokens (classified from neighbor context and transliterated):"}
            </span>{" "}
            <span dir="ltr" className="font-mono">
              {contextFrancoTransliterated.map((u) => u.text).join(", ")}
            </span>
          </div>
        </div>
      )}

      {contextEnglishPreserved.length > 0 && (
        <div className="flex items-start gap-2 rounded-lg border border-indigo-300 dark:border-indigo-700 bg-indigo-50 dark:bg-indigo-950/30 px-3 py-2 text-xs text-indigo-950 dark:text-indigo-200">
          <Info className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <div>
            <span className="font-semibold">
              {prefs.locale === "ar"
                ? "رموز إنجليزية محتملة مُستنتَجة سياقيًا (مُحمية من التحويل):"
                : "Contextually inferred English tokens (preserved without transliteration):"}
            </span>{" "}
            <span dir="ltr" className="font-mono">
              {contextEnglishPreserved.map((u) => u.text).join(", ")}
            </span>
          </div>
        </div>
      )}

      {ambiguousRetained.length > 0 && (
        <div className="flex items-start gap-2 rounded-lg border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/30 px-3 py-2 text-xs text-amber-950 dark:text-amber-200">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <div>
            <span className="font-semibold">
              {prefs.locale === "ar"
                ? "رموز غامضة أُبقيت كما هي دون تحويل:"
                : "Ambiguous tokens preserved unchanged:"}
            </span>{" "}
            <span dir="ltr" className="font-mono">
              {ambiguousRetained
                .map((u) => `${u.text} (${u.possible_categories.join("/") || u.category})`)
                .join(", ")}
            </span>
          </div>
        </div>
      )}

      {unknownRetained.length > 0 && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-300 dark:border-rose-700 bg-rose-50 dark:bg-rose-950/30 px-3 py-2 text-xs text-rose-950 dark:text-rose-200">
          <HelpCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <div>
            <span className="font-semibold">
              {prefs.locale === "ar"
                ? "رموز غير معروفة أُبقيت دون تحويل:"
                : "Unknown tokens preserved unchanged:"}
            </span>{" "}
            <span dir="ltr" className="font-mono">
              {unknownRetained.map((u) => u.text).join(", ")}
            </span>
          </div>
        </div>
      )}

      {!compact && spans.length > 0 && (
        <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-700">
          <table className="w-full text-xs text-left rtl:text-right border-collapse">
            <thead className="bg-slate-100 dark:bg-navy-900 text-slate-700 dark:text-slate-200">
              <tr>
                <th className="px-3 py-2 font-semibold">{prefs.locale === "ar" ? "الرمز" : "Token"}</th>
                <th className="px-3 py-2 font-semibold">{prefs.locale === "ar" ? "التصنيف" : "Category"}</th>
                <th className="px-3 py-2 font-semibold">{prefs.locale === "ar" ? "حالة القرار" : "Resolution"}</th>
                <th className="px-3 py-2 font-semibold">{prefs.locale === "ar" ? "الموضع" : "Span"}</th>
                <th className="px-3 py-2 font-semibold">{prefs.locale === "ar" ? "الأدلة" : "Evidence"}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-700/70">
              {spans.map((sp, i) => (
                <tr key={`${sp.start}-${i}`} className="bg-white dark:bg-navy-800">
                  <td className="px-3 py-1.5 font-mono font-medium">{sp.text}</td>
                  <td className="px-3 py-1.5">
                    <span className={cn("px-1.5 py-0.5 rounded border text-[11px] font-mono", CATEGORY_COLORS[sp.category] ?? "")}>
                      {sp.category}
                    </span>
                  </td>
                  <td className="px-3 py-1.5 text-slate-600 dark:text-slate-300">
                    {sp.category === "AMBIGUOUS" || sp.category === "UNKNOWN"
                      ? prefs.locale === "ar"
                        ? "أُبقي كما هو"
                        : "Preserved unchanged"
                      : sp.is_uncertain && sp.category === "FRANCO"
                        ? prefs.locale === "ar"
                          ? "استنتاج سياقي → حُوِّل"
                          : "Contextually inferred -> Transliterated"
                        : sp.category === "FRANCO"
                          ? prefs.locale === "ar"
                            ? "حُوِّل عبر ByT5"
                            : "Transliterated"
                          : prefs.locale === "ar"
                            ? "محمي"
                            : "Preserved"}
                  </td>
                  <td className="px-3 py-1.5 font-mono text-slate-500 dark:text-slate-400" dir="ltr">
                    [{sp.start}, {sp.end})
                  </td>
                  <td className="px-3 py-1.5 text-slate-600 dark:text-slate-300 font-mono text-[11px]">
                    {sp.evidence.join(", ") || "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
