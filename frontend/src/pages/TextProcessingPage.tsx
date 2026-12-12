import { useEffect, useState } from "react";
import { Info } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import { apiClient } from "../api/client";
import { useInferenceRequest } from "../hooks/useInferenceRequest";
import type { AllowedProfile, UnifiedAnalysisResponse } from "../types/masrinlp";
import { TextComposer } from "../components/TextComposer";
import { TokenHighlighter } from "../components/TokenHighlighter";
import { CopyButton } from "../components/CopyButton";
import { TechnicalDetailsCard } from "../components/TechnicalDetailsCard";
import { computeWordHighlights, detectTextDirection } from "../utils/unicode";
import { cn } from "../utils/cn";

type ProcessingMode = "detect_language" | "normalize";

export function TextProcessingPage() {
  const { prefs, t } = useAppContext();
  const [text, setText] = useState("انا عايزه القلم بتاع el meeting بكرة https://masrinlp.eg");
  const [mode, setMode] = useState<ProcessingMode>("detect_language");
  const [profile, setProfile] = useState<AllowedProfile>(prefs.preferredPipelineProfile);

  useEffect(() => {
    setProfile(prefs.preferredPipelineProfile);
  }, [prefs.preferredPipelineProfile]);

  // Separate request hooks ensure Language Detection and Normalization state remain strictly independent
  const detectReq = useInferenceRequest<UnifiedAnalysisResponse>();
  const normReq = useInferenceRequest<UnifiedAnalysisResponse>();
  const activeReq = mode === "detect_language" ? detectReq : normReq;

  const handleRun = () => {
    if (mode === "detect_language") {
      void detectReq.run((signal) =>
        apiClient.detectLanguage({ text, pipeline_profile: profile }, signal)
      );
    } else {
      void normReq.run((signal) =>
        apiClient.normalize({ text, pipeline_profile: profile }, signal)
      );
    }
  };

  const data = activeReq.data;
  const diffParts =
    data && mode === "normalize"
      ? computeWordHighlights(data.original_text, data.normalized_text)
      : [];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => setMode("detect_language")}
          className={cn(
            "px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold border transition-colors",
            mode === "detect_language"
              ? "bg-emeraldBrand text-white border-emeraldBrand"
              : "bg-white dark:bg-navy-800 border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-navy-700/50"
          )}
        >
          {prefs.locale === "ar"
            ? "1. كشف اللغة والرموز (0 نماذج عصبية)"
            : "1. Language Detection (0 Neural Loads)"}
        </button>
        <button
          type="button"
          onClick={() => setMode("normalize")}
          className={cn(
            "px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold border transition-colors",
            mode === "normalize"
              ? "bg-emeraldBrand text-white border-emeraldBrand"
              : "bg-white dark:bg-navy-800 border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-navy-700/50"
          )}
        >
          {prefs.locale === "ar"
            ? "2. التطبيع التحفظي للعرض (0 نماذج عصبية)"
            : "2. Conservative Display Normalization (0 Neural Loads)"}
        </button>
      </div>

      <TextComposer
        value={text}
        onChange={setText}
        onSubmit={handleRun}
        onCancel={activeReq.cancel}
        loading={activeReq.loading}
        error={activeReq.error}
        cancelledNotice={activeReq.cancelledNotice}
        submitLabel={
          mode === "detect_language"
            ? prefs.locale === "ar"
              ? "فحص اللغة ومواضع الرموز"
              : "Detect Language & Spans"
            : prefs.locale === "ar"
              ? "تطبيق التطبيع التحفظي"
              : "Normalize Display Text"
        }
        controlsSlot={
          <div className="flex flex-wrap items-center gap-4 text-xs">
            <label className="flex items-center gap-2">
              <span className="font-semibold text-slate-700 dark:text-slate-200">{t.common.profile}:</span>
              <select
                value={profile}
                onChange={(e) => setProfile(e.target.value as AllowedProfile)}
                className="rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 px-2.5 py-1.5"
              >
                <option value="improved">{t.profiles.improved}</option>
                <option value="legacy">{t.profiles.legacy}</option>
              </select>
            </label>
            <span className="text-slate-600 dark:text-slate-300">
              {mode === "normalize"
                ? prefs.locale === "ar"
                  ? "يطبق تطبيع العرض التحفظي الذي يحافظ على اللهجة والنفي والرموز المحمية دون تحويل الفرانكو."
                  : "Applies conservative display normalization preserving Egyptian dialect, negation, and protected spans (no ByT5 transliteration)."
                : prefs.locale === "ar"
                  ? "يحلل النص الأصلي كما أُدخل ويميّز بين السياقي والغامض والمحمي بدقة."
                  : "Inspects raw user text deterministically, distinguishing lexical anchors, contextually inferred tokens, ambiguous tokens, and protected spans."}
            </span>
          </div>
        }
      />

      {data && (
        <div className="space-y-4">
          {mode === "normalize" && data.task_statuses.normalization === "completed" && (
            <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                  {prefs.locale === "ar" ? "نتيجة التطبيع التحفظي" : "Conservative Normalization Output"}
                </h3>
                <CopyButton text={data.normalized_text} />
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-base">
                <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3.5 space-y-1">
                  <div className="text-[11px] font-semibold uppercase text-slate-500 dark:text-slate-400">
                    {prefs.locale === "ar" ? "النص الأصلي" : "Original Input"}
                  </div>
                  <div dir={detectTextDirection(data.original_text)} className="leading-relaxed">
                    {data.original_text}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3.5 space-y-1">
                  <div className="text-[11px] font-semibold uppercase text-slate-500 dark:text-slate-400">
                    {prefs.locale === "ar" ? "النص المطبَّع (مبرز التعديلات)" : "Normalized Display Output (Diff Highlighted)"}
                  </div>
                  <div dir={detectTextDirection(data.normalized_text)} className="leading-relaxed font-semibold">
                    {diffParts.map((part, idx) =>
                      part.changed ? (
                        <mark
                          key={idx}
                          className="rounded px-1 bg-emerald-100 text-emerald-950 dark:bg-emerald-900/70 dark:text-emerald-100"
                        >
                          {part.text}
                        </mark>
                      ) : (
                        <span key={idx}>{part.text}</span>
                      )
                    )}
                  </div>
                </div>
              </div>

              {data.warnings.length > 0 && (
                <div className="space-y-1">
                  {data.warnings.map((w, i) => (
                    <div
                      key={i}
                      className="flex items-start gap-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900/70 p-2.5 text-xs text-slate-700 dark:text-slate-300"
                    >
                      <Info className="w-4 h-4 shrink-0 mt-0.5 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}

          <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-3">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              {prefs.locale === "ar" ? "تفاصيل كشف اللغة ومواضع الرموز" : "Token & Script Classification"}
            </h3>
            <TokenHighlighter
              originalText={data.original_text}
              detectedLanguage={data.detected_language}
              spans={data.language_spans}
              protectedTokens={data.protected_tokens}
            />
          </section>

          <TechnicalDetailsCard data={data} />
        </div>
      )}
    </div>
  );
}
