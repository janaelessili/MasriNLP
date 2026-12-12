import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ChevronDown, ChevronUp, Languages, Layers, SlidersHorizontal } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import { apiClient } from "../api/client";
import { getFriendlyModelName } from "../i18n/translations";
import { useInferenceRequest } from "../hooks/useInferenceRequest";
import type {
  AllowedBackend,
  AllowedDevice,
  AllowedProfile,
  AllowedTask,
  UnifiedAnalysisResponse,
} from "../types/masrinlp";
import { TextComposer } from "../components/TextComposer";
import { TokenHighlighter } from "../components/TokenHighlighter";
import { SentimentCard } from "../components/SentimentCard";
import { IntentCard } from "../components/IntentCard";
import { TechnicalDetailsCard } from "../components/TechnicalDetailsCard";
import { CopyButton } from "../components/CopyButton";
import { detectTextDirection } from "../utils/unicode";

const CORE_TASKS: Array<{ id: AllowedTask; labelEn: string; labelAr: string }> = [
  { id: "language_detection", labelEn: "Language Detection", labelAr: "كشف اللغة" },
  { id: "transliteration", labelEn: "Franco Transliteration", labelAr: "تحويل الفرانكو" },
  { id: "normalization", labelEn: "Normalization", labelAr: "التطبيع" },
  { id: "sentiment", labelEn: "Sentiment", labelAr: "المشاعر" },
  { id: "intent", labelEn: "Intent", labelAr: "النوايا" },
];

export function WorkspacePage() {
  const { prefs, t, refreshSystemStatus } = useAppContext();
  const [searchParams] = useSearchParams();
  const initialParam = searchParams.get("text") ?? "";

  const [text, setText] = useState(initialParam);
  const [selectedTasks, setSelectedTasks] = useState<AllowedTask[]>([
    "language_detection",
    "transliteration",
    "normalization",
    "sentiment",
    "intent",
  ]);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [stagesOpen, setStagesOpen] = useState(false);
  const [tokensOpen, setTokensOpen] = useState(false);

  const [device, setDevice] = useState<AllowedDevice>(prefs.preferredDevice);
  const [sentimentBackend, setSentimentBackend] = useState<AllowedBackend>(prefs.preferredSentimentBackend);
  const [intentBackend, setIntentBackend] = useState<AllowedBackend>(prefs.preferredIntentBackend);
  const [profile, setProfile] = useState<AllowedProfile>(prefs.preferredPipelineProfile);
  const [includeRawTranslit, setIncludeRawTranslit] = useState(false);

  useEffect(() => {
    setDevice(prefs.preferredDevice);
    setSentimentBackend(prefs.preferredSentimentBackend);
    setIntentBackend(prefs.preferredIntentBackend);
    setProfile(prefs.preferredPipelineProfile);
  }, [
    prefs.preferredDevice,
    prefs.preferredSentimentBackend,
    prefs.preferredIntentBackend,
    prefs.preferredPipelineProfile,
  ]);

  useEffect(() => {
    const q = searchParams.get("text");
    if (q) setText(q);
  }, [searchParams]);

  const { data, loading, error, cancelledNotice, run, cancel } =
    useInferenceRequest<UnifiedAnalysisResponse>(() => {
      void refreshSystemStatus();
    });

  const toggleTask = (task: AllowedTask) => {
    setSelectedTasks((prev) => {
      if (prev.includes(task)) {
        return prev.length > 1 ? prev.filter((x) => x !== task) : prev;
      }
      return [...prev, task];
    });
  };

  const handleAnalyze = () => {
    void run((signal) =>
      apiClient.analyze(
        {
          text,
          tasks: selectedTasks,
          device,
          sentiment_backend: sentimentBackend,
          intent_backend: intentBackend,
          pipeline_profile: profile,
          include_raw_transliteration: includeRawTranslit,
        },
        signal
      )
    );
  };

  const processedDisplay =
    data?.normalized_text || data?.code_switching_output || data?.original_text || "";

  const langCounts = data
    ? {
        arabic: data.language_spans.filter((s) => s.category === "ARABIC" || s.category === "ARABIC_SCRIPT").length,
        franco: data.language_spans.filter((s) => s.category === "FRANCO").length,
        english: data.language_spans.filter((s) => s.category === "ENGLISH").length,
        protected: data.protected_tokens.length,
        ambiguous: data.language_spans.filter((s) => s.category === "AMBIGUOUS" || s.category === "UNKNOWN").length,
        inferredFranco: data.language_spans.filter((s) => s.is_uncertain && s.category === "FRANCO").length,
      }
    : null;

  return (
    <div className="space-y-4">
      {/* 1–4. Compact Input Editor, Tasks, Collapsible Advanced Settings & Analyze Action */}
      <TextComposer
        value={text}
        onChange={setText}
        onSubmit={handleAnalyze}
        onCancel={cancel}
        loading={loading}
        error={error}
        cancelledNotice={cancelledNotice}
        controlsSlot={
          <div className="space-y-3">
            {/* 2. Task selection chips */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-slate-700 dark:text-slate-200 me-1">
                  {t.common.tasks}:
                </span>
                {CORE_TASKS.map((item) => {
                  const active = selectedTasks.includes(item.id);
                  return (
                    <label
                      key={item.id}
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-medium cursor-pointer transition-colors ${
                        active
                          ? "bg-emeraldBrand/10 border-emeraldBrand text-emeraldBrand dark:bg-emeraldBrand-light/15 dark:border-emeraldBrand-light dark:text-emeraldBrand-light"
                          : "bg-slate-50 dark:bg-navy-900 border-slate-300 dark:border-slate-600 text-slate-600 dark:text-slate-300"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={active}
                        onChange={() => toggleTask(item.id)}
                        className="sr-only"
                      />
                      <span>{prefs.locale === "ar" ? item.labelAr : item.labelEn}</span>
                    </label>
                  );
                })}
              </div>

              {/* 3. Collapsible Advanced Settings toggle */}
              <button
                type="button"
                onClick={() => setAdvancedOpen((v) => !v)}
                aria-expanded={advancedOpen}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border border-slate-300 dark:border-slate-600 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-700"
              >
                <SlidersHorizontal className="w-3.5 h-3.5 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
                <span>{prefs.locale === "ar" ? "إعدادات متقدمة" : "Advanced Settings"}</span>
                {advancedOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
              </button>
            </div>

            {advancedOpen && (
              <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50/80 dark:bg-navy-900/70 p-3 space-y-3">
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
                  <label className="space-y-1 block">
                    <span className="font-semibold text-slate-700 dark:text-slate-200">{t.common.device}</span>
                    <select
                      value={device}
                      onChange={(e) => setDevice(e.target.value as AllowedDevice)}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-navy-800 px-2.5 py-1.5 text-slate-900 dark:text-slate-100"
                    >
                      <option value="auto">{t.devices.auto}</option>
                      <option value="cuda">{t.devices.cuda}</option>
                      <option value="cpu">{t.devices.cpu}</option>
                    </select>
                  </label>

                  <label className="space-y-1 block">
                    <span className="font-semibold text-slate-700 dark:text-slate-200">{t.common.profile}</span>
                    <select
                      value={profile}
                      onChange={(e) => setProfile(e.target.value as AllowedProfile)}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-navy-800 px-2.5 py-1.5 text-slate-900 dark:text-slate-100"
                    >
                      <option value="improved">{t.profiles.improved}</option>
                      <option value="legacy">{t.profiles.legacy}</option>
                    </select>
                  </label>

                  <label className="space-y-1 block">
                    <span className="font-semibold text-slate-700 dark:text-slate-200">{t.common.sentimentModel}</span>
                    <select
                      value={sentimentBackend}
                      onChange={(e) => setSentimentBackend(e.target.value as AllowedBackend)}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-navy-800 px-2.5 py-1.5 text-slate-900 dark:text-slate-100"
                    >
                      <option value="auto">{t.backends.auto}</option>
                      <option value="transformer">{t.backends.transformer}</option>
                      <option value="classical">{t.backends.classical}</option>
                    </select>
                  </label>

                  <label className="space-y-1 block">
                    <span className="font-semibold text-slate-700 dark:text-slate-200">{t.common.intentModel}</span>
                    <select
                      value={intentBackend}
                      onChange={(e) => setIntentBackend(e.target.value as AllowedBackend)}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-navy-800 px-2.5 py-1.5 text-slate-900 dark:text-slate-100"
                    >
                      <option value="auto">{t.backends.auto}</option>
                      <option value="transformer">{t.backends.transformer}</option>
                      <option value="classical">{t.backends.classical}</option>
                    </select>
                  </label>
                </div>

                <label className="inline-flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={includeRawTranslit}
                    onChange={(e) => setIncludeRawTranslit(e.target.checked)}
                    className="rounded border-slate-300 text-emeraldBrand focus:ring-emeraldBrand"
                  />
                  <span>
                    {prefs.locale === "ar"
                      ? "توليد التحويل الخام غير المحمي من ByT5 للمقارنة البحثية (يتطلب تمريرة إضافية أبطأ عند المزج اللغوي)"
                      : "Generate raw unprotected ByT5 diagnostic comparison pass (runs extra full pass on code-switched text)"}
                  </span>
                </label>
              </div>
            )}
          </div>
        }
      />

      {!data && !loading && !error && (
        <div className="rounded-xl border border-dashed border-slate-300 dark:border-slate-700 bg-white/60 dark:bg-navy-800/40 p-6 text-center text-sm text-slate-600 dark:text-slate-300">
          {t.common.noDataYet}
        </div>
      )}

      {data && (
        <div className="space-y-4">
          {/* 5. Prominent Final Processed Egyptian Arabic Output */}
          <section className="rounded-xl border border-emeraldBrand/40 dark:border-emeraldBrand-light/30 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-emeraldBrand dark:text-emeraldBrand-light">
                  {prefs.locale === "ar" ? "النص المصري النهائي المُعالج" : "Processed Egyptian Arabic Output"}
                </span>
                <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 dark:bg-navy-900 text-slate-600 dark:text-slate-300" dir="ltr">
                  {data.total_processing_time_ms.toFixed(1)} ms
                </span>
              </div>
              <CopyButton text={processedDisplay} />
            </div>

            <div
              dir={detectTextDirection(processedDisplay)}
              className="rounded-lg bg-slate-50 dark:bg-navy-900 border border-slate-200 dark:border-slate-700/80 px-4 py-3 text-lg sm:text-xl font-bold text-slate-950 dark:text-white leading-relaxed"
            >
              {processedDisplay || "—"}
            </div>

            {data.task_statuses.transliteration === "skipped" && data.task_statuses.normalization === "skipped" && (
              <p className="text-xs text-slate-600 dark:text-slate-300">
                {prefs.locale === "ar"
                  ? "ملاحظة: تم تخطي مهام التحويل والتطبيع لأنك لم تحددها في الطلب؛ يظهر النص الأصلي كما أُدخل."
                  : "Note: Transliteration and normalization were skipped as unselected tasks; displaying raw input."}
              </p>
            )}
          </section>

          {/* 6. Compact Summary Grid (Language, Sentiment, Intent immediately visible without scrolling) */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 items-start">
            {/* Compact Language Summary Card */}
            <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Languages className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
                  <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                    {prefs.locale === "ar" ? "ملخص اللغة والتحويل" : "Language Summary"}
                  </h3>
                </div>
                <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-slate-100 dark:bg-navy-900 text-slate-700 dark:text-slate-200 border border-slate-200 dark:border-slate-700" dir="ltr">
                  {data.detected_language}
                </span>
              </div>

              {langCounts && (
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="rounded-lg bg-slate-50 dark:bg-navy-900 border border-slate-200 dark:border-slate-700 px-3 py-2">
                    <div className="text-slate-500 dark:text-slate-400">
                      {prefs.locale === "ar" ? "عربي / فرانكو" : "Arabic / Franco"}
                    </div>
                    <div className="font-mono font-bold text-slate-900 dark:text-white mt-0.5" dir="ltr">
                      {langCounts.arabic} / {langCounts.franco}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 dark:bg-navy-900 border border-slate-200 dark:border-slate-700 px-3 py-2">
                    <div className="text-slate-500 dark:text-slate-400">
                      {prefs.locale === "ar" ? "إنجليزي / محمي" : "English / Protected"}
                    </div>
                    <div className="font-mono font-bold text-slate-900 dark:text-white mt-0.5" dir="ltr">
                      {langCounts.english} / {langCounts.protected}
                    </div>
                  </div>
                </div>
              )}

              <div className="text-xs text-slate-600 dark:text-slate-300 space-y-1">
                <div>
                  <span className="font-semibold">{prefs.locale === "ar" ? "نموذج التحويل:" : "Transliterator:"}</span>{" "}
                  <span>{getFriendlyModelName(data.models_used.transliteration, prefs.locale)}</span>
                </div>
                {langCounts && langCounts.inferredFranco > 0 && (
                  <div className="text-sky-700 dark:text-sky-300">
                    {prefs.locale === "ar"
                      ? `${langCounts.inferredFranco} رمز فرانكو مُستنتَج سياقيًا تم تحويله عبر ByT5.`
                      : `${langCounts.inferredFranco} contextually inferred Franco token(s) transliterated.`}
                  </div>
                )}
                {langCounts && langCounts.ambiguous > 0 && (
                  <div className="text-amber-700 dark:text-amber-300">
                    {prefs.locale === "ar"
                      ? `${langCounts.ambiguous} رمز غامض/غير معروف أُبقي دون تحويل.`
                      : `${langCounts.ambiguous} ambiguous/unknown token(s) preserved verbatim.`}
                  </div>
                )}
              </div>
            </section>

            {/* Compact Sentiment Card */}
            <SentimentCard sentiment={data.sentiment} compact />

            {/* Compact Intent & Out-of-Scope Card */}
            <IntentCard
              intent={data.intent}
              topIntents={data.top_intents}
              predictionStatus={data.prediction_status}
              scenario={data.scenario}
              compact
            />
          </div>

          {/* 7. Expandable Detailed Analysis Accordions */}
          <div className="space-y-3">
            {/* Processing Stages */}
            <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 overflow-hidden">
              <button
                type="button"
                onClick={() => setStagesOpen((v) => !v)}
                aria-expanded={stagesOpen}
                className="w-full flex items-center justify-between px-4 sm:px-5 py-3 text-left rtl:text-right hover:bg-slate-50 dark:hover:bg-navy-700/40"
              >
                <div className="flex items-center gap-2 text-sm font-semibold text-slate-800 dark:text-slate-100">
                  <Layers className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
                  <span>
                    {prefs.locale === "ar"
                      ? "تفصيل مراحل التحويل والمزج اللغوي والتطبيع"
                      : "Detailed Pipeline Stages (Code-Switching, Normalization & Optional Raw ByT5)"}
                  </span>
                </div>
                {stagesOpen ? <ChevronUp className="w-4 h-4 text-slate-500" /> : <ChevronDown className="w-4 h-4 text-slate-500" />}
              </button>

              {stagesOpen && (
                <div className="border-t border-slate-200 dark:border-slate-700 p-4 sm:p-5 grid grid-cols-1 md:grid-cols-2 gap-3 text-sm">
                  <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 space-y-1">
                    <div className="text-[11px] font-semibold uppercase text-slate-500 dark:text-slate-400">
                      {prefs.locale === "ar" ? "مخرج المزج اللغوي المحمي" : "Code-Switching Protected Output"}
                    </div>
                    <div dir={detectTextDirection(data.code_switching_output || data.original_text)} className="text-base text-slate-900 dark:text-slate-100">
                      {data.code_switching_output || "—"}
                    </div>
                  </div>

                  <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 space-y-1">
                    <div className="text-[11px] font-semibold uppercase text-slate-500 dark:text-slate-400">
                      {prefs.locale === "ar" ? "التحويل الخام غير المحمي (ByT5)" : "Raw Unprotected ByT5 Diagnostic Output"}
                    </div>
                    <div dir="rtl" className="text-base text-slate-700 dark:text-slate-300">
                      {data.raw_transliteration
                        ? data.raw_transliteration
                        : prefs.locale === "ar"
                          ? "تم التخطي لتسريع الاستجابة — فعِّل الخيار في الإعدادات المتقدمة للمقارنة الخام."
                          : "Skipped for fast single-pass latency — enable in Advanced Settings to compare raw whole-sentence ByT5 output."}
                    </div>
                  </div>
                </div>
              )}
            </section>

            {/* Full Language & Token Spans */}
            <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 overflow-hidden">
              <button
                type="button"
                onClick={() => setTokensOpen((v) => !v)}
                aria-expanded={tokensOpen}
                className="w-full flex items-center justify-between px-4 sm:px-5 py-3 text-left rtl:text-right hover:bg-slate-50 dark:hover:bg-navy-700/40"
              >
                <div className="text-sm font-semibold text-slate-800 dark:text-slate-100">
                  {prefs.locale === "ar"
                    ? `تحليل اللغة الكامل ومواضع الرموز (${data.language_spans.length} رمزًا)`
                    : `Full Language & Code-Point Span Analysis (${data.language_spans.length} tokens)`}
                </div>
                {tokensOpen ? <ChevronUp className="w-4 h-4 text-slate-500" /> : <ChevronDown className="w-4 h-4 text-slate-500" />}
              </button>

              {tokensOpen && (
                <div className="border-t border-slate-200 dark:border-slate-700 p-4 sm:p-5">
                  <TokenHighlighter
                    originalText={data.original_text}
                    detectedLanguage={data.detected_language}
                    spans={data.language_spans}
                    protectedTokens={data.protected_tokens}
                  />
                </div>
              )}
            </section>

            {/* Technical Telemetry & JSON Export */}
            <TechnicalDetailsCard data={data} />
          </div>
        </div>
      )}
    </div>
  );
}
