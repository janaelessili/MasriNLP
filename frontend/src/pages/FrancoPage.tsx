import { useEffect, useState } from "react";
import { ArrowRight, ChevronDown, ChevronUp, Info } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import { apiClient } from "../api/client";
import { CURATED_EXAMPLES } from "../data/examples";
import { getFriendlyModelName } from "../i18n/translations";
import { useInferenceRequest } from "../hooks/useInferenceRequest";
import type { AllowedDevice, AllowedProfile, UnifiedAnalysisResponse } from "../types/masrinlp";
import { TextComposer } from "../components/TextComposer";
import { CopyButton } from "../components/CopyButton";
import { TechnicalDetailsCard } from "../components/TechnicalDetailsCard";

export function FrancoPage() {
  const { prefs, t, refreshSystemStatus } = useAppContext();
  const [text, setText] = useState("ana 3andy meeting bokra el sa3a 8");
  const [device, setDevice] = useState<AllowedDevice>(prefs.preferredDevice);
  const [profile, setProfile] = useState<AllowedProfile>(prefs.preferredPipelineProfile);
  const [includeRaw, setIncludeRaw] = useState(false);
  const [rawOpen, setRawOpen] = useState(false);

  useEffect(() => {
    setDevice(prefs.preferredDevice);
    setProfile(prefs.preferredPipelineProfile);
  }, [prefs.preferredDevice, prefs.preferredPipelineProfile]);

  const { data, loading, error, cancelledNotice, run, cancel } =
    useInferenceRequest<UnifiedAnalysisResponse>(() => {
      void refreshSystemStatus();
    });

  const francoExamples = CURATED_EXAMPLES.filter(
    (e) => e.category === "franco" || e.category === "code_switching" || e.category === "structured"
  );

  const handleConvert = () => {
    void run((signal) =>
      apiClient.transliterate(
        {
          text,
          device,
          pipeline_profile: profile,
          include_raw_transliteration: includeRaw,
        },
        signal
      )
    );
  };

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 px-4 py-3 text-xs text-slate-600 dark:text-slate-300 flex items-center gap-2">
        <Info className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light shrink-0" aria-hidden="true" />
        <span>
          {prefs.locale === "ar"
            ? "تحويل أحادي الاتجاه (الفرانكو ← العربية المصرية) عبر نموذج ByT5 المحلي مع حماية الكلمات الإنجليزية والروابط والأرقام."
            : "Unidirectional Franco-Arabic -> Egyptian Arabic conversion powered strictly by locally trained ByT5 with English and structured-token protection."}
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
        <TextComposer
          value={text}
          onChange={setText}
          onSubmit={handleConvert}
          onCancel={cancel}
          loading={loading}
          error={error}
          cancelledNotice={cancelledNotice}
          submitLabel={prefs.locale === "ar" ? "تحويل إلى العربية المصرية" : "Convert to Egyptian Arabic"}
          examples={francoExamples}
          controlsSlot={
            <div className="space-y-3 text-xs">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <label className="space-y-1 block">
                  <span className="font-semibold text-slate-700 dark:text-slate-200">{t.common.device}</span>
                  <select
                    value={device}
                    onChange={(e) => setDevice(e.target.value as AllowedDevice)}
                    className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 px-2.5 py-1.5"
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
                    className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 px-2.5 py-1.5"
                  >
                    <option value="improved">{t.profiles.improved}</option>
                    <option value="legacy">{t.profiles.legacy}</option>
                  </select>
                </label>
              </div>

              <label className="inline-flex items-center gap-2 text-slate-700 dark:text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeRaw}
                  onChange={(e) => setIncludeRaw(e.target.checked)}
                  className="rounded border-slate-300 text-emeraldBrand focus:ring-emeraldBrand"
                />
                <span>
                  {prefs.locale === "ar"
                    ? "تضمين المخرج الخام غير المحمي من ByT5 (يتطلب تمريرة ثانية عند وجود كلمات إنجليزية)"
                    : "Include unprotected raw ByT5 comparison pass (runs extra pass on code-switched text)"}
                </span>
              </label>
            </div>
          }
        />

        {/* Side-by-Side Egyptian Arabic Output */}
        <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-3.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
              <ArrowRight className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light rtl:rotate-180" aria-hidden="true" />
              <span>{prefs.locale === "ar" ? "الناتج بالعربية المصرية" : "Egyptian Arabic Output"}</span>
            </div>
            {data && <CopyButton text={data.normalized_text} />}
          </div>

          {!data ? (
            <div className="rounded-lg border border-dashed border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-navy-900/50 p-6 text-center text-xs text-slate-600 dark:text-slate-300">
              {t.common.noDataYet}
            </div>
          ) : (
            <div className="space-y-3">
              <div
                dir="rtl"
                className="rounded-lg border border-emeraldBrand/40 bg-emeraldBrand/5 dark:bg-emeraldBrand/10 p-4 text-xl sm:text-2xl font-bold text-slate-950 dark:text-white leading-relaxed"
              >
                {data.normalized_text}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600 dark:text-slate-300">
                <span>{getFriendlyModelName(data.models_used.transliteration, prefs.locale)}</span>
                <span className="font-mono" dir="ltr">
                  {data.total_processing_time_ms.toFixed(2)} ms
                </span>
              </div>

              {data.protected_tokens.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 text-xs">
                  <span className="text-slate-600 dark:text-slate-300 font-medium">
                    {prefs.locale === "ar" ? "عناصر محمية:" : "Protected:"}
                  </span>
                  {data.protected_tokens.map((tok, i) => (
                    <span
                      key={i}
                      dir="ltr"
                      className="px-2 py-0.5 rounded border border-indigo-200 dark:border-indigo-700 bg-indigo-50 dark:bg-indigo-950/40 text-indigo-800 dark:text-indigo-200 font-mono"
                    >
                      {tok.text}
                    </span>
                  ))}
                </div>
              )}

              {data.raw_transliteration && (
                <div className="rounded-lg border border-slate-200 dark:border-slate-700 overflow-hidden">
                  <button
                    type="button"
                    onClick={() => setRawOpen((v) => !v)}
                    aria-expanded={rawOpen}
                    className="w-full flex items-center justify-between px-3 py-2 text-xs font-semibold bg-slate-50 dark:bg-navy-900 text-slate-700 dark:text-slate-200"
                  >
                    <span>
                      {prefs.locale === "ar"
                        ? "مقارنة المخرج الخام من ByT5 (للتشخيص)"
                        : "Raw Unprotected ByT5 Prediction"}
                    </span>
                    {rawOpen ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                  </button>
                  {rawOpen && (
                    <div dir="rtl" className="p-3 bg-white dark:bg-navy-800 text-sm text-slate-700 dark:text-slate-300 border-t border-slate-200 dark:border-slate-700">
                      {data.raw_transliteration}
                    </div>
                  )}
                </div>
              )}

              {data.warnings.length > 0 && (
                <div className="rounded-lg border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/30 p-3 text-xs text-amber-950 dark:text-amber-200 space-y-1">
                  {data.warnings.map((w, i) => (
                    <div key={i}>• {w}</div>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      {data && <TechnicalDetailsCard data={data} />}
    </div>
  );
}
