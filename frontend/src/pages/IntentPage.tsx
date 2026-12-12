import { useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronUp, Search } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import { apiClient } from "../api/client";
import { useInferenceRequest } from "../hooks/useInferenceRequest";
import type {
  AllowedBackend,
  AllowedDevice,
  AllowedProfile,
  IntentsTaxonomyResponse,
  UnifiedAnalysisResponse,
} from "../types/masrinlp";
import { TextComposer } from "../components/TextComposer";
import { IntentCard } from "../components/IntentCard";
import { TechnicalDetailsCard } from "../components/TechnicalDetailsCard";

export function IntentPage() {
  const { prefs, t, refreshSystemStatus } = useAppContext();
  const [text, setText] = useState("zabot el alarm el sa3a 8");
  const [backend, setBackend] = useState<AllowedBackend>(prefs.preferredIntentBackend);
  const [device, setDevice] = useState<AllowedDevice>(prefs.preferredDevice);
  const [profile, setProfile] = useState<AllowedProfile>(prefs.preferredPipelineProfile);

  const [taxonomy, setTaxonomy] = useState<IntentsTaxonomyResponse | null>(null);
  const [catalogOpen, setCatalogOpen] = useState(false);
  const [scenarioFilter, setScenarioFilter] = useState<string>("all");
  const [searchTerm, setSearchTerm] = useState("");

  useEffect(() => {
    setBackend(prefs.preferredIntentBackend);
    setDevice(prefs.preferredDevice);
    setProfile(prefs.preferredPipelineProfile);
  }, [prefs.preferredIntentBackend, prefs.preferredDevice, prefs.preferredPipelineProfile]);

  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .getIntents(controller.signal)
      .then((res) => setTaxonomy(res))
      .catch(() => {
        // Offline / retry handled globally in AppLayout
      });
    return () => controller.abort();
  }, []);

  const { data, loading, error, cancelledNotice, run, cancel } =
    useInferenceRequest<UnifiedAnalysisResponse>(() => {
      void refreshSystemStatus();
    });

  const handleClassify = () => {
    void run((signal) =>
      apiClient.intent(
        { text, device, pipeline_profile: profile, intent_backend: backend },
        signal
      )
    );
  };

  const filteredIntents = useMemo(() => {
    if (!taxonomy) return [];
    const q = searchTerm.trim().toLowerCase();
    return taxonomy.intents.filter((it) => {
      if (scenarioFilter !== "all" && it.scenario !== scenarioFilter) return false;
      if (!q) return true;
      return (
        it.intent.toLowerCase().includes(q) ||
        it.intent_english.toLowerCase().includes(q) ||
        it.intent_arabic.includes(searchTerm.trim()) ||
        it.scenario.toLowerCase().includes(q)
      );
    });
  }, [taxonomy, scenarioFilter, searchTerm]);

  return (
    <div className="space-y-5">
      <TextComposer
        value={text}
        onChange={setText}
        onSubmit={handleClassify}
        onCancel={cancel}
        loading={loading}
        error={error}
        cancelledNotice={cancelledNotice}
        submitLabel={prefs.locale === "ar" ? "تصنيف النية ونطاق الطلب" : "Classify Intent & Scope"}
        controlsSlot={
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <label className="space-y-1 block">
              <span className="font-semibold text-slate-600 dark:text-slate-300">
                {t.common.intentModel}
              </span>
              <select
                value={backend}
                onChange={(e) => setBackend(e.target.value as AllowedBackend)}
                className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 px-2.5 py-1.5"
              >
                <option value="auto">{t.backends.auto}</option>
                <option value="transformer">{t.backends.transformer}</option>
                <option value="classical">{t.backends.classical}</option>
              </select>
            </label>

            <label className="space-y-1 block">
              <span className="font-semibold text-slate-600 dark:text-slate-300">{t.common.device}</span>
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
              <span className="font-semibold text-slate-600 dark:text-slate-300">{t.common.profile}</span>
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
        }
      />

      {data && (
        <div className="space-y-5">
          {data.normalized_text && (
            <div className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 px-4 py-3 text-xs">
              <span className="font-semibold text-slate-500">
                {prefs.locale === "ar" ? "النص بعد التحويل/التطبيع:" : "Pipeline Processed Text:"}
              </span>{" "}
              <span className="font-semibold text-slate-900 dark:text-white">{data.normalized_text}</span>
            </div>
          )}

          <IntentCard
            intent={data.intent}
            topIntents={data.top_intents}
            predictionStatus={data.prediction_status}
            scenario={data.scenario}
          />

          <TechnicalDetailsCard data={data} />
        </div>
      )}

      {/* Searchable MASSIVE 60-Intent / 18-Scenario Official Catalog */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 overflow-hidden">
        <button
          type="button"
          onClick={() => setCatalogOpen((v) => !v)}
          aria-expanded={catalogOpen}
          className="w-full flex items-center justify-between px-4 sm:px-5 py-3.5 text-left rtl:text-right hover:bg-slate-50 dark:hover:bg-navy-700/40"
        >
          <div>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              {prefs.locale === "ar"
                ? `دليل النوايا الرسمي (${taxonomy?.total_intents ?? 60} نية / ${taxonomy?.total_scenarios ?? 18} مجالًا)`
                : `Supported MASSIVE Taxonomy Catalog (${taxonomy?.total_intents ?? 60} Intents / ${taxonomy?.total_scenarios ?? 18} Domains)`}
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {prefs.locale === "ar"
                ? "مسترجع مباشرة من GET /api/v1/intents مع التسميات العربية والإنجليزية."
                : "Fetched live from GET /api/v1/intents with verified bilingual English and Arabic labels."}
            </p>
          </div>
          {catalogOpen ? (
            <ChevronUp className="w-4 h-4 text-slate-500 shrink-0" />
          ) : (
            <ChevronDown className="w-4 h-4 text-slate-500 shrink-0" />
          )}
        </button>

        {catalogOpen && (
          <div className="border-t border-slate-200 dark:border-slate-700 p-4 sm:p-5 space-y-4">
            {!taxonomy ? (
              <div className="text-xs text-slate-500">
                {prefs.locale === "ar" ? "يرجى تشغيل الخادم لتحميل الدليل." : "Backend connection required to load taxonomy catalog."}
              </div>
            ) : (
              <>
                <div className="flex flex-col sm:flex-row gap-3 text-xs">
                  <div className="relative flex-1">
                    <Search className="w-4 h-4 text-slate-400 absolute top-2.5 start-3" aria-hidden="true" />
                    <input
                      type="search"
                      value={searchTerm}
                      onChange={(e) => setSearchTerm(e.target.value)}
                      placeholder={prefs.locale === "ar" ? "ابحث باسم النية أو المجال..." : "Search intent slug, English label, or Arabic label..."}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 ps-9 pe-3 py-2"
                    />
                  </div>
                  <select
                    aria-label={prefs.locale === "ar" ? "تصفية حسب المجال" : "Filter by domain"}
                    value={scenarioFilter}
                    onChange={(e) => setScenarioFilter(e.target.value)}
                    className="rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 px-3 py-2"
                  >
                    <option value="all">
                      {prefs.locale === "ar" ? "كل المجالات (18)" : "All 18 Domains"}
                    </option>
                    {taxonomy.scenarios.map((sc) => (
                      <option key={sc.scenario} value={sc.scenario}>
                        {prefs.locale === "ar" ? `${sc.arabic_label} (${sc.scenario})` : `${sc.english_label} (${sc.scenario})`}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5 max-h-96 overflow-y-auto pe-1">
                  {filteredIntents.map((item) => (
                    <div
                      key={item.intent_id}
                      className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-2.5 text-xs space-y-0.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono font-bold text-emeraldBrand dark:text-emeraldBrand-light truncate">
                          {item.intent}
                        </span>
                        <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slate-200 dark:bg-navy-800 text-slate-600 dark:text-slate-300">
                          {item.scenario}
                        </span>
                      </div>
                      <div className="font-semibold text-slate-800 dark:text-slate-100">
                        {item.intent_english}
                      </div>
                      <div dir="rtl" className="text-slate-600 dark:text-slate-300">
                        {item.intent_arabic}
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
