import { useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  ChevronDown,
  ChevronUp,
  Compass,
  Cpu,
  FlaskConical,
  Languages,
  Layers,
  Server,
  SmilePlus,
  Sparkles,
  Type,
} from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import { CURATED_EXAMPLES } from "../data/examples";
import { getFriendlyModelName } from "../i18n/translations";
import { cn } from "../utils/cn";

export function OverviewPage() {
  const { prefs, t, connection, health, readiness, models, capabilities } = useAppContext();
  const [techModelsOpen, setTechModelsOpen] = useState(false);

  const quickTools = [
    {
      to: "/workspace",
      title: t.nav.workspace,
      desc:
        prefs.locale === "ar"
          ? "تحليل موحّد لكشف اللغة، الفرانكو، التطبيع، المشاعر، والنوايا في خطوة واحدة."
          : "Unified single-pass analysis across detection, transliteration, normalization, sentiment, and intent.",
      icon: Sparkles,
    },
    {
      to: "/franco",
      title: t.nav.franco,
      desc:
        prefs.locale === "ar"
          ? "تحويل الفرانكو إلى عربية مصرية عبر ByT5 مع حماية الكلمات الإنجليزية والروابط."
          : "Convert Arabizi to Egyptian Arabic via ByT5 while preserving English words and links.",
      icon: Languages,
    },
    {
      to: "/text-processing",
      title: t.nav.textProcessing,
      desc:
        prefs.locale === "ar"
          ? "كشف اللغة على مستوى الكلمة والتطبيع التحفظي للعرض دون نماذج عصبية."
          : "Deterministic token-span script detection and conservative Egyptian display normalization.",
      icon: Type,
    },
    {
      to: "/sentiment",
      title: t.nav.sentiment,
      desc:
        prefs.locale === "ar"
          ? "تصنيف رباعي للمشاعر مع كشف عدم اليقين ومقارنة بين AraBERT والانحدار اللوجستي."
          : "4-class polarity detection with uncertainty flags and AraBERT vs. Classical comparison.",
      icon: SmilePlus,
    },
    {
      to: "/intent",
      title: t.nav.intent,
      desc:
        prefs.locale === "ar"
          ? "التعرف على 60 نية من MASSIVE و18 مجالًا مع فصل تقييم النطاق عن التنبؤ المغلق."
          : "60 MASSIVE intents across 18 domains paired with decoupled scope evaluation.",
      icon: Compass,
    },
    {
      to: "/laboratory",
      title: t.nav.laboratory,
      desc:
        prefs.locale === "ar"
          ? "منحنيات التحقق الموثقة، مصفوفات الالتباس، وتحليلات انتشار الخطأ."
          : "Verified validation curves, confusion matrices, and error-propagation research benchmarks.",
      icon: FlaskConical,
    },
  ];

  const componentList = readiness ? Object.entries(readiness.components) : [];

  const formatComponentDevice = (device: string | null) => {
    if (!device) return prefs.locale === "ar" ? "في الانتظار" : "idle";
    if (device.toLowerCase().includes("cuda")) {
      return prefs.locale === "ar" ? "CUDA GPU" : "CUDA";
    }
    return "CPU";
  };

  return (
    <div className="space-y-5">
      {/* Hero Identity Card */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-5 sm:p-6">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="space-y-2 max-w-3xl">
            <div className="inline-flex flex-wrap items-center gap-2 text-xs font-semibold text-emeraldBrand dark:text-emeraldBrand-light">
              <span>{t.brandName}</span>
              <span>•</span>
              <span>{t.tagline}</span>
            </div>
            <h2 className="text-xl sm:text-2xl font-bold text-slate-900 dark:text-white">
              {prefs.locale === "ar"
                ? "منصة الفهم اللغوي للعامية المصرية والفرانكو"
                : "Egyptian Arabic & Franco-Arabic Language Understanding Platform"}
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
              {t.positioning}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <Link
              to="/workspace"
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg text-sm font-semibold bg-emeraldBrand hover:bg-emeraldBrand-dark text-white shadow-sm transition-colors"
            >
              <span>{t.nav.workspace}</span>
              <ArrowRight className="w-4 h-4 rtl:rotate-180" aria-hidden="true" />
            </Link>
            <Link
              to="/laboratory"
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg text-sm font-semibold border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-700"
            >
              <FlaskConical className="w-4 h-4" aria-hidden="true" />
              <span>{t.nav.laboratory}</span>
            </Link>
          </div>
        </div>
      </section>

      {/* Live System & Capabilities Grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 space-y-1.5">
          <div className="flex items-center justify-between text-xs font-semibold text-slate-600 dark:text-slate-300">
            <span>{prefs.locale === "ar" ? "حالة الخادم المحلي" : "Local FastAPI Backend"}</span>
            <Server className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
          </div>
          <div className="text-lg font-bold text-slate-900 dark:text-white">
            {connection === "online"
              ? t.header.connected
              : connection === "degraded"
                ? t.header.degraded
                : connection === "checking"
                  ? t.header.checking
                  : t.header.offline}
          </div>
          <div className="text-xs text-slate-600 dark:text-slate-300 font-mono" dir="ltr">
            {health
              ? `v${health.version} • schema v${health.schema_version}`
              : "http://127.0.0.1:8000"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 space-y-1.5">
          <div className="flex items-center justify-between text-xs font-semibold text-slate-600 dark:text-slate-300">
            <span>{prefs.locale === "ar" ? "عتاد المعالجة والطابور" : "Compute & Concurrency"}</span>
            <Cpu className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
          </div>
          <div className="text-lg font-bold text-slate-900 dark:text-white">
            {readiness
              ? readiness.cuda_available
                ? t.header.cudaAvailableHero
                : t.header.cpuModeHero
              : "—"}
          </div>
          <div className="text-xs text-slate-600 dark:text-slate-300">
            {readiness
              ? prefs.locale === "ar"
                ? `الطلبات النشطة: ${readiness.active_requests}/${readiness.max_concurrent_requests} • الانتظار: ${readiness.queued_requests}/${readiness.max_queued_requests}`
                : `Active ${readiness.active_requests}/${readiness.max_concurrent_requests} • Queue ${readiness.queued_requests}/${readiness.max_queued_requests}`
              : prefs.locale === "ar"
                ? "بانتظار الخادم"
                : "Awaiting backend"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 space-y-1.5">
          <div className="flex items-center justify-between text-xs font-semibold text-slate-600 dark:text-slate-300">
            <span>{prefs.locale === "ar" ? "نطاق التصنيف المعتمد" : "Verified Task Coverage"}</span>
            <Layers className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
          </div>
          <div className="text-lg font-bold text-slate-900 dark:text-white">
            {capabilities
              ? prefs.locale === "ar"
                ? `${capabilities.sentiment_labels.length} فئات للمشاعر • ${capabilities.intent_count} نية`
                : `${capabilities.sentiment_labels.length} Sentiment • ${capabilities.intent_count} Intents`
              : t.header.coverageSummary}
          </div>
          <div className="text-xs text-slate-600 dark:text-slate-300">
            {capabilities
              ? `${capabilities.scenario_count} ${t.header.domainsMaxNote} ${capabilities.max_input_chars} ${t.common.charCount}`
              : prefs.locale === "ar"
                ? "18 مجالًا من MASSIVE • حد أقصى 2,000 حرف"
                : "18 MASSIVE domains • max 2,000 characters"}
          </div>
        </div>
      </div>

      {/* Live Model Readiness (Clean User-Friendly Cards + Collapsible Technical IDs) */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              {prefs.locale === "ar" ? "حالة النماذج المحلية (التحميل الكسول الفعلي)" : "Live Model Availability & Lifecycle States"}
            </h3>
            <p className="text-xs text-slate-600 dark:text-slate-300">
              {prefs.locale === "ar"
                ? "يعرض الحالة الفعلية لكل نموذج في الذاكرة دون فرض التحميل المسبق عند المعاينة."
                : "Reflects authentic process readiness without loading lazy neural weights prematurely."}
            </p>
          </div>
          <div className="flex items-center gap-2">
            {models?.resources?.resources?.cuda_allocated_mib !== undefined && (
              <span className="text-xs font-mono px-2.5 py-1 rounded-md bg-slate-100 dark:bg-navy-900 text-slate-700 dark:text-slate-200" dir="ltr">
                VRAM: {models.resources.resources.cuda_allocated_mib} / {models.resources.resources.cuda_total_mib} MiB
              </span>
            )}
            <button
              type="button"
              onClick={() => setTechModelsOpen((v) => !v)}
              className="inline-flex items-center gap-1 text-xs font-medium px-2.5 py-1 rounded-md border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-700"
            >
              <span>{prefs.locale === "ar" ? "المعرفات التقنية" : "Technical IDs"}</span>
              {techModelsOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            </button>
          </div>
        </div>

        {componentList.length === 0 ? (
          <div className="text-xs text-slate-600 dark:text-slate-300 py-2">
            {prefs.locale === "ar" ? "بانتظار اتصال الخادم لعرض حالة المكونات." : "Connect backend to inspect component states."}
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            {componentList.map(([key, comp]) => (
              <div
                key={key}
                className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 space-y-1.5"
              >
                <div className="text-xs font-bold text-slate-900 dark:text-slate-100 leading-snug">
                  {getFriendlyModelName(key, prefs.locale)}
                </div>
                <span
                  className={cn(
                    "inline-block px-2 py-0.5 rounded text-[11px] font-semibold",
                    comp.state === "loaded"
                      ? "bg-emerald-100 text-emerald-950 dark:bg-emerald-950/60 dark:text-emerald-200"
                      : comp.state === "unloaded_lazy"
                        ? "bg-sky-100 text-sky-950 dark:bg-sky-950/60 dark:text-sky-200"
                        : "bg-rose-100 text-rose-950 dark:bg-rose-950/60 dark:text-rose-200"
                  )}
                >
                  {t.states[comp.state as keyof typeof t.states] ?? comp.state}
                </span>
                <div className="text-[11px] text-slate-600 dark:text-slate-300">
                  {prefs.locale === "ar"
                    ? `${formatComponentDevice(comp.device)} • مرات التحميل: ${comp.load_count}`
                    : `${formatComponentDevice(comp.device)} • loads=${comp.load_count}`}
                </div>
                {techModelsOpen && (
                  <div className="pt-1 border-t border-slate-200 dark:border-slate-700 text-[10px] font-mono text-slate-500 dark:text-slate-400 truncate" dir="ltr" title={comp.name}>
                    {comp.name}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Quick Launch Tools */}
      <section className="space-y-3">
        <h3 className="text-sm font-bold text-slate-900 dark:text-white">
          {prefs.locale === "ar" ? "الأدوات والمختبر" : "Application Tools"}
        </h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
          {quickTools.map((tool) => {
            const Icon = tool.icon;
            return (
              <Link
                key={tool.to}
                to={tool.to}
                className="group rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 hover:border-emeraldBrand dark:hover:border-emeraldBrand-light transition-colors"
              >
                <div className="flex items-center justify-between mb-2">
                  <div className="p-2 rounded-lg bg-emeraldBrand/10 text-emeraldBrand dark:bg-emeraldBrand-light/15 dark:text-emeraldBrand-light">
                    <Icon className="w-4 h-4" aria-hidden="true" />
                  </div>
                  <ArrowRight className="w-4 h-4 text-slate-400 group-hover:text-emeraldBrand rtl:rotate-180 transition-colors" aria-hidden="true" />
                </div>
                <div className="text-sm font-bold text-slate-900 dark:text-white">{tool.title}</div>
                <p className="mt-1 text-xs text-slate-600 dark:text-slate-300 leading-relaxed">{tool.desc}</p>
              </Link>
            );
          })}
        </div>
      </section>

      {/* Curated Interactive Example Launcher + Historical Validation Highlights */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-3">
          <div>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              {prefs.locale === "ar" ? "جرّب أمثلة حقيقية فورًا" : "Quick Example Launchers"}
            </h3>
            <p className="text-xs text-slate-600 dark:text-slate-300">
              {prefs.locale === "ar"
                ? "اختر مثالًا لفتحه وتشغيله مباشرةً على النماذج المحلية في مساحة العمل."
                : "Select any curated input to open and run genuine local inference in the NLP Workspace."}
            </p>
          </div>
          <div className="space-y-2">
            {CURATED_EXAMPLES.slice(0, 6).map((ex) => (
              <Link
                key={ex.id}
                to={`/workspace?text=${encodeURIComponent(ex.text)}`}
                className="flex items-center justify-between gap-3 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 px-3 py-2 text-xs hover:border-emeraldBrand transition-colors"
              >
                <div className="min-w-0">
                  <div className="font-semibold text-slate-800 dark:text-slate-100">
                    {prefs.locale === "ar" ? ex.labelAr : ex.labelEn}
                  </div>
                  <div className="font-mono text-slate-600 dark:text-slate-300 truncate mt-0.5" dir="auto">
                    {ex.text}
                  </div>
                </div>
                <ArrowRight className="w-4 h-4 shrink-0 text-emeraldBrand rtl:rotate-180" aria-hidden="true" />
              </Link>
            ))}
          </div>
        </section>

        <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-3">
          <div>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              {prefs.locale === "ar"
                ? "أبرز مؤشرات التحقق التاريخية (بيانات تحقق سابقة)"
                : "Historical Validation Highlights (Offline Validation Metrics)"}
            </h3>
            <p className="text-xs text-slate-600 dark:text-slate-300">
              {prefs.locale === "ar"
                ? "قياسات تاريخية موثقة من المراحل 02–07 على تقسيمات التحقق (نتائج الاختبار المستقل للمرحلة 09 متاحة في مختبر النماذج)."
                : "Recorded from Phases 02–07 on frozen validation splits (Phase 09 independent test results are published in Model Laboratory)."}
            </p>
          </div>

          <div className="divide-y divide-slate-200 dark:divide-slate-700 text-xs">
            <div className="py-2 flex justify-between gap-2">
              <span className="text-slate-700 dark:text-slate-200">
                {prefs.locale === "ar"
                  ? "ByT5 — تحويل الفرانكو (1,692 عينة تحقق)"
                  : "ByT5 — Franco Transliteration (1,692 val)"}
              </span>
              <span className="font-mono font-semibold" dir="ltr">CER 9.49% • EOS 99.94%</span>
            </div>
            <div className="py-2 flex justify-between gap-2">
              <span className="text-slate-700 dark:text-slate-200">
                {prefs.locale === "ar"
                  ? "AraBERT — مشاعر ASTD (997 عينة تحقق)"
                  : "AraBERT — ASTD Sentiment (997 val)"}
              </span>
              <span className="font-mono font-semibold" dir="ltr">Acc 73.72% • Macro F1 60.59%</span>
            </div>
            <div className="py-2 flex justify-between gap-2">
              <span className="text-slate-700 dark:text-slate-200">
                {prefs.locale === "ar"
                  ? "AraBERT — نوايا MASSIVE (2,033 عينة تحقق)"
                  : "AraBERT — MASSIVE Intent (2,033 val)"}
              </span>
              <span className="font-mono font-semibold" dir="ltr">Acc 82.19% • Top-3 93.41%</span>
            </div>
            <div className="py-2 flex justify-between gap-2">
              <span className="text-slate-700 dark:text-slate-200">
                {prefs.locale === "ar"
                  ? "كشف اللغة v2 (539 رمزًا — معيار التطوير)"
                  : "Phase 06 v2 Detection (539 dev tokens)"}
              </span>
              <span className="font-mono font-semibold" dir="ltr">99.81% Acc</span>
            </div>
          </div>

          <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
            {prefs.locale === "ar"
              ? "معمارية التمريرة الواحدة: يحدد النظام الفرانكو أولًا ثم يشغّل ByT5 عند الحاجة فقط، ويمرر النص الموحّد إلى مصنفي المشاعر والنوايا مع فصل تقييم النطاق عن قوائم التنفيذ."
              : "Single-pass architecture: detects language once, invokes lazy ByT5 only when FRANCO tokens appear, normalizes display Egyptian Arabic, and feeds Sentiment & Intent alongside decoupled ScopeEvaluator."}
          </div>
        </section>
      </div>
    </div>
  );
}
