import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BookOpen, Info } from "lucide-react";
import { IndependentEvaluationSection, type IndependentEvalScope } from "../components/IndependentEvaluationSection";
import { useAppContext } from "../contexts/AppContext";
import {
  BYT5_DEV_CURVE,
  CROSS_SCRIPT_PROPAGATION_DEV,
  DATASET_PROVENANCE_SUMMARY,
  INTENT_EPOCH_CURVE,
  INTENT_MODELS,
  PIPELINE_RELIABILITY_GAINS,
  SENTIMENT_CONFUSION_LABELS,
  SENTIMENT_LR_CONFUSION_MATRIX,
  SENTIMENT_MODELS,
  SENTIMENT_WEIGHTED_CONFUSION_MATRIX,
  SENTIMENT_WEIGHTED_EPOCH_CURVE,
  SENTIMENT_WEIGHTED_PER_CLASS,
  TRANSLITERATION_HISTORICAL_OTHER,
  TRANSLITERATION_SHORT_VAL,
} from "../data/researchMetrics";
import { cn } from "../utils/cn";

type LabTab = "all" | "independent" | "transliteration" | "sentiment" | "intent" | "methodology";

export function LaboratoryPage() {
  const { prefs, resolvedTheme } = useAppContext();
  const [activeTab, setActiveTab] = useState<LabTab>("all");
  const [cmChoice, setCmChoice] = useState<"weighted_arabert" | "logistic_regression">("weighted_arabert");

  const isDark = resolvedTheme === "dark";
  const tickColor = isDark ? "#CBD5E1" : "#334155";
  const gridStroke = isDark ? "#334155" : "#CBD5E1";
  const tooltipStyle = {
    backgroundColor: isDark ? "#101923" : "#FFFFFF",
    borderColor: isDark ? "#334155" : "#CBD5E1",
    color: isDark ? "#F8FAFC" : "#0F172A",
    fontSize: "12px",
    borderRadius: "8px",
  };

  const activeMatrix =
    cmChoice === "weighted_arabert"
      ? SENTIMENT_WEIGHTED_CONFUSION_MATRIX
      : SENTIMENT_LR_CONFUSION_MATRIX;

  const showSection = (sec: Exclude<LabTab, "all" | "independent">) => activeTab === "all" || activeTab === sec;
  const independentScope: IndependentEvalScope | null =
    activeTab === "all" || activeTab === "independent"
      ? "all"
      : activeTab === "methodology"
        ? "engine_audit"
        : activeTab;

  const tabs: Array<{ id: LabTab; labelEn: string; labelAr: string }> = [
    { id: "all", labelEn: "All Sections", labelAr: "جميع الأقسام" },
    { id: "independent", labelEn: "Independent Test (Phase 09)", labelAr: "الاختبار المستقل (المرحلة 09)" },
    { id: "transliteration", labelEn: "Transliteration", labelAr: "التحويل" },
    { id: "sentiment", labelEn: "Sentiment", labelAr: "المشاعر" },
    { id: "intent", labelEn: "Intent & Scope", labelAr: "النوايا" },
    { id: "methodology", labelEn: "Datasets & Limits", labelAr: "البيانات والمنهجية" },
  ];

  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 flex items-start gap-2.5 text-xs text-slate-700 dark:text-slate-200">
        <Info className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light shrink-0 mt-0.5" aria-hidden="true" />
        <span>
          {prefs.locale === "ar"
            ? "تنويه النزاهة العلمية: تم الفصل التام بين بيانات التحقق/التطوير التاريخية وبين مجموعات الاختبار المستقلة المجمّدة (5,771 عينة: 1,800 للتحويل + 997 للمشاعر + 2,974 للنوايا) مع تجميد الأوزان والقواعد عبر SHA-256 قبل التقييم."
            : "Academic Integrity Notice: Historical Validation/Development benchmarks and Phase 09 Independent Test evaluations (5,771 frozen test samples: 1,800 transliteration + 997 ASTD sentiment + 2,974 MASSIVE intent) are strictly separated and labeled. All models, weights, thresholds, and rules were frozen before test execution."}
        </span>
      </div>

      {/* Section Tabs */}
      <div className="flex flex-wrap gap-2" role="tablist" aria-label="Laboratory Sections">
        {tabs.map((tb) => (
          <button
            key={tb.id}
            type="button"
            role="tab"
            aria-selected={activeTab === tb.id}
            onClick={() => setActiveTab(tb.id)}
            className={cn(
              "px-3.5 py-2 rounded-lg text-xs font-semibold border transition-colors",
              activeTab === tb.id
                ? "bg-emeraldBrand text-white border-emeraldBrand"
                : "bg-white dark:bg-navy-800 border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-navy-700/50"
            )}
          >
            {prefs.locale === "ar" ? tb.labelAr : tb.labelEn}
          </button>
        ))}
      </div>

      {/* Phase 09 Independent Test Evaluation */}
      {independentScope && <IndependentEvaluationSection scope={independentScope} />}

      {/* 1. Transliteration Section */}
      {showSection("transliteration") && (
        <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                {prefs.locale === "ar"
                  ? "1. مقارنة نماذج تحويل الفرانكو إلى العربية المصرية"
                  : "1. Franco Transliteration Model Progression"}
              </h2>
              <p className="text-xs text-slate-600 dark:text-slate-300 mt-0.5">
                {prefs.locale === "ar"
                  ? "مجموعة التحقق القصيرة الموحّدة (n=1,692) • مقاييس CER/WER: القيمة الأقل أفضل."
                  : "Comparable Short-Text Validation Cohort (n=1,692) • Lower CER/WER is better."}
              </p>
            </div>
            <span className="px-2.5 py-1 rounded-full text-[11px] font-semibold bg-emerald-100 text-emerald-950 dark:bg-emerald-950/60 dark:text-emerald-200">
              {prefs.locale === "ar" ? "تحقق Validation (n=1,692)" : "Validation Split (n=1,692)"}
            </span>
          </div>

          <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-700">
            <table className="w-full text-xs text-left rtl:text-right">
              <thead className="bg-slate-100 dark:bg-navy-900 text-slate-700 dark:text-slate-200">
                <tr>
                  <th className="px-3 py-2 font-semibold">{prefs.locale === "ar" ? "النموذج" : "Model"}</th>
                  <th className="px-3 py-2 font-semibold">{prefs.locale === "ar" ? "نطاق التقييم" : "Split"}</th>
                  <th className="px-3 py-2 font-semibold">CER ↓</th>
                  <th className="px-3 py-2 font-semibold">WER ↓</th>
                  <th className="px-3 py-2 font-semibold">{prefs.locale === "ar" ? "تطابق تام ↑" : "Exact Match ↑"}</th>
                  <th className="px-3 py-2 font-semibold">EOS ↑</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-700">
                {TRANSLITERATION_SHORT_VAL.map((row) => (
                  <tr key={row.model}>
                    <td className="px-3 py-2 font-semibold text-slate-900 dark:text-slate-100">{row.model}</td>
                    <td className="px-3 py-2 text-slate-600 dark:text-slate-300">{row.splitBadge}</td>
                    <td className="px-3 py-2 font-mono font-bold text-emeraldBrand dark:text-emeraldBrand-light" dir="ltr">{row.cerPct}%</td>
                    <td className="px-3 py-2 font-mono" dir="ltr">{row.werPct}%</td>
                    <td className="px-3 py-2 font-mono" dir="ltr">{row.exactMatchPct}%</td>
                    <td className="px-3 py-2 font-mono" dir="ltr">{row.eosRatePct !== null ? `${row.eosRatePct}%` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="min-w-0 space-y-2">
              <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                {prefs.locale === "ar"
                  ? "معدلات الخطأ على تحقق النصوص القصيرة (n=1,692 — الأقل أفضل)"
                  : "Short-Text Validation Error Rates (n=1,692 — Lower is better)"}
              </div>
              <div className="h-64 w-full min-w-0 overflow-hidden" dir="ltr">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={TRANSLITERATION_SHORT_VAL} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} strokeOpacity={0.35} />
                    <XAxis dataKey="shortName" tick={{ fontSize: 12, fill: tickColor }} />
                    <YAxis tick={{ fontSize: 12, fill: tickColor }} unit="%" />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend wrapperStyle={{ fontSize: "12px", color: tickColor }} />
                    <Bar dataKey="cerPct" name="CER (% ↓)" fill="#16835F" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="werPct" name="WER (% ↓)" fill="#34D399" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="min-w-0 space-y-2">
              <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                {prefs.locale === "ar"
                  ? "منحنى التطور أثناء التدريب (عينة التطوير n=256 — الأقل أفضل)"
                  : "ByT5 Expanded Dev Curve (n=256 Dev Subset — Lower is better)"}
              </div>
              <div className="h-64 w-full min-w-0 overflow-hidden" dir="ltr">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={BYT5_DEV_CURVE} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} strokeOpacity={0.35} />
                    <XAxis dataKey="epoch" tick={{ fontSize: 12, fill: tickColor }} />
                    <YAxis tick={{ fontSize: 12, fill: tickColor }} unit="%" />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend wrapperStyle={{ fontSize: "12px", color: tickColor }} />
                    <Line type="monotone" dataKey="cerPct" name="Dev CER (% ↓)" stroke="#16835F" strokeWidth={2.5} />
                    <Line type="monotone" dataKey="werPct" name="Dev WER (% ↓)" stroke="#0EA5E9" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Explicitly Separated Non-Comparable Populations */}
          <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900/70 p-3.5 space-y-2">
            <div className="text-xs font-bold text-slate-800 dark:text-slate-100">
              {prefs.locale === "ar"
                ? "تجارب تاريخية على تقسيمات مختلفة (غير قابلة للمقارنة المباشرة مع n=1,692)"
                : "Historical Different-Population Baselines (Not Directly Comparable to Short-Text n=1,692)"}
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs">
              {TRANSLITERATION_HISTORICAL_OTHER.map((h) => (
                <div key={h.model} className="rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-navy-800 p-2.5">
                  <div className="font-semibold text-slate-900 dark:text-white">{h.model}</div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400">{h.evalContext}</div>
                  <div className="mt-1 font-mono text-slate-700 dark:text-slate-200" dir="ltr">
                    {h.cerPct > 0 ? `CER ${h.cerPct}% • WER ${h.werPct}%` : "Excluded"}
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-600 dark:text-slate-300">{h.notes}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Disclosed Authored Development Pipeline Improvements */}
          <div className="space-y-2">
            <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
              {prefs.locale === "ar"
                ? "مكاسب موثوقية خطوط المعالجة (معايير تطوير مُعلنة — ليست اختبارًا مستقلًا)"
                : "Phase 06 Pipeline Reliability Benchmarks (Authored Dev Benchmarks — Not Independent Test)"}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
              {PIPELINE_RELIABILITY_GAINS.map((g) => (
                <div key={g.metric} className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3">
                  <div className="font-semibold text-slate-900 dark:text-slate-100">{g.metric}</div>
                  <div className="mt-1 font-mono text-sm font-bold text-emeraldBrand dark:text-emeraldBrand-light" dir="ltr">
                    {g.before} → {g.after}
                  </div>
                  <div className="mt-0.5 text-[11px] text-slate-600 dark:text-slate-300">{g.context}</div>
                </div>
              ))}
            </div>
          </div>
        </section>
      )}

      {/* 2. Sentiment Section */}
      {showSection("sentiment") && (
        <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                {prefs.locale === "ar"
                  ? "2. مقارنة نماذج تحليل المشاعر (ASTD — 997 عينة تحقق)"
                  : "2. ASTD 4-Class Sentiment Classification Comparison"}
              </h2>
              <p className="text-xs text-slate-600 dark:text-slate-300 mt-0.5">
                {prefs.locale === "ar"
                  ? "تقسيم التحقق المغلق من ASTD (n=997، الفئات الأربع الأصلية) • الأعلى أفضل."
                  : "Frozen ASTD Validation Split (n=997, preserving NEUTRAL -> MIXED) • Higher % is better."}
              </p>
            </div>
            <span className="px-2.5 py-1 rounded-full text-[11px] font-semibold bg-emerald-100 text-emerald-950 dark:bg-emerald-950/60 dark:text-emerald-200">
              {prefs.locale === "ar" ? "تحقق Validation (n=997)" : "Validation Split (n=997)"}
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="min-w-0 space-y-2">
              <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                {prefs.locale === "ar"
                  ? "الدقة وMacro F1 وMIXED F1 (%) — الأعلى أفضل"
                  : "Validation Accuracy, Macro F1 & MIXED F1 (% ↑)"}
              </div>
              <div className="h-72 w-full min-w-0 overflow-hidden" dir="ltr">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={SENTIMENT_MODELS} margin={{ top: 8, right: 10, left: 0, bottom: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} strokeOpacity={0.35} />
                    <XAxis dataKey="shortName" tick={{ fontSize: 11, fill: tickColor }} interval={0} angle={-15} textAnchor="end" height={48} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: tickColor }} unit="%" />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend wrapperStyle={{ fontSize: "12px", color: tickColor }} />
                    <Bar dataKey="accuracyPct" name="Accuracy (%)" fill="#0284C7" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="macroF1Pct" name="Macro F1 (%)" fill="#16835F" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="mixedF1Pct" name="MIXED F1 (%)" fill="#D97706" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="min-w-0 space-y-2">
              <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                {prefs.locale === "ar"
                  ? "منحنى تحقق AraBERT الموزون عبر الحقب (الأعلى أفضل)"
                  : "Selected AraBERT Weighted-CE Epoch Progression (% ↑)"}
              </div>
              <div className="h-72 w-full min-w-0 overflow-hidden" dir="ltr">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={SENTIMENT_WEIGHTED_EPOCH_CURVE} margin={{ top: 8, right: 10, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} strokeOpacity={0.35} />
                    <XAxis dataKey="epoch" tick={{ fontSize: 12, fill: tickColor }} />
                    <YAxis domain={[30, 80]} tick={{ fontSize: 12, fill: tickColor }} unit="%" />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend wrapperStyle={{ fontSize: "12px", color: tickColor }} />
                    <Line type="monotone" dataKey="valMacroF1Pct" name="Val Macro F1 (%)" stroke="#16835F" strokeWidth={2.5} />
                    <Line type="monotone" dataKey="valMixedF1Pct" name="Val MIXED F1 (%)" stroke="#D97706" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Per-Class Support, Precision, Recall, F1 + Confusion Matrix */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="min-w-0 space-y-2">
              <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                {prefs.locale === "ar"
                  ? "أداء AraBERT المختار لكل فئة ودعم العينات (n=997)"
                  : "Selected AraBERT Per-Class Validation Breakdown (n=997)"}
              </div>
              <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-700">
                <table className="w-full text-xs text-left rtl:text-right">
                  <thead className="bg-slate-100 dark:bg-navy-900 text-slate-700 dark:text-slate-200">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Class</th>
                      <th className="px-3 py-2 font-semibold">Support</th>
                      <th className="px-3 py-2 font-semibold">Precision ↑</th>
                      <th className="px-3 py-2 font-semibold">Recall ↑</th>
                      <th className="px-3 py-2 font-semibold">F1 ↑</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-700 font-mono">
                    {SENTIMENT_WEIGHTED_PER_CLASS.map((row) => (
                      <tr key={row.label}>
                        <td className="px-3 py-2 font-bold">{row.label}</td>
                        <td className="px-3 py-2">{row.support}</td>
                        <td className="px-3 py-2">{row.precisionPct}%</td>
                        <td className="px-3 py-2">{row.recallPct}%</td>
                        <td className="px-3 py-2 font-bold text-emeraldBrand dark:text-emeraldBrand-light">{row.f1Pct}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 text-xs text-slate-600 dark:text-slate-300 space-y-1">
                <div>
                  <strong>{prefs.locale === "ar" ? "سياسة عدم اليقين (Phase 08B):" : "Phase 08B Uncertainty Thresholds:"}</strong>{" "}
                  <span dir="ltr" className="font-mono">max_prob &lt; 0.50 or margin &lt; 0.12</span>
                </div>
                <div>
                  {prefs.locale === "ar"
                    ? "تغطية التحقق: 87.76% (875/997) • دقة المقبول: 76.80% (انتقائي بالرفض؛ لا يغيّر دقة النموذج الأساسي البالغة 73.72%) • ECE بعد التدرج الحراري الخماسي: 0.0310 → 0.0229."
                    : "Validation coverage: 87.76% (875/997) • Accepted accuracy: 76.80% (via selective abstention; base accuracy remains 73.72%) • 5-fold OOF temp-scaling ECE: 0.0310 -> 0.0229."}
                </div>
              </div>
            </div>

            <div className="min-w-0 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                  {prefs.locale === "ar"
                    ? "مصفوفة الالتباس (الصف = الحقيقة، العمود = التنبؤ)"
                    : "Confusion Matrix (Rows = Gold, Cols = Predicted)"}
                </div>
                <div className="flex gap-2 text-xs">
                  <button
                    type="button"
                    onClick={() => setCmChoice("weighted_arabert")}
                    className={cn(
                      "px-2.5 py-1 rounded border font-medium",
                      cmChoice === "weighted_arabert"
                        ? "bg-emeraldBrand text-white border-emeraldBrand"
                        : "border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200"
                    )}
                  >
                    AraBERT Wtd
                  </button>
                  <button
                    type="button"
                    onClick={() => setCmChoice("logistic_regression")}
                    className={cn(
                      "px-2.5 py-1 rounded border font-medium",
                      cmChoice === "logistic_regression"
                        ? "bg-emeraldBrand text-white border-emeraldBrand"
                        : "border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200"
                    )}
                  >
                    LogReg
                  </button>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs border-collapse border border-slate-200 dark:border-slate-700" dir="ltr">
                  <thead>
                    <tr className="bg-slate-100 dark:bg-navy-900">
                      <th className="p-2 border border-slate-200 dark:border-slate-700">Gold \ Pred</th>
                      {SENTIMENT_CONFUSION_LABELS.map((lbl) => (
                        <th key={lbl} className="p-2 border border-slate-200 dark:border-slate-700 font-mono">{lbl.slice(0, 3)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {SENTIMENT_CONFUSION_LABELS.map((goldLbl, rIdx) => (
                      <tr key={goldLbl}>
                        <th className="p-2 border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 font-mono text-left">
                          {goldLbl}
                        </th>
                        {activeMatrix[rIdx].map((count, cIdx) => {
                          const isDiag = rIdx === cIdx;
                          return (
                            <td
                              key={cIdx}
                              className={cn(
                                "p-2 text-center font-mono border border-slate-200 dark:border-slate-700",
                                isDiag
                                  ? "bg-emerald-100 dark:bg-emerald-950/60 font-bold text-emerald-950 dark:text-emerald-100"
                                  : count > 25
                                    ? "bg-amber-50 dark:bg-amber-950/30 text-amber-950 dark:text-amber-200"
                                    : "bg-white dark:bg-navy-800"
                              )}
                            >
                              {count}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* 3. Intent Section */}
      {showSection("intent") && (
        <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                {prefs.locale === "ar"
                  ? "3. مقارنة نماذج تصنيف النوايا (MASSIVE ar-SA — 2,033 عينة تحقق)"
                  : "3. MASSIVE ar-SA 60-Class Intent Model Comparison"}
              </h2>
              <p className="text-xs text-slate-600 dark:text-slate-300 mt-0.5">
                {prefs.locale === "ar"
                  ? "تحقق MASSIVE ar-SA (59 فئة ممثلة + 0 عينات لـ music_dislikeness) • الأعلى أفضل."
                  : "Frozen MASSIVE ar-SA Validation Split (59 populated classes; 0 support for music_dislikeness) • Higher % is better."}
              </p>
            </div>
            <span className="px-2.5 py-1 rounded-full text-[11px] font-semibold bg-emerald-100 text-emerald-950 dark:bg-emerald-950/60 dark:text-emerald-200">
              {prefs.locale === "ar" ? "تحقق Validation (n=2,033)" : "Validation Split (n=2,033)"}
            </span>
          </div>

          <div className="rounded-lg border border-sky-200 dark:border-sky-800 bg-sky-50 dark:bg-sky-950/30 p-3 text-xs text-sky-950 dark:text-sky-200">
            <strong>{prefs.locale === "ar" ? "توازن اختيار النموذج التلقائي:" : "Auto-Selection Evidence Note:"}</strong>{" "}
            {prefs.locale === "ar"
              ? "تفوّق الانحدار اللوجستي بفارق ضئيل في Macro F1 غير الموزون عبر 59 فئة (76.98% مقابل 76.87%)، بينما تفوّق AraBERT بوضوح في الدقة العامة (82.19% مقابل 78.65%) ودقة أعلى 3 مرشحين (93.41% مقابل 91.83%)."
              : "Logistic Regression edged unweighted 59-class Macro F1 (76.98% vs. AraBERT 76.87%), while AraBERT clearly led Accuracy (82.19% vs. 78.65%), Weighted F1 (81.84% vs. 78.88%), and Top-3 Accuracy (93.41% vs. 91.83%)."}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="h-72 w-full min-w-0 overflow-hidden" dir="ltr">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={INTENT_MODELS} margin={{ top: 8, right: 10, left: 0, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} strokeOpacity={0.35} />
                  <XAxis dataKey="shortName" tick={{ fontSize: 11, fill: tickColor }} interval={0} angle={-12} textAnchor="end" height={44} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: tickColor }} unit="%" />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend wrapperStyle={{ fontSize: "12px", color: tickColor }} />
                  <Bar dataKey="accuracyPct" name="Accuracy (% ↑)" fill="#16835F" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="macroF1Present59Pct" name="Macro F1 59cls (% ↑)" fill="#0EA5E9" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="top3AccPct" name="Top-3 (% ↑)" fill="#34D399" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="h-72 w-full min-w-0 overflow-hidden" dir="ltr">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={INTENT_EPOCH_CURVE} margin={{ top: 8, right: 10, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} strokeOpacity={0.35} />
                  <XAxis dataKey="epoch" tick={{ fontSize: 12, fill: tickColor }} />
                  <YAxis domain={[50, 100]} tick={{ fontSize: 12, fill: tickColor }} unit="%" />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend wrapperStyle={{ fontSize: "12px", color: tickColor }} />
                  <Line type="monotone" dataKey="valAccuracyPct" name="Val Accuracy (% ↑)" stroke="#16835F" strokeWidth={2.5} />
                  <Line type="monotone" dataKey="valMacroF1Pct" name="Val Macro F1 (% ↑)" stroke="#0284C7" strokeWidth={2} />
                  <Line type="monotone" dataKey="valTop3Pct" name="Val Top-3 (% ↑)" stroke="#34D399" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Phase 08B Cross-Script Intent Propagation Probes */}
          <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-4 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-bold text-slate-900 dark:text-white">
                {prefs.locale === "ar"
                  ? "تجربة انتشار خطأ التحويل عبر الصيغ اللغوية (عينات تطوير n=40)"
                  : "Cross-Script Error Propagation Comparison (Phase 08B Dev Probes, n=40)"}
              </span>
              <span className="text-[11px] font-semibold px-2 py-0.5 rounded bg-amber-100 text-amber-950 dark:bg-amber-950/60 dark:text-amber-200">
                {prefs.locale === "ar" ? "تطوير Dev (n=40)" : "Dev Probes (n=40)"}
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left rtl:text-right">
                <thead className="text-slate-600 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700">
                  <tr>
                    <th className="py-1.5 px-2">Script Form</th>
                    <th className="py-1.5 px-2">n</th>
                    <th className="py-1.5 px-2">Top-1 Acc ↑</th>
                    <th className="py-1.5 px-2">Top-3 Acc ↑</th>
                    <th className="py-1.5 px-2">Macro F1 ↑</th>
                    <th className="py-1.5 px-2">Mean Softmax</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-700 font-mono">
                  {CROSS_SCRIPT_PROPAGATION_DEV.map((row) => (
                    <tr key={row.mode}>
                      <td className="py-1.5 px-2 font-sans font-semibold text-slate-900 dark:text-slate-100">{row.mode}</td>
                      <td className="py-1.5 px-2">{row.n}</td>
                      <td className="py-1.5 px-2 font-bold text-emeraldBrand dark:text-emeraldBrand-light">{row.top1Pct}%</td>
                      <td className="py-1.5 px-2">{row.top3Pct}%</td>
                      <td className="py-1.5 px-2">{row.macroF1Pct}%</td>
                      <td className="py-1.5 px-2">{row.meanConfPct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {/* 4. Dataset Engineering & Research Methodology */}
      {showSection("methodology") && (
        <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-4">
          <div className="flex items-center gap-2">
            <BookOpen className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
            <h2 className="text-base font-bold text-slate-900 dark:text-white">
              {prefs.locale === "ar"
                ? "4. منهجية هندسة البيانات وحدود النماذج"
                : "4. Dataset Provenance, Leakage Controls & Dialect Limitations"}
            </h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            {DATASET_PROVENANCE_SUMMARY.map((ds) => (
              <div key={ds.task} className="min-w-0 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3.5 space-y-2 break-words">
                <div className="font-bold text-slate-900 dark:text-white">{ds.task}</div>
                <div className="font-mono text-[11px] text-emeraldBrand dark:text-emeraldBrand-light" dir="ltr">{ds.dataset}</div>
                <p className="text-slate-600 dark:text-slate-300"><strong>Splits:</strong> {ds.splits}</p>
                <p className="text-slate-600 dark:text-slate-300"><strong>Leakage Guard:</strong> {ds.leakageGuard}</p>
                <p className="text-amber-700 dark:text-amber-300"><strong>Limitation:</strong> {ds.caveat}</p>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
