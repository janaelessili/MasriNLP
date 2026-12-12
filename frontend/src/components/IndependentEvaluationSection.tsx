import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, CheckCircle2, Cpu, Gauge, ShieldCheck } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import finalEvalData from "../data/finalEvaluationData.json";
import { SENTIMENT_CONFUSION_LABELS } from "../data/researchMetrics";
import { cn } from "../utils/cn";

export type IndependentEvalScope = "all" | "transliteration" | "sentiment" | "intent" | "engine_audit";

interface IndependentEvaluationSectionProps {
  scope?: IndependentEvalScope;
}

const TEST_BADGE_CLASSES =
  "text-[11px] font-semibold px-2.5 py-0.5 rounded-full bg-emerald-100 text-emerald-900 dark:bg-emerald-950/70 dark:text-emerald-200 border border-emerald-200 dark:border-emerald-800/70";

export function IndependentEvaluationSection({ scope = "all" }: IndependentEvaluationSectionProps) {
  const { prefs, resolvedTheme } = useAppContext();
  const [testCmChoice, setTestCmChoice] = useState<"exp_b" | "exp_a" | "logistic_regression">("exp_b");

  const isAr = prefs.locale === "ar";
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

  const { datasetAudit, transliterationTest, sentimentTest, sentimentTestPerClassExpB, sentimentTestConfusionMatrices, sentimentReliability, intentTest, intentCoverageAndScope, engineAndPerf } =
    finalEvalData;

  const activeTestMatrix = sentimentTestConfusionMatrices[testCmChoice];
  const selectedTranslit = transliterationTest.find((r) => r.key === "enhanced_pipeline_v2_normalized");
  const selectedSentiment = sentimentTest.find((r) => r.key === "exp_b_weighted_ce_selected");
  const selectedIntent = intentTest.find((r) => r.key === "arabert_intent_selected");

  const translitChartData = transliterationTest.map((row) => ({
    name:
      row.key === "rule_based"
        ? "Rule-Based"
        : row.key === "seq2seq_lstm"
          ? "LSTM"
          : row.key === "byt5_short_pilot"
            ? "ByT5 Pilot"
            : row.key === "byt5_short_expanded_selected"
              ? "ByT5 Raw (320)"
              : row.key === "enhanced_pipeline_v2_code_switched_raw_norm"
                ? "Pipe v2 (CS)"
                : "Pipe v2 (Norm)",
    cerPct: row.cerPct,
    werPct: row.werPct,
  }));

  const sentimentChartData = sentimentTest.map((row) => ({
    name:
      row.key === "majority_baseline"
        ? "Majority"
        : row.key === "naive_bayes"
          ? "Naive Bayes"
          : row.key === "logistic_regression"
            ? "LogReg"
            : row.key === "linear_svm"
              ? "Linear SVM"
              : row.key === "exp_a_standard_ce"
                ? "AraBERT Std"
                : "AraBERT Wtd*",
    accuracyPct: row.accuracyPct,
    macroF1Pct: row.macroF1Pct,
    mixedF1Pct: row.mixedF1Pct,
  }));

  const showPart = (part: Exclude<IndependentEvalScope, "all">) => scope === "all" || scope === part;

  return (
    <div className="space-y-5" data-testid="independent-evaluation-section">
      {/* Phase 09 Summary KPI Strip */}
      <section className="rounded-xl border border-emeraldBrand/40 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light shrink-0" aria-hidden="true" />
            <h2 className="text-base font-bold text-slate-900 dark:text-white">
              {isAr
                ? `التقييم المستقل النهائي (المرحلة 09 — ${datasetAudit.totalLockedTestSamples.toLocaleString()} عينة اختبار مجمّدة)`
                : `Phase 09 Final Independent Test Evaluation (${datasetAudit.totalLockedTestSamples.toLocaleString()} Frozen Test Samples)`}
            </h2>
          </div>
          <span className={TEST_BADGE_CLASSES}>
            {isAr ? "بيانات اختبار مستقلة مجمّدة" : "Frozen Independent Test Sets"}
          </span>
        </div>

        <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
          {isAr
            ? "تُعرض أدناه نتائج النماذج والعتبات المجمّدة مسبقًا على مجموعات الاختبار المستقلة دون إعادة تدريب أو ضبط عتبات بعد فتح الاختبار، مع توثيق التداخل الرسمي في مجموعة MASSIVE والفجوة الطولية في اختبار التحويل."
            : "Pre-frozen models, weights, preprocessing, and uncertainty rules evaluated on locked test sets without post-test tuning. Zero leakage in Transliteration and ASTD Sentiment; official MASSIVE train/val overlap (284/2,974 rows) is disclosed alongside strictly unseen metrics (2,690 rows)."}
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 space-y-1">
            <div className="text-slate-600 dark:text-slate-300 font-medium">
              {isAr ? `تحويل الفرانكو (n=${datasetAudit.translitTestCount.toLocaleString()})` : `Transliteration Test (n=${datasetAudit.translitTestCount.toLocaleString()})`}
            </div>
            <div className="text-lg font-bold font-mono text-emeraldBrand dark:text-emeraldBrand-light">
              {selectedTranslit?.cerPct ?? 30.5}% CER
            </div>
            <div className="text-[11px] text-slate-600 dark:text-slate-300">
              {isAr
                ? `Pipeline v2 مقسمًا (نص خام CS: 29.63%) | فقرات متوسطة 73 كلمة`
                : `Chunked Pipeline v2 (CS 29.63%) vs 56.14% single-pass ByT5 on 73w median paragraphs`}
            </div>
          </div>

          <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 space-y-1">
            <div className="text-slate-600 dark:text-slate-300 font-medium">
              {isAr ? `تحليل المشاعر (n=${datasetAudit.sentimentTestCount})` : `Sentiment Test (n=${datasetAudit.sentimentTestCount})`}
            </div>
            <div className="text-lg font-bold font-mono text-emeraldBrand dark:text-emeraldBrand-light">
              {selectedSentiment?.accuracyPct ?? 72.12}% Acc · {selectedSentiment?.macroF1Pct ?? 58.51}% F1
            </div>
            <div className="text-[11px] text-slate-600 dark:text-slate-300">
              {isAr
                ? `المقبول: ${sentimentReliability.acceptedAccPct}% عند تغطية ${sentimentReliability.coveragePct}%`
                : `Accepted ${sentimentReliability.acceptedAccPct}% @ ${sentimentReliability.coveragePct}% coverage | ECE ${selectedSentiment?.ece?.toFixed(4)}`}
            </div>
          </div>

          <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 space-y-1">
            <div className="text-slate-600 dark:text-slate-300 font-medium">
              {isAr ? `تصنيف النوايا (n=${datasetAudit.intentTestCount.toLocaleString()})` : `Intent Test (n=${datasetAudit.intentTestCount.toLocaleString()})`}
            </div>
            <div className="text-lg font-bold font-mono text-emeraldBrand dark:text-emeraldBrand-light">
              {selectedIntent?.top1AllPct ?? 82.55}% Top-1 ({selectedIntent?.top1UnseenPct ?? 82.08}% Clean)
            </div>
            <div className="text-[11px] text-slate-600 dark:text-slate-300">
              {isAr
                ? `Top-3: ${selectedIntent?.top3AllPct}% | Macro F1 (59): ${selectedIntent?.macroF1All59Pct}%`
                : `Top-3 ${selectedIntent?.top3AllPct}% | MF1 ${selectedIntent?.macroF1All59Pct}% (59 supp.) / ${selectedIntent?.macroF1All60Pct}% (60)`}
            </div>
          </div>

          <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 space-y-1">
            <div className="text-slate-600 dark:text-slate-300 font-medium">
              {isAr ? "الأداء على CUDA (RTX 3060)" : "CUDA Engine Benchmark (RTX 3060)"}
            </div>
            <div className="text-lg font-bold font-mono text-emeraldBrand dark:text-emeraldBrand-light">
              {engineAndPerf.cuda?.warm_arabic_no_byt5_ms?.mean ?? 11.42} ms / {engineAndPerf.cuda?.warm_franco_cs_default_no_raw_ms?.mean ?? 177.66} ms
            </div>
            <div className="text-[11px] text-slate-600 dark:text-slate-300">
              {isAr
                ? `عربي / فرانكو دافئ | أقصى VRAM: ${engineAndPerf.cuda?.peak_cuda_allocated_mib} MiB`
                : `Arabic / Franco warm | Peak VRAM ${engineAndPerf.cuda?.peak_cuda_allocated_mib} / ${engineAndPerf.totalVramMib} MiB`}
            </div>
          </div>
        </div>
      </section>

      {/* Independent Transliteration Test (1,800) */}
      {showPart("transliteration") && (
        <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                {isAr
                  ? "اختبار التحويل المستقل (1,800 عينة فقرية — Egyptian-SFT-Mixture)"
                  : "Independent Test — Franco-to-Arabic Transliteration (n = 1,800 Paragraphs)"}
              </h3>
              <p className="text-xs text-slate-600 dark:text-slate-300 mt-0.5">
                {isAr
                  ? `الحد الأدنى لطول الإدخال 44 كلمة (الوسيط ${datasetAudit.translitMedianWords} كلمة) مقابل ≤20 كلمة في بيانات تحقق التدريب القصيرة؛ ${datasetAudit.translitLatinRefCount} مرجعًا يحتوي حروفًا لاتينية.`
                  : `Paragraph distribution check: min ${datasetAudit.translitMinWords} words, median ${datasetAudit.translitMedianWords} words (0 short ≤20w rows); ${datasetAudit.translitLatinRefCount} Arabic targets preserve embedded Latin tokens; 0 train/val leakage.`}
              </p>
            </div>
            <span className={TEST_BADGE_CLASSES}>
              {isAr ? "اختبار مستقل (n=1,800)" : "Independent Test (n=1,800)"}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left rtl:text-right border-collapse">
              <thead className="bg-slate-50 dark:bg-navy-900 text-slate-600 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700">
                <tr>
                  <th className="py-2 px-2.5">{isAr ? "النظام" : "System"}</th>
                  <th className="py-2 px-2.5">CER ↓ (95% CI)</th>
                  <th className="py-2 px-2.5">WER ↓</th>
                  <th className="py-2 px-2.5">Exact Match ↑</th>
                  <th className="py-2 px-2.5">EOS ↑</th>
                  <th className="py-2 px-2.5">Len Ratio</th>
                  <th className="py-2 px-2.5">ms / sample</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-700 font-mono">
                {transliterationTest.map((row) => {
                  const highlight =
                    row.key === "enhanced_pipeline_v2_normalized" ||
                    row.key === "enhanced_pipeline_v2_code_switched_raw_norm";
                  return (
                    <tr
                      key={row.key}
                      className={cn(highlight && "bg-emeraldBrand/5 dark:bg-emeraldBrand/10")}
                    >
                      <td className="py-2 px-2.5 font-sans font-semibold text-slate-900 dark:text-white">
                        {row.label}
                      </td>
                      <td className="py-2 px-2.5 font-bold text-emeraldBrand dark:text-emeraldBrand-light">
                        {row.cerPct.toFixed(2)}%{" "}
                        <span className="font-normal text-[11px] text-slate-500 dark:text-slate-400">
                          [{row.cerCi[0].toFixed(2)}, {row.cerCi[1].toFixed(2)}]
                        </span>
                      </td>
                      <td className="py-2 px-2.5">{row.werPct.toFixed(2)}%</td>
                      <td className="py-2 px-2.5">{row.exactMatchPct.toFixed(2)}%</td>
                      <td className="py-2 px-2.5">
                        {row.eosRatePct !== null ? `${row.eosRatePct.toFixed(2)}%` : "—"}
                      </td>
                      <td className="py-2 px-2.5">{row.lengthRatio.toFixed(3)}</td>
                      <td className="py-2 px-2.5">{row.latencyMs.toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={translitChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} opacity={0.45} />
                <XAxis dataKey="name" tick={{ fill: tickColor, fontSize: 11 }} />
                <YAxis tick={{ fill: tickColor, fontSize: 11 }} unit="%" />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="cerPct" name="Test CER % (Lower Better)" fill="#16835F" radius={[4, 4, 0, 0]} />
                <Bar dataKey="werPct" name="Test WER % (Lower Better)" fill="#64748B" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {/* Independent Sentiment Test (997) */}
      {showPart("sentiment") && (
        <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                {isAr
                  ? "اختبار تحليل المشاعر المستقل (ASTD — 997 تغريدة)"
                  : "Independent Test — ASTD 4-Class Sentiment & Reliability (n = 997)"}
              </h3>
              <p className="text-xs text-slate-600 dark:text-slate-300 mt-0.5">
                {isAr
                  ? "توزيع الفئات: POSITIVE=79 | NEGATIVE=168 | MIXED=83 | OBJECTIVE=667 — تسرّب بيانات صفر."
                  : `Support: POSITIVE=${datasetAudit.sentimentClassDist.POSITIVE}, NEGATIVE=${datasetAudit.sentimentClassDist.NEGATIVE}, MIXED=${datasetAudit.sentimentClassDist.MIXED}, OBJECTIVE=${datasetAudit.sentimentClassDist.OBJECTIVE} (0 train/val leakage).`}
              </p>
            </div>
            <span className={TEST_BADGE_CLASSES}>
              {isAr ? "اختبار مستقل (n=997)" : "Independent Test (n=997)"}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left rtl:text-right border-collapse">
              <thead className="bg-slate-50 dark:bg-navy-900 text-slate-600 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700">
                <tr>
                  <th className="py-2 px-2.5">{isAr ? "النموذج" : "Classifier"}</th>
                  <th className="py-2 px-2.5">Accuracy (95% CI) ↑</th>
                  <th className="py-2 px-2.5">Bal Acc ↑</th>
                  <th className="py-2 px-2.5">Macro F1 ↑</th>
                  <th className="py-2 px-2.5">MIXED F1 ↑</th>
                  <th className="py-2 px-2.5">ECE ↓</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-700 font-mono">
                {sentimentTest.map((row) => (
                  <tr
                    key={row.key}
                    className={cn(
                      row.key === "exp_b_weighted_ce_selected" &&
                        "bg-emeraldBrand/5 dark:bg-emeraldBrand/10"
                    )}
                  >
                    <td className="py-2 px-2.5 font-sans font-semibold text-slate-900 dark:text-white">
                      {row.label}
                    </td>
                    <td className="py-2 px-2.5">
                      {row.accuracyPct.toFixed(2)}%{" "}
                      <span className="text-[11px] text-slate-500 dark:text-slate-400">
                        [{row.accuracyCi[0].toFixed(1)}, {row.accuracyCi[1].toFixed(1)}]
                      </span>
                    </td>
                    <td className="py-2 px-2.5">{row.balancedAccPct.toFixed(2)}%</td>
                    <td className="py-2 px-2.5 font-bold text-emeraldBrand dark:text-emeraldBrand-light">
                      {row.macroF1Pct.toFixed(2)}%
                    </td>
                    <td className="py-2 px-2.5">{row.mixedF1Pct.toFixed(2)}%</td>
                    <td className="py-2 px-2.5">
                      {row.ece !== null ? row.ece.toFixed(4) : "— (Margin)"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3.5 space-y-2.5">
              <div className="text-xs font-bold text-slate-900 dark:text-white">
                {isAr ? "مقارنة المقاييس على مجموعة الاختبار" : "Test Accuracy, Macro F1 & MIXED F1 Comparison"}
              </div>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={sentimentChartData} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} opacity={0.45} />
                    <XAxis dataKey="name" tick={{ fill: tickColor, fontSize: 10 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: tickColor, fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Bar dataKey="accuracyPct" name="Accuracy %" fill="#16835F" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="macroF1Pct" name="Macro F1 %" fill="#38BDF8" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="mixedF1Pct" name="MIXED F1 %" fill="#F59E0B" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3.5 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-bold text-slate-900 dark:text-white">
                  {isAr ? "مصفوفة الالتباس على الاختبار (n=997)" : "Independent Test Confusion Matrix (n=997)"}
                </span>
                <div className="flex flex-wrap gap-1">
                  {[
                    { id: "exp_b", label: "Weighted (Sel)" },
                    { id: "exp_a", label: "Standard CE" },
                    { id: "logistic_regression", label: "LogReg" },
                  ].map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setTestCmChoice(opt.id as "exp_b" | "exp_a" | "logistic_regression")}
                      className={cn(
                        "px-2 py-1 rounded text-[11px] font-semibold border transition-colors",
                        testCmChoice === opt.id
                          ? "bg-emeraldBrand text-white border-emeraldBrand"
                          : "bg-white dark:bg-navy-800 border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200"
                      )}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-[11px] font-mono text-center border-collapse">
                  <thead>
                    <tr className="text-slate-500 dark:text-slate-400">
                      <th className="p-1.5 text-left">True \ Pred</th>
                      {SENTIMENT_CONFUSION_LABELS.map((l) => (
                        <th key={l} className="p-1.5">{l.slice(0, 3)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {activeTestMatrix.map((rowVals, rIdx) => (
                      <tr key={SENTIMENT_CONFUSION_LABELS[rIdx]} className="border-t border-slate-200 dark:border-slate-700">
                        <th className="p-1.5 text-left font-sans font-semibold text-slate-700 dark:text-slate-200">
                          {SENTIMENT_CONFUSION_LABELS[rIdx]}
                        </th>
                        {rowVals.map((val, cIdx) => (
                          <td
                            key={cIdx}
                            className={cn(
                              "p-1.5 rounded",
                              rIdx === cIdx
                                ? "bg-emeraldBrand/15 dark:bg-emeraldBrand/25 font-bold text-emeraldBrand dark:text-emeraldBrand-light"
                                : "text-slate-700 dark:text-slate-300"
                            )}
                          >
                            {val}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-300">
                {isAr
                  ? `دقة المقبول تحت سياسة عدم اليقين (${sentimentReliability.coveragePct}% تغطية): ${sentimentReliability.acceptedAccPct}% | رفض MIXED: ${sentimentReliability.mixedRejectionPct}%`
                  : `Frozen Uncertainty Policy (0.50/0.12): ${sentimentReliability.acceptedAccPct}% accepted accuracy at ${sentimentReliability.coveragePct}% coverage (${sentimentReliability.acceptedIncorrect} accepted errors, ${sentimentReliability.rejectedCorrect} rejected correct, ${sentimentReliability.mixedRejectionPct}% MIXED rejected).`}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
            <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3">
              <div className="font-bold text-slate-900 dark:text-white mb-2">
                {isAr ? "أداء الفئات التفصيلي — النموذج المختار (Weighted CE)" : "Selected Model Per-Class Test Metrics (Weighted CE)"}
              </div>
              <table className="w-full font-mono text-left rtl:text-right">
                <thead className="border-b border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 font-sans">
                  <tr>
                    <th className="py-1.5 px-2">Class</th>
                    <th className="py-1.5 px-2">Support</th>
                    <th className="py-1.5 px-2">Precision</th>
                    <th className="py-1.5 px-2">Recall</th>
                    <th className="py-1.5 px-2">F1 ↑</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-700">
                  {sentimentTestPerClassExpB.map((pc) => (
                    <tr key={pc.label}>
                      <td className="py-1.5 px-2 font-sans font-semibold">{pc.label}</td>
                      <td className="py-1.5 px-2">{pc.support}</td>
                      <td className="py-1.5 px-2">{pc.precisionPct}%</td>
                      <td className="py-1.5 px-2">{pc.recallPct}%</td>
                      <td className="py-1.5 px-2 font-bold text-emeraldBrand dark:text-emeraldBrand-light">{pc.f1Pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3">
              <div className="font-bold text-slate-900 dark:text-white mb-2">
                {isAr ? "منحنى التغطية والمخاطرة (التحقق من العتبات المجمّدة)" : "Risk–Coverage Curve on Test Set (Frozen Threshold Sweep)"}
              </div>
              <table className="w-full font-mono text-left rtl:text-right">
                <thead className="border-b border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 font-sans">
                  <tr>
                    <th className="py-1.5 px-2">Prob / Margin</th>
                    <th className="py-1.5 px-2">Coverage</th>
                    <th className="py-1.5 px-2">Accepted Acc ↑</th>
                    <th className="py-1.5 px-2">MIXED Rejected</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-700">
                  {sentimentReliability.riskCurve.map((pt) => (
                    <tr
                      key={pt.threshold}
                      className={cn(pt.threshold === "0.50/0.12" && "bg-emeraldBrand/5 dark:bg-emeraldBrand/10 font-bold")}
                    >
                      <td className="py-1.5 px-2">{pt.threshold}{pt.threshold === "0.50/0.12" ? " *" : ""}</td>
                      <td className="py-1.5 px-2">{pt.coveragePct}%</td>
                      <td className="py-1.5 px-2 text-emeraldBrand dark:text-emeraldBrand-light">{pt.acceptedAccPct}%</td>
                      <td className="py-1.5 px-2">{pt.mixedRejPct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {/* Independent Intent Test (2,974) */}
      {showPart("intent") && (
        <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                {isAr
                  ? "اختبار تصنيف النوايا المستقل (MASSIVE ar-SA — 2,974 مثالًا)"
                  : "Independent Test — MASSIVE ar-SA Intent Classification (n = 2,974 Official / 2,690 Clean Unseen)"}
              </h3>
              <p className="text-xs text-slate-600 dark:text-slate-300 mt-0.5">
                {isAr
                  ? `يدعم الاختبار 59 من أصل 60 نية (غياب cooking_query في الاختبار الرسمي) ويكشف ${datasetAudit.intentOverlapCount} صفًا متداخلًا مع التدريب/التحقق؛ لذا تُفصل دقة العينات غير المرئية (${datasetAudit.intentUnseenCleanCount}).`
                  : `59/60 official intents supported in test (${datasetAudit.intentMissingTestClass.join(", ")} absent); ${datasetAudit.intentOverlapCount} official test rows match train/val normalized text, reported separately from ${datasetAudit.intentUnseenCleanCount} strictly unseen clean rows.`}
              </p>
            </div>
            <span className={TEST_BADGE_CLASSES}>
              {isAr ? "اختبار مستقل (n=2,974)" : "Independent Test (n=2,974)"}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left rtl:text-right border-collapse">
              <thead className="bg-slate-50 dark:bg-navy-900 text-slate-600 dark:text-slate-300 border-b border-slate-200 dark:border-slate-700">
                <tr>
                  <th className="py-2 px-2.5">{isAr ? "النموذج" : "Classifier"}</th>
                  <th className="py-2 px-2.5">Top-1 All (2,974)</th>
                  <th className="py-2 px-2.5">Top-1 Unseen (2,690)</th>
                  <th className="py-2 px-2.5">Top-3 All ↑</th>
                  <th className="py-2 px-2.5">Macro F1 (59) ↑</th>
                  <th className="py-2 px-2.5">Macro F1 (60)</th>
                  <th className="py-2 px-2.5">Weighted F1 ↑</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-700 font-mono">
                {intentTest.map((row) => (
                  <tr
                    key={row.key}
                    className={cn(
                      row.key === "arabert_intent_selected" &&
                        "bg-emeraldBrand/5 dark:bg-emeraldBrand/10"
                    )}
                  >
                    <td className="py-2 px-2.5 font-sans font-semibold text-slate-900 dark:text-white">
                      {row.label}
                    </td>
                    <td className="py-2 px-2.5 font-bold text-emeraldBrand dark:text-emeraldBrand-light">
                      {row.top1AllPct.toFixed(2)}%
                    </td>
                    <td className="py-2 px-2.5">{row.top1UnseenPct.toFixed(2)}%</td>
                    <td className="py-2 px-2.5">{row.top3AllPct.toFixed(2)}%</td>
                    <td className="py-2 px-2.5">{row.macroF1All59Pct.toFixed(2)}%</td>
                    <td className="py-2 px-2.5">{row.macroF1All60Pct.toFixed(2)}%</td>
                    <td className="py-2 px-2.5">{row.weightedF1Pct.toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
            <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3.5 space-y-2">
              <div className="font-bold text-slate-900 dark:text-white">
                {isAr ? "تغطية الثقة وتوزيع تقييم النطاق (n=2,974)" : "Confidence Coverage & Scope Evaluator Distribution (n=2,974)"}
              </div>
              <div className="flex flex-wrap gap-2">
                <span className="px-2 py-1 rounded bg-white dark:bg-navy-800 border border-slate-200 dark:border-slate-700 font-mono">
                  Coverage: <strong>{intentCoverageAndScope.coveragePct}%</strong> → Accepted Acc: <strong>{intentCoverageAndScope.acceptedAccPct}%</strong>
                </span>
                <span className="px-2 py-1 rounded bg-white dark:bg-navy-800 border border-slate-200 dark:border-slate-700 font-mono">
                  Low-Conf: {intentCoverageAndScope.lowConfPct}% · Ambig: {intentCoverageAndScope.ambiguousPct}%
                </span>
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-300 leading-relaxed">
                {isAr
                  ? "توزيع ScopeEvaluator على استعلامات MASSIVE الصالحة داخل النطاق:"
                  : "ScopeEvaluator distribution across valid in-domain MASSIVE queries:"}{" "}
                <span className="font-mono">
                  in_scope={intentCoverageAndScope.scopeDistribution.in_scope_candidate} | ambiguous=
                  {intentCoverageAndScope.scopeDistribution.ambiguous} | non_actionable=
                  {intentCoverageAndScope.scopeDistribution.non_actionable_candidate} | uncertain=
                  {intentCoverageAndScope.scopeDistribution.uncertain} | oos_fp=
                  {intentCoverageAndScope.scopeDistribution.possible_out_of_scope}
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3.5 space-y-2">
              <div className="font-bold text-slate-900 dark:text-white">
                {isAr ? "أكثر أزواج النوايا التباسًا في الاختبار" : "Most Frequent Test Intent Confusions"}
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 font-mono text-[11px]">
                {intentCoverageAndScope.topConfusedPairs.slice(0, 6).map((cp) => (
                  <div
                    key={`${cp.gold}->${cp.predicted}`}
                    className="flex items-center justify-between gap-2 rounded bg-white dark:bg-navy-800 border border-slate-200 dark:border-slate-700 px-2 py-1"
                  >
                    <span className="truncate">{cp.gold} → {cp.predicted}</span>
                    <strong className="text-amber-600 dark:text-amber-300 shrink-0">{cp.count}</strong>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Runtime & Supplementary Challenge Audit */}
      {showPart("engine_audit") && (
        <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light shrink-0" aria-hidden="true" />
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                {isAr
                  ? "أداء المحرك الموحّد (CUDA مقابل CPU) وتحدي الـ 24 مثالًا"
                  : "Unified MasriEngine Runtime (CUDA vs CPU) & Supplementary Challenge (n = 24 Authored)"}
              </h3>
            </div>
            <span className="text-[11px] font-semibold px-2.5 py-0.5 rounded-full bg-amber-100 text-amber-950 dark:bg-amber-950/60 dark:text-amber-200">
              {isAr ? "قياس محلي + تحدٍ مؤلّف" : "Hardware Bench + Authored Challenge"}
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
            <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3">
              <div className="font-bold text-slate-900 dark:text-white mb-2 flex items-center gap-1.5">
                <Gauge className="w-3.5 h-3.5 text-emeraldBrand" aria-hidden="true" />
                <span>{isAr ? "مقارنة زمن الاستجابة واستهلاك الذاكرة" : "CUDA vs CPU Latency & Memory Footprint"}</span>
              </div>
              <table className="w-full font-mono text-left rtl:text-right">
                <thead className="border-b border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 font-sans">
                  <tr>
                    <th className="py-1.5 px-2">Measurement</th>
                    <th className="py-1.5 px-2">CUDA</th>
                    <th className="py-1.5 px-2">CPU</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-700">
                  <tr>
                    <td className="py-1.5 px-2 font-sans">Warm Arabic (skip ByT5)</td>
                    <td className="py-1.5 px-2 font-bold text-emeraldBrand dark:text-emeraldBrand-light">
                      {engineAndPerf.cuda?.warm_arabic_no_byt5_ms?.mean} ms
                    </td>
                    <td className="py-1.5 px-2">{engineAndPerf.cpu?.warm_arabic_no_byt5_ms?.mean} ms</td>
                  </tr>
                  <tr>
                    <td className="py-1.5 px-2 font-sans">Warm Franco CS (default)</td>
                    <td className="py-1.5 px-2 font-bold text-emeraldBrand dark:text-emeraldBrand-light">
                      {engineAndPerf.cuda?.warm_franco_cs_default_no_raw_ms?.mean} ms
                    </td>
                    <td className="py-1.5 px-2">{engineAndPerf.cpu?.warm_franco_cs_default_no_raw_ms?.mean} ms</td>
                  </tr>
                  <tr>
                    <td className="py-1.5 px-2 font-sans">Warm Franco (+ opt-in raw)</td>
                    <td className="py-1.5 px-2">{engineAndPerf.cuda?.warm_franco_cs_optin_with_raw_ms?.mean} ms</td>
                    <td className="py-1.5 px-2">{engineAndPerf.cpu?.warm_franco_cs_optin_with_raw_ms?.mean} ms</td>
                  </tr>
                  <tr>
                    <td className="py-1.5 px-2 font-sans">8 Concurrent Requests (4w)</td>
                    <td className="py-1.5 px-2">{engineAndPerf.cuda?.concurrent_8req_4workers_wall_ms} ms</td>
                    <td className="py-1.5 px-2">{engineAndPerf.cpu?.concurrent_8req_4workers_wall_ms} ms</td>
                  </tr>
                  <tr>
                    <td className="py-1.5 px-2 font-sans">Peak Process RSS / VRAM</td>
                    <td className="py-1.5 px-2">
                      {engineAndPerf.cuda?.peak_process_rss_mib} MiB / {engineAndPerf.cuda?.peak_cuda_allocated_mib} MiB
                    </td>
                    <td className="py-1.5 px-2">{engineAndPerf.cpu?.peak_process_rss_mib} MiB / 0 MiB</td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3.5 space-y-2.5">
              <div className="font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                <CheckCircle2 className="w-3.5 h-3.5 text-emeraldBrand" aria-hidden="true" />
                <span>
                  {isAr
                    ? "تحدي المحرك التكميلي (24 مثالًا مؤلفًا منفصلًا)"
                    : "Authored Supplementary Challenge Summary (n = 24 Disjoint Probes)"}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                <div className="rounded bg-white dark:bg-navy-800 border border-slate-200 dark:border-slate-700 p-2">
                  <div className="font-sans text-slate-500 dark:text-slate-400">Protected Tokens</div>
                  <div className="text-sm font-bold text-emeraldBrand dark:text-emeraldBrand-light">
                    {(engineAndPerf.challenge24.protected_token_preservation_rate * 100).toFixed(0)}% (40/40)
                  </div>
                </div>
                <div className="rounded bg-white dark:bg-navy-800 border border-slate-200 dark:border-slate-700 p-2">
                  <div className="font-sans text-slate-500 dark:text-slate-400">Actionable Intent Acc</div>
                  <div className="text-sm font-bold text-emeraldBrand dark:text-emeraldBrand-light">
                    {(engineAndPerf.challenge24.intent_actionable_subset_accuracy * 100).toFixed(1)}% (8/8)
                  </div>
                </div>
                <div className="rounded bg-white dark:bg-navy-800 border border-slate-200 dark:border-slate-700 p-2">
                  <div className="font-sans text-slate-500 dark:text-slate-400">Sentiment Acc (n=23)</div>
                  <div className="text-sm font-bold">
                    {(engineAndPerf.challenge24.sentiment_accuracy * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="rounded bg-white dark:bg-navy-800 border border-slate-200 dark:border-slate-700 p-2">
                  <div className="font-sans text-slate-500 dark:text-slate-400">Oracle Pair Agreement</div>
                  <div className="text-sm font-bold">
                    Sent {engineAndPerf.challenge24.oracle_propagation_summary.sentiment_pipeline_matches_oracle}/9 · Int {engineAndPerf.challenge24.oracle_propagation_summary.intent_pipeline_matches_oracle}/9
                  </div>
                </div>
              </div>
              <div className="flex items-start gap-1.5 text-[11px] text-amber-800 dark:text-amber-200 bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800/60 rounded p-2">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                <span>
                  {isAr
                    ? "تطابق لغة التحدي الصارم 58.33% بسبب تمييز المحرك بين arabic_script والنص المختلط."
                    : "Authored challenge strict language string match was 58.33% because MasriEngine intentionally emits arabic_script vs dialect labels."}
                </span>
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
