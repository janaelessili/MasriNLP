import { AlertCircle, AlertTriangle, Info } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import { getFriendlyModelName } from "../i18n/translations";
import type {
  CompletedSentimentPayload,
  SentimentLabel,
  SkippedOrFailedTaskPayload,
} from "../types/masrinlp";
import { cn } from "../utils/cn";

const SENTIMENT_BADGE_COLORS: Record<SentimentLabel, string> = {
  POSITIVE: "bg-emerald-100 text-emerald-950 border-emerald-300 dark:bg-emerald-950/60 dark:text-emerald-200 dark:border-emerald-700",
  NEGATIVE: "bg-rose-100 text-rose-950 border-rose-300 dark:bg-rose-950/60 dark:text-rose-200 dark:border-rose-700",
  MIXED: "bg-amber-100 text-amber-950 border-amber-300 dark:bg-amber-950/60 dark:text-amber-200 dark:border-amber-700",
  OBJECTIVE: "bg-sky-100 text-sky-950 border-sky-300 dark:bg-sky-950/60 dark:text-sky-200 dark:border-sky-700",
};

const SENTIMENT_BAR_COLORS: Record<SentimentLabel, string> = {
  POSITIVE: "bg-emerald-600 dark:bg-emerald-500",
  NEGATIVE: "bg-rose-600 dark:bg-rose-500",
  MIXED: "bg-amber-500 dark:bg-amber-400",
  OBJECTIVE: "bg-sky-600 dark:bg-sky-500",
};

const ALL_CLASSES: SentimentLabel[] = ["POSITIVE", "NEGATIVE", "MIXED", "OBJECTIVE"];

export function SentimentCard({
  sentiment,
  compact = false,
}: {
  sentiment: CompletedSentimentPayload | SkippedOrFailedTaskPayload;
  compact?: boolean;
}) {
  const { prefs, t } = useAppContext();

  if (sentiment.status !== "completed") {
    return (
      <div className="rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-navy-800 p-4">
        <h3 className="text-sm font-bold text-slate-900 dark:text-slate-100">
          {t.nav.sentiment}
        </h3>
        <div className="mt-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 px-3 py-2 text-xs text-slate-600 dark:text-slate-300">
          <span className="font-semibold uppercase">
            {sentiment.status === "skipped" ? t.common.skipped : t.common.failed}:
          </span>{" "}
          {sentiment.reason || sentiment.error || "—"}
        </div>
      </div>
    );
  }

  const isProbabilityLike =
    sentiment.score_type === "softmax_probability" || sentiment.score_type === "predict_proba";
  const isUncertain = sentiment.prediction_status === "uncertain";
  const localizedMain = t.sentimentLabels[sentiment.sentiment];
  const friendlyModel = getFriendlyModelName(sentiment.model_name, prefs.locale);
  const badgeText =
    prefs.locale === "ar"
      ? `${localizedMain} (${sentiment.sentiment})`
      : localizedMain;

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-3.5">
      <div className="flex flex-wrap items-start justify-between gap-2.5">
        <div>
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">{t.nav.sentiment}</h3>
          <p className="text-xs text-slate-600 dark:text-slate-300 mt-0.5">
            {friendlyModel}
            {!compact && (
              <>
                {" • "}
                <span className="font-mono text-[11px]" dir="ltr">
                  {sentiment.model_name}
                </span>
              </>
            )}{" "}
            •{" "}
            <span className="font-mono text-[11px]" dir="ltr">
              {sentiment.processing_time_ms.toFixed(2)} ms
            </span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {isUncertain && (
            <span className="px-2.5 py-1 rounded-full text-[11px] font-semibold border border-amber-300 dark:border-amber-700 bg-amber-100 text-amber-950 dark:bg-amber-950/60 dark:text-amber-200">
              {prefs.locale === "ar" ? "ثقة متقاربة (غير حاسم)" : "Uncertain Polarity"}
            </span>
          )}
          <span
            className={cn(
              "px-3 py-1 rounded-full text-xs font-bold border tracking-wide",
              SENTIMENT_BADGE_COLORS[sentiment.sentiment]
            )}
          >
            {badgeText}
          </span>
        </div>
      </div>

      {/* Reliability Uncertainty Callout (preserves highest-scoring class cleanly) */}
      {isUncertain && (
        <div className="flex items-start gap-2 rounded-lg border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/30 px-3 py-2 text-xs text-amber-950 dark:text-amber-200">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <div className="space-y-0.5">
            <div className="font-semibold">
              {prefs.locale === "ar"
                ? `تنبيه موثوقية: الفئة الأعلى (${localizedMain}) تتفوق بهامش ضيق ولا تُعد حاسمة.`
                : `Reliability Advisory: Top class (${localizedMain}) is only a narrow model candidate; competing sentiment signals detected.`}
            </div>
            <div className="text-[11px] font-mono opacity-90" dir="ltr">
              {sentiment.top1_score !== undefined && sentiment.score_margin !== undefined
                ? `top1=${isProbabilityLike ? `${(sentiment.top1_score * 100).toFixed(2)}%` : sentiment.top1_score.toFixed(4)} • margin=${isProbabilityLike ? `${(sentiment.score_margin * 100).toFixed(2)}%` : sentiment.score_margin.toFixed(4)}${sentiment.score_entropy !== undefined && sentiment.score_entropy !== null ? ` • entropy=${sentiment.score_entropy.toFixed(3)}` : ""}`
                : sentiment.uncertainty_reason || ""}
            </div>
          </div>
        </div>
      )}

      {/* Classifier-specific processed input */}
      {!compact && (
        <div className="text-xs rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 px-3 py-2">
          <span className="font-medium text-slate-600 dark:text-slate-300">
            {prefs.locale === "ar" ? "النص المُمرَّر لمصنف المشاعر:" : "Classifier Processed Input:"}
          </span>{" "}
          <span className="font-medium text-slate-900 dark:text-slate-100">{sentiment.processed_text}</span>
        </div>
      )}

      {/* All 4 classes strictly honoring score_type (no fake probability bars on decision_function) */}
      <div className="space-y-2">
        <div className="flex items-center justify-between text-xs text-slate-600 dark:text-slate-300">
          <span>
            {t.common.scoreType}:{" "}
            <span className="font-mono font-medium" dir="ltr">
              {sentiment.score_type}
            </span>
          </span>
        </div>

        {ALL_CLASSES.map((cls) => {
          const val = sentiment.class_scores[cls] ?? 0;
          const pct = isProbabilityLike ? Math.max(0, Math.min(100, val * 100)) : 0;
          const clsLabel = t.sentimentLabels[cls];
          return (
            <div key={cls} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-700 dark:text-slate-200">
                  {clsLabel}{" "}
                  {prefs.locale === "ar" && (
                    <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400" dir="ltr">
                      ({cls})
                    </span>
                  )}
                </span>
                <span className="font-mono font-semibold text-slate-900 dark:text-slate-100" dir="ltr">
                  {isProbabilityLike ? `${(val * 100).toFixed(2)}%` : val.toFixed(4)}
                </span>
              </div>
              {isProbabilityLike && (
                <div className="h-2 w-full rounded-full bg-slate-100 dark:bg-navy-900 overflow-hidden">
                  <div
                    className={cn("h-full rounded-full transition-all", SENTIMENT_BAR_COLORS[cls])}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="flex items-start gap-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900/70 px-3 py-2 text-[11px] text-slate-600 dark:text-slate-300">
        <Info className="w-3.5 h-3.5 shrink-0 mt-0.5 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
        <span>
          {sentiment.score_type === "decision_function"
            ? t.common.decisionScoreNote
            : t.common.uncalibratedNote}
        </span>
      </div>

      {!compact && sentiment.warnings.length > 0 && (
        <div className="space-y-1">
          {sentiment.warnings.map((w, idx) => (
            <div
              key={idx}
              className="flex items-start gap-2 rounded-lg border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/30 px-3 py-2 text-xs text-amber-950 dark:text-amber-200"
            >
              <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{w}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
