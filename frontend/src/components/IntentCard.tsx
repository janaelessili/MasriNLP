import { useState } from "react";
import { AlertTriangle, ChevronDown, ChevronUp, ShieldAlert } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import { getFriendlyModelName } from "../i18n/translations";
import type {
  ActionabilityScopeStatus,
  CompletedIntentPayload,
  CompletedPredictionStatusPayload,
  SkippedOrFailedTaskPayload,
  TopIntentCandidate,
} from "../types/masrinlp";
import { cn } from "../utils/cn";

const SCOPE_STYLES: Record<ActionabilityScopeStatus, string> = {
  in_scope_candidate: "bg-emerald-100 text-emerald-950 border-emerald-300 dark:bg-emerald-950/60 dark:text-emerald-200 dark:border-emerald-700",
  uncertain: "bg-amber-100 text-amber-950 border-amber-300 dark:bg-amber-950/60 dark:text-amber-200 dark:border-amber-700",
  ambiguous: "bg-amber-100 text-amber-950 border-amber-300 dark:bg-amber-950/60 dark:text-amber-200 dark:border-amber-700",
  possible_out_of_scope: "bg-rose-100 text-rose-950 border-rose-300 dark:bg-rose-950/60 dark:text-rose-200 dark:border-rose-700",
  possible_multi_intent: "bg-indigo-100 text-indigo-950 border-indigo-300 dark:bg-indigo-950/60 dark:text-indigo-200 dark:border-indigo-700",
  non_actionable_candidate: "bg-slate-200 text-slate-950 border-slate-300 dark:bg-slate-700 dark:text-slate-100 dark:border-slate-600",
};

function explainScopeEvidence(evidence: string[], locale: "en" | "ar"): string | null {
  if (evidence.includes("ood_banking_or_tax")) {
    return locale === "ar"
      ? "تم رصد مصطلحات معاملات بنكية أو مالية خارج نطاق النوايا الـ 60 المدعومة في MASSIVE."
      : "Banking or financial transaction terms detected outside the 60 supported MASSIVE assistant intents.";
  }
  if (evidence.includes("ood_medical_dosage")) {
    return locale === "ar"
      ? "تم رصد استفسار طبي أو علاجي خارج نطاق المساعد المدعوم."
      : "Medical/dosage terms detected outside the supported assistant domains.";
  }
  if (evidence.includes("ood_account_password_or_gov")) {
    return locale === "ar"
      ? "تم رصد طلب متعلق بكلمات المرور أو إجراءات حكومية غير مدعومة."
      : "Account security or government workflow detected outside supported domains.";
  }
  if (evidence.includes("ood_coding_or_legal_pdf")) {
    return locale === "ar"
      ? "تم رصد محتوى برمجي أو قانوني خارج نطاق النوايا المدعومة."
      : "Programming or legal workflow terms detected outside supported domains.";
  }
  return null;
}

export function IntentCard({
  intent,
  topIntents,
  predictionStatus,
  scenario,
  compact = false,
}: {
  intent: CompletedIntentPayload | SkippedOrFailedTaskPayload;
  topIntents: TopIntentCandidate[];
  predictionStatus: CompletedPredictionStatusPayload | SkippedOrFailedTaskPayload;
  scenario: string;
  compact?: boolean;
}) {
  const { prefs, t } = useAppContext();
  const [rawExpanded, setRawExpanded] = useState(false);

  if (intent.status !== "completed") {
    return (
      <div className="rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-navy-800 p-4">
        <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
          {t.nav.intent}
        </h3>
        <div className="mt-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 px-3 py-2 text-xs text-slate-600 dark:text-slate-300">
          <span className="font-semibold uppercase">
            {intent.status === "skipped" ? t.common.skipped : t.common.failed}:
          </span>{" "}
          {intent.reason || intent.error || "—"}
        </div>
      </div>
    );
  }

  const isProb = intent.score_type === "softmax_probability" || intent.score_type === "predict_proba";
  const scope = predictionStatus.status === "completed" ? predictionStatus : null;
  const scopeStatus: ActionabilityScopeStatus = scope?.scope_status ?? "in_scope_candidate";
  const isDeferredScope = scopeStatus !== "in_scope_candidate";
  const evidenceExplanation = scope ? explainScopeEvidence(scope.scope_evidence, prefs.locale) : null;
  const friendlyModel = getFriendlyModelName(intent.model_name, prefs.locale);

  const primaryTitle =
    scopeStatus === "possible_out_of_scope"
      ? t.scopeLabels.possible_out_of_scope
      : scopeStatus === "non_actionable_candidate"
        ? t.scopeLabels.non_actionable_candidate
        : scopeStatus === "possible_multi_intent"
          ? t.scopeLabels.possible_multi_intent
          : scopeStatus === "ambiguous"
            ? t.scopeLabels.ambiguous
            : scopeStatus === "uncertain"
              ? t.scopeLabels.uncertain
              : prefs.locale === "ar"
                ? intent.intent_arabic
                : intent.intent_english;

  const candidatesList = (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between text-xs text-slate-600 dark:text-slate-300">
        <span>
          {isDeferredScope
            ? prefs.locale === "ar"
              ? "مخرجات المصنف المغلق الخام (أقرب المرشحين غير المؤكدين)"
              : "Raw Closed-Set Classifier Output (Unconfirmed Top-3)"
            : prefs.locale === "ar"
              ? "أفضل 3 نوايا مرشحة"
              : "Top-3 Predicted Intent Candidates"}
        </span>
        <span className="font-mono text-[11px]" dir="ltr">
          {intent.score_type}
        </span>
      </div>
      {topIntents.map((cand) => {
        const pct = isProb ? Math.max(0, Math.min(100, cand.score * 100)) : 0;
        return (
          <div key={cand.intent} className="space-y-1">
            <div className="flex items-center justify-between text-xs gap-2">
              <div className="truncate">
                <span className="font-mono font-bold text-emeraldBrand dark:text-emeraldBrand-light me-1.5" dir="ltr">
                  #{cand.rank}
                </span>
                <span className="font-semibold text-slate-800 dark:text-slate-100">
                  {prefs.locale === "ar" ? cand.intent_arabic : cand.intent_english}
                </span>{" "}
                <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400" dir="ltr">
                  ({cand.intent} • id={cand.intent_id})
                </span>
              </div>
              <span className="font-mono font-semibold shrink-0" dir="ltr">
                {isProb ? `${(cand.score * 100).toFixed(2)}%` : cand.score.toFixed(4)}
              </span>
            </div>
            {isProb && (
              <div className="h-2 w-full rounded-full bg-slate-100 dark:bg-navy-900 overflow-hidden">
                <div
                  className={cn(
                    "h-full rounded-full",
                    !isDeferredScope && cand.rank === 1
                      ? "bg-emeraldBrand dark:bg-emeraldBrand-light"
                      : "bg-slate-400 dark:bg-slate-600"
                  )}
                  style={{ width: `${pct}%` }}
                />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-3.5">
      <div className="flex flex-wrap items-start justify-between gap-2.5">
        <div>
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">{t.nav.intent}</h3>
          <p className="text-xs text-slate-600 dark:text-slate-300 mt-0.5">
            {friendlyModel}
            {!compact && (
              <>
                {" • "}
                <span className="font-mono text-[11px]" dir="ltr">
                  {intent.model_name}
                </span>
              </>
            )}
          </p>
        </div>

        {scope && (
          <span className={cn("px-2.5 py-1 rounded-full text-xs font-semibold border", SCOPE_STYLES[scopeStatus])}>
            {t.scopeLabels[scopeStatus] ?? scopeStatus}
          </span>
        )}
      </div>

      {/* Primary Decision Box: Out-of-Scope / Uncertain / Non-Actionable overrides raw label cleanly */}
      {isDeferredScope ? (
        <div className="rounded-lg border border-rose-200 dark:border-rose-800/70 bg-rose-50/70 dark:bg-rose-950/25 p-3.5 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-base font-bold text-slate-950 dark:text-white">
              {primaryTitle}
            </div>
            {scope && (
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-white/80 dark:bg-navy-900 text-slate-700 dark:text-slate-200 border border-slate-200 dark:border-slate-700" dir="ltr">
                actionable={String(scope.is_actionable_candidate)}
              </span>
            )}
          </div>
          <p className="text-xs text-slate-700 dark:text-slate-200 leading-relaxed">
            {evidenceExplanation ??
              (prefs.locale === "ar"
                ? "لم يتم تأكيد نية مدعومة بثقة كافية لهذا النص من بين فئات MASSIVE الـ 60؛ راجع التحذيرات وتفاصيل المصنف الخام أدناه."
                : "No supported MASSIVE assistant intent was confidently established for this input; inspect scope evidence and raw closed-set candidates below.")}
          </p>
          {scope && scope.scope_evidence.length > 0 && (
            <div className="text-[11px] text-slate-600 dark:text-slate-300">
              <span className="font-semibold">
                {prefs.locale === "ar" ? "الدليل:" : "Scope Evidence:"}
              </span>{" "}
              <span className="font-mono" dir="ltr">
                {scope.scope_evidence.join(", ")}
              </span>
            </div>
          )}
        </div>
      ) : (
        <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3.5 flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-base font-bold text-slate-900 dark:text-white">
              {prefs.locale === "ar" ? intent.intent_arabic : intent.intent_english}
            </div>
            <div className="text-xs text-slate-600 dark:text-slate-300 mt-0.5">
              {prefs.locale === "ar" ? intent.intent_english : intent.intent_arabic} •{" "}
              <span className="font-mono" dir="ltr">
                {intent.intent} ({scenario})
              </span>
            </div>
          </div>
          {scope && (
            <div className="text-xs text-right rtl:text-left font-mono text-slate-600 dark:text-slate-300" dir="ltr">
              <div>status={scope.model_prediction_status}</div>
              <div>actionable={String(scope.is_actionable_candidate)}</div>
            </div>
          )}
        </div>
      )}

      {/* Warnings if any */}
      {scope && scope.scope_warnings.length > 0 && (
        <div className="space-y-1">
          {scope.scope_warnings.map((w, i) => (
            <div
              key={i}
              className="flex items-start gap-2 rounded-lg border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/30 px-3 py-2 text-xs text-amber-950 dark:text-amber-200"
            >
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{w}</span>
            </div>
          ))}
        </div>
      )}

      {/* When out-of-scope or deferred, keep raw closed-set candidates in a clearly labeled expandable diagnostic block */}
      {isDeferredScope ? (
        <div className="rounded-lg border border-slate-200 dark:border-slate-700 overflow-hidden">
          <button
            type="button"
            onClick={() => setRawExpanded((v) => !v)}
            aria-expanded={rawExpanded}
            className="w-full flex items-center justify-between px-3 py-2 text-xs font-semibold bg-slate-50 dark:bg-navy-900 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-700/50"
          >
            <span>
              {prefs.locale === "ar"
                ? `عرض تشخيص المصنف الخام (أقرب نية مسجلة: ${intent.intent_arabic})`
                : `Inspect Raw Closed-Set Classifier Output (Top raw guess: ${intent.intent_english})`}
            </span>
            {rawExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </button>
          {rawExpanded && <div className="p-3 bg-white dark:bg-navy-800 border-t border-slate-200 dark:border-slate-700">{candidatesList}</div>}
        </div>
      ) : (
        !compact && candidatesList
      )}

      <div className="flex items-start gap-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900/70 px-3 py-2 text-[11px] text-slate-600 dark:text-slate-300">
        <ShieldAlert className="w-3.5 h-3.5 shrink-0 mt-0.5 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
        <span>
          {t.common.noExternalActionsNotice} {t.common.uncalibratedNote}
        </span>
      </div>
    </div>
  );
}
