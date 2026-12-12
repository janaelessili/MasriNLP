import { useState } from "react";
import { ChevronDown, ChevronUp, Download, AlertTriangle, ArrowRightLeft } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import type { UnifiedAnalysisResponse } from "../types/masrinlp";
import { CopyButton } from "./CopyButton";

export function TechnicalDetailsCard({ data }: { data: UnifiedAnalysisResponse }) {
  const { prefs, t } = useAppContext();
  const [expanded, setExpanded] = useState(false);

  const prettyJson = JSON.stringify(data, null, 2);

  const handleDownload = () => {
    const blob = new Blob([prettyJson], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `masrinlp-${data.request_id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 overflow-hidden">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
        className="w-full flex items-center justify-between px-4 sm:px-5 py-3.5 text-left rtl:text-right hover:bg-slate-50 dark:hover:bg-navy-700/40 transition-colors"
      >
        <div>
          <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100">
            {t.common.technicalDetails}
          </h3>
          <p className="text-xs text-slate-600 dark:text-slate-300 font-mono mt-0.5" dir="ltr">
            request_id={data.request_id.slice(0, 12)}... • v{data.schema_version} •{" "}
            {data.total_processing_time_ms.toFixed(2)} ms • profile={data.pipeline_profile}
          </p>
        </div>
        {expanded ? (
          <ChevronUp className="w-4 h-4 text-slate-500 shrink-0" aria-hidden="true" />
        ) : (
          <ChevronDown className="w-4 h-4 text-slate-500 shrink-0" aria-hidden="true" />
        )}
      </button>

      {expanded && (
        <div className="border-t border-slate-200 dark:border-slate-700/80 p-4 sm:p-5 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3">
              <div className="font-semibold text-slate-700 dark:text-slate-200 mb-1.5">
                {prefs.locale === "ar" ? "النماذج المستخدمة" : "Models Used"}
              </div>
              {Object.entries(data.models_used).map(([k, v]) => (
                <div key={k} className="flex justify-between gap-2 py-0.5 font-mono">
                  <span className="text-slate-500">{k}:</span>
                  <span className="text-slate-900 dark:text-slate-100 truncate">{v ?? "skipped"}</span>
                </div>
              ))}
            </div>

            <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3">
              <div className="font-semibold text-slate-700 dark:text-slate-200 mb-1.5">
                {prefs.locale === "ar" ? "أجهزة التنفيذ" : "Devices & Statuses"}
              </div>
              {Object.entries(data.devices_used).map(([k, v]) => (
                <div key={k} className="flex justify-between gap-2 py-0.5 font-mono">
                  <span className="text-slate-500">{k}:</span>
                  <span className="text-slate-900 dark:text-slate-100">{v ?? "—"}</span>
                </div>
              ))}
            </div>

            <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3">
              <div className="font-semibold text-slate-700 dark:text-slate-200 mb-1.5">
                {prefs.locale === "ar" ? "تفصيل الأزمنة (مللي ثانية)" : "Timing Breakdown (ms)"}
              </div>
              {Object.entries(data.timing_breakdown_ms).map(([k, v]) => (
                <div key={k} className="flex justify-between gap-2 py-0.5 font-mono">
                  <span className="text-slate-500 truncate">{k}:</span>
                  <span className="text-slate-900 dark:text-slate-100">{v.toFixed(2)}</span>
                </div>
              ))}
            </div>
          </div>

          {data.fallback_events.length > 0 && (
            <div className="rounded-lg border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/30 p-3 text-xs space-y-1">
              <div className="font-semibold flex items-center gap-1.5 text-amber-900 dark:text-amber-200">
                <ArrowRightLeft className="w-3.5 h-3.5" aria-hidden="true" />
                <span>{t.common.fallbacksTitle}</span>
              </div>
              {data.fallback_events.map((fb, idx) => (
                <div key={idx} className="font-mono text-amber-800 dark:text-amber-300">
                  [{fb.component}] {fb.from} → {fb.to}: {fb.reason}
                </div>
              ))}
            </div>
          )}

          {data.warnings.length > 0 && (
            <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 text-xs space-y-1">
              <div className="font-semibold flex items-center gap-1.5 text-slate-800 dark:text-slate-200">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-500" aria-hidden="true" />
                <span>{t.common.warningsTitle}</span>
              </div>
              <ul className="list-disc list-inside space-y-0.5 text-slate-600 dark:text-slate-300">
                {data.warnings.map((w, idx) => (
                  <li key={idx}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                {prefs.locale === "ar" ? "استجابة API الكاملة (JSON)" : "Raw JSON Response"}
              </span>
              <div className="flex items-center gap-2">
                <CopyButton text={prettyJson} />
                <button
                  type="button"
                  onClick={handleDownload}
                  className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-md border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-700"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{t.common.downloadJson}</span>
                </button>
              </div>
            </div>
            <pre
              dir="ltr"
              className="max-h-80 overflow-auto rounded-lg border border-slate-200 dark:border-slate-700 bg-navy-950 text-slate-100 p-3 text-[11px] font-mono leading-relaxed"
            >
              {prettyJson}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}
