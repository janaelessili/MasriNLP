import { useEffect, useState } from "react";
import { GitCompare, Info } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import { apiClient } from "../api/client";
import { useInferenceRequest } from "../hooks/useInferenceRequest";
import type {
  AllowedBackend,
  AllowedDevice,
  AllowedProfile,
  UnifiedAnalysisResponse,
} from "../types/masrinlp";
import { TextComposer } from "../components/TextComposer";
import { SentimentCard } from "../components/SentimentCard";
import { TechnicalDetailsCard } from "../components/TechnicalDetailsCard";
import { cn } from "../utils/cn";

interface CompareResult {
  transformer: UnifiedAnalysisResponse;
  classical: UnifiedAnalysisResponse;
}

export function SentimentPage() {
  const { prefs, t, refreshSystemStatus } = useAppContext();
  const [text, setText] = useState("الموبايل حلو بس البطارية ضعيفة");
  const [compareMode, setCompareMode] = useState(false);
  const [backend, setBackend] = useState<AllowedBackend>(prefs.preferredSentimentBackend);
  const [device, setDevice] = useState<AllowedDevice>(prefs.preferredDevice);
  const [profile, setProfile] = useState<AllowedProfile>(prefs.preferredPipelineProfile);

  useEffect(() => {
    setBackend(prefs.preferredSentimentBackend);
    setDevice(prefs.preferredDevice);
    setProfile(prefs.preferredPipelineProfile);
  }, [prefs.preferredSentimentBackend, prefs.preferredDevice, prefs.preferredPipelineProfile]);

  const singleReq = useInferenceRequest<UnifiedAnalysisResponse>(() => {
    void refreshSystemStatus();
  });
  const compareReq = useInferenceRequest<CompareResult>(() => {
    void refreshSystemStatus();
  });

  const activeLoading = compareMode ? compareReq.loading : singleReq.loading;
  const activeError = compareMode ? compareReq.error : singleReq.error;
  const activeCancelled = compareMode ? compareReq.cancelledNotice : singleReq.cancelledNotice;

  const handleAnalyze = () => {
    if (compareMode) {
      void compareReq.run(async (signal) => {
        const transRes = await apiClient.sentiment(
          { text, device, pipeline_profile: profile, sentiment_backend: "transformer" },
          signal
        );
        const clsRes = await apiClient.sentiment(
          { text, device, pipeline_profile: profile, sentiment_backend: "classical" },
          signal
        );
        return { transformer: transRes, classical: clsRes };
      });
    } else {
      void singleReq.run((signal) =>
        apiClient.sentiment(
          { text, device, pipeline_profile: profile, sentiment_backend: backend },
          signal
        )
      );
    }
  };

  const disagreement =
    compareMode &&
    compareReq.data &&
    compareReq.data.transformer.sentiment.status === "completed" &&
    compareReq.data.classical.sentiment.status === "completed" &&
    compareReq.data.transformer.sentiment.sentiment !==
      compareReq.data.classical.sentiment.sentiment;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setCompareMode(false)}
            className={cn(
              "px-3.5 py-2 rounded-lg text-xs font-semibold border transition-colors",
              !compareMode
                ? "bg-emeraldBrand text-white border-emeraldBrand"
                : "bg-white dark:bg-navy-800 border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200"
            )}
          >
            {prefs.locale === "ar" ? "نموذج واحد" : "Single Classifier Mode"}
          </button>
          <button
            type="button"
            onClick={() => setCompareMode(true)}
            className={cn(
              "inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold border transition-colors",
              compareMode
                ? "bg-emeraldBrand text-white border-emeraldBrand"
                : "bg-white dark:bg-navy-800 border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200"
            )}
          >
            <GitCompare className="w-3.5 h-3.5" aria-hidden="true" />
            <span>
              {prefs.locale === "ar"
                ? "مقارنة AraBERT مع النموذج التقليدي"
                : "Compare AraBERT vs. Classical"}
            </span>
          </button>
        </div>
      </div>

      <TextComposer
        value={text}
        onChange={setText}
        onSubmit={handleAnalyze}
        onCancel={compareMode ? compareReq.cancel : singleReq.cancel}
        loading={activeLoading}
        error={activeError}
        cancelledNotice={activeCancelled}
        submitLabel={
          compareMode
            ? prefs.locale === "ar"
              ? "مقارنة النموذجين فعليًا"
              : "Compare Both Classifiers"
            : prefs.locale === "ar"
              ? "تحليل المشاعر"
              : "Analyze Sentiment"
        }
        controlsSlot={
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            {!compareMode && (
              <label className="space-y-1 block">
                <span className="font-semibold text-slate-600 dark:text-slate-300">
                  {t.common.sentimentModel}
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
            )}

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

      {!compareMode && singleReq.data && (
        <div className="space-y-5">
          <SentimentCard sentiment={singleReq.data.sentiment} />
          <TechnicalDetailsCard data={singleReq.data} />
        </div>
      )}

      {compareMode && compareReq.data && (
        <div className="space-y-5">
          {disagreement && (
            <div className="rounded-xl border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/30 p-3 text-xs text-amber-900 dark:text-amber-200 flex items-start gap-2">
              <Info className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span>
                {prefs.locale === "ar"
                  ? "اختلف تنبؤ المحوّل عن النموذج التقليدي؛ ولا يُعد اختلاف النموذجين برهانًا على صحة أحدهما دون مراجعة النص نفسه."
                  : "AraBERT and Logistic Regression disagree on this input. Model disagreement alone does not establish which prediction is ground truth."}
              </span>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="space-y-2">
              <div className="text-xs font-bold text-slate-600 dark:text-slate-300">
                {prefs.locale === "ar"
                  ? "AraBERT — تحليل المشاعر (المحوّل)"
                  : "AraBERT — Sentiment Analysis (Transformer)"}
              </div>
              <SentimentCard sentiment={compareReq.data.transformer.sentiment} />
            </div>
            <div className="space-y-2">
              <div className="text-xs font-bold text-slate-600 dark:text-slate-300">
                {prefs.locale === "ar"
                  ? "مصنف المشاعر التقليدي (الانحدار اللوجستي)"
                  : "Classical Sentiment Classifier (Logistic Regression)"}
              </div>
              <SentimentCard sentiment={compareReq.data.classical.sentiment} />
            </div>
          </div>

          <TechnicalDetailsCard data={compareReq.data.transformer} />
        </div>
      )}
    </div>
  );
}
