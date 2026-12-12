import { RefreshCw, RotateCcw, ShieldCheck } from "lucide-react";
import { useAppContext, type ThemePreference } from "../contexts/AppContext";
import type { AllowedBackend, AllowedDevice, AllowedProfile } from "../types/masrinlp";

export function SettingsPage() {
  const {
    prefs,
    updatePrefs,
    resetPrefs,
    t,
    connection,
    health,
    readiness,
    models,
    refreshSystemStatus,
  } = useAppContext();

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-slate-900 dark:text-white">
              {prefs.locale === "ar" ? "التفضيلات التشغيلية المحلية" : "Functional Inference & Interface Preferences"}
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {prefs.locale === "ar"
                ? "تنطبق التفضيلات التالية مباشرة على طلبات التحليل اللاحقة عبر جميع صفحات التطبيق."
                : "Changes take effect immediately across all subsequent API calls in Workspace, Franco, Text Processing, Sentiment, and Intent pages."}
            </p>
          </div>
          <button
            type="button"
            onClick={resetPrefs}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-600 text-xs font-semibold hover:bg-slate-100 dark:hover:bg-navy-700"
          >
            <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>{prefs.locale === "ar" ? "استعادة الافتراضي" : "Reset Defaults"}</span>
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 text-xs">
          <label className="space-y-1.5 block">
            <span className="font-semibold text-slate-700 dark:text-slate-200">
              {prefs.locale === "ar" ? "لغة الواجهة والاتجاه" : "Interface Language & Layout"}
            </span>
            <select
              value={prefs.locale}
              onChange={(e) => updatePrefs({ locale: e.target.value as "en" | "ar" })}
              className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 px-3 py-2"
            >
              <option value="en">English (LTR)</option>
              <option value="ar">العربية (RTL)</option>
            </select>
          </label>

          <label className="space-y-1.5 block">
            <span className="font-semibold text-slate-700 dark:text-slate-200">
              {prefs.locale === "ar" ? "المظهر" : "Theme Mode"}
            </span>
            <select
              value={prefs.theme}
              onChange={(e) => updatePrefs({ theme: e.target.value as ThemePreference })}
              className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 px-3 py-2"
            >
              <option value="system">{prefs.locale === "ar" ? "تلقائي (نظام التشغيل)" : "System Default"}</option>
              <option value="light">{prefs.locale === "ar" ? "فاتح" : "Light"}</option>
              <option value="dark">{prefs.locale === "ar" ? "داكن" : "Dark"}</option>
            </select>
          </label>

          <label className="space-y-1.5 block">
            <span className="font-semibold text-slate-700 dark:text-slate-200">{t.common.device}</span>
            <select
              value={prefs.preferredDevice}
              onChange={(e) => updatePrefs({ preferredDevice: e.target.value as AllowedDevice })}
              className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 px-3 py-2"
            >
              <option value="auto">{t.devices.auto}</option>
              <option value="cuda">{t.devices.cuda}</option>
              <option value="cpu">{t.devices.cpu}</option>
            </select>
          </label>

          <label className="space-y-1.5 block">
            <span className="font-semibold text-slate-700 dark:text-slate-200">{t.common.sentimentModel}</span>
            <select
              value={prefs.preferredSentimentBackend}
              onChange={(e) => updatePrefs({ preferredSentimentBackend: e.target.value as AllowedBackend })}
              className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 px-3 py-2"
            >
              <option value="auto">{t.backends.auto}</option>
              <option value="transformer">{t.backends.transformer}</option>
              <option value="classical">{t.backends.classical}</option>
            </select>
          </label>

          <label className="space-y-1.5 block">
            <span className="font-semibold text-slate-700 dark:text-slate-200">{t.common.intentModel}</span>
            <select
              value={prefs.preferredIntentBackend}
              onChange={(e) => updatePrefs({ preferredIntentBackend: e.target.value as AllowedBackend })}
              className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 px-3 py-2"
            >
              <option value="auto">{t.backends.auto}</option>
              <option value="transformer">{t.backends.transformer}</option>
              <option value="classical">{t.backends.classical}</option>
            </select>
          </label>

          <label className="space-y-1.5 block">
            <span className="font-semibold text-slate-700 dark:text-slate-200">{t.common.profile}</span>
            <select
              value={prefs.preferredPipelineProfile}
              onChange={(e) => updatePrefs({ preferredPipelineProfile: e.target.value as AllowedProfile })}
              className="w-full rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 px-3 py-2"
            >
              <option value="improved">{t.profiles.improved}</option>
              <option value="legacy">{t.profiles.legacy}</option>
            </select>
          </label>
        </div>

        <div className="flex items-start gap-2 rounded-lg border border-emeraldBrand/30 bg-emeraldBrand/5 dark:bg-emeraldBrand/10 p-3 text-xs text-slate-700 dark:text-slate-200">
          <ShieldCheck className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light shrink-0 mt-0.5" aria-hidden="true" />
          <span>
            {prefs.locale === "ar"
              ? "الخصوصية: يتم حفظ التفضيلات الشكلية فقط في المتصفح (localStorage)، ولا يتم تخزين نصوص المستخدمين أو نتائج التنبؤات محليًا أو على الخادم."
              : "Privacy Notice: Only non-sensitive UI preferences are stored in localStorage. User text and model predictions are never persisted by default."}
          </span>
        </div>
      </div>

      {/* Live Backend & GPU Inventory */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">
            {prefs.locale === "ar" ? "فحص الاتصال والموارد الحية" : "Live Backend & Hardware Diagnostics"}
          </h3>
          <button
            type="button"
            onClick={() => void refreshSystemStatus()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-600 text-xs font-semibold hover:bg-slate-100 dark:hover:bg-navy-700"
          >
            <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>{prefs.locale === "ar" ? "تحديث الحالة" : "Refresh Status"}</span>
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
          <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 space-y-1">
            <div>
              <span className="text-slate-500 dark:text-slate-400">
                {prefs.locale === "ar" ? "حالة الاتصال: " : "Connection: "}
              </span>
              <span className="font-mono font-semibold" dir="ltr">{connection}</span>
            </div>
            <div>
              <span className="text-slate-500 dark:text-slate-400">
                {prefs.locale === "ar" ? "مدة التشغيل: " : "Uptime: "}
              </span>
              <span className="font-mono" dir="ltr">{health?.uptime_s ?? "—"}s</span>
            </div>
          </div>
          <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 space-y-1">
            <div>
              <span className="text-slate-500 dark:text-slate-400">
                {prefs.locale === "ar" ? "توفر CUDA: " : "CUDA Available: "}
              </span>
              <span className="font-mono font-semibold" dir="ltr">
                {readiness ? String(readiness.cuda_available) : "—"}
              </span>
            </div>
            <div>
              <span className="text-slate-500 dark:text-slate-400">
                {prefs.locale === "ar" ? "حالة التهيئة: " : "Initialization: "}
              </span>
              <span className="font-mono" dir="ltr">{readiness?.initialization_state ?? "—"}</span>
            </div>
          </div>
          <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 p-3 space-y-1">
            <div>
              <span className="text-slate-500 dark:text-slate-400">
                {prefs.locale === "ar" ? "ذاكرة العملية (RSS): " : "Process RSS: "}
              </span>
              <span className="font-mono" dir="ltr">
                {models?.resources?.resources?.process_rss_mib ?? "—"} MiB
              </span>
            </div>
            <div>
              <span className="text-slate-500 dark:text-slate-400">
                {prefs.locale === "ar" ? "ذاكرة CUDA المخصصة: " : "CUDA Allocated: "}
              </span>
              <span className="font-mono" dir="ltr">
                {models?.resources?.resources?.cuda_allocated_mib ?? "—"} MiB
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
