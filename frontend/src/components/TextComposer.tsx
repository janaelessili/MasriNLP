import { useState, type KeyboardEvent } from "react";
import { ClipboardPaste, Play, Sparkles, Trash2, XCircle } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import { CURATED_EXAMPLES, type ExampleInput } from "../data/examples";
import type { ApiErrorResponse } from "../types/masrinlp";
import { codePointLength, detectTextDirection } from "../utils/unicode";
import { cn } from "../utils/cn";

interface TextComposerProps {
  value: string;
  onChange: (next: string) => void;
  onSubmit: () => void;
  onCancel?: () => void;
  loading: boolean;
  error: ApiErrorResponse | null;
  cancelledNotice?: boolean;
  placeholder?: string;
  submitLabel?: string;
  examples?: ExampleInput[];
  controlsSlot?: React.ReactNode;
}

export function TextComposer({
  value,
  onChange,
  onSubmit,
  onCancel,
  loading,
  error,
  cancelledNotice = false,
  placeholder,
  submitLabel,
  examples = CURATED_EXAMPLES,
  controlsSlot,
}: TextComposerProps) {
  const { prefs, t } = useAppContext();
  const [localError, setLocalError] = useState<string | null>(null);
  const [pasteUnsupported, setPasteUnsupported] = useState(false);

  const cpCount = codePointLength(value);
  const trimmedEmpty = !value.trim();
  const isOversized = cpCount > 2000;
  const textDir = value.trim() ? detectTextDirection(value) : prefs.locale === "ar" ? "rtl" : "ltr";

  const handleTriggerSubmit = () => {
    if (trimmedEmpty) {
      setLocalError(t.common.emptyWarning);
      return;
    }
    if (isOversized) {
      setLocalError(t.common.oversizedWarning);
      return;
    }
    setLocalError(null);
    onSubmit();
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      if (!loading) {
        handleTriggerSubmit();
      }
    }
  };

  const handlePaste = async () => {
    if (typeof navigator !== "undefined" && navigator.clipboard?.readText) {
      try {
        const clip = await navigator.clipboard.readText();
        onChange(clip);
        setLocalError(null);
        setPasteUnsupported(false);
      } catch {
        setPasteUnsupported(true);
      }
    } else {
      setPasteUnsupported(true);
    }
  };

  return (
    <section className="rounded-xl border border-slate-200 dark:border-slate-700/80 bg-white dark:bg-navy-800 p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <label
          htmlFor="masri-text-input"
          className="text-sm font-semibold text-slate-800 dark:text-slate-100 flex items-center gap-2"
        >
          <Sparkles className="w-4 h-4 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
          <span>{prefs.locale === "ar" ? "النص المُدخل" : "Input Text"}</span>
        </label>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label={t.common.examples}
            value=""
            onChange={(e) => {
              const found = examples.find((x) => x.id === e.target.value);
              if (found) {
                onChange(found.text);
                setLocalError(null);
              }
            }}
            className="text-xs rounded-lg border border-slate-300 dark:border-slate-600 bg-slate-50 dark:bg-navy-900 text-slate-700 dark:text-slate-200 px-2.5 py-1.5"
          >
            <option value="">{t.common.examples}...</option>
            {examples.map((ex) => (
              <option key={ex.id} value={ex.id}>
                {prefs.locale === "ar" ? ex.labelAr : ex.labelEn}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => void handlePaste()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-700 disabled:opacity-50"
          >
            <ClipboardPaste className="w-3.5 h-3.5" aria-hidden="true" />
            <span>{t.common.paste}</span>
          </button>

          <button
            type="button"
            onClick={() => {
              onChange("");
              setLocalError(null);
            }}
            disabled={loading || !value}
            className="inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-700 disabled:opacity-50"
          >
            <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
            <span>{t.common.clear}</span>
          </button>
        </div>
      </div>

      <textarea
        id="masri-text-input"
        dir={textDir}
        rows={3}
        spellCheck={false}
        autoCorrect="off"
        autoCapitalize="off"
        value={value}
        onChange={(e) => {
          onChange(e.target.value);
          if (localError) setLocalError(null);
        }}
        onKeyDown={handleKeyDown}
        placeholder={
          placeholder ??
          (prefs.locale === "ar"
            ? "اكتب جملة بالعامية المصرية أو الفرانكو أو مختلط إنجليزي (مثال: ana 3andy meeting bokra)..."
            : "Enter Egyptian Arabic, Franco-Arabic (Arabizi), English, or code-switched text (e.g. ana 3andy meeting bokra)...")
        }
        aria-invalid={Boolean(localError || isOversized)}
        className={cn(
          "w-full rounded-lg border bg-slate-50 dark:bg-navy-900 p-3.5 text-base sm:text-lg leading-relaxed text-slate-900 dark:text-slate-100 placeholder:text-slate-500 dark:placeholder:text-slate-400 focus:outline-none focus-visible:ring-2 focus-visible:ring-emeraldBrand transition-colors",
          localError || isOversized
            ? "border-rose-500 dark:border-rose-400"
            : "border-slate-300 dark:border-slate-600"
        )}
      />

      {controlsSlot && <div className="mt-3 pt-3 border-t border-slate-200 dark:border-slate-700/70">{controlsSlot}</div>}

      <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <span
            className={cn(
              "font-mono font-medium",
              isOversized
                ? "text-rose-600 dark:text-rose-400"
                : cpCount > 1800
                  ? "text-amber-600 dark:text-amber-400"
                  : "text-slate-500 dark:text-slate-400"
            )}
          >
            {cpCount} / 2000 {t.common.charCount}
          </span>
          <span className="text-slate-400 dark:text-slate-500 hidden sm:inline">
            • {t.common.shortcutHint}
          </span>
        </div>

        <div className="flex items-center gap-2">
          {loading && onCancel && (
            <button
              type="button"
              onClick={onCancel}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-700"
            >
              <XCircle className="w-4 h-4" aria-hidden="true" />
              <span>{t.common.cancel}</span>
            </button>
          )}

          <button
            type="button"
            onClick={handleTriggerSubmit}
            disabled={loading}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold bg-emeraldBrand hover:bg-emeraldBrand-dark text-white shadow-sm disabled:opacity-60 transition-colors"
          >
            <Play className="w-4 h-4" aria-hidden="true" />
            <span>{loading ? t.common.running : submitLabel ?? t.common.analyze}</span>
          </button>
        </div>
      </div>

      {loading && (
        <div
          role="status"
          aria-live="polite"
          className="mt-3 rounded-lg border border-emeraldBrand/30 bg-emeraldBrand/5 dark:bg-emeraldBrand/10 px-3 py-2 text-xs text-slate-700 dark:text-slate-200"
        >
          <span className="font-medium">{t.common.running}</span> — {t.common.coldLoadHint}
        </div>
      )}

      {pasteUnsupported && (
        <div className="mt-2 text-xs text-amber-700 dark:text-amber-300">
          {prefs.locale === "ar"
            ? "تعذّر الوصول التلقائي للحافظة؛ يرجى استخدام Ctrl+V داخل مربع النص."
            : "Clipboard read permission unavailable; paste directly with Ctrl+V inside the text box."}
        </div>
      )}

      {cancelledNotice && (
        <div className="mt-3 rounded-lg border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/40 px-3 py-2 text-xs text-amber-800 dark:text-amber-200">
          {prefs.locale === "ar"
            ? "تم إلغاء الطلب في المتصفح (ملاحظة: إذا بدأ تنفيذ النموذج بالفعل في الخلفية فسيكتمل بأمان لتحرير موارد بطاقة الرسوميات)."
            : "Request cancelled in browser (note: any inference already active on the backend worker finishes safely before releasing GPU locks)."}
        </div>
      )}

      {(localError || error) && (
        <div
          role="alert"
          className="mt-3 rounded-lg border border-rose-300 dark:border-rose-700 bg-rose-50 dark:bg-rose-950/40 px-3 py-2.5 text-xs text-rose-800 dark:text-rose-200"
        >
          <div className="font-semibold">
            {error ? `${error.error.toUpperCase()} (HTTP ${error.status_code})` : prefs.locale === "ar" ? "تنبيه الإدخال" : "Input Validation"}
          </div>
          <div className="mt-0.5">{localError || error?.message}</div>
          {error?.request_id && (
            <div className="mt-1 font-mono text-[11px] opacity-75">request_id: {error.request_id}</div>
          )}
        </div>
      )}
    </section>
  );
}
