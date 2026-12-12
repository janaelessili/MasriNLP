import { useState } from "react";
import { Check, Copy } from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import { copyToClipboard } from "../utils/unicode";
import { cn } from "../utils/cn";

export function CopyButton({ text, className = "" }: { text: string; className?: string }) {
  const { t } = useAppContext();
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    const ok = await copyToClipboard(text);
    if (ok) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }
  };

  return (
    <button
      type="button"
      onClick={() => void handleCopy()}
      disabled={!text}
      className={cn(
        "inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-md border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-700 disabled:opacity-50",
        className
      )}
    >
      {copied ? (
        <Check className="w-3.5 h-3.5 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
      ) : (
        <Copy className="w-3.5 h-3.5" aria-hidden="true" />
      )}
      <span>{copied ? t.common.copied : t.common.copy}</span>
    </button>
  );
}
