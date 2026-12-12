import { cn } from "../utils/cn";

export function BrandLogo({
  collapsed = false,
  className = "",
}: {
  collapsed?: boolean;
  className?: string;
}) {
  return (
    <div className={cn("flex items-center gap-2.5 select-none", className)}>
      <svg
        width="34"
        height="34"
        viewBox="0 0 64 64"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
        className="shrink-0 rounded-lg border border-emeraldBrand/30 shadow-sm"
      >
        <rect width="64" height="64" rx="14" fill="#101923" />
        <path
          d="M16 42L24 22L32 35L40 22L48 42"
          stroke="#34D399"
          strokeWidth="4.2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <circle cx="32" cy="15" r="3.5" fill="#16835F" />
        <path d="M21 49H43" stroke="#16835F" strokeWidth="3" strokeLinecap="round" />
      </svg>
      {!collapsed && (
        <div className="min-w-0 leading-tight">
          <div className="font-bold tracking-tight text-slate-900 dark:text-white text-base">
            Masri<span className="text-emeraldBrand dark:text-emeraldBrand-light">NLP</span>
          </div>
          <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400 truncate">
            Egyptian Arabic AI
          </div>
        </div>
      )}
    </div>
  );
}
