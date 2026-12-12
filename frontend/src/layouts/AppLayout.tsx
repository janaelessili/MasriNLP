import { useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Compass,
  Cpu,
  FlaskConical,
  HeartPulse,
  Languages,
  LayoutDashboard,
  Menu,
  Moon,
  RefreshCw,
  Settings,
  SmilePlus,
  Sparkles,
  Sun,
  Type,
  X,
} from "lucide-react";
import { useAppContext } from "../contexts/AppContext";
import { BrandLogo } from "../components/BrandLogo";
import { cn } from "../utils/cn";

export function AppLayout() {
  const {
    prefs,
    updatePrefs,
    t,
    resolvedTheme,
    connection,
    readiness,
    refreshSystemStatus,
  } = useAppContext();

  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const isRtl = prefs.locale === "ar";

  const navItems = [
    { to: "/", label: t.nav.overview, icon: LayoutDashboard },
    { to: "/workspace", label: t.nav.workspace, icon: Sparkles },
    { to: "/franco", label: t.nav.franco, icon: Languages },
    { to: "/text-processing", label: t.nav.textProcessing, icon: Type },
    { to: "/sentiment", label: t.nav.sentiment, icon: SmilePlus },
    { to: "/intent", label: t.nav.intent, icon: Compass },
    { to: "/laboratory", label: t.nav.laboratory, icon: FlaskConical },
    { to: "/settings", label: t.nav.settings, icon: Settings },
  ];

  const pageMeta: Record<string, { title: string; subtitle: string }> = {
    "/": { title: t.pages.overviewTitle, subtitle: t.pages.overviewSubtitle },
    "/workspace": { title: t.pages.workspaceTitle, subtitle: t.pages.workspaceSubtitle },
    "/franco": { title: t.pages.francoTitle, subtitle: t.pages.francoSubtitle },
    "/text-processing": { title: t.pages.textProcTitle, subtitle: t.pages.textProcSubtitle },
    "/sentiment": { title: t.pages.sentimentTitle, subtitle: t.pages.sentimentSubtitle },
    "/intent": { title: t.pages.intentTitle, subtitle: t.pages.intentSubtitle },
    "/laboratory": { title: t.pages.labTitle, subtitle: t.pages.labSubtitle },
    "/settings": { title: t.pages.settingsTitle, subtitle: t.pages.settingsSubtitle },
  };
  const currentMeta = pageMeta[location.pathname] ?? pageMeta["/"];

  const activeDeviceBadge = readiness?.cuda_available
    ? prefs.preferredDevice === "cpu"
      ? t.header.deviceCpuPref
      : t.header.deviceCuda
    : connection === "online"
      ? t.header.deviceCpu
      : "—";

  const connectionDot =
    connection === "online"
      ? "bg-emerald-500"
      : connection === "degraded"
        ? "bg-amber-500"
        : connection === "checking"
          ? "bg-slate-400"
          : "bg-rose-500";

  const connectionLabel =
    connection === "online"
      ? t.header.connected
      : connection === "degraded"
        ? t.header.degraded
        : connection === "checking"
          ? t.header.checking
          : t.header.offline;

  const sidebarContent = (isMobile: boolean) => (
    <div className="flex flex-col h-full bg-white dark:bg-navy-800 border-e border-slate-200 dark:border-slate-700/80">
      <div className="h-16 px-4 flex items-center justify-between border-b border-slate-200 dark:border-slate-700/80">
        <BrandLogo collapsed={!isMobile && collapsed} />
        {isMobile ? (
          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            aria-label={t.header.closeMenu}
            className="p-1.5 rounded-lg text-slate-500 hover:bg-slate-100 dark:hover:bg-navy-700"
          >
            <X className="w-5 h-5" />
          </button>
        ) : (
          <button
            type="button"
            onClick={() => setCollapsed((v) => !v)}
            aria-label="Toggle sidebar width"
            className="hidden lg:inline-flex p-1.5 rounded-lg text-slate-500 hover:bg-slate-100 dark:hover:bg-navy-700"
          >
            {collapsed ? (
              isRtl ? <ChevronLeft className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />
            ) : isRtl ? (
              <ChevronRight className="w-4 h-4" />
            ) : (
              <ChevronLeft className="w-4 h-4" />
            )}
          </button>
        )}
      </div>

      <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1" aria-label="Primary Navigation">
        {navItems.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              onClick={() => setMobileOpen(false)}
              className={({ isActive }) =>
                cn(
                  "flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors",
                  isActive
                    ? "bg-emeraldBrand/10 text-emeraldBrand dark:bg-emeraldBrand-light/15 dark:text-emeraldBrand-light"
                    : "text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-navy-700/70"
                )
              }
            >
              <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
              {(!collapsed || isMobile) && <span className="truncate">{item.label}</span>}
            </NavLink>
          );
        })}
      </nav>

      {(!collapsed || isMobile) && (
        <div className="p-3 border-t border-slate-200 dark:border-slate-700/80 text-[11px] text-slate-500 dark:text-slate-400">
          <div className="font-semibold text-slate-700 dark:text-slate-200">{t.brandName}</div>
          <div className="mt-0.5 leading-snug">{t.tagline}</div>
        </div>
      )}
    </div>
  );

  return (
    <div className="min-h-screen flex bg-lightSurface-bg dark:bg-navy-900 text-slate-900 dark:text-slate-100">
      {/* Desktop Sidebar */}
      <aside
        className={cn(
          "hidden lg:block shrink-0 transition-all duration-150 sticky top-0 h-screen",
          collapsed ? "w-[74px]" : "w-64"
        )}
      >
        {sidebarContent(false)}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-950/50"
            onClick={() => setMobileOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-72 max-w-[85vw] h-full">{sidebarContent(true)}</aside>
        </div>
      )}

      {/* Main Column */}
      <div className="flex-1 min-w-0 flex flex-col [overflow-x:clip]">
        <header className="sticky top-0 z-30 h-16 bg-white/95 dark:bg-navy-800/95 backdrop-blur border-b border-slate-200 dark:border-slate-700/80 px-4 sm:px-6 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              aria-label={t.header.openMenu}
              className="lg:hidden p-2 rounded-lg border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-200"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="min-w-0">
              <h1 className="text-base sm:text-lg font-bold text-slate-900 dark:text-white truncate">
                {currentMeta.title}
              </h1>
              <p className="hidden md:block text-xs text-slate-500 dark:text-slate-400 truncate">
                {currentMeta.subtitle}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <div
              className="hidden sm:inline-flex items-center gap-2 px-2.5 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 text-xs font-medium"
              title={connectionLabel}
            >
              <span className={cn("w-2 h-2 rounded-full", connectionDot)} aria-hidden="true" />
              <span>{connectionLabel}</span>
            </div>

            <div className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-navy-900 text-xs font-mono text-slate-700 dark:text-slate-200">
              <Cpu className="w-3.5 h-3.5 text-emeraldBrand dark:text-emeraldBrand-light" aria-hidden="true" />
              <span>{activeDeviceBadge}</span>
            </div>

            <button
              type="button"
              onClick={() => updatePrefs({ locale: prefs.locale === "en" ? "ar" : "en" })}
              className="px-2.5 py-1.5 rounded-lg border border-slate-300 dark:border-slate-600 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-700"
            >
              {t.header.toggleLang}
            </button>

            <button
              type="button"
              onClick={() => updatePrefs({ theme: resolvedTheme === "dark" ? "light" : "dark" })}
              aria-label={t.header.toggleTheme}
              className="p-2 rounded-lg border border-slate-300 dark:border-slate-600 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-navy-700"
            >
              {resolvedTheme === "dark" ? (
                <Sun className="w-4 h-4" aria-hidden="true" />
              ) : (
                <Moon className="w-4 h-4" aria-hidden="true" />
              )}
            </button>
          </div>
        </header>

        <main className="flex-1 px-4 sm:px-6 lg:px-8 py-6 max-w-7xl w-full mx-auto space-y-6">
          {connection === "offline" && (
            <div
              role="alert"
              className="rounded-xl border border-rose-300 dark:border-rose-700 bg-rose-50 dark:bg-rose-950/40 p-4 flex flex-wrap items-center justify-between gap-3"
            >
              <div className="flex items-start gap-3">
                <Activity className="w-5 h-5 text-rose-600 dark:text-rose-400 shrink-0 mt-0.5" aria-hidden="true" />
                <div className="text-xs sm:text-sm text-rose-900 dark:text-rose-200">
                  <div className="font-bold">{t.common.offlineTitle}</div>
                  <div className="mt-0.5">{t.common.offlineHelp}</div>
                </div>
              </div>
              <button
                type="button"
                onClick={() => void refreshSystemStatus()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-rose-600 hover:bg-rose-700 text-white"
              >
                <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                <span>{t.common.retryHealth}</span>
              </button>
            </div>
          )}

          {connection === "degraded" && readiness && (
            <div
              role="status"
              className="rounded-xl border border-amber-300 dark:border-amber-700 bg-amber-50 dark:bg-amber-950/30 p-3 flex items-center gap-2 text-xs text-amber-900 dark:text-amber-200"
            >
              <HeartPulse className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>
                {readiness.warnings.join(" | ") || t.header.degraded}
              </span>
            </div>
          )}

          <Outlet />
        </main>
      </div>
    </div>
  );
}
