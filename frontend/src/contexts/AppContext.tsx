import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { apiClient } from "../api/client";
import { TRANSLATIONS, type Locale } from "../i18n/translations";
import type {
  AllowedBackend,
  AllowedDevice,
  AllowedProfile,
  CapabilitiesResponse,
  HealthResponse,
  ModelsInventoryResponse,
  ReadyResponse,
} from "../types/masrinlp";

export type ThemePreference = "light" | "dark" | "system";

export interface UiPreferences {
  locale: Locale;
  theme: ThemePreference;
  preferredDevice: AllowedDevice;
  preferredSentimentBackend: AllowedBackend;
  preferredIntentBackend: AllowedBackend;
  preferredPipelineProfile: AllowedProfile;
}

const PREFS_KEY = "masrinlp_ui_prefs_v1";

const DEFAULT_PREFS: UiPreferences = {
  locale: "en",
  theme: "system",
  preferredDevice: "auto",
  preferredSentimentBackend: "auto",
  preferredIntentBackend: "auto",
  preferredPipelineProfile: "improved",
};

function loadPreferences(): UiPreferences {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return DEFAULT_PREFS;
    const parsed = JSON.parse(raw) as Partial<UiPreferences>;
    return {
      locale: parsed.locale === "ar" ? "ar" : "en",
      theme: parsed.theme === "dark" || parsed.theme === "light" || parsed.theme === "system" ? parsed.theme : "system",
      preferredDevice:
        parsed.preferredDevice === "cpu" || parsed.preferredDevice === "cuda" || parsed.preferredDevice === "auto"
          ? parsed.preferredDevice
          : "auto",
      preferredSentimentBackend:
        parsed.preferredSentimentBackend === "transformer" ||
        parsed.preferredSentimentBackend === "classical" ||
        parsed.preferredSentimentBackend === "auto"
          ? parsed.preferredSentimentBackend
          : "auto",
      preferredIntentBackend:
        parsed.preferredIntentBackend === "transformer" ||
        parsed.preferredIntentBackend === "classical" ||
        parsed.preferredIntentBackend === "auto"
          ? parsed.preferredIntentBackend
          : "auto",
      preferredPipelineProfile: parsed.preferredPipelineProfile === "legacy" ? "legacy" : "improved",
    };
  } catch {
    return DEFAULT_PREFS;
  }
}

export type ConnectionState = "checking" | "online" | "degraded" | "offline";

interface AppContextValue {
  prefs: UiPreferences;
  updatePrefs: (patch: Partial<UiPreferences>) => void;
  resetPrefs: () => void;
  t: (typeof TRANSLATIONS)["en"] | (typeof TRANSLATIONS)["ar"];
  resolvedTheme: "light" | "dark";
  connection: ConnectionState;
  health: HealthResponse | null;
  readiness: ReadyResponse | null;
  models: ModelsInventoryResponse | null;
  capabilities: CapabilitiesResponse | null;
  refreshSystemStatus: () => Promise<void>;
}

const AppContext = createContext<AppContextValue | null>(null);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [prefs, setPrefs] = useState<UiPreferences>(loadPreferences);
  const [systemDark, setSystemDark] = useState<boolean>(() => {
    if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
      return window.matchMedia("(prefers-color-scheme: dark)").matches;
    }
    return false;
  });

  const [connection, setConnection] = useState<ConnectionState>("checking");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [readiness, setReadiness] = useState<ReadyResponse | null>(null);
  const [models, setModels] = useState<ModelsInventoryResponse | null>(null);
  const [capabilities, setCapabilities] = useState<CapabilitiesResponse | null>(null);

  const resolvedTheme: "light" | "dark" =
    prefs.theme === "system" ? (systemDark ? "dark" : "light") : prefs.theme;

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const listener = (e: MediaQueryListEvent) => setSystemDark(e.matches);
    mq.addEventListener("change", listener);
    return () => mq.removeEventListener("change", listener);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    root.lang = prefs.locale;
    root.dir = prefs.locale === "ar" ? "rtl" : "ltr";
    if (resolvedTheme === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
  }, [prefs.locale, resolvedTheme]);

  const updatePrefs = useCallback((patch: Partial<UiPreferences>) => {
    setPrefs((prev) => {
      const next = { ...prev, ...patch };
      try {
        localStorage.setItem(PREFS_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage quota exceptions gracefully
      }
      return next;
    });
  }, []);

  const resetPrefs = useCallback(() => {
    setPrefs(DEFAULT_PREFS);
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify(DEFAULT_PREFS));
    } catch {
      // Ignore
    }
  }, []);

  const refreshSystemStatus = useCallback(async () => {
    try {
      const [h, r, m, c] = await Promise.all([
        apiClient.getHealth(),
        apiClient.getReadiness(),
        apiClient.getModels(),
        apiClient.getCapabilities(),
      ]);
      setHealth(h);
      setReadiness(r);
      setModels(m);
      setCapabilities(c);
      setConnection(r.ready ? "online" : "degraded");
    } catch {
      setConnection("offline");
      setHealth(null);
      setReadiness(null);
      setModels(null);
    }
  }, []);

  useEffect(() => {
    void refreshSystemStatus();
    const timer = window.setInterval(() => {
      void refreshSystemStatus();
    }, 15000);
    return () => window.clearInterval(timer);
  }, [refreshSystemStatus]);

  return (
    <AppContext.Provider
      value={{
        prefs,
        updatePrefs,
        resetPrefs,
        t: TRANSLATIONS[prefs.locale],
        resolvedTheme,
        connection,
        health,
        readiness,
        models,
        capabilities,
        refreshSystemStatus,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useAppContext(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useAppContext must be used inside AppProvider");
  return ctx;
}
