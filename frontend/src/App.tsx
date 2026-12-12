import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppProvider } from "./contexts/AppContext";
import { AppLayout } from "./layouts/AppLayout";
import { OverviewPage } from "./pages/OverviewPage";
import { WorkspacePage } from "./pages/WorkspacePage";
import { FrancoPage } from "./pages/FrancoPage";
import { TextProcessingPage } from "./pages/TextProcessingPage";
import { SentimentPage } from "./pages/SentimentPage";
import { IntentPage } from "./pages/IntentPage";
import { LaboratoryPage } from "./pages/LaboratoryPage";
import { SettingsPage } from "./pages/SettingsPage";

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/workspace" element={<WorkspacePage />} />
        <Route path="/franco" element={<FrancoPage />} />
        <Route path="/text-processing" element={<TextProcessingPage />} />
        <Route path="/sentiment" element={<SentimentPage />} />
        <Route path="/intent" element={<IntentPage />} />
        <Route path="/laboratory" element={<LaboratoryPage />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}

export default function App() {
  return (
    <AppProvider>
      <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <AppRoutes />
      </BrowserRouter>
    </AppProvider>
  );
}
