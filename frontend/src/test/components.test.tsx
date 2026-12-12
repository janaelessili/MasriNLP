import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../App";
import { SentimentCard } from "../components/SentimentCard";
import { IntentCard } from "../components/IntentCard";
import { TokenHighlighter } from "../components/TokenHighlighter";
import { AppProvider } from "../contexts/AppContext";
import { getFriendlyModelName } from "../i18n/translations";
import { MemoryRouter } from "react-router-dom";
import { LaboratoryPage } from "../pages/LaboratoryPage";
import { FrancoPage } from "../pages/FrancoPage";
import { TextProcessingPage } from "../pages/TextProcessingPage";
import { SentimentPage } from "../pages/SentimentPage";
import { IntentPage } from "../pages/IntentPage";
import { TechnicalDetailsCard } from "../components/TechnicalDetailsCard";
import { TextComposer } from "../components/TextComposer";
import { apiClient, MasriApiError } from "../api/client";
import type { UnifiedAnalysisResponse } from "../types/masrinlp";

function buildBaseResponse(overrides: Partial<UnifiedAnalysisResponse> = {}): UnifiedAnalysisResponse {
  return {
    request_id: "req-shared-0001",
    schema_version: "1.0.0",
    pipeline_profile: "improved",
    original_text: "ana 3andy meeting bokra",
    detected_language: "mixed_franco_english",
    language_spans: [
      {
        text: "ana",
        start: 0,
        end: 3,
        category: "FRANCO",
        is_uncertain: false,
        possible_categories: [],
        evidence: ["franco_lexicon"],
      },
      {
        text: "meeting",
        start: 10,
        end: 17,
        category: "ENGLISH",
        is_uncertain: false,
        possible_categories: [],
        evidence: ["english_lexicon"],
      },
    ],
    raw_transliteration: "انا عندي ميتنج بكرة",
    code_switching_output: "أنا عندي meeting بكرة",
    normalized_text: "أنا عندي meeting بكرة",
    protected_tokens: [{ text: "meeting", start: 10, end: 17, category: "ENGLISH" }],
    sentiment: { status: "skipped", reason: "Task 'sentiment' not requested" },
    intent: { status: "skipped", reason: "Task 'intent' not requested" },
    scenario: "skipped",
    top_intents: [],
    prediction_status: { status: "skipped", reason: "Task 'intent' not requested" },
    task_statuses: { language_detection: "completed" },
    warnings: [],
    models_used: { transliteration: "byt5_short_expanded_v1", sentiment: null, intent: null },
    devices_used: { transliteration: "cuda", sentiment: null, intent: null },
    fallback_events: [],
    timing_breakdown_ms: { language_detection: 0.4, transliteration: 91.2 },
    total_processing_time_ms: 91.6,
    is_simulation: false,
    ...overrides,
  };
}

function mockOfflineFetch() {
  return vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
}

describe("MasriNLP UI Components & App Shell", () => {
  beforeEach(() => {
    localStorage.clear();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("displays honest offline notice when backend unavailable and toggles AR/RTL + Dark theme", async () => {
    mockOfflineFetch();
    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/FastAPI Backend Is Offline/i)).toBeInTheDocument();
    });

    const langBtn = screen.getByRole("button", { name: "العربية" });
    await user.click(langBtn);
    expect(document.documentElement.dir).toBe("rtl");
    expect(document.documentElement.lang).toBe("ar");
    expect(screen.getByText(/خادم FastAPI المحلي غير متصل/)).toBeInTheDocument();

    const themeBtn = screen.getByRole("button", { name: /تبديل المظهر الفاتح أو الداكن/ });
    await user.click(themeBtn);
    expect(document.documentElement.classList.contains("dark")).toBe(true);
  });

  it("validates empty text and propagates Settings device preference into Workspace API requests", async () => {
    mockOfflineFetch();
    const user = userEvent.setup();
    const analyzeSpy = vi.spyOn(apiClient, "analyze").mockResolvedValue({
      request_id: "req-test-1234",
      schema_version: "1.0.0",
      pipeline_profile: "improved",
      original_text: "ana 3andy meeting",
      detected_language: "mixed_franco_english",
      language_spans: [
        {
          text: "meeting",
          start: 10,
          end: 17,
          category: "ENGLISH",
          is_uncertain: false,
          possible_categories: [],
          evidence: ["english_lexicon_match"],
        },
      ],
      raw_transliteration: "انا عندي ميتنج",
      code_switching_output: "أنا عندي meeting",
      normalized_text: "أنا عندي meeting",
      protected_tokens: [{ text: "meeting", start: 10, end: 17, category: "ENGLISH" }],
      sentiment: { status: "skipped", reason: "Task 'sentiment' not requested" },
      intent: { status: "skipped", reason: "Task 'intent' not requested" },
      scenario: "skipped",
      top_intents: [],
      prediction_status: { status: "skipped", reason: "Task 'intent' not requested" },
      task_statuses: { language_detection: "completed" },
      warnings: [],
      models_used: { transliteration: "byt5_short_expanded_v1", sentiment: null, intent: null },
      devices_used: { transliteration: "cpu", sentiment: null, intent: null },
      fallback_events: [],
      timing_breakdown_ms: { language_detection: 0.2 },
      total_processing_time_ms: 12.4,
      is_simulation: false,
    });

    window.history.pushState({}, "", "/settings");
    render(<App />);

    const deviceSelect = await screen.findByLabelText(/^Device$/i);
    await user.selectOptions(deviceSelect, "cpu");
    expect(JSON.parse(localStorage.getItem("masrinlp_ui_prefs_v1") || "{}").preferredDevice).toBe("cpu");

    const workspaceLink = screen.getByRole("link", { name: /NLP Workspace/i });
    await user.click(workspaceLink);

    const analyzeBtn = screen.getByRole("button", { name: /Analyze Text/i });
    await user.click(analyzeBtn);
    expect(screen.getByText(/Please enter text/i)).toBeInTheDocument();

    const textarea = screen.getByLabelText(/Input Text/i);
    await user.type(textarea, "ana 3andy meeting");
    await user.click(analyzeBtn);

    await waitFor(() => {
      expect(analyzeSpy).toHaveBeenCalledWith(
        expect.objectContaining({ text: "ana 3andy meeting", device: "cpu" }),
        expect.any(AbortSignal)
      );
      expect(screen.getAllByText(/أنا عندي meeting/).length).toBeGreaterThanOrEqual(1);
    });
  });

  it("renders SVM decision scores without fake probabilities and decoupled intent scope without execution claim", () => {
    render(
      <AppProvider>
        <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <SentimentCard
            sentiment={{
              status: "completed",
              original_text: "حلو بس بطيء",
              processed_text: "حلو بس بطيء",
              sentiment: "MIXED",
              model_name: "svm_linear_C1",
              class_scores: {
                POSITIVE: 0.21,
                NEGATIVE: -0.35,
                MIXED: 1.18,
                OBJECTIVE: -0.44,
              },
              score_type: "decision_function",
              warnings: [],
              processing_time_ms: 1.4,
              is_simulation: false,
            }}
          />
          <IntentCard
            scenario="weather"
            intent={{
              status: "completed",
              intent: "weather_query",
              intent_arabic: "استعلام عن حالة الطقس",
              intent_english: "Weather Forecast Query",
              scenario: "weather",
              processed_text: "الجو وحش بس مش بسأل",
              class_scores: { weather_query: 0.62 },
              score_type: "softmax_probability",
              model_name: "arabert_intent_sqrt_inverse_freq",
              is_simulation: false,
            }}
            topIntents={[
              {
                rank: 1,
                intent: "weather_query",
                intent_id: 13,
                intent_english: "Weather Forecast Query",
                intent_arabic: "استعلام عن حالة الطقس",
                scenario: "weather",
                score: 0.62,
              },
            ]}
            predictionStatus={{
              status: "completed",
              model_prediction_status: "confident",
              scope_status: "non_actionable_candidate",
              is_actionable_candidate: false,
              scope_evidence: ["contrastive_non_action"],
              scope_warnings: ["Non-actionable commentary detected."],
            }}
          />
        </MemoryRouter>
      </AppProvider>
    );

    expect(screen.getByText(/Linear SVM outputs decision margins rather than probability estimates/i)).toBeInTheDocument();
    expect(screen.getByText(/1\.1800/)).toBeInTheDocument();
    expect(screen.getAllByText(/Non-Actionable Statement/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/MasriNLP never executes alarms/i)).toBeInTheDocument();
  });

  it("renders Model Laboratory academic validation datasets cleanly", async () => {
    const user = userEvent.setup();
    render(
      <AppProvider>
        <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <LaboratoryPage />
        </MemoryRouter>
      </AppProvider>
    );
    expect(screen.getByText(/Phase 09 Final Independent Test Evaluation/i)).toBeInTheDocument();
    expect(screen.getByText(/Independent Test — Franco-to-Arabic Transliteration/i)).toBeInTheDocument();
    expect(screen.getByText(/Independent Test — ASTD 4-Class Sentiment & Reliability/i)).toBeInTheDocument();
    expect(screen.getByText(/Independent Test — MASSIVE ar-SA Intent Classification/i)).toBeInTheDocument();
    expect(screen.getByText(/Franco Transliteration Model Progression/i)).toBeInTheDocument();
    expect(screen.getByText(/ASTD 4-Class Sentiment Classification Comparison/i)).toBeInTheDocument();
    expect(screen.getByText(/MASSIVE ar-SA 60-Class Intent Model Comparison/i)).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: /Independent Test \(Phase 09\)/i }));
    expect(screen.getByText(/Phase 09 Final Independent Test Evaluation/i)).toBeInTheDocument();
    expect(screen.queryByText(/Franco Transliteration Model Progression/i)).not.toBeInTheDocument();
  });

  it("handles FrancoPage unidirectional transliteration and TechnicalDetailsCard JSON export", async () => {
    mockOfflineFetch();
    const user = userEvent.setup();
    const translitSpy = vi.spyOn(apiClient, "transliterate").mockResolvedValue(
      buildBaseResponse({
        task_statuses: { language_detection: "completed", transliteration: "completed", normalization: "completed" },
      })
    );
    const createUrlSpy = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mock-json");
    const revokeUrlSpy = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const anchorClickSpy = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    render(
      <AppProvider>
        <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <FrancoPage />
        </MemoryRouter>
      </AppProvider>
    );

    await user.click(screen.getByRole("button", { name: /Convert to Egyptian Arabic/i }));
    await waitFor(() => {
      expect(translitSpy).toHaveBeenCalledTimes(1);
      expect(screen.getByText(/أنا عندي meeting بكرة/)).toBeInTheDocument();
      expect(screen.getByText(/Raw Unprotected ByT5 Prediction/i)).toBeInTheDocument();
    });

    const expandBtn = screen.getByRole("button", { name: /Technical Execution Telemetry/i });
    await user.click(expandBtn);
    expect(screen.getByText(/Raw JSON Response/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Download JSON/i }));
    expect(createUrlSpy).toHaveBeenCalledTimes(1);
    expect(anchorClickSpy).toHaveBeenCalledTimes(1);
    expect(revokeUrlSpy).toHaveBeenCalledWith("blob:mock-json");
  });

  it("supports TextProcessingPage language detection and normalization diff highlights", async () => {
    mockOfflineFetch();
    const user = userEvent.setup();
    vi.spyOn(apiClient, "detectLanguage").mockResolvedValue(
      buildBaseResponse({
        raw_transliteration: "",
        code_switching_output: "ana 3andy meeting",
        normalized_text: "ana 3andy meeting",
        models_used: { transliteration: null, sentiment: null, intent: null },
      })
    );
    vi.spyOn(apiClient, "normalize").mockResolvedValue(
      buildBaseResponse({
        original_text: "انا عايزه القلم",
        detected_language: "arabic",
        language_spans: [],
        code_switching_output: "انا عايزه القلم",
        normalized_text: "أنا عايزة القلم",
        protected_tokens: [],
        task_statuses: { language_detection: "completed", normalization: "completed" },
        models_used: { transliteration: null, sentiment: null, intent: null },
      })
    );

    render(
      <AppProvider>
        <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <TextProcessingPage />
        </MemoryRouter>
      </AppProvider>
    );

    await user.click(screen.getByRole("button", { name: /Detect Language & Spans/i }));
    await waitFor(() => {
      expect(screen.getByText(/Token & Script Classification/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /2\. Conservative Display Normalization/i }));
    await user.click(screen.getByRole("button", { name: /Normalize Display Text/i }));
    await waitFor(() => {
      expect(screen.getByText(/Conservative Normalization Output/i)).toBeInTheDocument();
      const marks = document.querySelectorAll("mark");
      expect(marks.length).toBeGreaterThanOrEqual(1);
    });
  });

  it("compares AraBERT and Classical sentiment models and surfaces disagreement honestly", async () => {
    mockOfflineFetch();
    const user = userEvent.setup();
    const sentSpy = vi.spyOn(apiClient, "sentiment")
      .mockResolvedValueOnce(
        buildBaseResponse({
          sentiment: {
            status: "completed",
            original_text: "الموبايل حلو بس البطارية ضعيفة",
            processed_text: "الموبايل حلو بس البطارية ضعيفة",
            sentiment: "MIXED",
            model_name: "arabert_twitter_weighted_ce",
            class_scores: { POSITIVE: 0.12, NEGATIVE: 0.21, MIXED: 0.63, OBJECTIVE: 0.04 },
            score_type: "softmax_probability",
            warnings: [],
            processing_time_ms: 8.1,
            is_simulation: false,
          },
        })
      )
      .mockResolvedValueOnce(
        buildBaseResponse({
          sentiment: {
            status: "completed",
            original_text: "الموبايل حلو بس البطارية ضعيفة",
            processed_text: "الموبايل حلو بس البطارية ضعيفة",
            sentiment: "NEGATIVE",
            model_name: "lr_char_C1.0_cwbalanced",
            class_scores: { POSITIVE: 0.18, NEGATIVE: 0.54, MIXED: 0.22, OBJECTIVE: 0.06 },
            score_type: "predict_proba",
            warnings: [],
            processing_time_ms: 1.5,
            is_simulation: false,
          },
        })
      );

    render(
      <AppProvider>
        <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <SentimentPage />
        </MemoryRouter>
      </AppProvider>
    );

    await user.click(screen.getByRole("button", { name: /Compare AraBERT vs\. Classical/i }));
    await user.click(screen.getByRole("button", { name: /Compare Both Classifiers/i }));

    await waitFor(() => {
      expect(sentSpy).toHaveBeenCalledTimes(2);
      expect(screen.getByText(/AraBERT and Logistic Regression disagree on this input/i)).toBeInTheDocument();
      expect(screen.getByText(/arabert_twitter_weighted_ce/)).toBeInTheDocument();
      expect(screen.getByText(/lr_char_C1\.0_cwbalanced/)).toBeInTheDocument();
    });
  });

  it("expands IntentPage MASSIVE taxonomy catalog and filters by search and scenario", async () => {
    mockOfflineFetch();
    const user = userEvent.setup();
    vi.spyOn(apiClient, "getIntents").mockResolvedValue({
      total_intents: 60,
      total_scenarios: 18,
      prediction_statuses: ["confident", "low_confidence", "ambiguous"],
      actionability_statuses: ["in_scope_candidate", "non_actionable_candidate"],
      scenarios: [
        { scenario_id: 1, scenario: "alarm", english_label: "Alarm", arabic_label: "المنبه" },
        { scenario_id: 13, scenario: "weather", english_label: "Weather", arabic_label: "الطقس" },
      ],
      intents: [
        {
          intent_id: 1,
          scenario_id: 1,
          intent: "alarm_set",
          intent_english: "Set Alarm",
          intent_arabic: "ضبط المنبه",
          scenario: "alarm",
        },
        {
          intent_id: 13,
          scenario_id: 13,
          intent: "weather_query",
          intent_english: "Weather Forecast Query",
          intent_arabic: "استعلام عن حالة الطقس",
          scenario: "weather",
        },
      ],
    });

    render(
      <AppProvider>
        <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <IntentPage />
        </MemoryRouter>
      </AppProvider>
    );

    const toggleBtn = await screen.findByRole("button", { name: /Supported MASSIVE Taxonomy Catalog/i });
    await user.click(toggleBtn);
    expect(screen.getByText("alarm_set")).toBeInTheDocument();
    expect(screen.getByText("weather_query")).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText(/Filter by domain/i), "weather");
    expect(screen.queryByText("alarm_set")).not.toBeInTheDocument();
    expect(screen.getByText("weather_query")).toBeInTheDocument();
  });

  it("renders HTTP 503 overload error and oversized input warning honestly without silent fallback", async () => {
    const user = userEvent.setup();
    render(
      <AppProvider>
        <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <TextComposer
            value={"a".repeat(2005)}
            onChange={() => {}}
            onSubmit={() => {}}
            loading={false}
            error={new MasriApiError({
              error: "server_overloaded",
              message: "Engine busy; retry shortly.",
              status_code: 503,
              request_id: "req-busy-503",
            }).payload}
          />
          <TechnicalDetailsCard data={buildBaseResponse()} />
        </MemoryRouter>
      </AppProvider>
    );

    expect(screen.getByText(/SERVER_OVERLOADED \(HTTP 503\)/i)).toBeInTheDocument();
    expect(screen.getByText(/req-busy-503/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Analyze Text/i }));
    expect(screen.getByText(/exceeds the maximum limit of 2,000 characters/i)).toBeInTheDocument();
  });

  it("toggles mobile navigation drawer cleanly", async () => {
    mockOfflineFetch();
    const user = userEvent.setup();
    window.history.pushState({}, "", "/");
    render(<App />);

    const openBtn = screen.getByRole("button", { name: /Open navigation menu/i });
    await user.click(openBtn);
    expect(screen.getByRole("button", { name: /Close navigation menu/i })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Close navigation menu/i }));
    expect(screen.queryByRole("button", { name: /Close navigation menu/i })).not.toBeInTheDocument();
  });

  it("elevates Out-of-Scope system decision above raw Send Email candidate and hides duplicate sentiment labels", async () => {
    const user = userEvent.setup();
    render(
      <AppProvider>
        <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <SentimentCard
            sentiment={{
              status: "completed",
              original_text: "الموبايل حلو بس البطارية ضعيفة",
              processed_text: "الموبايل حلو بس البطارية ضعيفة",
              sentiment: "OBJECTIVE",
              model_name: "exp_b_weighted_ce",
              class_scores: {
                POSITIVE: 0.2157,
                NEGATIVE: 0.2635,
                MIXED: 0.2499,
                OBJECTIVE: 0.271,
              },
              score_type: "softmax_probability",
              warnings: [],
              processing_time_ms: 6.2,
              is_simulation: false,
              prediction_status: "uncertain",
              top1_score: 0.271,
              score_margin: 0.0075,
              score_entropy: 0.996,
            }}
          />
          <IntentCard
            scenario="email"
            intent={{
              status: "completed",
              intent: "email_sendemail",
              intent_arabic: "إرسال بريد إلكتروني",
              intent_english: "Send Email",
              scenario: "email",
              processed_text: "عايز أحول 2000 جنيه من حسابي البنكي",
              class_scores: { email_sendemail: 0.1956 },
              score_type: "softmax_probability",
              model_name: "arabert_intent_sqrt_inverse_freq",
              is_simulation: false,
            }}
            topIntents={[
              {
                rank: 1,
                intent: "email_sendemail",
                intent_id: 34,
                intent_english: "Send Email",
                intent_arabic: "إرسال بريد إلكتروني",
                scenario: "email",
                score: 0.1956,
              },
            ]}
            predictionStatus={{
              status: "completed",
              model_prediction_status: "low_confidence",
              scope_status: "possible_out_of_scope",
              is_actionable_candidate: false,
              scope_evidence: ["ood_banking_or_tax"],
              scope_warnings: ["Detected banking keywords outside MASSIVE intents."],
            }}
          />
        </MemoryRouter>
      </AppProvider>
    );

    expect(screen.queryByText("Objective (OBJECTIVE)")).not.toBeInTheDocument();
    expect(screen.getByText("Uncertain Polarity")).toBeInTheDocument();
    expect(screen.getAllByText(/Possible Out-of-Scope/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Banking or financial transaction terms detected/i)).toBeInTheDocument();
    expect(screen.queryByText(/Top-3 Predicted Intent/i)).not.toBeInTheDocument();

    const inspectBtn = screen.getByRole("button", { name: /Inspect Raw Closed-Set Classifier Output/i });
    await user.click(inspectBtn);
    expect(screen.getByText(/19\.56%/)).toBeInTheDocument();
  });

  it("distinguishes contextually transliterated Franco tokens from preserved ambiguous tokens and disables spellcheck", () => {
    render(
      <AppProvider>
        <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
          <TextComposer value="ana far7ana awy bel natiga may" onChange={() => {}} onSubmit={() => {}} loading={false} error={null} />
          <TokenHighlighter
            originalText="ana far7ana awy bel natiga may"
            detectedLanguage="franco"
            protectedTokens={[]}
            spans={[
              { text: "natiga", start: 20, end: 26, category: "FRANCO", is_uncertain: true, possible_categories: ["FRANCO", "UNKNOWN"], evidence: ["contextual_franco_neighborhood"] },
              { text: "may", start: 27, end: 30, category: "AMBIGUOUS", is_uncertain: true, possible_categories: ["ENGLISH", "FRANCO"], evidence: ["ambiguous_lexicon_match"] },
            ]}
          />
        </MemoryRouter>
      </AppProvider>
    );

    const textarea = screen.getByLabelText(/Input Text/i);
    expect(textarea).toHaveAttribute("spellcheck", "false");
    expect(screen.getByText(/Contextually inferred Franco tokens/i)).toBeInTheDocument();
    expect(screen.getByText(/Ambiguous tokens preserved unchanged:/i)).toBeInTheDocument();
    expect(screen.queryByText(/Uncertain tokens retained/i)).not.toBeInTheDocument();
  });

  it("maps internal backend registry keys cleanly to friendly English and Arabic model names", () => {
    expect(getFriendlyModelName("byt5_transliteration", "en")).toBe("ByT5 — Franco Transliteration");
    expect(getFriendlyModelName("sentiment_transformer", "en")).toBe("AraBERT — Sentiment Analysis");
    expect(getFriendlyModelName("intent_transformer", "en")).toBe("AraBERT — Intent Recognition");
    expect(getFriendlyModelName("intent_transformer", "ar")).toBe("AraBERT — تصنيف النوايا");
    expect(getFriendlyModelName("sentiment_classical", "en")).toBe("Classical Sentiment Classifier");
    expect(getFriendlyModelName("intent_classical", "en")).toBe("Classical Intent Classifier");
  });
});
