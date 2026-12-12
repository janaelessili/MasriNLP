export type AllowedDevice = "auto" | "cpu" | "cuda";
export type AllowedBackend = "auto" | "transformer" | "classical";
export type AllowedProfile = "improved" | "legacy";
export type AllowedTask =
  | "language_detection"
  | "transliteration"
  | "normalization"
  | "sentiment"
  | "intent"
  | "full";

export type ComponentLifecycleState =
  | "unloaded_lazy"
  | "loaded"
  | "missing"
  | "failed";

export type SentimentLabel = "POSITIVE" | "NEGATIVE" | "MIXED" | "OBJECTIVE";

export type PredictionStatus =
  | "confident"
  | "low_confidence"
  | "ambiguous"
  | "unsupported_language";

export type ActionabilityScopeStatus =
  | "in_scope_candidate"
  | "uncertain"
  | "ambiguous"
  | "possible_out_of_scope"
  | "possible_multi_intent"
  | "non_actionable_candidate";

export type ScoreType =
  | "softmax_probability"
  | "predict_proba"
  | "decision_function"
  | "none";

export interface SingleTaskRequest {
  text: string;
  device?: AllowedDevice;
  pipeline_profile?: AllowedProfile;
  sentiment_backend?: AllowedBackend;
  intent_backend?: AllowedBackend;
  include_raw_transliteration?: boolean;
}

export interface AnalysisRequest extends SingleTaskRequest {
  tasks?: AllowedTask[];
}

export interface LanguageSpan {
  text: string;
  start: number;
  end: number;
  category: string;
  is_uncertain: boolean;
  possible_categories: string[];
  evidence: string[];
}

export interface ProtectedToken {
  text: string;
  start: number;
  end: number;
  category: string;
}

export interface TopIntentCandidate {
  rank: number;
  intent: string;
  intent_id: number;
  intent_english: string;
  intent_arabic: string;
  scenario: string;
  score: number;
}

export interface CompletedSentimentPayload {
  status: "completed";
  original_text: string;
  processed_text: string;
  sentiment: SentimentLabel;
  model_name: string;
  class_scores: Record<SentimentLabel, number>;
  score_type: ScoreType;
  warnings: string[];
  processing_time_ms: number;
  is_simulation: false;
  prediction_status?: "confident" | "uncertain";
  top1_score?: number;
  score_margin?: number;
  score_entropy?: number | null;
  uncertainty_reason?: string | null;
}

export interface CompletedIntentPayload {
  status: "completed";
  intent: string;
  intent_arabic: string;
  intent_english: string;
  scenario: string;
  processed_text: string;
  class_scores: Record<string, number>;
  score_type: ScoreType;
  model_name: string;
  is_simulation: false;
}

export interface SkippedOrFailedTaskPayload {
  status: "skipped" | "failed";
  reason?: string;
  error?: string;
}

export interface CompletedPredictionStatusPayload {
  status: "completed";
  model_prediction_status: PredictionStatus;
  scope_status: ActionabilityScopeStatus;
  is_actionable_candidate: boolean;
  scope_evidence: string[];
  scope_warnings: string[];
}

export interface FallbackEvent {
  component: string;
  from: string;
  to: string;
  reason: string;
}

export interface UnifiedAnalysisResponse {
  request_id: string;
  schema_version: string;
  pipeline_profile: AllowedProfile;
  original_text: string;
  detected_language: string;
  language_spans: LanguageSpan[];
  raw_transliteration: string;
  code_switching_output: string;
  normalized_text: string;
  protected_tokens: ProtectedToken[];
  sentiment: CompletedSentimentPayload | SkippedOrFailedTaskPayload;
  intent: CompletedIntentPayload | SkippedOrFailedTaskPayload;
  scenario: string;
  top_intents: TopIntentCandidate[];
  prediction_status: CompletedPredictionStatusPayload | SkippedOrFailedTaskPayload;
  task_statuses: Record<string, string>;
  warnings: string[];
  models_used: {
    transliteration: string | null;
    sentiment: string | null;
    intent: string | null;
  };
  devices_used: {
    transliteration: "cuda" | "cpu" | null;
    sentiment: "cuda" | "cpu" | null;
    intent: "cuda" | "cpu" | null;
  };
  fallback_events: FallbackEvent[];
  timing_breakdown_ms: Record<string, number>;
  total_processing_time_ms: number;
  is_simulation: false;
}

export interface ApiErrorResponse {
  error:
    | "validation_error"
    | "invalid_request"
    | "invalid_request_type"
    | "payload_too_large"
    | "model_unavailable"
    | "server_overloaded"
    | "cuda_out_of_memory"
    | "cuda_unavailable"
    | "engine_uninitialized"
    | "http_error"
    | "internal_server_error"
    | "network_error";
  message: string;
  status_code: number;
  request_id: string | null;
  details?: Array<{ loc: Array<string | number>; msg: string; type: string }>;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  schema_version: string;
  uptime_s: number;
}

export interface ComponentState {
  name: string;
  task: string;
  state: ComponentLifecycleState;
  artifacts_present: boolean;
  device: string | null;
  load_count: number;
  error: string | null;
}

export interface ReadyResponse {
  ready: boolean;
  initialization_state: "ready" | "initializing" | "degraded" | "failed" | "stopped";
  cuda_available: boolean;
  active_requests: number;
  max_concurrent_requests: number;
  queued_requests: number;
  max_queued_requests: number;
  components: Record<string, ComponentState>;
  warnings: string[];
}

export interface ModelMetadataItem {
  model_key: string;
  task: string;
  architecture: string;
  backend: string;
  state: ComponentLifecycleState;
  artifacts_present: boolean;
  device: string | null;
  load_count: number;
  validated_metrics: Record<string, number>;
  notes: string;
}

export interface ModelsInventoryResponse {
  schema_version: string;
  engine_initialized: boolean;
  models: ModelMetadataItem[];
  resources: {
    pipeline_stats?: Record<string, { total_requests: number; byt5_invocation_count: number }>;
    fallback_count?: number;
    resources?: {
      process_rss_mib?: number;
      process_peak_rss_mib?: number;
      cuda_available?: boolean;
      cuda_allocated_mib?: number;
      cuda_reserved_mib?: number;
      cuda_free_mib?: number;
      cuda_total_mib?: number;
      active_requests?: number;
      peak_active_requests?: number;
      max_concurrent_requests?: number;
    };
  };
}

export interface CapabilitiesResponse {
  schema_version: string;
  supported_tasks: AllowedTask[];
  supported_pipeline_profiles: AllowedProfile[];
  supported_devices: AllowedDevice[];
  supported_sentiment_backends: AllowedBackend[];
  supported_intent_backends: AllowedBackend[];
  max_input_chars: number;
  max_request_bytes: number;
  max_concurrent_requests: number;
  sentiment_labels: SentimentLabel[];
  intent_count: number;
  scenario_count: number;
  prediction_statuses: PredictionStatus[];
  actionability_statuses: ActionabilityScopeStatus[];
  execute_external_actions: false;
  scores_calibrated: false;
  caveats: string[];
}

export interface ScenarioItemResponse {
  scenario_id: number;
  scenario: string;
  english_label: string;
  arabic_label: string;
}

export interface IntentItemResponse {
  intent_id: number;
  intent: string;
  scenario_id: number;
  scenario: string;
  intent_english: string;
  intent_arabic: string;
}

export interface IntentsTaxonomyResponse {
  total_intents: number;
  total_scenarios: number;
  scenarios: ScenarioItemResponse[];
  intents: IntentItemResponse[];
  prediction_statuses: PredictionStatus[];
  actionability_statuses: ActionabilityScopeStatus[];
}
