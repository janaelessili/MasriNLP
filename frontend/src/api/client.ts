import type {
  AnalysisRequest,
  ApiErrorResponse,
  CapabilitiesResponse,
  HealthResponse,
  IntentsTaxonomyResponse,
  ModelsInventoryResponse,
  ReadyResponse,
  SingleTaskRequest,
  UnifiedAnalysisResponse,
} from "../types/masrinlp";

export const DEFAULT_API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.trim() || "http://127.0.0.1:8000";

export class MasriApiError extends Error {
  public readonly payload: ApiErrorResponse;
  public readonly isAborted: boolean;

  constructor(payload: ApiErrorResponse, isAborted = false) {
    super(payload.message);
    this.name = "MasriApiError";
    this.payload = payload;
    this.isAborted = isAborted;
  }
}

async function requestJson<T>(
  path: string,
  options: {
    method?: "GET" | "POST";
    body?: unknown;
    signal?: AbortSignal;
    acceptNonOkStatuses?: number[];
  } = {}
): Promise<T> {
  const { method = "GET", body, signal, acceptNonOkStatuses = [] } = options;
  const headers: Record<string, string> = {};
  if (body !== undefined) {
    headers["Content-Type"] = "application/json; charset=utf-8";
  }

  let response: Response;
  try {
    response = await fetch(`${DEFAULT_API_BASE_URL}${path}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (err) {
    const aborted =
      (err instanceof DOMException && err.name === "AbortError") ||
      Boolean(signal?.aborted);
    throw new MasriApiError(
      {
        error: "network_error",
        message: aborted
          ? "Request cancelled in the browser (note: if inference already began on the backend, it completes on the worker before releasing GPU resources)."
          : "Cannot reach the MasriNLP backend at " + DEFAULT_API_BASE_URL + ". Ensure scripts\\start_backend.ps1 is running.",
        status_code: 0,
        request_id: null,
      },
      aborted
    );
  }

  let data: unknown = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok && !acceptNonOkStatuses.includes(response.status)) {
    const errBody = (data && typeof data === "object" ? data : {}) as Partial<ApiErrorResponse>;
    throw new MasriApiError({
      error: errBody.error ?? "http_error",
      message:
        errBody.message ??
        `Backend returned HTTP ${response.status} without a detailed message.`,
      status_code: response.status,
      request_id: errBody.request_id ?? null,
      details: errBody.details,
    });
  }

  return data as T;
}

export const apiClient = {
  getHealth: (signal?: AbortSignal) =>
    requestJson<HealthResponse>("/api/v1/health", { signal }),

  getReadiness: (signal?: AbortSignal) =>
    requestJson<ReadyResponse>("/api/v1/ready", {
      signal,
      acceptNonOkStatuses: [503],
    }),

  getModels: (signal?: AbortSignal) =>
    requestJson<ModelsInventoryResponse>("/api/v1/models", { signal }),

  getCapabilities: (signal?: AbortSignal) =>
    requestJson<CapabilitiesResponse>("/api/v1/capabilities", { signal }),

  getIntents: (signal?: AbortSignal) =>
    requestJson<IntentsTaxonomyResponse>("/api/v1/intents", { signal }),

  analyze: (req: AnalysisRequest, signal?: AbortSignal) =>
    requestJson<UnifiedAnalysisResponse>("/api/v1/analyze", {
      method: "POST",
      body: req,
      signal,
    }),

  detectLanguage: (req: SingleTaskRequest, signal?: AbortSignal) =>
    requestJson<UnifiedAnalysisResponse>("/api/v1/detect-language", {
      method: "POST",
      body: req,
      signal,
    }),

  transliterate: (req: SingleTaskRequest, signal?: AbortSignal) =>
    requestJson<UnifiedAnalysisResponse>("/api/v1/transliterate", {
      method: "POST",
      body: req,
      signal,
    }),

  normalize: (req: SingleTaskRequest, signal?: AbortSignal) =>
    requestJson<UnifiedAnalysisResponse>("/api/v1/normalize", {
      method: "POST",
      body: req,
      signal,
    }),

  sentiment: (req: SingleTaskRequest, signal?: AbortSignal) =>
    requestJson<UnifiedAnalysisResponse>("/api/v1/sentiment", {
      method: "POST",
      body: req,
      signal,
    }),

  intent: (req: SingleTaskRequest, signal?: AbortSignal) =>
    requestJson<UnifiedAnalysisResponse>("/api/v1/intent", {
      method: "POST",
      body: req,
      signal,
    }),
};
