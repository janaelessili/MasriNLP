import { useCallback, useEffect, useRef, useState } from "react";
import { MasriApiError } from "../api/client";
import type { ApiErrorResponse } from "../types/masrinlp";

export interface UseInferenceState<T> {
  data: T | null;
  loading: boolean;
  error: ApiErrorResponse | null;
  cancelledNotice: boolean;
  run: (executor: (signal: AbortSignal) => Promise<T>) => Promise<T | null>;
  cancel: () => void;
  reset: () => void;
}

/**
 * Shared inference request hook enforcing duplicate-submit protection,
 * stale-response sequence discarding, and AbortController cleanup.
 */
export function useInferenceRequest<T>(onSuccess?: () => void): UseInferenceState<T> {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<ApiErrorResponse | null>(null);
  const [cancelledNotice, setCancelledNotice] = useState(false);

  const inFlightRef = useRef(false);
  const seqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const cancel = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
      inFlightRef.current = false;
      setLoading(false);
      setCancelledNotice(true);
    }
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    inFlightRef.current = false;
    setLoading(false);
    setData(null);
    setError(null);
    setCancelledNotice(false);
  }, []);

  const run = useCallback(
    async (executor: (signal: AbortSignal) => Promise<T>): Promise<T | null> => {
      if (inFlightRef.current) {
        return null;
      }
      const seq = ++seqRef.current;
      const controller = new AbortController();
      abortRef.current = controller;
      inFlightRef.current = true;

      setLoading(true);
      setData(null);
      setError(null);
      setCancelledNotice(false);

      try {
        const res = await executor(controller.signal);
        if (seq !== seqRef.current) return null;
        setData(res);
        onSuccess?.();
        return res;
      } catch (err) {
        if (seq !== seqRef.current) return null;
        if (err instanceof MasriApiError) {
          if (err.isAborted) {
            setCancelledNotice(true);
          } else {
            setError(err.payload);
          }
        } else {
          setError({
            error: "network_error",
            message: err instanceof Error ? err.message : "Unknown client error",
            status_code: 0,
            request_id: null,
          });
        }
        return null;
      } finally {
        if (seq === seqRef.current) {
          inFlightRef.current = false;
          abortRef.current = null;
          setLoading(false);
        }
      }
    },
    [onSuccess]
  );

  return { data, loading, error, cancelledNotice, run, cancel, reset };
}
