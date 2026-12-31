import { useCallback, useEffect, useRef, useState } from 'react';
import { fetchSparkRsiBlackboard } from './sparkRsiApi';
import type { SparkRsiBlackboardSnapshot } from './sparkRsiTypes';

export interface UseSparkRsiBlackboardState {
  blackboard: SparkRsiBlackboardSnapshot | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

export function useSparkRsiBlackboard(
  enabled = true,
  pollIntervalMs = 2500,
): UseSparkRsiBlackboardState {
  const [blackboard, setBlackboard] = useState<SparkRsiBlackboardSnapshot | null>(null);
  const [loading, setLoading] = useState<boolean>(enabled);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const refresh = useCallback(async () => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      const data = await fetchSparkRsiBlackboard({ signal: ctrl.signal });
      if (!ctrl.signal.aborted) {
        setBlackboard(data);
        setError(null);
        setLoading(false);
      }
    } catch (err) {
      if (ctrl.signal.aborted) return;
      const message = err instanceof Error ? err.message : 'Blackboard unreachable';
      setError(message);
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!enabled) {
      abortRef.current?.abort();
      return undefined;
    }
    setLoading((prev) => (blackboard === null ? true : prev));
    void refresh();
    const timer = window.setInterval(() => {
      void refresh();
    }, pollIntervalMs);
    return () => {
      window.clearInterval(timer);
      abortRef.current?.abort();
    };
  }, [enabled, pollIntervalMs, refresh]);

  return { blackboard, loading, error, refresh };
}
