/**
 * Read-only Blackboard HTTP client and Outbox operator broadcast sender for Spark RSI.
 * Uses relative BFF paths via getApiBase(); zero mock payloads, zero nondeterminism.
 */
import { getApiBase } from '../../../../utils/env';
import type {
  OperatorOutboxCommandType,
  SparkRsiBlackboardSnapshot,
  SparkRsiBroadcastRequest,
  SparkRsiBroadcastResponse,
} from './sparkRsiTypes';

function resolveRsiUrl(path: string): string {
  const base = (getApiBase() || '').replace(/\/+$/, '');
  return `${base}${path}`;
}

export function formatMetricOrDash(
  value: number | string | null | undefined,
  digits?: number,
  suffix = '',
): string {
  if (value === null || value === undefined || value === '') {
    return '--';
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return '--';
    const formatted = typeof digits === 'number' ? value.toFixed(digits) : String(value);
    return `${formatted}${suffix}`;
  }
  return `${value}${suffix}`;
}

export function shortDigest(sha: string | null | undefined, len = 12): string {
  if (!sha || typeof sha !== 'string' || !sha.trim()) return '--';
  return sha.trim().slice(0, len);
}

export function buildOperatorIdemKey(
  cmdType: OperatorOutboxCommandType,
  seqCounter: number,
  nowMs: number,
): string {
  return `ui-${cmdType.toLowerCase()}-${nowMs}-${seqCounter}`;
}

export async function fetchSparkRsiBlackboard(
  options: { waveId?: string; signal?: AbortSignal; fetchImpl?: typeof fetch } = {},
): Promise<SparkRsiBlackboardSnapshot> {
  const fx = options.fetchImpl ?? globalThis.fetch;
  const query = options.waveId ? `?wave_id=${encodeURIComponent(options.waveId)}` : '';
  const resp = await fx(resolveRsiUrl(`/api/factory/cockpit/rsi/blackboard${query}`), {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal: options.signal,
  });
  if (!resp.ok) {
    const text = await resp.text().catch(() => '');
    throw new Error(`HTTP ${resp.status}${text ? `: ${text.slice(0, 180)}` : ''}`);
  }
  return (await resp.json()) as SparkRsiBlackboardSnapshot;
}

export async function broadcastSparkRsiCommand(
  request: SparkRsiBroadcastRequest,
  options: { fetchImpl?: typeof fetch } = {},
): Promise<SparkRsiBroadcastResponse> {
  const fx = options.fetchImpl ?? globalThis.fetch;
  const body = {
    issuer: request.issuer ?? 'UI_COCKPIT_RSI_TAB',
    idem_key: request.idem_key,
    cmd_type: request.cmd_type,
    payload: request.payload ?? {},
    ttl_s: request.ttl_s ?? 600,
  };
  const resp = await fx(resolveRsiUrl('/api/factory/cockpit/rsi/broadcast'), {
    method: 'POST',
    headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const parsed = (await resp.json().catch(() => ({}))) as SparkRsiBroadcastResponse & {
    detail?: unknown;
  };
  if (!resp.ok) {
    const errText =
      typeof parsed.detail === 'string'
        ? parsed.detail
        : `Broadcast rejected (HTTP ${resp.status})`;
    return { ok: false, detail: errText };
  }
  return {
    ok: Boolean(parsed.ok ?? true),
    command: parsed.command,
    immediate_ack: parsed.immediate_ack ?? null,
  };
}
