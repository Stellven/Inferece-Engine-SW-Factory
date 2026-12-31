import { useCallback, useMemo, useRef, useState } from 'react';
import {
  broadcastSparkRsiCommand,
  buildOperatorIdemKey,
  formatMetricOrDash,
  shortDigest,
} from './sparkRsiApi';
import type {
  OperatorOutboxCommandType,
  SparkRsiBlackboardSnapshot,
  SparkRsiOutboxAck,
  SparkRsiVerificationReceipt,
} from './sparkRsiTypes';
import { useSparkRsiBlackboard } from './useSparkRsiBlackboard';
import './sparkRsi.css';

const TARGET_CAPSULES = [
  'backend.build_quantized_matmul_kernel',
  'backend.build_cuda_decode_optimizer',
] as const;

function formatWaveTickLabel(pt: { node_id: string; wave_id: string; verdict: string }): string {
  if (pt.verdict === 'BASELINE' || pt.node_id === 'baseline_9048bad8d' || pt.wave_id === 'wave_0') {
    return 'BASE';
  }
  const match = /^wave_(\d+)$/i.exec(pt.wave_id.trim());
  if (match) {
    return `W${match[1]}`;
  }
  return pt.wave_id.trim().toUpperCase() || '--';
}

export interface SparkRsiTabPanelProps {
  /** Optional externally injected snapshot (for deterministic SSR / contract tests). */
  initialSnapshot?: SparkRsiBlackboardSnapshot | null;
  disableAutoPoll?: boolean;
  fetchImpl?: typeof fetch;
  onNotify?: (msg: string) => void;
}

export function SparkRsiTabPanel({
  initialSnapshot,
  disableAutoPoll = false,
  fetchImpl,
  onNotify,
}: SparkRsiTabPanelProps) {
  const polled = useSparkRsiBlackboard(!disableAutoPoll && initialSnapshot === undefined);
  const snapshot = initialSnapshot !== undefined ? initialSnapshot : polled.blackboard;

  const [selectedCapsule, setSelectedCapsule] = useState<string>(TARGET_CAPSULES[0]);
  const [busyCmd, setBusyCmd] = useState<OperatorOutboxCommandType | null>(null);
  const [opFeedback, setOpFeedback] = useState<string | null>(null);
  const seqRef = useRef<number>(0);

  const dispatchCommand = useCallback(
    async (cmdType: OperatorOutboxCommandType) => {
      seqRef.current += 1;
      const idemKey = buildOperatorIdemKey(cmdType, seqRef.current, Date.now());
      const payload: Record<string, unknown> =
        cmdType === 'PLAN_PATCH'
          ? { active_capsules: [selectedCapsule], reason: `Operator PLAN_PATCH -> ${selectedCapsule}` }
          : cmdType === 'STOP_LOSS_FALLBACK'
            ? { capsule_id: selectedCapsule, action: 'narrow_to_cpp_or_switch_capsule' }
            : { reason: 'Operator manual HARD_STOP from UI_COCKPIT_RSI_TAB' };

      setBusyCmd(cmdType);
      try {
        const res = await broadcastSparkRsiCommand(
          { idem_key: idemKey, cmd_type: cmdType, payload },
          { fetchImpl },
        );
        const msg = res.ok
          ? `OUTBOX_OK cmd_seq=${res.command?.cmd_seq ?? '--'} type=${cmdType}`
          : `OUTBOX_ERR type=${cmdType}: ${res.detail ?? 'failed'}`;
        setOpFeedback(msg);
        onNotify?.(msg);
        if (!disableAutoPoll && initialSnapshot === undefined) {
          await polled.refresh();
        }
      } finally {
        setBusyCmd(null);
      }
    },
    [disableAutoPoll, fetchImpl, initialSnapshot, onNotify, polled, selectedCapsule],
  );

  const b1 = snapshot?.block1_hw_phase;
  const b2 = snapshot?.block2_lineage;
  const b3 = snapshot?.block3_wave;
  const b4 = snapshot?.block4_knowledge;
  const b5 = snapshot?.block5_outbox;

  const scoreByNode = useMemo(() => {
    const map = new Map<string, { fitness: number; alpha_0: number; s_i: number; h_i: number; w_i: number; N: number }>();
    for (const s of b2?.score_details ?? []) {
      map.set(s.node_id, {
        fitness: s.fitness,
        alpha_0: s.alpha_0,
        s_i: s.s_i,
        h_i: s.h_i,
        w_i: s.w_i,
        N: s.trial_count,
      });
    }
    return map;
  }, [b2?.score_details]);

  const receiptByNode = useMemo(() => {
    const map = new Map<string, SparkRsiVerificationReceipt>();
    for (const r of snapshot?.receipts ?? []) {
      if (r && typeof r.candidate_id === 'string') {
        map.set(r.candidate_id, r);
      }
    }
    return map;
  }, [snapshot?.receipts]);

  const acksBySeq = useMemo(() => {
    const map = new Map<number, SparkRsiOutboxAck[]>();
    for (const ack of b5?.acks ?? []) {
      const list = map.get(ack.cmd_seq) ?? [];
      list.push(ack);
      map.set(ack.cmd_seq, list);
    }
    return map;
  }, [b5?.acks]);

  const measuredPoints = useMemo(
    () =>
      (b2?.tok_s_series ?? []).filter(
        (pt): pt is typeof pt & { tok_s: number } =>
          typeof pt.tok_s === 'number' && Number.isFinite(pt.tok_s),
      ),
    [b2?.tok_s_series],
  );

  const chartPolyline = useMemo(() => {
    if (measuredPoints.length === 0) return null;
    const baselineVal =
      typeof b2?.baseline_tok_s === 'number' && Number.isFinite(b2.baseline_tok_s) && b2.baseline_tok_s > 0
        ? b2.baseline_tok_s
        : null;
    const vals = measuredPoints.map((p) => p.tok_s);
    if (baselineVal !== null) {
      vals.push(baselineVal);
    }

    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const rawSpan = maxV - minV;
    const padV = rawSpan > 0 ? rawSpan * 0.14 : Math.max(Math.abs(maxV) * 0.02, 0.5);
    const yMin = minV - padV;
    const yMax = maxV + padV;
    const ySpan = yMax - yMin || 1;

    const width = 620;
    const height = 160;
    const padLeft = 52;
    const padRight = 14;
    const padTop = 10;
    const padBottom = 26;
    const x0 = padLeft;
    const x1 = width - padRight;
    const y0 = padTop;
    const y1 = height - padBottom;
    const plotW = x1 - x0;
    const plotH = y1 - y0;

    const toY = (v: number) => y1 - ((v - yMin) / ySpan) * plotH;

    const pointCoords = measuredPoints.map((pt, idx) => {
      const x = measuredPoints.length === 1 ? x0 + plotW / 2 : x0 + (idx / (measuredPoints.length - 1)) * plotW;
      const y = toY(pt.tok_s);
      return {
        x,
        y,
        label: formatWaveTickLabel(pt),
      };
    });

    const yTickCount = 4;
    const yTicks = Array.from({ length: yTickCount }, (_, idx) => {
      const ratio = idx / (yTickCount - 1);
      const val = yMax - ratio * ySpan;
      return {
        valLabel: val.toFixed(1),
        y: toY(val),
      };
    });

    const minTickGapPx = 34;
    const xTicks: Array<{ x: number; label: string }> = [];
    for (let i = 0; i < pointCoords.length; i += 1) {
      const pt = pointCoords[i];
      const prev = xTicks.at(-1);
      if (!prev) {
        xTicks.push({ x: pt.x, label: pt.label });
        continue;
      }
      if (pt.label === prev.label && i < pointCoords.length - 1) {
        continue;
      }
      if (pt.x - prev.x >= minTickGapPx) {
        xTicks.push({ x: pt.x, label: pt.label });
      } else if (i === pointCoords.length - 1 && pt.label !== prev.label) {
        xTicks[xTicks.length - 1] = { x: pt.x, label: pt.label };
      }
    }

    const baseLineY = baselineVal !== null ? toY(baselineVal) : null;

    return {
      points: pointCoords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(' '),
      baseLineY,
      width,
      height,
      x0,
      x1,
      y0,
      y1,
      yTicks,
      xTicks,
      minV,
      maxV,
    };
  }, [b2?.baseline_tok_s, measuredPoints]);

  return (
    <section className="srsi-root" data-testid="spark-rsi-tab-panel">
      <h1>DGX Spark RSI — gx10-004d (SM121 / Baseline 9048bad8d)</h1>

      <div data-testid="spark-rsi-control-bar">
        <p>
          Snapshot Timestamp: <span>{snapshot ? formatMetricOrDash(snapshot.generated_at, 0) : '--'}</span>
          {' | '}
          Raw JSON:{' '}
          <a href="/api/factory/cockpit/rsi/blackboard" target="_blank" rel="noreferrer">
            /api/factory/cockpit/rsi/blackboard
          </a>
        </p>

        <p>
          Capsule:{' '}
          <select
            aria-label="Target Capsule Selector"
            value={selectedCapsule}
            onChange={(e) => setSelectedCapsule(e.target.value)}
            data-testid="spark-rsi-capsule-select"
          >
            {TARGET_CAPSULES.map((cc) => (
              <option key={cc} value={cc}>
                {cc}
              </option>
            ))}
          </select>
          <button
            type="button"
            disabled={busyCmd !== null}
            onClick={() => void dispatchCommand('PLAN_PATCH')}
            data-testid="spark-rsi-btn-plan-patch"
          >
            PLAN_PATCH
          </button>
          <button
            type="button"
            disabled={busyCmd !== null}
            onClick={() => void dispatchCommand('STOP_LOSS_FALLBACK')}
            data-testid="spark-rsi-btn-stop-loss"
          >
            STOP_LOSS_FALLBACK
          </button>
          <button
            type="button"
            disabled={busyCmd !== null}
            onClick={() => void dispatchCommand('HARD_STOP')}
            data-testid="spark-rsi-btn-hard-stop"
          >
            HARD_STOP
          </button>
          {!disableAutoPoll && initialSnapshot === undefined && (
            <button
              type="button"
              onClick={() => void polled.refresh()}
              data-testid="spark-rsi-btn-refresh"
            >
              Refresh
            </button>
          )}
        </p>
      </div>

      {(polled.error || opFeedback) && (
        <p data-testid="spark-rsi-status-strip">
          {polled.error ? `TELEMETRY_ERROR: ${polled.error}` : ''}
          {polled.error && opFeedback ? ' | ' : ''}
          {opFeedback ?? ''}
        </p>
      )}

      {/* 1. HARDWARE LEASE & PHASE ISOLATION */}
      <div data-testid="spark-rsi-block-1">
        <h2>1. Hardware Lease and Phase Isolation Gate</h2>
        <p>Gate requirement: 0 active GPU compute processes and MemAvailable &gt;= 108.0 GiB.</p>
        <ul>
          <li>
            Phase State: <span data-testid="srsi-b1-phase">{formatMetricOrDash(b1?.phase)}</span>
          </li>
          <li>
            MemAvailable (GiB): <span data-testid="srsi-b1-mem">{formatMetricOrDash(b1?.mem_available_gib, 2)}</span>
          </li>
          <li>
            Active GPU Procs: <span data-testid="srsi-b1-procs">{formatMetricOrDash(b1?.active_gpu_procs)}</span>
          </li>
          <li>
            Persisted PGID: <span data-testid="srsi-b1-pgid">{formatMetricOrDash(b1?.persisted_pgid)}</span>
          </li>
          <li>
            Target / GPU: <span>{formatMetricOrDash(b1?.target_id)} / GPU_{formatMetricOrDash(b1?.gpu_id)}</span>
          </li>
          <li>
            Lease Holder: <span data-testid="srsi-b1-holder">{formatMetricOrDash(b1?.lease_holder)}</span>
          </li>
          <li>
            HW Gate Blocked: <span>{b1 ? (b1.hw_gate_blocked ? 'TRUE' : 'FALSE') : '--'}</span>
          </li>
          <li>
            Gate Alert: <span>{formatMetricOrDash(b1?.alert)}</span>
          </li>
        </ul>
      </div>

      {/* 2. LINEAGE TREE, TOK/S TRAJECTORY & DETERMINISTIC SCORES */}
      <div data-testid="spark-rsi-block-2">
        <h2>2. Lineage Tree and Deterministic Argmax Scores</h2>
        <p>
          Baseline: {formatMetricOrDash(b2?.baseline_commit)} (
          {formatMetricOrDash(b2?.baseline_tok_s, 2, ' tok/s')}) | Best Node:{' '}
          {formatMetricOrDash(b2?.champion_node_id)} (
          {formatMetricOrDash(b2?.champion_tok_s, 2, ' tok/s')}) | Zero-L3 Streak:{' '}
          {formatMetricOrDash(b2?.consecutive_zero_l3_waves)}
        </p>

        <h3>TOK/S_TRAJECTORY</h3>
        {chartPolyline ? (
          <div data-testid="srsi-b2-chart">
            <svg
              height={chartPolyline.height}
              viewBox={`0 0 ${chartPolyline.width} ${chartPolyline.height}`}
              aria-label="Measured tok/s trajectory"
            >
              <line
                x1={chartPolyline.x0}
                y1={chartPolyline.y0}
                x2={chartPolyline.x0}
                y2={chartPolyline.y1}
                stroke="#000000"
                strokeWidth="1"
                data-testid="srsi-chart-y-axis"
              />
              {chartPolyline.yTicks.map((tick, idx) => (
                <g key={`ytick-${idx}`}>
                  <line
                    x1={chartPolyline.x0 - 4}
                    y1={tick.y}
                    x2={chartPolyline.x0}
                    y2={tick.y}
                    stroke="#000000"
                    strokeWidth="1"
                  />
                  <text
                    x={chartPolyline.x0 - 6}
                    y={tick.y + 4}
                    textAnchor="end"
                    className="srsi-axis-label"
                  >
                    {tick.valLabel}
                  </text>
                </g>
              ))}

              <line
                x1={chartPolyline.x0}
                y1={chartPolyline.y1}
                x2={chartPolyline.x1}
                y2={chartPolyline.y1}
                stroke="#000000"
                strokeWidth="1"
                data-testid="srsi-chart-x-axis"
              />
              {chartPolyline.xTicks.map((tick, idx) => (
                <g key={`xtick-${idx}-${tick.label}`}>
                  <line
                    x1={tick.x}
                    y1={chartPolyline.y1}
                    x2={tick.x}
                    y2={chartPolyline.y1 + 4}
                    stroke="#000000"
                    strokeWidth="1"
                  />
                  <text
                    x={tick.x}
                    y={chartPolyline.y1 + 16}
                    textAnchor="middle"
                    className="srsi-axis-label"
                  >
                    {tick.label}
                  </text>
                </g>
              ))}

              {chartPolyline.baseLineY !== null && (
                <line
                  x1={chartPolyline.x0}
                  y1={chartPolyline.baseLineY}
                  x2={chartPolyline.x1}
                  y2={chartPolyline.baseLineY}
                  stroke="#000000"
                  strokeDasharray="4 3"
                  strokeWidth="1"
                />
              )}

              <polyline
                fill="none"
                stroke="#000000"
                strokeWidth="1.5"
                points={chartPolyline.points}
              />
            </svg>
          </div>
        ) : (
          <p data-testid="srsi-b2-chart-empty">EMPTY</p>
        )}

        <h3>Lineage Nodes</h3>
        {!b2 || b2.nodes.length === 0 ? (
          <p data-testid="srsi-b2-nodes-empty">EMPTY</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>NODE_ID</th>
                <th>PARENT</th>
                <th>VERDICT</th>
                <th>TOK/S</th>
                <th>GSM8K (DROP / 95% CI)</th>
                <th>PPL (RATIO)</th>
                <th>DIFF_SHA</th>
                <th>s_i</th>
                <th>h_i</th>
                <th>w_i</th>
                <th>N</th>
              </tr>
            </thead>
            <tbody>
              {b2.nodes.map((node) => {
                const sc = scoreByNode.get(node.node_id);
                const rec = receiptByNode.get(node.node_id);
                const rawAcc = rec?.gsm8k_accuracy ?? node.scores?.gsm8k_accuracy;
                const accPct =
                  typeof rawAcc === 'number' && Number.isFinite(rawAcc)
                    ? rawAcc <= 1
                      ? rawAcc * 100
                      : rawAcc
                    : null;
                const dropPp = rec?.gsm8k_drop_pp ?? node.scores?.gsm8k_drop_pp;
                const ciLow = rec?.ci_low_pp;
                const ciHigh = rec?.ci_high_pp;
                const gsm8kCell = (() => {
                  const parts: string[] = [];
                  if (accPct !== null) parts.push(`${accPct.toFixed(2)}%`);
                  if (typeof dropPp === 'number' && Number.isFinite(dropPp)) parts.push(`-${dropPp.toFixed(2)}pp`);
                  if (
                    typeof ciLow === 'number' &&
                    Number.isFinite(ciLow) &&
                    typeof ciHigh === 'number' &&
                    Number.isFinite(ciHigh)
                  ) {
                    parts.push(`[${ciLow.toFixed(2)}, ${ciHigh.toFixed(2)}]`);
                  }
                  return parts.length > 0 ? parts.join(' ') : '--';
                })();
                const rawPpl = rec?.ppl ?? node.scores?.ppl;
                const rawPplRatio = rec?.ppl_ratio ?? node.scores?.ppl_ratio;
                const pplCell = (() => {
                  if (typeof rawPpl === 'number' && Number.isFinite(rawPpl)) {
                    return typeof rawPplRatio === 'number' && Number.isFinite(rawPplRatio)
                      ? `${rawPpl.toFixed(3)} (${rawPplRatio.toFixed(4)}x)`
                      : rawPpl.toFixed(3);
                  }
                  if (typeof rawPplRatio === 'number' && Number.isFinite(rawPplRatio)) {
                    return `${rawPplRatio.toFixed(4)}x`;
                  }
                  return '--';
                })();
                return (
                  <tr key={node.node_id}>
                    <td>{node.node_id}</td>
                    <td>{formatMetricOrDash(node.parent_id)}</td>
                    <td>{node.verdict}</td>
                    <td>{formatMetricOrDash(node.scores?.tok_s, 2)}</td>
                    <td>{gsm8kCell}</td>
                    <td>{pplCell}</td>
                    <td>{shortDigest(node.diff_sha256, 10)}</td>
                    <td>{formatMetricOrDash(sc?.s_i, 4)}</td>
                    <td>{formatMetricOrDash(sc?.h_i, 4)}</td>
                    <td>{formatMetricOrDash(sc?.w_i, 4)}</td>
                    <td>{sc ? sc.N : node.trial_count}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>

      {/* 3. WAVE SLOTS L0->L3 CASCADE & LIVE WORKER.LOG TAIL */}
      <div data-testid="spark-rsi-block-3">
        <h2>3. Wave Cascade (L0 -&gt; L1 -&gt; L2 -&gt; L3) and worker.log</h2>
        <p>Active Wave: {formatMetricOrDash(b3?.wave_id)}</p>

        {!b3 || b3.slots.length === 0 ? (
          <p data-testid="srsi-b3-slots-empty">EMPTY</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>SLOT</th>
                <th>CANDIDATE</th>
                <th>CAPSULE</th>
                <th>L0</th>
                <th>L1</th>
                <th>L2</th>
                <th>L3</th>
                <th>SPEEDUP</th>
                <th>ELF_SHA</th>
              </tr>
            </thead>
            <tbody>
              {b3.slots.map((s) => (
                <tr key={`${s.slot_index}-${s.candidate_id}`}>
                  <td>#{s.slot_index}</td>
                  <td>{s.candidate_id}</td>
                  <td>{s.capsule_id}</td>
                  <td>{s.l0_status}</td>
                  <td>{s.l1_status}</td>
                  <td>{s.l2_status}</td>
                  <td>{s.l3_status}</td>
                  <td>{formatMetricOrDash(s.speedup_ratio, 4, 'x')}</td>
                  <td>{shortDigest(s.binary_sha256, 10)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        <h3>worker.log ({b3?.worker_stream?.byte_length ?? 0} bytes)</h3>
        {!b3 || !b3.worker_stream.exists || b3.worker_stream.lines.length === 0 ? (
          <p data-testid="srsi-b3-log-empty">EMPTY</p>
        ) : (
          <pre data-testid="srsi-b3-log-tail">{b3.worker_stream.lines.join('\n')}</pre>
        )}
      </div>

      {/* 4. CAPSULE SCORECARD & TACTICS LEDGER */}
      <div data-testid="spark-rsi-block-4">
        <h2>4. Capsule Scorecard and Hardware Tactics Ledger</h2>
        <h3>Capsule Scorecard (CU Stop-Loss Limit = 3)</h3>
        {!b4 || b4.scorecards.length === 0 ? (
          <p data-testid="srsi-b4-scorecards-empty">EMPTY</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>CAPSULE_ID</th>
                <th>STATE</th>
                <th>DISP</th>
                <th>BUILD_PASS</th>
                <th>L3_PASS</th>
                <th>BEST</th>
                <th>CU_FAILS</th>
              </tr>
            </thead>
            <tbody>
              {b4.scorecards.map((sc) => (
                <tr key={sc.capsule_id}>
                  <td>{sc.capsule_id}</td>
                  <td>{sc.state}</td>
                  <td>{sc.dispatches}</td>
                  <td>{formatMetricOrDash(sc.build_pass_rate, 2)}</td>
                  <td>{sc.l3_pass_count}</td>
                  <td>{formatMetricOrDash(sc.best_speedup, 4, 'x')}</td>
                  <td>{sc.consecutive_cu_failures}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        <h3>Hardware Tactics Ledger</h3>
        {!b4 || b4.tactics.length === 0 ? (
          <p data-testid="srsi-b4-tactics-empty">EMPTY</p>
        ) : (
          <ul>
            {b4.tactics.map((t) => (
              <li key={t.tactic_id}>
                [{t.polarity}] {t.tactic_id} ({formatMetricOrDash(t.capsule_id)}): {t.lesson} [evidence:{' '}
                {t.evidence_node_ids && t.evidence_node_ids.length > 0
                  ? t.evidence_node_ids.join(', ')
                  : 'EMPTY'}
                ]
              </li>
            ))}
          </ul>
        )}
      </div>

      {/* 5. OUTBOX COMMAND & ACK STREAM */}
      <div data-testid="spark-rsi-block-5">
        <h2>5. Outbox Command and ACK Audit Stream</h2>
        <p>Unacked Commands: {b5 ? String(b5.unacked_count) : '--'}</p>
        {!b5 || b5.commands.length === 0 ? (
          <p data-testid="srsi-b5-outbox-empty">EMPTY</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>SEQ</th>
                <th>CMD_TYPE</th>
                <th>ISSUER</th>
                <th>IDEM_KEY</th>
                <th>ACK_STATUS</th>
                <th>CONSUMER</th>
                <th>DETAIL</th>
              </tr>
            </thead>
            <tbody>
              {b5.commands.map((cmd) => {
                const ackList = acksBySeq.get(cmd.cmd_seq) ?? [];
                const latestAck = ackList.at(-1);
                return (
                  <tr key={cmd.cmd_seq}>
                    <td>#{cmd.cmd_seq}</td>
                    <td>{cmd.cmd_type}</td>
                    <td>{cmd.issuer}</td>
                    <td>{cmd.idem_key}</td>
                    <td>{latestAck ? latestAck.status : 'PENDING'}</td>
                    <td>{latestAck ? latestAck.consumer : '--'}</td>
                    <td>{latestAck ? formatMetricOrDash(latestAck.detail) : '--'}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );
}
