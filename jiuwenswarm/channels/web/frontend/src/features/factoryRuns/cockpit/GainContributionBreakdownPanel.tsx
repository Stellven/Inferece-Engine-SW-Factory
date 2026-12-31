import { useMemo } from 'react';
import type { GainAttributionPayload } from './cockpitApi';
import {
  computeLineageGainWaterfall,
  computeTightLinearDomain,
  shortSha,
  type NaturalBenchmarkPoint,
} from './cockpitModel';

export interface GainContributionBreakdownPanelProps {
  attribution: GainAttributionPayload | null | undefined;
  points: ReadonlyArray<NaturalBenchmarkPoint>;
  selectedNodeId?: string | null;
  onInspectNode?: (nodeId: string) => void;
}

const CAPSULE_COLORS = ['#059669', '#2563eb', '#7c3aed', '#0d9488', '#d97706'];

function shortCapsuleLabel(capsuleId: string): string {
  const clean = capsuleId.trim();
  if (!clean) return '—';
  const last = clean.split('.').pop() ?? clean;
  return last.replace(/^build_/, '');
}

function fmtSigned(value: number | null | undefined, digits = 2, unit = ''): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  const sign = value > 0 ? '+' : '';
  return `${sign}${value.toFixed(digits)}${unit}`;
}

function fmtNum(value: number | null | undefined, digits = 2, unit = ''): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return `${value.toFixed(digits)}${unit}`;
}

export function GainContributionBreakdownPanel({
  attribution,
  points,
  selectedNodeId,
  onInspectNode,
}: GainContributionBreakdownPanelProps) {
  const resolved = useMemo(
    () => computeLineageGainWaterfall(attribution, points, selectedNodeId),
    [attribution, points, selectedNodeId],
  );

  const steps = resolved?.steps ?? [];
  const rollup = resolved?.capsule_rollup ?? [];
  const f0 = resolved?.baseline_tok_s ?? null;
  const fm = resolved?.target_tok_s ?? null;

  const waterfallGeom = useMemo(() => {
    if (f0 === null || fm === null || !(f0 > 0) || !(fm > 0)) return null;
    const allLevels = [f0, fm];
    for (const st of steps) {
      allLevels.push(st.start_tok_s, st.end_tok_s);
    }
    const domain = computeTightLinearDomain(allLevels);
    if (!domain) return null;
    // Allow baseline/champion anchor bars to sit cleanly above the bottom axis
    const barFloor = Math.max(0, domain.min * 0.96);
    const barCeil = domain.max;
    const span = barCeil - barFloor || 1;

    const width = 860;
    const height = 246;
    const padLeft = 64;
    const padRight = 24;
    const padTop = 26;
    const padBottom = 50;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;
    const yBottom = padTop + plotH;

    const toY = (val: number) => {
      const clamped = Math.max(barFloor, Math.min(barCeil, val));
      return yBottom - ((clamped - barFloor) / span) * plotH;
    };

    const colCount = steps.length + 2; // Baseline + m steps + Target/Champion
    const slotW = plotW / colCount;
    const barW = Math.min(68, Math.max(24, slotW * 0.56));

    const columns: Array<{
      key: string;
      xCenter: number;
      barX: number;
      yTop: number;
      yBot: number;
      fill: string;
      stroke: string;
      titleTop: string;
      subLabel: string;
      bottomLabel: string;
      connectorFromY: number | null;
      nodeId: string | null;
    }> = [];

    // 1. Left anchor column: Baseline
    const baseCenter = padLeft + slotW * 0.5;
    columns.push({
      key: 'baseline',
      xCenter: baseCenter,
      barX: baseCenter - barW / 2,
      yTop: toY(f0),
      yBot: yBottom,
      fill: '#cbd5e1',
      stroke: '#64748b',
      titleTop: `${f0.toFixed(2)} tok/s`,
      subLabel: 'Baseline',
      bottomLabel: '9048bad8d',
      connectorFromY: null,
      nodeId: resolved?.baseline_node_id ?? 'baseline_9048bad8d',
    });

    // 2. Intermediate step bars (green positive lifts, amber negative exploratory dips)
    steps.forEach((st, idx) => {
      const cx = padLeft + slotW * (idx + 1.5);
      const yStart = toY(st.start_tok_s);
      const yEnd = toY(st.end_tok_s);
      const yTop = Math.min(yStart, yEnd);
      const yBot = Math.max(yStart, yEnd, yTop + 3);
      const isDip = st.delta_tok_s < 0;
      const shareTxt =
        st.share_pct !== null && Number.isFinite(st.share_pct)
          ? ` (${st.share_pct >= 0 ? '' : ''}${st.share_pct.toFixed(0)}%)`
          : '';
      columns.push({
        key: `step-${st.step_index}-${st.node_id}`,
        xCenter: cx,
        barX: cx - barW / 2,
        yTop,
        yBot,
        fill: isDip ? '#fef3c7' : '#dcfce7',
        stroke: isDip ? '#d97706' : '#059669',
        titleTop: `${fmtSigned(st.delta_tok_s, 2)}${shareTxt}`,
        subLabel: shortCapsuleLabel(st.capsule_id),
        bottomLabel: st.wave_id ? st.wave_id.replace(/^wave_/, 'W') : `Step ${st.step_index}`,
        connectorFromY: yStart,
        nodeId: st.node_id,
      });
    });

    // 3. Right anchor column: Champion / Selected Node
    const targetCenter = padLeft + slotW * (steps.length + 1.5);
    columns.push({
      key: 'target',
      xCenter: targetCenter,
      barX: targetCenter - barW / 2,
      yTop: toY(fm),
      yBot: yBottom,
      fill: '#ede9fe',
      stroke: '#6d28d9',
      titleTop: `${fm.toFixed(2)} tok/s`,
      subLabel: `${(resolved?.total_speedup_ratio ?? 1).toFixed(3)}×`,
      bottomLabel: shortSha(resolved?.target_node_id ?? 'Champion', 14),
      connectorFromY: steps.length > 0 ? toY(steps[steps.length - 1].end_tok_s) : toY(f0),
      nodeId: resolved?.target_node_id ?? null,
    });

    const yTicks = Array.from({ length: 5 }, (_, idx) => {
      const ratio = idx / 4;
      const val = barCeil - ratio * span;
      return { val, y: toY(val) };
    });

    return {
      width,
      height,
      padLeft,
      padRight,
      padTop,
      yBottom,
      barW,
      columns,
      yTicks,
    };
  }, [f0, fm, resolved?.baseline_node_id, resolved?.target_node_id, resolved?.total_speedup_ratio, steps]);

  const positiveCapsuleShares = useMemo(() => {
    const pos = rollup.filter((r) => r.winning_path_delta_tok_s > 0);
    const sumPos = pos.reduce((acc, r) => acc + r.winning_path_delta_tok_s, 0);
    if (sumPos <= 0) return [];
    return pos.map((r, idx) => ({
      capsuleId: r.capsule_id,
      shortName: shortCapsuleLabel(r.capsule_id),
      deltaTokS: r.winning_path_delta_tok_s,
      sharePct: (r.winning_path_delta_tok_s / sumPos) * 100,
      hops: r.winning_path_hops,
      color: CAPSULE_COLORS[idx % CAPSULE_COLORS.length],
    }));
  }, [rollup]);

  return (
    <section className="ck-card" style={{ padding: '14px 16px' }} data-testid="gain-contribution-breakdown-panel">
      <div className="ck-card-title" style={{ flexWrap: 'wrap', gap: 8 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span>Lineage Gain Contribution Breakdown (P₀ Baseline → P* Waterfall &amp; Capsule Attribution)</span>
          {resolved && (
            <span
              className={`ck-pill ${resolved.conservation_ok ? 'ck-pill-l2' : 'ck-pill-danger'} ck-mono`}
              data-testid="gain-conservation-badge"
            >
              ∑ΔF = {fmtSigned(resolved.additive_sum_delta_tok_s, 2, ' tok/s')} · ∏r ={' '}
              {resolved.multiplicative_product_ratio.toFixed(4)}× ·{' '}
              {resolved.conservation_ok ? 'CONSERVED ✓' : 'DRIFT'}
            </span>
          )}
        </div>
        {resolved?.target_node_id && (
          <span className="ck-mono" style={{ fontSize: 11, color: '#475569' }}>
            Target: <strong>{resolved.target_node_id}</strong> (
            {resolved.is_baseline_hold
              ? 'Baseline Hold · 0 hops'
              : `${steps.length} ${steps.length === 1 ? 'hop' : 'hops'} · ${fmtSigned(resolved.total_gain_pct, 2, '%')}`}
            )
          </span>
        )}
      </div>

      {/* UPPER HALF: Native <svg> Step Waterfall Chart */}
      {!waterfallGeom ? (
        <div
          style={{ padding: '18px 12px', fontSize: 12, color: '#64748b', background: '#f8fafc', borderRadius: 8 }}
          data-testid="gain-waterfall-empty"
        >
          No measured Spark RSI lineage trajectory recorded yet — waterfall activates automatically once{' '}
          <code>baseline_9048bad8d</code> or wave candidates report measured <code>tok/s</code>.
        </div>
      ) : (
        <div style={{ overflowX: 'auto', marginBottom: 12 }}>
          <svg
            viewBox={`0 0 ${waterfallGeom.width} ${waterfallGeom.height}`}
            width="100%"
            style={{ minWidth: 580, maxHeight: 260 }}
            aria-label="Winning lineage step waterfall"
            data-testid="gain-waterfall-svg"
          >
            {waterfallGeom.yTicks.map((t, idx) => (
              <g key={`wf-yt-${idx}`}>
                <line
                  x1={waterfallGeom.padLeft}
                  y1={t.y}
                  x2={waterfallGeom.width - waterfallGeom.padRight}
                  y2={t.y}
                  stroke={idx === waterfallGeom.yTicks.length - 1 ? '#94a3b8' : '#e2e8f0'}
                  strokeWidth={idx === waterfallGeom.yTicks.length - 1 ? 1.3 : 0.9}
                />
                <text
                  x={waterfallGeom.padLeft - 8}
                  y={t.y + 4}
                  textAnchor="end"
                  fill="#475569"
                  fontSize="11"
                  fontFamily="SF Mono,Menlo,monospace"
                >
                  {t.val.toFixed(1)}
                </text>
              </g>
            ))}

            <line
              x1={waterfallGeom.padLeft}
              y1={waterfallGeom.padTop}
              x2={waterfallGeom.padLeft}
              y2={waterfallGeom.yBottom}
              stroke="#64748b"
              strokeWidth="1.2"
            />

            {waterfallGeom.columns.map((col, idx) => {
              const prev = idx > 0 ? waterfallGeom.columns[idx - 1] : null;
              return (
                <g
                  key={col.key}
                  style={{ cursor: col.nodeId && onInspectNode ? 'pointer' : 'default' }}
                  onClick={() => {
                    if (col.nodeId && onInspectNode) onInspectNode(col.nodeId);
                  }}
                  data-testid={`waterfall-col-${col.key}`}
                >
                  {prev && col.connectorFromY !== null && (
                    <line
                      x1={prev.barX + waterfallGeom.barW}
                      y1={col.connectorFromY}
                      x2={col.barX}
                      y2={col.connectorFromY}
                      stroke="#64748b"
                      strokeWidth="1.1"
                      strokeDasharray="3,2.5"
                    />
                  )}
                  <rect
                    x={col.barX}
                    y={col.yTop}
                    width={waterfallGeom.barW}
                    height={Math.max(3, col.yBot - col.yTop)}
                    rx="3"
                    fill={col.fill}
                    stroke={col.stroke}
                    strokeWidth="1.6"
                  />
                  <text
                    x={col.xCenter}
                    y={Math.max(13, col.yTop - 6)}
                    textAnchor="middle"
                    fill={col.stroke}
                    fontSize="10.5"
                    fontWeight="750"
                    fontFamily="SF Mono,Menlo,monospace"
                  >
                    {col.titleTop}
                  </text>
                  <text
                    x={col.xCenter}
                    y={waterfallGeom.yBottom + 16}
                    textAnchor="middle"
                    fill="#0f172a"
                    fontSize="10.5"
                    fontWeight="700"
                  >
                    {col.bottomLabel}
                  </text>
                  <text
                    x={col.xCenter}
                    y={waterfallGeom.yBottom + 30}
                    textAnchor="middle"
                    fill="#64748b"
                    fontSize="9.6"
                    fontFamily="SF Mono,Menlo,monospace"
                  >
                    {col.subLabel}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      )}

      {/* LOWER HALF A: Capsule Net Contribution Stacked Bar */}
      {positiveCapsuleShares.length > 0 && (
        <div style={{ marginBottom: 14 }} data-testid="gain-capsule-stacked-bar">
          <div style={{ fontSize: 11, fontWeight: 700, color: '#334155', marginBottom: 5 }}>
            Winning Path Net Gain Share by Capsule
          </div>
          <div
            style={{
              display: 'flex',
              height: 14,
              borderRadius: 6,
              overflow: 'hidden',
              border: '1px solid #cbd5e1',
              background: '#f1f5f9',
            }}
          >
            {positiveCapsuleShares.map((item) => (
              <div
                key={item.capsuleId}
                style={{
                  width: `${item.sharePct}%`,
                  background: item.color,
                }}
                title={`${item.capsuleId}: ${fmtSigned(item.deltaTokS, 2, ' tok/s')} (${item.sharePct.toFixed(1)}%)`}
              />
            ))}
          </div>
          <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginTop: 6, fontSize: 11 }}>
            {positiveCapsuleShares.map((item) => (
              <span key={item.capsuleId} className="ck-mono" style={{ color: '#0f172a' }}>
                <span style={{ color: item.color, fontWeight: 900 }}>■</span> {item.shortName}:{' '}
                <strong>{fmtSigned(item.deltaTokS, 2, ' tok/s')}</strong> ({item.sharePct.toFixed(1)}% · {item.hops}{' '}
                {item.hops === 1 ? 'hop' : 'hops'})
              </span>
            ))}
          </div>
        </div>
      )}

      {/* LOWER HALF B: Hop-by-Hop Attribution Table (Click Any Row -> LineageInspectorModal) */}
      <div style={{ fontSize: 11.2, fontWeight: 750, color: '#0f172a', marginBottom: 6 }}>
        Step-by-Step Lineage Attribution Ledger (Click Any Row to Open SHA-256 Lineage Inspector)
      </div>
      <div style={{ overflowX: 'auto', marginBottom: 14 }}>
        <table className="ck-table" data-testid="gain-step-attribution-table">
          <thead>
            <tr>
              <th>Step</th>
              <th>Parent → Node</th>
              <th>Wave</th>
              <th>Capsule</th>
              <th>tok/s (Parent → Child)</th>
              <th>Δ tok/s</th>
              <th>Step ×</th>
              <th>Gain Share %</th>
              <th>Δ TPOT / TTFT ms</th>
              <th>GSM8K (Δpp) / PPL</th>
              <th>Diff &amp; ELF SHA-256</th>
            </tr>
          </thead>
          <tbody>
            {steps.length === 0 ? (
              <tr>
                <td colSpan={11} style={{ textAlign: 'center', color: '#64748b', padding: 12 }}>
                  {resolved?.is_baseline_hold
                    ? 'Active node is Baseline 9048bad8d (0 evolutionary hops).'
                    : 'No multi-hop lineage steps recorded yet.'}
                </td>
              </tr>
            ) : (
              steps.map((st) => {
                const gsmTxt = (() => {
                  const rawAcc = st.gsm8k_accuracy;
                  const accPct =
                    typeof rawAcc === 'number' && Number.isFinite(rawAcc)
                      ? rawAcc <= 1
                        ? rawAcc * 100
                        : rawAcc
                      : null;
                  const parts: string[] = [];
                  if (accPct !== null) {
                    const drop =
                      typeof st.gsm8k_drop_pp === 'number' && Number.isFinite(st.gsm8k_drop_pp)
                        ? ` (${-st.gsm8k_drop_pp >= 0 ? '+' : ''}${(-st.gsm8k_drop_pp).toFixed(2)}pp)`
                        : '';
                    parts.push(`${accPct.toFixed(1)}%${drop}`);
                  }
                  if (typeof st.ppl === 'number' && Number.isFinite(st.ppl)) {
                    parts.push(`PPL ${st.ppl.toFixed(3)}`);
                  }
                  return parts.length > 0 ? parts.join(' · ') : '—';
                })();
                const latDelta = (() => {
                  const parts: string[] = [];
                  if (typeof st.delta_tpot_ms === 'number' && Number.isFinite(st.delta_tpot_ms)) {
                    parts.push(`TPOT ${fmtSigned(st.delta_tpot_ms, 2, 'ms')}`);
                  }
                  if (typeof st.delta_ttft_ms === 'number' && Number.isFinite(st.delta_ttft_ms)) {
                    parts.push(`TTFT ${fmtSigned(st.delta_ttft_ms, 1, 'ms')}`);
                  }
                  return parts.length > 0 ? parts.join(' / ') : '—';
                })();
                return (
                  <tr
                    key={`hop-${st.step_index}-${st.node_id}`}
                    className={st.is_regression_step ? 'blocked-row' : 'winner-row'}
                    style={{ cursor: onInspectNode ? 'pointer' : 'default' }}
                    onClick={() => onInspectNode?.(st.node_id)}
                    data-testid={`gain-step-row-${st.node_id}`}
                  >
                    <td className="ck-mono">#{st.step_index}</td>
                    <td className="ck-mono">
                      {shortSha(st.parent_id, 14)} → <strong>{shortSha(st.node_id, 16)}</strong>
                    </td>
                    <td className="ck-mono">{st.wave_id || '—'}</td>
                    <td className="ck-mono">{shortCapsuleLabel(st.capsule_id)}</td>
                    <td className="ck-mono">
                      {st.parent_tok_s.toFixed(2)} → <strong>{st.child_tok_s.toFixed(2)}</strong>
                    </td>
                    <td
                      className="ck-mono"
                      style={{
                        fontWeight: 750,
                        color: st.delta_tok_s < 0 ? '#d97706' : '#059669',
                      }}
                    >
                      {fmtSigned(st.delta_tok_s, 2)}
                    </td>
                    <td className="ck-mono">{st.step_ratio.toFixed(4)}×</td>
                    <td className="ck-mono">
                      {st.share_pct !== null && Number.isFinite(st.share_pct) ? `${st.share_pct.toFixed(1)}%` : '—'}
                    </td>
                    <td className="ck-mono">{latDelta}</td>
                    <td className="ck-mono">{gsmTxt}</td>
                    <td className="ck-mono">
                      {shortSha(st.diff_sha256, 8)} / {shortSha(st.binary_sha256, 8)}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* LOWER HALF C: Full-Campaign Per-Capsule Exploration Efficiency Ledger */}
      {rollup.length > 0 && (
        <div>
          <div style={{ fontSize: 11.2, fontWeight: 750, color: '#0f172a', marginBottom: 6 }}>
            Capsule Exploration Efficiency &amp; Funnel Rollup (Slots → L1 Build → L2 Screen → L3 Oracle)
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table className="ck-table" data-testid="gain-capsule-efficiency-table">
              <thead>
                <tr>
                  <th>Capsule ID</th>
                  <th>Funnel (Slots → L1 → L2 → L3)</th>
                  <th>Winning Hops / Net Δtok/s</th>
                  <th>Max Step Δtok/s</th>
                  <th>Mean Step Δtok/s</th>
                  <th>Intercepted Regressions</th>
                  <th>Linked Tactics</th>
                </tr>
              </thead>
              <tbody>
                {rollup.map((row) => (
                  <tr key={row.capsule_id}>
                    <td className="ck-mono">{row.capsule_id}</td>
                    <td className="ck-mono">
                      {row.dispatched_slots} → {row.l1_passed} → {row.l2_passed} → <strong>{row.l3_passed}</strong>
                    </td>
                    <td className="ck-mono">
                      {row.winning_path_hops} ({fmtSigned(row.winning_path_delta_tok_s, 2, ' tok/s')} ·{' '}
                      {fmtNum(row.winning_path_share_pct, 1, '%')})
                    </td>
                    <td className="ck-mono">{fmtSigned(row.max_step_delta_tok_s, 2)}</td>
                    <td className="ck-mono">{fmtSigned(row.mean_step_delta_tok_s, 2)}</td>
                    <td className="ck-mono">{row.intercepted_regressions}</td>
                    <td className="ck-mono">
                      {row.linked_tactic_ids.length > 0 ? row.linked_tactic_ids.slice(0, 3).join(', ') : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
