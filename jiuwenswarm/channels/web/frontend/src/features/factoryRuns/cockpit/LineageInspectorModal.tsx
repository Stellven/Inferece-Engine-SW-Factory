import type { CockpitLineage } from './cockpitApi';
import { safeIsoTimestamp } from './CockpitErrorBoundary';
import { shortSha, type CockpitLoopTab } from './cockpitModel';

interface LineageInspectorModalProps {
  lineage: CockpitLineage | null;
  query: string;
  open: boolean;
  onClose: () => void;
  onNavigate: (tab: CockpitLoopTab, sub?: string) => void;
}

export function LineageInspectorModal({
  lineage,
  query,
  open,
  onClose,
  onNavigate,
}: LineageInspectorModalProps) {
  if (!open || !lineage) return null;

  const primaryDelivery = lineage.deliveries?.[0] ?? null;
  const primaryLab = (lineage.lab_requests?.[0] ?? null) as Record<string, unknown> | null;
  const primaryHandoff = (lineage.rsi_handoffs?.[0] ?? null) as Record<string, unknown> | null;
  const primaryDiag = (lineage.diagnoses?.[0] ?? null) as Record<string, unknown> | null;
  const sparkNode = (lineage.spark_rsi_node ?? null) as Record<string, unknown> | null;
  const hasFutureLinks =
    (lineage.future_links?.child_intent_ids?.length ?? 0) > 0 ||
    (lineage.future_links?.admitted_cc_versions?.length ?? 0) > 0;

  return (
    <div
      className="ck-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Cross-Loop Lineage Inspector"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      data-testid="cockpit-lineage-modal"
    >
      <div className="ck-modal-card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12, marginBottom: 12 }}>
          <div>
            <div style={{ fontSize: 10.5, fontWeight: 800, color: '#2563eb', letterSpacing: '0.08em', textTransform: 'uppercase' }}>
              CROSS-LOOP SHA-256 LINEAGE INSPECTOR · {lineage.schema}
            </div>
            <h2 className="ck-mono" style={{ fontSize: 17, marginTop: 3, margin: 0 }}>
              {lineage.lineage_id}
            </h2>
            {query.trim() && (
              <div style={{ fontSize: 11, color: '#64748b', marginTop: 2 }}>
                Matched query: <code className="ck-mono">{query.trim()}</code> · {lineage.anchors?.length ?? 0} cryptographic anchors indexed
              </div>
            )}
          </div>
          <button type="button" className="ck-btn ck-btn-ghost" onClick={onClose}>
            ✕ Close
          </button>
        </div>

        {/* 3-Loop Anchor Chain */}
        <div className="ck-grid-3" style={{ marginBottom: 12 }}>
          <div className="ck-card" style={{ borderTop: '3px solid #2563eb', padding: '10px 12px' }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: '#1d4ed8', marginBottom: 6 }}>LOOP 1 · SOFTWARE FACTORY</div>
            <div className="ck-kv-row">
              <span>Intent</span>
              <span className="ck-mono" style={{ fontSize: 11 }}>{lineage.intent_run_id ?? '—'}</span>
            </div>
            <div className="ck-kv-row">
              <span>Planner</span>
              <span className="ck-mono" style={{ fontSize: 11 }}>{lineage.plan_id ?? '—'}</span>
            </div>
            <div className="ck-kv-row">
              <span>Scheduler</span>
              <span className="ck-mono" style={{ fontSize: 11 }}>{lineage.scheduler_run_id ?? '—'}</span>
            </div>
            <div className="ck-kv-row">
              <span>Release</span>
              <span className="ck-mono" style={{ fontSize: 11 }}>{shortSha(primaryDelivery?.release_digest, 14)}</span>
            </div>
            <button
              type="button"
              className="ck-btn ck-btn-ghost"
              style={{ width: '100%', marginTop: 8, padding: '5px 8px', fontSize: 11 }}
              onClick={() => {
                onNavigate('factory', 'summary');
                onClose();
              }}
            >
              Jump to Software Factory →
            </button>
          </div>

          <div className="ck-card" style={{ borderTop: '3px solid #059669', padding: '10px 12px' }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: '#047857', marginBottom: 6 }}>LOOP 2 · LAB VERIFICATION</div>
            <div className="ck-kv-row">
              <span>Lab Request</span>
              <span className="ck-mono" style={{ fontSize: 11 }}>
                {String(primaryLab?.request_id ?? primaryDelivery?.lab_request_id ?? '—')}
              </span>
            </div>
            <div className="ck-kv-row">
              <span>Outcome</span>
              <span className="ck-mono" style={{ fontSize: 11 }}>
                {String(primaryLab?.outcome ?? primaryLab?.state ?? primaryDelivery?.lab_state ?? '—')}
              </span>
            </div>
            <div className="ck-kv-row">
              <span>Report SHA</span>
              <span className="ck-mono" style={{ fontSize: 11 }}>
                {shortSha(String(primaryLab?.report_sha256 ?? primaryDelivery?.report_sha256 ?? ''), 14)}
              </span>
            </div>
            <div className="ck-kv-row">
              <span>Target</span>
              <span className="ck-mono" style={{ fontSize: 11 }}>
                {String(primaryLab?.target_id ?? primaryLab?.accepted_by ?? 'unadvertised')}
              </span>
            </div>
            <button
              type="button"
              className="ck-btn ck-btn-ghost"
              style={{ width: '100%', marginTop: 8, padding: '5px 8px', fontSize: 11 }}
              onClick={() => {
                onNavigate('lab', 'split');
                onClose();
              }}
            >
              Jump to Lab Workbench →
            </button>
          </div>

          <div className="ck-card" style={{ borderTop: '3px solid #7c3aed', padding: '10px 12px' }}>
            <div style={{ fontSize: 11, fontWeight: 800, color: '#6d28d9', marginBottom: 6 }}>LOOP 3 · SPARK RSI EVOLUTION</div>
            <div className="ck-kv-row">
              <span>L3 Receipt</span>
              <span className="ck-mono" style={{ fontSize: 11 }}>
                {shortSha(
                  String(
                    sparkNode?.receipt_sha256 ??
                      primaryHandoff?.receipt_sha256 ??
                      primaryHandoff?.receiptSha256 ??
                      '',
                  ),
                  14,
                )}
              </span>
            </div>
            <div className="ck-kv-row">
              <span>Diff / ELF</span>
              <span className="ck-mono" style={{ fontSize: 11 }}>
                {sparkNode
                  ? `${shortSha(String(sparkNode.diff_sha256 ?? ''), 8)} / ${shortSha(String(sparkNode.binary_sha256 ?? ''), 8)}`
                  : String(primaryDiag?.diagnosis_key ?? primaryDiag?.key ?? ((lineage.diagnoses?.length ?? 0) > 0 ? 'linked' : 'none'))}
              </span>
            </div>
            <div className="ck-kv-row">
              <span>Parent / Verdict</span>
              {sparkNode ? (
                <span className="ck-mono" style={{ fontSize: 10.5 }}>
                  {String(sparkNode.parent_id ?? 'root')} → {String(sparkNode.verdict ?? '—')}
                </span>
              ) : hasFutureLinks ? (
                <span className="ck-pill ck-pill-l2" style={{ fontSize: 9.5 }}>Linked</span>
              ) : (
                <span className="ck-pill ck-pill-l2" style={{ fontSize: 9.5 }}>Outbox Live</span>
              )}
            </div>
            <button
              type="button"
              className="ck-btn ck-btn-ghost"
              style={{ width: '100%', marginTop: 8, padding: '5px 8px', fontSize: 11 }}
              onClick={() => {
                onNavigate('rsi');
                onClose();
              }}
            >
              Jump to Spark RSI Blackboard →
            </button>
          </div>
        </div>

        {/* Chronological Cross-Loop Event Timeline */}
        <div style={{ fontSize: 11.5, fontWeight: 750, color: '#0f172a', marginBottom: 6 }}>
          Chronological Cross-Loop Audit Timeline ({lineage.timeline?.length ?? 0} events)
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 240, overflowY: 'auto' }}>
          {(lineage.timeline?.length ?? 0) === 0 ? (
            <div style={{ fontSize: 11.5, color: '#64748b', padding: 10 }}>
              No timestamped events recorded on this lineage chain yet.
            </div>
          ) : (
            (lineage.timeline ?? []).map((ev, idx) => {
              const loopName = String(ev?.loop ?? 'event');
              const badgeStyle =
                loopName === 'factory'
                  ? { background: '#eff6ff', color: '#1d4ed8' }
                  : loopName === 'lab'
                    ? { background: '#ecfdf5', color: '#047857' }
                    : { background: '#f5f3ff', color: '#6d28d9' };
              const tsIso = ev?.timestamp ? safeIsoTimestamp(ev.timestamp, '') : '';
              return (
                <div key={`${loopName}-${ev?.stage ?? 'stage'}-${idx}`} className="ck-timeline-item">
                  <span className="ck-lin-badge" style={badgeStyle}>
                    {loopName.toUpperCase()}
                  </span>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ fontWeight: 700, color: '#0f172a' }}>
                      {ev?.event ?? 'event'}{' '}
                      {ev?.ref_id && (
                        <span className="ck-mono" style={{ fontWeight: 500, color: '#475569', fontSize: 10.5 }}>
                          · {shortSha(ev.ref_id, 22)}
                        </span>
                      )}
                    </div>
                    <div className="ck-mono" style={{ fontSize: 10, color: '#64748b' }}>
                      stage: {ev?.stage ?? '—'}
                      {tsIso ? ` · ${tsIso}` : ''}
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
