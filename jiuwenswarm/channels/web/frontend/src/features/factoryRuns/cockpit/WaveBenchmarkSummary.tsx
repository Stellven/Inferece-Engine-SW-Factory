import { cockpitApi, type CdrWaveSummary } from './cockpitApi';

const rate = (value: number | null | undefined) =>
  typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(2)} tok/s` : 'Unavailable';

const secondsLabel = (value: number | null | undefined) =>
  typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(2)} s` : '—';

/** Only the selected wave's verified Lab report and winner's own trace. */
export function WaveBenchmarkSummary({ wave }: { wave: CdrWaveSummary | null }) {
  if (!wave?.sweep || !wave.best_candidate_id) return null;
  const { sweep } = wave;
  const winner = (wave.candidates ?? []).find(
    (row) => row.id === wave.best_candidate_id && row.eligible && (row.parity === true || row.l3_verdict === 'L3_PASS'),
  );
  if (!winner) return null;
  const profile = winner.kernel_profile;
  const timings = profile?.source === 'nsys' && Array.isArray(profile.top_kernels) ? profile.top_kernels : [];
  const reportSha = typeof sweep.report_sha256 === 'string' ? sweep.report_sha256 : '';
  const metrics = [
    ['Stock', rate(wave.stock_baseline_decode)],
    ['Winner', rate(winner.decode_tok_s)],
    ['Paired Lab', secondsLabel(sweep.elapsed_s)],
    ['Whole wave', secondsLabel(sweep.wave_elapsed_s)],
    ['Measured / requested', `${sweep.measured ?? 0} / ${sweep.requested ?? 0}`],
    ['Tier 1 exact / measured', `${sweep.exact ?? 0} / ${sweep.measured ?? 0}`],
    ['Tier 2 certified', String(sweep.certified ?? 0)],
  ];
  return (
    <section className="ck-card" data-testid="paired-lab-summary" aria-label="Paired Lab measurements">
      <div className="ck-card-title" style={{ flexWrap: 'wrap', gap: 6 }}>
        <span>Dual-GPU measurements · {sweep.resident ? 'Resident' : 'Cold start'}</span>
        <a className="ck-src-btn ck-src-btn-l2" title={reportSha}
          href={cockpitApi.waveArtifactUrl(wave.wave_id, 'lab-report.json')} target="_blank" rel="noreferrer">
          lab-report.json{reportSha ? ` · ${reportSha.slice(0, 12)}` : ''}
        </a>
      </div>
      <div className="ck-muted ck-mono" style={{ overflowWrap: 'anywhere' }}>{winner.id} · {winner.quant}</div>
      <dl style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(138px, 1fr))', gap: 10 }}>
        {metrics.map(([label, value]) => (
          <div key={label}>
            <dt className="ck-muted">{label}</dt>
            <dd className="ck-mono" style={{ margin: '3px 0', fontWeight: 650 }}>{value}</dd>
          </div>
        ))}
      </dl>
      {sweep.profiling && !profile && <p className="ck-muted">No verified Nsight trace for this winner.</p>}
      {profile && (
        <div data-testid="paired-lab-profiling">
          {timings.length > 0 ? (
            <>
              <strong>Nsight Systems · winner decode</strong>
              {timings.slice(0, 3).map((row) => (
                <div key={row.name} className="ck-mono" style={{ display: 'flex', gap: 12, marginTop: 4 }}>
                  <span title={row.name} style={{ flex: 1, overflow: 'hidden', whiteSpace: 'nowrap', textOverflow: 'ellipsis' }}>
                    {row.name}
                  </span>
                  <span>{typeof row.us_per_tok === 'number' && Number.isFinite(row.us_per_tok) ? `${row.us_per_tok.toFixed(2)} µs/token · ` : ''}{typeof row.pct_of_decode === 'number' && Number.isFinite(row.pct_of_decode) ? `${row.pct_of_decode.toFixed(1)}%` : '—'}</span>
                </div>
              ))}
            </>
          ) : <span>Nsight Systems timings unavailable · {String(profile.timing_reason ?? profile.status ?? 'unknown').replaceAll('_', ' ')}</span>}
          {profile.counters !== 'not_requested' && (
            <p className="ck-muted" data-testid="paired-lab-counters">
              {profile.counter_reason === 'counter_permission_denied'
                ? 'Nsight Compute counters unavailable. The GPU driver restricts access to administrators.'
                : `Nsight Compute counters · ${String(profile.counters ?? 'unknown')}${profile.counter_reason ? ' · ' + String(profile.counter_reason).replaceAll('_', ' ') : ''}`}
            </p>
          )}
        </div>
      )}
    </section>
  );
}
