import { useEffect, useMemo, useState } from 'react';
import { FileText } from 'lucide-react';
import {
  cockpitApi,
  type BenchmarkDimensionKey,
  type BenchmarkProvenance,
  type CockpitModelCatalogPayload,
  type CockpitSnapshot,
  type LiveBenchmarkPoint,
} from './cockpitApi';
import {
  ANY_MODEL_SCOPE,
  HARDWARE_MODEL_PROFILES,
  ROOFLINE_STRATUM_META,
  activeContinuousCampaign,
  availableModelsForHardwareProfile,
  benchmarkSourceLabel,
  benchmarkWaveLabel,
  bestWaveBenchmark,
  buildNaturalBenchmarkPoints,
  computeTightLinearDomain,
  defaultModelForHardwareProfile,
  formatRooflineSubstitution,
  matchesBenchmarkScope,
  resolveHardwareModelProfile,
  scopedLabSeries,
  scopedWaveCandidates,
  selectDefaultRightChartMode,
  shortSha,
  type CockpitArtifactKind,
  type HardwareProfileId,
  type NaturalBenchmarkPoint,
  type NaturalRightChartMetric,
  type NaturalThroughputMetric,
  type ResolvedHardwareContext,
  type RooflineStratum,
} from './cockpitModel';
import {
  REPO_FACTORY_ROOFLINE_SPEC,
  REPO_FACTORY_ROOFLINE_TOK_S,
  computeRepoFactoryBenchmark,
  type TrackBRun,
} from './trackB/trackBApi';
import { CdrMatrixInspectorPanel } from './CdrMatrixInspectorPanel';
import { CdrWaveCarryoverPanel } from './CdrWaveCarryoverPanel';
import { CockpitErrorBoundary } from './CockpitErrorBoundary';
import { GainContributionBreakdownPanel } from './GainContributionBreakdownPanel';
import { HillClimbTrajectoryPanel } from './HillClimbTrajectoryPanel';
import { KernelProfileCard } from './KernelProfileCard';

export type BenchmarkFocusDim = 'all' | BenchmarkDimensionKey | 'repo_factory' | 'q4_k_m' | 'q2_k' | RooflineStratum;

interface LiveBenchmarkingPageProps {
  snapshot: CockpitSnapshot | null;
  focusDim: BenchmarkFocusDim;
  resolvedHw: ResolvedHardwareContext;
  onChangeProfile: (profile: HardwareProfileId) => void;
  selectedCycleIndex: number | null;
  trackBRuns?: TrackBRun[];
  trackBOnline?: boolean;
  trackBApiBase?: string;
  onChangeFocusDim: (dim: BenchmarkFocusDim) => void;
  onSelectCycle: (seriesIdx: number) => void;
  onOpenArtifact: (kind: CockpitArtifactKind, point?: LiveBenchmarkPoint) => void;
  onInspectLineage?: (refId: string) => void;
  onOpenTrackB?: () => void;
  onOpenWaveIntake?: () => void;
}

const CORE_DERIVE_DIMS: Array<'decode' | 'ttft'> = ['decode', 'ttft'];

function measuredSources(sources: Array<BenchmarkProvenance | undefined>): string {
  return [...new Set(sources.filter(Boolean).map(benchmarkSourceLabel))].join(' / ');
}

function fmtClean(value: number | null | undefined, digits = 2, suffix = ''): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return `${value.toFixed(digits)}${suffix}`;
}

export function LiveBenchmarkingPage({
  snapshot,
  focusDim,
  resolvedHw,
  onChangeProfile,
  selectedCycleIndex,
  trackBRuns = [],
  trackBOnline = false,
  trackBApiBase,
  onChangeFocusDim,
  onSelectCycle,
  onOpenArtifact,
  onInspectLineage,
  onOpenTrackB,
  onOpenWaveIntake,
}: LiveBenchmarkingPageProps) {
  const [expandedRoofline, setExpandedRoofline] = useState<Record<'decode' | 'ttft' | 'repo_factory', boolean>>({
    decode: false,
    ttft: false,
    repo_factory: false,
  });
  const [showRefCeilingNote, setShowRefCeilingNote] = useState<boolean>(false);
  const [leftMetric, setLeftMetric] = useState<NaturalThroughputMetric>('decode_tok_s');
  const [rightMetricOverride, setRightMetricOverride] = useState<NaturalRightChartMetric | null>(null);
  const [hoveredNodeKey, setHoveredNodeKey] = useState<string | null>(null);
  const [selectedWaterfallNodeId, setSelectedWaterfallNodeId] = useState<string | null>(null);
  const [modelCatalog, setModelCatalog] = useState<CockpitModelCatalogPayload | null>(null);
  const [modelSelectionByProfile, setModelSelectionByProfile] = useState<
    Partial<Record<HardwareProfileId, string>>
  >({});

  const baseProfileId = resolvedHw.profile.id;
  const requestedModel = modelSelectionByProfile[baseProfileId] ?? null;

  useEffect(() => {
    const ctrl = new AbortController();
    cockpitApi
      .getModels(ctrl.signal)
      .then((data) => {
        if (!ctrl.signal.aborted) setModelCatalog(data);
      })
      .catch(() => {});
    return () => ctrl.abort();
  }, []);

  const activeProfile = useMemo(
    () =>
      resolveHardwareModelProfile(baseProfileId, {
        model: requestedModel ?? resolvedHw.profile.model,
        catalog: modelCatalog,
      }),
    [baseProfileId, modelCatalog, requestedModel, resolvedHw.profile.model],
  );

  const availableModels = useMemo(() => {
    const list = availableModelsForHardwareProfile(snapshot, activeProfile.id, modelCatalog);
    if (
      activeProfile.model !== ANY_MODEL_SCOPE &&
      !list.some((name) => name.toLowerCase() === activeProfile.model.toLowerCase())
    ) {
      return [activeProfile.model, ...list];
    }
    return list;
  }, [activeProfile.id, activeProfile.model, modelCatalog, snapshot]);

  const activeCatalogModels = useMemo(() => {
    if (!modelCatalog?.models?.length) return [];
    return modelCatalog.models.filter((m) => {
      const targets = Array.isArray(m?.compatible_targets) ? m.compatible_targets : [];
      return targets.length === 0 || targets.includes(activeProfile.id);
    });
  }, [modelCatalog, activeProfile.id]);

  const isBluezoneSm89 = activeProfile.id === 'bluezone-sm89';
  const campaign = activeContinuousCampaign(snapshot);
  const continuousRunLabel = campaign
    ? `Running iter ${campaign.current_iteration}/${campaign.iterations_k}`
    : 'Start Continuous Run →';
  const kernelProfile = snapshot?.kernel_profile;
  const activeKernelProfile =
    kernelProfile && kernelProfile.provenance?.target_profile === activeProfile.id
      ? kernelProfile
      : undefined;

  const repoBench = useMemo(() => computeRepoFactoryBenchmark(trackBRuns), [trackBRuns]);
  const bench = snapshot?.live_benchmark;
  const series = useMemo(() => bench?.series ?? [], [bench?.series]);
  const cdrWaves = snapshot?.cdr_waves;
  const activeSeries = useMemo(
    () => scopedLabSeries(snapshot, isBluezoneSm89 ? activeProfile : HARDWARE_MODEL_PROFILES['spark-gb10']),
    [snapshot, isBluezoneSm89, activeProfile],
  );

  const naturalData = useMemo(
    () => buildNaturalBenchmarkPoints(activeSeries, cdrWaves?.waves ?? [], activeProfile),
    [activeSeries, cdrWaves?.waves, activeProfile],
  );
  const naturalPoints = naturalData.points;
  const baselineTokS = naturalData.baselineTokS;

  const rightMetric: NaturalRightChartMetric =
    rightMetricOverride ?? selectDefaultRightChartMode(naturalPoints);

  const bestWaveCandidateRow = useMemo(() => {
    if (!isBluezoneSm89) return null;
    const allRows = (cdrWaves?.waves ?? []).flatMap((wave) =>
      scopedWaveCandidates(wave, activeProfile).map((cand) => ({ wave, cand })),
    );
    return bestWaveBenchmark(allRows, (r) => r.cand);
  }, [isBluezoneSm89, cdrWaves?.waves, activeProfile]);

  const activePoint: NaturalBenchmarkPoint | null = useMemo(() => {
    if (naturalPoints.length === 0) return null;
    if (selectedWaterfallNodeId) {
      const hit = naturalPoints.find((p) => p.nodeId === selectedWaterfallNodeId);
      if (hit) return hit;
    }
    if (selectedCycleIndex !== null && selectedCycleIndex >= 0 && selectedCycleIndex < series.length) {
      const targetPt = series[selectedCycleIndex];
      const hit = naturalPoints.find((p) => p.rawPoint === targetPt);
      if (hit) return hit;
    }
    return naturalPoints.find((p) => p.isChampion) ?? naturalPoints[naturalPoints.length - 1];
  }, [naturalPoints, selectedCycleIndex, selectedWaterfallNodeId, series]);

  const hoveredPoint = useMemo(
    () => (hoveredNodeKey ? naturalPoints.find((p) => p.key === hoveredNodeKey) ?? null : null),
    [hoveredNodeKey, naturalPoints],
  );

  const unknownScopeCount =
    series.filter((point) => point.measured && (!point.target_profile || !point.model)).length +
    (cdrWaves?.waves ?? []).filter((wave) => wave.target_profile === 'unknown' || wave.model === 'unknown').length;

  const toggleRooflineCalc = (key: 'decode' | 'ttft' | 'repo_factory') => {
    setExpandedRoofline((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  // Top 3 Scorecard values in natural physical units
  const primaryDecodeDisplay = activePoint ? `${activePoint.decodeTokS.toFixed(2)} tok/s` : '—';
  const primaryDecodeRatioText = activePoint?.speedupRatio
    ? `${activePoint.speedupRatio.toFixed(3)}× vs baseline`
    : activePoint?.isBaseline
      ? 'Baseline anchor'
      : 'awaiting run';
  const primaryDecodeBarPct = activePoint
    ? Math.min(100, (activePoint.decodeTokS / activeProfile.defaultDecodeCeilingTokS) * 100)
    : 0;

  const primaryLatencyDisplay =
    activePoint?.ttftMs !== null && activePoint?.ttftMs !== undefined
      ? `${activePoint.ttftMs.toFixed(2)} ms TTFT`
      : activePoint?.tpotMs !== null && activePoint?.tpotMs !== undefined
        ? `${activePoint.tpotMs.toFixed(2)} ms/tok TPOT`
        : '—';
  const primaryLatencySubText =
    activePoint?.ttftMs !== null && activePoint?.ttftMs !== undefined
      ? 'client stream first token'
      : activePoint?.tpotMs !== null && activePoint?.tpotMs !== undefined
        ? 'decode per-token latency'
        : 'No latency telemetry';

  // 4 Independent Promotion Gates (aligned with l3_verdict === 'L3_PASS' per Sec 3.1.3)
  const l3Passed =
    activePoint?.verdict === 'L3_PASS' ||
    activePoint?.rawWaveCandidate?.parity === true ||
    activePoint?.rawWaveCandidate?.l3_verdict === 'L3_PASS';
  const l3Failed =
    activePoint?.verdict === 'L3_FAIL' ||
    activePoint?.rawWaveCandidate?.parity === false ||
    activePoint?.rawWaveCandidate?.l3_verdict === 'L3_FAIL';
  const correctnessVerdict = l3Passed ? 'PASS' : l3Failed ? 'FAIL' : activePoint?.isBaseline ? 'BASELINE' : 'UNMEASURED';

  const qualityDisplay = (() => {
    if (!activePoint) return 'UNMEASURED';
    const parts: string[] = [];
    if (activePoint.gsm8kAccPct !== null) {
      const drop =
        activePoint.gsm8kDropPp !== null
          ? ` (${-activePoint.gsm8kDropPp >= 0 ? '+' : ''}${(-activePoint.gsm8kDropPp).toFixed(2)}pp)`
          : '';
      parts.push(`GSM8K ${activePoint.gsm8kAccPct.toFixed(1)}%${drop}`);
    }
    if (activePoint.ppl !== null) {
      parts.push(`PPL ${activePoint.ppl.toFixed(3)}`);
    }
    if (parts.length > 0) return parts.join(' · ');
    if (activePoint.verdict === 'L3_PASS') return 'L3_PASS';
    if (activePoint.rawWaveCandidate?.parity === true) return 'PARITY PASS';
    return activePoint.verdict;
  })();

  const memOverCap =
    activePoint?.peakMemMib !== null && activePoint?.peakMemMib !== undefined
      ? isBluezoneSm89
        ? activePoint.peakMemMib > activeProfile.memoryCapValue
        : activePoint.peakMemMib / 1024 > 108.0
      : false;
  const gate3Verdict = memOverCap
    ? 'FAIL'
    : activePoint && (activePoint.peakMemMib !== null || activePoint.latencyMs !== null)
      ? 'PASS'
      : 'UNMEASURED';

  const activeModelDisplay = activeProfile.model === ANY_MODEL_SCOPE ? 'All Models' : activeProfile.model;
  const profileHint = cdrWaves?.active_profile;
  const profileSource =
    profileHint && matchesBenchmarkScope(profileHint, activeProfile)
      ? profileHint.source
      : requestedModel !== null
        ? 'user_model_selector'
        : resolvedHw.detectedFrom;
  const profileWave = (cdrWaves?.waves ?? []).find((wave) => profileSource === `wave:${wave.wave_id}`);
  const profileReceipt = profileWave?.files?.includes('wave-handoff.json') ? 'wave-handoff.json' : undefined;

  const decodeSources = measuredSources(
    naturalPoints.map(
      (p) => p.rawPoint?.dimensions.decode.provenance ?? p.rawWaveCandidate?.benchmark_provenance,
    ),
  );

  // ==================== LEFT SVG GEOMETRY: NaturalThroughputChart ====================
  const chartBounds = { width: 520, height: 290, left: 62, right: 498, top: 24, bottom: 238 };
  const plotW = chartBounds.right - chartBounds.left;
  const plotH = chartBounds.bottom - chartBounds.top;

  const leftGeom = useMemo(() => {
    const getVal = (p: NaturalBenchmarkPoint): number | null => {
      if (leftMetric === 'prefill_tok_s') return p.prefillTokS;
      if (leftMetric === 'speedup_ratio') return p.speedupRatio;
      return p.decodeTokS;
    };
    const plotted = naturalPoints
      .map((pt, idx) => ({ pt, idx, val: getVal(pt) }))
      .filter((item): item is { pt: NaturalBenchmarkPoint; idx: number; val: number } => item.val !== null && item.val > 0);
    const baseAnchor =
      leftMetric === 'decode_tok_s'
        ? baselineTokS
        : leftMetric === 'speedup_ratio'
          ? 1.0
          : naturalPoints.find((p) => p.isBaseline)?.prefillTokS ?? null;
    const domain = computeTightLinearDomain(
      plotted.map((x) => x.val),
      baseAnchor !== null ? [baseAnchor] : [],
    );
    if (!domain || plotted.length === 0) return null;
    const span = domain.max - domain.min || 1;
    const toY = (v: number) => chartBounds.bottom - ((v - domain.min) / span) * plotH;
    const toX = (pos: number, total: number) =>
      total <= 1 ? chartBounds.left + plotW / 2 : chartBounds.left + (pos / (total - 1)) * plotW;

    const coords = plotted.map((item, pos) => ({
      ...item,
      x: toX(pos, plotted.length),
      y: toY(item.val),
    }));
    // Polyline connects Baseline + L3_PASS evolution trajectory
    const survivorCoords = coords.filter((c) => c.pt.isBaseline || c.pt.verdict === 'L3_PASS');
    const polylinePoints = (survivorCoords.length >= 2 ? survivorCoords : coords)
      .map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`)
      .join(' ');
    const baseLineY = baseAnchor !== null && baseAnchor >= domain.min && baseAnchor <= domain.max ? toY(baseAnchor) : null;

    return { domain, coords, polylinePoints, baseLineY, baseAnchor, toY };
  }, [baselineTokS, chartBounds.bottom, chartBounds.left, leftMetric, naturalPoints, plotH, plotW]);

  // ==================== RIGHT SVG GEOMETRY: NaturalLatencyQualityChart ====================
  const rightGeom = useMemo(() => {
    const usingStreamTtft = naturalPoints.some((p) => p.ttftMs !== null);
    const getVal = (p: NaturalBenchmarkPoint): number | null => {
      if (rightMetric === 'latency_ms') {
        return usingStreamTtft ? p.ttftMs ?? p.tpotMs : p.tpotMs ?? p.ttftMs;
      }
      if (rightMetric === 'quality') {
        return p.gsm8kAccPct ?? (p.ppl !== null ? p.ppl : null);
      }
      return p.peakMemMib;
    };
    const qualityUsesPplOnly =
      rightMetric === 'quality' && !naturalPoints.some((p) => p.gsm8kAccPct !== null) && naturalPoints.some((p) => p.ppl !== null);
    const unitLabel =
      rightMetric === 'latency_ms'
        ? usingStreamTtft
          ? 'Client TTFT (ms · lower is better)'
          : 'Decode TPOT (ms/tok · lower is better)'
        : rightMetric === 'quality'
          ? qualityUsesPplOnly
            ? 'Perplexity (PPL · lower is better)'
            : 'GSM8K Accuracy (% · n=368)'
          : 'Peak Memory (MiB)';

    const plotted = naturalPoints
      .map((pt, idx) => ({ pt, idx, val: getVal(pt) }))
      .filter((item): item is { pt: NaturalBenchmarkPoint; idx: number; val: number } => item.val !== null && item.val > 0);
    const domain = computeTightLinearDomain(plotted.map((x) => x.val));
    if (!domain || plotted.length === 0) return { empty: true as const, unitLabel };

    const span = domain.max - domain.min || 1;
    const toY = (v: number) => chartBounds.bottom - ((v - domain.min) / span) * plotH;
    const toX = (pos: number, total: number) =>
      total <= 1 ? chartBounds.left + plotW / 2 : chartBounds.left + (pos / (total - 1)) * plotW;

    const coords = plotted.map((item, pos) => ({
      ...item,
      x: toX(pos, plotted.length),
      y: toY(item.val),
    }));
    const polylinePoints = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(' ');
    return { empty: false as const, domain, coords, polylinePoints, unitLabel, toY };
  }, [chartBounds.bottom, chartBounds.left, naturalPoints, plotH, plotW, rightMetric]);

  const handleSelectPoint = (pt: NaturalBenchmarkPoint) => {
    setSelectedWaterfallNodeId(pt.nodeId);
    if (pt.rawPoint) {
      const idx = series.indexOf(pt.rawPoint);
      if (idx >= 0) onSelectCycle(idx);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }} data-testid="cockpit-live-benchmarking">
      {/* Hardware & Model Profile Bar */}
      <div className="ck-guard-strip" data-testid="hardware-profile-bar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <strong style={{ fontSize: 10.8, letterSpacing: '0.03em', color: '#0f172a', textTransform: 'uppercase' }}>
            Active Hardware &amp; Model Profile:
          </strong>
          {(['bluezone-sm89', 'spark-gb10'] as const).map((pid) => {
            const prof = HARDWARE_MODEL_PROFILES[pid];
            const isActive = activeProfile.id === pid;
            const hasData = pid === 'bluezone-sm89' ? resolvedHw.hasBluezoneWaves : resolvedHw.hasSparkSeries;
            const modelText = isActive ? activeModelDisplay : defaultModelForHardwareProfile(snapshot, pid);
            return (
              <button
                key={pid}
                type="button"
                className={`ck-sub-btn ${isActive ? 'on-l1' : ''}`}
                style={{ fontSize: 10.8, padding: '3px 10px' }}
                onClick={() => {
                  setSelectedWaterfallNodeId(null);
                  onChangeProfile(pid);
                }}
                aria-pressed={isActive}
                data-testid={`factory-runs-benchmark-profile-${pid}`}
              >
                {prof.shortName} · {modelText}
                {hasData ? ' ●' : ''}
              </button>
            );
          })}
          <select
            aria-label="Benchmark model scope"
            className="ck-sub-btn ck-mono"
            style={{ fontSize: 10.6, padding: '3px 8px', maxWidth: 220 }}
            value={activeProfile.model}
            onChange={(event) => {
              const nextModel = event.target.value;
              setModelSelectionByProfile((prev) => ({
                ...prev,
                [activeProfile.id]: nextModel,
              }));
            }}
            data-testid="factory-runs-benchmark-model-select"
          >
            <option value={ANY_MODEL_SCOPE}>All models</option>
            {availableModels.map((modelName) => (
              <option key={modelName} value={modelName}>
                {modelName}
              </option>
            ))}
          </select>
          {activeCatalogModels.length > 0 && (
            <span
              className="ck-pill ck-pill-l2 ck-mono"
              style={{ fontSize: 10 }}
              data-testid="hardware-profile-catalog-models"
            >
              Catalog ({activeCatalogModels.length}): {activeCatalogModels.slice(0, 3).map((m) => m.label).join(' · ')}
            </span>
          )}
          {profileWave && profileReceipt ? (
            <a
              className="ck-pill ck-pill-muted ck-mono"
              data-testid="factory-runs-hardware-profile-source"
              href={cockpitApi.waveArtifactUrl(profileWave.wave_id, profileReceipt)}
              target="_blank"
              rel="noreferrer"
            >
              Hardware profile source · {benchmarkWaveLabel(profileWave.wave_id, profileWave.label)}
            </a>
          ) : (
            <span className="ck-pill ck-pill-muted ck-mono" data-testid="factory-runs-hardware-profile-source">
              Hardware profile source · {profileWave?.label ?? profileSource}
            </span>
          )}
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span className="ck-mono" style={{ fontSize: 10.4, color: '#334155' }}>
            {activeProfile.bandwidthUnitNote} · {activeProfile.memoryGuardLabel}
          </span>
          {onOpenWaveIntake && (
            <button
              type="button"
              className="ck-btn ck-btn-l2"
              style={{ padding: '3px 10px', fontSize: 10.5 }}
              onClick={onOpenWaveIntake}
              data-testid="factory-runs-benchmark-continuous-run"
            >
              {continuousRunLabel}
            </button>
          )}
        </div>
      </div>

      {/* Provenance Source Strip */}
      <div className="ck-benchmark-source" data-testid="factory-runs-benchmark-metric-source">
        {bestWaveCandidateRow && bestWaveCandidateRow.cand.benchmark_provenance?.receipt && bestWaveCandidateRow.cand.benchmark_provenance.row != null ? (
          <a
            href={cockpitApi.waveArtifactUrl(
              bestWaveCandidateRow.wave.wave_id,
              bestWaveCandidateRow.cand.benchmark_provenance.receipt,
              bestWaveCandidateRow.cand.benchmark_provenance.row,
            )}
            target="_blank"
            rel="noreferrer"
            className="ck-pill ck-pill-l2"
            data-testid="factory-runs-benchmark-source-row"
          >
            {benchmarkSourceLabel(bestWaveCandidateRow.cand.benchmark_provenance)} ·{' '}
            {benchmarkWaveLabel(bestWaveCandidateRow.wave.wave_id, bestWaveCandidateRow.wave.label)} ·{' '}
            {bestWaveCandidateRow.cand.id}
          </a>
        ) : activePoint?.rawPoint ? (
          <button
            type="button"
            className="ck-src-btn ck-src-btn-l2"
            data-testid="factory-runs-benchmark-source-lab"
            onClick={() => onOpenArtifact('lab_report', activePoint.rawPoint)}
          >
            {benchmarkSourceLabel(activePoint.rawPoint.dimensions.decode.provenance)} · {activePoint.nodeId}
          </button>
        ) : (
          <span>Benchmark source unavailable for this selection</span>
        )}
      </div>

      {/* Top 3 Physical Scorecards */}
      <div className="ck-kpi-grid-3" data-testid="benchmark-scorecards">
        <div className="ck-kpi-card" style={{ borderTop: '3px solid #b91c1c' }} data-testid="scorecard-decode">
          <button
            type="button"
            className="ck-scorecard-focus"
            aria-pressed={focusDim === 'decode'}
            onClick={() => onChangeFocusDim(focusDim === 'decode' ? 'all' : 'decode')}
            data-testid="factory-runs-scorecard-focus-decode"
          >
            <div className="ck-kpi-top">
              <span>1. PRIMARY OBJECTIVE · DECODE TOK/S</span>
              <span className="ck-mono" style={{ color: '#b91c1c', fontWeight: 750 }}>
                {primaryDecodeRatioText}
              </span>
            </div>
            <div className="ck-kpi-val" style={{ fontSize: 21, color: '#991b1b' }}>
              {primaryDecodeDisplay}{' '}
              <span style={{ fontSize: 11.5, fontWeight: 650, color: '#64748b' }}>
                {baselineTokS !== null ? `(base ${baselineTokS.toFixed(2)} tok/s)` : '(natural physical units)'}
              </span>
            </div>
            <span className="ck-bar-track-full">
              <span className="ck-bar-fill" style={{ width: `${primaryDecodeBarPct}%`, background: '#b91c1c' }} />
            </span>
          </button>
          <div className="ck-roof-foot">
            <span className="ck-kpi-sub" style={{ fontSize: 10.2 }}>
              {activeProfile.id} · Ref bandwidth ceiling {activeProfile.defaultDecodeCeilingTokS} tok/s
            </span>
            <button
              type="button"
              className={`ck-roof-toggle-btn ${expandedRoofline.decode ? 'open' : ''}`}
              onClick={() => toggleRooflineCalc('decode')}
              data-testid="roofline-derive-decode"
            >
              {expandedRoofline.decode ? '▴ Hide' : '▾ Derive'}
            </button>
          </div>
        </div>

        <div className="ck-kpi-card" style={{ borderTop: '3px solid #1d4ed8' }} data-testid="scorecard-ttft">
          <button
            type="button"
            className="ck-scorecard-focus"
            aria-pressed={focusDim === 'ttft'}
            onClick={() => onChangeFocusDim(focusDim === 'ttft' ? 'all' : 'ttft')}
            data-testid="factory-runs-scorecard-focus-ttft"
          >
            <div className="ck-kpi-top">
              <span>2. LATENCY &amp; L3 QUALITY GUARD</span>
              <span className="ck-mono" style={{ color: '#1d4ed8', fontWeight: 750 }}>
                {primaryLatencySubText}
              </span>
            </div>
            <div className="ck-kpi-val" style={{ fontSize: 21, color: '#1e40af' }}>
              {primaryLatencyDisplay}{' '}
              <span style={{ fontSize: 11.5, fontWeight: 650, color: '#64748b' }}>({qualityDisplay})</span>
            </div>
          </button>
          <div className="ck-roof-foot">
            <span className="ck-kpi-sub" style={{ fontSize: 10.2 }}>
              Natural linear ms / GSM8K (n=368) / PPL · zero synthetic clamping
            </span>
            <button
              type="button"
              className={`ck-roof-toggle-btn ${expandedRoofline.ttft ? 'open' : ''}`}
              onClick={() => toggleRooflineCalc('ttft')}
              data-testid="roofline-derive-ttft"
            >
              {expandedRoofline.ttft ? '▴ Hide' : '▾ Derive'}
            </button>
          </div>
        </div>

        {(() => {
          const rf = repoBench.latest;
          const isRepoFocus = focusDim === 'repo_factory';
          const col = REPO_FACTORY_ROOFLINE_SPEC.color;
          return (
            <div className="ck-kpi-card" style={{ borderTop: `3px solid ${col}` }} data-testid="scorecard-repo_factory">
              <button
                type="button"
                className="ck-scorecard-focus"
                aria-pressed={isRepoFocus}
                onClick={() => onChangeFocusDim(isRepoFocus ? 'all' : 'repo_factory')}
                data-testid="factory-runs-scorecard-focus-repo-factory"
              >
                <div className="ck-kpi-top">
                  <span>3. TRACK B · REPO FACTORY (x86_64)</span>
                  <span className="ck-mono" style={{ color: !rf ? '#d97706' : '#0f766e', fontWeight: 750 }}>
                    {repoBench.activeRunning
                      ? '● running'
                      : rf
                        ? `${(rf.decodeTokS / REPO_FACTORY_ROOFLINE_TOK_S).toFixed(2)}× DDR5`
                        : trackBOnline
                          ? 'no runs'
                          : ':18400 offline'}
                  </span>
                </div>
                <div className="ck-kpi-val" style={{ fontSize: 21, color: col }}>
                  {rf ? `${rf.decodeTokS.toFixed(1)} tok/s` : '—'}{' '}
                  <span style={{ fontSize: 11.5, fontWeight: 650, color: '#64748b' }}>
                    ({rf?.ttftMs != null ? `${rf.ttftMs.toFixed(0)} ms TTFT` : 'Awaiting Track B'})
                  </span>
                </div>
              </button>
              <div className="ck-roof-foot">
                <span className="ck-kpi-sub" style={{ fontSize: 10.2 }}>
                  Separate x86 CPU DDR5 ceiling ({REPO_FACTORY_ROOFLINE_TOK_S.toFixed(1)} tok/s)
                </span>
                <button
                  type="button"
                  className={`ck-roof-toggle-btn ${expandedRoofline.repo_factory ? 'open' : ''}`}
                  onClick={() => toggleRooflineCalc('repo_factory')}
                  data-testid="roofline-derive-repo_factory"
                >
                  {expandedRoofline.repo_factory ? '▴ Hide' : '▾ Derive'}
                </button>
              </div>
            </div>
          );
        })()}
      </div>

      {/* 4 Independent Promotion Gates */}
      <div className="ck-gates-grid" data-testid="promotion-gates-strip">
        <div className={`ck-gate-box ${correctnessVerdict === 'PASS' || correctnessVerdict === 'BASELINE' ? 'is-pass' : correctnessVerdict === 'FAIL' ? 'is-fail' : 'is-inconclusive'}`}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 800, color: '#0f172a' }}>
            <span>Gate 1 · Correctness &amp; L3 Oracle</span>
            <span className="ck-mono">{correctnessVerdict}</span>
          </div>
          <span style={{ color: '#475569' }}>368-case paired GSM8K drop ≤ 1.0pp &amp; PPL non-inferiority</span>
        </div>

        <div className={`ck-gate-box ${(activePoint?.speedupRatio ?? 1) > 1.0 ? 'is-pass' : 'is-inconclusive'}`}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 800, color: '#0f172a' }}>
            <span>Gate 2 · Throughput Gain</span>
            <span className="ck-mono" style={{ color: '#0f172a' }}>
              {activePoint?.speedupRatio ? `${activePoint.speedupRatio.toFixed(4)}× vs base` : 'PENDING'}
            </span>
          </div>
          <span style={{ color: '#475569' }}>L2 paired screening speedup &gt; 1.01× over parent</span>
        </div>

        <div
          className={`ck-gate-box ${gate3Verdict === 'PASS' ? 'is-pass' : gate3Verdict === 'FAIL' ? 'is-fail' : 'is-inconclusive'}`}
          data-testid="factory-runs-latency-memory-gate"
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 800, color: '#0f172a' }}>
            <span>Gate 3 · Latency &amp; Memory</span>
            <span className="ck-mono">{gate3Verdict === 'PASS' ? 'PASS ✓' : gate3Verdict}</span>
          </div>
          <span style={{ color: '#475569' }}>
            {primaryLatencyDisplay} ·{' '}
            {activePoint?.peakMemMib != null ? `${Math.round(activePoint.peakMemMib).toLocaleString()} MiB peak` : 'Memory —'}
          </span>
          <span style={{ color: '#475569' }}>{activeProfile.memoryGuardLabel}</span>
        </div>

        <div className={`ck-gate-box ${l3Passed ? 'is-pass' : l3Failed ? 'is-fail' : 'is-inconclusive'}`}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 800, color: '#0f172a' }}>
            <span>Gate 4 · Quality Verdict</span>
            <span className="ck-mono" style={{ color: '#92400e' }}>
              {qualityDisplay}
            </span>
          </div>
          <span style={{ color: '#475569' }}>L3_PASS or bit-exact parity unlocks parent eligibility</span>
        </div>
      </div>

      {/* Expandable Physical Reference Derivations */}
      {CORE_DERIVE_DIMS.filter((k) => expandedRoofline[k]).map((dimKey) => {
        const spec = activeProfile.derivations[dimKey];
        const dim = activePoint?.rawPoint?.dimensions[dimKey];
        const sub = formatRooflineSubstitution(dimKey, dim, activePoint?.rawPoint ?? null);
        return (
          <div
            key={`derive-${dimKey}`}
            className="ck-roof-panel"
            style={{ borderLeft: `4px solid ${dimKey === 'decode' ? '#b91c1c' : '#1d4ed8'}` }}
            data-testid={`roofline-panel-${dimKey}`}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
              <strong style={{ fontSize: 13, color: '#0f172a' }}>{spec.shortTitle}</strong>
              <button type="button" className="ck-roof-toggle-btn open" onClick={() => toggleRooflineCalc(dimKey)}>
                ✕ Collapse
              </button>
            </div>
            <div className="ck-roof-panel-grid" style={{ marginTop: 8 }}>
              <div className="ck-roof-box">
                {spec.inputs.map(([lbl, val]) => (
                  <div key={lbl} className="ck-kv-row" style={{ padding: '3px 0', fontSize: 10.8 }}>
                    <span style={{ color: '#475569' }}>{lbl}</span>
                    <span className="ck-mono" style={{ fontWeight: 650 }}>{val}</span>
                  </div>
                ))}
              </div>
              <div className="ck-roof-box">
                <div className="ck-roof-formula">{spec.formulaBlock}</div>
              </div>
              <div className="ck-roof-box">
                <div className="ck-mono" style={{ fontSize: 10.6, fontWeight: 700, color: spec.color }}>
                  {sub.scoreRule}
                </div>
              </div>
            </div>
          </div>
        );
      })}

      {/* DUAL NATURAL-UNIT NATIVE <SVG> MAIN CHARTS (Sec 3.1) */}
      <div className="ck-card" style={{ padding: '14px 16px' }} data-testid="live-natural-benchmark-card">
        <div className="ck-card-title" style={{ marginBottom: 6, flexWrap: 'wrap', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <span>
              Natural-Unit Evolution Coordinates — {activeProfile.shortName} · {activeModelDisplay}
            </span>
            <span className="ck-pill ck-pill-l2 ck-mono" data-testid="natural-domain-badge">
              Tight Linear Domain [min×0.94, max×1.05] · Zero Log Clamping
            </span>
          </div>
          <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
            <button
              type="button"
              className="ck-btn ck-btn-ghost"
              style={{ padding: '3px 8px', fontSize: 10.5 }}
              onClick={() => setShowRefCeilingNote((v) => !v)}
              data-testid="toggle-theoretical-ceiling-ref"
            >
              Ref Bandwidth Ceiling: {activeProfile.defaultDecodeCeilingTokS} tok/s ({activeProfile.peakBandwidthGBs} GB/s){' '}
              {showRefCeilingNote ? '▴' : '▾'}
            </button>
          </div>
        </div>

        {showRefCeilingNote && (
          <div
            style={{
              fontSize: 11,
              color: '#475569',
              background: '#f8fafc',
              border: '1px solid #e2e8f0',
              borderRadius: 6,
              padding: '6px 10px',
              marginBottom: 8,
            }}
          >
            Theoretical hardware ceiling ({activeProfile.defaultDecodeCeilingTokS} tok/s @ {activeProfile.peakBandwidthGBs} GB/s)
            is kept off the Y-axis scale so real +3% ~ +12% kernel speedups are never flattened against 0. Unmeasured L0/L1 compile
            failures are excluded from plotting.
          </div>
        )}

        <div className="ck-roofline-pair-grid" data-testid="natural-benchmark-pair-grid">
          {/* LEFT SVG: NaturalThroughputChart */}
          <div className="ck-roofline-pane" style={{ position: 'relative' }} data-testid="natural-throughput-pane">
            <div className="ck-roofline-pane-title" style={{ flexWrap: 'wrap', gap: 6 }}>
              <span style={{ color: '#991b1b' }}>Natural Throughput Evolution</span>
              <div style={{ display: 'flex', gap: 4 }}>
                {(
                  [
                    ['decode_tok_s', 'Decode tok/s'],
                    ['prefill_tok_s', 'Prefill tok/s'],
                    ['speedup_ratio', 'Speedup ×'],
                  ] as const
                ).map(([mKey, mLbl]) => (
                  <button
                    key={mKey}
                    type="button"
                    className={`ck-sub-btn ${leftMetric === mKey ? 'on-bench' : ''}`}
                    style={{ padding: '2px 7px', fontSize: 10 }}
                    onClick={() => setLeftMetric(mKey)}
                    data-testid={`left-metric-${mKey}`}
                  >
                    {mLbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="ck-roofline-summary" data-testid="factory-runs-roofline-decode-summary">
              {decodeSources
                ? `${decodeSources} · ${naturalPoints.length} measured nodes (L0/L1 failures excluded)`
                : 'No measured throughput nodes for this selection'}
            </div>

            {hoveredPoint && (
              <div className="ck-chart-tooltip" role="status" data-testid="benchmark-chart-tooltip">
                <strong>
                  {hoveredPoint.label} ({hoveredPoint.nodeId})
                </strong>
                <span>
                  Decode: {hoveredPoint.decodeTokS.toFixed(2)} tok/s
                  {hoveredPoint.speedupRatio ? ` (${hoveredPoint.speedupRatio.toFixed(4)}×)` : ''} · Verdict: {hoveredPoint.verdict}
                </span>
                <span>
                  Prefill: {fmtClean(hoveredPoint.prefillTokS, 1, ' tok/s')} · Capsule: {hoveredPoint.capsuleId ?? '—'}
                </span>
              </div>
            )}

            {!leftGeom ? (
              <div
                style={{ height: 220, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#64748b', fontSize: 12 }}
                data-testid="natural-throughput-empty"
              >
                — (No measured {leftMetric === 'prefill_tok_s' ? 'Prefill tok/s' : 'Decode tok/s'} observations yet)
              </div>
            ) : (
              <svg
                viewBox={`0 0 ${chartBounds.width} ${chartBounds.height}`}
                width="100%"
                role="group"
                aria-label="Natural Throughput Evolution Chart"
                data-testid="natural-throughput-svg"
              >
                {leftGeom.domain.ticks.map((tv, idx) => {
                  const y = leftGeom.toY(tv);
                  return (
                    <g key={`lt-${idx}`}>
                      <line
                        x1={chartBounds.left}
                        y1={y}
                        x2={chartBounds.right}
                        y2={y}
                        stroke={idx === leftGeom.domain.ticks.length - 1 ? '#94a3b8' : '#e2e8f0'}
                        strokeWidth={idx === leftGeom.domain.ticks.length - 1 ? 1.3 : 0.9}
                      />
                      <text
                        x={chartBounds.left - 8}
                        y={y + 4}
                        textAnchor="end"
                        fill="#334155"
                        fontSize="11.5"
                        fontFamily="SF Mono,Menlo,monospace"
                      >
                        {leftMetric === 'speedup_ratio' ? `${tv.toFixed(3)}×` : tv.toFixed(2)}
                      </text>
                    </g>
                  );
                })}

                <line
                  x1={chartBounds.left}
                  y1={chartBounds.top}
                  x2={chartBounds.left}
                  y2={chartBounds.bottom}
                  stroke="#64748b"
                  strokeWidth="1.2"
                />

                {leftGeom.baseLineY !== null && (
                  <g data-testid="natural-baseline-anchor-line">
                    <line
                      x1={chartBounds.left}
                      y1={leftGeom.baseLineY}
                      x2={chartBounds.right}
                      y2={leftGeom.baseLineY}
                      stroke="#475569"
                      strokeWidth="1.4"
                      strokeDasharray="5,4"
                    />
                    <text
                      x={chartBounds.right - 4}
                      y={leftGeom.baseLineY - 5}
                      textAnchor="end"
                      fill="#475569"
                      fontSize="10"
                      fontWeight="700"
                      fontFamily="SF Mono,Menlo,monospace"
                    >
                      Baseline {leftMetric === 'speedup_ratio' ? '1.000×' : `${leftGeom.baseAnchor?.toFixed(2)} tok/s`}
                    </text>
                  </g>
                )}

                {leftGeom.coords.length >= 2 && (
                  <polyline
                    fill="none"
                    stroke="#b91c1c"
                    strokeWidth="2.1"
                    points={leftGeom.polylinePoints}
                  />
                )}

                {leftGeom.coords.map(({ pt, x, y, val }, idx) => {
                  const showTick =
                    leftGeom.coords.length <= 8 ||
                    idx === 0 ||
                    idx === leftGeom.coords.length - 1 ||
                    pt.isChampion ||
                    idx % Math.ceil(leftGeom.coords.length / 6) === 0;
                  const isSelected = activePoint?.key === pt.key;
                  return (
                    <g
                      key={`nat-l-${pt.key}`}
                      style={{ cursor: 'pointer' }}
                      onMouseEnter={() => setHoveredNodeKey(pt.key)}
                      onMouseLeave={() => setHoveredNodeKey(null)}
                      onClick={() => handleSelectPoint(pt)}
                      data-natural-marker={pt.nodeId}
                      data-testid={pt.isChampion ? 'natural-champion-point' : `natural-point-${pt.nodeId}`}
                    >
                      {showTick && (
                        <text
                          x={x}
                          y={chartBounds.bottom + 17}
                          textAnchor="middle"
                          fill="#334155"
                          fontSize="10"
                          fontWeight={pt.isChampion || pt.isBaseline ? 750 : 500}
                          fontFamily="SF Mono,Menlo,monospace"
                        >
                          {pt.label.length > 12 ? pt.label.replace('Baseline 9048bad8d', 'BASE') : pt.label}
                        </text>
                      )}
                      {(pt.isChampion || isSelected) && (
                        <circle
                          cx={x}
                          cy={y}
                          r={8.5}
                          fill="none"
                          stroke={pt.isChampion ? '#f59e0b' : '#2563eb'}
                          strokeWidth="2"
                        />
                      )}
                      {pt.isPruned ? (
                        <circle cx={x} cy={y} r={4.6} fill="#ffffff" stroke="#94a3b8" strokeWidth="2" />
                      ) : (
                        <circle
                          cx={x}
                          cy={y}
                          r={pt.isChampion ? 5.6 : 4.8}
                          fill={pt.isBaseline ? '#334155' : '#059669'}
                          stroke="#ffffff"
                          strokeWidth="1.6"
                        />
                      )}
                      {pt.isChampion && (
                        <text
                          x={x}
                          y={Math.max(14, y - 12)}
                          textAnchor="middle"
                          fill="#b45309"
                          fontSize="10.5"
                          fontWeight="800"
                          fontFamily="SF Mono,Menlo,monospace"
                        >
                          ★ {leftMetric === 'speedup_ratio' ? `${val.toFixed(3)}×` : `${val.toFixed(2)}`}
                        </text>
                      )}
                    </g>
                  );
                })}

                <text
                  x={(chartBounds.left + chartBounds.right) / 2}
                  y={chartBounds.bottom + 38}
                  textAnchor="middle"
                  fill="#0f172a"
                  fontSize="11.5"
                  fontWeight="750"
                >
                  Chronological Evolution Nodes (Baseline 9048bad8d → Wave Slots)
                </text>
              </svg>
            )}
          </div>

          {/* RIGHT SVG: NaturalLatencyQualityChart */}
          <div className="ck-roofline-pane" style={{ position: 'relative' }} data-testid="natural-latency-quality-pane">
            <div className="ck-roofline-pane-title" style={{ flexWrap: 'wrap', gap: 6 }}>
              <span style={{ color: '#1e40af' }}>Natural Latency, Quality &amp; Memory Guard</span>
              <div style={{ display: 'flex', gap: 4 }}>
                {(
                  [
                    ['latency_ms', 'TTFT / TPOT (ms)'],
                    ['quality', 'GSM8K % & PPL'],
                    ['peak_mem_mib', 'Peak Mem (MiB)'],
                  ] as const
                ).map(([mKey, mLbl]) => (
                  <button
                    key={mKey}
                    type="button"
                    className={`ck-sub-btn ${rightMetric === mKey ? 'on-bench' : ''}`}
                    style={{ padding: '2px 7px', fontSize: 10 }}
                    onClick={() => setRightMetricOverride(mKey)}
                    data-testid={`right-metric-${mKey}`}
                  >
                    {mLbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="ck-roofline-summary" data-testid="factory-runs-roofline-ttft-summary">
              {rightGeom.unitLabel}
            </div>

            {rightGeom.empty ? (
              <div
                style={{ height: 220, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#64748b', fontSize: 12 }}
                data-testid="natural-right-chart-empty"
              >
                — (Uncollected for current runs · CLEAN_EMPTY)
              </div>
            ) : (
              <svg
                viewBox={`0 0 ${chartBounds.width} ${chartBounds.height}`}
                width="100%"
                role="group"
                aria-label="Natural Latency, Quality and Memory Chart"
                data-testid="natural-latency-quality-svg"
              >
                {rightGeom.domain.ticks.map((tv, idx) => {
                  const y = rightGeom.toY(tv);
                  return (
                    <g key={`rt-${idx}`}>
                      <line
                        x1={chartBounds.left}
                        y1={y}
                        x2={chartBounds.right}
                        y2={y}
                        stroke={idx === rightGeom.domain.ticks.length - 1 ? '#94a3b8' : '#e2e8f0'}
                        strokeWidth={idx === rightGeom.domain.ticks.length - 1 ? 1.3 : 0.9}
                      />
                      <text
                        x={chartBounds.left - 8}
                        y={y + 4}
                        textAnchor="end"
                        fill="#334155"
                        fontSize="11.5"
                        fontFamily="SF Mono,Menlo,monospace"
                      >
                        {rightMetric === 'peak_mem_mib' ? Math.round(tv).toString() : tv.toFixed(2)}
                      </text>
                    </g>
                  );
                })}

                <line
                  x1={chartBounds.left}
                  y1={chartBounds.top}
                  x2={chartBounds.left}
                  y2={chartBounds.bottom}
                  stroke="#64748b"
                  strokeWidth="1.2"
                />

                {rightGeom.coords.length >= 2 && (
                  <polyline
                    fill="none"
                    stroke="#1d4ed8"
                    strokeWidth="2"
                    points={rightGeom.polylinePoints}
                  />
                )}

                {rightGeom.coords.map(({ pt, x, y }, idx) => {
                  const showTick =
                    rightGeom.coords.length <= 8 ||
                    idx === 0 ||
                    idx === rightGeom.coords.length - 1 ||
                    pt.isChampion ||
                    idx % Math.ceil(rightGeom.coords.length / 6) === 0;
                  return (
                    <g
                      key={`nat-r-${pt.key}`}
                      style={{ cursor: 'pointer' }}
                      onClick={() => handleSelectPoint(pt)}
                    >
                      {showTick && (
                        <text
                          x={x}
                          y={chartBounds.bottom + 17}
                          textAnchor="middle"
                          fill="#334155"
                          fontSize="10"
                          fontFamily="SF Mono,Menlo,monospace"
                        >
                          {pt.label.length > 12 ? pt.label.replace('Baseline 9048bad8d', 'BASE') : pt.label}
                        </text>
                      )}
                      {pt.isPruned ? (
                        <circle cx={x} cy={y} r={4.5} fill="#ffffff" stroke="#94a3b8" strokeWidth="2" />
                      ) : (
                        <circle
                          cx={x}
                          cy={y}
                          r={pt.isChampion ? 5.6 : 4.8}
                          fill={pt.isBaseline ? '#334155' : '#1d4ed8'}
                          stroke="#ffffff"
                          strokeWidth="1.6"
                        />
                      )}
                    </g>
                  );
                })}

                <text
                  x={(chartBounds.left + chartBounds.right) / 2}
                  y={chartBounds.bottom + 38}
                  textAnchor="middle"
                  fill="#0f172a"
                  fontSize="11.5"
                  fontWeight="750"
                >
                  Chronological Evolution Nodes ({rightGeom.unitLabel})
                </text>
              </svg>
            )}
          </div>
        </div>

        {/* Legend Footer */}
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 8,
            marginTop: 10,
            paddingTop: 8,
            borderTop: '1px solid #e2e8f0',
            fontSize: 10.6,
            color: '#475569',
          }}
          data-testid="roofline-calibration-footer"
        >
          <span className="ck-mono">
            <strong>Physical Reference ({activeProfile.hardwareLabel}):</strong> B_ref = {activeProfile.peakBandwidthGBs} GB/s
          </span>
          <ul className="ck-roofline-legend" data-testid="factory-runs-roofline-legend">
            <li><span aria-hidden style={{ color: '#334155' }}>●</span> Baseline 9048bad8d</li>
            <li><span aria-hidden style={{ color: '#059669' }}>●</span> L3_PASS Certified</li>
            <li><span aria-hidden style={{ color: '#d97706' }}>★</span> Historical Champion</li>
            <li><span aria-hidden style={{ color: '#94a3b8' }}>○</span> L2 / L3 Pruned</li>
          </ul>
        </div>
      </div>

      {unknownScopeCount > 0 && (
        <p className="ck-muted" data-testid="factory-runs-benchmark-unknown-scope">
          {unknownScopeCount} benchmark records have an unknown device or model and are excluded from profile comparisons.
        </p>
      )}

      {activeKernelProfile && (
        <CockpitErrorBoundary scope="Kernel Profile Card" compact resetKeys={[activeProfile.id, activeProfile.model]}>
          <KernelProfileCard profile={activeKernelProfile} peakBandwidth={activeProfile.peakBandwidthGBs} />
        </CockpitErrorBoundary>
      )}

      {/* GAIN CONTRIBUTION BREAKDOWN PANEL (Sec 3.2 — Mounted prominently for Spark RSI & Multi-Hop Lineage) */}
      <CockpitErrorBoundary scope="Gain Contribution Breakdown" compact resetKeys={[activeProfile.id, selectedWaterfallNodeId]}>
        <GainContributionBreakdownPanel
          attribution={snapshot?.gain_attribution}
          points={naturalPoints}
          selectedNodeId={selectedWaterfallNodeId ?? activePoint?.nodeId ?? null}
          onInspectNode={(nodeId) => {
            setSelectedWaterfallNodeId(nodeId);
            onInspectLineage?.(nodeId);
          }}
        />
      </CockpitErrorBoundary>

      {/* Retained Bluezone C x D x R Panels when viewing historical bluezone-sm89 waves */}
      {(cdrWaves?.waves?.length ?? 0) > 0 && (
        <CockpitErrorBoundary scope="Hill-Climb Trajectory" compact resetKeys={[activeProfile.id, activeProfile.model]}>
          <HillClimbTrajectoryPanel
            waves={cdrWaves?.waves ?? []}
            activeProfile={activeProfile}
            onStartContinuousRun={onOpenWaveIntake}
            continuousRunLabel={continuousRunLabel}
          />
        </CockpitErrorBoundary>
      )}

      {isBluezoneSm89 && (
        <>
          <CockpitErrorBoundary scope="CDR Wave Carryover" compact resetKeys={[activeProfile.id, activeProfile.model]}>
            <CdrWaveCarryoverPanel
              cdrWaves={cdrWaves}
              activeProfile={activeProfile}
              onJumpToIntake={onOpenWaveIntake ? () => onOpenWaveIntake() : undefined}
            />
          </CockpitErrorBoundary>
          <CockpitErrorBoundary scope="CDR Matrix Inspector" compact resetKeys={[activeProfile.id, activeProfile.model]}>
            <CdrMatrixInspectorPanel waves={cdrWaves?.waves} activeProfile={activeProfile} />
          </CockpitErrorBoundary>
        </>
      )}

      {/* Natural-Unit Results Ledger Table */}
      {naturalPoints.length > 0 && (
        <div className="ck-card" data-testid="benchmark-ledger-table">
          <div className="ck-card-title">
            <span>Evaluated Nodes &amp; Physical Telemetry Ledger (Click Any Row to Trace Waterfall)</span>
            <span className="ck-pill ck-pill-muted ck-mono" data-testid="factory-runs-benchmark-ledger-scope">
              {activeProfile.shortName} · {naturalPoints.length} measured ·{' '}
              {activeSeries.filter((p) => p.status === 'running').length} in flight
            </span>
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table className="ck-table">
              <thead>
                <tr>
                  <th>Node / Run</th>
                  <th>Capsule / Stratum</th>
                  <th>Decode (tok/s · ×Base)</th>
                  <th>Prefill (tok/s)</th>
                  <th>TTFT / TPOT (ms)</th>
                  <th>Peak Mem</th>
                  <th>GSM8K (Δpp) · PPL</th>
                  <th>Verdict</th>
                  <th>Lineage / Report</th>
                </tr>
              </thead>
              <tbody>
                {[...naturalPoints].reverse().map((np) => {
                  const rowCls = np.isChampion ? 'winner-row' : np.verdict === 'L3_FAIL' ? 'blocked-row' : '';
                  const stratumMeta = np.rawPoint ? ROOFLINE_STRATUM_META['mxfp4'] : null;
                  const qualCell = (() => {
                    const parts: string[] = [];
                    if (np.gsm8kAccPct !== null) {
                      const d = np.gsm8kDropPp !== null ? ` (${-np.gsm8kDropPp >= 0 ? '+' : ''}${(-np.gsm8kDropPp).toFixed(2)}pp)` : '';
                      parts.push(`${np.gsm8kAccPct.toFixed(1)}%${d}`);
                    }
                    if (np.ppl !== null) parts.push(`PPL ${np.ppl.toFixed(3)}`);
                    return parts.length > 0 ? parts.join(' · ') : '—';
                  })();
                  return (
                    <tr
                      key={np.key}
                      className={rowCls}
                      style={{ cursor: 'pointer' }}
                      onClick={() => handleSelectPoint(np)}
                    >
                      <td>
                        <strong>{np.label}</strong>{' '}
                        {np.isChampion && (
                          <span className="ck-pill ck-pill-amber" style={{ fontSize: 9, padding: '1px 5px' }}>
                            ★ Champion
                          </span>
                        )}{' '}
                        <span className="ck-mono" style={{ fontSize: 10, color: '#64748b' }}>
                          {shortSha(np.nodeId, 18)}
                        </span>
                      </td>
                      <td className="ck-mono" style={{ fontSize: 10.5 }}>
                        {np.capsuleId ? (
                          np.capsuleId.replace(/^backend\.build_/, '')
                        ) : stratumMeta ? (
                          <span data-testid="factory-runs-benchmark-ledger-status" data-variant={np.rawPoint?.status ?? 'measured'}>
                            {np.rawPoint?.target_profile ?? activeProfile.id}
                          </span>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td
                        className="ck-mono"
                        style={{ fontWeight: 700, color: '#991b1b' }}
                        data-testid="factory-runs-benchmark-ledger-decode"
                        data-variant={np.rawPoint?.delivery_id ?? np.nodeId}
                      >
                        {np.decodeTokS.toFixed(2)} tok/s
                        {np.speedupRatio ? ` (${np.speedupRatio.toFixed(3)}×)` : ''}
                      </td>
                      <td className="ck-mono">{fmtClean(np.prefillTokS, 1, ' tok/s')}</td>
                      <td
                        className="ck-mono"
                        style={{ fontWeight: 700, color: '#1e40af' }}
                        data-testid="factory-runs-benchmark-ledger-ttft"
                        data-variant={np.rawPoint?.delivery_id ?? np.nodeId}
                      >
                        {np.ttftMs !== null
                          ? `${np.ttftMs.toFixed(2)} ms`
                          : np.tpotMs !== null
                            ? `${np.tpotMs.toFixed(2)} ms/tok`
                            : '—'}
                      </td>
                      <td className="ck-mono">
                        {np.peakMemMib !== null ? `${Math.round(np.peakMemMib).toLocaleString()} MiB` : '—'}
                      </td>
                      <td className="ck-mono">{qualCell}</td>
                      <td>
                        <span
                          className={`ck-pill ${
                            np.verdict === 'L3_PASS' || np.verdict === 'BASELINE'
                              ? 'ck-pill-l2'
                              : np.verdict === 'L3_FAIL'
                                ? 'ck-pill-danger'
                                : 'ck-pill-muted'
                          }`}
                          style={{ fontSize: 9.5 }}
                        >
                          {np.verdict}
                        </span>
                      </td>
                      <td>
                        <div style={{ display: 'flex', gap: 4 }}>
                          {onInspectLineage && (
                            <button
                              type="button"
                              className="ck-src-btn ck-src-btn-l3"
                              onClick={(e) => {
                                e.stopPropagation();
                                onInspectLineage(np.nodeId);
                              }}
                            >
                              <span>lineage</span>
                            </button>
                          )}
                          {np.rawPoint && (
                            <button
                              type="button"
                              className="ck-src-btn ck-src-btn-l2"
                              onClick={(e) => {
                                e.stopPropagation();
                                onOpenArtifact('lab_report', np.rawPoint);
                              }}
                            >
                              <FileText size={10} aria-hidden />
                              <span>report.json</span>
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Separate Hardware Track: Parallel Repo Factory (x86_64 DDR5 · :18400) */}
      {(focusDim === 'repo_factory' || repoBench.series.length > 0) && (
        <div className="ck-card" style={{ borderLeft: '4px solid #0d9488' }} data-testid="repo-factory-benchmark-ledger">
          <div className="ck-card-title">
            <span>Separate Hardware Stratum — Parallel Repo Factory (x86_64 DDR5 · Live :18400)</span>
            <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
              <span className="ck-pill ck-pill-l2 ck-mono">
                {repoBench.completedCount} verified · {repoBench.activeRunning ? 'running now' : 'idle'}
              </span>
              {onOpenTrackB && (
                <button type="button" className="ck-btn ck-btn-ghost" style={{ padding: '3px 9px', fontSize: 11 }} onClick={onOpenTrackB}>
                  Open Track B →
                </button>
              )}
            </div>
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table className="ck-table">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Useful Decode</th>
                  <th>Client TTFT</th>
                  <th>KV-Cartridge Speedup</th>
                  <th>Peak RSS</th>
                  <th>Parity</th>
                  <th>Host / Model</th>
                </tr>
              </thead>
              <tbody>
                {repoBench.series.length === 0 ? (
                  <tr>
                    <td colSpan={7} style={{ textAlign: 'center', color: '#64748b', padding: 14 }}>
                      Awaiting completed Track B runs from {trackBApiBase ?? ':18400'}.
                    </td>
                  </tr>
                ) : (
                  [...repoBench.series].reverse().map((pt) => (
                    <tr key={pt.runId} className={pt.guardPassed ? 'winner-row' : 'blocked-row'}>
                      <td>
                        <strong>{pt.label}</strong> · <span className="ck-mono" style={{ fontSize: 11 }}>{pt.runId}</span>
                      </td>
                      <td className="ck-mono">{pt.decodeTokS.toFixed(2)} tok/s</td>
                      <td className="ck-mono">{pt.ttftMs !== null ? `${pt.ttftMs.toFixed(1)} ms` : '—'}</td>
                      <td className="ck-mono" style={{ color: '#059669', fontWeight: 700 }}>
                        {pt.cartridgeSpeedup !== null ? `${pt.cartridgeSpeedup.toFixed(2)}×` : '—'}
                      </td>
                      <td className="ck-mono">
                        {pt.peakRssGib !== null ? `${pt.peakRssGib.toFixed(2)} / ${pt.maxRssGib}G` : '—'}
                      </td>
                      <td>
                        <strong style={{ color: pt.parity === 'PASS' ? '#059669' : '#dc2626' }}>{pt.parity}</strong>
                      </td>
                      <td className="ck-mono" style={{ fontSize: 10.5, color: '#475569' }}>
                        {pt.hostname} · {pt.modelFilename}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
