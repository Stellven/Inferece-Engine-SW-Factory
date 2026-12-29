import assert from 'node:assert/strict';
import test from 'node:test';

import {
  cockpitHref,
  optimizeHref,
  readFactoryEntry,
  readFactoryLocation,
} from '../node_modules/.cache/cockpit-day5/softwareFactoryNav.mjs';
import {
  defaultSimplePlan,
  deriveSimpleProgressState,
  extractBestSimpleResult,
  extractRecentSimpleImprovements,
  parseOptimizeChatMessage,
} from '../node_modules/.cache/cockpit-day5/cockpit/optimizeModel.mjs';
import {
  activePoolSummary,
  defaultModelForProvider,
  isProviderOAuthEnabled,
  providerBadgeSpec,
  providerDisplayTitle,
  providerErrorHint,
  providerShortLabel,
} from '../node_modules/.cache/cockpit-day5/cockpit/modelSettingsModel.mjs';
import {
  DIMENSION_META,
  DIMENSION_ORDER,
  DUAL_ROOFLINE_BOUNDS,
  HARDWARE_MODEL_PROFILES,
  ROOFLINE_DERIVATIONS,
  activeContinuousCampaign,
  buildCockpitArtifact,
  buildContinuousRunSchedule,
  buildHillClimbTrajectory,
  candidateDecodeLabel,
  computeDualLogLogRoofline,
  computeNormalizedRooflineGeometry,
  computeWaveDualLogLogRoofline,
  describeStepDetail,
  describeWaveErrorRemediation,
  detectIntakePromptConflicts,
  dualLogX,
  dualLogYTtft,
  dualLogYThroughput,
  extractArmComparisonRows,
  formatDeploymentBadge,
  formatHumanCampaignLabel,
  formatHumanLabRequestLabel,
  formatHumanMachineId,
  formatHumanWaveLabel,
  formatRooflineSubstitution,
  formatRunLaunchError,
  isLabRequestBlocked,
  layoutTaskGraphNodes,
  matchesBenchmarkScope,
  parseOptionalAttemptBudget,
  resolveActiveHardwareProfile,
  resolveIntakeLaunchOverrides,
  rooflineRampPct,
  scopedWaveCandidates,
  sortModelsForTargetProfile,
} from '../node_modules/.cache/cockpit-day5/cockpit/cockpitModel.mjs';

test('only candidates still awaiting execution show Planned', () => {
  const row = { decode_tok_s: null, evaluated: false };
  assert.equal(candidateDecodeLabel(row), 'Planned');
  assert.equal(candidateDecodeLabel({ ...row, evaluated: true }), 'Unavailable');
  for (const screen_status of ['screened_out', 'screen_failed', 'screen_error', 'quality_pending', 'duplicate_runtime']) {
    assert.equal(candidateDecodeLabel({ ...row, screen_status }), '—');
  }
  assert.equal(candidateDecodeLabel({ ...row, screen_status: 'tier1_only', tier1_decode_tok_s: 20 }), '20.0 tok/s (Tier 1)');
  assert.equal(candidateDecodeLabel({ ...row, screen_status: 'certified', decode_tok_s: 30 }), '30.0 tok/s');
});

const clientTiming = {
  kind: 'historical_measured', unit: 'ms', timing_source: 'client_stream_first_token',
  boundary: 'client_request_to_first_token',
};

test('ROOFLINE_DERIVATIONS covers all 5 physical product dimensions with inputs, formulas, and Q&A', () => {
  assert.deepEqual(DIMENSION_ORDER, ['decode', 'ttft', 'mem', 'quality', 'p99']);
  assert.equal(DIMENSION_META.ttft.title, 'CLIENT TTFT');
  assert.equal(DIMENSION_META.mem.title, 'PEAK MEM (CGROUP)');

  for (const key of DIMENSION_ORDER) {
    const spec = ROOFLINE_DERIVATIONS[key];
    assert.ok(spec, `Missing Roofline derivation spec for ${key}`);
    assert.ok(spec.inputs.length >= 5, `Expected >= 5 physical inputs for ${key}`);
    assert.ok(spec.formulaBlock.includes('1)'), `Expected step-by-step arithmetic for ${key}`);
    assert.ok(spec.qaTitle.includes('Manager Q&A'), `Expected Manager Q&A title for ${key}`);
    assert.ok(spec.qaAnswer.length > 20, `Expected Manager Q&A answer for ${key}`);
  }
});

test('formatRooflineSubstitution substitutes measured values and honestly flags pending unmeasured seams', () => {
  const decodeMeasured = formatRooflineSubstitution(
    'decode',
    { pct: 88.0, raw_value: 48.2, raw_display: '48.2 tok/s', delta: '+44.3%', measured: true, guard_failed: false },
    null,
  );
  assert.equal(decodeMeasured.isPendingSeam, false);
  assert.match(decodeMeasured.scoreRule, /Observed 48\.2 tok\/s ÷ 54\.8 tok\/s = 88\.0%/);

  const memBlocked = formatRooflineSubstitution(
    'mem',
    { pct: 40.7, raw_value: 114.2, raw_display: '114.2 GiB (OVER 108G)', delta: 'OVER 108G', measured: true, guard_failed: true },
    null,
  );
  assert.equal(memBlocked.isPendingSeam, false);
  assert.match(memBlocked.scoreRule, /EXCEEDED 108\.0 GiB/);

  const p99Unmeasured = formatRooflineSubstitution(
    'p99',
    { pct: null, raw_value: null, raw_display: 'N/A (unmeasured)', delta: null, measured: false, guard_failed: false },
    null,
  );
  assert.equal(p99Unmeasured.isPendingSeam, true);
  assert.match(p99Unmeasured.scoreRule, /pending backend contract\/adapter metric/);
});

test('report_valid: true with outcome: failed is classified as guard-blocked while preserving arm semantics', () => {
  const req = {
    request_id: 'labreq-3333',
    state: 'reported',
    report_valid: true,
    outcome: 'failed',
    valid: null,
    admission_ok: true,
  };
  assert.equal(isLabRequestBlocked(req), true);

  const rows = extractArmComparisonRows(req, null);
  const byKey = Object.fromEntries(rows.map((r) => [r.key, r]));
  assert.equal(byKey.ttft.metricName, 'client_ttft_ms');
  assert.match(byKey.ttft.directionHint, /client_stream_first_token/);
  assert.equal(byKey.mem.metricName, 'cgroup_peak_memory_gib');
  assert.match(byKey.mem.directionHint, /memory_pool: null/);
});

test('Step Focus Spotlight detail, spark-target-spec artifact, and deep-link trace routes round-trip', () => {
  const href = cockpitHref('overview', { trace: 'intent-20261209-01' });
  assert.equal(href, '#factory/cockpit?trace=intent-20261209-01');
  assert.deepEqual(readFactoryEntry(href), {
    view: 'cockpit',
    loop: 'overview',
    trace: 'intent-20261209-01',
  });

  const defaultSpecArt = buildCockpitArtifact('intent_spec', null, null, null);
  assert.equal(defaultSpecArt.filename, 'bluezone-sm89-target-spec.md');

  const sparkSpecArt = buildCockpitArtifact(
    'intent_spec',
    {
      live_benchmark: {
        roofline: { hardware_profile: 'hw/dgx-spark', hardware_label: 'NVIDIA DGX Spark GB10' },
        series: [],
      },
      loops: { lab: { targets: [] } },
      cdr_waves: {
        waves: [],
        carryover_progression: [],
        active_profile: {
          target_profile: 'spark-gb10',
          model: HARDWARE_MODEL_PROFILES['spark-gb10'].model,
          source: 'fixture',
        },
      },
    },
    null,
    null,
  );
  assert.equal(sparkSpecArt.filename, 'spark-target-spec.md');
  assert.match(sparkSpecArt.content, /memory_pool: null/);

  const step1Detail = describeStepDetail(1, null, { plan_id: 'plan-8821' }, null);
  assert.match(step1Detail, /deliver → Scheduler/);
});

test('readFactoryLocation resolves direct /software-factory paths straight into Cockpit while preserving hash precedence', () => {
  assert.deepEqual(readFactoryLocation('', '/software-factory', ''), {
    view: 'cockpit',
    loop: 'overview',
  });
  assert.deepEqual(readFactoryLocation('', '/software-factory/', '?loop=benchmark&sub=decode'), {
    view: 'cockpit',
    loop: 'benchmark',
    sub: 'decode',
  });
  assert.deepEqual(readFactoryLocation('', '/software-factory/planner/plan-99', ''), {
    view: 'softwareFactory',
    stage: 'planner',
    planId: 'plan-99',
  });
  assert.deepEqual(readFactoryLocation('#factory/cockpit?loop=lab', '/software-factory', ''), {
    view: 'cockpit',
    loop: 'lab',
  });
  assert.equal(readFactoryLocation('', '/', ''), undefined);
});

test('computeNormalizedRooflineGeometry places Decode on left ramp (I*<=1) and TTFT on right ceiling (I*>=1) strictly under y_roof', () => {
  assert.equal(rooflineRampPct(0), 0);
  assert.equal(rooflineRampPct(0.5), 50);
  assert.equal(rooflineRampPct(1.0), 100);
  assert.equal(rooflineRampPct(1.8), 100);

  const sampleSeries = [
    {
      cycle: 1,
      generation_label: 'Gen #25',
      tag: 'Baseline',
      task_id: 'stock-9048bad8-mxfp4-baseline',
      measured: true,
      guard_passed: true,
      dimensions: {
        decode: { pct: 15.6, raw_value: 8.52, raw_display: '8.5 tok/s', measured: true, guard_failed: false },
        ttft: { provenance: clientTiming, pct: 9.6, raw_value: 1062.76, raw_display: '1062.8 ms', measured: true, guard_failed: false },
        mem: { pct: 60, raw_value: 100.9, raw_display: '100.9 GiB', measured: true, guard_failed: false },
        quality: { pct: 100, raw_value: 1, raw_display: 'PASS', measured: true, guard_failed: false },
        p99: { pct: null, raw_value: null, raw_display: 'N/A', measured: false, guard_failed: false },
      },
    },
    {
      cycle: 2,
      generation_label: 'Gen #30',
      tag: 'Factory Opt',
      task_id: 'run1-7-sm121-iq2xs-e2e',
      measured: true,
      guard_passed: true,
      dimensions: {
        decode: { pct: 24.7, raw_value: 13.54, raw_display: '13.5 tok/s', measured: true, guard_failed: false },
        ttft: { provenance: clientTiming, pct: 8.1, raw_value: 1261.13, raw_display: '1261.1 ms', measured: true, guard_failed: false },
        mem: { pct: 100, raw_value: 88.4, raw_display: '88.4 GiB', measured: true, guard_failed: false },
        quality: { pct: 100, raw_value: 1, raw_display: 'PASS', measured: true, guard_failed: false },
        p99: { pct: null, raw_value: null, raw_display: 'N/A', measured: false, guard_failed: false },
      },
    },
  ];

  const geom = computeNormalizedRooflineGeometry(sampleSeries);
  assert.equal(geom.decodePoints.length, 2);
  assert.equal(geom.ttftPoints.length, 2);
  for (const pt of geom.decodePoints) {
    assert.ok(pt.normIntensity > 0 && pt.normIntensity <= 1.0, `Decode I* should be on left ramp: ${pt.normIntensity}`);
    assert.ok(pt.attainedPct <= pt.localRoofPct, `Decode point must stay under memory ramp: ${pt.attainedPct} <= ${pt.localRoofPct}`);
  }
  // IQ2_XS run has higher arithmetic intensity than MXFP4 baseline
  assert.ok(geom.decodePoints[1].normIntensity > geom.decodePoints[0].normIntensity);
  for (const pt of geom.ttftPoints) {
    assert.ok(pt.normIntensity >= 1.0 && pt.normIntensity <= 2.0, `TTFT I* should be on right ceiling: ${pt.normIntensity}`);
    assert.equal(pt.localRoofPct, 100.0);
    assert.ok(pt.attainedPct <= pt.localRoofPct);
  }
});

test('computeDualLogLogRoofline satisfies Figure 1 invariants (Throughput below roof, TTFT above lower bound, matched arrows only, Pareto frontier)', () => {
  const series = [
    {
      cycle: 1,
      generation_label: 'Gen #25',
      tag: 'Baseline',
      task_id: 'stock-9048bad8-mxfp4-baseline',
      measured: true,
      guard_passed: true,
      dimensions: {
        decode: { pct: 15.6, raw_value: 8.52, raw_display: '8.5 tok/s', measured: true, guard_failed: false },
        ttft: { provenance: clientTiming, pct: 9.6, raw_value: 1062.76, raw_display: '1062.8 ms', measured: true, guard_failed: false },
        mem: { pct: 60, raw_value: 100.9, raw_display: '100.9 GiB', measured: true, guard_failed: false },
        quality: { pct: 100, raw_value: 1, raw_display: 'PASS', measured: true, guard_failed: false },
        p99: { pct: null, raw_value: null, raw_display: 'N/A', measured: false, guard_failed: false },
      },
    },
    {
      cycle: 2,
      generation_label: 'Gen #28',
      tag: 'Baseline',
      task_id: 'stock-9048bad8-warmed-bench-iq2xs',
      measured: true,
      guard_passed: true,
      dimensions: {
        decode: { pct: 23.5, raw_value: 12.88, raw_display: '12.9 tok/s', measured: true, guard_failed: false },
        ttft: { provenance: clientTiming, pct: 7.9, raw_value: 1284.39, raw_display: '1284.4 ms', measured: true, guard_failed: false },
        mem: { pct: 100, raw_value: 88.5, raw_display: '88.5 GiB', measured: true, guard_failed: false },
        quality: { pct: 100, raw_value: 1, raw_display: 'PASS', measured: true, guard_failed: false },
        p99: { pct: null, raw_value: null, raw_display: 'N/A', measured: false, guard_failed: false },
      },
    },
    {
      cycle: 3,
      generation_label: 'Gen #30',
      tag: 'Factory Opt',
      task_id: 'run1-7-sm121-iq2xs-e2e',
      measured: true,
      guard_passed: true,
      dimensions: {
        decode: { pct: 24.7, raw_value: 13.54, raw_display: '13.5 tok/s', measured: true, guard_failed: false },
        ttft: { provenance: clientTiming, pct: 8.1, raw_value: 1261.13, raw_display: '1261.1 ms', measured: true, guard_failed: false },
        mem: { pct: 100, raw_value: 88.4, raw_display: '88.4 GiB', measured: true, guard_failed: false },
        quality: { pct: 100, raw_value: 1, raw_display: 'PASS', measured: true, guard_failed: false },
        p99: { pct: null, raw_value: null, raw_display: 'N/A', measured: false, guard_failed: false },
      },
    },
  ];

  const dual = computeDualLogLogRoofline(series);
  assert.equal(dual.points.length, 3);
  for (const pt of dual.points) {
    // Left Throughput Roofline invariant: feasible results lie BELOW red curve (R <= min(I/I*, 1))
    assert.ok(pt.decodeNormThr <= pt.decodeRoofThr + 1e-6, `Throughput must lie below roof: ${pt.decodeNormThr} <= ${pt.decodeRoofThr}`);
    // Right TTFT Lower Bound invariant: feasible results lie ABOVE blue curve (T >= max(1, 1/(I/I*)))
    assert.ok(pt.ttftNormLatency >= pt.ttftLowerBound - 1e-6, `TTFT must lie above lower bound: ${pt.ttftNormLatency} >= ${pt.ttftLowerBound}`);
  }
  // Matched arrows ONLY within same stratum (only iq2_xs has 2 points; mxfp4 has 1 -> 1 arrow total, never cross-stratum!)
  assert.equal(dual.matchedArrows.length, 1);
  assert.equal(dual.matchedArrows[0].stratum, 'iq2_xs');
  assert.equal(dual.matchedArrows[0].from.point.generation_label, 'Gen #28');
  assert.equal(dual.matchedArrows[0].to.point.generation_label, 'Gen #30');
  // Gen #30 dominates Gen #25 and Gen #28 (faster decode AND lower peak memory) -> Pareto frontier
  assert.equal(dual.points[2].isPareto, true);
  assert.equal(dual.points[0].isPareto, false);

  // NVIDIA Nsight Compute log10 decade scale invariants:
  // X in [0.01 .. 10] (Ridge = 1), Throughput Y in [1% (0.01) .. 100% (1)], TTFT Y in [1x .. 100x]
  assert.equal(dualLogX(0.01), DUAL_ROOFLINE_BOUNDS.plotLeft);
  assert.equal(dualLogX(10), DUAL_ROOFLINE_BOUNDS.plotRight);
  assert.equal(dualLogYThroughput(0.01), DUAL_ROOFLINE_BOUNDS.plotBottom);
  assert.equal(dualLogYThroughput(1), DUAL_ROOFLINE_BOUNDS.plotTop);
  assert.equal(dualLogYTtft(100), DUAL_ROOFLINE_BOUNDS.plotTop);
  assert.equal(dualLogYTtft(1), DUAL_ROOFLINE_BOUNDS.plotBottom);
  // 10% (0.1) sits at exact vertical midpoint of [1%, 100%] log10 decade axis
  assert.ok(
    Math.abs(dualLogYThroughput(0.1) - (DUAL_ROOFLINE_BOUNDS.plotTop + DUAL_ROOFLINE_BOUNDS.plotBottom) / 2) < 0.01,
  );
  // Red slope starts at exact bottom-left corner (0.01, 1%) -> Ridge (1, 100%)
  assert.ok(dual.thrRoofPath.startsWith(`M ${DUAL_ROOFLINE_BOUNDS.plotLeft} ${DUAL_ROOFLINE_BOUNDS.plotBottom}`));
  // Blue slope starts at exact top-left corner (0.01, 100x) -> Ridge (1, 1x)
  assert.ok(dual.ttftFloorPath.startsWith(`M ${DUAL_ROOFLINE_BOUNDS.plotLeft} ${DUAL_ROOFLINE_BOUNDS.plotTop}`));
});

test('resolveActiveHardwareProfile detects bluezone-sm89 + Granite vs spark-gb10 + MiMo with zero x86 CPU fallback', () => {
  const bluezoneSnap = {
    loops: { lab: { targets: [] } },
    live_benchmark: { series: [] },
    cdr_waves: {
      active_profile: {
        target_profile: 'bluezone-sm89',
        model: 'Granite-4.0-H-Tiny',
        source: 'wave:run5-intent-bigjump-64',
      },
      waves: [
        {
          wave_id: 'run5-intent-bigjump-64',
          label: 'Run 5 Big-Jump',
          objective: 'Granite-4.0-H-Tiny on bluezone-sm89',
          dimension_shape: '8x2x4',
          target_profile: 'bluezone-sm89',
          model: 'Granite-4.0-H-Tiny',
          parent_winner: 'c4_d1_r2',
          disjoint: true,
          tlc_passed: true,
          updated_at: 1796900000,
          updated_at_iso: '2026-12-10T10:00:00Z',
          files: ['wave-handoff.json'],
          stock_baseline_decode: 298.6,
          best_candidate_id: 'q2k_bigjump_winner',
          best_quant: 'Q2_K',
          best_decode_tok_s: 492.8,
          best_speedup_x: 1.6504,
          best_vram_mib: 6120,
          evaluated_count: 2,
          total_candidates: 2,
          pruned_count: 1,
          candidates: [],
          pruned_decisions: [],
        },
      ],
      carryover_progression: [],
      wave_count: 1,
    },
  };

  const resolvedBz = resolveActiveHardwareProfile(bluezoneSnap);
  assert.equal(resolvedBz.profile.id, 'bluezone-sm89');
  assert.equal(resolvedBz.profile.peakBandwidthGBs, 736.0);
  assert.equal(resolvedBz.profile.memoryCapValue, 16376);
  assert.equal(resolvedBz.profile.memoryCapUnit, 'MiB');
  assert.equal(resolvedBz.profile.memoryKind, 'discrete_vram');
  assert.match(resolvedBz.profile.hardwareLabel, /RTX 4080 SUPER/);
  assert.doesNotMatch(resolvedBz.profile.hardwareLabel, /184 GiB|x86/);

  const manualSpark = resolveActiveHardwareProfile(bluezoneSnap, 'spark-gb10');
  assert.equal(manualSpark.profile.id, 'spark-gb10');
  assert.equal(manualSpark.profile.peakBandwidthGBs, 273.0);
  assert.equal(manualSpark.profile.memoryCapValue, 108.0);
  assert.equal(manualSpark.profile.memoryCapUnit, 'GiB');

  // Spec artifact adapts to active hardware profile
  const specArt = buildCockpitArtifact('intent_spec', bluezoneSnap, null, null);
  assert.equal(specArt.filename, 'bluezone-sm89-target-spec.md');
  assert.match(specArt.content, /736 GB\/s GDDR6X/);
  assert.match(specArt.content, /16,376 MiB/);
});

test('computeWaveDualLogLogRoofline projects bluezone-sm89 Q4_K_M & Q2_K waves under precision-specific ceilings', () => {
  const waves = [
    {
      wave_id: 'run5-intent-bigjump-64',
      label: 'Run 5 Big-Jump',
      objective: 'Maximize decode on bluezone-sm89',
      dimension_shape: '8x2x4',
      target_profile: 'bluezone-sm89',
      model: 'Granite-4.0-H-Tiny',
      parent_winner: 'run4_winner',
      disjoint: true,
      tlc_passed: true,
      updated_at: 1796900000,
      updated_at_iso: '2026-12-10T10:00:00Z',
      files: ['bigjump-cert10-leaderboard.json'],
      stock_baseline_decode: 298.6,
      best_candidate_id: 'q2k_winner',
      best_quant: 'Q2_K',
      best_decode_tok_s: 492.8,
      best_speedup_x: 1.6504,
      best_vram_mib: 6120,
      evaluated_count: 3,
      total_candidates: 3,
      pruned_count: 1,
      candidates: [
        {
          id: 'stock_q4km',
          benchmark_provenance: { kind: 'historical_measured', row: 0 },
          quant: 'Q4_K_M',
          control: true,
          evaluated: true,
          decode_tok_s: 298.6,
          ttft_ms: 44.6,
          ttft_provenance: clientTiming,
          vram_peak_mib: 7420,
          speedup_x: 1.0,
          ci95: [0.99, 1.01],
          comparison_baseline: 'GPU stock',
          comparison_text: '1.000x',
          parity: true,
          stage1: true,
          eligible: true,
          is_pareto: false,
          stack: { C: 'stock', D: 'Q4_K_M', R: 'stock' },
          source: 'bigjump-cert10-leaderboard.json',
        },
        {
          id: 'q4km_opt',
          stock_comparison: { candidate_id: 'stock_q4km', gpu: 0, decode_tok_s: 298.6, row: 0 },
          quant: 'Q4_K_M',
          control: false,
          evaluated: true,
          decode_tok_s: 325.2,
          ttft_ms: 43.1,
          ttft_provenance: clientTiming,
          vram_peak_mib: 7210,
          speedup_x: 1.089,
          ci95: [1.07, 1.11],
          comparison_baseline: 'GPU stock',
          comparison_text: '1.089x',
          parity: true,
          stage1: true,
          eligible: true,
          is_pareto: true,
          stack: { C: 'sm89_mma', D: 'Q4_K_M', R: 'graph_batch' },
          source: 'bigjump-cert10-leaderboard.json',
        },
        {
          id: 'q2k_winner',
          quant: 'Q2_K',
          control: false,
          evaluated: true,
          decode_tok_s: 492.8,
          ttft_ms: 46.2,
          ttft_provenance: clientTiming,
          vram_peak_mib: 6120,
          speedup_x: 1.6504,
          ci95: [1.62, 1.68],
          comparison_baseline: 'GPU stock',
          comparison_text: '1.650x',
          parity: true,
          stage1: true,
          eligible: true,
          is_pareto: true,
          stack: { C: 'sm89_mma', D: 'Q2_K', R: 'graph_batch' },
          source: 'bigjump-cert10-leaderboard.json',
        },
      ],
      pruned_decisions: [],
    },
  ];

  const geom = computeWaveDualLogLogRoofline(waves, HARDWARE_MODEL_PROFILES['bluezone-sm89']);
  assert.equal(geom.points.length, 3);
  for (const pt of geom.points) {
    assert.ok(pt.decodeNormThr <= pt.decodeRoofThr + 1e-6, `Wave throughput must lie below roof: ${pt.decodeNormThr} <= ${pt.decodeRoofThr}`);
    assert.ok(pt.ttftNormLatency >= pt.ttftLowerBound - 1e-6, `Wave TTFT must lie above lower bound: ${pt.ttftNormLatency} >= ${pt.ttftLowerBound}`);
    assert.ok(pt.impliedBandwidthGBs !== null && pt.impliedBandwidthGBs > 0 && pt.impliedBandwidthGBs < 736.0);
  }
  const q4Pt = geom.points.find((p) => p.candidate.id === 'q4km_opt');
  const q2Pt = geom.points.find((p) => p.candidate.id === 'q2k_winner');
  assert.equal(q4Pt.ceilingTokS, 1056.0);
  assert.equal(q2Pt.ceilingTokS, 1738.0);
  const profile = {
    counters: 'completed',
    measured_ai_ratio: 0.07123,
    context: { candidate_id: 'q2k_winner', target_profile: 'bluezone-sm89' },
  };
  q2Pt.candidate.kernel_profile = profile;
  q4Pt.candidate.kernel_profile = profile;
  const calibrated = computeWaveDualLogLogRoofline(waves, HARDWARE_MODEL_PROFILES['bluezone-sm89']);
  const measured = calibrated.points.filter((p) => p.decodeIntensitySource === 'measured');
  assert.equal(measured.length, 1);
  assert.equal(measured[0].decodeNormI, 0.07123);
  assert.equal(measured[0].ttftNormI, q2Pt.ttftNormI);
  profile.counters = 'partial';
  const partial = computeWaveDualLogLogRoofline(waves, HARDWARE_MODEL_PROFILES['bluezone-sm89']);
  assert.ok(partial.points.every((p) => p.decodeIntensitySource === 'modeled'));
  // Matched arrow exists within Q4_K_M (stock_q4km -> q4km_opt)
  assert.ok(geom.matchedArrows.some((a) => a.from.candidate.id === 'stock_q4km' && a.to.candidate.id === 'q4km_opt'));
});

test('wave Roofline highlights the pooled per-quant memory frontier and deduplicates ties', () => {
  const candidate = (id, quant, vram, decode) => ({
    id, quant, evaluated: true, eligible: true, vram_peak_mib: vram, decode_tok_s: decode, ttft_ms: 95,
  });
  const scope = { target_profile: 'bluezone-sm89', model: 'Granite-4.0-H-Tiny' };
  const first = { ...scope, wave_id: 'earlier', candidates: [
    candidate('efficient', 'Q2_K', 3000, 450),
    candidate('dominated', 'Q2_K', 3100, 430),
  ] };
  const latest = { ...scope, wave_id: 'later', candidates: [
    candidate('tied', 'Q2_K', 3000, 450),
    candidate('faster', 'Q2_K', 3500, 490),
    candidate('separate-quant', 'Q4_K_M', 3900, 410),
    candidate('missing-vram', 'Q2_K', null, 550),
  ] };
  const geometry = computeWaveDualLogLogRoofline([first, latest], HARDWARE_MODEL_PROFILES['bluezone-sm89']);
  assert.deepEqual(
    geometry.points.filter((point) => point.isPareto).map((point) => point.candidate.id),
    ['efficient', 'faster', 'separate-quant'],
  );
});

test('Roofline keeps missing, conflicting, and below-floor timing distinct', () => {
  const candidates = [
    { id: 'throughput-only', ttft_ms: null },
    { id: 'server-prompt', ttft_ms: 52, ttft_provenance: { ...clientTiming, timing_source: 'server_timings.prompt_ms' } },
    { id: 'below-modeled-floor', ttft_ms: 16, ttft_provenance: clientTiming },
  ].map((row) => ({ quant: 'Q2_K', evaluated: true, eligible: true, decode_tok_s: 400, vram_peak_mib: null, ...row }));
  const { points } = computeWaveDualLogLogRoofline([{
    wave_id: 'provenance-fixture', target_profile: 'bluezone-sm89', model: 'Granite-4.0-H-Tiny', candidates,
  }], HARDWARE_MODEL_PROFILES['bluezone-sm89']);
  assert.deepEqual(points.map((point) => point.ttftNormLatency), [null, null, 0.5]);
  assert.deepEqual(points.map((point) => point.ttftY), [null, null, DUAL_ROOFLINE_BOUNDS.plotBottom]);
});

test('buildContinuousRunSchedule anchors iteration 1 to baseline and sets parent_winner=latest on 2..K (Issue #258)', () => {
  const sched = buildContinuousRunSchedule({
    iterationsK: 8,
    deliveriesPerRun: 32,
    carryOverBest: true,
    initialParentWinner: null,
  });
  assert.equal(sched.length, 8);
  assert.equal(sched[0].iteration, 1);
  assert.equal(sched[0].parentWinner, null);
  assert.equal(sched[0].cumulativeDeliveries, 32);
  for (let i = 1; i < 8; i += 1) {
    assert.equal(sched[i].iteration, i + 1);
    assert.equal(sched[i].parentWinner, 'latest');
    assert.equal(sched[i].cumulativeDeliveries, (i + 1) * 32);
  }

  // Clamps iterations into [1, 20]
  assert.equal(buildContinuousRunSchedule({ iterationsK: 99, deliveriesPerRun: 32, carryOverBest: true }).length, 20);
  assert.equal(buildContinuousRunSchedule({ iterationsK: 0, deliveriesPerRun: 32, carryOverBest: false }).length, 1);
});

test('buildHillClimbTrajectory tracks cumulative deliveries, decode deltas, Pareto VRAM gain, CC actions & IR links (Issue #258)', () => {
  const waves = [
    {
      wave_id: 'run5-1-baseline-climb',
      label: 'Run 5.1',
      campaign_group: 'run5-hillclimb',
      objective: 'Baseline hill-climb',
      dimension_shape: '4 × 4 × 4 = 64',
      target_profile: 'bluezone-sm89',
      model: 'Granite-4.0-H-Tiny',
      parent_winner: null,
      disjoint: true,
      tlc_passed: true,
      updated_at: 1797013000,
      updated_at_iso: '2026-12-11T13:00:00Z',
      files: ['wave-handoff.json', 'scheduler_dag_ir.json'],
      stock_baseline_decode: 298.6,
      stock_baseline_vram_mib: 4893,
      best_candidate_id: 'w51_best',
      best_quant: 'Q2_K',
      best_decode_tok_s: 340.0,
      best_speedup_x: 1.1386,
      best_vram_mib: 3325,
      planned_deliveries: 64,
      evaluated_count: 64,
      total_candidates: 64,
      pruned_count: 8,
      cc_actions: [{ cc: 'backend.build_moe_fuser', version: '1.0.0', role: 'Build', action: 'create' }],
      ir_artifacts: [{ name: 'scheduler_dag_ir.json', kind: 'ir', label: 'DAG IR' }],
      report_artifacts: [{ name: 'Run_5_1_to_5_4_Engineering_Report.html', kind: 'html', label: 'Engineering Report (HTML)', scope: 'campaign' }],
      candidates: [],
      pruned_decisions: [],
    },
    {
      wave_id: 'run5-2-bigjump-blocks',
      label: 'Run 5.2',
      campaign_group: 'run5-hillclimb',
      objective: 'Big-Jump MoE + Mamba2',
      dimension_shape: '5 × 4 × 4 = 80',
      target_profile: 'bluezone-sm89',
      model: 'Granite-4.0-H-Tiny',
      parent_winner: 'w51_best',
      disjoint: true,
      tlc_passed: true,
      updated_at: 1797014000,
      updated_at_iso: '2026-12-11T13:15:00Z',
      files: ['wave-handoff.json', 'scheduler_dag_ir.json'],
      stock_baseline_decode: 298.6,
      stock_baseline_vram_mib: 4893,
      best_candidate_id: 'w52_bigjump',
      best_quant: 'Q2_K',
      best_decode_tok_s: 492.8,
      best_speedup_x: 1.6504,
      best_vram_mib: 3111,
      planned_deliveries: 64,
      evaluated_count: 64,
      total_candidates: 64,
      pruned_count: 16,
      cc_actions: [{ cc: 'backend.build_moe_fuser', version: '1.1.0', role: 'Build', action: 'upgrade' }],
      ir_artifacts: [{ name: 'scheduler_dag_ir.json', kind: 'ir', label: 'DAG IR' }],
      report_artifacts: [{ name: 'Run_5_1_to_5_4_Engineering_Report.html', kind: 'html', label: 'Engineering Report (HTML)', scope: 'campaign' }],
      candidates: [],
      pruned_decisions: [],
    },
  ];

  const traj = buildHillClimbTrajectory(waves, HARDWARE_MODEL_PROFILES['bluezone-sm89']);
  assert.equal(traj.points.length, 2);
  assert.equal(traj.points[0].shortTag, 'Run 5.1');
  assert.equal(traj.points[1].shortTag, 'Run 5.2');
  assert.equal(traj.totalCumulativeDeliveries, 128);
  assert.equal(traj.peakDecodeTokS, 492.8);
  assert.equal(traj.totalDecodeGainTokS, 152.8);
  assert.equal(traj.points[1].deltaDecodeTokS, 152.8);
  assert.equal(traj.points[1].paretoVramGainMib, 1782);
  assert.equal(traj.points[0].ccActions[0].action, 'create');
  assert.equal(traj.points[1].ccActions[0].action, 'upgrade');
  assert.equal(traj.points[1].reportArtifacts[0].kind, 'html');
});

test('issues #453, #459, #471: human-readable IDs, TaskGraph layout, default profile, and primary model ordering', () => {
  assert.equal(
    formatHumanCampaignLabel({
      campaign_id: 'crun-04db60dd2349',
      model_id: 'ibm-granite/granite-4.0-h-tiny',
      current_iteration: 1,
      iterations_k: 3,
      dimension_shape: { C: 4, D: 1, R: 2 },
      deliveries_per_run: 16,
    }),
    'Granite-4.0-H-Tiny · Iter 1/3 · 4×1×2 · 16 deliveries',
  );

  assert.equal(
    formatHumanMachineId('gui-wave-crun-04db60dd2349-iter1-batch2-plan-20261216T102416Z-ea5af8', {
      model: 'Granite-4.0-H-Tiny',
      kind: 'plan',
    }),
    'Granite-4.0-H-Tiny · Iter 1 · Batch 2 · Plan · Dec 16 10:24',
  );

  assert.equal(
    formatHumanLabRequestLabel({ request_id: 'labreq-858c2a11223344', task_id: null, package_id: null }),
    'Lab Verification #858c2a',
  );

  assert.equal(
    formatHumanWaveLabel({
      wave_id: 'gui-wave-crun-04db60dd2349-iter1',
      model: 'Granite-4.0-H-Tiny',
      dimension_shape: '4×1×2',
      planned_deliveries: 16,
    }),
    'Granite-4.0-H-Tiny · Iter 1 · 4×1×2 · 16 deliveries',
  );

  const layout = layoutTaskGraphNodes({
    source: 'planner_handoff',
    plan_id: 'plan-1',
    task_id: 'task-1',
    schema: 'factory.taskgraph/1',
    node_count: 4,
    nodes: [
      { node_id: 'inspect_engine', kind: 'inspect', title: 'Inspect', state: 'done', depends_on: [] },
      { node_id: 'integrate_moe', kind: 'integrate', title: 'MoE', state: 'proposed', depends_on: ['inspect_engine'] },
      { node_id: 'integrate_ssm', kind: 'integrate', title: 'SSM', state: 'proposed', depends_on: ['inspect_engine'] },
      { node_id: 'deliver_1', kind: 'deliver', title: 'Deliver', state: 'proposed', depends_on: ['integrate_moe', 'integrate_ssm'] },
    ],
  });
  assert.equal(layout.nodes.length, 4);
  assert.equal(layout.edges.length, 4);
  const byId = Object.fromEntries(layout.nodes.map((n) => [n.node.node_id, n]));
  assert.equal(byId.inspect_engine.layer, 0);
  assert.equal(byId.integrate_moe.layer, 1);
  assert.equal(byId.integrate_ssm.layer, 1);
  assert.equal(byId.deliver_1.layer, 2);
  assert.ok(byId.deliver_1.x > byId.integrate_moe.x);

  // Clean-checkout empty snapshot defaults to bluezone-sm89 (#459)
  assert.equal(resolveActiveHardwareProfile(null).profile.id, 'bluezone-sm89');

  // Primary model ordering puts IBM Granite-4.0-H-Tiny ahead of 350M draft models (#471)
  const sortedBz = sortModelsForTargetProfile(
    [
      { model_id: 'model/granite-4.0-h-350m', label: 'Granite 4.0 H 350m', architecture: 'hybrid', source: 'local_gguf', compatible_targets: ['bluezone-sm89'], packs: [] },
      { model_id: 'model/lfm2.5-350m', label: 'LFM2.5 350M', architecture: 'hybrid', source: 'local_gguf', compatible_targets: ['bluezone-sm89'], packs: [] },
      { model_id: 'model/granite-4.0-h-tiny', label: 'IBM Granite-4.0-H-Tiny', architecture: 'hybrid-moe', source: 'pack_catalog', compatible_targets: ['bluezone-sm89'], packs: [] },
      { model_id: 'model/lfm2.5-24b-a2b', label: 'LFM2.5-24B-A2B', architecture: 'hybrid-moe', source: 'pack_catalog', compatible_targets: ['bluezone-sm89'], packs: [] },
    ],
    'bluezone-sm89',
  );
  assert.equal(sortedBz[0].model_id, 'model/granite-4.0-h-tiny');
  assert.equal(sortedBz[1].model_id, 'model/lfm2.5-24b-a2b');
  assert.equal(sortedBz.at(-1).model_id, 'model/lfm2.5-350m');
});

test('issue #488 shows a GPU wait and reports incomplete delivery counts', () => {
  const campaign = {
    status: 'running',
    current_iteration: 1,
    iterations_k: 2,
    wave_attempts: [{ stage: 'lab_queued' }],
  };
  const waiting = deriveSimpleProgressState(campaign);
  assert.equal(waiting.headline, 'Waiting for GPUs');
  assert.equal(waiting.isRunning, true);
  assert.equal(waiting.activeStepIndex, 2);
  const failed = deriveSimpleProgressState({
    ...campaign,
    status: 'failed',
    wave_attempts: [{ stage: 'factory' }],
    error: 'Model endpoint unavailable.',
    actual_deliveries: 8,
    requested_deliveries: 16,
  });
  assert.equal(failed.isRunning, false);
  assert.match(failed.detail, /8 of 16 candidates delivered.*Model endpoint unavailable/);
  const queued = deriveSimpleProgressState({
    ...campaign,
    status: 'queued',
    deliveries_per_run: 8,
    wave_attempts: [],
  });
  assert.equal(queued.headline, 'Queued');
  assert.equal(queued.isRunning, true);
  assert.equal(queued.activeStepIndex, 0);
  assert.match(queued.detail, /Waiting for an available run slot/);
});

test('paused Factory campaigns cannot offer Stop After Round even when the last phase is running', () => {
  const paused = deriveSimpleProgressState({
    status: 'paused',
    phase: 'running',
    wave_attempts: [{ stage: 'factory', status: 'paused' }],
  });
  assert.equal(paused.stage, 'paused');
  assert.equal(paused.isRunning, false);
  assert.match(paused.headline, /paused/i);
  assert.match(paused.detail, /Intent/);
  assert.equal(paused.errorMessage, null);
});

test('issue #477: Simple 3-Step Optimize My Model routes, chat intent intake, clarification, progress, and results', () => {
  assert.equal(optimizeHref(), '#factory/optimize');
  assert.deepEqual(readFactoryEntry('#factory/optimize'), { view: 'optimize' });
  assert.deepEqual(readFactoryLocation('', '/optimize', ''), { view: 'optimize' });

  const catalog = [
    { model_id: 'model/granite-4.0-h-350m', label: 'Granite 4.0 H 350m', architecture: 'hybrid', source: 'local_gguf', compatible_targets: ['bluezone-sm89'], packs: [] },
    { model_id: 'model/granite-4.0-h-tiny', label: 'IBM Granite-4.0-H-Tiny', architecture: 'hybrid-moe', source: 'pack_catalog', compatible_targets: ['bluezone-sm89'], packs: [] },
    { model_id: 'model/lfm2.5-24b-a2b', label: 'LFM2.5-24B-A2B', architecture: 'hybrid-moe', source: 'pack_catalog', compatible_targets: ['bluezone-sm89'], packs: [] },
  ];

  const initial = defaultSimplePlan(catalog, 'bluezone-sm89');
  assert.equal(initial.modelId, 'model/granite-4.0-h-tiny');
  assert.equal(initial.targetProfile, 'bluezone-sm89');

  const clear = parseOptimizeChatMessage('Speed up LFM2.5-24B on Bluezone without losing accuracy, I have 45 minutes', catalog, initial);
  assert.equal(clear.needsClarification, false);
  assert.equal(clear.plan.modelId, 'model/lfm2.5-24b-a2b');
  assert.equal(clear.plan.budgetId, 'balanced');

  const ambiguous = parseOptimizeChatMessage('Optimize with Q4_K_M and Q2_K on Bluezone', catalog, initial);
  assert.equal(ambiguous.needsClarification, true);
  assert.ok((ambiguous.clarificationChoices?.length ?? 0) >= 2);

  const testingProg = deriveSimpleProgressState({
    campaign_id: 'crun-1',
    status: 'running',
    current_iteration: 1,
    iterations_k: 2,
    batch_progress: { planning_batch_current: 1, planning_batch_total: 2, active_parallel_builders: 0, build_completed: 2, build_total: 4, warm_build_cache_hits: 0, tier1_completed: 3, tier1_total: 8, tier2_completed: 1, tier2_total: 8, stage_label: 'Lab' },
  });
  assert.equal(testingProg.stage, 'testing');
  assert.equal(testingProg.activeStepIndex, 2);

  const res = extractBestSimpleResult(
    {
      cdr_waves: {
        waves: [
          {
            wave_id: 'w1',
            target_profile: 'bluezone-sm89',
            model: 'IBM Granite-4.0-H-Tiny',
            stock_baseline_decode: 298.6,
            best_decode_tok_s: 492.8,
            best_speedup_x: 1.65,
            best_candidate_id: 'cand-1',
            candidates: [{ id: 'cand-1', decode_tok_s: 492.8, parity: true, stage1: true }],
          },
        ],
      },
    },
    'bluezone-sm89',
  );
  assert.ok(res);
  assert.equal(res.beforeTokS, 298.6);
  assert.equal(res.afterTokS, 492.8);
  assert.equal(res.speedupX, 1.65);
  assert.equal(res.parityVerified, true);
});

test('issue #478: default landing route supports ?view=cockpit escape hatch and recent simple improvements', () => {
  assert.equal(readFactoryLocation('', '/', ''), undefined);
  assert.deepEqual(readFactoryLocation('', '/', '?view=cockpit'), { view: 'cockpit', loop: 'overview' });
  assert.deepEqual(readFactoryLocation('', '/', '?view=cockpit&loop=factory&sub=intent'), {
    view: 'cockpit',
    loop: 'factory',
    sub: 'intent',
  });
  assert.deepEqual(readFactoryLocation('', '/', '?loop=benchmark'), {
    view: 'cockpit',
    loop: 'benchmark',
  });
  assert.deepEqual(readFactoryLocation('', '/optimize', '?view=cockpit'), {
    view: 'cockpit',
    loop: 'overview',
  });
  assert.deepEqual(readFactoryLocation('', '/software-factory/cockpit', '?view=optimize'), {
    view: 'optimize',
  });

  const rows = extractRecentSimpleImprovements(
    {
      cdr_waves: {
        waves: [
          {
            wave_id: 'gui-wave-crun-old-iter1',
            target_profile: 'bluezone-sm89',
            model: 'IBM Granite-4.0-H-Tiny',
            stock_baseline_decode: 295.0,
            best_decode_tok_s: 450.0,
            best_speedup_x: 1.53,
            updated_at_iso: '2026-12-16T10:00:00Z',
            candidates: [{ id: 'c1', decode_tok_s: 450.0, parity: true, stage1: true }],
          },
          {
            wave_id: 'gui-wave-crun-new-iter1',
            target_profile: 'bluezone-sm89',
            model: 'LiquidAI LFM2.5-24B-A2B',
            stock_baseline_decode: 112.0,
            best_decode_tok_s: 168.0,
            best_speedup_x: 1.5,
            updated_at_iso: '2026-12-17T12:00:00Z',
            candidates: [{ id: 'c2', decode_tok_s: 168.0, parity: true, stage1: true }],
          },
        ],
      },
    },
    'bluezone-sm89',
  );
  assert.equal(rows.length, 2);
  assert.equal(rows[0].modelLabel, 'LiquidAI LFM2.5-24B-A2B');
  assert.equal(rows[1].modelLabel, 'IBM Granite-4.0-H-Tiny');
  assert.equal('wave_id' in rows[0], false);
});

test('non-Granite models (LFM2.5-24B-A2B, Qwen3-14B-Custom) remain visible on bluezone-sm89 when selected or in All scope', () => {
  const makeWave = (waveId, model, quant, decodeTokS) => ({
    wave_id: waveId,
    label: waveId,
    objective: `Optimize ${model} on bluezone-sm89`,
    dimension_shape: '4x2x2',
    target_profile: 'bluezone-sm89',
    model,
    parent_winner: null,
    disjoint: true,
    tlc_passed: true,
    updated_at: 1797100000,
    updated_at_iso: '2026-12-17T10:00:00Z',
    files: ['wave-handoff.json'],
    stock_baseline_decode: 200.0,
    best_candidate_id: `${waveId}_best`,
    best_quant: quant,
    best_decode_tok_s: decodeTokS,
    best_speedup_x: 1.25,
    best_vram_mib: 12800,
    evaluated_count: 1,
    total_candidates: 1,
    pruned_count: 0,
    candidates: [
      {
        id: `${waveId}_best`,
        quant,
        target_profile: 'bluezone-sm89',
        model,
        control: false,
        evaluated: true,
        decode_tok_s: decodeTokS,
        ttft_ms: 48.0,
        ttft_provenance: clientTiming,
        vram_peak_mib: 12800,
        speedup_x: 1.25,
        ci95: [1.2, 1.3],
        comparison_baseline: 'GPU stock',
        comparison_text: '1.250x',
        parity: true,
        stage1: true,
        eligible: true,
        is_pareto: true,
        stack: { C: 'fused_moe', D: quant, R: 'cuda_graph' },
        source: `${waveId}-leaderboard.json`,
      },
    ],
    pruned_decisions: [],
  });

  const lfmWave = makeWave('wave-lfm25-01', 'LFM2.5-24B-A2B', 'Q4_K_M', 284.5);
  const qwenWave = makeWave('wave-qwen3-01', 'Qwen3-14B-Custom', 'Q5_K_M', 72.4);
  const unknownWave = makeWave('wave-unknown-01', 'unknown', 'Q4_K_M', 999.0);

  const lfmOnlySnap = {
    loops: { lab: { targets: [] } },
    live_benchmark: { series: [] },
    cdr_waves: {
      active_profile: {
        target_profile: 'bluezone-sm89',
        model: 'LFM2.5-24B-A2B',
        source: 'wave:wave-lfm25-01',
      },
      waves: [lfmWave, unknownWave],
      carryover_progression: [],
    },
  };

  const resolvedLfm = resolveActiveHardwareProfile(lfmOnlySnap);
  assert.equal(resolvedLfm.hasBluezoneWaves, true);
  assert.equal(resolvedLfm.profile.id, 'bluezone-sm89');
  assert.equal(resolvedLfm.profile.model, 'LFM2.5-24B-A2B');
  assert.equal(matchesBenchmarkScope(lfmWave, resolvedLfm.profile), true);
  assert.equal(matchesBenchmarkScope({ target_profile: 'bluezone-sm89', model: 'model/lfm2.5-24b-a2b' }, resolvedLfm.profile), true);
  assert.equal(matchesBenchmarkScope(unknownWave, resolvedLfm.profile), false);
  assert.equal(matchesBenchmarkScope({ target_profile: 'bluezone-sm89', model: 'Different Granite Model' }, HARDWARE_MODEL_PROFILES['bluezone-sm89']), false);
  assert.equal(scopedWaveCandidates(lfmWave, resolvedLfm.profile).length, 1);

  const lfmGeom = computeWaveDualLogLogRoofline(lfmOnlySnap.cdr_waves.waves, resolvedLfm.profile);
  assert.equal(lfmGeom.points.length, 1);
  assert.equal(lfmGeom.points[0].candidate.id, 'wave-lfm25-01_best');
  assert.ok(lfmGeom.points[0].ceilingTokS > 0 && Number.isFinite(lfmGeom.points[0].ceilingTokS));

  const lfmTraj = buildHillClimbTrajectory(lfmOnlySnap.cdr_waves.waves, resolvedLfm.profile);
  assert.equal(lfmTraj.points.length, 1);
  assert.equal(lfmTraj.points[0].model, 'LFM2.5-24B-A2B');

  // Even without active_profile hint, a custom registered model on bluezone-sm89 must stay visible
  const qwenNoHintSnap = {
    loops: { lab: { targets: [] } },
    live_benchmark: { series: [] },
    cdr_waves: {
      active_profile: null,
      waves: [qwenWave],
      carryover_progression: [],
    },
  };
  const resolvedQwen = resolveActiveHardwareProfile(qwenNoHintSnap);
  assert.equal(resolvedQwen.hasBluezoneWaves, true);
  assert.equal(resolvedQwen.profile.id, 'bluezone-sm89');
  assert.equal(resolvedQwen.profile.model, 'Qwen3-14B-Custom');
  assert.equal(scopedWaveCandidates(qwenWave, resolvedQwen.profile).length, 1);
  const qwenGeom = computeWaveDualLogLogRoofline([qwenWave], resolvedQwen.profile);
  assert.equal(qwenGeom.points.length, 1);
  assert.equal(qwenGeom.points[0].quantKey, 'Q5_K_M');

  // Selecting All/Any scope includes both LFM2.5 and custom Qwen3 while excluding unknown
  const mixedSnap = {
    loops: { lab: { targets: [] } },
    live_benchmark: { series: [] },
    cdr_waves: {
      active_profile: {
        target_profile: 'bluezone-sm89',
        model: 'Granite-4.0-H-Tiny',
        source: 'wave:granite',
      },
      waves: [lfmWave, qwenWave, unknownWave],
      carryover_progression: [],
    },
  };
  const resolvedAll = resolveActiveHardwareProfile(mixedSnap, 'bluezone-sm89', { modelOverride: '*' });
  assert.equal(matchesBenchmarkScope(lfmWave, resolvedAll.profile), true);
  assert.equal(matchesBenchmarkScope(qwenWave, resolvedAll.profile), true);
  assert.equal(matchesBenchmarkScope(unknownWave, resolvedAll.profile), false);
  assert.equal(matchesBenchmarkScope(lfmWave, HARDWARE_MODEL_PROFILES['bluezone-sm89'], '*'), true);
  assert.equal(matchesBenchmarkScope(qwenWave, HARDWARE_MODEL_PROFILES['bluezone-sm89'], 'Qwen3-14B-Custom'), true);
  const allGeom = computeWaveDualLogLogRoofline(mixedSnap.cdr_waves.waves, resolvedAll.profile);
  assert.deepEqual(
    allGeom.points.map((p) => p.candidate.id),
    ['wave-lfm25-01_best', 'wave-qwen3-01_best'],
  );
});

test('Cockpit Model Settings route and provider summary helpers support Codex + Gemini pool', () => {
  assert.equal(cockpitHref('settings'), '#factory/cockpit?loop=settings');
  assert.deepEqual(readFactoryEntry('#factory/cockpit?loop=settings'), {
    view: 'cockpit',
    loop: 'settings',
  });
  assert.equal(providerDisplayTitle('codex'), 'OpenAI / Codex');
  assert.equal(providerDisplayTitle('gemini'), 'Google / Gemini');

  const snap = {
    schema: 'factory.model-pool/1',
    providers: {
      codex: {
        provider: 'codex',
        display_name: 'Codex CLI',
        enabled: true,
        installed: true,
        cli_version: '0.178.0',
        state: 'ready',
        auth_mode: 'oauth',
        logged_in: true,
        account_hint: 'ChatGPT Subscription',
        key_hint: null,
        login_attempt_id: null,
        auth_url: null,
        error: null,
        quota_status: 'ok',
        models: ['gpt-6.2-sol'],
      },
      gemini: {
        provider: 'gemini',
        display_name: 'Gemini CLI',
        enabled: true,
        installed: true,
        cli_version: '0.14.0',
        state: 'ready',
        auth_mode: 'oauth',
        logged_in: true,
        account_hint: 'al***@example.com',
        key_hint: null,
        login_attempt_id: null,
        auth_url: null,
        error: null,
        quota_status: 'ok',
        models: ['gemini-2.5-pro', 'gemini-2.5-flash'],
      },
    },
    models: [],
    routing: {
      default_provider: 'gemini',
      default_model: 'gemini-2.5-pro',
      failover_enabled: true,
      role_models: {},
      gemini_models: ['gemini-2.5-pro', 'gemini-2.5-flash'],
      codex_models: ['gpt-6.2-sol'],
    },
    summary: {
      ready_count: 2,
      total_count: 2,
      active_default_provider: 'gemini',
      active_default_model: 'gemini-2.5-pro',
      failover_enabled: true,
    },
  };

  const sum = activePoolSummary(snap);
  assert.equal(sum.activeProvider, 'gemini');
  assert.equal(sum.activeModel, 'gemini-2.5-pro');
  assert.equal(sum.activeReady, true);
  assert.equal(sum.pillText, 'Gemini');
  assert.equal(defaultModelForProvider(snap, 'gemini'), 'gemini-2.5-pro');
  assert.equal(providerBadgeSpec(snap.providers.gemini).label, 'Connected');
  assert.equal(providerBadgeSpec({ ...snap.providers.gemini, quota_status: 'depleted' }).label, 'Quota Depleted');
  assert.match(providerErrorHint('CLI_NOT_INSTALLED', 'gemini') ?? '', /gemini-cli/);
  assert.match(providerErrorHint('QUOTA_DEPLETED', 'codex') ?? '', /Google \/ Gemini/);
  assert.match(providerErrorHint('OAUTH_DISABLED', 'gemini') ?? '', /FACTORY_GEMINI_ALLOW_OAUTH=1/);
  assert.match(providerErrorHint('LOGIN_EXPIRED', 'gemini') ?? '', /5 minutes/);
  assert.equal(isProviderOAuthEnabled({ ...snap.providers.gemini, oauth_enabled: false }), false);
  assert.equal(isProviderOAuthEnabled({ ...snap.providers.gemini, oauth_enabled: true }), true);
  assert.equal(isProviderOAuthEnabled(snap.providers.codex), true);
});

test('issue #510 (T4): simple results require explicit parity+stage1 proof and never fabricate Granite fallback', () => {
  const snapshotWithUnverified = {
    cdr_waves: {
      waves: [
        {
          wave_id: 'w-missing-cand',
          target_profile: 'bluezone-sm89',
          model: 'unknown',
          stock_baseline_decode: 200.0,
          best_decode_tok_s: 320.0,
          best_speedup_x: 1.6,
          best_candidate_id: 'cand-missing',
          candidates: [],
          updated_at_iso: '2026-12-21T10:00:00Z',
        },
        {
          wave_id: 'w-undef-flags',
          target_profile: 'bluezone-sm89',
          model: '',
          stock_baseline_decode: 200.0,
          best_decode_tok_s: 280.0,
          best_speedup_x: 1.4,
          best_candidate_id: 'cand-undef',
          candidates: [{ id: 'cand-undef', decode_tok_s: 280.0 }],
          updated_at_iso: '2026-12-21T11:00:00Z',
        },
        {
          wave_id: 'w-stage1-false',
          target_profile: 'bluezone-sm89',
          model: 'LiquidAI LFM2.5-24B-A2B',
          stock_baseline_decode: 110.0,
          best_decode_tok_s: 165.0,
          best_speedup_x: 1.5,
          best_candidate_id: 'cand-s1-false',
          candidates: [{ id: 'cand-s1-false', decode_tok_s: 165.0, parity: true, stage1: false }],
          updated_at_iso: '2026-12-21T12:00:00Z',
        },
      ],
    },
  };

  const best = extractBestSimpleResult(snapshotWithUnverified, 'bluezone-sm89');
  assert.ok(best);
  assert.equal(best.parityVerified, false);
  assert.equal(best.modelLabel, 'Unlabeled model');
  assert.notEqual(best.modelLabel, 'IBM Granite-4.0-H-Tiny');

  const recent = extractRecentSimpleImprovements(snapshotWithUnverified, 'bluezone-sm89', 4);
  assert.equal(recent.length, 3);
  assert.equal(recent[0].modelLabel, 'LiquidAI LFM2.5-24B-A2B');
  assert.equal(recent[0].parityVerified, false);
  assert.equal(recent[1].modelLabel, 'Unlabeled model');
  assert.equal(recent[1].parityVerified, false);
  assert.equal(recent[2].modelLabel, 'Unlabeled model');
  assert.equal(recent[2].parityVerified, false);

  // Selected-model scoping prevents showing another model's wave, while matching catalog ID + vendor-prefixed label
  const scopedNone = extractBestSimpleResult(snapshotWithUnverified, 'bluezone-sm89', 'IBM Granite-4.0-H-Tiny');
  assert.equal(scopedNone, null);
  assert.equal(extractBestSimpleResult(snapshotWithUnverified, 'bluezone-sm89', 'unknown'), null);
  assert.equal(extractBestSimpleResult(snapshotWithUnverified, 'bluezone-sm89', '///'), null);
  const scopedLfm = extractBestSimpleResult(snapshotWithUnverified, 'bluezone-sm89', ['model/lfm2.5-24b-a2b', 'LiquidAI LFM2.5-24B-A2B']);
  assert.ok(scopedLfm);
  assert.equal(scopedLfm.modelLabel, 'LiquidAI LFM2.5-24B-A2B');
  assert.equal(scopedLfm.parityVerified, false);

  const vendorPrefixedSnap = {
    cdr_waves: {
      waves: [
        {
          wave_id: 'w-granite-short',
          target_profile: 'bluezone-sm89',
          model: 'Granite-4.0-H-Tiny',
          stock_baseline_decode: 295.0,
          best_decode_tok_s: 586.0,
          best_speedup_x: 1.99,
          best_candidate_id: 'cand-g1',
          candidates: [{ id: 'cand-g1', decode_tok_s: 586.0, parity: true, stage1: true }],
        },
      ],
    },
  };
  const matchedGranite = extractBestSimpleResult(vendorPrefixedSnap, 'bluezone-sm89', ['model/granite-4.0-h-tiny', 'IBM Granite-4.0-H-Tiny']);
  assert.ok(matchedGranite);
  assert.equal(matchedGranite.afterTokS, 586.0);
  assert.equal(matchedGranite.parityVerified, true);

  // Family alias ("MiMo" <-> "model/mimo-v2.6-flash-mopd") matches while distinct suffix-sharing models do NOT collide
  const crossModelSnap = {
    cdr_waves: {
      waves: [
        {
          wave_id: 'w-mimo',
          target_profile: 'spark-gb10',
          model: 'MiMo',
          stock_baseline_decode: 40.0,
          best_decode_tok_s: 64.0,
          best_speedup_x: 1.6,
          best_candidate_id: 'cand-m1',
          candidates: [{ id: 'cand-m1', decode_tok_s: 64.0, parity: true, stage1: true }],
        },
        {
          wave_id: 'w-qwen-distill',
          target_profile: 'bluezone-sm89',
          model: 'Distill-Qwen3-8B',
          stock_baseline_decode: 100.0,
          best_decode_tok_s: 150.0,
          best_speedup_x: 1.5,
          best_candidate_id: 'cand-q1',
          candidates: [{ id: 'cand-q1', decode_tok_s: 150.0, parity: true, stage1: true }],
        },
      ],
    },
  };
  const matchedMimo = extractBestSimpleResult(crossModelSnap, 'spark-gb10', ['model/mimo-v2.6-flash-mopd', 'MiMo-V2.6-Flash-MOPD']);
  assert.ok(matchedMimo);
  assert.equal(matchedMimo.afterTokS, 64.0);
  const noSuffixCollision = extractBestSimpleResult(crossModelSnap, 'bluezone-sm89', ['model/qwen3-8b', 'Qwen3-8B']);
  assert.equal(noSuffixCollision, null);
});

test('OptimizeMyModelView preserves compatible model_id and custom edited goal when switching Target Machine', async () => {
  const { execFileSync } = await import('node:child_process');
  const { mkdirSync, rmSync } = await import('node:fs');
  const { join, resolve } = await import('node:path');
  const { pathToFileURL } = await import('node:url');

  const cacheDir = resolve('node_modules/.cache/cockpit-day5');
  mkdirSync(cacheDir, { recursive: true });
  const outfile = join(cacheDir, 'OptimizeMyModelView.test.mjs');
  const esbuildBin = resolve('node_modules/.bin', process.platform === 'win32' ? 'esbuild.cmd' : 'esbuild');
  try {
    execFileSync(
      esbuildBin,
      [
        'src/features/factoryRuns/cockpit/OptimizeMyModelView.tsx',
        '--bundle',
        '--packages=external',
        '--platform=node',
        '--format=esm',
        '--loader:.css=empty',
        '--define:import.meta.env.VITE_API_BASE=undefined',
        `--outfile=${outfile}`,
      ],
      { stdio: 'pipe', shell: process.platform === 'win32' },
    );
    const { resolvePlanForModelSwitch, resolvePlanForTargetSwitch } = await import(pathToFileURL(outfile).href);
    const models = [
      {
        model_id: 'model/granite-4.0-h-tiny',
        label: 'IBM Granite-4.0-H-Tiny',
        architecture: 'hybrid-moe',
        source: 'pack_catalog',
        compatible_targets: ['bluezone-sm89', 'spark-gb10'],
        packs: [],
      },
      {
        model_id: 'model/lfm2.5-24b-a2b',
        label: 'LFM2.5-24B-A2B',
        architecture: 'hybrid-moe',
        source: 'pack_catalog',
        compatible_targets: ['bluezone-sm89', 'spark-gb10'],
        packs: [],
      },
      {
        model_id: 'model/universal-custom',
        label: 'Universal Custom',
        architecture: 'dense',
        source: 'local_gguf',
        compatible_targets: [],
        packs: [],
      },
      {
        model_id: 'model/bluezone-only',
        label: 'Bluezone Only Model',
        architecture: 'dense',
        source: 'local_gguf',
        compatible_targets: ['bluezone-sm89'],
        packs: [],
      },
    ];

    // 1. Compatible model stays selected when switching target machine
    const selectedLfm = {
      targetProfile: 'bluezone-sm89',
      modelId: 'model/lfm2.5-24b-a2b',
      modelLabel: 'LFM2.5-24B-A2B',
      goal: 'Speed up LFM2.5-24B-A2B on Bluezone 2x RTX 4080 SUPER while keeping exact output accuracy.',
      preserveParity: true,
      budgetId: 'quick',
    };
    const switchedCompatible = resolvePlanForTargetSwitch(selectedLfm, models, 'spark-gb10', false);
    assert.equal(switchedCompatible.targetProfile, 'spark-gb10');
    assert.equal(switchedCompatible.modelId, 'model/lfm2.5-24b-a2b');
    assert.equal(switchedCompatible.modelLabel, 'LFM2.5-24B-A2B');
    assert.match(switchedCompatible.goal, /DGX Spark GB10/);

    // 2. Model with empty compatible_targets is treated as compatible and preserved
    const selectedUniversal = {
      ...selectedLfm,
      modelId: 'model/universal-custom',
      modelLabel: 'Universal Custom',
    };
    const switchedUniversal = resolvePlanForTargetSwitch(selectedUniversal, models, 'spark-gb10', false);
    assert.equal(switchedUniversal.modelId, 'model/universal-custom');
    assert.equal(switchedUniversal.modelLabel, 'Universal Custom');

    // 3. Manually edited goal text is preserved across target switch
    const customGoal = 'Keep decode latency under 8ms with zero parity regressions';
    const switchedCustomGoal = resolvePlanForTargetSwitch(
      { ...selectedLfm, goal: customGoal },
      models,
      'spark-gb10',
      true,
    );
    assert.equal(switchedCustomGoal.modelId, 'model/lfm2.5-24b-a2b');
    assert.equal(switchedCustomGoal.goal, customGoal);

    // 4. Incompatible model falls back to the first compatible model for the new target
    const selectedBzOnly = {
      ...selectedLfm,
      modelId: 'model/bluezone-only',
      modelLabel: 'Bluezone Only Model',
    };
    const switchedIncompatible = resolvePlanForTargetSwitch(selectedBzOnly, models, 'spark-gb10', false);
    assert.notEqual(switchedIncompatible.modelId, 'model/bluezone-only');
    assert.equal(switchedIncompatible.targetProfile, 'spark-gb10');
    assert.ok(
      models
        .find((m) => m.model_id === switchedIncompatible.modelId)
        .compatible_targets.includes('spark-gb10'),
    );

    // 5. Issue #599: Switching Model dropdown honors goalManuallyEdited
    const switchedModelPreservesGoal = resolvePlanForModelSwitch(
      { ...selectedLfm, goal: customGoal },
      models,
      'model/granite-4.0-h-tiny',
      true,
    );
    assert.equal(switchedModelPreservesGoal.modelId, 'model/granite-4.0-h-tiny');
    assert.equal(switchedModelPreservesGoal.goal, customGoal);

    const switchedModelUpdatesAutoGoal = resolvePlanForModelSwitch(
      selectedLfm,
      models,
      'model/granite-4.0-h-tiny',
      false,
    );
    assert.equal(switchedModelUpdatesAutoGoal.modelId, 'model/granite-4.0-h-tiny');
    assert.match(switchedModelUpdatesAutoGoal.goal, /IBM Granite-4\.0-H-Tiny/);
  } finally {
    rmSync(outfile, { force: true });
  }
});

test('issue #599: detectIntakePromptConflicts and resolveIntakeLaunchOverrides prevent silent model/quant/target clobber', () => {
  const catalogModels = [
    {
      model_id: 'model/granite-4.0-h-tiny',
      label: 'IBM Granite-4.0-H-Tiny',
      architecture: 'hybrid-moe',
      source: 'pack_catalog',
      compatible_targets: ['bluezone-sm89'],
      packs: [
        { pack_id: 'granite-q4km', label: 'Q4_K_M', quant: 'Q4_K_M', target_profile: 'bluezone-sm89', compatible_targets: ['bluezone-sm89'], verification_status: 'verified', staged_locally: true, source: 'catalog' },
        { pack_id: 'granite-q2k', label: 'Q2_K', quant: 'Q2_K', target_profile: 'bluezone-sm89', compatible_targets: ['bluezone-sm89'], verification_status: 'verified', staged_locally: true, source: 'catalog' },
      ],
    },
    {
      model_id: 'model/lfm2.5-24b-a2b',
      label: 'LFM2.5-24B-A2B',
      architecture: 'hybrid-moe',
      source: 'pack_catalog',
      compatible_targets: ['bluezone-sm89'],
      packs: [
        { pack_id: 'lfm-qad-q2kl', label: 'QAD-Q2_K_L', quant: 'QAD-Q2_K_L', target_profile: 'bluezone-sm89', compatible_targets: ['bluezone-sm89'], verification_status: 'verified', staged_locally: true, source: 'catalog' },
      ],
    },
    {
      model_id: 'model/mimo-v2.6-flash-mopd',
      label: 'MiMo-V2.6-Flash-MOPD',
      architecture: 'moe',
      source: 'pack_catalog',
      compatible_targets: ['spark-gb10'],
      packs: [
        { pack_id: 'mimo-uniform-iq2xs', label: 'uniform-iq2-xs', quant: 'uniform-iq2-xs', target_profile: 'spark-gb10', compatible_targets: ['spark-gb10'], verification_status: 'verified', staged_locally: true, source: 'catalog' },
      ],
    },
  ];
  const granite = catalogModels[0];
  const lfm = catalogModels[1];

  // Model + dynamic quant (QAD-Q2_K_L) conflict against activeModel=granite
  const conflicts = detectIntakePromptConflicts({
    prompt: 'Optimize LFM2.5-24B-A2B QAD-Q2_K_L on bluezone-sm89',
    targetProfile: 'bluezone-sm89',
    activeModel: granite,
    weightQuant: 'auto',
    kvCache: 'auto',
    catalogModels,
  });
  assert.deepEqual(
    conflicts.map((c) => c.kind).sort(),
    ['model', 'weight_quant'],
  );
  assert.equal(conflicts.find((c) => c.kind === 'weight_quant')?.promptValue, 'QAD-Q2_K_L');

  // Target profile + uniform-iq2-xs + KV mismatch all detected together
  const allFour = detectIntakePromptConflicts({
    prompt: 'Optimize MiMo uniform-iq2-xs on spark-gb10 with q8_0 KV cache',
    targetProfile: 'bluezone-sm89',
    activeModel: granite,
    weightQuant: 'Q4_K_M',
    kvCache: 'f16',
    catalogModels,
  });
  assert.deepEqual(
    allFour.map((c) => c.kind).sort(),
    ['kv_cache', 'model', 'target_profile', 'weight_quant'],
  );

  // Clean matching prompt produces zero false positives (including llama.cpp engine mention and Q4_K_M/Q2_K strata)
  const clean = detectIntakePromptConflicts({
    prompt: 'Accelerate Granite-4.0-H-Tiny on bluezone-sm89 in llama.cpp across Q4_K_M and Q2_K strata with exact greedy parity',
    targetProfile: 'bluezone-sm89',
    activeModel: granite,
    weightQuant: 'auto',
    kvCache: 'auto',
    catalogModels,
  });
  assert.deepEqual(clean, []);

  // resolveIntakeLaunchOverrides: never auto-injects model_id/pack_id when prompt targets another model
  const noAutoInject = resolveIntakeLaunchOverrides({
    prompt: 'Optimize LFM2.5-24B-A2B QAD-Q2_K_L on bluezone-sm89',
    activeModel: granite,
    activePack: granite.packs[0],
    modelManuallySelected: false,
    packManuallySelected: false,
    followPromptAuto: false,
    promptManuallyEdited: true,
    weightQuant: 'auto',
    kvCache: 'auto',
    catalogModels,
  });
  assert.equal(noAutoInject.model_id, undefined);
  assert.equal(noAutoInject.pack_id, undefined);

  // freshBluezone does not hardcode Q4_K_M/f16 when prompt was manually edited
  const freshCustom = resolveIntakeLaunchOverrides({
    prompt: 'Optimize LFM2.5-24B-A2B QAD-Q2_K_L on bluezone-sm89',
    activeModel: granite,
    activePack: granite.packs[0],
    promptManuallyEdited: true,
    weightQuant: 'auto',
    kvCache: 'auto',
    freshBluezone: true,
    catalogModels,
  });
  assert.equal(freshCustom.weight_quant, undefined);
  assert.equal(freshCustom.kv_cache, undefined);

  // Explicit user model selection is preserved when non-contradictory, without auto-injecting pack_id
  const explicitModel = resolveIntakeLaunchOverrides({
    prompt: 'Maximize decode throughput with exact greedy parity',
    activeModel: lfm,
    activePack: lfm.packs[0],
    selectedModelId: lfm.model_id,
    modelManuallySelected: true,
    packManuallySelected: false,
    weightQuant: 'auto',
    kvCache: 'auto',
    catalogModels,
  });
  assert.equal(explicitModel.model_id, 'model/lfm2.5-24b-a2b');
  assert.equal(explicitModel.pack_id, undefined);

  // Follow Prompt (Auto) clears all overrides
  const followAuto = resolveIntakeLaunchOverrides({
    prompt: 'Optimize LFM2.5-24B-A2B QAD-Q2_K_L on bluezone-sm89',
    activeModel: granite,
    activePack: granite.packs[0],
    selectedModelId: granite.model_id,
    selectedPackId: granite.packs[0].pack_id,
    modelManuallySelected: true,
    packManuallySelected: true,
    followPromptAuto: true,
    weightQuant: 'Q4_K_M',
    kvCache: 'f16',
    catalogModels,
  });
  assert.deepEqual(followAuto, {});
});

test('issue #599: unified error normalization covers 401 bridge_auth_required, 400 invalid_model, 413, 409, 422, 403 without stale :18768 copy', () => {
  const bridge401 = formatRunLaunchError({ status: 401, code: 'bridge_auth_required', detail: 'bridge_auth_required' });
  assert.equal(bridge401.tone, 'err');
  assert.match(bridge401.message, /agy relay auth token out of sync.*bluezone-e2e\.ps1 agy/);

  const operator401 = formatRunLaunchError({ status: 401, detail: 'Operator sign-in required' });
  assert.equal(operator401.tone, 'info');
  assert.match(operator401.message, /operator access/i);
  assert.doesNotMatch(operator401.message, /agy relay/);

  const invalidModel400 = formatRunLaunchError({ status: 400, code: 'invalid_model', detail: 'Pinned provider mismatch' });
  assert.match(invalidModel400.message, /Model routing mismatch.*Settings → Model Accounts.*FACTORY_MODEL_POOL_ROOT/);

  const tooLarge413 = formatRunLaunchError({ status: 413, detail: 'payload_too_large' });
  assert.match(tooLarge413.message, /Request exceeded agy relay input size cap.*1 MB limit.*bluezone-e2e\.ps1 agy/);

  const conflict409 = formatRunLaunchError({
    status: 409,
    code: 'prompt_override_conflict',
    message: 'Prompt mentions LFM2.5 while model_id is granite',
    conflicts: [{ field: 'model_id', message: 'granite vs LFM2.5' }],
  });
  assert.match(conflict409.message, /Prompt\/override conflict:.*LFM2\.5/);

  const validation422 = formatRunLaunchError({ status: 422, detail: 'prompt: Field required', message: 'prompt: Field required' });
  assert.match(validation422.message, /Validation error: prompt: Field required/);

  const readOnly403 = formatRunLaunchError({ status: 403, detail: 'Read-only mode at /var/secret/token=xyz123' });
  assert.equal(readOnly403.tone, 'info');
  assert.match(readOnly403.message, /read-only/i);
  assert.doesNotMatch(readOnly403.message, /\/var\/secret|xyz123/);

  const turnFailed = formatRunLaunchError({ status: 502, detail: 'TURN_FAILED quota depleted' });
  assert.doesNotMatch(turnFailed.message, /:18768|studio-route\.env/);

  assert.match(
    describeWaveErrorRemediation({ errorId: 'bridge_auth_required', reason: '401 bridge_auth_required' }) ?? '',
    /agy relay auth token out of sync.*bluezone-e2e\.ps1 agy/,
  );
  assert.match(
    describeWaveErrorRemediation({ reason: 'Pinned provider does not allow model' }) ?? '',
    /Model routing mismatch.*FACTORY_MODEL_POOL_ROOT/,
  );
  assert.match(
    describeWaveErrorRemediation({ reason: 'HTTP 413 max_input_bytes exceeded' }) ?? '',
    /Request exceeded agy relay input size cap.*1 MB limit/,
  );
  assert.match(
    describeWaveErrorRemediation({ errorId: 'prompt_override_conflict', reason: 'conflict' }) ?? '',
    /Follow Prompt \(Auto\)/,
  );
  assert.match(
    describeWaveErrorRemediation({ reason: 'HTTP 422 validation error' }) ?? '',
    /HTTP 422/,
  );
});

test('issue #608: deriveSimpleProgressState maps cancelled (isRunning:false), cancelling, and awaiting_lifecycle accurately', () => {
  const baseCampaign = {
    campaign_id: 'crun-608-test',
    current_iteration: 2,
    completed_iterations: 1,
    iterations_k: 4,
    deliveries_per_run: 16,
    iterations: [
      { iteration: 1, status: 'completed', note: '' },
      { iteration: 2, status: 'awaiting_lifecycle', note: 'Waiting for CC admission release' },
    ],
    wave_attempts: [{ stage: 'planner', reason: 'Waiting for eligible release' }],
  };

  // Seeded negative control: cancelled MUST NOT report isRunning:true or Preparing
  const cancelled = deriveSimpleProgressState({
    ...baseCampaign,
    status: 'cancelled',
    actual_deliveries: 3,
    requested_deliveries: 16,
    wave_attempts: [{ stage: 'lab', reason: 'Stopped by operator' }],
  });
  assert.equal(cancelled.isRunning, false);
  assert.equal(cancelled.stage, 'cancelled');
  assert.equal(cancelled.activeStepIndex, -1);
  assert.equal(cancelled.headline, 'Optimization cancelled');
  assert.notEqual(cancelled.headline, 'Preparing');
  assert.match(cancelled.detail, /3 of 16 candidates delivered before cancellation/);
  assert.match(cancelled.detail, /Stopped by operator/);

  // cancelling remains isRunning:true with explicit Cancelling headline and accurate stage
  const cancellingLab = deriveSimpleProgressState({
    ...baseCampaign,
    status: 'cancelling',
    phase: 'lab',
    wave_attempts: [{ stage: 'lab' }],
  });
  assert.equal(cancellingLab.isRunning, true);
  assert.equal(cancellingLab.stage, 'testing');
  assert.equal(cancellingLab.activeStepIndex, 2);
  assert.equal(cancellingLab.headline, 'Cancelling…');

  const cancellingPlan = deriveSimpleProgressState({
    ...baseCampaign,
    status: 'cancelling',
    phase: 'planner',
    wave_attempts: [{ stage: 'planner' }],
  });
  assert.equal(cancellingPlan.isRunning, true);
  assert.equal(cancellingPlan.stage, 'designing');
  assert.equal(cancellingPlan.activeStepIndex, 1);

  // awaiting_lifecycle is parked (isRunning:false) at Designing with lifecycle headline
  const awaiting = deriveSimpleProgressState({
    ...baseCampaign,
    status: 'awaiting_lifecycle',
  });
  assert.equal(awaiting.isRunning, false);
  assert.equal(awaiting.stage, 'awaiting_lifecycle');
  assert.equal(awaiting.activeStepIndex, 1);
  assert.equal(awaiting.headline, 'Waiting for lifecycle release');
  assert.match(awaiting.detail, /Waiting for eligible release/);

  // activeContinuousCampaign includes cancelling, excludes cancelled & awaiting_lifecycle
  assert.ok(
    activeContinuousCampaign({
      continuous_runs: {
        active_campaign_id: 'crun-1',
        campaigns: [{ campaign_id: 'crun-1', status: 'cancelling' }],
      },
    }),
  );
  assert.equal(
    activeContinuousCampaign({
      continuous_runs: {
        active_campaign_id: 'crun-2',
        campaigns: [{ campaign_id: 'crun-2', status: 'cancelled' }],
      },
    }),
    undefined,
  );
  assert.equal(
    activeContinuousCampaign({
      continuous_runs: {
        active_campaign_id: 'crun-3',
        campaigns: [{ campaign_id: 'crun-3', status: 'awaiting_lifecycle' }],
      },
    }),
    undefined,
  );
});

test('issue #608: formatDeploymentBadge formats tree_sha, base_sha fallback, and mixed number/{pr,sha} merged_prs', () => {
  assert.equal(formatDeploymentBadge(null), null);
  assert.equal(formatDeploymentBadge({}), null);

  const badge = formatDeploymentBadge({
    schema: 'factory.cockpit-deployment/1',
    release: 'm2-rc-608',
    port: 19210,
    base_ref: 'origin/M2',
    base_sha: '0f7ef9a1d0000000',
    tree_sha: 'abcdef1234567890',
    merged_prs: [609, { pr: 608, sha: '998877665544' }],
    deployed_at: '2026-12-24T20:00:00Z',
    dist_source: 'frontend/dist',
    host: 'bluezone',
    read_only: false,
    source: 'manifest',
  });
  assert.ok(badge);
  assert.equal(badge.shortSha, 'abcdef12');
  assert.equal(badge.label, 'abcdef12');
  assert.deepEqual(badge.mergedPrLabels, ['#609', '#608@9988776']);
  assert.match(badge.tooltip, /Release: m2-rc-608/);
  assert.match(badge.tooltip, /#609, #608@9988776/);
  assert.match(badge.tooltip, /Port: :19210/);
  assert.match(badge.tooltip, /Source: manifest/);

  const baseFallback = formatDeploymentBadge({
    base_sha: '0f7ef9a1d111',
    tree_sha: null,
    read_only: true,
    port: 19212,
  });
  assert.ok(baseFallback);
  assert.equal(baseFallback.shortSha, '0f7ef9a1');
  assert.equal(baseFallback.label, '0f7ef9a1 · RO');
  assert.match(baseFallback.tooltip, /:19212 \(read-only\)/);
});

test('provider agy labels/summary never fall back to Codex, and FACTORY_GEMINI_ALLOW_OAUTH copy reflects enabled-by-default', () => {
  assert.equal(providerDisplayTitle('agy'), 'Antigravity (agy)');
  assert.equal(providerShortLabel('agy'), 'AGY');
  assert.notEqual(providerDisplayTitle('agy'), 'OpenAI / Codex');
  assert.notEqual(providerShortLabel('agy'), 'Codex');

  const agySnap = {
    schema: 'factory.model-pool/1',
    providers: {
      codex: {
        provider: 'codex',
        display_name: 'Codex CLI',
        enabled: true,
        installed: true,
        cli_version: '0.178.0',
        state: 'signed_out',
        auth_mode: 'none',
        logged_in: false,
        account_hint: null,
        key_hint: null,
        login_attempt_id: null,
        auth_url: null,
        error: null,
        quota_status: 'unknown',
        models: ['gpt-6.2-sol'],
      },
      agy: {
        provider: 'agy',
        display_name: 'Antigravity (agy)',
        enabled: true,
        installed: true,
        cli_version: '1.0.0',
        state: 'ready',
        auth_mode: 'bridge',
        logged_in: true,
        account_hint: 'local agy relay',
        key_hint: null,
        login_attempt_id: null,
        auth_url: null,
        error: null,
        quota_status: 'ok',
        models: ['gemini-4-pro'],
      },
    },
    models: [{ id: 'gemini-4-pro', provider: 'agy', ready: true, state: 'ready' }],
    routing: {
      default_provider: 'agy',
      default_model: 'gemini-4-pro',
      failover_enabled: false,
      role_models: {},
      gemini_models: [],
      codex_models: ['gpt-6.2-sol'],
      agy_models: ['gemini-4-pro'],
    },
    summary: {
      ready_count: 1,
      total_count: 2,
      active_default_provider: 'agy',
      active_default_model: 'gemini-4-pro',
      failover_enabled: false,
    },
  };

  const sum = activePoolSummary(agySnap);
  assert.equal(sum.activeProvider, 'agy');
  assert.equal(sum.activeModel, 'gemini-4-pro');
  assert.equal(sum.activeReady, true);
  assert.equal(sum.pillText, 'AGY');
  assert.notEqual(sum.pillText, 'Codex');
  assert.equal(defaultModelForProvider(agySnap, 'agy'), 'gemini-4-pro');
  assert.equal(providerBadgeSpec({ ...agySnap.providers.agy, state: 'unavailable', logged_in: false }).label, 'Unavailable');

  const oauthDisabledHint = providerErrorHint('OAUTH_DISABLED', 'gemini') ?? '';
  assert.match(oauthDisabledHint, /FACTORY_GEMINI_ALLOW_OAUTH is enabled by default/i);
  assert.doesNotMatch(oauthDisabledHint, /turned off by default|disabled by shared-host policy/i);
});

test('QAD-Q2_K_L weight_quant and optional positive integer attempt_budget work cleanly in launch overrides', () => {
  assert.equal(parseOptionalAttemptBudget(undefined), undefined);
  assert.equal(parseOptionalAttemptBudget(null), undefined);
  assert.equal(parseOptionalAttemptBudget(''), undefined);
  assert.equal(parseOptionalAttemptBudget('0'), undefined);
  assert.equal(parseOptionalAttemptBudget(0), undefined);
  assert.equal(parseOptionalAttemptBudget(-4), undefined);
  assert.equal(parseOptionalAttemptBudget(3.5), undefined);
  assert.equal(parseOptionalAttemptBudget('abc'), undefined);
  assert.equal(parseOptionalAttemptBudget(12), 12);
  assert.equal(parseOptionalAttemptBudget('24'), 24);

  const withBudgetAndQuant = resolveIntakeLaunchOverrides({
    prompt: 'Optimize LFM2.5-24B-A2B QAD-Q2_K_L on bluezone-sm89',
    weightQuant: 'QAD-Q2_K_L',
    kvCache: 'auto',
    attemptBudget: '12',
  });
  assert.equal(withBudgetAndQuant.weight_quant, 'QAD-Q2_K_L');
  assert.equal(withBudgetAndQuant.attempt_budget, 12);

  const withoutBudget = resolveIntakeLaunchOverrides({
    prompt: 'Optimize LFM2.5-24B-A2B QAD-Q2_K_L on bluezone-sm89',
    weightQuant: 'QAD-Q2_K_L',
    kvCache: 'auto',
    attemptBudget: '',
  });
  assert.equal(withoutBudget.weight_quant, 'QAD-Q2_K_L');
  assert.equal('attempt_budget' in withoutBudget, false);
});
