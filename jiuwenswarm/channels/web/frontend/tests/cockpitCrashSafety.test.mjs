import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import test from 'node:test';
import React, { act } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { JSDOM } from 'jsdom';
import i18next from 'i18next';
import { I18nextProvider, initReactI18next } from 'react-i18next';

// Bootstrap a DOM environment before importing react-dom/client (and modules that pull react-dom)
// so React 18 registers native textarea `input` listeners accurately under Node/jsdom.
const baseDom = new JSDOM('<!doctype html><html><body><div id="root"></div></body></html>', {
  url: 'http://localhost:5175/#factory/cockpit?loop=optimize',
});
globalThis.window = baseDom.window;
globalThis.document = baseDom.window.document;
Object.defineProperty(globalThis, 'navigator', { value: baseDom.window.navigator, configurable: true });
globalThis.HTMLElement = baseDom.window.HTMLElement;
globalThis.HTMLTextAreaElement = baseDom.window.HTMLTextAreaElement;
globalThis.HTMLSelectElement = baseDom.window.HTMLSelectElement;
globalThis.Element = baseDom.window.Element;
globalThis.Node = baseDom.window.Node;
globalThis.Event = baseDom.window.Event;
globalThis.CustomEvent = baseDom.window.CustomEvent;
globalThis.IS_REACT_ACT_ENVIRONMENT = true;

const { createRoot } = await import('react-dom/client');

const { CockpitErrorBoundary, safeRenderText, safeIsoTimestamp } = await import(
  '../node_modules/.cache/cockpit-crash-safety/CockpitErrorBoundary.mjs'
);
const { CdrWaveCarryoverPanel } = await import(
  '../node_modules/.cache/cockpit-crash-safety/CdrWaveCarryoverPanel.mjs'
);
const { CdrMatrixInspectorPanel } = await import(
  '../node_modules/.cache/cockpit-crash-safety/CdrMatrixInspectorPanel.mjs'
);
const { HillClimbTrajectoryPanel } = await import(
  '../node_modules/.cache/cockpit-crash-safety/HillClimbTrajectoryPanel.mjs'
);
const { WaveBenchmarkSummary } = await import(
  '../node_modules/.cache/cockpit-crash-safety/WaveBenchmarkSummary.mjs'
);
const { KernelProfileCard } = await import(
  '../node_modules/.cache/cockpit-crash-safety/KernelProfileCard.mjs'
);
const { CompiledTaskGraphCard } = await import(
  '../node_modules/.cache/cockpit-crash-safety/CompiledTaskGraphCard.mjs'
);
const { ThreeLoopFlywheelCanvas } = await import(
  '../node_modules/.cache/cockpit-crash-safety/ThreeLoopFlywheelCanvas.mjs'
);
const { CockpitKpiBar } = await import(
  '../node_modules/.cache/cockpit-crash-safety/CockpitKpiBar.mjs'
);
const { LineageInspectorModal } = await import(
  '../node_modules/.cache/cockpit-crash-safety/LineageInspectorModal.mjs'
);
const { ArtifactModal } = await import(
  '../node_modules/.cache/cockpit-crash-safety/ArtifactModal.mjs'
);
const { CopyableIdBadge } = await import(
  '../node_modules/.cache/cockpit-crash-safety/CopyableIdBadge.mjs'
);
const { LabWorkbenchPanel } = await import(
  '../node_modules/.cache/cockpit-crash-safety/LabWorkbenchPanel.mjs'
);
const { CdrWaveIntakeCard } = await import(
  '../node_modules/.cache/cockpit-crash-safety/CdrWaveIntakeCard.mjs'
);
const { CockpitShell } = await import(
  '../node_modules/.cache/cockpit-crash-safety/CockpitShell.mjs'
);
const { CockpitSettingsPanel } = await import(
  '../node_modules/.cache/cockpit-crash-safety/CockpitSettingsPanel.mjs'
);
const { cockpitApi } = await import(
  '../node_modules/.cache/cockpit-crash-safety/cockpitApi.mjs'
);
const { SoftwareFactoryPage } = await import(
  '../node_modules/.cache/cockpit-crash-safety/SoftwareFactoryPage.mjs'
);
const { ReplayEventsPanel } = await import(
  '../node_modules/.cache/cockpit-crash-safety/FactoryReplayEvidence.mjs'
);
const { RunOverview } = await import(
  '../node_modules/.cache/cockpit-crash-safety/RunOverview.mjs'
);
const { Receipt: CapsuleReceipt } = await import(
  '../node_modules/.cache/cockpit-crash-safety/CapsuleEvidence.mjs'
);
const { RunState } = await import(
  '../node_modules/.cache/cockpit-crash-safety/RunState.mjs'
);
const { activePoolSummary, providerErrorHint } = await import(
  '../node_modules/.cache/cockpit-crash-safety/modelSettingsModel.mjs'
);
const { buildCdrHeatmapModel } = await import(
  '../node_modules/.cache/cockpit-crash-safety/cdrHeatmapModel.mjs'
);
const {
  buildHillClimbTrajectory,
  describeWaveErrorRemediation,
  detectIntakePromptConflicts,
  findMatchingLineage,
  formatRunLaunchError,
  resolveActiveHardwareProfile,
} = await import('../node_modules/.cache/cockpit-crash-safety/cockpitModel.mjs');

async function withDom(url, run) {
  baseDom.reconfigure({ url });
  const container = baseDom.window.document.createElement('div');
  baseDom.window.document.body.appendChild(container);
  const root = createRoot(container);
  try {
    return await run({ dom: baseDom, container, root });
  } finally {
    await act(async () => {
      root.unmount();
    });
    container.remove();
  }
}

test.after(() => {
  baseDom.window.close();
});

test('safeRenderText and safeIsoTimestamp neutralize objects, FastAPI 422 arrays, {C,D,R} dicts, and bad dates', () => {
  assert.equal(safeRenderText({ C: 4, D: 1, R: 2 }), '4×1×2');
  assert.equal(
    safeRenderText([{ type: 'value_error', loc: ['body', 'lab_url'], msg: 'invalid url' }]),
    'lab_url: invalid url',
  );
  assert.equal(safeRenderText({ code: 'ERR', message: 'Boom' }), 'Boom');
  assert.equal(safeRenderText(null, 'fallback'), 'fallback');
  assert.equal(safeIsoTimestamp(1766500000), new Date(1766500000 * 1000).toISOString());
  assert.equal(safeIsoTimestamp('not-a-date', '—'), '—');
  assert.equal(safeIsoTimestamp(Number.NaN, '—'), '—');
});

test('Benchmark CDR components render {C, D, R} dict dimension_shape and partial wave fields without React #31 or TypeError', () => {
  const hw = resolveActiveHardwareProfile(null, 'bluezone-sm89').profile;
  const hostileWave = {
    wave_id: 'gui-wave-crun-deadbeef1234-iter1',
    status: 'completed',
    label: 'Hostile Wave',
    objective: 'test',
    dimension_shape: { C: 4, D: 1, R: 2 },
    target_profile: 'bluezone-sm89',
    model: 'granite-4.0-h-tiny',
    parent_winner: null,
    disjoint: true,
    tlc_passed: true,
    updated_at: null,
    updated_at_iso: null,
    files: ['wave-handoff.json'],
    stock_baseline_decode: 250,
    best_candidate_id: 'cand-1',
    best_quant: 'Q4_K_M',
    best_decode_tok_s: 310,
    best_speedup_x: undefined,
    best_vram_mib: undefined,
    evaluated_count: 1,
    total_candidates: 1,
    pruned_count: 0,
    sweep: {
      elapsed_s: undefined,
      wave_elapsed_s: undefined,
      resident: true,
      profiling: true,
      requested: 2,
      measured: 1,
      exact: 1,
      certified: 1,
      report_sha256: undefined,
    },
    candidates: [
      {
        id: 'cand-1',
        quant: 'Q4_K_M',
        source: 'wave',
        gpu: null,
        target_profile: 'bluezone-sm89',
        model: 'granite-4.0-h-tiny',
        stack: undefined,
        decode_tok_s: 310,
        ttft_ms: null,
        vram_peak_mib: undefined,
        speedup_x: undefined,
        ci95: null,
        comparison_baseline: null,
        comparison_text: '',
        control: false,
        evaluated: true,
        parity: true,
        stage1: true,
        eligible: true,
        is_pareto: true,
        stock_comparison: { decode_tok_s: 250, row: 0 },
      },
    ],
    pruned_decisions: undefined,
  };

  const carryoverHtml = renderToStaticMarkup(
    React.createElement(CdrWaveCarryoverPanel, {
      cdrWaves: { active_profile: null, waves: [hostileWave], carryover_progression: [] },
      activeProfile: hw,
    }),
  );
  assert.match(carryoverHtml, /4×1×2/);
  assert.doesNotMatch(carryoverHtml, /\[object Object\]/);

  const inspectorHtml = renderToStaticMarkup(
    React.createElement(CdrMatrixInspectorPanel, {
      waves: [hostileWave],
      activeProfile: hw,
    }),
  );
  assert.match(inspectorHtml, /4×1×2/);
  assert.doesNotMatch(inspectorHtml, /\[object Object\]/);

  const hillHtml = renderToStaticMarkup(
    React.createElement(HillClimbTrajectoryPanel, {
      waves: [hostileWave],
      activeProfile: hw,
    }),
  );
  assert.match(hillHtml, /4×1×2/);
  assert.doesNotMatch(hillHtml, /\[object Object\]/);

  const summaryHtml = renderToStaticMarkup(
    React.createElement(WaveBenchmarkSummary, { wave: hostileWave }),
  );
  assert.match(summaryHtml, /Dual-GPU measurements/);

  const heatmap = buildCdrHeatmapModel({
    source: 'cdr_report',
    wave_id: hostileWave.wave_id,
    deliveries_budget: 2,
    dimension_shape: { C: 4, D: 1, R: 2 },
    slots: [],
    funnel: {
      raw_total: 8,
      selected_top_k: 2,
      unique_source_builds: 1,
      rejection_samples: [{ stage: 'traits', combo_id: 'r1', reason: { code: 'X', message: 'bad combo' } }],
    },
    matrix: [],
    effectiveness: { delivered_combos: 2, measured_count: 0, compile_dedup_ratio: 1, filtered_out_combos: 6 },
  });
  assert.equal(heatmap.funnelStages[0].deltaLabel, 'Shape 4×1×2');

  const traj = buildHillClimbTrajectory([hostileWave], hw);
  assert.equal(traj.points[0].dimensionShape, '4×1×2');
});

test('Modals, overview panels, taskgraph, kernel profile, and settings helpers tolerate partial/malformed backend payloads', () => {
  const kpHtml = renderToStaticMarkup(
    React.createElement(KernelProfileCard, {
      profile: {
        profiler_tier: 'nsys',
        achieved_gbps: undefined,
        bottleneck_class: undefined,
        top_kernels: undefined,
        recommended_cc_targets: undefined,
      },
      peakBandwidth: 736,
    }),
  );
  assert.match(kpHtml, /Unavailable/);

  const graphHtml = renderToStaticMarkup(
    React.createElement(CompiledTaskGraphCard, {
      activeGraph: {
        task_id: 't1',
        nodes: [{ node_id: 'n1', kind: undefined, state: undefined, title: 'Step 1', depends_on: undefined }],
      },
      onOpenArtifact: () => {},
    }),
  );
  assert.match(graphHtml, /Compiled TaskGraph/);

  const lineageHtml = renderToStaticMarkup(
    React.createElement(LineageInspectorModal, {
      open: true,
      query: 'abc',
      lineage: {
        schema: 'lineage/1',
        lineage_id: 'lin-1',
        anchors: undefined,
        diagnoses: undefined,
        timeline: [{ loop: undefined, stage: 's1', event: 'ev1', timestamp: 'invalid-ts' }],
      },
      onClose: () => {},
      onNavigate: () => {},
    }),
  );
  assert.match(lineageHtml, /lin-1/);

  const artHtml = renderToStaticMarkup(
    React.createElement(ArtifactModal, {
      artifact: { filename: 'x.json', title: 'X', content: { nested: true }, kind: 'plan_json' },
      onClose: () => {},
    }),
  );
  assert.match(artHtml, /nested/);

  const badgeHtml = renderToStaticMarkup(React.createElement(CopyableIdBadge, { value: 12345 }));
  assert.match(badgeHtml, /12345/);

  const flywheelHtml = renderToStaticMarkup(
    React.createElement(ThreeLoopFlywheelCanvas, {
      snapshot: {
        kpi: {
          factory: { active_schedulers: 0 },
          lab: { online_devices: 0, status: 'offline' },
          rsi: { mode: { bad: true }, autonomy_level: { level: 1 }, pending_approvals: 0 },
          ie_per_hour: { window_1h: { ie_per_hour: 0 } },
        },
        live_benchmark: { series: [], latest_scorecard: { composite_pct: undefined, dimensions: {} } },
        loops: { factory: { runs: [] }, lab: { requests: [], status: 'offline' }, rsi: { status: 'offline' } },
      },
      selectedPoint: null,
      selectedLineage: { lineage_id: undefined },
      activeStep: 0,
      completedStep: 0,
      paused: false,
      onSelectStep: () => {},
      onNavigate: () => {},
    }),
  );
  assert.match(flywheelHtml, /RSI/);

  const kpiHtml = renderToStaticMarkup(
    React.createElement(CockpitKpiBar, {
      snapshot: null,
      activeStepLabel: 'Step 1/8',
      activeGenLabel: 'Standby',
      repoFactoryPct: null,
      onNavigate: () => {},
    }),
  );
  assert.match(kpiHtml, /Standby/);

  const poolSummary = activePoolSummary({ providers: undefined, routing: undefined, summary: undefined });
  assert.equal(poolSummary.activeProvider, 'codex');
  assert.equal(providerErrorHint([{ msg: 'bad field' }], 'gemini'), 'bad field');
  assert.ok(findMatchingLineage({ lineages: [{ lineage_id: undefined, anchors: undefined }] }, null, 'q'));

  const boundaryHtml = renderToStaticMarkup(
    React.createElement(
      CockpitErrorBoundary,
      { scope: 'Test Scope' },
      React.createElement('div', null, 'healthy child'),
    ),
  );
  assert.match(boundaryHtml, /healthy child/);
});

test('Issue #599 NC-1: CdrWaveIntakeCard detects model+quant conflicts, preserves user prompt on Target Profile switch, and clears overrides on Follow Prompt (Auto)', async () => {
  const origFetch = globalThis.fetch;
  const submittedPayloads = [];
  const catalogResponse = {
    schema: 'factory.model-catalog/1',
    generated_at_iso: '2026-12-24T00:00:00Z',
    targets: [
      { target_profile: 'bluezone-sm89', label: 'Bluezone 2x RTX 4080 SUPER' },
      { target_profile: 'spark-gb10', label: 'DGX Spark GB10' },
    ],
    models: [
      {
        model_id: 'model/granite-4.0-h-tiny',
        label: 'IBM Granite-4.0-H-Tiny',
        architecture: 'hybrid-moe',
        source: 'pack_catalog',
        compatible_targets: ['bluezone-sm89'],
        packs: [
          {
            pack_id: 'granite-q4km',
            label: 'Q4_K_M',
            quant: 'Q4_K_M',
            target_profile: 'bluezone-sm89',
            compatible_targets: ['bluezone-sm89'],
            verification_status: 'verified',
            staged_locally: true,
            source: 'catalog',
          },
        ],
      },
      {
        model_id: 'model/lfm2.5-24b-a2b',
        label: 'LFM2.5-24B-A2B',
        architecture: 'hybrid-moe',
        source: 'pack_catalog',
        compatible_targets: ['bluezone-sm89', 'spark-gb10'],
        packs: [
          {
            pack_id: 'lfm-qad-q2kl',
            label: 'QAD-Q2_K_L',
            quant: 'QAD-Q2_K_L',
            target_profile: 'bluezone-sm89',
            compatible_targets: ['bluezone-sm89'],
            verification_status: 'verified',
            staged_locally: true,
            source: 'catalog',
          },
        ],
      },
    ],
  };

  globalThis.fetch = async (url, init) => {
    const s = String(url);
    if (s.includes('/api/factory/cockpit/models')) {
      return new Response(JSON.stringify(catalogResponse), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    }
    if (s.includes('/api/factory/cockpit/continuous-runs') && init?.method === 'POST') {
      submittedPayloads.push(JSON.parse(String(init.body ?? '{}')));
      return new Response(
        JSON.stringify({
          schema: 'factory.continuous-run/1',
          campaign_id: 'crun-112233445566',
          prompt: submittedPayloads.at(-1).prompt,
          target_profile: submittedPayloads.at(-1).target_profile,
          dimension_shape: '4x2x4',
          iterations_k: 8,
          deliveries_per_run: 32,
          total_deliveries_budget: 256,
          carry_over_best: true,
          initial_parent_winner: null,
          status: 'running',
          current_iteration: 1,
          completed_iterations: 0,
          stop_after_current: false,
          created_at: 1766500000,
          created_at_iso: '2026-12-24T00:00:00Z',
          updated_at: 1766500000,
          updated_at_iso: '2026-12-24T00:00:00Z',
          iterations: [],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }
    return new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } });
  };

  try {
    await withDom('http://localhost:5175/#factory/cockpit?loop=factory&sub=intent', async ({ dom, container, root }) => {
      // Also verify hostile non-finite best_decode_tok_s does not throw in parentOptions
      const hostileCdrWaves = {
        active_profile: null,
        carryover_progression: [],
        waves: [
          {
            wave_id: 'wave-bad-num',
            label: 'Bad Wave',
            objective: 'test',
            dimension_shape: '4x1x2',
            target_profile: 'bluezone-sm89',
            model: 'Granite-4.0-H-Tiny',
            parent_winner: null,
            disjoint: true,
            tlc_passed: true,
            updated_at: null,
            updated_at_iso: null,
            files: [],
            stock_baseline_decode: null,
            best_candidate_id: 'cand-bad',
            best_quant: 'Q4_K_M',
            best_decode_tok_s: 'not-a-number',
            best_speedup_x: 'bad',
            best_vram_mib: null,
            evaluated_count: 0,
            total_candidates: 0,
            pruned_count: 0,
            candidates: [],
            pruned_decisions: [],
          },
        ],
      };

      await act(async () => {
        root.render(
          React.createElement(CdrWaveIntakeCard, {
            defaultProfile: 'bluezone-sm89',
            cdrWaves: hostileCdrWaves,
          }),
        );
        await new Promise((r) => setTimeout(r, 30));
      });

      const customPrompt = 'Optimize LFM2.5-24B-A2B QAD-Q2_K_L on bluezone-sm89';
      const textarea = container.querySelector('[data-testid="factory-runs-wave-intake-prompt"]');
      const taSetter = Object.getOwnPropertyDescriptor(dom.window.HTMLTextAreaElement.prototype, 'value').set;
      await act(async () => {
        taSetter.call(textarea, customPrompt);
        textarea.dispatchEvent(new dom.window.Event('input', { bubbles: true }));
      });

      // Conflict banner detects both model and QAD-Q2_K_L mismatch and blocks silent submission
      const conflictBanner = container.querySelector('[data-testid="cdr-override-conflict-warning"]');
      assert.ok(conflictBanner, 'Conflict banner must appear on model+quant mismatch');
      assert.match(conflictBanner.textContent, /LFM2\.5-24B-A2B/);
      assert.match(conflictBanner.textContent, /QAD-Q2_K_L/);
      const submitBtn = container.querySelector('[data-testid="factory-runs-continuous-run-submit"]');
      assert.equal(submitBtn.disabled, true, 'Submit must be blocked while conflict is unresolved');

      // Switching Target Profile preserves manually edited prompt verbatim
      const profileSelect = container.querySelector('[data-testid="wave-intake-profile"]');
      const selSetter = Object.getOwnPropertyDescriptor(dom.window.HTMLSelectElement.prototype, 'value').set;
      await act(async () => {
        selSetter.call(profileSelect, 'spark-gb10');
        profileSelect.dispatchEvent(new dom.window.Event('change', { bubbles: true }));
      });
      assert.equal(textarea.value, customPrompt);
      assert.match(container.querySelector('[data-testid="cdr-override-conflict-warning"]').textContent, /bluezone-sm89/);

      // Clicking Keep Selected Model/Overrides explicitly unblocks submit while preserving selected model_id
      const keepBtn = container.querySelector('[data-testid="cdr-conflict-keep-overrides-btn"]');
      await act(async () => {
        keepBtn.click();
      });
      assert.equal(submitBtn.disabled, false, 'Keep Selected Model/Overrides must unblock submit');

      // Clicking Follow Prompt (Auto) reconciles target, clears conflicting model/pack/quant/kv overrides, and unblocks submit
      const followBtn = container.querySelector('[data-testid="cdr-conflict-follow-prompt-btn"]');
      await act(async () => {
        followBtn.click();
      });
      assert.equal(profileSelect.value, 'bluezone-sm89');
      assert.equal(container.querySelector('[data-testid="cdr-override-conflict-warning"]'), null);
      assert.equal(submitBtn.disabled, false);

      await act(async () => {
        submitBtn.click();
        await new Promise((r) => setTimeout(r, 20));
      });
      assert.equal(submittedPayloads.length, 1);
      assert.equal(submittedPayloads[0].prompt, customPrompt);
      assert.equal(submittedPayloads[0].target_profile, 'bluezone-sm89');
      assert.equal(submittedPayloads[0].model_id, undefined);
      assert.equal(submittedPayloads[0].pack_id, undefined);
      assert.equal(submittedPayloads[0].weight_quant, undefined);
      assert.equal(submittedPayloads[0].kv_cache, undefined);
    });
  } finally {
    globalThis.fetch = origFetch;
  }

  // Pure helper also verifies conflict detection directly
  const directConflicts = detectIntakePromptConflicts({
    prompt: 'Optimize LFM2.5-24B-A2B QAD-Q2_K_L on bluezone-sm89',
    targetProfile: 'bluezone-sm89',
    activeModel: catalogResponse.models[0],
    weightQuant: 'auto',
    kvCache: 'auto',
    catalogModels: catalogResponse.models,
  });
  assert.deepEqual(directConflicts.map((c) => c.kind).sort(), ['model', 'weight_quant']);
});

test('Issue #599 NC-2: Malformed timestamps in LabWorkbenchPanel and sibling views never throw RangeError', async () => {
  const labHtml = renderToStaticMarkup(
    React.createElement(LabWorkbenchPanel, {
      snapshot: {
        schema: 'factory.cockpit-snapshot/1',
        generated_at: 1766500000,
        generated_at_iso: '2026-12-24T00:00:00Z',
        kpi: { factory: {}, lab: { online_devices: 1 }, rsi: {}, ie_per_hour: {} },
        live_benchmark: { series: [], roofline: { hardware_label: 'Bluezone' } },
        loops: {
          factory: { runs: [] },
          rsi: { status: 'offline' },
          lab: {
            status: 'live',
            source: 'remote_lab',
            requests: [],
            queue: {
              shared_pending: 0,
              devices: [
                {
                  target_id: 'bluezone-gpu0',
                  profile: 'bluezone-sm89',
                  gpu_uuid: 'GPU-BAD-TS',
                  observed_at: 'invalid-ts',
                  free_vram_bytes: 16 * 2 ** 30,
                  state: 'idle',
                  lease_owner: null,
                  queue_depth: 0,
                },
                {
                  target_id: 'bluezone-gpu1',
                  profile: 'bluezone-sm89',
                  gpu_uuid: 'GPU-OK-TS',
                  observed_at: '2026-12-20T12:34:56Z',
                  free_vram_bytes: 16 * 2 ** 30,
                  state: 'idle',
                  lease_owner: null,
                  queue_depth: 0,
                },
              ],
            },
          },
        },
      },
      subTab: 'split',
      selectedRequestId: null,
      onSelectRequest: () => {},
      onOpenArtifact: () => {},
      onNavigate: () => {},
    }),
  );
  assert.match(labHtml, /GPU-BAD-TS/);
  assert.match(labHtml, /Unknown/);
  assert.match(labHtml, /2026-12-20 12:34:56/);

  const replayHtml = renderToStaticMarkup(
    React.createElement(ReplayEventsPanel, {
      detail: {
        run: { id: 'r1', name: 'r1' },
        contract: {},
        graph: {},
        files: [],
        events: [{ id: 'ev-overflow', kind: 'obs', summary: 'overflow ts', created: 9e15 }],
        records: { tasks: [], decisions: [], observations: [], attempts: [], evaluations: [], uploads: [] },
      },
    }),
  );
  assert.match(replayHtml, /overflow ts/);

  const i18n = i18next.createInstance();
  await i18n.use(initReactI18next).init({ lng: 'en', resources: { en: { translation: {} } } });

  const overviewHtml = renderToStaticMarkup(
    React.createElement(
      I18nextProvider,
      { i18n },
      React.createElement(RunOverview, {
        detail: {
          run: { id: 'r1', name: 'r1', objective: 'test objective', created: 0 },
          contract: {},
          graph: {},
          files: [],
          events: [],
          records: { tasks: [] },
        },
        events: [{ id: 'ev-bad', kind: 'step', summary: 'bad created', created: Number.NaN }],
        onOpen: () => {},
        onOpenFile: () => {},
        stepPosition: '1/1',
      }),
    ),
  );
  assert.match(overviewHtml, /bad created/);

  const capsuleHtml = renderToStaticMarkup(
    React.createElement(
      I18nextProvider,
      { i18n },
      React.createElement(CapsuleReceipt, {
        capsule: {
          name: 'cc-test',
          digest: 'sha256:abc',
          evidence: {
            latest_verify_receipt: {
              run_id: 'r1',
              run_name: 'run-1',
              artifact_id: 'a1',
              path: 'p.json',
              release: 'sha256:abc',
              created: 9e15,
              integrity: 'verified',
              state: 'passed',
              done: true,
            },
          },
        },
        onArtifact: () => {},
      }),
    ),
  );
  assert.match(capsuleHtml, /run-1/);

  const runStateHtml = renderToStaticMarkup(
    React.createElement(RunState, {
      status: { state: 'running', by: 'scheduler', since: 9e15 },
      live: false,
      historical: false,
      actions: [],
      onRun: async () => ({ ok: true }),
    }),
  );
  assert.match(runStateHtml, /scheduler/);

  // Guardrail: zero raw `new Date(...).toISOString()` calls remain in the 5 hardened files
  for (const relPath of [
    'src/features/factoryRuns/cockpit/LabWorkbenchPanel.tsx',
    'src/features/factoryRuns/FactoryReplayEvidence.tsx',
    'src/features/factoryRuns/RunOverview.tsx',
    'src/features/factoryRuns/cc/CapsuleEvidence.tsx',
    'src/features/factoryRuns/views/RunState.tsx',
  ]) {
    const src = readFileSync(resolve(relPath), 'utf8');
    assert.doesNotMatch(src, /new Date\([^)]*\)\.toISOString\(/, `${relPath} must use safeIsoTimestamp()`);
  }
});

test('Issue #599 NC-3: startContinuousRun normalizes FastAPI 422 arrays, 413, 401 bridge_auth_required, 400 invalid_model, 409, and removes stale :18768 copy', async () => {
  const origFetch = globalThis.fetch;
  const basePayload = {
    prompt: 'Optimize Granite',
    target_profile: 'bluezone-sm89',
    iterations_k: 1,
    deliveries_per_run: 8,
    dimension_shape: '4x1x2',
    carry_over_best: false,
  };
  try {
    globalThis.fetch = async () =>
      new Response(JSON.stringify({ detail: [{ loc: ['body', 'prompt'], msg: 'Field required' }] }), {
        status: 422,
        headers: { 'Content-Type': 'application/json' },
      });
    const res422 = await cockpitApi.startContinuousRun(basePayload);
    assert.equal(res422.ok, false);
    assert.equal(res422.status, 422);
    assert.equal(res422.detail, 'prompt: Field required');
    assert.match(formatRunLaunchError(res422).message, /Validation error: prompt: Field required/);

    globalThis.fetch = async () =>
      new Response(JSON.stringify({ detail: 'payload_too_large' }), {
        status: 413,
        headers: { 'Content-Type': 'application/json' },
      });
    const res413 = await cockpitApi.startContinuousRun(basePayload);
    assert.equal(res413.status, 413);
    assert.match(formatRunLaunchError(res413).message, /Request exceeded agy relay input size cap.*1 MB limit/);

    globalThis.fetch = async () =>
      new Response(JSON.stringify({ detail: { code: 'bridge_auth_required', message: 'token out of sync' } }), {
        status: 401,
        headers: { 'Content-Type': 'application/json' },
      });
    const res401Bridge = await cockpitApi.startContinuousRun(basePayload);
    assert.equal(res401Bridge.code, 'bridge_auth_required');
    assert.match(formatRunLaunchError(res401Bridge).message, /agy relay auth token out of sync.*bluezone-e2e\.ps1 agy/);

    globalThis.fetch = async () =>
      new Response(JSON.stringify({ detail: { code: 'invalid_model', message: 'Pinned provider rejected model' } }), {
        status: 400,
        headers: { 'Content-Type': 'application/json' },
      });
    const res400Model = await cockpitApi.startContinuousRun(basePayload);
    assert.equal(res400Model.code, 'invalid_model');
    assert.match(formatRunLaunchError(res400Model).message, /Model routing mismatch.*FACTORY_MODEL_POOL_ROOT/);

    globalThis.fetch = async () =>
      new Response(
        JSON.stringify({
          detail: {
            code: 'prompt_override_conflict',
            message: 'Prompt requests LFM2.5 while model_id is granite',
            conflicts: [{ field: 'model_id', message: 'granite vs LFM2.5' }],
          },
        }),
        { status: 409, headers: { 'Content-Type': 'application/json' } },
      );
    const res409 = await cockpitApi.startContinuousRun(basePayload);
    assert.equal(res409.code, 'prompt_override_conflict');
    assert.match(formatRunLaunchError(res409).message, /Prompt\/override conflict:.*LFM2\.5/);

    assert.match(
      describeWaveErrorRemediation({ errorId: 'bridge_auth_required', reason: '401' }) ?? '',
      /bluezone-e2e\.ps1 agy/,
    );
    assert.match(
      describeWaveErrorRemediation({ reason: 'HTTP 413 payload_too_large' }) ?? '',
      /1 MB limit/,
    );
  } finally {
    globalThis.fetch = origFetch;
  }

  for (const relPath of [
    'src/features/factoryRuns/cockpit/CdrWaveIntakeCard.tsx',
    'src/features/factoryRuns/cockpit/OptimizeMyModelView.tsx',
    'src/features/factoryRuns/cockpit/cockpitModel.ts',
    'src/features/factoryRuns/cockpit/cockpitApi.ts',
  ]) {
    const src = readFileSync(resolve(relPath), 'utf8');
    assert.doesNotMatch(src, /:18768|studio-route\.env/, `${relPath} must not contain stale :18768 or studio-route.env copy`);
  }
});

test('Issue #599 NC-4: SoftwareFactoryPage tolerates undefined lab_report arrays, run_record, terminal_decision, and audit_links', async () => {
  const origFetch = globalThis.fetch;
  const i18n = i18next.createInstance();
  await i18n.use(initReactI18next).init({ lng: 'en', resources: { en: { translation: {} } } });

  globalThis.fetch = async (url) => {
    const s = String(url);
    if (s.includes('/api/factory/scheduler/runs/run-null-guard')) {
      return new Response(
        JSON.stringify({
          run_id: 'run-null-guard',
          task_id: 'task-null-guard',
          factory_home: '/tmp/home',
          mode: 'live',
          controller_running: false,
          paused: null,
          task: null,
          next_work: { runnable: [], to_finalize: [], waiting: {}, done: [], held: [], delivered: false },
          graph: {},
          nodes: [],
          turns: [],
          attempts: [],
          tlc_provenance: {},
          final_outputs: {
            release: null,
            lab_report: {
              schema: 'factory.lab-report/1',
              evidence_id: 'ev-1',
              valid: true,
              verdict: 'pass',
              arms: undefined,
              metrics: undefined,
              per_arm_metrics: undefined,
              checks: undefined,
            },
            terminal_decision: undefined,
            run_record: undefined,
            audit_links: undefined,
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }
    if (s.includes('/api/factory/scheduler/runs')) {
      return new Response(JSON.stringify({ runs: [], active_controllers: [] }), { status: 200 });
    }
    if (s.includes('/api/factory/planner/runs')) {
      return new Response(JSON.stringify({ runs: [], busy: [] }), { status: 200 });
    }
    if (s.includes('/api/factory/capsules')) {
      return new Response(JSON.stringify({ capsules: [] }), { status: 200 });
    }
    return new Response('{}', { status: 200 });
  };

  try {
    await withDom('http://localhost:5175/#factory/scheduler/run-null-guard', async ({ container, root }) => {
      await act(async () => {
        root.render(
          React.createElement(
            I18nextProvider,
            { i18n },
            React.createElement(SoftwareFactoryPage, {
              entry: { view: 'softwareFactory', stage: 'scheduler', runId: 'run-null-guard' },
            }),
          ),
        );
        await new Promise((r) => setTimeout(r, 40));
      });
      assert.ok(container.querySelector('[data-testid="sf-final-lab-report"]'), 'sf-final-lab-report must render without TypeError');
      assert.ok(container.querySelector('[data-testid="sf-final-audit-links"]'), 'sf-final-audit-links must render without TypeError');
    });
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('Issue #599 NC-5: Mounting CockpitShell on tab=optimize polls /api/factory/cockpit/snapshot once and CockpitSettingsPanel aborts in-flight fetch on unmount', async () => {
  const origFetch = globalThis.fetch;
  let snapshotFetches = 0;
  let providerFetches = 0;

  globalThis.fetch = async (url) => {
    const s = String(url);
    if (s.includes('/api/factory/cockpit/snapshot')) {
      snapshotFetches += 1;
      return new Response(
        JSON.stringify({
          schema: 'factory.cockpit-snapshot/1',
          generated_at: 1766500000,
          generated_at_iso: '2026-12-24T00:00:00Z',
          kpi: {
            factory: { status: 'live', active_intents: 0, active_plans: 0, active_schedulers: 0, total_runs: 0, delivery_count: 0, sealed_release_count: 0, tlc_pass_rate: null },
            lab: { status: 'live', queue_depth: 0, running_count: 0, reported_valid_count: 0, online_devices: 2, diagnosis_requests: 0 },
            rsi: { status: 'degraded_offline', autonomy_level: 'A1', mode: 'standby', pending_approvals: 0, codex_tokens_remaining: null, diagnosis_count: 0 },
            ie_per_hour: { window_1h: { ie_per_hour: 0 }, window_24h: { ie_per_hour: 0 }, total: {} },
          },
          live_benchmark: {
            series: [],
            latest_scorecard: {
              composite_pct: null,
              headroom_pct: null,
              delta_pct: null,
              dimensions: {
                decode: { measured: false, raw_display: '—', raw_value: null, pct: null, delta: null, guard_failed: false },
                ttft: { measured: false, raw_display: '—', raw_value: null, pct: null, delta: null, guard_failed: false },
                mem: { measured: false, raw_display: '—', raw_value: null, pct: null, delta: null, guard_failed: false },
                quality: { measured: false, raw_display: '—', raw_value: null, pct: null, delta: null, guard_failed: false },
                p99: { measured: false, raw_display: '—', raw_value: null, pct: null, delta: null, guard_failed: false },
              },
            },
            roofline: { score_pct: 0, label: 'Bluezone', dimension_ceilings: {} },
          },
          loops: {
            factory: { intents: [], plans: [], scheduler_runs: [] },
            lab: { status: 'live', requests: [] },
            rsi: { status: 'degraded_offline', report_handoffs: [], diagnoses: [] },
          },
          connections: [],
          deliveries: [],
          lineages: [],
          slots: [],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }
    if (s.includes('/api/factory/cockpit/model-providers')) {
      providerFetches += 1;
      return new Response(
        JSON.stringify({
          schema: 'factory.model-pool/1',
          providers: {},
          models: [],
          routing: { default_provider: 'codex', default_model: 'gpt-6.2-sol', failover_enabled: false, role_models: {}, gemini_models: [], codex_models: [] },
          summary: { ready_count: 0, total_count: 2, active_default_provider: 'codex', active_default_model: 'gpt-6.2-sol', failover_enabled: false },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }
    if (s.includes('/api/factory/cockpit/models')) {
      return new Response(
        JSON.stringify({ schema: 'factory.model-catalog/1', generated_at_iso: '2026-12-24T00:00:00Z', targets: [], models: [] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }
    return new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } });
  };

  try {
    await withDom('http://localhost:5175/#factory/cockpit?loop=optimize', async ({ container, root }) => {
      await act(async () => {
        root.render(React.createElement(CockpitShell, { initialLoop: 'optimize' }));
        await new Promise((r) => setTimeout(r, 40));
      });
      assert.ok(container.querySelector('[data-testid="optimize-my-model-view"]'), 'Embedded Optimize view must render');
      assert.equal(snapshotFetches, 1, `Expected single /api/factory/cockpit/snapshot poll, got ${snapshotFetches}`);
      assert.equal(providerFetches, 1, `Expected single /api/factory/cockpit/model-providers fetch, got ${providerFetches}`);
    });

    // Verify CockpitSettingsPanel passes AbortSignal and aborts in-flight request on unmount
    let capturedSignal = null;
    globalThis.fetch = async (_url, init) => {
      capturedSignal = init?.signal ?? null;
      return await new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
      });
    };
    await withDom('http://localhost:5175/#factory/cockpit?loop=settings', async ({ root }) => {
      await act(async () => {
        root.render(React.createElement(CockpitSettingsPanel, { onBackToFactory: () => {} }));
        await new Promise((r) => setTimeout(r, 15));
      });
      assert.ok(capturedSignal, 'CockpitSettingsPanel must pass AbortSignal to getModelProviders');
      assert.equal(capturedSignal.aborted, false);
    });
    assert.equal(capturedSignal.aborted, true, 'CockpitSettingsPanel must abort in-flight request on unmount');
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('Issue #599 NC-6: Settings tab does not loop GET /api/factory/cockpit/model-providers when onPoolUpdated re-renders parent', async () => {
  const origFetch = globalThis.fetch;
  let shellProviderFetches = 0;
  let standaloneProviderFetches = 0;
  const mockPoolBody = JSON.stringify({
    schema: 'factory.model-pool/1',
    providers: {
      codex: { provider: 'codex', display_name: 'Codex CLI', enabled: true, installed: true, cli_version: '0.178.0', state: 'ready', auth_mode: 'oauth', logged_in: true, account_hint: 'ok', key_hint: null, login_attempt_id: null, auth_url: null, error: null, quota_status: 'ok', models: ['gpt-6.2-sol'] },
      gemini: { provider: 'gemini', display_name: 'Gemini CLI', enabled: true, installed: true, cli_version: '0.14.0', state: 'signed_out', auth_mode: 'none', logged_in: false, account_hint: null, key_hint: null, login_attempt_id: null, auth_url: null, error: null, quota_status: 'unknown', models: ['gemini-2.5-pro'] },
    },
    models: [],
    routing: { default_provider: 'codex', default_model: 'gpt-6.2-sol', failover_enabled: false, role_models: {}, gemini_models: ['gemini-2.5-pro'], codex_models: ['gpt-6.2-sol'] },
    summary: { ready_count: 1, total_count: 2, active_default_provider: 'codex', active_default_model: 'gpt-6.2-sol', failover_enabled: false },
  });

  try {
    // 1. Mount full CockpitShell on tab='settings'
    globalThis.fetch = async (url) => {
      const s = String(url);
      if (s.includes('/api/factory/cockpit/model-providers')) {
        shellProviderFetches += 1;
        if (shellProviderFetches > 20) {
          return await new Promise(() => {});
        }
        return new Response(mockPoolBody, { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      if (s.includes('/api/factory/cockpit/snapshot')) {
        return new Response(
          JSON.stringify({
            schema: 'factory.cockpit-snapshot/1',
            generated_at: 1766500000,
            generated_at_iso: '2026-12-24T00:00:00Z',
            kpi: {
              factory: { status: 'live', active_intents: 0, active_plans: 0, active_schedulers: 0, total_runs: 0, delivery_count: 0, sealed_release_count: 0, tlc_pass_rate: null },
              lab: { status: 'live', queue_depth: 0, running_count: 0, reported_valid_count: 0, online_devices: 1, diagnosis_requests: 0 },
              rsi: { status: 'degraded_offline', autonomy_level: 'A1', mode: 'standby', pending_approvals: 0, codex_tokens_remaining: null, diagnosis_count: 0 },
              ie_per_hour: { window_1h: { ie_per_hour: 0 }, window_24h: { ie_per_hour: 0 }, total: {} },
            },
            live_benchmark: {
              series: [],
              latest_scorecard: {
                composite_pct: null,
                headroom_pct: null,
                delta_pct: null,
                dimensions: {
                  decode: { measured: false, raw_display: '—', raw_value: null, pct: null, delta: null, guard_failed: false },
                  ttft: { measured: false, raw_display: '—', raw_value: null, pct: null, delta: null, guard_failed: false },
                  mem: { measured: false, raw_display: '—', raw_value: null, pct: null, delta: null, guard_failed: false },
                  quality: { measured: false, raw_display: '—', raw_value: null, pct: null, delta: null, guard_failed: false },
                  p99: { measured: false, raw_display: '—', raw_value: null, pct: null, delta: null, guard_failed: false },
                },
              },
              roofline: { score_pct: 0, label: 'Bluezone', dimension_ceilings: {} },
            },
            loops: {
              factory: { intents: [], plans: [], scheduler_runs: [] },
              lab: { status: 'live', requests: [] },
              rsi: { status: 'degraded_offline', report_handoffs: [], diagnoses: [] },
            },
            connections: [],
            deliveries: [],
            lineages: [],
            slots: [],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        );
      }
      return new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } });
    };

    await withDom('http://localhost:5175/#factory/cockpit?loop=settings', async ({ container, root }) => {
      await act(async () => {
        root.render(React.createElement(CockpitShell, { initialLoop: 'settings' }));
        await new Promise((r) => setTimeout(r, 120));
      });
      assert.ok(container.querySelector('[data-testid="cockpit-settings-panel"]'), 'Settings panel must render');
      assert.ok(
        shellProviderFetches <= 2,
        `CockpitShell on tab=settings must not loop /model-providers (observed ${shellProviderFetches} fetches in 120ms)`,
      );
    });

    // 2. Mount CockpitSettingsPanel under a parent passing a fresh inline onPoolUpdated arrow on every render
    globalThis.fetch = async (url) => {
      if (String(url).includes('/api/factory/cockpit/model-providers')) {
        standaloneProviderFetches += 1;
        if (standaloneProviderFetches > 20) {
          return await new Promise(() => {});
        }
        return new Response(mockPoolBody, { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      return new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } });
    };

    function InlineCallbackHost() {
      const [, setPoolState] = React.useState(null);
      return React.createElement(CockpitSettingsPanel, {
        onBackToFactory: () => {},
        onPoolUpdated: (snap) => setPoolState(snap),
      });
    }

    await withDom('http://localhost:5175/#factory/cockpit?loop=settings', async ({ root }) => {
      await act(async () => {
        root.render(React.createElement(InlineCallbackHost));
        await new Promise((r) => setTimeout(r, 120));
      });
      assert.equal(
        standaloneProviderFetches,
        1,
        `CockpitSettingsPanel with inline onPoolUpdated must fetch /model-providers once (observed ${standaloneProviderFetches})`,
      );
    });
  } finally {
    globalThis.fetch = origFetch;
  }
});
