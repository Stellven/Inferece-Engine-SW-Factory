import assert from 'node:assert/strict';
import { readFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import React, { act } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { JSDOM } from 'jsdom';

const __dirname = dirname(fileURLToPath(import.meta.url));
const frontendRoot = resolve(__dirname, '..');
const cacheDir = resolve(frontendRoot, 'node_modules/.cache/cockpit-spark-rsi');
mkdirSync(cacheDir, { recursive: true });

// Bundle SparkRsiTabPanel.tsx & sparkRsiApi.ts via esbuild from frontend/node_modules so this test
// runs standalone from either repo root or frontend directory (`node --test .../cockpitSparkRsi.test.mjs`).
const esbuildPkgUrl = pathToFileURL(resolve(frontendRoot, 'node_modules/esbuild/lib/main.js')).href;
const esbuild = await import(esbuildPkgUrl);

await esbuild.build({
  entryPoints: [
    resolve(frontendRoot, 'src/features/factoryRuns/cockpit/sparkRsi/SparkRsiTabPanel.tsx'),
    resolve(frontendRoot, 'src/features/factoryRuns/cockpit/sparkRsi/sparkRsiApi.ts'),
  ],
  outdir: cacheDir,
  bundle: true,
  packages: 'external',
  platform: 'node',
  format: 'esm',
  jsx: 'automatic',
  loader: { '.css': 'empty' },
  outExtension: { '.js': '.mjs' },
  define: {
    'import.meta.env.VITE_API_BASE': 'undefined',
    'import.meta.env.DEV': 'false',
  },
});

const baseDom = new JSDOM('<!doctype html><html><body><div id="root"></div></body></html>', {
  url: 'http://localhost:5175/#factory/cockpit?loop=rsi&sub=spark_rsi',
});
globalThis.window = baseDom.window;
globalThis.document = baseDom.window.document;
Object.defineProperty(globalThis, 'navigator', { value: baseDom.window.navigator, configurable: true });
globalThis.HTMLElement = baseDom.window.HTMLElement;
globalThis.HTMLSelectElement = baseDom.window.HTMLSelectElement;
globalThis.Element = baseDom.window.Element;
globalThis.Node = baseDom.window.Node;
globalThis.Event = baseDom.window.Event;
globalThis.IS_REACT_ACT_ENVIRONMENT = true;

const { createRoot } = await import('react-dom/client');
const { SparkRsiTabPanel } = await import(pathToFileURL(resolve(cacheDir, 'SparkRsiTabPanel.mjs')).href);
const { formatMetricOrDash, buildOperatorIdemKey } = await import(
  pathToFileURL(resolve(cacheDir, 'sparkRsiApi.mjs')).href
);

test.after(() => {
  baseDom.window.close();
});

test('sparkRsi.css enforces plain unstyled 1998 black-on-white academic HTML without cards, grids, or dark containers', () => {
  const cssPath = resolve(
    frontendRoot,
    'src/features/factoryRuns/cockpit/sparkRsi/sparkRsi.css',
  );
  const css = readFileSync(cssPath, 'utf8');
  assert.match(css, /background-color:\s*#ffffff/i);
  assert.match(css, /color:\s*#000000/i);
  assert.match(css, /Times New Roman/i);
  assert.match(css, /text-decoration:\s*underline/i);
  assert.match(css, /border-radius:\s*0/);
  assert.match(css, /box-shadow:\s*none/);
  assert.match(css, /background-image:\s*none/);
  assert.equal(/Courier|monospace/i.test(css), false);
  assert.equal(/\.srsi-root\s+hr/i.test(css), false);
  assert.equal(/srsi-grid|srsi-block|srsi-kv-grid|data-terminal-theme/i.test(css), false);
  assert.equal(/linear-gradient|radial-gradient/i.test(css), false);
});

test('cold-start null/empty snapshot renders honest -- and EMPTY across all 5 blocks with zero mock data', () => {
  assert.equal(formatMetricOrDash(null), '--');
  assert.equal(formatMetricOrDash(undefined), '--');
  assert.equal(formatMetricOrDash(Number.NaN), '--');
  assert.equal(buildOperatorIdemKey('HARD_STOP', 1, 1700000000000), 'ui-hard_stop-1700000000000-1');

  const emptySnapshot = {
    block1_hw_phase: {
      target_id: 'spark-gb10',
      gpu_id: '0',
      lease_holder: null,
      lease_job_id: null,
      phase: 'IDLE',
      mem_available_gib: null,
      active_gpu_procs: null,
      persisted_pgid: null,
      clear_out_passed: false,
      hw_gate_blocked: false,
      alert: null,
    },
    block2_lineage: {
      baseline_commit: '9048bad8d',
      baseline_node_id: null,
      baseline_tok_s: null,
      champion_node_id: null,
      champion_tok_s: null,
      nodes: [],
      score_details: [],
      tok_s_series: [],
      consecutive_zero_l3_waves: 0,
    },
    block3_wave: {
      wave_id: null,
      slots: [],
      worker_stream: {
        log_path: null,
        exists: false,
        lines: [],
        byte_length: 0,
        truncated: false,
        updated_at: null,
      },
    },
    block4_knowledge: {
      tactics: [],
      scorecards: [],
    },
    block5_outbox: {
      commands: [],
      acks: [],
      unacked_count: 0,
    },
    actor_traces: [],
    generated_at: 1735500000,
  };

  const html = renderToStaticMarkup(
    React.createElement(SparkRsiTabPanel, {
      initialSnapshot: emptySnapshot,
      disableAutoPoll: true,
    }),
  );

  for (let i = 1; i <= 5; i += 1) {
    assert.match(html, new RegExp(`data-testid="spark-rsi-block-${i}"`));
  }
  assert.match(html, /data-testid="srsi-b2-chart-empty">EMPTY</);
  assert.match(html, /data-testid="srsi-b2-nodes-empty">EMPTY</);
  assert.match(html, /data-testid="srsi-b3-slots-empty">EMPTY</);
  assert.match(html, /data-testid="srsi-b3-log-empty">EMPTY</);
  assert.match(html, /data-testid="srsi-b4-scorecards-empty">EMPTY</);
  assert.match(html, /data-testid="srsi-b4-tactics-empty">EMPTY</);
  assert.match(html, /data-testid="srsi-b5-outbox-empty">EMPTY</);
  assert.match(html, /data-testid="srsi-b1-mem">--</);
  assert.match(html, /data-testid="srsi-b1-pgid">--</);
});

test('1:1 BlackboardSnapshot binding renders real metrics and dispatches PLAN_PATCH, STOP_LOSS_FALLBACK, and HARD_STOP', async () => {
  const populated = {
    block1_hw_phase: {
      target_id: 'spark-gb10',
      gpu_id: '0',
      lease_holder: 'camp_spark_01',
      lease_job_id: 'rsi-phase-b-camp_spark_01-wave_1',
      phase: 'PHASE_B',
      mem_available_gib: 112.45,
      active_gpu_procs: 0,
      persisted_pgid: 42420,
      clear_out_passed: true,
      hw_gate_blocked: false,
      alert: null,
    },
    block2_lineage: {
      baseline_commit: '9048bad8d',
      baseline_node_id: 'baseline_9048bad8d',
      baseline_tok_s: 41.2,
      champion_node_id: 'cand_w1_s0',
      champion_tok_s: 43.1,
      nodes: [
        {
          node_id: 'baseline_9048bad8d',
          parent_id: null,
          wave_id: 'wave_0',
          capsule_id: 'baseline',
          commit_or_tree: '9048bad8d',
          verdict: 'BASELINE',
          scores: { speedup_ratio: 1.0, tok_s: 41.2 },
          flags: { is_baseline: true },
          trial_count: 1,
          diff_sha256: '',
          binary_sha256: 'a'.repeat(64),
          created_at: 1000,
        },
        {
          node_id: 'cand_w1_s0',
          parent_id: 'baseline_9048bad8d',
          wave_id: 'wave_1',
          capsule_id: 'backend.build_quantized_matmul_kernel',
          commit_or_tree: 'deadbeef',
          verdict: 'L3_PASS',
          scores: { speedup_ratio: 1.0461, tok_s: 43.1 },
          flags: { l3_passed: true },
          trial_count: 0,
          diff_sha256: 'b'.repeat(64),
          binary_sha256: 'c'.repeat(64),
          created_at: 1100,
        },
      ],
      score_details: [
        {
          node_id: 'cand_w1_s0',
          fitness: 1.0461,
          alpha_0: 1.023,
          s_i: 0.6135,
          trial_count: 0,
          h_i: 1.0,
          w_i: 0.6135,
        },
      ],
      tok_s_series: [
        { node_id: 'baseline_9048bad8d', parent_id: null, wave_id: 'wave_0', verdict: 'BASELINE', tok_s: 41.2, speedup_ratio: 1.0, created_at: 1000 },
        { node_id: 'cand_w1_s0', parent_id: 'baseline_9048bad8d', wave_id: 'wave_1', verdict: 'L3_PASS', tok_s: 43.1, speedup_ratio: 1.0461, created_at: 1100 },
      ],
      consecutive_zero_l3_waves: 0,
    },
    block3_wave: {
      wave_id: 'wave_1',
      slots: [
        {
          slot_index: 0,
          candidate_id: 'cand_w1_s0',
          parent_id: 'baseline_9048bad8d',
          capsule_id: 'backend.build_quantized_matmul_kernel',
          l0_status: 'PASS',
          l1_status: 'PASS',
          l2_status: 'PASS',
          l3_status: 'L3_PASS',
          speedup_ratio: 1.0461,
          candidate_tok_s: 43.1,
          binary_sha256: '9f8e7d6c5b4a3210fedcba98765432109f8e7d6c5b4a3210fedcba9876543210',
          prune_reason: null,
        },
      ],
      worker_stream: {
        log_path: '/tmp/worker.log',
        exists: true,
        lines: ['[100%] Built target llama-server', 'L3_PASS gsm8k=368/368 drop=0.00pp'],
        byte_length: 72,
        truncated: false,
        updated_at: 1200,
      },
    },
    block4_knowledge: {
      tactics: [
        {
          tactic_id: 'tactic-w1-1',
          polarity: 'DO',
          capsule_id: 'backend.build_quantized_matmul_kernel',
          hypothesis: 'int4 load',
          lesson: 'Coalesce Q4_K weight loads on GB10 273 GB/s bus',
          outcome: 'promoted',
          evidence_node_ids: ['cand_w1_s0'],
          measured_tok_s: 43.1,
          created_at: 1205,
        },
      ],
      scorecards: [
        {
          capsule_id: 'backend.build_quantized_matmul_kernel',
          release: '0eb18c',
          state: 'experimental',
          dispatches: 2,
          build_pass_rate: 1.0,
          l3_pass_count: 1,
          best_speedup: 1.0461,
          consecutive_cu_failures: 0,
          fallback_cpp_active: false,
          allowed_touches: ['ggml/src/ggml-cuda/mmvq.cu'],
          fallback_cpp_touches: ['src/llama-context.cpp'],
        },
      ],
    },
    block5_outbox: {
      commands: [
        {
          cmd_seq: 1,
          idem_key: 'phase-switch-b-wave_1',
          issuer: 'PY_WAVE_EXECUTOR',
          cmd_type: 'PHASE_SWITCH',
          payload: { to: 'PHASE_B' },
          ttl_s: 600,
          issued_at: 1150,
          task_id: 'spark_rsi_control',
        },
      ],
      acks: [
        {
          cmd_seq: 1,
          idem_key: 'phase-switch-b-wave_1',
          consumer: 'PY_CONTROLLER',
          status: 'APPLIED',
          detail: 'PHASE_B isolated',
          acked_at: 1152,
          task_id: 'spark_rsi_control',
        },
      ],
      unacked_count: 0,
    },
    actor_traces: [],
    receipts: [
      {
        receipt_id: 'l3-wave_1-cand_w1_s0',
        candidate_id: 'cand_w1_s0',
        parent_id: 'baseline_9048bad8d',
        wave_id: 'wave_1',
        capsule_id: 'backend.build_quantized_matmul_kernel',
        binary_sha256: 'c'.repeat(64),
        verdict: 'L3_PASS',
        gsm8k_cases: 368,
        gsm8k_accuracy: 0.8125,
        gsm8k_drop_pp: 0.27,
        ci_low_pp: -0.45,
        ci_high_pp: 0.98,
        ppl: 5.412,
        ppl_ratio: 1.0004,
        candidate_tok_s: 43.1,
        parent_tok_s: 41.2,
        speedup_ratio: 1.0461,
        receipt_sha256: 'd'.repeat(64),
        created_at: 1105,
      },
    ],
    generated_at: 1735500100,
  };

  const sentRequests = [];
  const fakeFetch = async (url, init) => {
    sentRequests.push({ url, method: init?.method, body: JSON.parse(init?.body ?? '{}') });
    return {
      ok: true,
      status: 200,
      json: async () => ({
        ok: true,
        command: { cmd_seq: sentRequests.length + 1, cmd_type: JSON.parse(init.body).cmd_type },
      }),
    };
  };

  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  try {
    await act(async () => {
      root.render(
        React.createElement(SparkRsiTabPanel, {
          initialSnapshot: populated,
          disableAutoPoll: true,
          fetchImpl: fakeFetch,
        }),
      );
    });

    const text = container.textContent ?? '';
    assert.ok(text.includes('PHASE_B'));
    assert.ok(text.includes('112.45'));
    assert.ok(text.includes('42420'));
    assert.ok(text.includes('cand_w1_s0'));
    assert.ok(text.includes('0.6135'));
    assert.ok(text.includes('Built target llama-server'));
    assert.ok(text.includes('Coalesce Q4_K weight loads'));
    assert.ok(text.includes('PHASE_SWITCH'));
    assert.ok(text.includes('APPLIED'));
    assert.ok(container.querySelector('[data-testid="srsi-b2-chart"] svg polyline'));
    assert.ok(container.querySelector('[data-testid="srsi-chart-y-axis"]'));
    assert.ok(container.querySelector('[data-testid="srsi-chart-x-axis"]'));
    assert.equal(container.querySelector('[data-testid="spark-rsi-btn-theme"]'), null);
    assert.equal(text.includes('WHT_GRID'), false);
    assert.equal(text.includes('BLK_GRID'), false);
    assert.ok(text.includes('BASE'));
    assert.ok(text.includes('W1'));
    assert.ok(text.includes('81.25%'));
    assert.ok(text.includes('[-0.45, 0.98]'));
    assert.ok(text.includes('5.412'));
    assert.ok(text.includes('bbbbbbbbbb'));

    for (const testId of [
      'spark-rsi-btn-plan-patch',
      'spark-rsi-btn-stop-loss',
      'spark-rsi-btn-hard-stop',
    ]) {
      const btn = container.querySelector(`[data-testid="${testId}"]`);
      assert.ok(btn, `missing button ${testId}`);
      await act(async () => {
        btn.dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
      });
    }

    assert.equal(sentRequests.length, 3);
    assert.deepEqual(
      sentRequests.map((r) => r.body.cmd_type),
      ['PLAN_PATCH', 'STOP_LOSS_FALLBACK', 'HARD_STOP'],
    );
    assert.ok(sentRequests.every((r) => r.url === '/api/factory/cockpit/rsi/broadcast'));
    assert.ok(sentRequests.every((r) => r.body.issuer === 'UI_COCKPIT_RSI_TAB'));
  } finally {
    await act(async () => {
      root.unmount();
    });
    container.remove();
  }
});
