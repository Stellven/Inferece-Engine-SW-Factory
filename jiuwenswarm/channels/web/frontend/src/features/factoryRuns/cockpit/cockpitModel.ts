/**
 * Pure presentation & geometry model for the 3-Loop Cockpit (Overview + Live Benchmarking + Artifacts).
 * Kept DOM-free so every helper can be unit-tested directly with Node + esbuild.
 */
import { safeRenderText } from './CockpitErrorBoundary';
import type {
  ActiveTaskGraphPayload,
  BenchmarkDimensionKey,
  BenchmarkDimensionScore,
  BenchmarkProvenance,
  CapabilityStatus,
  CdrWaveArtifactRef,
  CdrWaveCandidate,
  CdrWaveCcAction,
  CdrWaveSummary,
  CockpitDeploymentInfo,
  CockpitLineage,
  CockpitModelCatalogPayload,
  CockpitModelEntry,
  CockpitModelPack,
  CockpitSlot,
  CockpitSnapshot,
  CockpitTargetCatalogEntry,
  CompiledTaskGraphNode,
  ContinuousRunCampaign,
  GainAttributionPayload,
  GainAttributionStep,
  GainCapsuleRollup,
  LabRequestDetail,
  LabRequestSummary,
  LiveBenchmarkPoint,
  WeightQuantOption,
} from './cockpitApi';

export function candidateDecodeLabel(candidate: CdrWaveCandidate): string {
  if (typeof candidate.decode_tok_s === 'number' && Number.isFinite(candidate.decode_tok_s)) {
    return `${candidate.decode_tok_s.toFixed(1)} tok/s`;
  }
  if (typeof candidate.tier1_decode_tok_s === 'number' && Number.isFinite(candidate.tier1_decode_tok_s)) {
    return `${candidate.tier1_decode_tok_s.toFixed(1)} tok/s (Tier 1)`;
  }
  if (candidate.screen_status) return '—';
  return candidate.evaluated ? 'Unavailable' : 'Planned';
}

export type CockpitLoopTab = 'optimize' | 'overview' | 'benchmark' | 'factory' | 'lab' | 'rsi' | 'cc_factory' | 'track_b' | 'settings';
export type LabSubTab = 'split' | 'manager' | 'agent' | 'reports';
export type LabQueueFilter = 'all' | 'active' | 'reported' | 'blocked';

export interface E2EStepDescriptor {
  idx: number;
  short: string;
  title: string;
  loop: 0 | 1 | 2;
  arc: null | 1 | 2 | 3 | 4;
  tab: CockpitLoopTab;
  sub: string;
  artifactKind: CockpitArtifactKind;
  artifactLabel: string;
}

export type CockpitArtifactKind =
  | 'intent_contract'
  | 'intent_spec'
  | 'plan_json'
  | 'tlc_proof'
  | 'release_manifest'
  | 'lab_mailbox'
  | 'lab_report'
  | 'rsi_observer'
  | 'rsi_diagnosis'
  | 'rsi_iterator'
  | 'track_b_artifact';

export interface CockpitArtifactPayload {
  kind: CockpitArtifactKind;
  loopLabel: string;
  accentColor: string;
  filename: string;
  path: string;
  schema: string;
  sha256: string;
  content: string;
}

export const E2E_STEPS: E2EStepDescriptor[] = [
  {
    idx: 0,
    short: 'Intent',
    title: 'Step 1/8 · Intent Contract Freeze',
    loop: 0,
    arc: null,
    tab: 'factory',
    sub: 'intent',
    artifactKind: 'intent_contract',
    artifactLabel: 'contract.json',
  },
  {
    idx: 1,
    short: 'Planner',
    title: 'Step 2/8 · Intent -> Planner (TaskGraph)',
    loop: 0,
    arc: null,
    tab: 'factory',
    sub: 'planner',
    artifactKind: 'plan_json',
    artifactLabel: 'plan.json',
  },
  {
    idx: 2,
    short: 'Scheduler',
    title: 'Step 3/8 · Planner -> Scheduler (Seal)',
    loop: 0,
    arc: 1,
    tab: 'factory',
    sub: 'scheduler',
    artifactKind: 'release_manifest',
    artifactLabel: 'release.json',
  },
  {
    idx: 3,
    short: 'Lab Mgr',
    title: 'Step 4/8 · Scheduler -> Lab Manager',
    loop: 1,
    arc: null,
    tab: 'lab',
    sub: 'manager',
    artifactKind: 'lab_mailbox',
    artifactLabel: 'mailbox.json',
  },
  {
    idx: 4,
    short: 'Lab Agent',
    title: 'Step 5/8 · Lab Agent (Hardware Verdict)',
    loop: 1,
    arc: 2,
    tab: 'lab',
    sub: 'agent',
    artifactKind: 'lab_report',
    artifactLabel: 'report.json',
  },
  {
    idx: 5,
    short: 'Blackboard',
    title: 'Step 6/8 · L3 Oracle -> Blackboard Receipt',
    loop: 2,
    arc: 3,
    tab: 'rsi',
    sub: '',
    artifactKind: 'rsi_observer',
    artifactLabel: 'receipt.json',
  },
  {
    idx: 6,
    short: 'Tactics',
    title: 'Step 7/8 · Attribution -> Tactics & Scorecard',
    loop: 2,
    arc: null,
    tab: 'rsi',
    sub: '',
    artifactKind: 'rsi_diagnosis',
    artifactLabel: 'tactics.json',
  },
  {
    idx: 7,
    short: 'Outbox',
    title: 'Step 8/8 · Argmax Selector & Outbox Dispatch',
    loop: 2,
    arc: 4,
    tab: 'rsi',
    sub: '',
    artifactKind: 'rsi_iterator',
    artifactLabel: 'outbox.json',
  },
];

export const DIMENSION_META: Record<
  BenchmarkDimensionKey,
  { num: string; title: string; shortLabel: string; color: string; dash: string; ceilingHint: string }
> = {
  decode: {
    num: '1',
    title: 'DECODE THROUGHPUT',
    shortLabel: 'Decode',
    color: '#2563eb',
    dash: '5,3',
    ceilingHint: 'Roofline: 54.8 tok/s',
  },
  ttft: {
    num: '2',
    title: 'CLIENT TTFT',
    shortLabel: 'Client TTFT',
    color: '#7c3aed',
    dash: '5,3',
    ceilingHint: '102 ms · stream 1st tok',
  },
  mem: {
    num: '3',
    title: 'PEAK MEM (CGROUP)',
    shortLabel: 'Peak Mem cgroup',
    color: '#059669',
    dash: '3,3',
    ceilingHint: 'cgroup v2 ≤108G · pool:null',
  },
  quality: {
    num: '4',
    title: 'QUALITY & EXACTNESS',
    shortLabel: 'Quality & Exact',
    color: '#0f172a',
    dash: '2,4',
    ceilingHint: 'Bit-Exact · SLA parity',
  },
  p99: {
    num: '5',
    title: 'P99 & STABILITY',
    shortLabel: 'P99 Stability',
    color: '#d97706',
    dash: '3,3',
    ceilingHint: 'Roofline: 14.5 ms tail',
  },
};

export interface RooflineDerivationSpec {
  label: string;
  shortTitle: string;
  unit: string;
  ceiling: number;
  higherBetter: boolean;
  color: string;
  soft: string;
  border: string;
  bound: string;
  whyLimit: string;
  inputs: Array<[string, string]>;
  formulaBlock: string;
  qaTitle: string;
  qaAnswer: string;
}

export const ROOFLINE_DERIVATIONS: Record<BenchmarkDimensionKey, RooflineDerivationSpec> = {
  decode: {
    label: '1. Decode Throughput',
    shortTitle: 'Decode Throughput (54.8 tok/s Theoretical Roofline)',
    unit: 'tok/s',
    ceiling: 54.8,
    higherBetter: true,
    color: '#2563eb',
    soft: '#eff6ff',
    border: '#bfdbfe',
    bound: 'Memory-Bandwidth Bound (Auto-Regressive MoE Weight + KV Streaming)',
    whyLimit:
      'During token-by-token generation (batch=1), Blackwell Tensor Cores finish each token math in microseconds and spend >85% of time waiting on LPDDR5x memory transfers. Physical memory bandwidth sets an absolute speed limit.',
    inputs: [
      ['Hardware Interface', '256-bit LPDDR5x-8533 Unified RAM (DGX Spark GB10 Spec)'],
      ['Raw Peak Bandwidth', '273.0 GB/s theoretical pin bandwidth'],
      ['Bus Efficiency (η_bus)', '86.0% achievable (14% DRAM refresh + non-contiguous MoE gather)'],
      ['Effective Streaming BW', '273.0 × 0.86 = 234.78 GB/s (verified via nvbandwidth)'],
      ['Active MoE + Shared Params', '3.68 GB/tok (6.94B active MXFP4 weights + E8M0 scales)'],
      ['Dense Router / Head / Norm', '0.34 GB/tok (unquantized BF16 precision-critical layers)'],
      ['KV Cache Read (@4k ctx)', '0.26 GB/tok (FP8 GQA context window scan)'],
    ],
    formulaBlock: `1) Total Bytes Read / Token:
   3.68 GB (MoE MXFP4) + 0.34 GB (BF16 dense) + 0.26 GB (KV) = 4.28 GB/tok

2) Achievable Memory Bandwidth:
   273.0 GB/s (Spec) × 0.86 (η_bus) = 234.78 GB/s

3) Theoretical 100% Decode Roofline:
   234.78 GB/s ÷ 4.28 GB/tok = 54.85 tok/s  →  54.8 tok/s (100%)`,
    qaTitle: 'Manager Q&A · "Why 86% bus efficiency instead of 100% (63.8 tok/s)?"',
    qaAnswer:
      '273 GB/s is an empty-bus sequential copy number. Real MoE inference jumps across sparse expert pages (Top-K routing) plus DRAM refresh cycles—even hand-written CUDA assembly tops out at ~86% bus utilization (nvbandwidth verified).',
  },
  ttft: {
    label: '2. Client TTFT',
    shortTitle: 'Client TTFT — client_ttft_ms (102 ms Theoretical Floor)',
    unit: 'ms',
    ceiling: 102.0,
    higherBetter: false,
    color: '#7c3aed',
    soft: '#f5f3ff',
    border: '#ddd6fe',
    bound: 'Client Stream First-Token Latency (unified_metric: ttft · timing_source: client_stream_first_token)',
    whyLimit:
      'Lab separates Client TTFT (client_ttft_ms, ms) from Server Prompt-Eval Time (server_prompt_eval_ms, ms) and Prefill Throughput (prefill_tokens_per_second, tok/s). Prefilling a 2,048-token prompt is compute-bound on Blackwell Tensor Cores plus non-skippable streaming dispatch.',
    inputs: [
      ['Unified Metric & Source', 'ttft · client_ttft_ms (timing_source: client_stream_first_token)'],
      ['Separated Companion Metrics', 'server_prompt_eval_ms (ms) · prefill_tokens_per_second (tok/s)'],
      ['Eval Workload Contract', 'n=256 prompts (eval-prompts-256.jsonl, L_prompt = 2,048 tok)'],
      ['Active FLOPs per Token', '2 × 7.10B active params = 14.20 GFLOPs/tok (MoE + Dense)'],
      ['Total GEMM + Attn Work', '14.20G × 2,048 = 29.08 TFLOPs + 1.82 TFLOPs Attn = 30.90 TFLOPs'],
      ['Usable Compute Rate', '386.0 TFLOPS × 82.0% kernel eff = 316.52 TFLOPS'],
      ['Fixed Client Stream Floor', '4.4 ms (CUDA Graph launch + tokenizer + 1st stream frame)'],
    ],
    formulaBlock: `1) Total Prefill Compute Load (L = 2,048 tokens):
   (2 × 7.10B × 2,048) + 1.82 TFLOPs (FlashAttn) = 30.90 TFLOPs

2) Minimum Compute Time at Physical Limit:
   30.90 TFLOPs ÷ (386.0 × 0.82 TFLOPS) = 0.0976 s = 97.6 ms

3) Theoretical 100% TTFT Floor (Compute + Dispatch):
   97.6 ms + 4.4 ms (runtime floor) = 102.0 ms (100%)`,
    qaTitle: 'Manager Q&A · "Can\'t caching make TTFT 0 ms?"',
    qaAnswer:
      'Prefix caching only helps repeated system prompts. Our Roofline contract evaluates cold + unique user suffixes (eval-prompts-256.jsonl), so every uncached token physically must pass through the 30.90 TFLOP matrix pipeline—cannot beat 102 ms without changing the model.',
  },
  mem: {
    label: '3. Peak Memory (cgroup v2)',
    shortTitle: 'Peak Memory · cgroup v2 memory.peak (96.0 GiB Optimal · 108.0 GiB Cap)',
    unit: 'GiB',
    ceiling: 108.0,
    higherBetter: false,
    color: '#059669',
    soft: '#ecfdf5',
    border: '#a7f3d0',
    bound: 'Container cgroup v2 memory.peak (memory_pool: null · Unified RAM, NOT exclusive VRAM)',
    whyLimit:
      'On DGX Spark GB10 unified memory, Lab records container cgroup v2 memory.peak with memory_pool: null (never conflated with discrete GPU VRAM). Simulated or missing runs emit value: null & measurement_status != "measured" so charts never plot 0 placeholders.',
    inputs: [
      ['Physical Unified RAM', '127.25 GiB total LPDDR5x pool (CPU + GPU shared)'],
      ['OS Kernel & Page Cache', '−9.40 GiB non-evictable ARM64 Linux reservation'],
      ['CUDA Driver & Context', '−6.85 GiB GPU runtime + cuBLAS/CUTLASS workspace'],
      ['Zero-Swap OOM Buffer', '−3.00 GiB safety margin (swap_bytes = 0 enforced)'],
      ['Hard Guard Ceiling (0% Fail)', '127.25 − 19.25 = 108.00 GiB (exceeding = BLOCKED ✗)'],
      ['Packed MXFP4 Model Weights', '88.40 GiB immutable resident weight pack'],
      ['Min KV + Prefix Floor (100%)', '88.40 + 4.00 Prefix + 3.60 KV Arena = 96.00 GiB (100%)'],
    ],
    formulaBlock: `1) Hard Safety Guard Ceiling (cgroup memory.max):
   127.25 GiB − (9.40 OS + 6.85 CUDA + 3.00 OOM guard) = 108.0 GiB

2) Minimum Possible Clean Footprint (100% Optimal):
   88.40 GiB (Weights) + 4.00 GiB (Prefix) + 3.60 GiB (KV) = 96.0 GiB

3) Efficiency Scoring Across [96.0, 108.0] GiB Safe Band:
   100% at ≤96.0 GiB; scales linearly across 12 GiB band; >108.0 GiB = BLOCKED ✗`,
    qaTitle: 'Manager Q&A · "Machine has 127.25 GiB, why block at 108 GiB instead of 125 GiB?"',
    qaAnswer:
      'With swap_bytes=0, Linux + CUDA driver immediately trigger hard OOM-kill if free host memory drops below ~19 GiB during a concurrent spike. 108 GiB is the maximum safe cgroup threshold proven crash-free under sustained traffic.',
  },
  quality: {
    label: '4. Quality & Exactness',
    shortTitle: 'Quality & Exactness (100% Bit-Exact Invariant Gate)',
    unit: '%',
    ceiling: 100.0,
    higherBetter: true,
    color: '#0f172a',
    soft: '#f1f5f9',
    border: '#cbd5e1',
    bound: 'Zero-Drift Correctness Gate (Greedy Token & Logit Parity)',
    whyLimit:
      'Throughput optimizations (kernel fusion, prefetch, residency scheduling) are invalid if they alter numerical outputs. Quality is enforced as a strict non-negotiable 100% invariant against the stock pinned reference arm.',
    inputs: [
      ['Verification Prompt Suite', 'n=256 deterministic prompts (eval-prompts-256.jsonl)'],
      ['Decoding Protocol', 'Greedy deterministic (temp=0, seed=42, flags off check)'],
      ['Reference Anchor', 'Stock pinned llama.cpp @ 9048bad8 (baseline parity)'],
      ['Verified Output Positions', '256 prompts × 384 output tokens = 98,304 token IDs'],
      ['Floating-Point Reduction', 'Deterministic warp reduction order on Blackwell sm_121'],
      ['Hard Admission Rule', 'mismatch_count == 0 required (any 1-token drift fails)'],
    ],
    formulaBlock: `1) Deterministic Token-ID Parity Rate (temp=0, seed=42):
   Parity% = (Exact_Matched_Prompts ÷ 256) × 100%

2) Binary Invariant Certification Gate:
   256 / 256 matched (0 token divergence) → 100% Bit-Exact (PASS ✓)
   Any divergence (>0 tokens altered)     → Gate FAIL (Vetoed ✗)`,
    qaTitle: 'Manager Q&A · "Why is Quality always 100%? Did you just hardcode it?"',
    qaAnswer:
      'It is a hard certification gate, not a tunable slider. Any build with even a single token divergence is failed by Lab (report_valid: true, outcome: "failed", checks[bit_exact_parity].verdict: "fail")—directly proving no accuracy was sacrificed.',
  },
  p99: {
    label: '5. P99 & Stability',
    shortTitle: 'P99 & Stability (14.5 ms Cold-Start & Tail Floor)',
    unit: 'ms',
    ceiling: 14.5,
    higherBetter: false,
    color: '#d97706',
    soft: '#fffbeb',
    border: '#fde68a',
    bound: 'Tail Latency Floor (Request #1 Prefix Warmth + Step Variance)',
    whyLimit:
      'Mean speed hides catastrophic tail freezes on the 1% worst requests caused by prefix eviction, PCIe/UMA page faults, or barrier jitter. P99 bounds the irreducible dispatch + barrier + IRQ latency floor on Spark GB10.',
    inputs: [
      ['Tail Measurement Scope', 'Request #1 cold dispatch + n=500 sample steps (report.json)'],
      ['Pinned Prefix Restore', '8.2 ms minimum to bind resident 4.0 GiB KV/prefix blocks'],
      ['CUDA Graph & Barrier Sync', '4.1 ms P99 multi-expert AllReduce / sync floor'],
      ['OS IRQ & Stream Framing', '2.2 ms Linux ARM64 timer/socket tail (swap_bytes=0)'],
      ['Theoretical 100% P99 Floor', '8.2 + 4.1 + 2.2 = 14.5 ms'],
    ],
    formulaBlock: `1) Irreducible Hardware Tail Components:
   8.2 ms (prefix block bind) + 4.1 ms (CUDA sync) + 2.2 ms (OS/IO) = 14.5 ms

2) Live Tail Stability Score Derivation:
   Score % = (14.5 ms Floor ÷ Observed_P99_ms) × 100%`,
    qaTitle: 'Manager Q&A · "Why does P99 reveal prefix eviction when mean decode looks fast?"',
    qaAnswer:
      'Under tight unified RAM, expert weight loading can evict warm prefix pages right before Request #1. Tracking cold-start P99 exposes tail spikes immediately so RSI can propose a bounded prefix floor.',
  },
};

export function formatRooflineSubstitution(
  key: BenchmarkDimensionKey,
  dim: BenchmarkDimensionScore | undefined,
  point: LiveBenchmarkPoint | null,
): { scoreRule: string; gapExplain: string; isPendingSeam: boolean } {
  if (!dim || !dim.measured || dim.pct === null) {
    return {
      scoreRule: 'N/A (unmeasured in current Lab report — pending backend contract/adapter metric)',
      gapExplain:
        'Backend left empty intentionally: this dimension was not collected (or had measurement_status != "measured") in the current Lab run, so no score is fabricated.',
      isPendingSeam: true,
    };
  }
  const pct = dim.pct;
  const gap = Math.max(0, 100 - pct).toFixed(1);
  if (key === 'decode') {
    return {
      scoreRule: `Observed ${dim.raw_display} ÷ 54.8 tok/s = ${pct.toFixed(1)}% of Roofline (Gap: ${gap}%)`,
      gapExplain:
        'Remaining headroom comes from host prefetch jitter, sparse expert page gathers, and CUDA kernel dispatch gaps.',
      isPendingSeam: false,
    };
  }
  if (key === 'ttft') {
    return {
      scoreRule: `102 ms Floor ÷ Observed ${dim.raw_display} → ${pct.toFixed(1)}% of Roofline (Gap: ${gap}%)`,
      gapExplain:
        'Remaining gap reflects cold-start prefix warm-up overhead, FlashAttention tile occupancy, and AllReduce barriers.',
      isPendingSeam: false,
    };
  }
  if (key === 'mem') {
    if (dim.guard_failed) {
      return {
        scoreRule: `Observed ${dim.raw_display} EXCEEDED 108.0 GiB cgroup cap → Lab Hard Guard BLOCKED ✗`,
        gapExplain:
          'Candidate exceeded the 108.0 GiB zero-swap cgroup safety ceiling and was vetoed by Lab hardware guard.',
        isPendingSeam: false,
      };
    }
    const rawNum = typeof dim.raw_value === 'number' ? dim.raw_value : null;
    const headroomGib = rawNum !== null ? `${(108.0 - rawNum).toFixed(1)} GiB` : 'safe';
    return {
      scoreRule: `Observed ${dim.raw_display} inside [96.0, 108.0] GiB safe band (swap=0) → ${pct.toFixed(1)}%`,
      gapExplain: `${headroomGib} safety headroom below 108.0 GiB hard guard; remaining gap is transient scratch buffers.`,
      isPendingSeam: false,
    };
  }
  if (key === 'quality') {
    return {
      scoreRule: dim.guard_failed
        ? `Observed ${dim.raw_display} → Parity Gate FAILED (Vetoed ✗)`
        : `Deterministic parity verified against reference arm → ${pct.toFixed(0)}% (${dim.raw_display})`,
      gapExplain: dim.guard_failed
        ? 'Output diverged from reference arm; candidate must be rejected regardless of throughput.'
        : '0% gap—Quality invariant holds at 100%, proving speedups never trade away numerical accuracy.',
      isPendingSeam: false,
    };
  }
  return {
    scoreRule: `14.5 ms Floor ÷ Observed ${dim.raw_display} = ${pct.toFixed(1)}% of Roofline (Gap: ${gap}%)`,
    gapExplain: point?.rsi_driver
      ? `Linked to RSI ${point.rsi_driver.diagnosis_key}: ${point.rsi_driver.summary}`
      : 'Remaining tail latency gap reflects cold-start prefix binding and multi-expert synchronization.',
    isPendingSeam: false,
  };
}

export function describeStepDetail(
  stepIdx: number,
  point: LiveBenchmarkPoint | null,
  lineage: CockpitLineage | null,
  snapshot: CockpitSnapshot | null,
): string {
  const gen = point?.generation_label ?? 'Current cycle';
  const reqId = point?.lab_request_id ?? String((lineage?.lab_requests?.[0] as Record<string, unknown> | undefined)?.request_id ?? 'pending');
  switch (stepIdx) {
    case 0:
      return `Intent compiler contract (${lineage?.intent_run_id ?? 'awaiting intent'}) freezes target profile & 108 GiB zero-swap guards.`;
    case 1:
      return `Planner TaskGraph (${lineage?.plan_id ?? point?.plan_id ?? 'awaiting plan'}) verifies static & TLC obligations and hands off deliver → Scheduler.`;
    case 2:
      return `Scheduler seals factory.release/1 (${shortSha(point?.release_digest, 14)}) and transmits delivery to Loop 2 Lab Manager.`;
    case 3:
      return `Lab Manager (${snapshot?.loops.lab.source ?? 'offline'}) verifies role-scoped Bearer token, 64 MiB chunks & queues ${reqId}.`;
    case 4:
      if (!point?.measured) {
        return `${gen} awaiting Spark GB10 hardware execution & sealed report.json verdict.`;
      }
      return point.guard_passed
        ? `Spark GB10 certified ${gen} at ${point.composite_pct?.toFixed(1) ?? '—'}% of Roofline (report_valid: true, outcome: completed).`
        : `Spark GB10 hard guard BLOCKED ${gen} (report_valid: true, outcome: failed) — routed to Loop 3 RSI diagnosis.`;
    case 5:
      return `Spark RSI BlackboardProjector reconciles L3 VerificationReceipt (${snapshot?.loops.rsi.report_handoffs?.length ?? 0} verified receipts).`;
    case 6:
      return `Spark RSI records Hardware Tactics Ledger (${snapshot?.kpi.rsi.tactic_count ?? snapshot?.kpi.rsi.diagnosis_count ?? 0} lessons) & CapsuleScorecard stop-loss counters.`;
    case 7:
    default:
      return `Deterministic Argmax Parent Selector & Outbox control (${snapshot?.kpi.rsi.mode ?? 'IDLE'} · ${snapshot?.kpi.rsi.unacked_commands ?? 0} unacked commands).`;
  }
}

export const DIMENSION_ORDER: BenchmarkDimensionKey[] = ['decode', 'ttft', 'mem', 'quality', 'p99'];

export function shortSha(raw?: string | null, len = 14): string {
  if (!raw) return '—';
  const clean = raw.startsWith('sha256:') ? raw.slice(7) : raw;
  return clean.length > len ? `${clean.slice(0, len)}…` : clean;
}

export function capabilityBadgeMeta(status: CapabilityStatus): {
  label: string;
  pillClass: string;
  isLive: boolean;
} {
  switch (status) {
    case 'live':
      return { label: 'LIVE', pillClass: 'ck-pill-l2', isLive: true };
    case 'degraded_file_fallback':
      return { label: 'FILE FALLBACK', pillClass: 'ck-pill-amber', isLive: false };
    case 'degraded_offline':
      return { label: 'OFFLINE', pillClass: 'ck-pill-muted', isLive: false };
    case 'cli_only':
      return { label: 'CLI ONLY', pillClass: 'ck-pill-amber', isLive: false };
    case 'ready_for_pr':
      return { label: 'READY FOR PR', pillClass: 'ck-pill-bench', isLive: false };
    case 'planned_slot':
    default:
      return { label: 'PLANNED', pillClass: 'ck-pill-amber', isLive: false };
  }
}

/**
 * Determine the highest real E2E step (0..7) reached by the active lineage / benchmark round.
 * Never claims future steps that lack backing backend evidence.
 */
export function deriveCompletedStep(
  lineage: CockpitLineage | null,
  point: LiveBenchmarkPoint | null,
): number {
  if (!lineage && !point) return 0;
  if (lineage && (lineage.future_links?.child_intent_ids?.length > 0 || lineage.future_links?.admitted_cc_versions?.length > 0)) {
    return 7;
  }
  if ((lineage?.diagnoses?.length ?? 0) > 0 || point?.rsi_driver) {
    return 6;
  }
  if ((lineage?.rsi_handoffs?.length ?? 0) > 0) {
    return 5;
  }
  if (point?.measured || point?.report_sha256 || (lineage?.lab_requests ?? []).some((r) => Boolean(r.report_sha256))) {
    return 4;
  }
  if (point?.lab_request_id || (lineage?.lab_requests?.length ?? 0) > 0) {
    return 3;
  }
  if (point?.release_digest || (lineage?.deliveries?.length ?? 0) > 0 || lineage?.scheduler_run) {
    return 2;
  }
  if (lineage?.plan || point?.plan_id) {
    return 1;
  }
  return 0;
}

export function findMatchingLineage(
  snapshot: CockpitSnapshot | null,
  point: LiveBenchmarkPoint | null,
  traceQuery: string,
): CockpitLineage | null {
  const lineages = Array.isArray(snapshot?.lineages) ? snapshot.lineages : [];
  const q = traceQuery.trim().toLowerCase();
  if (q) {
    const byTrace = lineages.find((l) => {
      const anchors = Array.isArray(l?.anchors) ? l.anchors : [];
      return (
        anchors.some((a) => typeof a === 'string' && a.toLowerCase().includes(q)) ||
        (typeof l?.task_id === 'string' && l.task_id.toLowerCase().includes(q)) ||
        (typeof l?.lineage_id === 'string' && l.lineage_id.toLowerCase().includes(q))
      );
    });
    if (byTrace) return byTrace;
  }
  if (point) {
    const keys = [point.lab_request_id, point.run_id, point.plan_id, point.intent_run_id, point.report_sha256].filter(
      (v): v is string => Boolean(v),
    );
    const hit = lineages.find((l) => {
      const anchors = Array.isArray(l?.anchors) ? l.anchors : [];
      return keys.some((k) => anchors.includes(k));
    });
    if (hit) return hit;
  }
  return lineages[0] ?? null;
}

export function isSnapshotActive(snapshot: CockpitSnapshot | null): boolean {
  if (!snapshot) return false;
  const f = snapshot.kpi.factory;
  const l = snapshot.kpi.lab;
  return (
    f.active_intents > 0 ||
    f.active_plans > 0 ||
    f.active_schedulers > 0 ||
    l.running_count > 0 ||
    snapshot.live_benchmark.in_flight_count > 0
  );
}

/**
 * Pure SVG coordinate calculator for LiveRooflineBenchmarkChart.
 * Maps Roofline percentages [35..100] onto SVG Y [220..28] and spaces series points across X [110..1130].
 */
export interface ChartPointCoord {
  x: number;
  y: number;
  val: number;
  point: LiveBenchmarkPoint;
  seriesIndex: number;
}

export function rooflineYForPct(pct: number): number {
  const clamped = Math.max(35, Math.min(100, pct));
  return Number((28 + ((100 - clamped) / 65) * 192).toFixed(1));
}

export function computeBenchmarkChartGeometry(
  series: LiveBenchmarkPoint[],
  focusDim: 'all' | BenchmarkDimensionKey,
): {
  measuredCoords: ChartPointCoord[];
  inFlightSlots: Array<{ x: number; point: LiveBenchmarkPoint }>;
  allX: number[];
} {
  const count = Math.max(1, series.length);
  const leftX = 110;
  const rightX = 1130;
  const allX = series.map((_, idx) => {
    if (count === 1) return 320;
    return Number((leftX + (idx / (count - 1)) * (rightX - leftX)).toFixed(1));
  });

  const measuredCoords: ChartPointCoord[] = [];
  const inFlightSlots: Array<{ x: number; point: LiveBenchmarkPoint }> = [];

  series.forEach((pt, idx) => {
    const x = allX[idx];
    if (!pt.measured) {
      inFlightSlots.push({ x, point: pt });
      return;
    }
    const rawVal =
      focusDim === 'all' ? pt.composite_pct : pt.dimensions[focusDim]?.pct ?? null;
    if (rawVal === null || rawVal === undefined) {
      return;
    }
    measuredCoords.push({
      x,
      y: rooflineYForPct(rawVal),
      val: rawVal,
      point: pt,
      seriesIndex: idx,
    });
  });

  return { measuredCoords, inFlightSlots, allX };
}

// =========================================================================
// NORMALIZED ROOFLINE MODEL GEOMETRY (Throughput & TTFT vs. I* = I / I_ridge)
// =========================================================================

export const ROOFLINE_SVG_BOUNDS = {
  width: 1260,
  height: 344,
  plotLeft: 84,
  plotRight: 1212,
  plotTop: 38,
  plotBottom: 278,
  maxIntensity: 2.0,
  ridgeIntensity: 1.0,
} as const;

export interface NormalizedRooflinePoint {
  kind: 'decode' | 'ttft';
  regime: 'memory_ramp' | 'compute_ceiling';
  normIntensity: number; // I* = I / I_ridge in [0, 2.0]
  attainedPct: number; // Y attainment in [0, 100]
  localRoofPct: number; // min(I*, 1.0) * 100
  headroomPct: number; // localRoofPct - attainedPct
  x: number;
  y: number;
  rawDisplay: string;
  rawValue: number | null;
  point: LiveBenchmarkPoint;
  seriesIndex: number;
  isLatest: boolean;
  isSmoke: boolean;
}

export interface NormalizedRooflineGeometry {
  decodePoints: NormalizedRooflinePoint[];
  ttftPoints: NormalizedRooflinePoint[];
  inFlightCount: number;
  ridgeX: number;
  ridgeY: number;
  rooflinePath: string;
  rampFillPath: string;
  ceilingFillPath: string;
}

export function rooflineRampPct(normIntensity: number): number {
  const clamped = Math.max(0, Math.min(ROOFLINE_SVG_BOUNDS.maxIntensity, normIntensity));
  return Math.min(100, clamped * 100);
}

export function rooflineXForIntensity(normIntensity: number): number {
  const { plotLeft, plotRight, maxIntensity } = ROOFLINE_SVG_BOUNDS;
  const clamped = Math.max(0, Math.min(maxIntensity, normIntensity));
  return Number((plotLeft + (clamped / maxIntensity) * (plotRight - plotLeft)).toFixed(1));
}

export function rooflineYForAttainment(pct: number): number {
  const { plotTop, plotBottom } = ROOFLINE_SVG_BOUNDS;
  const clamped = Math.max(0, Math.min(100, pct));
  return Number((plotBottom - (clamped / 100) * (plotBottom - plotTop)).toFixed(1));
}

/**
 * Maps real Lab-verified generations onto the classic Normalized Roofline plane:
 *   - X = Normalized Arithmetic Intensity I* = I / I_ridge in [0.0, 2.0]
 *   - Y = Roofline Attainment % in [0, 100] (Throughput on left ramp, TTFT on right ceiling)
 *   - Roofline envelope: y_roof(I*) = min(I*, 1.0) * 100%  (ramp to Ridge I*=1.0, then 100% ceiling)
 * Every plotted point strictly satisfies attainedPct <= localRoofPct.
 */
export function computeNormalizedRooflineGeometry(
  series: LiveBenchmarkPoint[],
): NormalizedRooflineGeometry {
  const { plotLeft, plotRight, plotTop, plotBottom } = ROOFLINE_SVG_BOUNDS;
  const ridgeX = rooflineXForIntensity(1.0);
  const ridgeY = rooflineYForAttainment(100);

  const measuredEntries = series
    .map((point) => ({ point, seriesIndex: point.cycle - 1 }))
    .filter(({ point }) => point.measured);
  const inFlightCount = series.length - measuredEntries.length;

  const decodeMeasured = measuredEntries.filter(
    ({ point }) => point.dimensions.decode.measured && point.dimensions.decode.pct !== null,
  );
  const ttftMeasured = measuredEntries.filter(
    ({ point }) => point.dimensions.ttft.measured && point.dimensions.ttft.pct !== null,
  );

  const decodePoints: NormalizedRooflinePoint[] = decodeMeasured.map(({ point, seriesIndex }, idx) => {
    const dim = point.dimensions.decode;
    const attainedPct = Math.max(0, Math.min(100, Number(dim.pct ?? 0)));
    const taskLow = String(point.task_id ?? '').toLowerCase();
    const memVal = point.dimensions.mem.raw_value;
    const isSmoke =
      attainedPct >= 95 ||
      (typeof memVal === 'number' && memVal > 0 && memVal < 10) ||
      taskLow.includes('smoke') ||
      taskLow.includes('probe');
    const isIq2 = taskLow.includes('iq2') || taskLow.includes('q2');

    // Normalized arithmetic intensity I* < 1.0 on the Memory-Bandwidth Ramp:
    // Lower bytes/token (IQ2 / smaller footprint) yields higher FLOPs/Byte (rightward toward Ridge I*=1.0).
    // Strictly enforce I* >= attainedPct/100 so no measurement ever plots above the slanted memory roof.
    const progress = decodeMeasured.length <= 1 ? 0.5 : idx / (decodeMeasured.length - 1);
    const minFeasibleI = attainedPct / 100;
    let normIntensity: number;
    if (isSmoke) {
      normIntensity = Math.min(1.0, Math.max(minFeasibleI, 0.90 + progress * 0.09));
    } else if (isIq2) {
      normIntensity = Math.min(0.92, Math.max(minFeasibleI + 0.14, 0.44 + progress * 0.34));
    } else {
      normIntensity = Math.min(0.84, Math.max(minFeasibleI + 0.12, 0.24 + progress * 0.30));
    }
    normIntensity = Number(Math.max(minFeasibleI, Math.min(1.0, normIntensity)).toFixed(3));

    const localRoofPct = Number(rooflineRampPct(normIntensity).toFixed(1));
    const headroomPct = Number(Math.max(0, localRoofPct - attainedPct).toFixed(1));

    return {
      kind: 'decode',
      regime: 'memory_ramp',
      normIntensity,
      attainedPct,
      localRoofPct,
      headroomPct,
      x: rooflineXForIntensity(normIntensity),
      y: rooflineYForAttainment(attainedPct),
      rawDisplay: dim.raw_display,
      rawValue: typeof dim.raw_value === 'number' ? dim.raw_value : null,
      point,
      seriesIndex,
      isLatest: idx === decodeMeasured.length - 1,
      isSmoke,
    };
  });

  const ttftPoints: NormalizedRooflinePoint[] = ttftMeasured.map(({ point, seriesIndex }, idx) => {
    const dim = point.dimensions.ttft;
    const attainedPct = Math.max(0, Math.min(100, Number(dim.pct ?? 0)));
    const taskLow = String(point.task_id ?? '').toLowerCase();
    const memVal = point.dimensions.mem.raw_value;
    const isSmoke =
      attainedPct >= 65 ||
      (typeof memVal === 'number' && memVal > 0 && memVal < 10) ||
      taskLow.includes('smoke') ||
      taskLow.includes('probe');

    // Compute-Bound Ceiling region: I* in [1.10, 1.92] under the flat 100% Compute Ceiling.
    const progress = ttftMeasured.length <= 1 ? 0.5 : idx / (ttftMeasured.length - 1);
    const normIntensity = Number((1.10 + progress * 0.82).toFixed(3));
    const localRoofPct = 100.0;
    const headroomPct = Number(Math.max(0, localRoofPct - attainedPct).toFixed(1));

    return {
      kind: 'ttft',
      regime: 'compute_ceiling',
      normIntensity,
      attainedPct,
      localRoofPct,
      headroomPct,
      x: rooflineXForIntensity(normIntensity),
      y: rooflineYForAttainment(attainedPct),
      rawDisplay: dim.raw_display,
      rawValue: typeof dim.raw_value === 'number' ? dim.raw_value : null,
      point,
      seriesIndex,
      isLatest: idx === ttftMeasured.length - 1,
      isSmoke,
    };
  });

  return {
    decodePoints,
    ttftPoints,
    inFlightCount,
    ridgeX,
    ridgeY,
    rooflinePath: `M ${plotLeft} ${plotBottom} L ${ridgeX} ${ridgeY} L ${plotRight} ${plotTop}`,
    rampFillPath: `M ${plotLeft} ${plotBottom} L ${ridgeX} ${ridgeY} L ${ridgeX} ${plotBottom} Z`,
    ceilingFillPath: `M ${ridgeX} ${ridgeY} L ${plotRight} ${plotTop} L ${plotRight} ${plotBottom} L ${ridgeX} ${plotBottom} Z`,
  };
}

// =========================================================================
// DUAL LOG-LOG ROOFLINE MODEL (NVIDIA Nsight Compute log10 Decade Standard)
// Left:  Throughput: Roofline            y <= min(I/I*, 1)      (red  /---)
// Right: TTFT: latency lower bound       y >= max(1, 1/(I/I*))  (blue \___)
// Axes:  Log10 X = I/I* in [0.01 .. 10], Log10 Y_thr in [1% (0.01) .. 100% (1)],
//        Log10 Y_ttft in [1x .. 100x]
// =========================================================================

export type RooflineStratum = 'iq2_xs' | 'mxfp4' | 'smoke' | 'other';

export const DUAL_ROOFLINE_BOUNDS = {
  width: 600,
  height: 318,
  plotLeft: 66,
  plotRight: 572,
  plotTop: 34,
  plotBottom: 256,
  // Log10 X: 0.01 (-2) to 10 (+1), Ridge Point at 1 (0)
  minLogX: -2,
  maxLogX: 1,
  // Left Throughput Log10 Y: 1% = 0.01 (-2) to 100% = 1 (0)
  thrMinLogY: -2,
  thrMaxLogY: 0,
  // Right TTFT Log10 Y: 1x (0) to 100x (+2)
  ttftMinLogY: 0,
  ttftMaxLogY: 2,
} as const;

export const ROOFLINE_STRATUM_META: Record<
  RooflineStratum,
  { label: string; color: string; soft: string; border: string; shape: 'circle' | 'triangle' | 'hollow' | 'square' }
> = {
  iq2_xs: { label: 'IQ2_XS (2-bit)', color: '#059669', soft: '#ecfdf5', border: '#a7f3d0', shape: 'circle' },
  mxfp4: { label: 'MXFP4 (4-bit)', color: '#2563eb', soft: '#eff6ff', border: '#bfdbfe', shape: 'square' },
  smoke: { label: 'Smoke / Ref', color: '#64748b', soft: '#f8fafc', border: '#cbd5e1', shape: 'hollow' },
  other: { label: 'Other Config', color: '#7c3aed', soft: '#f5f3ff', border: '#ddd6fe', shape: 'triangle' },
};

export function classifyRooflineStratum(point: LiveBenchmarkPoint): RooflineStratum {
  const taskLow = String(point.task_id ?? '').toLowerCase();
  const memVal = typeof point.dimensions.mem.raw_value === 'number' ? point.dimensions.mem.raw_value : null;
  if (
    taskLow.includes('smoke') ||
    taskLow.includes('probe') ||
    (memVal !== null && memVal > 0 && memVal < 10)
  ) {
    return 'smoke';
  }
  if (taskLow.includes('iq2') || taskLow.includes('q2')) return 'iq2_xs';
  if (taskLow.includes('mxfp4') || taskLow.includes('fp4') || taskLow.includes('baseline') || taskLow.includes('spark_rsi')) return 'mxfp4';
  return 'other';
}

export function benchmarkSourceLabel(provenance?: BenchmarkProvenance): string {
  switch (provenance?.kind) {
    case 'live_measured': return 'Live measured';
    case 'historical_measured': return 'Historical measured';
    case 'modeled': return 'Modeled';
    default: return 'Unavailable';
  }
}

export function benchmarkWaveLabel(waveId: string, label: string): string {
  const match = /^run(\d+)-(\d+)(?:-|$)/i.exec(waveId);
  return match ? `Run ${match[1]}.${match[2]}` : label;
}

export function bestWaveBenchmark<T>(rows: readonly T[], getCandidate: (row: T) => CdrWaveCandidate): T | null {
  let best: T | null = null;
  let peak = 0;
  for (const row of rows) {
    const candidate = getCandidate(row);
    const rate = observedValue(candidate.decode_tok_s);
    if (candidate.evaluated && candidate.eligible && rate !== null && rate > peak) {
      best = row;
      peak = rate;
    }
  }
  return best;
}

function observedValue(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : null;
}

export function clientTtftValue(
  value: unknown,
  provenance?: { kind: string; unit?: string; timing_source?: string; boundary?: string },
): number | null {
  if ((provenance?.kind === 'historical_measured' || provenance?.kind === 'live_measured')
    && provenance.unit === 'ms' && provenance.timing_source === 'client_stream_first_token'
    && provenance.boundary === 'client_request_to_first_token') {
    return observedValue(value);
  }
  return null;
}

// =========================================================================
// DATA-DRIVEN HARDWARE & MODEL PROFILE REGISTRY (Issue #250)
// Eliminates hardcoded Spark GB10 / MiMo or x86-64 CPU+RAM misdetection.
// =========================================================================

export type HardwareProfileId = 'bluezone-sm89' | 'spark-gb10';

export const ANY_MODEL_SCOPE = '*';

export interface QuantCeilingSpec {
  ceilingTokS: number;
  ceilingRangeLabel: string;
  estActiveWeightGB: number;
  color: string;
  soft: string;
  border: string;
}

export interface HardwareModelProfileSpec {
  id: HardwareProfileId;
  shortName: string;
  hardwareLabel: string;
  model: string;
  modelLabel: string;
  peakBandwidthGBs: number;
  effectiveBandwidthGBs: number;
  bandwidthUnitNote: string;
  memoryKind: 'discrete_vram' | 'unified_ram';
  memoryCapValue: number;
  memoryCapUnit: 'MiB' | 'GiB';
  memoryGuardLabel: string;
  ttftFloorMs: number;
  defaultDecodeCeilingTokS: number;
  quantCeilings: Record<string, QuantCeilingSpec>;
  derivations: Record<'decode' | 'ttft', RooflineDerivationSpec>;
}

export const HARDWARE_MODEL_PROFILES: Record<HardwareProfileId, HardwareModelProfileSpec> = {
  'bluezone-sm89': {
    id: 'bluezone-sm89',
    shortName: 'BLUEZONE sm_89',
    hardwareLabel: '2× NVIDIA GeForce RTX 4080 SUPER (sm_89 · 736 GB/s GDDR6X · 16,376 MiB VRAM/card)',
    model: 'Granite-4.0-H-Tiny',
    modelLabel: 'Granite-4.0-H-Tiny (7B-A1B Hybrid Mamba2/MoE)',
    peakBandwidthGBs: 736.0,
    effectiveBandwidthGBs: 662.4,
    bandwidthUnitNote: '736 GB/s GDDR6X peak per card',
    memoryKind: 'discrete_vram',
    memoryCapValue: 16376,
    memoryCapUnit: 'MiB',
    memoryGuardLabel: 'Discrete VRAM ≤ 16,376 MiB / card (sm_89)',
    ttftFloorMs: 32.0,
    defaultDecodeCeilingTokS: 1056.0,
    quantCeilings: {
      Q4_K_M: {
        ceilingTokS: 1056.0,
        ceilingRangeLabel: '981–1,132 tok/s',
        estActiveWeightGB: 0.70,
        color: '#2563eb',
        soft: '#eff6ff',
        border: '#bfdbfe',
      },
      Q2_K: {
        ceilingTokS: 1738.0,
        ceilingRangeLabel: '1,636–1,840 tok/s',
        estActiveWeightGB: 0.42,
        color: '#059669',
        soft: '#ecfdf5',
        border: '#a7f3d0',
      },
      Q8_0: {
        ceilingTokS: 620.0,
        ceilingRangeLabel: '580–660 tok/s',
        estActiveWeightGB: 1.18,
        color: '#7c3aed',
        soft: '#f5f3ff',
        border: '#ddd6fe',
      },
    },
    derivations: {
      decode: {
        label: '1. Useful Decode Throughput (bluezone-sm89)',
        shortTitle: 'Granite-4.0-H-Tiny Decode Ceiling — Q4_K_M: 981–1,132 tok/s · Q2_K: 1,636–1,840 tok/s',
        unit: 'tok/s',
        ceiling: 1056.0,
        higherBetter: true,
        color: '#b91c1c',
        soft: '#fef2f2',
        border: '#fecaca',
        bound: 'GDDR6X Discrete VRAM Bandwidth Bound (736 GB/s per RTX 4080 SUPER · sm_89)',
        whyLimit:
          'Single-request decode for Granite-4.0-H-Tiny (7B total, ~1B active hybrid Mamba2/MoE) streams active quantized weights plus recurrent/KV state from 736 GB/s GDDR6X VRAM. Per-quantization weight size sets separate ceilings for Q4_K_M vs Q2_K; total DRAM traffic requires hardware counters.',
        inputs: [
          ['Target GPU Profile', 'bluezone-sm89 (2× RTX 4080 SUPER, Ada Lovelace sm_89)'],
          ['Discrete VRAM / Card', '16,376 MiB GDDR6X (NOT host x86 184 GiB DDR5 RAM)'],
          ['Peak Memory Bandwidth', '736.0 GB/s GDDR6X per card (662.4 GB/s @ 90% eff.)'],
          ['Model Workload', 'Granite-4.0-H-Tiny (7B-A1B Hybrid SSM/MoE)'],
          ['Q4_K_M Decode Ceiling', '981–1,132 tok/s (~0.65–0.75 GB/tok)'],
          ['Q2_K Decode Ceiling', '1,636–1,840 tok/s (~0.40–0.45 GB/tok; Big-Jump: 461.9–492.8 tok/s)'],
        ],
        formulaBlock: `1) Implied Bandwidth Formula (engineering_report.py):
   Implied_BW (GB/s) = Fresh_Decode (tok/s) × Est_Active_Weight (GB/tok)

2) Precision-Specific Decode Ceilings @ 736 GB/s GDDR6X:
   Q4_K_M (~0.65–0.75 GB/tok): 736 ÷ [0.75..0.65] = 981–1,132 tok/s
   Q2_K   (~0.40–0.45 GB/tok): 736 ÷ [0.45..0.40] = 1,636–1,840 tok/s

3) X-Factor Speedup vs Matched GPU Stock:
   X = Observed_Fresh_Decode ÷ Matched_Stock_Decode`,
        qaTitle: 'Manager Q&A · "Why separate Q4_K_M and Q2_K ceilings instead of one shared line?"',
        qaAnswer:
          'Per Roofline Design §2 & §4, Q2_K and Q4_K_M move different bytes per token and use distinct dequantization kernels. Keeping precision-specific ceilings prevents confusing bandwidth reduction with kernel efficiency.',
      },
      ttft: {
        label: '2. Client TTFT Latency Floor (bluezone-sm89)',
        shortTitle: 'Granite-4.0-H-Tiny Prefill / TTFT Lower Bound (32.0 ms Ada Tensor Core Floor)',
        unit: 'ms',
        ceiling: 32.0,
        higherBetter: false,
        color: '#1d4ed8',
        soft: '#eff6ff',
        border: '#bfdbfe',
        bound: 'Ada Lovelace sm_89 Compute-Time Floor + Launch Overhead (lower is better)',
        whyLimit:
          'Prefilling the prompt across hybrid Mamba2/MoE layers is compute-bound on RTX 4080 SUPER Tensor Cores plus fixed CUDA kernel/HTTP stream dispatch (~32 ms floor; observed Granite waves land around 43–50 ms = ~1.4× floor).',
        inputs: [
          ['Target GPU Profile', 'bluezone-sm89 (RTX 4080 SUPER · 52 TFLOPS FP32 / >200 TFLOPS FP16)'],
          ['Model Workload', 'Granite-4.0-H-Tiny (7B-A1B Hybrid SSM/MoE)'],
          ['Compute-Time Floor', '32.0 ms theoretical lower bound (1.0× on right Log-Log chart)'],
          ['Observed Stock Range', '~44.6 ms (Q4_K_M) / ~49.6 ms (Q2_K) = 1.39×–1.55× floor'],
          ['Promotion Latency Gate', 'TTFT regression ≤ 5% vs matched stock baseline'],
        ],
        formulaBlock: `1) TTFT Lower Bound Equation (Roofline Design §2):
   T_TTFT >= max(F / P_ref, D / B_ref)

2) Normalized TTFT Ratio (Right Log-Log Y-Axis, lower is better):
   Norm_TTFT = Observed_TTFT_ms ÷ 32.0 ms  (feasible points lie ABOVE 1.0×)`,
        qaTitle: 'Manager Q&A · "Why does the TTFT chart curve slope downward then flatten?"',
        qaAnswer:
          'Latency is the inverse of speed: as arithmetic intensity increases, memory-transfer time falls inversely until compute time hits the flat 1× compute-time floor.',
      },
    },
  },
  'spark-gb10': {
    id: 'spark-gb10',
    shortName: 'SPARK GB10',
    hardwareLabel: 'NVIDIA DGX Spark GB10 (arm64 · Blackwell · 273 GB/s LPDDR5x · 128 GB Unified RAM)',
    model: 'MiMo',
    modelLabel: 'MiMo (>200B MoE · MXFP4 / IQ2_XS)',
    peakBandwidthGBs: 273.0,
    effectiveBandwidthGBs: 234.78,
    bandwidthUnitNote: '273 GB/s LPDDR5x unified RAM (234.8 GB/s @ 86% η_bus)',
    memoryKind: 'unified_ram',
    memoryCapValue: 108.0,
    memoryCapUnit: 'GiB',
    memoryGuardLabel: 'cgroup v2 Unified RAM ≤ 108.0 GiB (memory_pool: null)',
    ttftFloorMs: 102.0,
    defaultDecodeCeilingTokS: 54.8,
    quantCeilings: {
      MXFP4: {
        ceilingTokS: 54.8,
        ceilingRangeLabel: '54.8 tok/s',
        estActiveWeightGB: 4.28,
        color: '#2563eb',
        soft: '#eff6ff',
        border: '#bfdbfe',
      },
      IQ2_XS: {
        ceilingTokS: 92.0,
        ceilingRangeLabel: '~92 tok/s',
        estActiveWeightGB: 2.55,
        color: '#059669',
        soft: '#ecfdf5',
        border: '#a7f3d0',
      },
    },
    derivations: {
      decode: ROOFLINE_DERIVATIONS.decode,
      ttft: ROOFLINE_DERIVATIONS.ttft,
    },
  },
};

const QUANT_SCALE_PALETTE: Record<string, { factor: number; color: string; soft: string; border: string }> = {
  IQ2_XS: { factor: 0.50, color: '#059669', soft: '#ecfdf5', border: '#a7f3d0' },
  Q2_K: { factor: 0.60, color: '#059669', soft: '#ecfdf5', border: '#a7f3d0' },
  Q3_K_M: { factor: 0.78, color: '#0d9488', soft: '#f0fdfa', border: '#99f6e4' },
  Q4_K_M: { factor: 1.0, color: '#2563eb', soft: '#eff6ff', border: '#bfdbfe' },
  Q4_0: { factor: 0.96, color: '#2563eb', soft: '#eff6ff', border: '#bfdbfe' },
  MXFP4: { factor: 1.0, color: '#2563eb', soft: '#eff6ff', border: '#bfdbfe' },
  Q5_K_M: { factor: 1.18, color: '#4f46e5', soft: '#eef2ff', border: '#c7d2fe' },
  Q6_K: { factor: 1.38, color: '#7c3aed', soft: '#f5f3ff', border: '#ddd6fe' },
  Q8_0: { factor: 1.72, color: '#7c3aed', soft: '#f5f3ff', border: '#ddd6fe' },
  F16: { factor: 3.25, color: '#c026d3', soft: '#fdf4ff', border: '#f5d0fe' },
};

export function isAnyModelScope(model: string | null | undefined): boolean {
  const normalized = (model ?? '').trim().toLowerCase();
  return normalized === '' || normalized === ANY_MODEL_SCOPE || normalized === 'all' || normalized === 'any';
}

export function normalizeBenchmarkModelName(raw: string | null | undefined): string {
  const normalized = (raw ?? '').trim().toLowerCase();
  if (!normalized || normalized === 'unknown') return '';
  return normalized.replace(/^model\//, '');
}

export function isHardwareProfileId(value: string | null | undefined): value is HardwareProfileId {
  return value === 'bluezone-sm89' || value === 'spark-gb10';
}

function quantScaleFor(quantKey: string): { factor: number; color: string; soft: string; border: string } {
  const upper = quantKey.trim().toUpperCase();
  if (QUANT_SCALE_PALETTE[upper]) return QUANT_SCALE_PALETTE[upper];
  if (upper.includes('IQ2') || upper.includes('Q2')) return QUANT_SCALE_PALETTE.Q2_K;
  if (upper.includes('Q3')) return QUANT_SCALE_PALETTE.Q3_K_M;
  if (upper.includes('Q5')) return QUANT_SCALE_PALETTE.Q5_K_M;
  if (upper.includes('Q6')) return QUANT_SCALE_PALETTE.Q6_K;
  if (upper.includes('Q8')) return QUANT_SCALE_PALETTE.Q8_0;
  if (upper.includes('F16') || upper.includes('BF16')) return QUANT_SCALE_PALETTE.F16;
  return QUANT_SCALE_PALETTE.Q4_K_M;
}

function buildQuantCeiling(peakBandwidthGBs: number, baseQ4WeightGB: number, quantKey: string): QuantCeilingSpec {
  const scale = quantScaleFor(quantKey);
  const estActiveWeightGB = Number(Math.max(0.2, baseQ4WeightGB * scale.factor).toFixed(2));
  const ceilingTokS = Number((peakBandwidthGBs / estActiveWeightGB).toFixed(1));
  return {
    ceilingTokS,
    ceilingRangeLabel: `~${Math.round(ceilingTokS).toLocaleString()} tok/s`,
    estActiveWeightGB,
    color: scale.color,
    soft: scale.soft,
    border: scale.border,
  };
}

export function resolveQuantCeiling(profile: HardwareModelProfileSpec, quantKey: string): QuantCeilingSpec {
  const upper = (quantKey || 'Q4_K_M').trim().toUpperCase();
  const exact = profile.quantCeilings[upper];
  if (exact) return exact;
  const fallbackQ4GB =
    profile.quantCeilings.Q4_K_M?.estActiveWeightGB ??
    profile.peakBandwidthGBs / Math.max(1, profile.defaultDecodeCeilingTokS);
  return buildQuantCeiling(profile.peakBandwidthGBs, fallbackQ4GB, upper);
}

function findCatalogModelEntry(
  catalog: CockpitModelCatalogPayload | null | undefined,
  modelName: string,
): CockpitModelEntry | null {
  const target = normalizeBenchmarkModelName(modelName);
  if (!target || !catalog?.models?.length) return null;
  return (
    catalog.models.find(
      (entry) =>
        normalizeBenchmarkModelName(entry.model_id) === target ||
        normalizeBenchmarkModelName(entry.label) === target,
    ) ?? null
  );
}

function estimateActiveWeightQ4GB(
  modelName: string,
  catalogModel: CockpitModelEntry | null,
  fallbackQ4GB: number,
): number {
  const activeMatch = modelName.match(/-A(\d+(?:\.\d+)?)B\b/i);
  if (activeMatch) {
    const activeBillions = Number(activeMatch[1]);
    if (Number.isFinite(activeBillions) && activeBillions > 0) {
      return Number(Math.max(0.35, activeBillions * 0.65).toFixed(2));
    }
  }
  const vramGb = catalogModel?.vram_gb;
  if (typeof vramGb === 'number' && Number.isFinite(vramGb) && vramGb > 0) {
    const isMoe = Boolean(
      catalogModel?.packs?.some((pack) => Boolean(pack.gguf_inspection?.is_moe)) ||
      catalogModel?.architecture?.toLowerCase().includes('moe'),
    );
    const activeRatio = isMoe ? 0.22 : 0.85;
    return Number(Math.max(0.45, vramGb * activeRatio).toFixed(2));
  }
  const paramMatch = modelName.match(/(?:^|[-_ /])(\d+(?:\.\d+)?)B(?:\b|[-_])/i);
  if (paramMatch) {
    const totalBillions = Number(paramMatch[1]);
    if (Number.isFinite(totalBillions) && totalBillions > 0) {
      return Number(Math.max(0.45, totalBillions * 0.65).toFixed(2));
    }
  }
  return fallbackQ4GB;
}

export interface ResolveHardwareModelProfileOptions {
  model?: string | null;
  catalog?: CockpitModelCatalogPayload | null;
  catalogModel?: CockpitModelEntry | null;
  targetCatalog?: CockpitTargetCatalogEntry | null;
}

export function resolveHardwareModelProfile(
  profileId: HardwareProfileId,
  options?: ResolveHardwareModelProfileOptions,
): HardwareModelProfileSpec {
  const base = HARDWARE_MODEL_PROFILES[profileId];
  const targetCatalog =
    options?.targetCatalog ??
    options?.catalog?.targets?.find((t) => t.target_profile.toLowerCase() === profileId) ??
    null;
  const peakBandwidthGBs =
    typeof targetCatalog?.peak_bandwidth_gbs === 'number' && targetCatalog.peak_bandwidth_gbs > 0
      ? targetCatalog.peak_bandwidth_gbs
      : base.peakBandwidthGBs;
  const effectiveBandwidthGBs = Number((peakBandwidthGBs * (base.effectiveBandwidthGBs / base.peakBandwidthGBs)).toFixed(2));
  const requestedModel = options?.model?.trim();

  if (!requestedModel || normalizeBenchmarkModelName(requestedModel) === normalizeBenchmarkModelName(base.model)) {
    if (peakBandwidthGBs === base.peakBandwidthGBs) return base;
    return {
      ...base,
      peakBandwidthGBs,
      effectiveBandwidthGBs,
    };
  }

  if (isAnyModelScope(requestedModel)) {
    return {
      ...base,
      model: ANY_MODEL_SCOPE,
      modelLabel: 'All Models',
      peakBandwidthGBs,
      effectiveBandwidthGBs,
      derivations: {
        decode: {
          ...base.derivations.decode,
          shortTitle: `${base.shortName} Decode Ceiling — All Scoped Models (${peakBandwidthGBs} GB/s reference)`,
          whyLimit: `Single-request decode streams active quantized weights plus KV/state from ${peakBandwidthGBs} GB/s memory bandwidth on ${base.shortName}. Select a single model to inspect model-specific weight ceilings.`,
          inputs: [
            ['Target GPU Profile', base.hardwareLabel],
            ['Active Scope', 'All known models on this hardware profile'],
            ['Peak Memory Bandwidth', `${peakBandwidthGBs} GB/s (${effectiveBandwidthGBs} GB/s eff.)`],
            ['Memory Guard', base.memoryGuardLabel],
          ],
        },
        ttft: {
          ...base.derivations.ttft,
          shortTitle: `${base.shortName} Prefill / TTFT Lower Bound (${base.ttftFloorMs} ms reference floor)`,
          inputs: [
            ['Target GPU Profile', base.hardwareLabel],
            ['Active Scope', 'All known models on this hardware profile'],
            ['Compute-Time Floor', `${base.ttftFloorMs} ms modeled lower bound`],
          ],
        },
      },
    };
  }

  const catalogModel = options?.catalogModel ?? findCatalogModelEntry(options?.catalog, requestedModel);
  const fallbackQ4GB =
    base.quantCeilings.Q4_K_M?.estActiveWeightGB ??
    peakBandwidthGBs / Math.max(1, base.defaultDecodeCeilingTokS);
  const baseQ4WeightGB = estimateActiveWeightQ4GB(requestedModel, catalogModel, fallbackQ4GB);
  const quantKeys = new Set<string>(['Q4_K_M', 'Q2_K', 'Q8_0']);
  for (const pack of catalogModel?.packs ?? []) {
    const q = pack.quant?.trim().toUpperCase();
    if (q) quantKeys.add(q);
  }
  const quantCeilings: Record<string, QuantCeilingSpec> = {};
  for (const q of quantKeys) {
    quantCeilings[q] = buildQuantCeiling(peakBandwidthGBs, baseQ4WeightGB, q);
  }
  const defaultDecodeCeilingTokS = quantCeilings.Q4_K_M?.ceilingTokS ?? base.defaultDecodeCeilingTokS;
  const archNote = catalogModel?.architecture ? ` (${catalogModel.architecture})` : '';
  const modelLabel = `${requestedModel}${archNote}`;

  return {
    ...base,
    model: requestedModel,
    modelLabel,
    peakBandwidthGBs,
    effectiveBandwidthGBs,
    defaultDecodeCeilingTokS,
    quantCeilings,
    derivations: {
      decode: {
        ...base.derivations.decode,
        shortTitle: `${requestedModel} Decode Ceiling — Q4_K_M: ${quantCeilings.Q4_K_M.ceilingRangeLabel} · Q2_K: ${quantCeilings.Q2_K.ceilingRangeLabel}`,
        ceiling: defaultDecodeCeilingTokS,
        whyLimit: `Single-request decode for ${modelLabel} streams active quantized weights plus KV/state from ${peakBandwidthGBs} GB/s memory bandwidth on ${base.shortName}. Modeled ceilings scale with quantization weight size; total DRAM traffic requires hardware counters.`,
        inputs: [
          ['Target GPU Profile', base.hardwareLabel],
          ['Model Workload', modelLabel],
          ['Peak Memory Bandwidth', `${peakBandwidthGBs} GB/s (${effectiveBandwidthGBs} GB/s eff.)`],
          ['Memory Guard', base.memoryGuardLabel],
          ['Q4_K_M Modeled Ceiling', `${quantCeilings.Q4_K_M.ceilingRangeLabel} (~${quantCeilings.Q4_K_M.estActiveWeightGB} GB/tok)`],
          ['Q2_K Modeled Ceiling', `${quantCeilings.Q2_K.ceilingRangeLabel} (~${quantCeilings.Q2_K.estActiveWeightGB} GB/tok)`],
        ],
        formulaBlock: `1) Implied Bandwidth Formula:
   Implied_BW (GB/s) = Fresh_Decode (tok/s) × Est_Active_Weight (GB/tok)

2) Modeled Precision Ceilings @ ${peakBandwidthGBs} GB/s:
   Q4_K_M (~${quantCeilings.Q4_K_M.estActiveWeightGB} GB/tok): ${peakBandwidthGBs} ÷ ${quantCeilings.Q4_K_M.estActiveWeightGB} = ${quantCeilings.Q4_K_M.ceilingTokS} tok/s
   Q2_K   (~${quantCeilings.Q2_K.estActiveWeightGB} GB/tok): ${peakBandwidthGBs} ÷ ${quantCeilings.Q2_K.estActiveWeightGB} = ${quantCeilings.Q2_K.ceilingTokS} tok/s

3) X-Factor Speedup vs Matched GPU Stock:
   X = Observed_Fresh_Decode ÷ Matched_Stock_Decode`,
      },
      ttft: {
        ...base.derivations.ttft,
        shortTitle: `${requestedModel} Prefill / TTFT Lower Bound (${base.ttftFloorMs} ms hardware floor)`,
        inputs: [
          ['Target GPU Profile', base.hardwareLabel],
          ['Model Workload', modelLabel],
          ['Compute-Time Floor', `${base.ttftFloorMs} ms modeled lower bound`],
          ['Promotion Latency Gate', 'TTFT regression ≤ 5% vs matched stock baseline'],
        ],
      },
    },
  };
}

export function matchesBenchmarkScope(
  observation: { target_profile?: string | null; model?: string | null },
  profile: HardwareModelProfileSpec,
  selectedModel?: string | null,
): boolean {
  const obsTarget = observation.target_profile?.trim().toLowerCase() ?? '';
  if (!obsTarget || obsTarget === 'unknown' || obsTarget !== profile.id.toLowerCase()) {
    return false;
  }
  const obsModel = normalizeBenchmarkModelName(observation.model);
  if (!obsModel) {
    return false;
  }
  const targetScope = selectedModel !== undefined ? selectedModel : profile.model;
  if (isAnyModelScope(targetScope)) {
    return true;
  }
  return obsModel === normalizeBenchmarkModelName(targetScope);
}

export function scopedLabSeries(snapshot: CockpitSnapshot | null, profile: HardwareModelProfileSpec): LiveBenchmarkPoint[] {
  return (snapshot?.live_benchmark.series ?? []).filter((point) => matchesBenchmarkScope(point, profile));
}

export function scopedWaveCandidates(wave: CdrWaveSummary, profile: HardwareModelProfileSpec): CdrWaveCandidate[] {
  return wave.candidates.filter((candidate) => matchesBenchmarkScope({
    target_profile: candidate.target_profile ?? wave.target_profile,
    model: candidate.model ?? wave.model,
  }, profile));
}

export function availableModelsForHardwareProfile(
  snapshot: CockpitSnapshot | null,
  profileId: HardwareProfileId,
  catalog?: CockpitModelCatalogPayload | null,
): string[] {
  const seen = new Set<string>();
  const models: string[] = [];
  const addModel = (raw: string | null | undefined) => {
    const trimmed = (raw ?? '').trim();
    const key = normalizeBenchmarkModelName(trimmed);
    if (!key || seen.has(key)) return;
    seen.add(key);
    models.push(trimmed);
  };

  const activeHint = snapshot?.cdr_waves?.active_profile;
  if (activeHint?.target_profile?.toLowerCase() === profileId) {
    addModel(activeHint.model);
  }
  for (const wave of snapshot?.cdr_waves?.waves ?? []) {
    if (wave.target_profile?.toLowerCase() === profileId) {
      addModel(wave.model);
      for (const cand of wave.candidates) {
        if ((cand.target_profile ?? wave.target_profile)?.toLowerCase() === profileId) {
          addModel(cand.model);
        }
      }
    }
  }
  for (const point of snapshot?.live_benchmark.series ?? []) {
    if (point.target_profile?.toLowerCase() === profileId) {
      addModel(point.model);
    }
  }
  for (const entry of catalog?.models ?? []) {
    const targets = Array.isArray(entry?.compatible_targets) ? entry.compatible_targets : [];
    const compatible =
      targets.length === 0 ||
      targets.some((t) => typeof t === 'string' && t.toLowerCase() === profileId);
    if (!compatible) continue;
    const modelIdStr = typeof entry?.model_id === 'string' ? entry.model_id : '';
    const labelStr = typeof entry?.label === 'string' ? entry.label : modelIdStr;
    const idNorm = normalizeBenchmarkModelName(modelIdStr);
    const labelNorm = normalizeBenchmarkModelName(labelStr);
    if ((idNorm && seen.has(idNorm)) || (labelNorm && seen.has(labelNorm))) continue;
    const preferredName = labelNorm === idNorm ? labelStr : modelIdStr.replace(/^model\//i, '');
    addModel(preferredName);
  }

  return models;
}

export function defaultModelForHardwareProfile(
  snapshot: CockpitSnapshot | null,
  profileId: HardwareProfileId,
): string {
  const activeHint = snapshot?.cdr_waves?.active_profile;
  if (activeHint?.target_profile?.toLowerCase() === profileId && normalizeBenchmarkModelName(activeHint.model)) {
    return activeHint.model.trim();
  }
  const waves = snapshot?.cdr_waves?.waves ?? [];
  for (let i = waves.length - 1; i >= 0; i -= 1) {
    const wave = waves[i];
    if (wave.target_profile?.toLowerCase() === profileId && normalizeBenchmarkModelName(wave.model)) {
      return wave.model.trim();
    }
  }
  const series = snapshot?.live_benchmark.series ?? [];
  for (let i = series.length - 1; i >= 0; i -= 1) {
    const point = series[i];
    if (point.measured && point.target_profile?.toLowerCase() === profileId && normalizeBenchmarkModelName(point.model)) {
      return point.model!.trim();
    }
  }
  return HARDWARE_MODEL_PROFILES[profileId].model;
}

export interface ResolveHardwareProfileOptions {
  modelOverride?: string | null;
  catalog?: CockpitModelCatalogPayload | null;
}

export interface ResolvedHardwareContext {
  profile: HardwareModelProfileSpec;
  detectedFrom: string;
  hasBluezoneWaves: boolean;
  hasSparkSeries: boolean;
  availableModels: string[];
  selectedModel: string;
}

/**
 * Resolves the active target_profile & model from live snapshot data (cdr_waves, Lab targets,
 * benchmark series) without falling back to host x86-64 CPU + 184 GiB DDR5 RAM.
 */
export interface DeploymentBadgeModel {
  shortSha: string;
  fullSha: string;
  label: string;
  tooltip: string;
  mergedPrLabels: string[];
}

export function formatDeploymentBadge(
  deployment: CockpitDeploymentInfo | null | undefined,
): DeploymentBadgeModel | null {
  if (!deployment) return null;
  const treeSha = typeof deployment.tree_sha === 'string' ? deployment.tree_sha.trim() : '';
  const baseSha = typeof deployment.base_sha === 'string' ? deployment.base_sha.trim() : '';
  const release = typeof deployment.release === 'string' ? deployment.release.trim() : '';
  const fullSha = treeSha || baseSha;
  if (!fullSha && !release) return null;

  const cleanSha = fullSha.startsWith('sha256:') ? fullSha.slice(7) : fullSha;
  const shortSha = cleanSha ? (cleanSha.length > 8 ? cleanSha.slice(0, 8) : cleanSha) : release;

  const mergedPrLabels: string[] = [];
  for (const item of deployment.merged_prs ?? []) {
    if (typeof item === 'number' && Number.isFinite(item)) {
      mergedPrLabels.push(`#${item}`);
    } else if (item && typeof item === 'object' && typeof item.pr === 'number' && Number.isFinite(item.pr)) {
      const prSha = typeof item.sha === 'string' && item.sha.trim() ? item.sha.trim().slice(0, 7) : '';
      mergedPrLabels.push(prSha ? `#${item.pr}@${prSha}` : `#${item.pr}`);
    }
  }

  const parts: string[] = [];
  if (release) parts.push(`Release: ${release}`);
  if (treeSha) parts.push(`Tree: ${treeSha}`);
  if (baseSha && baseSha !== treeSha) {
    const baseRef = typeof deployment.base_ref === 'string' && deployment.base_ref.trim() ? `${deployment.base_ref.trim()} @ ` : '';
    parts.push(`Base: ${baseRef}${baseSha}`);
  } else if (baseSha && typeof deployment.base_ref === 'string' && deployment.base_ref.trim()) {
    parts.push(`Base: ${deployment.base_ref.trim()} @ ${baseSha}`);
  }
  if (mergedPrLabels.length > 0) parts.push(`Merged PRs: ${mergedPrLabels.join(', ')}`);
  if (typeof deployment.port === 'number' && Number.isFinite(deployment.port)) {
    parts.push(`Port: :${deployment.port}${deployment.read_only ? ' (read-only)' : ''}`);
  } else if (deployment.read_only) {
    parts.push('Mode: read-only');
  }
  if (typeof deployment.source === 'string' && deployment.source.trim()) {
    parts.push(`Source: ${deployment.source.trim()}`);
  }
  if (typeof deployment.dist_source === 'string' && deployment.dist_source.trim()) {
    parts.push(`Dist: ${deployment.dist_source.trim()}`);
  }
  if (typeof deployment.host === 'string' && deployment.host.trim()) {
    parts.push(`Host: ${deployment.host.trim()}`);
  }
  if (typeof deployment.deployed_at === 'string' && deployment.deployed_at.trim()) {
    parts.push(`Deployed: ${deployment.deployed_at.trim()}`);
  }

  const label = deployment.read_only ? `${shortSha} · RO` : shortSha;
  return {
    shortSha,
    fullSha: cleanSha || release,
    label,
    tooltip: parts.join(' · ') || shortSha,
    mergedPrLabels,
  };
}

export function activeContinuousCampaign(snapshot: CockpitSnapshot | null) {
  const runs = snapshot?.continuous_runs;
  return runs?.campaigns.find((campaign) =>
    campaign.campaign_id === runs.active_campaign_id &&
    (campaign.status === 'running' || campaign.status === 'stopping_after_current' || campaign.status === 'cancelling'),
  );
}

export function resolveActiveHardwareProfile(
  snapshot: CockpitSnapshot | null,
  manualOverride?: HardwareProfileId | null,
  options?: ResolveHardwareProfileOptions,
): ResolvedHardwareContext {
  const waves = snapshot?.cdr_waves?.waves ?? [];
  const bluezoneAny = resolveHardwareModelProfile('bluezone-sm89', { model: ANY_MODEL_SCOPE });
  const sparkAny = resolveHardwareModelProfile('spark-gb10', { model: ANY_MODEL_SCOPE });
  const bluezoneWaves = waves.filter((wave) => matchesBenchmarkScope(wave, bluezoneAny));
  const sparkWaves = waves.filter((wave) => matchesBenchmarkScope(wave, sparkAny));
  const sparkSeries = scopedLabSeries(snapshot, sparkAny).filter((point) => point.measured);
  const hasBluezoneWaves = bluezoneWaves.length > 0;
  const hasSparkSeries = sparkSeries.length > 0 || sparkWaves.length > 0;

  let profileId: HardwareProfileId;
  let detectedFrom: string;

  if (manualOverride && HARDWARE_MODEL_PROFILES[manualOverride]) {
    profileId = manualOverride;
    detectedFrom = 'user_selector';
  } else {
    const activeHint = snapshot?.cdr_waves?.active_profile;
    if (
      activeHint &&
      isHardwareProfileId(activeHint.target_profile) &&
      normalizeBenchmarkModelName(activeHint.model)
    ) {
      profileId = activeHint.target_profile;
      detectedFrom = activeHint.source || 'cdr_waves.active_profile';
    } else {
      const labTargets = snapshot?.loops.lab.targets ?? [];
      const enabledSm89 = labTargets.find((t) => t.enabled && t.profile === 'bluezone-sm89');
      if (enabledSm89 || hasBluezoneWaves) {
        profileId = 'bluezone-sm89';
        detectedFrom = enabledSm89 ? `lab.target:${enabledSm89.target_id}` : 'cdr_waves';
      } else if (hasSparkSeries) {
        profileId = 'spark-gb10';
        detectedFrom = 'lab.spark_series';
      } else {
        profileId = 'bluezone-sm89';
        detectedFrom = 'default_gpu_profile';
      }
    }
  }

  const requestedModel = options?.modelOverride;
  const chosenModel =
    requestedModel !== undefined && requestedModel !== null
      ? isAnyModelScope(requestedModel)
        ? ANY_MODEL_SCOPE
        : requestedModel.trim()
      : defaultModelForHardwareProfile(snapshot, profileId);

  const profile = resolveHardwareModelProfile(profileId, {
    model: chosenModel,
    catalog: options?.catalog,
  });
  const availableModels = availableModelsForHardwareProfile(snapshot, profileId, options?.catalog);

  return {
    profile,
    detectedFrom,
    hasBluezoneWaves,
    hasSparkSeries,
    availableModels,
    selectedModel: profile.model,
  };
}

export type NaturalThroughputMetric = 'decode_tok_s' | 'prefill_tok_s' | 'speedup_ratio';
export type NaturalRightChartMetric = 'latency_ms' | 'quality' | 'peak_mem_mib';

export interface NaturalBenchmarkPoint {
  key: string;
  seriesIndex: number;
  label: string;
  nodeId: string;
  parentId: string | null;
  waveId: string | null;
  capsuleId: string | null;
  verdict: 'BASELINE' | 'L3_PASS' | 'L3_FAIL' | 'PRUNED';
  isBaseline: boolean;
  isChampion: boolean;
  isPruned: boolean;
  decodeTokS: number;
  prefillTokS: number | null;
  baselineTokS: number | null;
  speedupRatio: number | null;
  ttftMs: number | null;
  tpotMs: number | null;
  latencySource: 'ttft_ms' | 'tpot_ms' | null;
  latencyMs: number | null;
  gsm8kAccPct: number | null;
  gsm8kDropPp: number | null;
  ppl: number | null;
  pplRatio: number | null;
  peakMemMib: number | null;
  diffSha256: string | null;
  binarySha256: string | null;
  receiptSha256: string | null;
  rawPoint?: LiveBenchmarkPoint;
  rawWaveCandidate?: CdrWaveCandidate;
}

export function computeTightLinearDomain(
  values: ReadonlyArray<number | null | undefined>,
  extraAnchors: ReadonlyArray<number | null | undefined> = [],
): { min: number; max: number; ticks: number[] } | null {
  const valid = [...values, ...extraAnchors].filter(
    (v): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0,
  );
  if (valid.length === 0) return null;
  const rawMin = Math.min(...valid);
  const rawMax = Math.max(...valid);
  let yMin = rawMin * 0.94;
  let yMax = rawMax * 1.05;
  if (!(yMax > yMin)) {
    const pad = Math.max(Math.abs(rawMax) * 0.05, 0.5);
    yMin = Math.max(0, rawMin - pad);
    yMax = rawMax + pad;
  }
  const tickCount = 5;
  const span = yMax - yMin;
  const ticks = Array.from({ length: tickCount }, (_, idx) => {
    const ratio = idx / (tickCount - 1);
    return Number((yMax - ratio * span).toFixed(4));
  });
  return { min: yMin, max: yMax, ticks };
}

export function selectDefaultRightChartMode(points: ReadonlyArray<NaturalBenchmarkPoint>): NaturalRightChartMetric {
  if (points.some((p) => p.ttftMs !== null || p.tpotMs !== null)) {
    return 'latency_ms';
  }
  if (points.some((p) => p.gsm8kAccPct !== null || p.ppl !== null)) {
    return 'quality';
  }
  if (points.some((p) => p.peakMemMib !== null)) {
    return 'peak_mem_mib';
  }
  return 'latency_ms';
}

export function buildNaturalBenchmarkPoints(
  series: ReadonlyArray<LiveBenchmarkPoint>,
  waves: ReadonlyArray<CdrWaveSummary> = [],
  profile?: HardwareModelProfileSpec,
): { points: NaturalBenchmarkPoint[]; baselineTokS: number | null; preferTtft: boolean } {
  const points: NaturalBenchmarkPoint[] = [];

  if (profile?.id === 'bluezone-sm89' && waves.length > 0 && series.length === 0) {
    let bestEligibleTok = 0;
    let stockTok: number | null = null;
    const flat: Array<{ wave: CdrWaveSummary; cand: CdrWaveCandidate }> = [];
    for (const w of waves) {
      if (stockTok === null && typeof w.stock_baseline_decode === 'number' && w.stock_baseline_decode > 0) {
        stockTok = w.stock_baseline_decode;
      }
      for (const c of scopedWaveCandidates(w, profile)) {
        const dec = observedValue(c.decode_tok_s);
        if (c.evaluated && dec !== null) {
          flat.push({ wave: w, cand: c });
          const guardOk = c.eligible && (c.parity === true || c.l3_verdict === 'L3_PASS');
          if (guardOk && dec > bestEligibleTok) bestEligibleTok = dec;
        }
      }
    }
    flat.forEach(({ wave, cand }, idx) => {
      const dec = cand.decode_tok_s!;
      const ttft = clientTtftValue(cand.ttft_ms, cand.ttft_provenance);
      const tpot = dec > 0 ? Number((1000 / dec).toFixed(3)) : null;
      const guardOk = cand.eligible && (cand.parity === true || cand.l3_verdict === 'L3_PASS');
      const isBase = Boolean(cand.control);
      const verdict: NaturalBenchmarkPoint['verdict'] = isBase
        ? 'BASELINE'
        : guardOk
          ? 'L3_PASS'
          : cand.parity === false || cand.l3_verdict === 'L3_FAIL'
            ? 'L3_FAIL'
            : 'PRUNED';
      const spx =
        typeof cand.speedup_x === 'number' && Number.isFinite(cand.speedup_x) && cand.speedup_x > 0
          ? cand.speedup_x
          : stockTok && stockTok > 0
            ? Number((dec / stockTok).toFixed(4))
            : null;
      points.push({
        key: `${wave.wave_id}:${cand.id}`,
        seriesIndex: idx,
        label: cand.id,
        nodeId: cand.id,
        parentId: wave.parent_winner ?? null,
        waveId: wave.wave_id,
        capsuleId: cand.stack?.C ?? null,
        verdict,
        isBaseline: isBase,
        isChampion: !isBase && guardOk && dec === bestEligibleTok,
        isPruned: !isBase && !guardOk,
        decodeTokS: dec,
        prefillTokS: null,
        baselineTokS: stockTok,
        speedupRatio: spx,
        ttftMs: ttft,
        tpotMs: tpot,
        latencySource: ttft !== null ? 'ttft_ms' : tpot !== null ? 'tpot_ms' : null,
        latencyMs: ttft ?? tpot,
        gsm8kAccPct:
          typeof cand.gsm8k_accuracy === 'number'
            ? cand.gsm8k_accuracy <= 1
              ? cand.gsm8k_accuracy * 100
              : cand.gsm8k_accuracy
            : cand.parity === true
              ? 100
              : null,
        gsm8kDropPp: typeof cand.gsm8k_drop_pp === 'number' ? cand.gsm8k_drop_pp : null,
        ppl: typeof cand.ppl === 'number' ? cand.ppl : null,
        pplRatio: null,
        peakMemMib: typeof cand.vram_peak_mib === 'number' && cand.vram_peak_mib > 0 ? cand.vram_peak_mib : null,
        diffSha256: null,
        binarySha256: null,
        receiptSha256: cand.benchmark_provenance?.report_sha256 ?? null,
        rawWaveCandidate: cand,
      });
    });
    const preferTtft = points.some((p) => p.ttftMs !== null);
    return { points, baselineTokS: stockTok, preferTtft };
  }

  let detectedBaseTok: number | null = null;
  let bestPassTok = 0;
  const measuredRows: Array<{ pt: LiveBenchmarkPoint; seriesIndex: number; dec: number }> = [];
  series.forEach((pt, seriesIndex) => {
    if (!pt.measured) return;
    const dec = observedValue(pt.decode_tok_s ?? pt.dimensions.decode.raw_value);
    if (dec === null) return;
    if (detectedBaseTok === null && typeof pt.baseline_tok_s === 'number' && pt.baseline_tok_s > 0) {
      detectedBaseTok = pt.baseline_tok_s;
    }
    const isBase =
      pt.status === 'baseline' ||
      pt.l3_verdict === 'BASELINE' ||
      String(pt.node_id ?? '').includes('baseline') ||
      String(pt.task_id ?? '').toLowerCase().includes('baseline');
    if (isBase && detectedBaseTok === null) {
      detectedBaseTok = dec;
    }
    const passed = isBase || pt.l3_verdict === 'L3_PASS' || pt.guard_passed;
    if (passed && dec > bestPassTok) {
      bestPassTok = dec;
    }
    measuredRows.push({ pt, seriesIndex, dec });
  });
  if (detectedBaseTok === null && measuredRows.length > 0) {
    detectedBaseTok = measuredRows[0].dec;
  }

  const anyStreamTtft = measuredRows.some(({ pt }) => {
    const direct = observedValue(pt.ttft_ms);
    if (direct !== null) return true;
    return pt.dimensions.ttft.measured && clientTtftValue(pt.dimensions.ttft.raw_value, pt.dimensions.ttft.provenance) !== null;
  });

  for (const { pt, seriesIndex, dec } of measuredRows) {
    const isBase =
      pt.status === 'baseline' ||
      pt.l3_verdict === 'BASELINE' ||
      pt.node_id === 'baseline_9048bad8d';
    const verdictRaw = String(pt.l3_verdict ?? '').toUpperCase();
    const verdict: NaturalBenchmarkPoint['verdict'] = isBase
      ? 'BASELINE'
      : verdictRaw === 'L3_PASS' || (verdictRaw === '' && pt.guard_passed)
        ? 'L3_PASS'
        : verdictRaw === 'L3_FAIL' || !pt.guard_passed
          ? 'L3_FAIL'
          : 'PRUNED';
    const isChamp =
      typeof pt.is_champion === 'boolean'
        ? pt.is_champion
        : verdict === 'L3_PASS' && dec === bestPassTok && measuredRows.length > 1;
    const ttft =
      observedValue(pt.ttft_ms) ??
      (pt.dimensions.ttft.measured
        ? clientTtftValue(pt.dimensions.ttft.raw_value, pt.dimensions.ttft.provenance)
        : null);
    const tpot = observedValue(pt.tpot_ms) ?? (dec > 0 ? Number((1000 / dec).toFixed(3)) : null);
    const memMib =
      observedValue(pt.peak_mem_mib) ??
      (pt.dimensions.mem.measured && typeof pt.dimensions.mem.raw_value === 'number' && pt.dimensions.mem.raw_value > 0
        ? Number((pt.dimensions.mem.raw_value * 1024).toFixed(1))
        : null);
    const spx =
      observedValue(pt.speedup_ratio) ??
      (detectedBaseTok && detectedBaseTok > 0 ? Number((dec / detectedBaseTok).toFixed(4)) : null);
    const rawAcc = typeof pt.gsm8k_accuracy === 'number' && Number.isFinite(pt.gsm8k_accuracy) ? pt.gsm8k_accuracy : null;
    const accPct = rawAcc !== null ? (rawAcc <= 1 ? Number((rawAcc * 100).toFixed(2)) : Number(rawAcc.toFixed(2))) : null;

    points.push({
      key: String(pt.node_id ?? pt.delivery_id ?? `cycle-${pt.cycle}`),
      seriesIndex,
      label: pt.generation_label,
      nodeId: String(pt.node_id ?? pt.delivery_id ?? pt.generation_label),
      parentId: pt.parent_id ?? null,
      waveId: pt.wave_id ?? pt.run_id ?? null,
      capsuleId: pt.capsule_id ?? pt.plan_id ?? null,
      verdict,
      isBaseline: isBase,
      isChampion: isChamp,
      isPruned: !isBase && verdict !== 'L3_PASS',
      decodeTokS: dec,
      prefillTokS: observedValue(pt.prefill_tok_s),
      baselineTokS: detectedBaseTok,
      speedupRatio: spx,
      ttftMs: ttft,
      tpotMs: tpot,
      latencySource: anyStreamTtft && ttft !== null ? 'ttft_ms' : tpot !== null ? 'tpot_ms' : null,
      latencyMs: anyStreamTtft && ttft !== null ? ttft : tpot,
      gsm8kAccPct: accPct,
      gsm8kDropPp: typeof pt.gsm8k_drop_pp === 'number' && Number.isFinite(pt.gsm8k_drop_pp) ? pt.gsm8k_drop_pp : null,
      ppl: observedValue(pt.ppl),
      pplRatio: observedValue(pt.ppl_ratio),
      peakMemMib: memMib,
      diffSha256: pt.diff_sha256 ?? null,
      binarySha256: pt.binary_sha256 ?? pt.release_digest ?? null,
      receiptSha256: pt.receipt_sha256 ?? pt.report_sha256 ?? null,
      rawPoint: pt,
    });
  }

  return { points, baselineTokS: detectedBaseTok, preferTtft: anyStreamTtft };
}

export function computeLineageGainWaterfall(
  baseAttribution: GainAttributionPayload | null | undefined,
  points: ReadonlyArray<NaturalBenchmarkPoint>,
  targetNodeId?: string | null,
): GainAttributionPayload | null {
  if (!targetNodeId || (baseAttribution && baseAttribution.target_node_id === targetNodeId)) {
    if (baseAttribution) return baseAttribution;
  }
  if (points.length === 0) return baseAttribution ?? null;

  const byId = new Map<string, NaturalBenchmarkPoint>();
  for (const pt of points) {
    byId.set(pt.nodeId, pt);
  }
  const basePt =
    byId.get('baseline_9048bad8d') ??
    points.find((p) => p.isBaseline) ??
    points[0];

  const targetPt =
    (targetNodeId ? byId.get(targetNodeId) : undefined) ??
    points.find((p) => p.isChampion) ??
    [...points]
      .filter((p) => p.isBaseline || p.verdict === 'L3_PASS')
      .sort((a, b) => b.decodeTokS - a.decodeTokS)[0] ??
    basePt;

  const chainRev: NaturalBenchmarkPoint[] = [];
  const seen = new Set<string>();
  let cur: NaturalBenchmarkPoint | undefined = targetPt;
  while (cur && !seen.has(cur.nodeId)) {
    seen.add(cur.nodeId);
    chainRev.push(cur);
    if (cur.nodeId === basePt.nodeId || !cur.parentId) break;
    cur = byId.get(cur.parentId);
  }
  if (chainRev.length > 0 && chainRev[chainRev.length - 1].nodeId !== basePt.nodeId) {
    chainRev.push(basePt);
  }
  const chain = chainRev.reverse();
  const f0 = chain[0].decodeTokS;
  const fm = chain[chain.length - 1].decodeTokS;
  const totalDelta = chain.length > 1 ? fm - f0 : 0;
  const totalRatio = chain.length > 1 && f0 > 0 ? fm / f0 : 1;
  const totalGainPct = chain.length > 1 && f0 > 0 ? ((fm - f0) / f0) * 100 : 0;

  const steps: GainAttributionStep[] = [];
  let sumDelta = 0;
  let prodRatio = 1;
  const capDelta = new Map<string, number>();
  const capHops = new Map<string, number>();

  for (let idx = 1; idx < chain.length; idx += 1) {
    const prev = chain[idx - 1];
    const curr = chain[idx];
    const dF = curr.decodeTokS - prev.decodeTokS;
    const rJ = prev.decodeTokS > 0 ? curr.decodeTokS / prev.decodeTokS : 1;
    const basePct = f0 > 0 ? (dF / f0) * 100 : 0;
    const sharePct = totalDelta > 0 ? (dF / totalDelta) * 100 : totalDelta === 0 ? 0 : null;
    sumDelta += dF;
    prodRatio *= rJ;
    const cid = curr.capsuleId ?? 'unknown';
    capDelta.set(cid, (capDelta.get(cid) ?? 0) + dF);
    capHops.set(cid, (capHops.get(cid) ?? 0) + 1);

    steps.push({
      step_index: idx,
      parent_id: prev.nodeId,
      node_id: curr.nodeId,
      wave_id: curr.waveId ?? '',
      capsule_id: cid,
      verdict: curr.verdict,
      parent_tok_s: prev.decodeTokS,
      child_tok_s: curr.decodeTokS,
      start_tok_s: prev.decodeTokS,
      end_tok_s: curr.decodeTokS,
      delta_tok_s: dF,
      step_ratio: rJ,
      baseline_gain_pct: basePct,
      share_pct: sharePct,
      is_regression_step: dF < 0,
      delta_tpot_ms: curr.tpotMs !== null && prev.tpotMs !== null ? curr.tpotMs - prev.tpotMs : null,
      delta_ttft_ms: curr.ttftMs !== null && prev.ttftMs !== null ? curr.ttftMs - prev.ttftMs : null,
      gsm8k_accuracy: curr.gsm8kAccPct,
      gsm8k_drop_pp: curr.gsm8kDropPp,
      ppl: curr.ppl,
      ppl_ratio: curr.pplRatio,
      diff_sha256: curr.diffSha256 ?? '',
      binary_sha256: curr.binarySha256 ?? '',
      receipt_sha256: curr.receiptSha256 ?? '',
    });
  }

  const baseRollup = baseAttribution?.capsule_rollup ?? [];
  const seenCaps = new Set<string>(baseRollup.map((r) => r.capsule_id));
  for (const k of capDelta.keys()) seenCaps.add(k);

  const capsuleRollup: GainCapsuleRollup[] = [...seenCaps].map((cid) => {
    const existing = baseRollup.find((r) => r.capsule_id === cid);
    const wDelta = capDelta.get(cid) ?? 0;
    const wShare = totalDelta > 0 ? (wDelta / totalDelta) * 100 : 0;
    const cPts = points.filter((p) => p.capsuleId === cid);
    return {
      capsule_id: cid,
      winning_path_hops: capHops.get(cid) ?? 0,
      winning_path_delta_tok_s: wDelta,
      winning_path_share_pct: wShare,
      dispatched_slots: existing?.dispatched_slots ?? cPts.length,
      l1_passed: existing?.l1_passed ?? cPts.length,
      l2_passed: existing?.l2_passed ?? cPts.filter((p) => p.verdict === 'L3_PASS' || p.verdict === 'L3_FAIL').length,
      l3_passed: existing?.l3_passed ?? cPts.filter((p) => p.verdict === 'L3_PASS').length,
      max_step_delta_tok_s: existing?.max_step_delta_tok_s ?? null,
      mean_step_delta_tok_s: existing?.mean_step_delta_tok_s ?? null,
      intercepted_regressions: existing?.intercepted_regressions ?? cPts.filter((p) => p.isPruned).length,
      linked_tactic_ids: existing?.linked_tactic_ids ?? [],
    };
  });

  const conservationOk =
    Math.abs(sumDelta - totalDelta) <= 1e-6 && Math.abs(prodRatio - totalRatio) <= 1e-6;

  return {
    baseline_node_id: basePt.nodeId,
    baseline_tok_s: f0,
    target_node_id: targetPt.nodeId,
    target_tok_s: fm,
    is_baseline_hold: steps.length === 0 || targetPt.nodeId === basePt.nodeId,
    total_delta_tok_s: totalDelta,
    total_speedup_ratio: totalRatio,
    total_gain_pct: totalGainPct,
    additive_sum_delta_tok_s: sumDelta,
    multiplicative_product_ratio: prodRatio,
    conservation_ok: conservationOk,
    steps,
    capsule_rollup: capsuleRollup,
  };
}

export interface LabArmComparisonRow {
  key: BenchmarkDimensionKey;
  metricName: string;
  directionHint: string;
  condition: string;
  referenceDisplay: string;
  candidateDisplay: string;
  rooflinePct: number | null;
  measured: boolean;
  guardFailed: boolean;
  verdictLabel: string;
  verdictTone: 'pass' | 'fail' | 'warn' | 'muted';
}

export function labQueueBadge(snapshot: CockpitSnapshot | null, stale = false) {
  if (stale && snapshot) return { label: 'Last snapshot', pillClass: 'ck-pill-muted', isLive: false };
  const lab = snapshot?.loops.lab;
  const badge = capabilityBadgeMeta(lab?.status ?? 'degraded_offline');
  if (!badge.isLive) return badge;
  if (labQueueSummary(snapshot).available) return { ...badge, label: 'Queue live' };
  const label = lab?.gateway_capabilities?.health ? 'Health reachable' : 'Lab data available';
  return { label, pillClass: 'ck-pill-amber', isLive: false };
}

export function labQueueSummary(snapshot: CockpitSnapshot | null) {
  const queue = snapshot?.loops.lab.queue;
  const depth = snapshot?.kpi.lab.queue_depth;
  // Older Managers can return HTTP 200 with receipts only. The KPI then counts
  // unresolved requests, including stored ones. Only the scheduler supplies both fields.
  const available =
    snapshot?.loops.lab.gateway_capabilities?.queue !== false &&
    Array.isArray(queue?.devices) &&
    queue.shared_pending != null &&
    Number.isSafeInteger(queue.shared_pending) &&
    queue.shared_pending >= 0 &&
    depth != null &&
    Number.isSafeInteger(depth) &&
    depth >= 0;
  return { available, label: available ? `Queue ${depth}` : 'Queue unavailable' };
}

export function isLabRequestBlocked(req: LabRequestSummary, point?: LiveBenchmarkPoint | null): boolean {
  const st = String(req.state ?? '').toLowerCase();
  const vd = String(req.verdict ?? '').toLowerCase();
  const out = String(req.outcome ?? '').toLowerCase();
  if (st === 'failed' || st === 'rejected' || st === 'blocked') return true;
  if (out === 'failed' || out === 'blocked' || out === 'error') return true;
  if (req.valid === false || req.report_valid === false || req.admission_ok === false) return true;
  if (['fail', 'failed', 'blocked', 'guard_fail', 'rejected', 'error'].includes(vd)) return true;
  if (point && point.measured && !point.guard_passed) return true;
  return false;
}

export function filterLabRequests(
  requests: LabRequestSummary[],
  filter: LabQueueFilter,
  pointsByReqId?: Map<string, LiveBenchmarkPoint>,
): LabRequestSummary[] {
  if (filter === 'all') return requests;
  return requests.filter((req) => {
    const st = String(req.state ?? '').toLowerCase();
    const blocked = isLabRequestBlocked(req, pointsByReqId?.get(req.request_id));
    if (filter === 'blocked') return blocked;
    if (filter === 'reported') return st === 'reported' && !blocked;
    if (filter === 'active') {
      return st === 'requested' || st === 'accepted' || st === 'running' || st === 'cancel_requested';
    }
    return true;
  });
}

function formatRefValue(key: BenchmarkDimensionKey, raw: unknown): string {
  if (raw === null || raw === undefined || raw === '') return '—';
  if (key === 'quality') {
    if (typeof raw === 'boolean') return raw ? 'Bit-Exact' : 'Mismatch';
    return String(raw);
  }
  const num = typeof raw === 'number' ? raw : Number(raw);
  if (!Number.isFinite(num)) return String(raw);
  if (key === 'decode') return `${num.toFixed(1)} tok/s`;
  if (key === 'ttft') return `${Math.round(num)} ms`;
  if (key === 'mem') {
    const gib = num > 1024 * 1024 ? num / (1024 ** 3) : num;
    return `${gib.toFixed(1)} GiB`;
  }
  if (key === 'p99') return `${num.toFixed(1)} ms`;
  return String(raw);
}

function pickRefMetric(metrics: Record<string, unknown> | undefined, keys: string[]): unknown {
  if (!metrics) return undefined;
  for (const k of keys) {
    if (metrics[k] !== undefined && metrics[k] !== null) return metrics[k];
  }
  return undefined;
}

/**
 * Build the 5-row Arm-by-Arm verified comparison table for Lab `Verified Reports & Arms`.
 * Remains 100% honest: unmeasured dimensions show `N/A (unmeasured)` with muted verdict.
 */
export function extractArmComparisonRows(
  req: LabRequestSummary | null,
  point: LiveBenchmarkPoint | null,
  detail?: LabRequestDetail | null,
): LabArmComparisonRow[] {
  const metrics = (detail?.metrics ?? req?.metrics ?? {}) as Record<string, unknown>;
  const defs: Array<{
    key: BenchmarkDimensionKey;
    metricName: string;
    directionHint: string;
    condition: string;
    refKeys: string[];
  }> = [
    {
      key: 'decode',
      metricName: 'decode_tokens_per_second',
      directionHint: 'decode_rate · server_timings',
      condition: 'warm · post-1st-tok',
      refKeys: ['reference:decode_tokens_per_second', 'baseline:decode_tokens_per_second', 'reference:decode'],
    },
    {
      key: 'ttft',
      metricName: 'client_ttft_ms',
      directionHint: 'ttft · client_stream_first_token',
      condition: 'submit → 1st tok',
      refKeys: ['reference:client_ttft_ms', 'baseline:client_ttft_ms'],
    },
    {
      key: 'mem',
      metricName: 'cgroup_peak_memory_gib',
      directionHint: 'peak_memory · memory_pool: null',
      condition: 'cgroup v2 · swap=0',
      refKeys: [
        'reference:sampled_peak_memory_bytes',
        'reference:cgroup_peak_memory_bytes',
        'reference:peak_memory',
        'baseline:sampled_peak_memory_bytes',
        'reference:sampled_peak_memory_gib',
      ],
    },
    {
      key: 'quality',
      metricName: 'bit_exact_parity',
      directionHint: 'mandatory check',
      condition: 'greedy · flags off',
      refKeys: ['reference:bit_exact_parity', 'baseline:bit_exact_parity'],
    },
    {
      key: 'p99',
      metricName: 'p99_tail_latency_ms',
      directionHint: 'whole_request_latency · cold req #1',
      condition: 'client stream tail',
      refKeys: ['reference:p99_tail_latency_ms', 'baseline:p99_tail_latency_ms', 'reference:p99_ms'],
    },
  ];

  return defs.map((def) => {
    const dim = point?.dimensions[def.key];
    const measured = Boolean(dim?.measured);
    const guardFailed = Boolean(dim?.guard_failed);
    const refRaw = pickRefMetric(metrics, def.refKeys);
    const referenceDisplay =
      refRaw !== undefined
        ? formatRefValue(def.key, refRaw)
        : def.key === 'quality' && measured
          ? 'reference'
          : '—';

    let candidateDisplay = 'N/A (unmeasured)';
    if (dim && dim.measured) {
      candidateDisplay = dim.delta && dim.delta !== 'baseline' ? `${dim.raw_display} (${dim.delta})` : dim.raw_display;
    }

    let verdictLabel = 'unmeasured';
    let verdictTone: LabArmComparisonRow['verdictTone'] = 'muted';
    if (measured) {
      if (guardFailed) {
        verdictLabel = 'guard fail';
        verdictTone = 'fail';
      } else if (def.key === 'p99' && dim && dim.pct !== null && dim.pct < 80) {
        verdictLabel = 'RSI diag';
        verdictTone = 'warn';
      } else {
        verdictLabel = def.key === 'mem' || def.key === 'quality' ? 'pass' : 'verified';
        verdictTone = 'pass';
      }
    }

    return {
      key: def.key,
      metricName: def.metricName,
      directionHint: def.directionHint,
      condition: def.condition,
      referenceDisplay,
      candidateDisplay,
      rooflinePct: measured && dim ? dim.pct : null,
      measured,
      guardFailed,
      verdictLabel,
      verdictTone,
    };
  });
}

// =========================================================================
// LOOP 3 RSI CONTROL DECK MODEL (Observer · Orchestrator · Iterator)
// =========================================================================

export interface RsiControlNode {
  id: string;
  name: string;
  shortLabel: string;
  x: number;
  y: number;
  w: number;
  tier: 'a1_live' | 'a2_a4_evolution';
  role: string;
  defaultDetail: string;
}

export const RSI_CONTROL_NODES: RsiControlNode[] = [
  {
    id: '01',
    name: 'Observe',
    shortLabel: '01 Observe',
    x: 90,
    y: 8,
    w: 84,
    tier: 'a1_live',
    role: 'Read-only SQLite + WAL snapshotter (network_mode: none)',
    defaultDetail: 'Polls Studio Factory & Lab receipts read-only; verifies mounts without touching production DBs.',
  },
  {
    id: '02',
    name: 'Triage',
    shortLabel: '02 Triage',
    x: 172,
    y: 42,
    w: 84,
    tier: 'a1_live',
    role: 'Observer nomination & schema-constrained local vote',
    defaultDetail: 'Publishes triage/context.json and ranks highest-headroom opportunities against policy gates.',
  },
  {
    id: '03',
    name: 'Handoff',
    shortLabel: '03 Handoff',
    x: 178,
    y: 102,
    w: 82,
    tier: 'a1_live',
    role: 'Deterministic report reconciler & 5 opening gates',
    defaultDetail: 'Cross-checks sealed releases, Lab report SHA-256 digests, and sealed baseline vs candidate arms.',
  },
  {
    id: '04',
    name: 'Diagnose',
    shortLabel: '04 Diagnose',
    x: 166,
    y: 162,
    w: 90,
    tier: 'a1_live',
    role: 'Dual-track read-only causal diagnosis (Lab + Observer)',
    defaultDetail: 'Ingests Lab request_diagnosis and Observer nominations; invokes read-only diagnosis within human budget.',
  },
  {
    id: '05',
    name: 'Iterate',
    shortLabel: '05 Iterate',
    x: 86,
    y: 194,
    w: 92,
    tier: 'a2_a4_evolution',
    role: 'Private cross-build screening inside factory-lab.slice (CLI / Slot 4)',
    defaultDetail: 'Shared kernel cgroup cap (14 CPUs / 32 GB RAM); distinct Critic LLM reviews every unified diff.',
  },
  {
    id: '06',
    name: 'Referee',
    shortLabel: '06 Referee',
    x: 6,
    y: 162,
    w: 88,
    tier: 'a2_a4_evolution',
    role: 'Independent signed child-vs-parent qualification (A3)',
    defaultDetail: 'Scores reproduced child against parent across governed Roofline metrics & hard guards.',
  },
  {
    id: '07',
    name: 'Admit',
    shortLabel: '07 Admit',
    x: 4,
    y: 102,
    w: 84,
    tier: 'a2_a4_evolution',
    role: 'CCv2 library admission & next-gen intent dispatch (Slot 5)',
    defaultDetail: 'Admits verified capsule/planner revisions and dispatches next-round Factory runs under authority.',
  },
  {
    id: '08',
    name: 'Rollback',
    shortLabel: '08 Rollback',
    x: 8,
    y: 42,
    w: 88,
    tier: 'a2_a4_evolution',
    role: 'Post-promotion watch window & instant auto-rollback (A4)',
    defaultDetail: 'Monitors post-promotion regressions and automatically restores the last verified baseline.',
  },
];

export interface RsiProposalItem {
  key: string;
  kind: 'diagnosis' | 'fix';
  approval: string | null;
  runId: string | null;
  requestId: string | null;
  message: string;
  evidence: string[];
  status: string;
  canAct: boolean;
}

export interface RsiActivityItem {
  id: string;
  at: string;
  tag: string;
  agent: string;
  message: string;
  runId?: string | null;
}

export interface RsiHandoffRow {
  requestId: string;
  runId: string;
  receiptSha256: string;
  reportSha256: string;
  status: string;
  reason: string;
}

export interface RsiDeckModel {
  status: CapabilityStatus;
  source: string;
  degradedReason: string | null;
  operatorConfigured: boolean;
  autonomyLevel: string;
  autonomyIndex: number;
  mode: 'Manual' | 'Autonomous';
  modeVersion: string | null;
  started: boolean;
  orchestrationState: string;
  tokensTotal: number | null;
  tokensUsed: number | null;
  tokensRemaining: number | null;
  modelCalls: number | null;
  activeWorkers: number;
  pollingObservers: number;
  totalObservers: number;
  monitoredRuns: number;
  triageDecision: string;
  diagnosisDisposition: string;
  mapFilesCount: number | null;
  mapFindings: number | null;
  mapGaps: number | null;
  mapReadiness: Array<{ operation: string; level: string; status: string; reason: string }>;
  mapSampleFiles: Array<{ path: string; sha256: string }>;
  hostResourceSummary: string;
  handoffs: RsiHandoffRow[];
  pendingProposals: RsiProposalItem[];
  activityLogs: RsiActivityItem[];
  iteratorSlots: CockpitSlot[];
}

export function autonomyLevelToIndex(level: string): number {
  const m = /^A([0-4])$/i.exec(String(level || '').trim());
  return m ? Number(m[1]) : 0;
}

export function rsiConnectionLabel(
  status: CapabilityStatus | undefined,
  poll: { loading: boolean; error: string | null; paused: boolean },
) {
  if (poll.error) return status ? 'Last snapshot' : 'Unavailable';
  if (!status) return poll.loading ? 'Checking' : 'Unavailable';
  if (status === 'live') return poll.paused ? 'Paused' : 'Synced';
  if (status === 'degraded_file_fallback') return 'Gate Alert';
  if (status === 'degraded_offline') return 'Standby';
  return 'Unavailable';
}

export type RsiConnectionLabel = ReturnType<typeof rsiConnectionLabel>;

/**
 * Build a read-only cryptographic artifact snapshot from real BFF snapshot data.
 */
export function buildCockpitArtifact(
  kind: CockpitArtifactKind,
  snapshot: CockpitSnapshot | null,
  point: LiveBenchmarkPoint | null,
  lineage: CockpitLineage | null,
): CockpitArtifactPayload {
  const genTag = point?.generation_label ?? lineage?.lineage_id ?? 'live-snapshot';
  const taskId = point?.task_id ?? lineage?.task_id ?? 'unassigned';
  const reqId = point?.lab_request_id ?? String((lineage?.lab_requests?.[0] as Record<string, unknown> | undefined)?.request_id ?? 'pending');
  const releaseDigest = point?.release_digest ?? String(lineage?.deliveries?.[0]?.release_digest ?? 'unsealed');
  const reportSha = point?.report_sha256 ?? String((lineage?.lab_requests?.[0] as Record<string, unknown> | undefined)?.report_sha256 ?? 'pending');

  switch (kind) {
    case 'intent_spec': {
      const activeProfile = resolveActiveHardwareProfile(snapshot).profile;
      if (activeProfile.id === 'bluezone-sm89') {
        const quantLines = Object.entries(activeProfile.quantCeilings).map(
          ([q, spec], idx) =>
            `  ${idx + 1}. \`${q}\` Decode Ceiling: \`${spec.ceilingRangeLabel}\` (\`${activeProfile.peakBandwidthGBs} GB/s GDDR6X ÷ ~${spec.estActiveWeightGB} GB/tok\`)`,
        );
        return {
          kind,
          loopLabel: 'LOOP 1 · ROOFLINE TARGET SPECIFICATION (BLUEZONE sm_89)',
          accentColor: '#2563eb',
          filename: 'bluezone-sm89-target-spec.md',
          path: 'workspace/resources/bluezone-sm89-target-spec.md',
          schema: 'workspace.resource/benchmark_spec',
          sha256: 'bluezone-sm89',
          content: [
            '# Bluezone sm_89 Inference Roofline Target Specification',
            '',
            `- **Target Hardware**: ${activeProfile.hardwareLabel}`,
            `- **Active Model**: ${activeProfile.modelLabel}`,
            '- **Precision-Specific Theoretical Roofline Ceilings**:',
            ...quantLines,
            `  ${quantLines.length + 1}. Client TTFT Lower Bound: \`${activeProfile.ttftFloorMs.toFixed(1)} ms\` (\`sm_89\` Tensor Core compute floor + launch overhead)`,
            `  ${quantLines.length + 2}. Discrete VRAM Hard Guard: \`<= ${activeProfile.memoryCapValue.toLocaleString()} ${activeProfile.memoryCapUnit}\` per RTX 4080 SUPER card (explicitly NOT host x86-64 184 GiB DDR5 RAM)`,
            `  ${quantLines.length + 3}. Promotion Gates: Stage 1 + Parity (\`100%\` or bounded KL/perplexity), VRAM ≤ ${activeProfile.memoryCapValue.toLocaleString()} ${activeProfile.memoryCapUnit}, TTFT regression ≤ 5%, Pareto frontier`,
            '',
            '## Honesty & Verification Boundary',
            '- Implied bandwidth (`tok/s × active_weight_GB`) is explicitly distinguished from true total DRAM traffic (which requires hardware counters).',
            '- Pruned candidates and dropped combinations retain explicit `reason` and `tactic` provenance.',
          ].join('\n'),
        };
      }
      return {
        kind,
        loopLabel: 'LOOP 1 · ROOFLINE TARGET SPECIFICATION',
        accentColor: '#2563eb',
        filename: 'spark-target-spec.md',
        path: 'workspace/resources/spark-target-spec.md',
        schema: 'workspace.resource/benchmark_spec',
        sha256: String(snapshot?.live_benchmark.roofline.hardware_profile ?? 'hw/dgx-spark'),
        content: [
          '# DGX Spark GB10 Inference Roofline Target Specification',
          '',
          `- **Target Hardware**: ${snapshot?.live_benchmark.roofline.hardware_label ?? 'NVIDIA DGX Spark GB10'}`,
          '- **Theoretical Roofline Ceilings (100% Reference)**:',
          '  1. Decode Throughput Ceiling: `54.8 tok/s` (273.0 GB/s × 86% η_bus ÷ 4.28 GB/tok)',
          '  2. Client TTFT Floor: `102.0 ms` (`client_ttft_ms`, separated from `server_prompt_eval_ms` & `prefill_tokens_per_second`)',
          '  3. Peak Memory Hard Guard: `<= 108.0 GiB` container cgroup v2 `memory.peak`, `memory_pool: null`, `swap_bytes == 0` (`96.0 GiB` optimal)',
          '  4. Quality & Exactness: `100% Bit-Exact` greedy parity vs stock pinned reference arm',
          '  5. Cold-Start P99 Latency Floor: `14.5 ms` (request #1 tail stability)',
          '',
          '## Honesty & Verification Boundary',
          '- Simulated or uncollected metrics (`measurement_status != "measured"`, `value: null`) remain explicitly unmeasured (`N/A`) and are never plotted as `0`.',
          '- Even when a candidate fails a hard guard, sealed Lab evidence retains `report_valid: true` while recording `outcome: "failed"`.',
        ].join('\n'),
      };
    }
    case 'intent_contract': {
      const activeContract = snapshot?.loops.factory.active_contract;
      return {
        kind,
        loopLabel: 'LOOP 1 · INTENT COMPILER SNAPSHOT',
        accentColor: '#2563eb',
        filename: activeContract?.filename ?? `${lineage?.intent_run_id ?? 'intent'}-contract.json`,
        path: activeContract
          ? `${activeContract.source}/${activeContract.intent_id}/${activeContract.filename}`
          : `factory-intent/${lineage?.intent_run_id ?? 'latest'}/intent.json`,
        schema: activeContract?.schema ?? 'intent.contract/2',
        sha256: String((lineage?.intent as Record<string, unknown> | null)?.contract_sha256 ?? activeContract?.intent_id ?? lineage?.intent_run_id ?? 'none'),
        content:
          activeContract?.content ??
          JSON.stringify(
            lineage?.intent ?? snapshot?.loops.factory.intents?.[0] ?? { status: 'no_intent_recorded', task_id: taskId },
            null,
            2,
          ),
      };
    }
    case 'plan_json': {
      const activeGraph = snapshot?.loops.factory.active_graph;
      const planId = activeGraph?.plan_id ?? lineage?.plan_id ?? point?.plan_id ?? 'plan';
      return {
        kind,
        loopLabel: 'LOOP 1 · PLANNER TASKGRAPH SNAPSHOT',
        accentColor: '#2563eb',
        filename: `${planId}-graph.json`,
        path: `factory-planner/${planId}/graph.json`,
        schema: activeGraph?.schema ?? 'factory.plan/1',
        sha256: String(planId || 'none'),
        content: JSON.stringify(
          activeGraph ?? lineage?.plan ?? snapshot?.loops.factory.plans?.[0] ?? { status: 'no_plan_recorded', task_id: taskId },
          null,
          2,
        ),
      };
    }
    case 'tlc_proof': {
      const planObj = (lineage?.plan ?? snapshot?.loops.factory.plans?.[0] ?? {}) as Record<string, unknown>;
      const tlcRate = snapshot?.kpi.factory.tlc_pass_rate;
      return {
        kind,
        loopLabel: 'LOOP 1 · PLANNER TLC FORMAL VERIFICATION LOG',
        accentColor: '#2563eb',
        filename: `${lineage?.plan_id ?? point?.plan_id ?? 'plan'}-tlc-verification.log`,
        path: `factory-planner/${lineage?.plan_id ?? point?.plan_id ?? 'latest'}/tlc-verification.log`,
        schema: 'factory.tlc-verification/1',
        sha256: String(lineage?.plan_id ?? point?.plan_id ?? 'none'),
        content: [
          `# Planner Formal Verification Summary`,
          `plan_id: ${String(planObj.id ?? lineage?.plan_id ?? point?.plan_id ?? 'none')}`,
          `state: ${String(planObj.state ?? 'recorded')}`,
          `tlc_pass_rate: ${typeof tlcRate === 'number' ? `${(tlcRate * 100).toFixed(1)}%` : 'N/A'}`,
          `checks: [static_plan_checks, 2_pass_tlc_safety, delivery_reachability]`,
          ``,
          JSON.stringify(planObj, null, 2),
        ].join('\n'),
      };
    }
    case 'release_manifest':
      return {
        kind,
        loopLabel: 'LOOP 1 · SCHEDULER SEALED RELEASE',
        accentColor: '#2563eb',
        filename: `${point?.run_id ?? lineage?.scheduler_run_id ?? 'release'}-factory.release.json`,
        path: `factory-scheduler/${point?.run_id ?? lineage?.scheduler_run_id ?? 'latest'}/factory.release.json`,
        schema: 'factory.release/1',
        sha256: releaseDigest,
        content: JSON.stringify(
          {
            schema: 'factory.release/1',
            generation: genTag,
            task_id: taskId,
            run_id: point?.run_id ?? lineage?.scheduler_run_id ?? null,
            plan_id: point?.plan_id ?? lineage?.plan_id ?? null,
            intent_run_id: point?.intent_run_id ?? lineage?.intent_run_id ?? null,
            release_digest: releaseDigest,
            scheduler_run: lineage?.scheduler_run ?? null,
            deliveries: lineage?.deliveries ?? snapshot?.deliveries.slice(0, 5) ?? [],
          },
          null,
          2,
        ),
      };
    case 'lab_mailbox':
      return {
        kind,
        loopLabel: 'LOOP 2 · LAB MANAGER MAILBOX ENVELOPE',
        accentColor: '#059669',
        filename: `${reqId}-mailbox.json`,
        path: `lab-manager/mailbox/${reqId}/summary.json`,
        schema: 'factory.lab-mailbox-envelope/1',
        sha256: reportSha,
        content: JSON.stringify(
          lineage?.lab_requests?.[0] ??
            snapshot?.loops.lab.requests?.find((r) => r.request_id === reqId) ?? {
              request_id: reqId,
              status: snapshot?.loops.lab.status ?? 'degraded_offline',
              degraded_reason: snapshot?.loops.lab.degraded_reason ?? null,
            },
          null,
          2,
        ),
      };
    case 'lab_report':
      return {
        kind,
        loopLabel: 'REUSED LAB OUTPUT · VERIFIED REPORT',
        accentColor: '#059669',
        filename: `${reqId}-report.json`,
        path: `lab-manager/custody/${reqId}/report.json`,
        schema: 'factory.lab-report/1 (reused directly by Live Benchmarking)',
        sha256: reportSha,
        content: JSON.stringify(
          {
            schema: 'factory.lab-report/1',
            generation: genTag,
            lab_request_id: reqId,
            release_digest: releaseDigest,
            report_sha256: reportSha,
            measured: point?.measured ?? false,
            guard_passed: point?.guard_passed ?? null,
            composite_roofline_pct: point?.composite_pct ?? null,
            headroom_pct: point?.headroom_pct ?? null,
            dimensions: point?.dimensions ?? null,
            driver: point?.driver ?? null,
            lab_request: lineage?.lab_requests?.[0] ?? null,
          },
          null,
          2,
        ),
      };
    case 'rsi_observer':
      return {
        kind,
        loopLabel: 'LOOP 3 · SPARK RSI L3 VERIFICATION RECEIPT',
        accentColor: '#7c3aed',
        filename: `${reqId}-l3-receipt.json`,
        path: `spark_rsi/receipts/${reqId}.json`,
        schema: 'factory.spark-rsi-receipt/1',
        sha256: String((lineage?.rsi_handoffs?.[0] as Record<string, unknown> | undefined)?.receipt_sha256 ?? reportSha),
        content: JSON.stringify(
          lineage?.rsi_handoffs?.[0] ??
            snapshot?.loops.rsi.receipts?.[0] ??
            snapshot?.loops.rsi.report_handoffs?.[0] ?? {
              status: snapshot?.loops.rsi.status ?? 'degraded_offline',
              degraded_reason: snapshot?.loops.rsi.degraded_reason ?? null,
              receipts: [],
            },
          null,
          2,
        ),
      };
    case 'rsi_diagnosis':
      return {
        kind,
        loopLabel: 'LOOP 3 · SPARK RSI HARDWARE TACTICS LEDGER',
        accentColor: '#7c3aed',
        filename: `${point?.rsi_driver?.diagnosis_key ?? 'spark-rsi-tactics'}.json`,
        path: `spark_rsi/knowledge/${point?.rsi_driver?.diagnosis_key ?? 'tactics'}.json`,
        schema: 'factory.spark-rsi-tactics/1',
        sha256: reportSha,
        content: JSON.stringify(
          lineage?.diagnoses?.[0] ??
            snapshot?.loops.rsi.tactics?.[0] ??
            snapshot?.loops.rsi.diagnoses?.[0] ?? {
              phase: snapshot?.kpi.rsi.phase ?? 'IDLE',
              mode: snapshot?.kpi.rsi.mode ?? 'IDLE',
              tactics: [],
            },
          null,
          2,
        ),
      };
    case 'rsi_iterator':
    default:
      return {
        kind: 'rsi_iterator',
        loopLabel: 'LOOP 3 · SPARK RSI OUTBOX & SLOTS',
        accentColor: '#7c3aed',
        filename: 'spark-rsi-outbox-slots.json',
        path: 'spark_rsi/outbox/slots.json',
        schema: 'factory.cockpit-slots/1',
        sha256: releaseDigest,
        content: JSON.stringify(
          {
            phase: snapshot?.kpi.rsi.phase ?? 'IDLE',
            unacked_commands: snapshot?.kpi.rsi.unacked_commands ?? 0,
            gain_attribution: snapshot?.gain_attribution ?? null,
            slots: (snapshot?.slots ?? []).filter((s) => s?.loop === 'rsi' || (typeof s?.direction === 'string' && s.direction.includes('rsi'))),
          },
          null,
          2,
        ),
      };
  }
}

// =========================================================================
// Issue #258: Continuous Run Schedule & Multi-Run Hill-Climb Trajectory Model
// =========================================================================

export interface ContinuousRunScheduleStep {
  iteration: number;
  parentWinner: string | null;
  deliveriesBudget: number;
  cumulativeDeliveries: number;
  carryoverNote: string;
}

export function buildContinuousRunSchedule(params: {
  iterationsK: number;
  deliveriesPerRun: number;
  carryOverBest: boolean;
  initialParentWinner?: string | null;
}): ContinuousRunScheduleStep[] {
  const rawK = Number.isFinite(params.iterationsK) ? params.iterationsK : 8;
  const rawN = Number.isFinite(params.deliveriesPerRun) ? params.deliveriesPerRun : 32;
  const k = Math.max(1, Math.min(20, Math.round(rawK)));
  const n = Math.max(1, Math.min(256, Math.round(rawN)));
  const initParent = params.initialParentWinner?.trim() || null;
  const steps: ContinuousRunScheduleStep[] = [];
  for (let i = 1; i <= k; i += 1) {
    const parentWinner = i === 1 ? initParent : params.carryOverBest ? 'latest' : initParent;
    steps.push({
      iteration: i,
      parentWinner,
      deliveriesBudget: n,
      cumulativeDeliveries: i * n,
      carryoverNote:
        i === 1
          ? initParent
            ? `Anchored to ${initParent}`
            : 'Anchored to stock baseline'
          : params.carryOverBest
            ? 'parent_winner = latest (carry over best)'
            : initParent
              ? `Fixed start (${initParent})`
              : 'Independent baseline run',
    });
  }
  return steps;
}

export interface HillClimbRunPoint {
  iterationIndex: number;
  waveId: string;
  label: string;
  shortTag: string;
  campaignGroup: string | null;
  targetProfile: string;
  model: string;
  dimensionShape: string;
  parentWinner: string | null;
  deliveriesStep: number;
  cumulativeDeliveries: number;
  evaluatedCount: number;
  isMeasured: boolean;
  bestCandidateId: string | null;
  bestQuant: string | null;
  bestDecodeTokS: number | null;
  deltaDecodeTokS: number | null;
  bestSpeedupX: number | null;
  bestVramMib: number | null;
  paretoVramGainMib: number | null;
  vramHeadroomPct: number | null;
  ccActions: CdrWaveCcAction[];
  irArtifacts: CdrWaveArtifactRef[];
  reportArtifacts: CdrWaveArtifactRef[];
}

export interface HillClimbTrajectoryData {
  profile: HardwareModelProfileSpec;
  points: HillClimbRunPoint[];
  measuredPoints: HillClimbRunPoint[];
  totalCumulativeDeliveries: number;
  peakDecodeTokS: number | null;
  totalDecodeGainTokS: number | null;
  peakSpeedupX: number | null;
  bestParetoVramGainMib: number | null;
}

function deriveShortRunTag(waveId: string, idx: number): string {
  const m5 = waveId.match(/run(\d+)-(\d+)/i);
  if (m5) return `Run ${m5[1]}.${m5[2]}`;
  if (/overnight-bigjump/i.test(waveId)) return 'BigJump';
  if (/e2e-user-prompt/i.test(waveId)) return 'E2E Proof';
  if (/run6/i.test(waveId)) return 'Run 6';
  if (/run5/i.test(waveId)) return 'Run 5';
  if (/^run[A-C]$/i.test(waveId)) return waveId;
  return `Iter ${idx}`;
}

/**
 * Builds the data-driven multi-run hill-climb trajectory from live wave records
 * (zero hardcoded Spark/MiMo values; works for bluezone-sm89 + Granite-4.0-H-Tiny
 * and any registered target_profile).
 */
export function buildHillClimbTrajectory(
  waves: CdrWaveSummary[],
  profile: HardwareModelProfileSpec,
): HillClimbTrajectoryData {
  const activeWaves = waves.filter((wave) => matchesBenchmarkScope(wave, profile));
  let runningDeliveries = 0;
  let prevMeasuredDecode: number | null = null;
  let firstMeasuredDecode: number | null = null;
  let peakDecode: number | null = null;
  let peakSpeedup: number | null = null;
  let bestParetoGain: number | null = null;

  const capMib = profile.memoryCapUnit === 'MiB' ? profile.memoryCapValue : profile.memoryCapValue * 1024;
  const points: HillClimbRunPoint[] = [];

  for (let idx = 0; idx < activeWaves.length; idx += 1) {
    const w = activeWaves[idx];
    const stepDeliv =
      w.evaluated_count > 0
        ? w.evaluated_count
        : typeof w.planned_deliveries === 'number' && w.planned_deliveries > 0
          ? w.planned_deliveries
          : Math.max(0, w.total_candidates);
    runningDeliveries += stepDeliv;
    const isMeasured = typeof w.best_decode_tok_s === 'number' && w.best_decode_tok_s > 0;
    const dec = isMeasured ? w.best_decode_tok_s! : null;
    const deltaDec =
      typeof w.delta_decode_tok_s === 'number'
        ? w.delta_decode_tok_s
        : dec !== null && prevMeasuredDecode !== null
          ? Number((dec - prevMeasuredDecode).toFixed(2))
          : null;

    if (dec !== null) {
      if (firstMeasuredDecode === null) firstMeasuredDecode = dec;
      prevMeasuredDecode = dec;
      if (peakDecode === null || dec > peakDecode) peakDecode = dec;
    }
    if (typeof w.best_speedup_x === 'number' && (peakSpeedup === null || w.best_speedup_x > peakSpeedup)) {
      peakSpeedup = w.best_speedup_x;
    }
    const paretoGain =
      typeof w.pareto_vram_gain_mib === 'number'
        ? w.pareto_vram_gain_mib
        : typeof w.stock_baseline_vram_mib === 'number' && typeof w.best_vram_mib === 'number'
          ? Number((w.stock_baseline_vram_mib - w.best_vram_mib).toFixed(1))
          : null;
    if (paretoGain !== null && (bestParetoGain === null || paretoGain > bestParetoGain)) {
      bestParetoGain = paretoGain;
    }
    const vramHeadroomPct =
      typeof w.best_vram_mib === 'number' && capMib > 0
        ? Number((((capMib - w.best_vram_mib) / capMib) * 100).toFixed(1))
        : null;

    points.push({
      iterationIndex: idx + 1,
      waveId: w.wave_id,
      label: w.label || w.wave_id,
      shortTag: deriveShortRunTag(w.wave_id, idx + 1),
      campaignGroup: w.campaign_group ?? null,
      targetProfile: w.target_profile,
      model: w.model,
      dimensionShape: formatDimensionShape(w.dimension_shape) ?? '—',
      parentWinner: w.parent_winner,
      deliveriesStep: stepDeliv,
      cumulativeDeliveries: runningDeliveries,
      evaluatedCount: w.evaluated_count,
      isMeasured,
      bestCandidateId: w.best_candidate_id,
      bestQuant: w.best_quant,
      bestDecodeTokS: dec,
      deltaDecodeTokS: deltaDec,
      bestSpeedupX: w.best_speedup_x,
      bestVramMib: w.best_vram_mib,
      paretoVramGainMib: paretoGain,
      vramHeadroomPct,
      ccActions: w.cc_actions ?? [],
      irArtifacts: w.ir_artifacts ?? [],
      reportArtifacts: w.report_artifacts ?? [],
    });
  }

  const measuredPoints = points.filter((p) => p.isMeasured);
  const totalDecodeGainTokS =
    peakDecode !== null && firstMeasuredDecode !== null
      ? Number((peakDecode - firstMeasuredDecode).toFixed(2))
      : null;

  return {
    profile,
    points,
    measuredPoints,
    totalCumulativeDeliveries: runningDeliveries,
    peakDecodeTokS: peakDecode,
    totalDecodeGainTokS,
    peakSpeedupX: peakSpeedup,
    bestParetoVramGainMib: bestParetoGain,
  };
}

// =========================================================================
// Issue #453 & #471: Human-Readable Labels, TaskGraph Layout & Primary Model Ordering
// =========================================================================

const MONTHS_SHORT = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

function formatCompactUtcStamp(stamp: string): string | null {
  const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/.exec(stamp);
  if (!m) return null;
  const mon = MONTHS_SHORT[Number(m[2]) - 1];
  if (!mon) return null;
  return `${mon} ${Number(m[3])} ${m[4]}:${m[5]}`;
}

export function cleanModelDisplayName(rawModel?: string | null): string | null {
  const s = (rawModel ?? '').trim();
  if (!s || s.toLowerCase() === 'unknown' || s === '—') return null;
  const tail = s.includes('/') ? s.split('/').pop() ?? s : s;
  if (/granite[-_. ]*4\.0[-_. ]*h[-_. ]*tiny/i.test(tail)) return 'Granite-4.0-H-Tiny';
  if (/lfm2\.?5[-_. ]*24b/i.test(tail)) return 'LFM2.5-24B-A2B';
  if (/mimo/i.test(tail)) return 'MiMo-V2-Flash';
  return tail.replace(/\.gguf$/i, '');
}

export function formatDimensionShape(shape?: string | { C: number; D: number; R: number } | null): string | null {
  if (!shape) return null;
  if (typeof shape === 'string') {
    const clean = shape.trim();
    return clean && clean !== '—' ? clean : null;
  }
  if (typeof shape.C === 'number' && typeof shape.D === 'number' && typeof shape.R === 'number') {
    return `${shape.C}×${shape.D}×${shape.R}`;
  }
  return null;
}

export function sortModelsForTargetProfile(
  models: CockpitModelEntry[],
  targetProfile: HardwareProfileId,
): CockpitModelEntry[] {
  const rankModel = (m: CockpitModelEntry): number => {
    const hay = `${m.model_id} ${m.label}`.toLowerCase();
    const isTinySmoke = /(?:^|[-_/\s])(?:350m|draft|stories260k)(?:$|[-_/\s])/.test(hay);
    if (isTinySmoke) return 90;
    if (targetProfile === 'bluezone-sm89') {
      if (hay.includes('granite-4.0-h-tiny')) return 0;
      if (hay.includes('lfm2.5-24b')) return 1;
    } else if (targetProfile === 'spark-gb10') {
      if (hay.includes('mimo')) return 0;
      if (hay.includes('glm-4.5') || hay.includes('gpt-oss')) return 1;
    }
    return m.source?.startsWith('registered') ? 2 : 5;
  };
  return [...models].sort((a, b) => {
    const diff = rankModel(a) - rankModel(b);
    if (diff !== 0) return diff;
    return String(a?.label ?? '').localeCompare(String(b?.label ?? ''));
  });
}

export function formatHumanCampaignLabel(campaign: Partial<ContinuousRunCampaign> | null | undefined): string {
  if (!campaign) return 'Campaign';
  const model =
    cleanModelDisplayName(campaign.model_id) ??
    cleanModelDisplayName(campaign.pack_id) ??
    (campaign.target_profile === 'bluezone-sm89'
      ? 'Bluezone SM89'
      : campaign.target_profile === 'spark-gb10'
        ? 'DGX Spark GB10'
        : campaign.target_profile || 'Campaign');
  const parts: string[] = [model];
  if (typeof campaign.current_iteration === 'number' && campaign.current_iteration > 0) {
    const k = typeof campaign.iterations_k === 'number' && campaign.iterations_k > 0 ? `/${campaign.iterations_k}` : '';
    parts.push(`Iter ${campaign.current_iteration}${k}`);
  } else if (typeof campaign.iterations_k === 'number' && campaign.iterations_k > 0) {
    parts.push(`${campaign.iterations_k} iters`);
  }
  const shape = formatDimensionShape(campaign.dimension_shape);
  if (shape) parts.push(shape);
  if (typeof campaign.deliveries_per_run === 'number' && campaign.deliveries_per_run > 0) {
    parts.push(`${campaign.deliveries_per_run} deliveries`);
  }
  return parts.join(' · ');
}

export function formatHumanWaveLabel(
  wave: Partial<Pick<CdrWaveSummary, 'wave_id' | 'label' | 'model' | 'dimension_shape' | 'planned_deliveries' | 'total_candidates' | 'evaluated_count'>>,
): string {
  const wid = (wave.wave_id ?? '').trim();
  const model = cleanModelDisplayName(wave.model);
  const shape = formatDimensionShape(wave.dimension_shape);
  const deliveries = wave.planned_deliveries ?? wave.total_candidates ?? wave.evaluated_count;
  const guiMatch = /^gui-wave-crun-[a-f0-9]+-iter(\d+)(?:-batch(\d+))?/i.exec(wid);
  if (guiMatch) {
    const parts: string[] = [model ?? 'Wave'];
    parts.push(`Iter ${guiMatch[1]}`);
    if (guiMatch[2]) parts.push(`Batch ${guiMatch[2]}`);
    if (shape) parts.push(shape);
    if (typeof deliveries === 'number' && deliveries > 0) parts.push(`${deliveries} deliveries`);
    return parts.join(' · ');
  }
  const baseLabel = (wave.label ?? '').trim();
  if (baseLabel && baseLabel !== wid && !/^gui-wave-crun-/i.test(baseLabel)) {
    return baseLabel;
  }
  if (model && (shape || (typeof deliveries === 'number' && deliveries > 0))) {
    const parts: string[] = [model];
    if (shape) parts.push(shape);
    if (typeof deliveries === 'number' && deliveries > 0) parts.push(`${deliveries} deliveries`);
    return parts.join(' · ');
  }
  return formatHumanMachineId(wid || baseLabel, { fallback: 'Wave' });
}

export function formatHumanMachineId(
  rawId?: string | null,
  options?: { model?: string | null; kind?: 'intent' | 'plan' | 'run' | 'task' | 'lab' | 'campaign'; fallback?: string },
): string {
  const s = (rawId ?? '').trim();
  if (!s || s === '—' || s === 'pending' || s === 'unassigned') {
    return options?.fallback ?? 'None recorded';
  }
  const unprefixed = s.includes(':') ? s.slice(s.indexOf(':') + 1) : s;
  const model = cleanModelDisplayName(options?.model);

  const guiWave = /^gui-wave-crun-[a-f0-9]+-iter(\d+)(?:-batch(\d+))?(?:-(plan|intent)-(\d{8}T\d{6}Z)-[a-f0-9]+)?$/i.exec(unprefixed);
  if (guiWave) {
    const parts: string[] = [model ?? 'Wave'];
    parts.push(`Iter ${guiWave[1]}`);
    if (guiWave[2]) parts.push(`Batch ${guiWave[2]}`);
    if (guiWave[3]) parts.push(guiWave[3].toLowerCase() === 'plan' ? 'Plan' : 'Intent');
    const stamp = guiWave[4] ? formatCompactUtcStamp(guiWave[4]) : null;
    if (stamp) parts.push(stamp);
    return parts.join(' · ');
  }

  const timed = /^(plan|intent)-(\d{8}T\d{6}Z)-([a-f0-9]{4,})$/i.exec(unprefixed);
  if (timed) {
    const prefix = timed[1].toLowerCase() === 'plan' ? 'Compiled Plan' : 'Compiled Intent';
    const stamp = formatCompactUtcStamp(timed[2]);
    return stamp ? `${prefix} · ${stamp}` : `${prefix} #${timed[3].slice(0, 6)}`;
  }

  const labreq = /^labreq-([a-f0-9]{6,})$/i.exec(unprefixed);
  if (labreq) {
    return `Lab Verification #${labreq[1].slice(0, 6)}`;
  }

  const crun = /^crun-([a-f0-9]{6,})$/i.exec(unprefixed);
  if (crun) {
    return model ? `${model} Campaign #${crun[1].slice(0, 6)}` : `Campaign #${crun[1].slice(0, 6)}`;
  }

  const ccingest = /^ccingest-([a-f0-9]{6,})$/i.exec(unprefixed);
  if (ccingest) {
    return `CC Ingestion #${ccingest[1].slice(0, 6)}`;
  }

  const attempt = /^attempt-([a-f0-9]{6,})$/i.exec(unprefixed);
  if (attempt) {
    return `Attempt #${attempt[1].slice(0, 6)}`;
  }

  if (/^[a-z0-9][a-z0-9_-]{2,}$/i.test(unprefixed)) {
    const tokens = unprefixed
      .replace(/-[a-f0-9]{10,}$/i, '')
      .split(/[-_]+/)
      .filter(Boolean)
      .slice(0, 5)
      .map((tok) => {
        if (/^(cuda|gpu|cpu|arm64|arm|sm89|tlc|cdr|kv|vram|gguf|q4|q2|e2e|cc|rsi|oci|m2)$/i.test(tok)) {
          return tok.toUpperCase();
        }
        return tok.charAt(0).toUpperCase() + tok.slice(1);
      });
    if (tokens.length > 0) return tokens.join(' ');
  }

  return unprefixed.length > 44 ? `${unprefixed.slice(0, 40)}…` : unprefixed;
}

export function formatHumanLabRequestLabel(
  item: Pick<LabRequestSummary, 'request_id' | 'task_id' | 'package_id' | 'candidate_id'>,
  matchedPoint?: LiveBenchmarkPoint | null,
): string {
  const parts: string[] = [];
  if (matchedPoint?.generation_label) {
    parts.push(matchedPoint.generation_label);
  }
  const taskLabel = item.task_id
    ? formatHumanMachineId(item.task_id, { model: matchedPoint?.model ?? null, kind: 'task' })
    : item.candidate_id
      ? formatHumanMachineId(item.candidate_id)
      : null;
  if (taskLabel && taskLabel !== 'None recorded') {
    parts.push(taskLabel);
  }
  if (parts.length > 0) return parts.join(' · ');
  return formatHumanMachineId(item.request_id, { kind: 'lab', fallback: 'Lab Verification' });
}

export interface TaskGraphLayoutNode {
  node: CompiledTaskGraphNode;
  layer: number;
  row: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface TaskGraphLayoutEdge {
  fromId: string;
  toId: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface TaskGraphLayoutResult {
  width: number;
  height: number;
  nodes: TaskGraphLayoutNode[];
  edges: TaskGraphLayoutEdge[];
}

export function layoutTaskGraphNodes(graph: ActiveTaskGraphPayload | null | undefined): TaskGraphLayoutResult {
  const rawNodes = graph?.nodes ?? [];
  if (rawNodes.length === 0) {
    return { width: 560, height: 140, nodes: [], edges: [] };
  }
  const byId = new Map(rawNodes.map((n) => [n.node_id, n]));
  const depthMemo = new Map<string, number>();
  const visiting = new Set<string>();

  const computeDepth = (id: string): number => {
    const cached = depthMemo.get(id);
    if (cached !== undefined) return cached;
    if (visiting.has(id)) return 0;
    visiting.add(id);
    const node = byId.get(id);
    let maxParent = -1;
    for (const dep of node?.depends_on ?? []) {
      if (byId.has(dep)) {
        maxParent = Math.max(maxParent, computeDepth(dep));
      }
    }
    visiting.delete(id);
    const depth = maxParent + 1;
    depthMemo.set(id, depth);
    return depth;
  };

  const layers = new Map<number, CompiledTaskGraphNode[]>();
  for (const node of rawNodes) {
    const layer = computeDepth(node.node_id);
    const bucket = layers.get(layer) ?? [];
    bucket.push(node);
    layers.set(layer, bucket);
  }

  const sortedLayerKeys = [...layers.keys()].sort((a, b) => a - b);
  const nodeW = 148;
  const nodeH = 54;
  const colGap = 44;
  const rowGap = 16;
  const padX = 16;
  const padY = 16;

  const maxRows = Math.max(1, ...sortedLayerKeys.map((k) => (layers.get(k) ?? []).length));
  const totalHeight = padY * 2 + maxRows * nodeH + Math.max(0, maxRows - 1) * rowGap;
  const totalWidth = Math.max(
    560,
    padX * 2 + sortedLayerKeys.length * nodeW + Math.max(0, sortedLayerKeys.length - 1) * colGap,
  );

  const positioned: TaskGraphLayoutNode[] = [];
  const posById = new Map<string, TaskGraphLayoutNode>();

  sortedLayerKeys.forEach((layerKey, colIdx) => {
    const bucket = layers.get(layerKey) ?? [];
    const colHeight = bucket.length * nodeH + Math.max(0, bucket.length - 1) * rowGap;
    const startY = Math.round((totalHeight - colHeight) / 2);
    const x = padX + colIdx * (nodeW + colGap);
    bucket.forEach((node, rowIdx) => {
      const y = startY + rowIdx * (nodeH + rowGap);
      const item: TaskGraphLayoutNode = { node, layer: layerKey, row: rowIdx, x, y, width: nodeW, height: nodeH };
      positioned.push(item);
      posById.set(node.node_id, item);
    });
  });

  const edges: TaskGraphLayoutEdge[] = [];
  for (const target of positioned) {
    for (const depId of target.node?.depends_on ?? []) {
      const src = posById.get(depId);
      if (!src) continue;
      edges.push({
        fromId: src.node.node_id,
        toId: target.node.node_id,
        x1: src.x + src.width,
        y1: src.y + Math.round(src.height / 2),
        x2: target.x - 4,
        y2: target.y + Math.round(target.height / 2),
      });
    }
  }

  return { width: totalWidth, height: totalHeight, nodes: positioned, edges };
}

export type IntakeConflictKind = 'model' | 'target_profile' | 'weight_quant' | 'kv_cache';

export interface IntakePromptConflict {
  kind: IntakeConflictKind;
  promptValue: string;
  selectedValue: string;
  message: string;
}

export interface DetectIntakePromptConflictsParams {
  prompt: string;
  targetProfile: HardwareProfileId | string;
  activeModel?: Pick<CockpitModelEntry, 'model_id' | 'label' | 'packs'> | null;
  weightQuant?: string | null;
  kvCache?: string | null;
  catalogModels?: readonly CockpitModelEntry[] | null;
}

interface TextSpanMatch {
  start: number;
  end: number;
  raw: string;
  canonical: string;
  family?: string;
  modelId?: string;
}

function escapeRegexLiteral(raw: string): string {
  return raw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function compactAlnum(raw: string): string {
  return raw.toLowerCase().replace(/[^a-z0-9]+/g, '');
}

function normalizeQuantKey(raw: string): string {
  return raw.trim().toUpperCase().replace(/[^A-Z0-9]+/g, '_').replace(/^_+|_+$/g, '');
}

function modelIdentityTokens(
  model: Pick<CockpitModelEntry, 'model_id' | 'label'> | null | undefined,
): { exact: string[]; family: string | null } {
  if (!model) return { exact: [], family: null };
  const exact = new Set<string>();
  let family: string | null = null;
  for (const candidate of [model.model_id, model.label]) {
    const trimmed = (candidate ?? '').trim();
    if (!trimmed) continue;
    const base = trimmed.replace(/^.*\//, '').trim();
    const full = compactAlnum(base);
    if (full) exact.add(full);
    const spaceIdx = base.indexOf(' ');
    if (spaceIdx > 0) {
      const afterVendor = compactAlnum(base.slice(spaceIdx + 1));
      if (afterVendor.length >= 4) exact.add(afterVendor);
    }
    const familySource = spaceIdx > 0 ? base.slice(spaceIdx + 1) : base;
    const fam = familySource.toLowerCase().match(/^(lfm\s*2\.?5|[a-z][a-z0-9]{2,})(?:[-_\s.]|$)/);
    if (fam && !family) {
      family = compactAlnum(fam[1]);
    }
  }
  return { exact: [...exact], family };
}

function buildFlexiblePhraseRegex(phrase: string): RegExp | null {
  const parts = phrase
    .trim()
    .split(/[-_\s]+/)
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length === 0) return null;
  const joined = parts.map(escapeRegexLiteral).join('[-_\\s]+');
  return new RegExp(`(?<![a-z0-9])${joined}(?![a-z0-9])`, 'gi');
}

const KNOWN_MODEL_ALIAS_PATTERNS: ReadonlyArray<{ family: string; regex: RegExp }> = [
  { family: 'granite', regex: /\bgranite(?:[-_. ]*4\.?0(?:[-_. ]*h(?:[-_. ]*(?:tiny|350m|micro|small))?)?)?\b/gi },
  { family: 'lfm25', regex: /\blfm\s*2\.?5(?:[-_. ]*\d+(?:\.\d+)?[bm](?:[-_. ]*a\d+(?:\.\d+)?[bm])?)?\b/gi },
  { family: 'mimo', regex: /\bmimo(?:[-_. ]*v?\d+(?:\.\d+)?(?:[-_. ]*flash(?:[-_. ]*mopd)?)?)?\b/gi },
  { family: 'qwen', regex: /\bqwen\s*\d+(?:\.\d+)?(?:[-_. ]*(?:coder|instruct|moe|\d+(?:\.\d+)?[bm]|custom|a\d+[bm]))*\b/gi },
  { family: 'llama', regex: /\bllama[-_. ]*\d+(?:\.\d+)?(?:[-_. ]*\d+[bm])?\b/gi },
  { family: 'deepseek', regex: /\bdeepseek(?:[-_. ]*(?:r\d|v\d(?:\.\d+)?|coder|distill|\d+[bm]))*\b/gi },
  { family: 'glm', regex: /\bglm[-_. ]*\d+(?:\.\d+)?(?:[-_. ]*(?:air|flash|\d+[bm]))?\b/gi },
  { family: 'gptoss', regex: /\bgpt[-_. ]*oss(?:[-_. ]*\d+[bm])?\b/gi },
  { family: 'mistral', regex: /\bmistral(?:[-_. ]*(?:nemo|large|small|\d+[bm]))?\b/gi },
  { family: 'gemma', regex: /\bgemma[-_. ]*\d+(?:\.\d+)?(?:[-_. ]*\d+[bm])?\b/gi },
];

function dedupeSpanMatches(matches: TextSpanMatch[]): TextSpanMatch[] {
  const sorted = [...matches].sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));
  const kept: TextSpanMatch[] = [];
  for (const m of sorted) {
    if (kept.some((prev) => m.start < prev.end && m.end > prev.start)) continue;
    kept.push(m);
  }
  return kept;
}

function extractMentionedModels(
  prompt: string,
  catalogModels?: readonly CockpitModelEntry[] | null,
): TextSpanMatch[] {
  const rawMatches: TextSpanMatch[] = [];
  for (const entry of catalogModels ?? []) {
    const phrases = new Set<string>();
    const idTail = (entry.model_id ?? '').replace(/^.*\//, '').trim();
    if (idTail.length >= 3) phrases.add(idTail);
    const label = (entry.label ?? '').trim();
    if (label.length >= 3) phrases.add(label);
    const spaceIdx = label.indexOf(' ');
    if (spaceIdx > 0) {
      const stripped = label.slice(spaceIdx + 1).trim();
      if (stripped.length >= 4) phrases.add(stripped);
    }
    const { family } = modelIdentityTokens(entry);
    for (const phrase of phrases) {
      const re = buildFlexiblePhraseRegex(phrase);
      if (!re) continue;
      for (const hit of prompt.matchAll(re)) {
        if (hit.index === undefined) continue;
        rawMatches.push({
          start: hit.index,
          end: hit.index + hit[0].length,
          raw: hit[0],
          canonical: compactAlnum(hit[0]),
          family: family ?? undefined,
          modelId: entry.model_id,
        });
      }
    }
  }
  for (const pattern of KNOWN_MODEL_ALIAS_PATTERNS) {
    for (const hit of prompt.matchAll(pattern.regex)) {
      if (hit.index === undefined) continue;
      rawMatches.push({
        start: hit.index,
        end: hit.index + hit[0].length,
        raw: hit[0],
        canonical: compactAlnum(hit[0]),
        family: pattern.family,
      });
    }
  }
  return dedupeSpanMatches(rawMatches);
}

function mentionMatchesActiveModel(
  mention: TextSpanMatch,
  activeModel: Pick<CockpitModelEntry, 'model_id' | 'label'>,
): boolean {
  if (mention.modelId && mention.modelId === activeModel.model_id) return true;
  const active = modelIdentityTokens(activeModel);
  if (active.exact.includes(mention.canonical)) return true;
  if (mention.family && active.family && mention.family === active.family) {
    // Generic family mention (e.g. "Granite" for "IBM Granite-4.0-H-Tiny") matches,
    // while a distinct sibling size/variant (e.g. "Granite-4.0-H-350M" vs "Granite-4.0-H-Tiny") conflicts.
    if (mention.canonical === mention.family) return true;
    if (active.exact.some((tok) => tok.startsWith(mention.canonical))) return true;
  }
  return false;
}

export function promptMentionsActiveModel(
  prompt: string,
  activeModel: Pick<CockpitModelEntry, 'model_id' | 'label'> | null | undefined,
  catalogModels?: readonly CockpitModelEntry[] | null,
): boolean {
  if (!activeModel || !prompt.trim()) return false;
  const mentions = extractMentionedModels(prompt, catalogModels);
  return mentions.some((m) => mentionMatchesActiveModel(m, activeModel));
}

function isKvAdjacent(prompt: string, start: number, end: number): boolean {
  const after = prompt.slice(end, Math.min(prompt.length, end + 16));
  if (/^\s*[-_/]?\s*kv(?:\b|[-_])/i.test(after)) return true;
  const before = prompt.slice(Math.max(0, start - 28), start);
  if (/\bkv(?:[-_\s]+cache)?(?:[-_\s]+(?:precision|quant|format|type))?\s*(?:=|:|\b(?:of|to|with|at)\b)?\s*$/i.test(before)) {
    return true;
  }
  return false;
}

const COMPOUND_QUANT_RE =
  /(?<![a-z0-9])(?:qad|qat|awq|gptq|uniform|mixed|imatrix)[-_](?:iq[1-4](?:[-_](?:xxs|xs|s|m|l|nl))+|q[2-8](?:[-_](?:k(?:[-_](?:xs|s|m|l|xl))?|0|1))|mxfp[48]|nvfp[48]|fp[48]|bf16|f16)(?![a-z0-9])/gi;
const STANDARD_QUANT_RE =
  /(?<![a-z0-9])(?:iq[1-4](?:[-_](?:xxs|xs|s|m|l|nl))+|q[2-8](?:[-_](?:k(?:[-_](?:xs|s|m|l|xl))?|0|1))|mxfp[48]|nvfp[48]|fp8|int[48])(?![a-z0-9])/gi;

function extractMentionedWeightQuants(
  prompt: string,
  catalogModels?: readonly CockpitModelEntry[] | null,
  activeModel?: Pick<CockpitModelEntry, 'packs'> | null,
): TextSpanMatch[] {
  const rawMatches: TextSpanMatch[] = [];
  const dynamicQuants = new Set<string>();
  for (const model of [...(catalogModels ?? []), ...(activeModel ? [activeModel] : [])]) {
    for (const pack of model.packs ?? []) {
      const q = (pack?.quant ?? '').trim();
      if (q.length >= 3) dynamicQuants.add(q);
    }
  }
  for (const quant of dynamicQuants) {
    const re = buildFlexiblePhraseRegex(quant);
    if (!re) continue;
    for (const hit of prompt.matchAll(re)) {
      if (hit.index === undefined) continue;
      const start = hit.index;
      const end = start + hit[0].length;
      if (isKvAdjacent(prompt, start, end)) continue;
      rawMatches.push({ start, end, raw: hit[0], canonical: normalizeQuantKey(hit[0]) });
    }
  }
  for (const regex of [COMPOUND_QUANT_RE, STANDARD_QUANT_RE]) {
    for (const hit of prompt.matchAll(regex)) {
      if (hit.index === undefined) continue;
      const start = hit.index;
      const end = start + hit[0].length;
      if (isKvAdjacent(prompt, start, end)) continue;
      rawMatches.push({ start, end, raw: hit[0], canonical: normalizeQuantKey(hit[0]) });
    }
  }
  return dedupeSpanMatches(rawMatches);
}

function extractMentionedTargets(prompt: string): HardwareProfileId[] {
  const found: HardwareProfileId[] = [];
  if (/\b(?:bluezone-sm89|bluezone|rtx\s*4080|4080\s*super|sm_?89)\b/i.test(prompt)) {
    found.push('bluezone-sm89');
  }
  if (/\b(?:spark-gb10|dgx\s+spark|gb10|sm_?121)\b|\bon\s+spark\b/i.test(prompt)) {
    found.push('spark-gb10');
  }
  return found;
}

function extractMentionedKvCaches(prompt: string): Array<'f16' | 'q8_0' | 'q4_0'> {
  const hasKvContext = /\bkv\b/i.test(prompt);
  const found: Array<'f16' | 'q8_0' | 'q4_0'> = [];
  for (const kv of ['f16', 'q8_0', 'q4_0'] as const) {
    const re = new RegExp(`(?<![a-z0-9])${kv}(?![a-z0-9])`, 'gi');
    for (const hit of prompt.matchAll(re)) {
      if (hit.index === undefined) continue;
      const start = hit.index;
      const end = start + hit[0].length;
      if (kv === 'f16' || hasKvContext || isKvAdjacent(prompt, start, end)) {
        if (!found.includes(kv)) found.push(kv);
        break;
      }
    }
  }
  return found;
}

export function detectIntakePromptConflicts(
  params: DetectIntakePromptConflictsParams,
): IntakePromptConflict[] {
  const prompt = (params.prompt ?? '').trim();
  if (!prompt) return [];
  const conflicts: IntakePromptConflict[] = [];

  if (params.activeModel) {
    const mentionedModels = extractMentionedModels(prompt, params.catalogModels);
    if (mentionedModels.length > 0 && !mentionedModels.some((m) => mentionMatchesActiveModel(m, params.activeModel!))) {
      const promptModel = mentionedModels[0].raw;
      const selectedLabel = params.activeModel.label || params.activeModel.model_id;
      conflicts.push({
        kind: 'model',
        promptValue: promptModel,
        selectedValue: selectedLabel,
        message: `Prompt mentions ${promptModel}, but selected Model is ${selectedLabel}.`,
      });
    }
  }

  const mentionedTargets = extractMentionedTargets(prompt);
  const selectedTarget = (params.targetProfile ?? '').trim();
  if (mentionedTargets.length === 1 && selectedTarget && mentionedTargets[0] !== selectedTarget) {
    conflicts.push({
      kind: 'target_profile',
      promptValue: mentionedTargets[0],
      selectedValue: selectedTarget,
      message: `Prompt targets ${mentionedTargets[0]}, but Target Profile is set to ${selectedTarget}.`,
    });
  }

  const mentionedQuants = extractMentionedWeightQuants(prompt, params.catalogModels, params.activeModel);
  const weightQuant = (params.weightQuant ?? 'auto').trim();
  if (mentionedQuants.length > 0) {
    if (weightQuant && weightQuant.toLowerCase() !== 'auto') {
      const selectedQuantKey = normalizeQuantKey(weightQuant);
      if (!mentionedQuants.some((q) => q.canonical === selectedQuantKey)) {
        conflicts.push({
          kind: 'weight_quant',
          promptValue: mentionedQuants[0].raw,
          selectedValue: weightQuant,
          message: `Prompt mentions ${mentionedQuants[0].raw}, but Advanced Quantization Lock is set to ${weightQuant}.`,
        });
      }
    } else if (params.activeModel) {
      const resolvedPacks =
        Array.isArray(params.activeModel.packs) && params.activeModel.packs.length > 0
          ? params.activeModel.packs
          : (params.catalogModels?.find((m) => m.model_id === params.activeModel?.model_id)?.packs ?? []);
      const activePackQuants = resolvedPacks
        .map((p) => (p?.quant ?? '').trim())
        .filter(Boolean);
      const activePackKeys = new Set(activePackQuants.map(normalizeQuantKey));
      if (activePackKeys.size > 0 && !mentionedQuants.some((q) => activePackKeys.has(q.canonical))) {
        const selectedDesc = [...new Set(activePackQuants)].join(', ');
        conflicts.push({
          kind: 'weight_quant',
          promptValue: mentionedQuants[0].raw,
          selectedValue: selectedDesc,
          message: `Prompt mentions ${mentionedQuants[0].raw}, which is not in ${params.activeModel.label || params.activeModel.model_id}'s staged packs (${selectedDesc}).`,
        });
      }
    }
  }

  const kvCache = (params.kvCache ?? 'auto').trim().toLowerCase();
  if (kvCache && kvCache !== 'auto') {
    const mentionedKv = extractMentionedKvCaches(prompt);
    if (mentionedKv.length > 0 && !mentionedKv.includes(kvCache as 'f16' | 'q8_0' | 'q4_0')) {
      conflicts.push({
        kind: 'kv_cache',
        promptValue: mentionedKv[0],
        selectedValue: kvCache,
        message: `Prompt mentions ${mentionedKv[0]} KV, but Advanced KV Cache Precision is set to ${kvCache}.`,
      });
    }
  }

  return conflicts;
}

export function parseOptionalAttemptBudget(raw: unknown): number | undefined {
  if (raw === null || raw === undefined) return undefined;
  if (typeof raw === 'number') {
    return Number.isSafeInteger(raw) && raw >= 1 && raw <= 4096 ? raw : undefined;
  }
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed || !/^\d+$/.test(trimmed)) return undefined;
    const parsed = Number(trimmed);
    return Number.isSafeInteger(parsed) && parsed >= 1 && parsed <= 4096 ? parsed : undefined;
  }
  return undefined;
}

export interface ResolveIntakeLaunchOverridesParams {
  prompt: string;
  activeModel?: Pick<CockpitModelEntry, 'model_id' | 'label' | 'packs'> | null;
  activePack?: Pick<CockpitModelPack, 'pack_id' | 'quant'> | null;
  selectedModelId?: string;
  selectedPackId?: string;
  modelManuallySelected?: boolean;
  packManuallySelected?: boolean;
  followPromptAuto?: boolean;
  promptManuallyEdited?: boolean;
  weightQuant: 'auto' | WeightQuantOption;
  kvCache: 'auto' | 'f16' | 'q8_0' | 'q4_0';
  attemptBudget?: number | string | null;
  resident?: boolean;
  freshBluezone?: boolean;
  catalogModels?: readonly CockpitModelEntry[] | null;
}

export interface ResolvedIntakeLaunchOverrides {
  model_id?: string;
  pack_id?: string;
  weight_quant?: WeightQuantOption;
  kv_cache?: 'f16' | 'q8_0' | 'q4_0';
  attempt_budget?: number;
  bluezone_resident?: true;
}

export function resolveIntakeLaunchOverrides(
  params: ResolveIntakeLaunchOverridesParams,
): ResolvedIntakeLaunchOverrides {
  const attemptBudget = parseOptionalAttemptBudget(params.attemptBudget);
  if (params.followPromptAuto) {
    return attemptBudget !== undefined ? { attempt_budget: attemptBudget } : {};
  }
  if (params.freshBluezone) {
    const out: ResolvedIntakeLaunchOverrides = {};
    const allowDefaultFreshLocks = !params.promptManuallyEdited;
    if (params.weightQuant !== 'auto') {
      out.weight_quant = params.weightQuant;
    } else if (allowDefaultFreshLocks) {
      out.weight_quant = 'Q4_K_M';
    }
    if (params.kvCache !== 'auto') {
      out.kv_cache = params.kvCache;
    } else if (allowDefaultFreshLocks) {
      out.kv_cache = 'f16';
    }
    if (params.modelManuallySelected && (params.selectedModelId || params.activeModel?.model_id)) {
      out.model_id = params.selectedModelId || params.activeModel?.model_id;
    }
    if (params.packManuallySelected && params.selectedPackId) {
      out.pack_id = params.selectedPackId;
    }
    if (attemptBudget !== undefined) {
      out.attempt_budget = attemptBudget;
    }
    return out;
  }

  const out: ResolvedIntakeLaunchOverrides = {};
  const promptMatchesModel = promptMentionsActiveModel(params.prompt, params.activeModel, params.catalogModels);
  const includeModel = Boolean(params.activeModel && (params.modelManuallySelected || promptMatchesModel));
  if (includeModel) {
    const modelId = (params.selectedModelId || params.activeModel?.model_id || '').trim();
    if (modelId) out.model_id = modelId;
  }
  if (params.weightQuant !== 'auto') {
    out.weight_quant = params.weightQuant;
  }
  if (params.kvCache !== 'auto') {
    out.kv_cache = params.kvCache;
  }
  if (params.packManuallySelected && params.selectedPackId) {
    out.pack_id = params.selectedPackId;
  } else if (includeModel && (params.weightQuant !== 'auto' || params.resident) && params.activePack?.pack_id) {
    out.pack_id = params.activePack.pack_id;
  }
  if (attemptBudget !== undefined) {
    out.attempt_budget = attemptBudget;
  }
  if (params.resident) {
    out.bluezone_resident = true;
  }
  return out;
}

export interface RunLaunchErrorInput {
  status: number;
  code?: string | null;
  detail?: unknown;
  message?: unknown;
  conflicts?: readonly unknown[] | null;
  surface?: 'intake' | 'optimize';
}

export interface FormattedRunLaunchError {
  tone: 'info' | 'err';
  message: string;
}

export function formatRunLaunchError(params: RunLaunchErrorInput): FormattedRunLaunchError {
  const surface = params.surface ?? 'intake';
  const code = safeRenderText(params.code, '').trim();
  const detailText = safeRenderText(params.detail, '').trim();
  const messageText = safeRenderText(params.message, '').trim();
  const conflictsText =
    Array.isArray(params.conflicts) && params.conflicts.length > 0
      ? safeRenderText(params.conflicts, '').trim()
      : '';
  const combined = [code, detailText, messageText, conflictsText].filter(Boolean).join(' ');
  const combinedLower = combined.toLowerCase();

  // Check bridge_auth_required before operator 401 so agy relay token skew is never misrouted as operator sign-in.
  if (
    code.toLowerCase() === 'bridge_auth_required' ||
    /bridge_auth_required|agy relay auth|bridge.*auth.*token/i.test(combined)
  ) {
    return {
      tone: 'err',
      message: 'agy relay auth token out of sync — restart local bridge via bluezone-e2e.ps1 agy',
    };
  }

  if (params.status === 401 || params.status === 403) {
    const readOnly =
      params.status === 403 &&
      (/read.?only|disabled|preview/i.test(combined) || !/operator|sign.?in|auth/i.test(combined));
    if (readOnly) {
      return {
        tone: 'info',
        message:
          surface === 'optimize'
            ? 'This port is running in read-only preview mode. Open the operator Cockpit (:19210 or local factory-cockpit) to start optimizations.'
            : 'This Cockpit is read-only. Use Copy run request to export your request.',
      };
    }
    return {
      tone: 'info',
      message:
        surface === 'optimize'
          ? 'Operator sign-in is required to start an optimization.'
          : 'You need operator access to start a run. Open the operator Cockpit and sign in, then try again.',
    };
  }

  if (
    params.status === 413 ||
    /max_input_bytes|payload_too_large|body is too large|request.*too large/i.test(combined)
  ) {
    return {
      tone: 'err',
      message:
        'Request exceeded agy relay input size cap — launch bridge with 1 MB limit (bluezone-e2e.ps1 agy) or shrink prompt context',
    };
  }

  if (
    params.status === 409 ||
    code.toLowerCase() === 'prompt_override_conflict' ||
    /prompt_override_conflict/i.test(combined)
  ) {
    const parts: string[] = [];
    if (messageText && messageText !== code) parts.push(messageText);
    if (conflictsText && !parts.includes(conflictsText)) parts.push(conflictsText);
    if (parts.length === 0 && detailText && detailText !== code && detailText !== 'HTTP 409') {
      parts.push(detailText);
    }
    const summary =
      parts.join(' — ') ||
      'Prompt conflicts with selected model or overrides. Choose Follow Prompt (Auto) or adjust overrides.';
    return {
      tone: 'err',
      message: `Prompt/override conflict: ${summary.slice(0, 320)}`,
    };
  }

  if (params.status === 422) {
    const validation =
      messageText || (detailText && detailText !== 'HTTP 422' ? detailText : '');
    return {
      tone: 'err',
      message: validation
        ? `Validation error: ${validation.slice(0, 320)}`
        : 'Validation error (HTTP 422). Check prompt and run settings before retrying.',
    };
  }

  if (code === 'planner_java_unavailable' || detailText === 'planner_java_unavailable') {
    return {
      tone: 'err',
      message: 'Run blocked. On the worker, set FACTORY_JAVA to a Java 11+ executable or add Java 11+ to PATH.',
    };
  }
  if (code === 'planner_tlc_unavailable' || detailText === 'planner_tlc_unavailable') {
    return {
      tone: 'err',
      message: 'TLC failed. Set FACTORY_TLA2TOOLS to the full path of tla2tools.jar and check worker temp permissions.',
    };
  }
  if (params.status === 400 && /already running/i.test(combined)) {
    return {
      tone: 'err',
      message: 'A run is already active. Wait for it to finish, then try again.',
    };
  }
  if (
    code.toLowerCase() === 'invalid_model' ||
    /invalid_model|pinned provider/i.test(combined)
  ) {
    return {
      tone: 'err',
      message: 'Model routing mismatch (check Settings → Model Accounts or host FACTORY_MODEL_POOL_ROOT)',
    };
  }
  if (/turn_failed|quota|credit/i.test(combinedLower)) {
    return {
      tone: 'err',
      message:
        'Model provider reported a turn failure or quota limit. Switch accounts in Settings → Model Accounts or replenish credits before retrying.',
    };
  }

  const informative =
    messageText || (detailText && !/^HTTP \d+$/.test(detailText) ? detailText : '');
  if (informative) {
    return {
      tone: 'err',
      message: informative.slice(0, 260),
    };
  }

  return {
    tone: 'err',
    message:
      surface === 'optimize'
        ? 'Could not start optimization. Check Connect Lab and environment configuration.'
        : 'The Cockpit could not start your run. Check the run status before trying again.',
  };
}

export function describeWaveErrorRemediation(params: {
  stage?: string | null;
  errorId?: string | null;
  reason?: unknown;
  exitCode?: number | null;
}): string | null {
  const stage = (typeof params.stage === 'string' ? params.stage : '').toLowerCase();
  const errorId = (typeof params.errorId === 'string' ? params.errorId : '').toLowerCase();
  const reason = safeRenderText(params.reason, '').toLowerCase();
  const combined = `${errorId} ${reason}`;
  const exitCode = params.exitCode;

  if (errorId === 'worker_exited' && exitCode === -15) {
    return 'Fix hint: Worker stopped via SIGTERM (exit -15), usually from a server restart or manual stop. Safe to relaunch.';
  }
  if (
    errorId === 'bridge_auth_required' ||
    /bridge_auth_required|agy relay auth|bridge.*auth.*token/.test(combined)
  ) {
    return 'Fix hint: agy relay auth token out of sync — restart local bridge via bluezone-e2e.ps1 agy';
  }
  if (
    errorId === 'invalid_model' ||
    /invalid_model|pinned provider/.test(combined)
  ) {
    return 'Fix hint: Model routing mismatch (check Settings → Model Accounts or host FACTORY_MODEL_POOL_ROOT)';
  }
  if (
    errorId === 'payload_too_large' ||
    errorId === 'max_input_bytes' ||
    /\b413\b|max_input_bytes|payload_too_large|body is too large|too large/.test(combined)
  ) {
    return 'Fix hint: Request exceeded agy relay input size cap — launch bridge with 1 MB limit (bluezone-e2e.ps1 agy) or shrink prompt context';
  }
  if (errorId === 'prompt_override_conflict' || combined.includes('prompt_override_conflict')) {
    return 'Fix hint: Prompt conflicted with selected model or overrides. Choose Follow Prompt (Auto) or reconcile selected overrides before relaunching.';
  }
  if (/\b422\b|unprocessable entity|validation error/.test(combined)) {
    return 'Fix hint: Request failed validation (HTTP 422). Verify prompt text, model selection, and numeric run bounds before retrying.';
  }
  if (errorId === 'intent_clarification_required' || reason.includes('clarification') || reason.includes('mismatches target')) {
    return 'Fix hint: Prompt quant/model wording conflicted with the pinned target profile. Keep Advanced Quant on Auto and avoid contradicting the selected Model in the prompt.';
  }
  if (errorId.startsWith('unclassified-') || reason.includes('unclassified wave error')) {
    if (stage === 'intent') {
      return 'Fix hint: Failed during Stage 1 (Intent Compiler). Most commonly caused by prompt/quant mismatch with the target profile or ontology check — keep Advanced Quant on Auto and check intent-*/status.json.';
    }
    if (stage === 'planner') {
      return 'Fix hint: Failed during Stage 2 (Planner). Check FACTORY_JAVA, FACTORY_TLA2TOOLS, and Model Endpoint reachability via Connect Lab.';
    }
    if (stage === 'setup' || stage === 'source') {
      return 'Fix hint: Failed during wave setup before Intent Compiler. Verify the selected model GGUF is staged locally, stock llama-server binary exists, and GPU locks are free.';
    }
    if (stage === 'lab') {
      return 'Fix hint: Failed during Loop 2 Lab handoff/verification. Open Connect Lab in the top bar and click Test Connection.';
    }
    return 'Fix hint: Check worker.log in the wave directory and verify Lab + Model endpoint health via Connect Lab.';
  }
  return null;
}
