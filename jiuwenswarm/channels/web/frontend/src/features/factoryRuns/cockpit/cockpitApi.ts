/**
 * Typed client for the unified 3-Loop Software Factory Cockpit BFF (/api/factory/cockpit/*).
 */
import { getApiBase } from '../../../utils/env';
import { safeRenderText } from './CockpitErrorBoundary';

export type CapabilityStatus =
  | 'live'
  | 'degraded_file_fallback'
  | 'degraded_offline'
  | 'cli_only'
  | 'planned_slot'
  | 'ready_for_pr';

export type BenchmarkDimensionKey = 'decode' | 'ttft' | 'mem' | 'quality' | 'p99';

export interface BenchmarkProvenance {
  kind: 'live_measured' | 'historical_measured' | 'modeled' | 'unavailable';
  receipt?: string;
  row?: number | null;
  recorded_at?: string | null;
  timing_source?: string;
  boundary?: string;
  unit?: string;
  statistic?: string;
  aggregation?: string;
  workload?: string;
  request?: string;
  report_pointer?: string;
  report_sha256?: string;
  reason?: string;
  target_profile?: string | null;
  model?: string | null;
  target_id?: string | null;
}

export interface BenchmarkDimensionCeiling {
  label: string;
  unit: string;
  ceiling: number;
  higher_better: boolean;
}

export interface BenchmarkDimensionScore {
  pct: number | null;
  raw_value: number | string | boolean | null;
  raw_display: string;
  delta: string | null;
  measured: boolean;
  guard_failed: boolean;
  provenance?: BenchmarkProvenance;
}

export interface LiveBenchmarkPoint {
  kernel_profile?: KernelProfileSummary;
  cycle: number;
  generation_label: string;
  tag: string;
  delivery_id: string | null;
  task_id: string | null;
  run_id: string | null;
  plan_id: string | null;
  intent_run_id: string | null;
  release_digest: string | null;
  lab_request_id: string | null;
  target_profile?: string | null;
  model?: string | null;
  target_id?: string | null;
  lab_state?: string | null;
  report_sha256: string | null;
  timestamp: number | null;
  timestamp_iso: string | null;
  composite_pct: number | null;
  headroom_pct: number | null;
  delta_pct: number | null;
  direction: 'up' | 'down' | 'flat';
  guard_passed: boolean;
  measured: boolean;
  status: 'baseline' | 'live_peak' | 'certified' | 'regression_dip' | 'guard_blocked' | 'completed' | 'running';
  dimensions: Record<BenchmarkDimensionKey, BenchmarkDimensionScore>;
  driver: { loop: 'factory' | 'lab' | 'rsi'; label: string };
  rsi_driver: { diagnosis_key: string; summary: string } | null;
  // Natural-unit physical fields (M3_MERGE_BACK_PLAN Sec 3.1)
  node_id?: string | null;
  parent_id?: string | null;
  wave_id?: string | null;
  capsule_id?: string | null;
  l3_verdict?: string | null;
  is_champion?: boolean;
  decode_tok_s?: number | null;
  prefill_tok_s?: number | null;
  baseline_tok_s?: number | null;
  speedup_ratio?: number | null;
  ttft_ms?: number | null;
  tpot_ms?: number | null;
  peak_mem_mib?: number | null;
  gsm8k_accuracy?: number | null;
  gsm8k_drop_pp?: number | null;
  gsm8k_cases?: number | null;
  ci_low_pp?: number | null;
  ci_high_pp?: number | null;
  ppl?: number | null;
  ppl_ratio?: number | null;
  diff_sha256?: string | null;
  binary_sha256?: string | null;
  receipt_sha256?: string | null;
}

export interface GainAttributionStep {
  step_index: number;
  parent_id: string;
  node_id: string;
  wave_id: string;
  capsule_id: string;
  verdict: string;
  parent_tok_s: number;
  child_tok_s: number;
  start_tok_s: number;
  end_tok_s: number;
  delta_tok_s: number;
  step_ratio: number;
  baseline_gain_pct: number;
  share_pct: number | null;
  is_regression_step: boolean;
  delta_tpot_ms: number | null;
  delta_ttft_ms: number | null;
  gsm8k_accuracy: number | null;
  gsm8k_drop_pp: number | null;
  ppl: number | null;
  ppl_ratio: number | null;
  diff_sha256: string;
  binary_sha256: string;
  receipt_sha256: string;
}

export interface GainCapsuleRollup {
  capsule_id: string;
  winning_path_hops: number;
  winning_path_delta_tok_s: number;
  winning_path_share_pct: number;
  dispatched_slots: number;
  l1_passed: number;
  l2_passed: number;
  l3_passed: number;
  max_step_delta_tok_s: number | null;
  mean_step_delta_tok_s: number | null;
  intercepted_regressions: number;
  linked_tactic_ids: string[];
}

export interface GainAttributionPayload {
  baseline_node_id: string | null;
  baseline_tok_s: number | null;
  target_node_id: string | null;
  target_tok_s: number | null;
  is_baseline_hold: boolean;
  total_delta_tok_s: number;
  total_speedup_ratio: number;
  total_gain_pct: number;
  additive_sum_delta_tok_s: number;
  multiplicative_product_ratio: number;
  conservation_ok: boolean;
  steps: GainAttributionStep[];
  capsule_rollup: GainCapsuleRollup[];
}

export interface LiveBenchmarkScorecard {
  cycle: number | null;
  generation_label: string | null;
  composite_pct: number | null;
  headroom_pct: number | null;
  delta_pct: number | null;
  measured_dimension_count: number;
  dimensions: Record<BenchmarkDimensionKey, BenchmarkDimensionScore>;
}

export interface LiveBenchmarkPayload {
  schema: string;
  source: string;
  roofline: {
    score_pct: number;
    label: string;
    hardware_profile: string;
    hardware_label: string;
    dimension_ceilings: Record<BenchmarkDimensionKey, BenchmarkDimensionCeiling>;
  };
  latest_scorecard: LiveBenchmarkScorecard;
  series: LiveBenchmarkPoint[];
  measured_count: number;
  in_flight_count: number;
}

export interface IeWindowStats {
  hours: number;
  delivered_count: number;
  reported_count: number;
  valid_count: number;
  winning_count: number;
  ie_per_hour: number;
  valid_ie_per_hour: number;
}

export interface CockpitDelivery {
  delivery_id: string;
  node_id: string;
  candidate_id: string | null;
  task_id: string | null;
  run_id: string | null;
  plan_id: string | null;
  intent_run_id: string | null;
  delivered_at: number | null;
  delivered_at_iso: string | null;
  release_digest: string | null;
  lab_request_id: string | null;
  lab_state: string | null;
  report_sha256: string | null;
  verdict: string | null;
  valid: boolean | null;
  metrics: Record<string, unknown>;
  winner: boolean;
}

export interface CockpitConnection {
  id: string;
  kind: 'solid' | 'dashed';
  from_loop: 'factory' | 'lab' | 'rsi';
  to_loop: 'factory' | 'lab' | 'rsi';
  label: string;
  status: CapabilityStatus;
  count: number;
  slot_id?: string;
}

export interface CockpitSlot {
  id: string;
  title: string;
  loop: string;
  direction: string;
  status: CapabilityStatus;
  contract_schema: string;
  description: string;
  prerequisites: string[];
  implemented: boolean;
}

export interface LabGatewayCapabilities {
  health: boolean;
  requests: boolean;
  queue: boolean;
  targets: boolean;
  measurements: boolean;
  runs: boolean;
  retries: boolean;
}

export interface LabTargetSummary {
  target_id: string;
  team_id?: string | null;
  profile?: string | null;
  hardware?: string | null;
  enabled: boolean;
  reachable: boolean;
  ready: boolean;
  advertised: boolean;
  issues: string[];
}

export interface LabDevice {
  target_id: string;
  profile: string | null;
  gpu_uuid: string | null;
  observed_at: string | null;
  free_vram_bytes: number | null;
  available_unified_bytes?: number | null;
  state: 'idle' | 'busy' | 'stale' | 'offline' | 'unavailable' | 'disabled';
  lease_owner: string | null;
  queue_depth: number;
}

export interface LabMeasurementIndexSummary {
  available: boolean;
  measured_row_count: number;
}

export interface BackendSeamDescriptor {
  id: string;
  loop: 'factory' | 'lab' | 'rsi';
  title: string;
  endpoint: string;
  status: CapabilityStatus;
  wired: boolean;
  note: string;
}

export interface LabRequestSummary {
  request_id: string;
  task_id?: string | null;
  run_id?: string | null;
  node_id?: string | null;
  candidate_id?: string | null;
  source_plan_id?: string | null;
  source_intent_id?: string | null;
  package_id?: string | null;
  release_digest?: string | null;
  state: string;
  outcome?: string | null;
  report_valid?: boolean | null;
  checks_summary?: string | null;
  message_count?: number;
  open_questions?: number;
  invalid_count?: number;
  ignored_count?: number;
  accepted_by?: string | null;
  target_id?: string | null;
  hardware?: string | null;
  accepted_profile?: string | null;
  admission_ok?: boolean | null;
  manager_verified?: boolean | null;
  diagnosis_count?: number;
  diagnosis_ids?: string[];
  latest_diagnosis_question?: string | null;
  verdict?: string | null;
  valid?: boolean | null;
  report_sha256?: string | null;
  metrics?: Record<string, unknown>;
  updated_at?: number | null;
  updated_at_iso?: string | null;
  source?: string;
  custody_available?: boolean;
}

export interface LabRequestMessage {
  id?: string;
  sender?: string;
  seq?: number;
  type?: string;
  at?: string;
  timestamp?: string | number;
  created?: string | number;
  body?: Record<string, unknown> | null;
}

export interface LabRequestDetail extends LabRequestSummary {
  status: CapabilityStatus;
  admission?: Record<string, unknown> | null;
  package?: {
    package_id?: string | null;
    origin?: Record<string, unknown> | null;
    release_digest?: string | null;
    contract?: { id?: string | null; sha256?: string | null } | null;
    lab_task?: Record<string, unknown> | null;
  } | null;
  messages: LabRequestMessage[];
  invalid_messages: unknown[];
  diagnoses: Array<Record<string, unknown>>;
  report?: Record<string, unknown> | null;
  report_markdown?: string | null;
}

export interface CustodyExportResult {
  export_id: string;
  request_id: string;
  task_id: string;
  valid: boolean | null;
  state: string | null;
  report_sha256: string | null;
  archive_sha256: string;
  archive_bytes: number;
  files: string[];
  download_url: string;
}

export interface SlotInvokeResponse {
  schema: string;
  slot_id: string;
  implemented: boolean;
  status: CapabilityStatus;
  contract_schema: string;
  prerequisites?: string[];
  message?: string;
  result?: Record<string, unknown>;
}

export interface CockpitLineageTimelineEvent {
  loop: 'factory' | 'lab' | 'rsi';
  stage: string;
  event: string;
  ref_id?: string | null;
  timestamp?: number | null;
}

export interface CockpitLineage {
  schema: string;
  lineage_id: string;
  intent_run_id: string | null;
  plan_id: string | null;
  scheduler_run_id: string | null;
  task_id: string | null;
  intent: Record<string, unknown> | null;
  plan: Record<string, unknown> | null;
  scheduler_run: Record<string, unknown> | null;
  deliveries: CockpitDelivery[];
  lab_requests: Record<string, unknown>[];
  rsi_handoffs: Record<string, unknown>[];
  diagnoses: Record<string, unknown>[];
  future_links: {
    child_intent_ids: string[];
    admitted_cc_versions: string[];
  };
  timeline: CockpitLineageTimelineEvent[];
  anchors: string[];
  primary_anchors?: string[];
  spark_rsi_node?: Record<string, unknown>;
}

export interface KernelProfileSummary {
  status: string;
  counters: string;
  counter_reason?: string | null;
  timing_reason?: string | null;
  source?: string | null;
  context: { candidate_id: string; target_profile: string; gpu_uuid: string; parent_sha256: string };
  measured_ai_ratio: number | null;
  achieved_bw_gb_s: number | null;
  launches_per_tok: number | null;
  top_kernels: Array<{ name: string; pct_of_decode: number; us_per_tok?: number }>;
}

interface WaveStockComparison {
  candidate_id: string;
  gpu: string | number | null;
  decode_tok_s: number;
  row: number;
  quant?: string;
}

export interface CdrWaveCandidate {
  kernel_profile?: KernelProfileSummary;
  id: string;
  gpu?: number | string | null;
  target_profile?: string;
  model?: string;
  quant: string;
  control: boolean;
  evaluated: boolean;
  decode_tok_s: number | null;
  tier1_decode_tok_s?: number;
  ttft_ms: number | null;
  vram_peak_mib: number | null;
  speedup_x: number | null;
  ci95: [number, number] | null;
  comparison_baseline: string | null;
  comparison_text: string;
  parity: boolean | null;
  l3_verdict?: string | null;
  gsm8k_accuracy?: number | null;
  gsm8k_drop_pp?: number | null;
  ppl?: number | null;
  stage1: boolean | null;
  screen_status?: string;
  screen_ok?: boolean | null;
  eligible: boolean;
  is_pareto: boolean;
  stack: { C: string; D: string; R: string };
  source: string;
  benchmark_provenance?: BenchmarkProvenance;
  ttft_provenance?: BenchmarkProvenance;
  stock_comparison?: WaveStockComparison | null;
}

export interface CdrWavePrunedDecision {
  kind: string;
  candidate_id: string;
  reason: string;
}

export interface CdrWaveCcAction {
  cc: string;
  version: string;
  role: string;
  action: 'create' | 'replace' | 'upgrade' | string;
  detail?: string;
}

export interface CdrWaveArtifactRef {
  name: string;
  kind: 'ir' | 'html' | 'md' | string;
  label: string;
  scope?: 'wave' | 'campaign' | string;
}

export interface CdrWaveSummary {
  wave_id: string;
  sweep?: {
    elapsed_s: number;
    wave_elapsed_s: number;
    resident: boolean;
    profiling: boolean;
    requested: number;
    measured: number;
    exact: number;
    certified: number;
    report_sha256: string;
  };
  status?: 'running' | 'completed' | 'failed';
  label: string;
  campaign_group?: string | null;
  objective: string;
  dimension_shape: string | { C: number; D: number; R: number };
  target_profile: string;
  model: string;
  parent_winner: string | null;
  disjoint: boolean | null;
  tlc_passed: boolean | null;
  updated_at: number | null;
  updated_at_iso: string | null;
  files: string[];
  stock_baseline_decode: number | null;
  stock_baseline_vram_mib?: number | null;
  best_candidate_id: string | null;
  best_quant: string | null;
  best_decode_tok_s: number | null;
  best_speedup_x: number | null;
  best_vram_mib: number | null;
  delta_decode_tok_s?: number | null;
  delta_speedup_x?: number | null;
  pareto_vram_gain_mib?: number | null;
  planned_deliveries?: number;
  cumulative_deliveries?: number;
  evaluated_count: number;
  total_candidates: number;
  pruned_count: number;
  cc_actions?: CdrWaveCcAction[];
  ir_artifacts?: CdrWaveArtifactRef[];
  report_artifacts?: CdrWaveArtifactRef[];
  candidates: CdrWaveCandidate[];
  pruned_decisions: CdrWavePrunedDecision[];
}

export interface CdrWaveProgressionPoint {
  wave_id: string;
  label: string;
  campaign_group?: string | null;
  dimension_shape: string | { C: number; D: number; R: number };
  parent_winner: string | null;
  target_profile: string;
  model: string;
  best_candidate_id: string;
  best_quant: string;
  best_decode_tok_s: number;
  best_speedup_x: number | null;
  stock_comparison?: WaveStockComparison | null;
  delta_decode_tok_s?: number | null;
  delta_speedup_x?: number | null;
  pareto_vram_gain_mib?: number | null;
  stock_baseline_decode: number | null;
  best_vram_mib: number | null;
  planned_deliveries?: number;
  cumulative_deliveries?: number;
  evaluated_count: number;
  pruned_count: number;
  cc_actions?: CdrWaveCcAction[];
  ir_artifacts?: CdrWaveArtifactRef[];
  report_artifacts?: CdrWaveArtifactRef[];
  updated_at_iso: string | null;
}

export interface CdrWavesPayload {
  waves: CdrWaveSummary[];
  carryover_progression: CdrWaveProgressionPoint[];
  active_profile: {
    target_profile: string;
    model: string;
    source: string;
  } | null;
}

export interface ContinuousRunIteration {
  iteration: number;
  status: 'pending' | 'running' | 'completed' | 'skipped' | 'failed' | string;
  parent_winner: string | null;
  resolved_parent_winner: string | null;
  deliveries_budget: number;
  intent_id: string | null;
  best_candidate_id: string | null;
  best_decode_tok_s: number | null;
  started_at: number | null;
  finished_at: number | null;
  note: string;
}

const attemptStatuses = [
  'running', 'awaiting_lifecycle', 'completed', 'failed', 'abandoned', 'superseded', 'incomplete',
] as const;
const attemptStages = ['setup', 'source', 'intent', 'planner', 'factory', 'lab_queued', 'lab', 'worker'] as const;

const stageStatuses = ['running', 'succeeded', 'failed', 'rejected', 'awaiting_cc'] as const;

export interface WaveAttempt {
  attempt_id: string;
  campaign_id: string;
  wave_id: string;
  iteration: number;
  status: (typeof attemptStatuses)[number];
  stage: (typeof attemptStages)[number];
  stage_status?: (typeof stageStatuses)[number];
  reason?: string;
  error_id?: string;
  exit_code?: number;
  started_at?: number;
  finished_at?: number;
  terminal: boolean;
  source: 'recorded' | 'archive';
}

export interface ContinuousRunBatchProgress {
  planning_batch_current: number;
  planning_batch_total: number;
  active_parallel_builders: number;
  build_completed: number;
  build_total: number;
  warm_build_cache_hits: number;
  tier1_completed: number;
  tier1_total: number;
  tier2_completed: number;
  tier2_total: number;
  stage_label: string;
}

export interface ModelBridgeDiagnostic {
  code: 'model_bridge_quota_depleted' | 'model_bridge_turn_failed' | string;
  severity: 'error' | 'warning' | string;
  endpoint: string;
  failure_count: number;
  summary: string;
  guidance: string;
  raw_error?: string;
}

export type WeightQuantOption = 'Q4_K_M' | 'Q2_K' | 'QAD-Q2_K_L' | 'IQ2_XS' | 'MXFP4';

export function isWeightQuantOption(value: unknown): value is WeightQuantOption {
  return (
    value === 'Q4_K_M' ||
    value === 'Q2_K' ||
    value === 'QAD-Q2_K_L' ||
    value === 'IQ2_XS' ||
    value === 'MXFP4'
  );
}

export type LabRequestsScope = 'campaign' | 'all' | 'active';

export interface GetLabRequestsOptions {
  campaignId?: string | null;
  scope?: LabRequestsScope;
  signal?: AbortSignal;
}

export function buildLabRequestsPath(options?: Omit<GetLabRequestsOptions, 'signal'>): string {
  const params = new URLSearchParams();
  const campaignId = typeof options?.campaignId === 'string' ? options.campaignId.trim() : '';
  if (campaignId) {
    params.set('campaign_id', campaignId);
  }
  if (options?.scope) {
    params.set('scope', options.scope);
  }
  const query = params.toString();
  return query ? `/api/factory/cockpit/lab/requests?${query}` : '/api/factory/cockpit/lab/requests';
}

export type CockpitDeploymentMergedPr =
  | number
  | {
      pr: number;
      sha?: string | null;
    };

export interface CockpitDeploymentInfo {
  schema?: string | null;
  release?: string | null;
  port?: number | null;
  base_ref?: string | null;
  base_sha?: string | null;
  tree_sha?: string | null;
  merged_prs?: CockpitDeploymentMergedPr[] | null;
  deployed_at?: string | null;
  dist_source?: string | null;
  host?: string | null;
  read_only?: boolean | null;
  source?: string | null;
}

export interface ContinuousRunCampaign {
  schema: string;
  campaign_id: string;
  submitted_by?: string | null;
  prompt: string;
  target_profile: string;
  dimension_shape: string | { C: number; D: number; R: number };
  iterations_k: number;
  deliveries_per_run: number;
  attempt_budget?: number | null;
  total_deliveries_budget: number;
  weight_quant?: string | null;
  kv_cache?: string | null;
  model_id?: string | null;
  pack_id?: string | null;
  model_path?: string | null;
  carry_over_best: boolean;
  initial_parent_winner: string | null;
  status:
    | 'queued'
    | 'running'
    | 'stopping_after_current'
    | 'stopped_gracefully'
    | 'cancelling'
    | 'cancelled'
    | 'awaiting_lifecycle'
    | 'completed'
    | 'failed'
    | string;
  phase?: string | null;
  observed?: boolean;
  current_iteration: number;
  completed_iterations: number;
  report_sha256?: string | null;
  error?: string | null;
  requested_deliveries?: number;
  actual_deliveries?: number;
  unsettled_batches?: string[];
  batch_failures?: { batch_id: string; phase: 'planner' | 'scheduler'; reason: string }[];
  batch_progress?: ContinuousRunBatchProgress | null;
  bridge_diagnostic?: ModelBridgeDiagnostic | null;
  stop_after_current: boolean;
  created_at: number;
  created_at_iso: string | null;
  updated_at: number;
  updated_at_iso: string | null;
  iterations: ContinuousRunIteration[];
  wave_attempts?: WaveAttempt[];
}

export interface ContinuousRunsPayload {
  active_campaign_id: string | null;
  active_campaign_ids?: string[];
  queued_campaign_ids?: string[];
  max_concurrent_runs?: number;
  blocker?: { code: string; message: string };
  campaigns: ContinuousRunCampaign[];
}

export interface KernelProfile {
  profiler_tier: 'tier3a_nsys' | 'tier3a_cuda_events' | 'tier3b_ncu';
  achieved_gbps: number | null;
  bottleneck_class: string;
  top_kernels: { name: string; op_type: string; pct_of_decode: number }[];
  recommended_cc_targets: { cc_id: string; slot: string }[];
  provenance?: { target_profile?: string | null; dram_source?: string };
  source?: string | null;
  recorded_at?: string | null;
}

export interface CompiledTaskGraphNode {
  node_id: string;
  kind: string;
  title: string;
  state: string;
  depends_on: string[];
  node_contract?: string | null;
}

export interface ActiveTaskGraphPayload {
  source: 'planner_handoff' | 'planner_service' | 'scheduler_store' | string;
  plan_id: string;
  task_id: string;
  intent_run_id?: string | null;
  schema: string;
  tlc_verified?: boolean | null;
  node_count: number;
  nodes: CompiledTaskGraphNode[];
  updated_at?: number | null;
  updated_at_iso?: string | null;
}

export interface ActiveContractFileRef {
  name: string;
  role: string;
  size_bytes?: number | null;
  wave_id?: string | null;
}

export interface ActiveContractPayload {
  source: 'intent_service' | 'planner_handoff' | 'cdr_wave' | string;
  intent_id: string;
  task_id: string;
  wave_id?: string | null;
  filename: string;
  schema: string;
  content?: string | null;
  files: ActiveContractFileRef[];
}

export interface RemoteLabConfig {
  lab_url: string;
  has_token: boolean;
  model_endpoint: string;
  review_model: string;
}

export type ModelProviderId = 'codex' | 'gemini' | 'agy';

export function isModelProviderId(value: unknown): value is ModelProviderId {
  return value === 'codex' || value === 'gemini' || value === 'agy';
}

export function normalizeModelProviderId(value: unknown): ModelProviderId | null {
  if (typeof value !== 'string') return null;
  const normalized = value.trim().toLowerCase();
  return isModelProviderId(normalized) ? normalized : null;
}

export interface ModelProviderStatus {
  provider: ModelProviderId;
  display_name: string;
  enabled: boolean;
  oauth_enabled?: boolean;
  installed: boolean;
  cli_version: string | null;
  state: 'ready' | 'signing_in' | 'signed_out' | 'cli_missing' | 'unavailable' | string;
  auth_mode: 'oauth' | 'api_key' | 'vertex' | 'bridge' | 'none' | string;
  auth_source?: string;
  logged_in: boolean;
  account_hint: string | null;
  key_hint: string | null;
  login_attempt_id: string | null;
  auth_url: string | null;
  user_code?: string | null;
  error: string | null;
  quota_status: 'ok' | 'depleted' | 'unknown' | string;
  models: string[];
  owned_by_bridge?: boolean;
}

export interface ModelPoolModelEntry {
  id: string;
  provider: ModelProviderId;
  ready: boolean;
  state: string;
}

export interface ModelPoolRoutingConfig {
  default_provider: ModelProviderId;
  default_model: string;
  failover_enabled: boolean;
  role_models: Record<string, string>;
  gemini_models: string[];
  codex_models: string[];
  agy_models?: string[];
}

export interface ModelProvidersSnapshot {
  schema: string;
  providers: Partial<Record<ModelProviderId, ModelProviderStatus>>;
  models: ModelPoolModelEntry[];
  routing: ModelPoolRoutingConfig;
  summary: {
    ready_count: number;
    total_count: number;
    active_default_provider: ModelProviderId;
    active_default_model: string;
    failover_enabled: boolean;
  };
}

export interface ModelProviderActionResult {
  ok: boolean;
  status: number;
  provider?: ModelProviderId;
  providerStatus?: Partial<ModelProviderStatus>;
  detail?: string;
  readOnly?: boolean;
}

export interface ModelProviderTestResult {
  ok: boolean;
  provider: ModelProviderId;
  model: string;
  latency_ms?: number;
  auth_mode?: string;
  reply_preview?: string | null;
  error_code?: string | null;
  detail?: string | null;
  remediation?: string | null;
  readOnly?: boolean;
}

export interface RemoteLabTestResult {
  ok: boolean;
  reachable?: boolean;
  auth_ok?: boolean;
  status: 'connected' | 'auth_failed' | 'unreachable' | 'invalid_url' | 'read_only' | string;
  summary?: string;
  error?: string;
  http_status?: number | null;
  targets_count?: number;
  hardware?: string[];
  latency_ms?: number;
  model_endpoint_status?: {
    ok: boolean;
    status: string;
    summary?: string;
    error?: string;
  } | null;
}

interface CockpitSchedulerRun extends Record<string, unknown> {
  last_evidence_rejection?: {
    observed_at: string;
    node_id: string;
    output: string;
    unlinked_ids: string[];
    stale_ids: string[];
    parent_observations: Record<string, string>;
    omitted_count: number;
  };
  graph_nodes?: CompiledTaskGraphNode[];
  graph_schema?: string;
  graph_node_count?: number;
}

export interface CockpitSnapshot {
  schema: string;
  generated_at: number;
  generated_at_iso: string | null;
  kpi: {
    ie_per_hour: {
      window_1h: IeWindowStats;
      window_24h: IeWindowStats;
      total: {
        delivered_count: number;
        reported_count: number;
        valid_count: number;
        winning_count: number;
      };
      multi_delivery_runs: number;
    };
    factory: {
      status: CapabilityStatus;
      active_intents: number;
      active_plans: number;
      active_schedulers: number;
      total_runs: number;
      delivery_count: number;
      sealed_release_count: number;
      tlc_pass_rate: number | null;
    };
    lab: {
      status: CapabilityStatus;
      queue_depth: number;
      running_count: number;
      reported_valid_count: number;
      online_devices: number;
      diagnosis_requests: number;
    };
    rsi: {
      status: CapabilityStatus;
      autonomy_level: string;
      mode: string;
      started?: boolean;
      phase?: string;
      active_wave_id?: string | null;
      baseline_tok_s?: number | null;
      champion_node_id?: string | null;
      champion_tok_s?: number | null;
      l3_pass_count?: number;
      tactic_count?: number;
      unacked_commands?: number;
      pending_approvals: number;
      codex_tokens_remaining: number | null;
      diagnosis_count: number;
    };
  };
  live_benchmark: LiveBenchmarkPayload;
  gain_attribution?: GainAttributionPayload | null;
  loops: {
    factory: {
      status: CapabilityStatus;
      source: string;
      degraded_reason: string | null;
      summary: Record<string, unknown>;
      intents: Record<string, unknown>[];
      plans: Record<string, unknown>[];
      scheduler_runs: CockpitSchedulerRun[];
      active_graph?: ActiveTaskGraphPayload | null;
      active_contract?: ActiveContractPayload | null;
    };
    lab: {
      status: CapabilityStatus;
      source: string;
      degraded_reason: string | null;
      summary: Record<string, unknown>;
      health?: Record<string, unknown>;
      gateway_capabilities?: LabGatewayCapabilities;
      targets?: LabTargetSummary[];
      queue?: {
        deliveries?: Array<Record<string, unknown>>;
        unavailable_targets?: string[];
        devices?: LabDevice[];
        shared_pending?: number;
        unavailable_reason?: string;
      };
      measurement_index?: LabMeasurementIndexSummary;
      requests: LabRequestSummary[];
    };
    rsi: {
      status: CapabilityStatus;
      source: string;
      degraded_reason: string | null;
      operator_configured: boolean;
      summary: Record<string, unknown>;
      report_handoffs?: Record<string, unknown>[];
      diagnoses?: Record<string, unknown>[];
      scorecards?: Record<string, unknown>[];
      tactics?: Record<string, unknown>[];
      receipts?: Record<string, unknown>[];
      blackboard?: Record<string, unknown> | null;
      gain_attribution?: GainAttributionPayload | null;
      raw_status?: Record<string, unknown> | null;
    };
  };
  connections: CockpitConnection[];
  backend_seams?: BackendSeamDescriptor[];
  deliveries: CockpitDelivery[];
  lineages: CockpitLineage[];
  slots: CockpitSlot[];
  cdr_waves?: CdrWavesPayload;
  continuous_runs?: ContinuousRunsPayload;
  kernel_profile?: KernelProfile;
  deployment?: CockpitDeploymentInfo | null;
  model_providers?: ModelProvidersSnapshot | null;
}

function apiUrl(path: string): string {
  const base = getApiBase();
  return `${base}${path}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function hasRecords(value: unknown, keys: string[]): value is Record<string, Record<string, unknown>> {
  return isRecord(value) && keys.every((key) => isRecord(value[key]));
}

function recordList(value: unknown): value is Array<Record<string, unknown>> {
  return Array.isArray(value) && value.every(isRecord);
}

type Check = (value: unknown) => boolean;
// Optional properties of these payloads still need a check before they can reach JSX.
type FieldChecks<T> = Record<keyof T, Check>;

const string: Check = (value) => typeof value === 'string';
const number: Check = (value) => typeof value === 'number' && Number.isFinite(value);
const boolean: Check = (value) => typeof value === 'boolean';
const rowIndex: Check = (value) => typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
const positive: Check = (value) => typeof value === 'number' && Number.isFinite(value) && value > 0;
const scalar: Check = (value) => string(value) || number(value) || boolean(value);
const gpu: Check = (value) => number(value) || string(value);
const nullable = (check: Check): Check => (value) => value === null || check(value);
const optional = (check: Check): Check => (value) => value === undefined || check(value);
const list = (check: Check): Check => (value) => Array.isArray(value) && value.every(check);
const fields = (checks: Record<string, Check>): Check => (value) =>
  isRecord(value) && Object.entries(checks).every(([key, check]) => check(value[key]));
const optionalText = optional(nullable(string));
const dateText: Check = (value) => typeof value === 'string' && Number.isFinite(Date.parse(value));

const labDevice = fields({
  target_id: string,
  profile: nullable(string),
  gpu_uuid: nullable(string),
  observed_at: nullable(dateText),
  free_vram_bytes: nullable(rowIndex),
  available_unified_bytes: optional(nullable(rowIndex)),
  state: (value) => ['idle', 'busy', 'stale', 'offline', 'unavailable', 'disabled'].some((state) => state === value),
  lease_owner: nullable(string),
  queue_depth: rowIndex,
} satisfies FieldChecks<LabDevice>);

const provenance = fields({
  kind: (value) => ['live_measured', 'historical_measured', 'modeled', 'unavailable'].some((kind) => kind === value),
  row: optional(nullable(rowIndex)),
  receipt: optional(string),
  recorded_at: optional(nullable(string)),
  timing_source: optional(nullable(string)),
  boundary: optional(nullable(string)),
  unit: optional(string),
  statistic: optional(nullable(string)),
  aggregation: optional(nullable(string)),
  workload: optional(nullable(string)),
  request: optional(nullable(string)),
  report_pointer: optional(nullable(string)),
  report_sha256: optional(nullable(string)),
  reason: optional(string),
  target_profile: optional(nullable(string)),
  model: optional(nullable(string)),
  target_id: optional(nullable(string)),
});
const dimension = fields({
  measured: boolean, raw_display: string, raw_value: nullable(scalar),
  pct: nullable(number), delta: nullable(string), guard_failed: boolean,
  provenance: optional(provenance),
} satisfies FieldChecks<BenchmarkDimensionScore>);
const dimensions = fields({ decode: dimension, ttft: dimension, mem: dimension, quality: dimension, p99: dimension });
const kernelTiming = {
  name: string,
  pct_of_decode: number,
  us_per_tok: optional(positive),
} satisfies FieldChecks<KernelProfileSummary['top_kernels'][number]>;
const kernelSummary = fields({
  status: string, counters: string,
  counter_reason: optionalText, timing_reason: optionalText, source: optionalText,
  context: fields({ candidate_id: string, target_profile: string, gpu_uuid: string, parent_sha256: string }),
  measured_ai_ratio: nullable(number), achieved_bw_gb_s: nullable(number), launches_per_tok: nullable(number),
  top_kernels: list(fields(kernelTiming)),
} satisfies FieldChecks<KernelProfileSummary>);
const optionalNum = optional(nullable(number));
const benchmarkPoint = fields({
  cycle: positive, dimensions, generation_label: string, tag: string, status: string, measured: boolean,
  delivery_id: optionalText, task_id: optionalText, run_id: optionalText, plan_id: optionalText,
  intent_run_id: optionalText, release_digest: optionalText, lab_request_id: optionalText, report_sha256: optionalText,
  composite_pct: nullable(number), headroom_pct: nullable(number), delta_pct: nullable(number),
  target_profile: optionalText, model: optionalText, target_id: optionalText, lab_state: optionalText,
  timestamp: optional(nullable(number)), direction: optional(string), guard_passed: optional(boolean),
  timestamp_iso: nullable(string), driver: fields({ loop: string, label: string }),
  rsi_driver: nullable(fields({ diagnosis_key: string, summary: string })),
  kernel_profile: optional(kernelSummary),
  node_id: optionalText, parent_id: optionalText, wave_id: optionalText, capsule_id: optionalText,
  l3_verdict: optionalText, is_champion: optional(boolean),
  decode_tok_s: optionalNum, prefill_tok_s: optionalNum, baseline_tok_s: optionalNum, speedup_ratio: optionalNum,
  ttft_ms: optionalNum, tpot_ms: optionalNum, peak_mem_mib: optionalNum,
  gsm8k_accuracy: optionalNum, gsm8k_drop_pp: optionalNum, gsm8k_cases: optionalNum,
  ci_low_pp: optionalNum, ci_high_pp: optionalNum, ppl: optionalNum, ppl_ratio: optionalNum,
  diff_sha256: optionalText, binary_sha256: optionalText, receipt_sha256: optionalText,
} satisfies FieldChecks<LiveBenchmarkPoint>);
const stockComparison = fields({ row: rowIndex, candidate_id: string, gpu: nullable(gpu), decode_tok_s: positive, quant: optional(string) });
const candidate = fields({
  id: string, quant: string, source: string, gpu: optional(nullable(gpu)),
  target_profile: optional(string), model: optional(string),
  stack: fields({ C: string, D: string, R: string }),
  decode_tok_s: nullable(number), ttft_ms: nullable(number), vram_peak_mib: nullable(number), speedup_x: nullable(number),
  tier1_decode_tok_s: optional(number),
  ci95: nullable((value) => Array.isArray(value) && value.length === 2 && value.every(number)),
  comparison_baseline: nullable(string), comparison_text: string,
  control: boolean, evaluated: boolean, parity: nullable(boolean),
  l3_verdict: optionalText, gsm8k_accuracy: optionalNum, gsm8k_drop_pp: optionalNum, ppl: optionalNum,
  stage1: nullable(boolean),
  screen_status: optional(string), screen_ok: optional(nullable(boolean)),
  eligible: boolean, is_pareto: boolean,
  benchmark_provenance: optional(provenance), ttft_provenance: optional(provenance),
  stock_comparison: optional(nullable(stockComparison)), kernel_profile: optional(kernelSummary),
} satisfies FieldChecks<CdrWaveCandidate>);
const artifact = fields({ name: string, kind: string, label: string, scope: optional(string) });
const dimensionShapeValue = (value: unknown): boolean =>
  string(value) ||
  (isRecord(value) &&
    number(value.C) &&
    number(value.D) &&
    number(value.R));
const waveDisplay = {
  wave_id: string, label: string, dimension_shape: dimensionShapeValue, target_profile: string, model: string,
  campaign_group: optionalText,
  parent_winner: nullable(string), best_candidate_id: nullable(string), best_quant: nullable(string),
  best_decode_tok_s: nullable(number), best_speedup_x: nullable(number), best_vram_mib: nullable(number),
  stock_baseline_decode: nullable(number), stock_baseline_vram_mib: optional(nullable(number)),
  delta_decode_tok_s: optional(nullable(number)), delta_speedup_x: optional(nullable(number)),
  pareto_vram_gain_mib: optional(nullable(number)), updated_at_iso: nullable(string),
  planned_deliveries: optional(number), cumulative_deliveries: optional(number), evaluated_count: number, pruned_count: number,
  cc_actions: optional(list(fields({ cc: string, version: string, role: string, action: string, detail: optional(string) }))),
  ir_artifacts: optional(list(artifact)), report_artifacts: optional(list(artifact)),
};
const cdrWaves = fields({
  active_profile: nullable(fields({ target_profile: string, model: string, source: string })),
  waves: list(fields({
    ...waveDisplay, files: list(string), total_candidates: number, candidates: list(candidate),
    sweep: optional(fields({
      elapsed_s: positive, wave_elapsed_s: positive, resident: boolean, profiling: boolean, requested: positive,
      measured: number, exact: number, certified: number, report_sha256: string,
    })),
    pruned_decisions: list(fields({ kind: string, candidate_id: string, reason: string })),
  })),
  carryover_progression: list(fields({
    ...waveDisplay, best_decode_tok_s: positive, stock_comparison: optional(nullable(stockComparison)),
  })),
});
const benchmark = fields({
  series: list(benchmarkPoint),
  latest_scorecard: fields({
    dimensions, composite_pct: nullable(number), headroom_pct: nullable(number), delta_pct: nullable(number),
  }),
  roofline: fields({ score_pct: number, label: string, dimension_ceilings: isRecord }),
});
const waveAttempt = fields({
  attempt_id: string,
  campaign_id: string,
  wave_id: string,
  iteration: (value) => rowIndex(value) && value !== 0,
  status: (value) => attemptStatuses.some((status) => value === status),
  stage: (value) => attemptStages.some((stage) => value === stage),
  stage_status: optional((value) => stageStatuses.some((state) => value === state)),
  reason: optional(string),
  error_id: optional(string),
  exit_code: optional(number),
  started_at: optional(number),
  finished_at: optional(number),
  terminal: boolean,
  source: (value) => value === 'recorded' || value === 'archive',
} satisfies FieldChecks<WaveAttempt>);
const deploymentMergedPr: Check = (value) =>
  rowIndex(value) ||
  fields({
    pr: rowIndex,
    sha: optionalText,
  })(value);

const deploymentInfo = fields({
  schema: optionalText,
  release: optionalText,
  port: optional(nullable(rowIndex)),
  base_ref: optionalText,
  base_sha: optionalText,
  tree_sha: optionalText,
  merged_prs: optional(nullable(list(deploymentMergedPr))),
  deployed_at: optionalText,
  dist_source: optionalText,
  host: optionalText,
  read_only: optional(nullable(boolean)),
  source: optionalText,
} satisfies FieldChecks<CockpitDeploymentInfo>);

const continuousRuns = fields({
  active_campaign_id: nullable(string),
  active_campaign_ids: optional(list(string)),
  queued_campaign_ids: optional(list(string)),
  max_concurrent_runs: optional(number),
  campaigns: list(fields({
    campaign_id: string, submitted_by: optionalText, status: string, prompt: optional(string), target_profile: optional(string),
    iterations_k: number, current_iteration: number, attempt_budget: optional(nullable(positive)), created_at: optional(number), updated_at: number,
    iterations: list(fields({ status: string, iteration: number, note: string, best_decode_tok_s: nullable(number) })),
    wave_attempts: optional(list(waveAttempt)),
  })),
});
const kernelProfile = fields({
  achieved_gbps: nullable(number), bottleneck_class: string, profiler_tier: string,
  source: optionalText, recorded_at: optional(nullable(dateText)),
  top_kernels: list(fields({
    ...kernelTiming, op_type: string,
  } satisfies FieldChecks<KernelProfile['top_kernels'][number]>)),
  recommended_cc_targets: list(fields({
    cc_id: string, slot: string,
  } satisfies FieldChecks<KernelProfile['recommended_cc_targets'][number]>)),
  provenance: optional(fields({
    target_profile: optionalText, dram_source: optional(string),
  } satisfies FieldChecks<NonNullable<KernelProfile['provenance']>>)),
} satisfies FieldChecks<KernelProfile>);

function validateSnapshot(value: unknown): CockpitSnapshot {
  if (!isRecord(value) || value.schema !== 'factory.cockpit-snapshot/1'
    || !number(value.generated_at) || !nullable(string)(value.generated_at_iso)
    || !hasRecords(value.kpi, ['factory', 'lab', 'rsi', 'ie_per_hour'])
    || !fields({
      window_1h: fields({ ie_per_hour: number }), window_24h: fields({ ie_per_hour: number }), total: isRecord,
    })(value.kpi.ie_per_hour)
    || !hasRecords(value.loops, ['factory', 'lab', 'rsi'])
    || !fields({
      requests: list(fields({ request_id: string, state: string })),
      targets: optional(list(fields({ target_id: string, profile: optional(nullable(string)), issues: list(string) }))),
      queue: optional(
        fields({
          deliveries: optional(recordList),
          unavailable_targets: optional(list(string)),
          devices: optional(list(labDevice)),
          shared_pending: optional(rowIndex),
          unavailable_reason: optional(string),
        }),
      ),
    })(value.loops.lab)
    || !fields({ intents: recordList, plans: recordList, scheduler_runs: recordList })(value.loops.factory)
    || !fields({
      status: string,
      source: optional(string),
      summary: optional(isRecord),
      report_handoffs: optional(recordList),
      diagnoses: optional(recordList),
      blackboard: optional(nullable(isRecord)),
    })(value.loops.rsi)
    || !['deliveries', 'lineages', 'slots', 'connections'].every((key) => recordList(value[key]))
    || !optional(recordList)(value.backend_seams)
    || !optional(nullable(isRecord))(value.gain_attribution)
    || !benchmark(value.live_benchmark)
    || !optional(cdrWaves)(value.cdr_waves)
    || !optional(continuousRuns)(value.continuous_runs)
    || !optional(kernelProfile)(value.kernel_profile)
    || !optional(nullable(deploymentInfo))(value.deployment)
    || !optional(nullable(isRecord))(value.model_providers)) {
    throw new Error('Invalid Cockpit telemetry snapshot');
  }
  const snap = value as unknown as CockpitSnapshot;
  if (isRecord(value.model_providers)) {
    return {
      ...snap,
      model_providers: normalizeModelProvidersSnapshot(value.model_providers),
    };
  }
  return snap;
}

export function normalizeModelProvidersSnapshot(raw: unknown): ModelProvidersSnapshot {
  const src = isRecord(raw) ? raw : {};
  const rawProviders = isRecord(src.providers) ? src.providers : {};
  const providers: Partial<Record<ModelProviderId, ModelProviderStatus>> = {};
  for (const [key, entry] of Object.entries(rawProviders)) {
    if (!isRecord(entry)) continue;
    const provId = normalizeModelProviderId(entry.provider) ?? normalizeModelProviderId(key);
    if (!provId) continue;
    providers[provId] = {
      ...(entry as unknown as ModelProviderStatus),
      provider: provId,
      models: Array.isArray(entry.models) ? entry.models.filter((m): m is string => typeof m === 'string') : [],
    };
  }

  const rawRouting = isRecord(src.routing) ? src.routing : {};
  const rawSummary = isRecord(src.summary) ? src.summary : {};
  const routingProvider =
    normalizeModelProviderId(rawRouting.default_provider) ??
    normalizeModelProviderId(rawSummary.active_default_provider) ??
    'codex';
  const summaryProvider =
    normalizeModelProviderId(rawSummary.active_default_provider) ??
    routingProvider;

  const rawModels = Array.isArray(src.models) ? src.models : [];
  const models: ModelPoolModelEntry[] = [];
  for (const item of rawModels) {
    if (!isRecord(item) || typeof item.id !== 'string') continue;
    const provId = normalizeModelProviderId(item.provider);
    if (!provId) continue;
    models.push({
      id: item.id,
      provider: provId,
      ready: Boolean(item.ready),
      state: typeof item.state === 'string' ? item.state : 'unknown',
    });
  }

  const stringArray = (val: unknown): string[] =>
    Array.isArray(val) ? val.filter((m): m is string => typeof m === 'string') : [];

  const agyModels = stringArray(rawRouting.agy_models);

  const routing: ModelPoolRoutingConfig = {
    default_provider: routingProvider,
    default_model: typeof rawRouting.default_model === 'string' ? rawRouting.default_model : '',
    failover_enabled: Boolean(rawRouting.failover_enabled),
    role_models: isRecord(rawRouting.role_models)
      ? Object.fromEntries(
          Object.entries(rawRouting.role_models).filter((entry): entry is [string, string] => typeof entry[1] === 'string'),
        )
      : {},
    gemini_models: stringArray(rawRouting.gemini_models),
    codex_models: stringArray(rawRouting.codex_models),
    ...(agyModels.length > 0 ? { agy_models: agyModels } : {}),
  };

  const providerEntries = Object.values(providers).filter((p): p is ModelProviderStatus => Boolean(p));
  const fallbackReady = providerEntries.filter((p) => p.state === 'ready' || p.logged_in).length;
  const fallbackTotal = Math.max(2, providerEntries.length);

  return {
    schema: typeof src.schema === 'string' ? src.schema : 'factory.model-pool/1',
    providers,
    models,
    routing,
    summary: {
      ready_count: typeof rawSummary.ready_count === 'number' && Number.isFinite(rawSummary.ready_count)
        ? rawSummary.ready_count
        : fallbackReady,
      total_count: typeof rawSummary.total_count === 'number' && Number.isFinite(rawSummary.total_count)
        ? rawSummary.total_count
        : fallbackTotal,
      active_default_provider: summaryProvider,
      active_default_model:
        typeof rawSummary.active_default_model === 'string'
          ? rawSummary.active_default_model
          : routing.default_model,
      failover_enabled:
        typeof rawSummary.failover_enabled === 'boolean'
          ? rawSummary.failover_enabled
          : routing.failover_enabled,
    },
  };
}

interface ContinuousRunMutationError {
  ok: false;
  status: number;
  code?: string;
  detail?: string;
  message?: string;
  conflicts?: unknown[];
}

function parseContinuousRunMutationError(
  status: number,
  body: Record<string, unknown>,
): ContinuousRunMutationError {
  const rawDetail = body.detail;
  const rawError = body.error;
  const fallbackStatus = `HTTP ${status}`;
  if (Array.isArray(rawDetail)) {
    const formatted = safeRenderText(rawDetail, '').trim();
    const resolved = formatted || safeRenderText(rawError, fallbackStatus).trim() || fallbackStatus;
    return {
      ok: false,
      status,
      detail: resolved,
      message: formatted || undefined,
    };
  }
  if (isRecord(rawDetail)) {
    const code =
      typeof rawDetail.code === 'string' && rawDetail.code.trim()
        ? rawDetail.code.trim()
        : typeof body.code === 'string' && body.code.trim()
          ? body.code.trim()
          : undefined;
    const conflicts = Array.isArray(rawDetail.conflicts)
      ? rawDetail.conflicts
      : Array.isArray(body.conflicts)
        ? body.conflicts
        : undefined;
    const rawMessage = rawDetail.message ?? rawDetail.summary ?? rawDetail.reason ?? rawDetail.detail ?? body.message;
    const renderedMessage = safeRenderText(rawMessage, '').trim();
    const renderedConflicts = conflicts && conflicts.length > 0 ? safeRenderText(conflicts, '').trim() : '';
    const message = renderedMessage || renderedConflicts || undefined;
    const detail = code || message || safeRenderText(rawError, fallbackStatus).trim() || fallbackStatus;
    return {
      ok: false,
      status,
      code,
      detail,
      message,
      conflicts,
    };
  }
  const code = typeof body.code === 'string' && body.code.trim() ? body.code.trim() : undefined;
  const renderedDetail = safeRenderText(rawDetail ?? rawError, '').trim();
  const renderedBodyMessage = safeRenderText(body.message, '').trim();
  const detail = renderedDetail || renderedBodyMessage || code || fallbackStatus;
  const message =
    renderedBodyMessage ||
    (renderedDetail && renderedDetail !== code ? renderedDetail : undefined);
  return {
    ok: false,
    status,
    code,
    detail,
    message,
  };
}

function extractContinuousRunCampaign(body: unknown): ContinuousRunCampaign | undefined {
  if (!isRecord(body)) return undefined;
  if (isRecord(body.campaign) && typeof body.campaign.campaign_id === 'string') {
    return body.campaign as unknown as ContinuousRunCampaign;
  }
  if (typeof body.campaign_id === 'string') {
    return body as unknown as ContinuousRunCampaign;
  }
  return undefined;
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(apiUrl(path), {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const errBody = (await resp.json()) as { detail?: string; error?: string };
      detail = errBody.detail || errBody.error || detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export interface CcCatalogRoi {
  dispatches: number;
  build_pass_rate: number | null;
  parity_pass_rate: number | null;
  median_tok_s_delta: number | null;
  best_speedup: number | null;
  last_win_wave: string | null;
  recommended_action: 'promote' | 'keep' | 'repair' | 'archive' | string;
}

export interface CcCatalogQualification {
  receipt_id: string | null;
  outcome: string;
  verdict: string;
  release_digest: string;
  recorded_at: string | null;
  parity_summary: {
    verdict?: string;
    training_passed?: number;
    training_total?: number;
    held_out_passed?: number;
    held_out_total?: number;
    fault_controls_passed?: number;
    fault_controls_total?: number;
  } | null;
  source_locator: string | null;
}

export interface CcRsiRepairLink {
  kind: string;
  diagnosis_id: string;
  state: string;
  summary: string;
  target_cc: string;
  patch_receipt: string | null;
}

export interface CcCatalogEntry {
  id: string;
  dir_name: string;
  version: string;
  root_kind: 'ccs' | 'capability_capsules' | 'store_ccv2' | string;
  is_symlink_bridge: boolean;
  status: 'active' | 'archived' | 'under_repair' | 'experimental' | string;
  profile_bindings: string[];
  sealed_sha256: string;
  capabilities: string[];
  description: string;
  has_checker: boolean;
  has_method: boolean;
  has_run_py: boolean;
  roi: CcCatalogRoi;
  qualification: CcCatalogQualification;
  rsi_repair: CcRsiRepairLink | null;
}

export interface CcExternalRepoPreset {
  id: string;
  label: string;
  locator: string;
  license: string;
  file: string;
  cc_id: string;
  target: string;
  version: string;
  symbol: string;
  profile_bindings: string[];
  changes: string;
  preserves: string;
  operations: Record<string, string>;
  reference_programs: Record<string, unknown>;
  training: Array<Record<string, unknown>>;
  held_out: Array<Record<string, unknown>>;
}

export interface CdrSlotSummary {
  dimension: string;
  slot_id?: string;
  name?: string;
  option_count?: number;
  options: Array<string | { name: string; patch_count?: number }>;
}

export interface CdrFunnelRejectionSample {
  combo_id?: string;
  stage?: string;
  reason?: string;
  choices?: Record<string, string>;
}

export interface CdrFunnelSummary {
  patch_count?: number | null;
  raw_total: number;
  rejected_traits: number | null;
  after_traits: number | null;
  rejected_ledger: number | null;
  rejected_memory: number | null;
  after_ledger: number | null;
  rejected_scorer: number | null;
  selected_top_k: number;
  unique_source_builds: number;
  rejection_samples: CdrFunnelRejectionSample[];
}

export interface CdrMatrixRow {
  combo_id: string;
  choices: Record<string, string>;
  source_key?: string | null;
  predicted_tok_s?: number | null;
  actual_tok_s?: number | null;
  speedup_x?: number | null;
  parity?: boolean | null;
  status?: string;
}

export interface CdrEffectivenessSummary {
  measured_count: number;
  spearman_rho: number | null;
  mae_tok_s: number | null;
  top_3_hit: boolean | null;
  unique_builds: number;
  delivered_combos: number;
  compile_dedup_ratio: number;
  filtered_out_combos: number;
  winner_combo_id?: string | null;
  winner_actual_tok_s?: number | null;
}

export interface WaveCdrReportPayload {
  schema?: string;
  source: 'cdr_report' | 'wave_fallback';
  wave_id: string;
  target_profile?: string;
  status?: string;
  deliveries_budget: number;
  dimension_shape?: string | { C: number; D: number; R: number };
  disjoint_globs_verified?: boolean | null;
  slots: CdrSlotSummary[];
  funnel: CdrFunnelSummary;
  matrix: CdrMatrixRow[];
  effectiveness: CdrEffectivenessSummary;
  heatmap?: {
    schema?: string;
    wave_id?: string;
    cells?: Array<{
      combo_id: string;
      choices: Record<string, string>;
      predicted_tok_s?: number | null;
      actual_tok_s?: number | null;
      parity?: boolean | null;
      status?: string;
    }>;
  };
}

export interface CcIngestPreviewPayload {
  schema: string;
  ok: boolean;
  receipt_id: string;
  job_id: string | null;
  task_id: string;
  outcome: string;
  cc_id: string;
  target: string;
  version: string;
  profile_bindings: string[];
  changes: string;
  operations: Record<string, string>;
  sealed_sha256: string;
  qualification_id: string | null;
  qualification_verdict: string | null;
  parity_summary: {
    verdict?: string;
    training_passed: number;
    training_total: number;
    held_out_passed: number;
    held_out_total: number;
    fault_controls_passed: number;
    fault_controls_total: number;
  };
  source_provenance: Record<string, unknown>;
  manifest: Record<string, unknown> | null;
  bundle_files: string[];
  reasons: string[];
  preview_only: boolean;
  recorded_at: string;
}

export interface CcFactoryCatalogPayload {
  schema: string;
  generated_at_iso: string;
  operator_enabled: boolean;
  summary: {
    total_count: number;
    active_count: number;
    archived_count: number;
    under_repair_count: number;
    experimental_count: number;
    qualified_receipt_count: number;
    rsi_repair_link_count: number;
  };
  entries: CcCatalogEntry[];
  receipts: CcIngestPreviewPayload[];
  presets: CcExternalRepoPreset[];
}

export interface GgufInspectionSummary {
  path?: string;
  size_bytes?: number;
  size_gb?: number;
  gguf_version?: number | null;
  tensor_count?: number;
  gguf_architecture?: string | null;
  gguf_name?: string | null;
  expert_count?: number | null;
  is_moe: boolean;
  is_hybrid?: boolean;
  architecture?: string;
  expert_patterns?: string[];
  groups?: {
    routed_moe_experts: number;
    dense_ffn: number;
    sensitive_core: number;
    other: number;
  };
  detected_quant?: string;
  estimated_vram_gb?: number | null;
  inspector?: string;
}

export interface CockpitModelPack {
  pack_id: string;
  label: string;
  quant: string;
  target_profile: string;
  compatible_targets: string[];
  size_gb?: number | null;
  vram_gb?: number | null;
  verification_status: string;
  staged_locally?: boolean;
  filename?: string | null;
  hf_repo?: string | null;
  gguf_inspection?: GgufInspectionSummary | null;
  source: string;
}

export interface CockpitModelEntry {
  model_id: string;
  label: string;
  architecture: 'dense' | 'moe' | 'hybrid' | 'hybrid-moe' | string;
  source: string;
  hf_repo?: string | null;
  vram_gb?: number | null;
  compatible_targets: string[];
  packs: CockpitModelPack[];
}

export interface CockpitTargetCatalogEntry {
  target_profile: string;
  label: string;
  short_name?: string;
  hardware_id?: string | null;
  physical_target?: string;
  vram_cap_gb?: number | null;
  peak_bandwidth_gbs?: number | null;
  aliases?: string[];
}

export interface CockpitModelCatalogPayload {
  schema: string;
  generated_at_iso: string;
  targets: CockpitTargetCatalogEntry[];
  models: CockpitModelEntry[];
}

export interface RegisterModelPayload {
  local_path?: string;
  hf_repo?: string;
  label?: string;
  model_id?: string;
  pack_id?: string;
  quant?: string;
  architecture?: string;
  vram_gb?: number;
  compatible_targets?: string[];
}

export const cockpitApi = {
  getSnapshot(signal?: AbortSignal): Promise<CockpitSnapshot> {
    return fetchJson<unknown>('/api/factory/cockpit/snapshot', { signal }).then(validateSnapshot);
  },

  getLineage(refId: string, signal?: AbortSignal): Promise<CockpitLineage> {
    return fetchJson<CockpitLineage>(`/api/factory/cockpit/lineage/${encodeURIComponent(refId)}`, { signal });
  },

  getSlots(signal?: AbortSignal): Promise<{ schema: string; slots: CockpitSlot[] }> {
    return fetchJson<{ schema: string; slots: CockpitSlot[] }>('/api/factory/cockpit/slots', { signal });
  },

  getLabRequests(
    optionsOrSignal?: AbortSignal | GetLabRequestsOptions,
  ): Promise<CockpitSnapshot['loops']['lab']> {
    const isSignal =
      optionsOrSignal != null &&
      typeof optionsOrSignal === 'object' &&
      'aborted' in optionsOrSignal;
    const options: GetLabRequestsOptions | undefined = isSignal
      ? { signal: optionsOrSignal }
      : optionsOrSignal;
    const path = buildLabRequestsPath(options);
    return fetchJson<CockpitSnapshot['loops']['lab']>(path, { signal: options?.signal });
  },

  getLabRequestDetail(reqId: string, signal?: AbortSignal): Promise<LabRequestDetail> {
    return fetchJson<LabRequestDetail>(`/api/factory/cockpit/lab/requests/${encodeURIComponent(reqId)}`, { signal });
  },

  exportLabCustody(reqId: string): Promise<CustodyExportResult> {
    return fetchJson<CustodyExportResult>(
      `/api/factory/cockpit/lab/requests/${encodeURIComponent(reqId)}/export-custody`,
      { method: 'POST' },
    );
  },

  custodyDownloadUrl(downloadUrl: string | null | undefined): string {
    const clean = typeof downloadUrl === 'string' ? downloadUrl.trim() : '';
    if (!clean) return '#';
    if (clean.startsWith('http://') || clean.startsWith('https://')) {
      return clean;
    }
    return apiUrl(clean);
  },

  async invokeSlot(slotId: string, payload: Record<string, unknown> = {}): Promise<SlotInvokeResponse> {
    const resp = await fetch(apiUrl(`/api/factory/cockpit/slots/${encodeURIComponent(slotId)}/invoke`), {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    });
    const body = (await resp.json().catch(() => ({}))) as SlotInvokeResponse & { detail?: string; error?: string };
    if (resp.ok || resp.status === 501) {
      return body;
    }
    throw new Error(body.detail || body.error || `HTTP ${resp.status}`);
  },

  getContinuousRuns(signal?: AbortSignal): Promise<ContinuousRunsPayload> {
    return fetchJson<ContinuousRunsPayload>('/api/factory/cockpit/continuous-runs', { signal });
  },

  async startContinuousRun(payload: {
    prompt: string;
    target_profile: string;
    iterations_k: number;
    deliveries_per_run: number;
    attempt_budget?: number;
    dimension_shape: string | { C: number; D: number; R: number };
    carry_over_best: boolean;
    initial_parent_winner?: string | null;
    profile_tier?: 'auto' | 'tier3a' | 'tier3b';
    bluezone_resident?: boolean;
    finalists?: 1 | 3;
    weight_quant?: WeightQuantOption;
    kv_cache?: 'f16' | 'q8_0' | 'q4_0';
    model_id?: string;
    pack_id?: string;
    model_path?: string;
    submitted_by?: string;
  }, freshBluezone = false): Promise<{
    ok: boolean;
    status: number;
    campaign?: ContinuousRunCampaign;
    code?: string;
    detail?: string;
    message?: string;
    conflicts?: unknown[];
  }> {
    const path = '/api/factory/cockpit/continuous-runs';
    const resp = await fetch(apiUrl(freshBluezone ? `${path}/fresh-bluezone` : path), {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    });
    const rawBody: unknown = await resp.json().catch(() => ({}));
    const body = isRecord(rawBody) ? rawBody : {};
    if (resp.ok) {
      return { ok: true, status: resp.status, campaign: extractContinuousRunCampaign(body) };
    }
    return parseContinuousRunMutationError(resp.status, body);
  },

  async stopContinuousRun(
    campaignId: string,
  ): Promise<{
    ok: boolean;
    status: number;
    campaign?: ContinuousRunCampaign;
    code?: string;
    detail?: string;
    message?: string;
    conflicts?: unknown[];
  }> {
    const resp = await fetch(
      apiUrl(`/api/factory/cockpit/continuous-runs/${encodeURIComponent(campaignId)}/stop`),
      {
        method: 'POST',
        headers: { Accept: 'application/json' },
      },
    );
    const rawBody: unknown = await resp.json().catch(() => ({}));
    const body = isRecord(rawBody) ? rawBody : {};
    if (resp.ok) {
      return { ok: true, status: resp.status, campaign: extractContinuousRunCampaign(body) };
    }
    return parseContinuousRunMutationError(resp.status, body);
  },

  async stopContinuousRunAfterCurrent(
    campaignId: string,
  ): Promise<{
    ok: boolean;
    status: number;
    campaign?: ContinuousRunCampaign;
    code?: string;
    detail?: string;
    message?: string;
    conflicts?: unknown[];
  }> {
    const resp = await fetch(
      apiUrl(`/api/factory/cockpit/continuous-runs/${encodeURIComponent(campaignId)}/stop-after-current`),
      {
        method: 'POST',
        headers: { Accept: 'application/json' },
      },
    );
    const rawBody: unknown = await resp.json().catch(() => ({}));
    const body = isRecord(rawBody) ? rawBody : {};
    if (resp.ok) {
      return { ok: true, status: resp.status, campaign: extractContinuousRunCampaign(body) };
    }
    return parseContinuousRunMutationError(resp.status, body);
  },

  waveArtifactUrl(waveId: string, filename: string, row?: number | null): string {
    const query = row == null ? '' : `?row=${row}`;
    return apiUrl(`/api/factory/cockpit/waves/${encodeURIComponent(waveId)}/artifact/${encodeURIComponent(filename)}${query}`);
  },

  async fetchWaveArtifactText(waveId: string, filename: string): Promise<string> {
    const resp = await fetch(this.waveArtifactUrl(waveId, filename));
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    return await resp.text();
  },

  async getWaveCdrReport(waveId: string, signal?: AbortSignal): Promise<WaveCdrReportPayload> {
    return fetchJson<WaveCdrReportPayload>(`/api/factory/cockpit/waves/${encodeURIComponent(waveId)}/cdr`, { signal });
  },

  async getCcFactoryCatalog(signal?: AbortSignal): Promise<CcFactoryCatalogPayload> {
    return fetchJson<CcFactoryCatalogPayload>('/api/factory/cockpit/cc-factory/catalog', { signal });
  },

  async getModels(signal?: AbortSignal): Promise<CockpitModelCatalogPayload> {
    return fetchJson<CockpitModelCatalogPayload>('/api/factory/cockpit/models', { signal });
  },

  async registerModel(
    payload: RegisterModelPayload,
  ): Promise<{
    ok: boolean;
    status: number;
    entry?: Record<string, unknown> & { model_id?: string; pack_id?: string; label?: string; architecture?: string; gguf_inspection?: GgufInspectionSummary | null };
    catalog?: CockpitModelCatalogPayload;
    detail?: string;
  }> {
    const resp = await fetch(apiUrl('/api/factory/cockpit/models/register'), {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    });
    const body = (await resp.json().catch(() => ({}))) as {
      ok?: boolean;
      entry?: Record<string, unknown> & { model_id?: string; pack_id?: string; label?: string; architecture?: string; gguf_inspection?: GgufInspectionSummary | null };
      catalog?: CockpitModelCatalogPayload;
      detail?: unknown;
      error?: unknown;
    };
    if (resp.ok) {
      return { ok: true, status: resp.status, entry: body.entry, catalog: body.catalog };
    }
    return {
      ok: false,
      status: resp.status,
      detail: safeRenderText(body.detail ?? body.error, `HTTP ${resp.status}`) || `HTTP ${resp.status}`,
    };
  },

  async ingestExternalCcRecipe(
    payload: Record<string, unknown>,
  ): Promise<{ ok: boolean; status: number; preview?: CcIngestPreviewPayload; detail?: string }> {
    const resp = await fetch(apiUrl('/api/factory/cockpit/cc-factory/ingest'), {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    });
    const body = (await resp.json().catch(() => ({}))) as CcIngestPreviewPayload & { detail?: unknown; error?: unknown };
    if (resp.ok) {
      return { ok: true, status: resp.status, preview: body };
    }
    return {
      ok: false,
      status: resp.status,
      detail: safeRenderText(body.detail ?? body.error, `HTTP ${resp.status}`) || `HTTP ${resp.status}`,
    };
  },

  async getRemoteLabConfig(): Promise<RemoteLabConfig> {
    return fetchJson<RemoteLabConfig>('/api/factory/cockpit/remote-lab/config');
  },

  async testRemoteLabConnection(payload: {
    lab_url: string;
    token?: string;
    model_endpoint?: string;
  }): Promise<RemoteLabTestResult> {
    try {
      const resp = await fetch(apiUrl('/api/factory/cockpit/remote-lab/test'), {
        method: 'POST',
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload),
      });
      const body = (await resp.json().catch(() => ({}))) as RemoteLabTestResult & { detail?: unknown };
      if (resp.status === 401 || resp.status === 403) {
        return {
          ok: false,
          reachable: false,
          auth_ok: false,
          status: 'read_only',
          error:
            safeRenderText(body.detail, '') ||
            'Connection testing is disabled on read-only preview ports. Open the operator Cockpit (--allow-writes) to connect a remote Lab.',
        };
      }
      if (!resp.ok) {
        return {
          ok: false,
          reachable: false,
          auth_ok: false,
          status: 'unreachable',
          error:
            safeRenderText(body.error ?? body.detail, '') ||
            `Connection test failed (HTTP ${resp.status}).`,
        };
      }
      return {
        ...body,
        summary: body.summary != null ? safeRenderText(body.summary, '') : body.summary,
        error: body.error != null ? safeRenderText(body.error, '') : body.error,
        model_endpoint_status: body.model_endpoint_status
          ? {
              ...body.model_endpoint_status,
              summary:
                body.model_endpoint_status.summary != null
                  ? safeRenderText(body.model_endpoint_status.summary, '')
                  : body.model_endpoint_status.summary,
              error:
                body.model_endpoint_status.error != null
                  ? safeRenderText(body.model_endpoint_status.error, '')
                  : body.model_endpoint_status.error,
            }
          : body.model_endpoint_status,
      };
    } catch {
      return {
        ok: false,
        reachable: false,
        auth_ok: false,
        status: 'unreachable',
        error: 'Could not reach the local Cockpit server to run the connection test.',
      };
    }
  },

  async saveRemoteLabConfig(payload: {
    lab_url: string;
    token?: string;
    model_endpoint?: string;
  }): Promise<{ ok: boolean; status: number; config?: RemoteLabConfig; detail?: string }> {
    try {
      const resp = await fetch(apiUrl('/api/factory/cockpit/remote-lab/config'), {
        method: 'POST',
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload),
      });
      const body = (await resp.json().catch(() => ({}))) as { ok?: boolean; config?: RemoteLabConfig; detail?: unknown };
      if (resp.ok) {
        return { ok: true, status: resp.status, config: body.config };
      }
      return {
        ok: false,
        status: resp.status,
        detail: safeRenderText(body.detail, '') || `Could not save Lab connection (HTTP ${resp.status}).`,
      };
    } catch {
      return {
        ok: false,
        status: 0,
        detail: 'Could not reach the local Cockpit server to save settings.',
      };
    }
  },

  async getModelProviders(signal?: AbortSignal): Promise<ModelProvidersSnapshot> {
    return fetchJson<unknown>('/api/factory/cockpit/model-providers', { signal }).then(
      normalizeModelProvidersSnapshot,
    );
  },

  async loginModelProvider(provider: ModelProviderId): Promise<ModelProviderActionResult> {
    try {
      const resp = await fetch(apiUrl(`/api/factory/cockpit/model-providers/${provider}/login`), {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: '{}',
      });
      const body = (await resp.json().catch(() => ({}))) as {
        ok?: boolean;
        status?: Partial<ModelProviderStatus>;
        detail?: unknown;
      };
      if (resp.status === 401 || resp.status === 403) {
        return {
          ok: false,
          status: resp.status,
          readOnly: true,
          detail:
            safeRenderText(body.detail, '') ||
            'Account sign-in is disabled on read-only preview ports. Open the writable operator Cockpit to sign in.',
        };
      }
      if (!resp.ok) {
        return {
          ok: false,
          status: resp.status,
          detail: safeRenderText(body.detail, '') || `Could not start ${provider} sign-in (HTTP ${resp.status}).`,
        };
      }
      return { ok: true, status: resp.status, provider, providerStatus: body.status };
    } catch {
      return { ok: false, status: 0, detail: 'Could not reach the Cockpit server to start sign-in.' };
    }
  },

  async completeModelProviderLogin(
    provider: ModelProviderId,
    payload: { code: string; login_attempt_id?: string | null },
  ): Promise<ModelProviderActionResult> {
    try {
      const resp = await fetch(apiUrl(`/api/factory/cockpit/model-providers/${provider}/complete`), {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const body = (await resp.json().catch(() => ({}))) as {
        ok?: boolean;
        status?: Partial<ModelProviderStatus>;
        detail?: unknown;
      };
      if (resp.status === 401 || resp.status === 403) {
        return { ok: false, status: resp.status, readOnly: true, detail: safeRenderText(body.detail, '') || 'Read-only Cockpit cannot save credentials.' };
      }
      if (!resp.ok) {
        return { ok: false, status: resp.status, detail: safeRenderText(body.detail, '') || `Could not finish sign-in (HTTP ${resp.status}).` };
      }
      return { ok: true, status: resp.status, provider, providerStatus: body.status };
    } catch {
      return { ok: false, status: 0, detail: 'Could not reach the Cockpit server to finish sign-in.' };
    }
  },

  async cancelModelProviderLogin(
    provider: ModelProviderId,
    loginAttemptId?: string | null,
  ): Promise<ModelProviderActionResult> {
    try {
      const resp = await fetch(apiUrl(`/api/factory/cockpit/model-providers/${provider}/cancel`), {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: JSON.stringify(loginAttemptId ? { login_attempt_id: loginAttemptId } : {}),
      });
      const body = (await resp.json().catch(() => ({}))) as { status?: Partial<ModelProviderStatus>; detail?: unknown };
      if (!resp.ok) {
        return { ok: false, status: resp.status, readOnly: resp.status === 403, detail: safeRenderText(body.detail, '') || `Cancel failed (HTTP ${resp.status}).` };
      }
      return { ok: true, status: resp.status, provider, providerStatus: body.status };
    } catch {
      return { ok: false, status: 0, detail: 'Could not reach the Cockpit server.' };
    }
  },

  async logoutModelProvider(provider: ModelProviderId): Promise<ModelProviderActionResult> {
    try {
      const resp = await fetch(apiUrl(`/api/factory/cockpit/model-providers/${provider}/logout`), {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: '{}',
      });
      const body = (await resp.json().catch(() => ({}))) as { status?: Partial<ModelProviderStatus>; detail?: unknown };
      if (!resp.ok) {
        return { ok: false, status: resp.status, readOnly: resp.status === 403, detail: safeRenderText(body.detail, '') || `Sign out failed (HTTP ${resp.status}).` };
      }
      return { ok: true, status: resp.status, provider, providerStatus: body.status };
    } catch {
      return { ok: false, status: 0, detail: 'Could not reach the Cockpit server to sign out.' };
    }
  },

  async saveModelProviderApiKey(provider: ModelProviderId, apiKey: string): Promise<ModelProviderActionResult> {
    try {
      const resp = await fetch(apiUrl(`/api/factory/cockpit/model-providers/${provider}/api-key`), {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: JSON.stringify({ api_key: apiKey }),
      });
      const body = (await resp.json().catch(() => ({}))) as { status?: Partial<ModelProviderStatus>; detail?: unknown };
      if (resp.status === 401 || resp.status === 403) {
        return {
          ok: false,
          status: resp.status,
          readOnly: true,
          detail: safeRenderText(body.detail, '') || 'Saving API keys is disabled on read-only preview ports.',
        };
      }
      if (!resp.ok) {
        return { ok: false, status: resp.status, detail: safeRenderText(body.detail, '') || `Could not save API key (HTTP ${resp.status}).` };
      }
      return { ok: true, status: resp.status, provider, providerStatus: body.status };
    } catch {
      return { ok: false, status: 0, detail: 'Could not reach the Cockpit server to save API key.' };
    }
  },

  async testModelProvider(provider: ModelProviderId, model?: string): Promise<ModelProviderTestResult> {
    try {
      const resp = await fetch(apiUrl(`/api/factory/cockpit/model-providers/${provider}/test`), {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: JSON.stringify(model ? { model } : {}),
      });
      const body = (await resp.json().catch(() => ({}))) as ModelProviderTestResult & { detail?: unknown };
      if (resp.status === 401 || resp.status === 403) {
        return {
          ok: false,
          provider,
          model: model || '',
          readOnly: true,
          error_code: 'READ_ONLY',
          detail: safeRenderText(body.detail, '') || 'Connection testing is disabled on read-only preview ports.',
          remediation: 'Open the writable operator Cockpit (--allow-writes) to run live account probes.',
        };
      }
      if (!resp.ok) {
        return {
          ok: false,
          provider,
          model: model || '',
          error_code: `HTTP_${resp.status}`,
          detail: safeRenderText(body.detail, '') || `Test failed (HTTP ${resp.status}).`,
        };
      }
      return {
        ...body,
        detail: body.detail != null ? safeRenderText(body.detail, '') : body.detail,
      };
    } catch {
      return {
        ok: false,
        provider,
        model: model || '',
        error_code: 'UNREACHABLE',
        detail: 'Could not reach the Cockpit server to test this account.',
      };
    }
  },

  async saveModelProvidersRouting(payload: {
    default_provider?: ModelProviderId;
    default_model?: string;
    failover_enabled?: boolean;
    role_models?: Record<string, string>;
  }): Promise<{ ok: boolean; status: number; snapshot?: ModelProvidersSnapshot; detail?: string; readOnly?: boolean }> {
    try {
      const resp = await fetch(apiUrl('/api/factory/cockpit/model-providers/routing'), {
        method: 'POST',
        headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const body = (await resp.json().catch(() => ({}))) as {
        ok?: boolean;
        snapshot?: ModelProvidersSnapshot;
        detail?: unknown;
      };
      if (resp.status === 401 || resp.status === 403) {
        return {
          ok: false,
          status: resp.status,
          readOnly: true,
          detail: safeRenderText(body.detail, '') || 'Changing the active model is disabled on read-only preview ports.',
        };
      }
      if (!resp.ok) {
        return { ok: false, status: resp.status, detail: safeRenderText(body.detail, '') || `Could not save model choice (HTTP ${resp.status}).` };
      }
      return {
        ok: true,
        status: resp.status,
        snapshot: body.snapshot ? normalizeModelProvidersSnapshot(body.snapshot) : undefined,
      };
    } catch {
      return { ok: false, status: 0, detail: 'Could not reach the Cockpit server to save routing.' };
    }
  },

  async getSparkRsiBlackboard(waveId?: string, signal?: AbortSignal) {
    const { fetchSparkRsiBlackboard } = await import('./sparkRsi/sparkRsiApi');
    return fetchSparkRsiBlackboard({ waveId, signal });
  },

  async broadcastSparkRsi(cmdType: 'PLAN_PATCH' | 'STOP_LOSS_FALLBACK' | 'HARD_STOP', idemKey: string, payload: Record<string, unknown> = {}) {
    const { broadcastSparkRsiCommand } = await import('./sparkRsi/sparkRsiApi');
    return broadcastSparkRsiCommand({ idem_key: idemKey, cmd_type: cmdType, payload });
  },
};
