/**
 * 1:1 TypeScript contracts aligned with Python BlackboardSnapshot & OutboxCommand
 * (jiuwenswarm/factory/spark_rsi/contracts.py). Zero mock fields.
 */

export type OperatorOutboxCommandType = 'PLAN_PATCH' | 'STOP_LOSS_FALLBACK' | 'HARD_STOP';

export type OutboxCommandType =
  | 'PHASE_SWITCH'
  | 'CASCADE_PRUNE'
  | 'STOP_LOSS_FALLBACK'
  | 'TACTIC_WRITE'
  | 'PLAN_PATCH'
  | 'HARD_STOP';

export interface SparkRsiBlock1HwPhase {
  target_id: string | null;
  gpu_id: string | null;
  lease_holder: string | null;
  lease_job_id: string | null;
  phase: string | null;
  mem_available_gib: number | null;
  active_gpu_procs: number | null;
  persisted_pgid: number | null;
  clear_out_passed: boolean;
  hw_gate_blocked: boolean;
  alert: string | null;
}

export interface SparkRsiLineageNode {
  node_id: string;
  parent_id: string | null;
  wave_id: string;
  capsule_id: string;
  commit_or_tree: string;
  verdict: string;
  scores: Record<string, number>;
  flags: Record<string, boolean>;
  trial_count: number;
  diff_sha256: string;
  binary_sha256: string;
  created_at: number;
}

export interface SparkRsiParentScoreDetail {
  node_id: string;
  fitness: number;
  alpha_0: number;
  s_i: number;
  trial_count: number;
  h_i: number;
  w_i: number;
}

export interface SparkRsiTokSPoint {
  node_id: string;
  parent_id: string | null;
  wave_id: string;
  capsule_id?: string;
  verdict: string;
  tok_s: number | null | undefined;
  prefill_tok_s?: number | null;
  speedup_ratio: number | null | undefined;
  ttft_ms?: number | null;
  tpot_ms?: number | null;
  peak_mem_mib?: number | null;
  gsm8k_accuracy?: number | null;
  gsm8k_drop_pp?: number | null;
  ppl?: number | null;
  ppl_ratio?: number | null;
  diff_sha256?: string;
  binary_sha256?: string;
  receipt_sha256?: string;
  created_at: number;
}

export interface SparkRsiVerificationReceipt {
  receipt_id: string;
  candidate_id: string;
  parent_id: string;
  wave_id: string;
  capsule_id: string;
  binary_sha256: string;
  verdict: string;
  gsm8k_cases: number;
  gsm8k_drop_pp: number;
  ppl_ratio: number;
  candidate_tok_s: number;
  parent_tok_s: number;
  speedup_ratio: number;
  created_at: number;
  gsm8k_accuracy?: number | null;
  gsm8k_ref_accuracy?: number | null;
  ci_low_pp?: number | null;
  ci_high_pp?: number | null;
  ppl?: number | null;
  ref_ppl?: number | null;
  ppl_tokens?: number | null;
  receipt_sha256?: string;
  prefill_tok_s?: number | null;
  ttft_ms?: number | null;
  tpot_ms?: number | null;
  peak_mem_mib?: number | null;
}

export interface SparkRsiBlock2Lineage {
  baseline_commit: string;
  baseline_node_id: string | null;
  baseline_tok_s: number | null;
  champion_node_id: string | null;
  champion_tok_s: number | null;
  nodes: SparkRsiLineageNode[];
  score_details: SparkRsiParentScoreDetail[];
  tok_s_series: SparkRsiTokSPoint[];
  consecutive_zero_l3_waves: number;
}

export interface SparkRsiWaveSlot {
  slot_index: number;
  candidate_id: string;
  parent_id: string;
  capsule_id: string;
  l0_status: string;
  l1_status: string;
  l2_status: string;
  l3_status: string;
  speedup_ratio: number | null;
  candidate_tok_s: number | null;
  binary_sha256: string | null;
  prune_reason: string | null;
}

export interface SparkRsiWorkerStream {
  log_path: string | null;
  exists: boolean;
  lines: string[];
  byte_length: number;
  truncated: boolean;
  updated_at: number | null;
}

export interface SparkRsiBlock3Wave {
  wave_id: string | null;
  slots: SparkRsiWaveSlot[];
  worker_stream: SparkRsiWorkerStream;
}

export interface SparkRsiTacticRow {
  tactic_id: string;
  polarity: string;
  capsule_id: string;
  hypothesis: string;
  lesson: string;
  outcome: string;
  evidence_node_ids: string[];
  measured_tok_s: number | null;
  created_at: number | null;
}

export interface SparkRsiCapsuleScorecardRow {
  capsule_id: string;
  release: string;
  state: string;
  dispatches: number;
  build_pass_rate: number | null;
  l3_pass_count: number;
  best_speedup: number | null;
  consecutive_cu_failures: number;
  fallback_cpp_active: boolean;
  allowed_touches: string[];
  fallback_cpp_touches: string[];
}

export interface SparkRsiBlock4Knowledge {
  tactics: SparkRsiTacticRow[];
  scorecards: SparkRsiCapsuleScorecardRow[];
}

export interface SparkRsiOutboxCommand {
  cmd_seq: number;
  idem_key: string;
  issuer: string;
  cmd_type: OutboxCommandType;
  payload: Record<string, unknown>;
  ttl_s: number;
  issued_at: number;
  expires_at?: number;
  task_id: string;
}

export interface SparkRsiOutboxAck {
  cmd_seq: number;
  idem_key: string;
  consumer: string;
  status: 'APPLIED' | 'REJECTED' | 'EXPIRED' | string;
  detail: string;
  acked_at: number;
  task_id: string;
}

export interface SparkRsiBlock5Outbox {
  commands: SparkRsiOutboxCommand[];
  acks: SparkRsiOutboxAck[];
  unacked_count: number;
}

export interface SparkRsiActorTraceSummary {
  trace_path: string | null;
  exists: boolean;
  turn_count: number;
  last_role: string | null;
  last_tool_or_rail: string | null;
  byte_size: number;
  updated_at: number | null;
}

export interface SparkRsiBlackboardSnapshot {
  block1_hw_phase: SparkRsiBlock1HwPhase;
  block2_lineage: SparkRsiBlock2Lineage;
  block3_wave: SparkRsiBlock3Wave;
  block4_knowledge: SparkRsiBlock4Knowledge;
  block5_outbox: SparkRsiBlock5Outbox;
  actor_traces: SparkRsiActorTraceSummary[];
  receipts?: SparkRsiVerificationReceipt[];
  gain_breakdown?: Record<string, unknown> | null;
  generated_at: number;
}

export interface SparkRsiBroadcastRequest {
  idem_key: string;
  cmd_type: OperatorOutboxCommandType;
  payload: Record<string, unknown>;
  issuer?: string;
  ttl_s?: number;
}

export interface SparkRsiBroadcastResponse {
  ok: boolean;
  command?: SparkRsiOutboxCommand;
  immediate_ack?: SparkRsiOutboxAck | null;
  detail?: string;
}
