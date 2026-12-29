/**
 * Pure presentation & chat-driven Intent Compiler intake model for Simple User Mode
 * ("Optimize My Model", Issue #477). Kept DOM-free for direct Node unit testing.
 */
import type {
  CockpitModelEntry,
  CockpitSnapshot,
  ContinuousRunCampaign,
} from './cockpitApi';
import {
  describeWaveErrorRemediation,
  sortModelsForTargetProfile,
  type HardwareProfileId,
} from './cockpitModel';

export type SimpleBudgetPresetId = 'quick' | 'balanced' | 'deep';

export interface SimpleBudgetPreset {
  id: SimpleBudgetPresetId;
  label: string;
  durationHint: string;
  iterationsK: number;
  deliveriesPerRun: number;
  dimensionShape: { C: number; D: number; R: number };
}

export const SIMPLE_BUDGET_PRESETS: Record<SimpleBudgetPresetId, SimpleBudgetPreset> = {
  quick: {
    id: 'quick',
    label: 'Quick (~15 min)',
    durationHint: '1 round · 8 trials',
    iterationsK: 1,
    deliveriesPerRun: 8,
    dimensionShape: { C: 4, D: 1, R: 2 },
  },
  balanced: {
    id: 'balanced',
    label: 'Balanced (~45 min)',
    durationHint: '2 rounds · 16 trials/round',
    iterationsK: 2,
    deliveriesPerRun: 16,
    dimensionShape: { C: 4, D: 2, R: 2 },
  },
  deep: {
    id: 'deep',
    label: 'Deep (~2 hrs)',
    durationHint: '3 rounds · 32 trials/round',
    iterationsK: 3,
    deliveriesPerRun: 32,
    dimensionShape: { C: 8, D: 1, R: 4 },
  },
};

export interface SimpleHardwareOption {
  id: HardwareProfileId;
  label: string;
  shortLabel: string;
}

export const SIMPLE_HARDWARE_OPTIONS: SimpleHardwareOption[] = [
  {
    id: 'bluezone-sm89',
    label: 'Bluezone (2x RTX 4080 SUPER)',
    shortLabel: 'Bluezone 2x RTX 4080 SUPER',
  },
  {
    id: 'spark-gb10',
    label: 'DGX Spark (GB10 Unified Memory)',
    shortLabel: 'DGX Spark GB10',
  },
];

export interface SimpleOptimizationPlan {
  targetProfile: HardwareProfileId;
  modelId: string;
  modelLabel: string;
  goal: string;
  preserveParity: boolean;
  budgetId: SimpleBudgetPresetId;
}

export interface ClarificationChoice {
  label: string;
  patch: Partial<SimpleOptimizationPlan>;
  replySummary: string;
}

export interface IntentChatParseResult {
  plan: SimpleOptimizationPlan;
  assistantReply: string;
  needsClarification: boolean;
  clarificationChoices?: ClarificationChoice[];
}

export function defaultSimplePlan(
  models: CockpitModelEntry[],
  targetProfile: HardwareProfileId = 'bluezone-sm89',
): SimpleOptimizationPlan {
  const compatible = models.filter((m) => {
    const targets = Array.isArray(m?.compatible_targets) ? m.compatible_targets : [];
    return targets.length === 0 || targets.includes(targetProfile);
  });
  const sorted = sortModelsForTargetProfile(compatible.length > 0 ? compatible : models, targetProfile);
  const primary = sorted[0];
  const modelId = primary?.model_id ?? (targetProfile === 'bluezone-sm89' ? 'model/granite-4.0-h-tiny' : 'model/mimo-v2.6-flash-mopd');
  const modelLabel = primary?.label ?? (targetProfile === 'bluezone-sm89' ? 'IBM Granite-4.0-H-Tiny' : 'MiMo-V2.6-Flash-MOPD');
  const hwLabel = SIMPLE_HARDWARE_OPTIONS.find((h) => h.id === targetProfile)?.shortLabel ?? targetProfile;
  return {
    targetProfile,
    modelId,
    modelLabel,
    goal: `Speed up ${modelLabel} on ${hwLabel} while keeping exact output accuracy.`,
    preserveParity: true,
    budgetId: 'quick',
  };
}

/**
 * Conversational Intent Compiler intake parser for Simple User Mode (#477).
 * Extracts Model, Target Machine, Goal/Parity, and Time Budget from plain-English chat
 * and raises a concise clarifying question only when ambiguous or conflicting.
 */
export function parseOptimizeChatMessage(
  rawMessage: string,
  models: CockpitModelEntry[],
  current: SimpleOptimizationPlan,
): IntentChatParseResult {
  const text = rawMessage.trim();
  const low = text.toLowerCase();

  let targetProfile: HardwareProfileId = current.targetProfile;
  let explicitHardware = false;
  if (/\b(bluezone|4080|rtx|sm89|sm_89)\b/i.test(low)) {
    targetProfile = 'bluezone-sm89';
    explicitHardware = true;
  } else if (/\b(spark|gb10|blackwell|dgx)\b/i.test(low)) {
    targetProfile = 'spark-gb10';
    explicitHardware = true;
  }

  // Budget inference from natural time mentions
  let budgetId: SimpleBudgetPresetId = current.budgetId;
  if (/\b(5|10|15|20)\s*(min|mins|minute|minutes)\b|\bquick\b|\bfast check\b/i.test(low)) {
    budgetId = 'quick';
  } else if (/\b(30|45|60)\s*(min|mins|minute|minutes)\b|\b1\s*(hr|hour)\b|\bbalanced\b/i.test(low)) {
    budgetId = 'balanced';
  } else if (/\b([2-9]|overnight|deep|thorough|max)\s*(hr|hrs|hour|hours)?\b/i.test(low) && /(hour|hr|overnight|deep|thorough)/i.test(low)) {
    budgetId = 'deep';
  }

  const preserveParity = !/\b(allow|accept)\s+(lossy|approximate|lower accuracy)\b/i.test(low);

  // Detect conflicting quantization requests (mirrors Intent Compiler clarification_required)
  const quantMatches = [...new Set((low.match(/\b(q4_k_m|q4_k|q4|q2_k|q2|iq2_xs|mxfp4|fp16)\b/g) ?? []).map((q) => q.replace(/_k.*/, '')))];
  if (quantMatches.length >= 2) {
    const hwLabel = SIMPLE_HARDWARE_OPTIONS.find((h) => h.id === targetProfile)?.shortLabel ?? targetProfile;
    return {
      plan: { ...current, targetProfile, budgetId, preserveParity },
      needsClarification: true,
      assistantReply:
        `I noticed multiple weight formats (${quantMatches.map((q) => q.toUpperCase()).join(' and ')}) in your message. ` +
        `Should I keep the pinned format automatically on ${hwLabel} so exact accuracy stays verified?`,
      clarificationChoices: [
        {
          label: 'Use pinned format automatically (Recommended)',
          patch: {
            targetProfile,
            budgetId,
            preserveParity: true,
            goal: `Speed up ${current.modelLabel} on ${hwLabel} using the pinned format while keeping exact output accuracy.`,
          },
          replySummary: `Locked in ${current.modelLabel} on ${hwLabel} with automatic pinned format and exact accuracy verification.`,
        },
        {
          label: 'Prioritize maximum speed on Q2_K',
          patch: {
            targetProfile,
            budgetId,
            preserveParity: true,
            goal: `Maximize ${current.modelLabel} decode speed on ${hwLabel} using Q2_K with verified accuracy.`,
          },
          replySummary: `Updated goal to optimize ${current.modelLabel} on ${hwLabel} (Q2_K) with verified accuracy.`,
        },
      ],
    };
  }

  // Match requested model against live catalog
  const compatible = models.filter((m) => {
    const targets = Array.isArray(m?.compatible_targets) ? m.compatible_targets : [];
    return targets.length === 0 || targets.includes(targetProfile);
  });
  const sorted = sortModelsForTargetProfile(compatible.length > 0 ? compatible : models, targetProfile);

  let matchedModel: CockpitModelEntry | undefined;
  let explicitModel = false;
  if (/\blfm\s*2\.?5|24b\b/i.test(low)) {
    explicitModel = true;
    matchedModel = sorted.find((m) => m.model_id.toLowerCase().includes('lfm2.5-24b'))
      ?? models.find((m) => m.model_id.toLowerCase().includes('lfm2.5-24b'));
  } else if (/\bmimo\b/i.test(low)) {
    explicitModel = true;
    matchedModel = sorted.find((m) => m.model_id.toLowerCase().includes('mimo'))
      ?? models.find((m) => m.model_id.toLowerCase().includes('mimo'));
    if (!explicitHardware) targetProfile = 'spark-gb10';
  } else if (/\bgranite\b/i.test(low)) {
    explicitModel = true;
    matchedModel = sorted.find((m) => m.model_id.toLowerCase().includes('granite-4.0-h-tiny'))
      ?? sorted.find((m) => m.model_id.toLowerCase().includes('granite'));
  } else if (/\bqwen\b/i.test(low)) {
    explicitModel = true;
    matchedModel = sorted.find((m) => m.model_id.toLowerCase().includes('qwen'))
      ?? models.find((m) => m.model_id.toLowerCase().includes('qwen'));
  }

  // Ambiguous generic prompt with neither model nor hardware mentioned -> friendly clarification!
  const mentionsUnrecognizedModel = /\b(llama[- ]?3|deepseek|mistral|phi[- ]?3|gemma)\b/i.test(low);
  if (mentionsUnrecognizedModel || (!explicitModel && !explicitHardware && text.length < 28 && !/\b(speed|faster|latency|optimize)\b/i.test(low))) {
    const primary = sorted[0];
    const alt = sorted[1];
    const choices: ClarificationChoice[] = [
      {
        label: `Optimize ${primary?.label ?? 'IBM Granite-4.0-H-Tiny'} on Bluezone (Recommended)`,
        patch: {
          targetProfile: 'bluezone-sm89',
          modelId: primary?.model_id ?? 'model/granite-4.0-h-tiny',
          modelLabel: primary?.label ?? 'IBM Granite-4.0-H-Tiny',
          budgetId,
          preserveParity: true,
          goal: `Speed up ${primary?.label ?? 'IBM Granite-4.0-H-Tiny'} on Bluezone 2x RTX 4080 SUPER while keeping exact output accuracy.`,
        },
        replySummary: `Ready to optimize ${primary?.label ?? 'IBM Granite-4.0-H-Tiny'} on Bluezone 2x RTX 4080 SUPER.`,
      },
    ];
    if (alt) {
      choices.push({
        label: `Use ${alt.label} instead`,
        patch: {
          targetProfile: 'bluezone-sm89',
          modelId: alt.model_id,
          modelLabel: alt.label,
          budgetId,
          preserveParity: true,
          goal: `Speed up ${alt.label} on Bluezone 2x RTX 4080 SUPER while keeping exact output accuracy.`,
        },
        replySummary: `Ready to optimize ${alt.label} on Bluezone 2x RTX 4080 SUPER.`,
      });
    }
    return {
      plan: { ...current, targetProfile, budgetId, preserveParity },
      needsClarification: true,
      assistantReply: mentionsUnrecognizedModel
        ? 'That model is not staged on this machine yet. Which ready model would you like to optimize now?'
        : 'Which model and machine would you like me to optimize?',
      clarificationChoices: choices,
    };
  }

  const chosen = matchedModel ?? sorted.find((m) => m.model_id === current.modelId) ?? sorted[0];
  const modelId = chosen?.model_id ?? current.modelId;
  const modelLabel = chosen?.label ?? current.modelLabel;
  const hwLabel = SIMPLE_HARDWARE_OPTIONS.find((h) => h.id === targetProfile)?.shortLabel ?? targetProfile;
  const budget = SIMPLE_BUDGET_PRESETS[budgetId];

  const nextPlan: SimpleOptimizationPlan = {
    targetProfile,
    modelId,
    modelLabel,
    goal: text,
    preserveParity,
    budgetId,
  };

  return {
    plan: nextPlan,
    needsClarification: false,
    assistantReply:
      `Got it — I prepared an optimization plan for ${modelLabel} on ${hwLabel} ` +
      `(${budget.label}, ${preserveParity ? 'exact accuracy verified' : 'relaxed accuracy'}). ` +
      'Review the card below and click Start Optimization when ready.',
  };
}

export type SimpleStageKey =
  | 'idle'
  | 'preparing'
  | 'designing'
  | 'testing'
  | 'ready'
  | 'failed'
  | 'paused'
  | 'cancelled'
  | 'awaiting_lifecycle';

export interface SimpleProgressState {
  stage: SimpleStageKey;
  activeStepIndex: number; // -1 idle, 0 Preparing, 1 Designing, 2 Testing, 3 Ready
  headline: string;
  detail: string;
  isRunning: boolean;
  errorMessage: string | null;
  remediationHint: string | null;
}

export function deriveSimpleProgressState(
  campaign: ContinuousRunCampaign | null | undefined,
  blockerMessage?: string | null,
): SimpleProgressState {
  if (!campaign) {
    return {
      stage: 'idle',
      activeStepIndex: -1,
      headline: 'Ready to optimize',
      detail: blockerMessage
        ? 'Connect your GPU Lab or configure your environment to start an optimization.'
        : 'Choose your model and goal above, then click Start Optimization.',
      isRunning: false,
      errorMessage: blockerMessage ?? null,
      remediationHint: null,
    };
  }

  const status = String(campaign.status || '').toLowerCase();
  const phase = String(campaign.phase || '').toLowerCase();
  const bp = campaign.batch_progress;
  const lastAttempt = campaign.wave_attempts?.[campaign.wave_attempts.length - 1];
  const lastStage = String(lastAttempt?.stage || '').toLowerCase();

  if (status === 'paused') {
    return {
      stage: 'paused',
      activeStepIndex: 1,
      headline: 'Optimization paused',
      detail: 'Review the paused task in Software Factory → Intent before continuing this campaign.',
      isRunning: false,
      errorMessage: null,
      remediationHint: null,
    };
  }

  if (status === 'completed') {
    return {
      stage: 'ready',
      activeStepIndex: 3,
      headline: 'Optimization complete',
      detail: `Finished ${campaign.completed_iterations || campaign.iterations_k} round(s) with verified GPU measurements.`,
      isRunning: false,
      errorMessage: null,
      remediationHint: null,
    };
  }

  if (status === 'cancelled') {
    const rawReasonVal: unknown = campaign.error || lastAttempt?.reason || '';
    const rawReason =
      typeof rawReasonVal === 'string'
        ? rawReasonVal.trim()
        : rawReasonVal && typeof rawReasonVal === 'object'
          ? String(
              (rawReasonVal as Record<string, unknown>).message ??
                (rawReasonVal as Record<string, unknown>).detail ??
                JSON.stringify(rawReasonVal),
            ).trim()
          : '';
    const deliveryPrefix =
      campaign.actual_deliveries != null && campaign.requested_deliveries != null
        ? `${campaign.actual_deliveries} of ${campaign.requested_deliveries} candidates delivered before cancellation.`
        : '';
    const defaultDetail = `Cancelled after ${campaign.completed_iterations || 0} of ${campaign.iterations_k} round(s).`;
    const detail = [deliveryPrefix, rawReason].filter(Boolean).join(' ') || defaultDetail;
    return {
      stage: 'cancelled',
      activeStepIndex: -1,
      headline: 'Optimization cancelled',
      detail,
      isRunning: false,
      errorMessage: null,
      remediationHint: null,
    };
  }

  if (status === 'awaiting_lifecycle') {
    const currentIter = Array.isArray(campaign.iterations)
      ? campaign.iterations.find((it) => it.iteration === campaign.current_iteration) ??
        campaign.iterations[campaign.iterations.length - 1]
      : undefined;
    const rawNote = (lastAttempt?.reason || currentIter?.note || '').trim();
    return {
      stage: 'awaiting_lifecycle',
      activeStepIndex: 1,
      headline: 'Waiting for lifecycle release',
      detail:
        rawNote ||
        `Round ${campaign.current_iteration} of ${campaign.iterations_k} · Paused awaiting an eligible release before continuing.`,
      isRunning: false,
      errorMessage: null,
      remediationHint: null,
    };
  }

  if (status === 'failed' || status === 'stopped_gracefully') {
    const rawErrVal: unknown = campaign.error || lastAttempt?.reason || 'The optimization run did not complete.';
    const rawErr =
      typeof rawErrVal === 'string'
        ? rawErrVal
        : rawErrVal && typeof rawErrVal === 'object'
          ? String(
              (rawErrVal as Record<string, unknown>).message ??
                (rawErrVal as Record<string, unknown>).detail ??
                JSON.stringify(rawErrVal),
            )
          : String(rawErrVal);
    const hint = describeWaveErrorRemediation({
      stage: lastAttempt?.stage,
      errorId: lastAttempt?.error_id,
      reason: rawErr,
      exitCode: lastAttempt?.exit_code,
    });
    return {
      stage: 'failed',
      activeStepIndex: lastStage === 'lab' ? 2 : lastStage === 'planner' || lastStage === 'factory' ? 1 : 0,
      headline: status === 'stopped_gracefully' ? 'Optimization stopped' : 'Optimization paused with an issue',
      detail: campaign.actual_deliveries != null && campaign.requested_deliveries != null
        ? `${campaign.actual_deliveries} of ${campaign.requested_deliveries} candidates delivered. ${rawErr}`
        : rawErr,
      isRunning: false,
      errorMessage: rawErr,
      remediationHint: hint,
    };
  }

  if (status === 'cancelling') {
    const isTestingStage =
      (bp && (bp.tier1_completed > 0 || bp.tier2_completed > 0)) ||
      phase.includes('lab') ||
      lastStage === 'lab' ||
      lastStage === 'lab_queued';
    const isDesigningStage =
      phase.includes('plan') ||
      phase.includes('factory') ||
      phase.includes('build') ||
      lastStage === 'planner' ||
      lastStage === 'factory' ||
      Boolean(bp && bp.planning_batch_current > 0);
    const stage: SimpleStageKey = isTestingStage ? 'testing' : isDesigningStage ? 'designing' : 'preparing';
    const activeStepIndex = isTestingStage ? 2 : isDesigningStage ? 1 : 0;
    return {
      stage,
      activeStepIndex,
      headline: 'Cancelling…',
      detail: `Round ${campaign.current_iteration} of ${campaign.iterations_k} · Stopping active wave and releasing GPU workers.`,
      isRunning: true,
      errorMessage: null,
      remediationHint: null,
    };
  }

  if (status === 'queued') {
    const budgetSuffix = campaign.deliveries_per_run ? ` · ${campaign.deliveries_per_run} trials/round` : '';
    return {
      stage: 'preparing',
      activeStepIndex: 0,
      headline: 'Queued',
      detail: `Waiting for an available run slot (${campaign.iterations_k} round(s)${budgetSuffix}).`,
      isRunning: true,
      errorMessage: null,
      remediationHint: null,
    };
  }

  // Active / running campaign
  if (lastStage === 'lab_queued') {
    return {
      stage: 'testing',
      activeStepIndex: 2,
      headline: 'Waiting for GPUs',
      detail: `Round ${campaign.current_iteration} of ${campaign.iterations_k} · The Lab will retry automatically.`,
      isRunning: true,
      errorMessage: null,
      remediationHint: null,
    };
  }

  if (
    (bp && (bp.tier1_completed > 0 || bp.tier2_completed > 0)) ||
    phase.includes('lab') ||
    lastStage === 'lab'
  ) {
    const tested = bp ? `${bp.tier2_completed || bp.tier1_completed} of ${bp.tier2_total || bp.tier1_total} candidates measured` : 'Measuring speed and accuracy on GPU';
    return {
      stage: 'testing',
      activeStepIndex: 2,
      headline: 'Testing on GPU',
      detail: `Round ${campaign.current_iteration} of ${campaign.iterations_k} · ${tested}`,
      isRunning: true,
      errorMessage: null,
      remediationHint: null,
    };
  }

  if (
    phase.includes('plan') ||
    phase.includes('factory') ||
    phase.includes('build') ||
    lastStage === 'planner' ||
    lastStage === 'factory' ||
    (bp && bp.planning_batch_current > 0)
  ) {
    return {
      stage: 'designing',
      activeStepIndex: 1,
      headline: 'Designing Optimizations',
      detail: `Round ${campaign.current_iteration} of ${campaign.iterations_k} · Generating and compiling faster inference variants`,
      isRunning: true,
      errorMessage: null,
      remediationHint: null,
    };
  }

  return {
    stage: 'preparing',
    activeStepIndex: 0,
    headline: 'Preparing',
    detail: `Round ${campaign.current_iteration} of ${campaign.iterations_k} · Validating model, hardware target, and baseline`,
    isRunning: true,
    errorMessage: null,
    remediationHint: null,
  };
}

export interface SimpleOptimizationResult {
  beforeTokS: number;
  afterTokS: number;
  speedupX: number;
  parityVerified: boolean;
  modelLabel: string;
  hardwareLabel: string;
  updatedAtIso: string | null;
}

function normalizeModelToken(raw: string | null | undefined): string {
  return (raw ?? '')
    .trim()
    .toLowerCase()
    .replace(/^.*\//, '')
    .replace(/[^a-z0-9]+/g, '');
}

/**
 * Derive canonical normalized tokens for a model identifier or display label:
 * - full basename token (e.g. "model/granite-4.0-h-tiny" -> "granite40htiny")
 * - vendor-prefix-stripped token when display label has "Vendor ModelName" (e.g. "IBM Granite-4.0-H-Tiny" -> "granite40htiny")
 * Never uses arbitrary suffix matching (prevents "qwen3-8b" colliding with "distill-qwen3-8b").
 */
function canonicalModelTokens(raw: string | null | undefined): { exact: string[]; family: string | null } {
  const trimmed = (raw ?? '').trim();
  if (!trimmed || trimmed.toLowerCase() === 'unknown' || trimmed.toLowerCase() === 'unavailable') {
    return { exact: [], family: null };
  }
  const base = trimmed.replace(/^.*\//, '').trim();
  const full = normalizeModelToken(base);
  const exact = full ? [full] : [];
  // Strip a leading single-word vendor prefix separated by whitespace (e.g. "IBM Granite-4.0-H-Tiny", "LiquidAI LFM2.5-24B-A2B")
  const spaceIdx = base.indexOf(' ');
  if (spaceIdx > 0) {
    const afterVendor = normalizeModelToken(base.slice(spaceIdx + 1));
    if (afterVendor && afterVendor.length >= 4 && !exact.includes(afterVendor)) {
      exact.push(afterVendor);
    }
  }
  // Leading family segment before first dash/underscore/space/dot (e.g. "mimo-v2.6-flash-mopd" -> "mimo")
  const familyMatch = base.toLowerCase().match(/^([a-z][a-z0-9]{2,})(?:[-_\s.]|$)/);
  const family = familyMatch ? familyMatch[1] : null;
  return { exact, family };
}

export function matchesSelectedModel(
  waveModelRaw: string | null | undefined,
  selectedModel?: string | readonly (string | null | undefined)[] | null,
): boolean {
  const wave = canonicalModelTokens(waveModelRaw);
  if (wave.exact.length === 0) return false;
  const rawSelected = Array.isArray(selectedModel)
    ? selectedModel
    : selectedModel !== undefined && selectedModel !== null
      ? [selectedModel]
      : [];
  for (const ref of rawSelected) {
    const sel = canonicalModelTokens(ref);
    if (sel.exact.length === 0) continue;
    if (sel.exact.some((t) => wave.exact.includes(t))) return true;
    // Allow exact single-word family alias recorded in benchmark receipts (e.g. wave "MiMo" vs catalog "model/mimo-v2.6-flash-mopd")
    const waveIsSingleWordFamily = wave.exact.length === 1 && wave.family !== null && wave.exact[0] === wave.family;
    if (waveIsSingleWordFamily && sel.family !== null && wave.family === sel.family) return true;
  }
  return false;
}

function honestWaveModelLabel(raw: string | null | undefined): string {
  const trimmed = (raw ?? '').trim();
  if (!trimmed || trimmed.toLowerCase() === 'unknown') {
    return 'Unlabeled model';
  }
  return trimmed;
}

export function extractBestSimpleResult(
  snapshot: CockpitSnapshot | null,
  targetProfile: HardwareProfileId,
  selectedModel?: string | readonly (string | null | undefined)[] | null,
): SimpleOptimizationResult | null {
  const waves = snapshot?.cdr_waves?.waves ?? [];
  const rawSelected = Array.isArray(selectedModel)
    ? selectedModel
    : selectedModel !== undefined && selectedModel !== null
      ? [selectedModel]
      : [];
  const hasSelection = rawSelected.some((v) => typeof v === 'string' && v.trim().length > 0);
  const hasValidSelection = rawSelected.some((v) => canonicalModelTokens(v).exact.length > 0);
  if (hasSelection && !hasValidSelection) return null;

  const scoped = waves.filter((w) => {
    if (w.target_profile !== targetProfile) return false;
    if (typeof w.best_decode_tok_s !== 'number' || w.best_decode_tok_s <= 0) return false;
    if (typeof w.stock_baseline_decode !== 'number' || w.stock_baseline_decode <= 0) return false;
    if (hasSelection && !matchesSelectedModel(w.model, rawSelected)) return false;
    return true;
  });
  if (scoped.length === 0) return null;

  const bestWave = scoped.reduce((best, cur) =>
    (cur.best_decode_tok_s ?? 0) > (best.best_decode_tok_s ?? 0) ? cur : best,
  );
  const beforeTokS = bestWave.stock_baseline_decode!;
  const afterTokS = bestWave.best_decode_tok_s!;
  if (!Number.isFinite(beforeTokS) || !Number.isFinite(afterTokS) || beforeTokS <= 0 || afterTokS <= 0) {
    return null;
  }
  const speedupX =
    typeof bestWave.best_speedup_x === 'number' && Number.isFinite(bestWave.best_speedup_x)
      ? bestWave.best_speedup_x
      : Number((afterTokS / beforeTokS).toFixed(2));
  const bestCands = Array.isArray(bestWave.candidates) ? bestWave.candidates : [];
  const bestCandidate = bestCands.find((c) => c.id === bestWave.best_candidate_id)
    ?? bestCands.find((c) => c.decode_tok_s === afterTokS);
  const parityVerified = bestCandidate?.parity === true && bestCandidate?.stage1 === true;
  const hwLabel = SIMPLE_HARDWARE_OPTIONS.find((h) => h.id === targetProfile)?.shortLabel ?? targetProfile;

  return {
    beforeTokS,
    afterTokS,
    speedupX,
    parityVerified,
    modelLabel: honestWaveModelLabel(bestWave.model),
    hardwareLabel: hwLabel,
    updatedAtIso: bestWave.updated_at_iso ?? null,
  };
}

export interface SimpleImprovementRow {
  modelLabel: string;
  hardwareLabel: string;
  beforeTokS: number;
  afterTokS: number;
  speedupX: number;
  parityVerified: boolean;
  updatedAtIso: string | null;
}

export function extractRecentSimpleImprovements(
  snapshot: CockpitSnapshot | null,
  targetProfile: HardwareProfileId,
  limit = 4,
): SimpleImprovementRow[] {
  const waves = snapshot?.cdr_waves?.waves ?? [];
  const hwLabel = SIMPLE_HARDWARE_OPTIONS.find((h) => h.id === targetProfile)?.shortLabel ?? targetProfile;
  const rows: SimpleImprovementRow[] = [];

  for (const w of waves) {
    if (w.target_profile !== targetProfile) continue;
    if (typeof w.best_decode_tok_s !== 'number' || !Number.isFinite(w.best_decode_tok_s) || w.best_decode_tok_s <= 0) continue;
    if (typeof w.stock_baseline_decode !== 'number' || !Number.isFinite(w.stock_baseline_decode) || w.stock_baseline_decode <= 0) continue;
    const beforeTokS = w.stock_baseline_decode;
    const afterTokS = w.best_decode_tok_s;
    const speedupX =
      typeof w.best_speedup_x === 'number' && Number.isFinite(w.best_speedup_x)
        ? w.best_speedup_x
        : Number((afterTokS / beforeTokS).toFixed(2));
    const wCands = Array.isArray(w.candidates) ? w.candidates : [];
    const bestCandidate =
      wCands.find((c) => c.id === w.best_candidate_id) ??
      wCands.find((c) => c.decode_tok_s === afterTokS);
    const parityVerified = bestCandidate?.parity === true && bestCandidate?.stage1 === true;
    rows.push({
      modelLabel: honestWaveModelLabel(w.model),
      hardwareLabel: hwLabel,
      beforeTokS,
      afterTokS,
      speedupX,
      parityVerified,
      updatedAtIso: w.updated_at_iso ?? null,
    });
  }

  rows.sort((a, b) => {
    const tA = a.updatedAtIso ? Date.parse(a.updatedAtIso) : 0;
    const tB = b.updatedAtIso ? Date.parse(b.updatedAtIso) : 0;
    if (tB !== tA) return tB - tA;
    return b.afterTokS - a.afterTokS;
  });

  return rows.slice(0, Math.max(1, limit));
}
