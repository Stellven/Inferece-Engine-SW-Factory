import { useEffect, useMemo, useState } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  Cpu,
  FolderPlus,
  Play,
  Plug,
  RefreshCw,
  Settings,
  ShieldCheck,
  Square,
  Zap,
} from 'lucide-react';
import {
  cockpitApi,
  type CockpitModelCatalogPayload,
  type CockpitModelEntry,
  type CockpitSnapshot,
  type ContinuousRunCampaign,
  type ModelProvidersSnapshot,
} from './cockpitApi';
import { cockpitHref } from '../softwareFactoryNav';
import { activePoolSummary, providerShortLabel } from './modelSettingsModel';
import { formatRunLaunchError, sortModelsForTargetProfile, type HardwareProfileId } from './cockpitModel';
import {
  SIMPLE_BUDGET_PRESETS,
  SIMPLE_HARDWARE_OPTIONS,
  defaultSimplePlan,
  deriveSimpleProgressState,
  extractBestSimpleResult,
  extractRecentSimpleImprovements,
  matchesSelectedModel,
  type SimpleBudgetPresetId,
  type SimpleOptimizationPlan,
} from './optimizeModel';
import { ConnectLabModal } from './ConnectLabModal';
import { useCockpitSnapshot } from './useCockpitSnapshot';
import './cockpit.css';

interface OptimizeMyModelViewProps {
  onOpenDevCockpit: () => void;
  embedded?: boolean;
  snapshot?: CockpitSnapshot | null;
  loading?: boolean;
  snapshotError?: string | null;
  refresh?: () => Promise<void>;
  modelPool?: ModelProvidersSnapshot | null;
}

interface OptimizeMyModelViewInnerProps {
  onOpenDevCockpit: () => void;
  embedded: boolean;
  snapshot: CockpitSnapshot | null;
  loading: boolean;
  snapshotError: string | null;
  refresh: () => Promise<void>;
  modelPool: ModelProvidersSnapshot | null;
}

const PROGRESS_STEPS = [
  { key: 'preparing', label: 'Preparing' },
  { key: 'designing', label: 'Designing Optimizations' },
  { key: 'testing', label: 'Testing on GPU' },
  { key: 'ready', label: 'Ready' },
] as const;

const QUICK_PROMPTS = [
  'Speed up Granite on Bluezone without losing accuracy, I have 15 minutes',
  'Optimize LFM2.5-24B on Bluezone with exact accuracy (45 minutes)',
  'Run a deep optimization on Granite for maximum throughput',
];

export function resolvePlanForTargetSwitch(
  prev: SimpleOptimizationPlan,
  models: CockpitModelEntry[],
  nextTarget: HardwareProfileId,
  goalManuallyEdited = false,
  targetLabel?: string,
): SimpleOptimizationPlan {
  const nextDefault = defaultSimplePlan(models, nextTarget);
  const currentEntry = models.find((m) => m.model_id === prev.modelId);
  const currentTargets = Array.isArray(currentEntry?.compatible_targets) ? currentEntry.compatible_targets : [];
  const isCurrentCompatible = Boolean(
    currentEntry &&
      (currentTargets.length === 0 || currentTargets.includes(nextTarget)),
  );
  const modelId = isCurrentCompatible ? prev.modelId : nextDefault.modelId;
  const modelLabel = isCurrentCompatible ? (currentEntry?.label ?? prev.modelLabel) : nextDefault.modelLabel;
  const hwLabel = targetLabel || SIMPLE_HARDWARE_OPTIONS.find((h) => h.id === nextTarget)?.shortLabel || nextTarget;
  const goal = goalManuallyEdited
    ? prev.goal
    : isCurrentCompatible
      ? `Speed up ${modelLabel} on ${hwLabel} while keeping exact output accuracy.`
      : nextDefault.goal;
  return {
    ...prev,
    targetProfile: nextTarget,
    modelId,
    modelLabel,
    goal,
  };
}

export function resolvePlanForModelSwitch(
  prev: SimpleOptimizationPlan,
  models: CockpitModelEntry[],
  nextModelId: string,
  goalManuallyEdited = false,
  targetLabel?: string,
): SimpleOptimizationPlan {
  const hit = models.find((m) => m.model_id === nextModelId);
  const label = hit?.label ?? nextModelId;
  const hwLabel = targetLabel || SIMPLE_HARDWARE_OPTIONS.find((h) => h.id === prev.targetProfile)?.shortLabel || prev.targetProfile;
  return {
    ...prev,
    modelId: nextModelId,
    modelLabel: label,
    goal: goalManuallyEdited
      ? prev.goal
      : `Speed up ${label} on ${hwLabel} while keeping exact output accuracy.`,
  };
}

export function OptimizeMyModelView(props: OptimizeMyModelViewProps) {
  if (props.embedded && props.refresh) {
    return (
      <OptimizeMyModelViewInner
        onOpenDevCockpit={props.onOpenDevCockpit}
        embedded
        snapshot={props.snapshot ?? null}
        loading={props.loading ?? false}
        snapshotError={props.snapshotError ?? null}
        refresh={props.refresh}
        modelPool={props.modelPool ?? null}
      />
    );
  }
  return <StandaloneOptimizeMyModelView {...props} />;
}

function StandaloneOptimizeMyModelView({ onOpenDevCockpit, embedded = false }: OptimizeMyModelViewProps) {
  const { snapshot, loading, error: snapshotError, refresh } = useCockpitSnapshot();
  const [modelPool, setModelPool] = useState<ModelProvidersSnapshot | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    void cockpitApi
      .getModelProviders(ctrl.signal)
      .then((snap) => {
        if (!ctrl.signal.aborted) setModelPool(snap);
      })
      .catch(() => {});
    return () => {
      ctrl.abort();
    };
  }, []);

  return (
    <OptimizeMyModelViewInner
      onOpenDevCockpit={onOpenDevCockpit}
      embedded={embedded}
      snapshot={snapshot}
      loading={loading}
      snapshotError={snapshotError}
      refresh={refresh}
      modelPool={modelPool}
    />
  );
}

function OptimizeMyModelViewInner({
  onOpenDevCockpit,
  embedded,
  snapshot,
  loading,
  snapshotError,
  refresh,
  modelPool,
}: OptimizeMyModelViewInnerProps) {
  const [catalog, setCatalog] = useState<CockpitModelCatalogPayload | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [plan, setPlan] = useState<SimpleOptimizationPlan>(() => defaultSimplePlan([], 'bluezone-sm89'));

  const poolSummary = useMemo(() => activePoolSummary(modelPool), [modelPool]);
  const [modelInitialized, setModelInitialized] = useState(false);
  const [goalManuallyEdited, setGoalManuallyEdited] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [startFromBest, setStartFromBest] = useState(true);
  const [operatorLabel, setOperatorLabel] = useState<string>(() => {
    try {
      return window.localStorage.getItem('sf_operator_label') ?? '';
    } catch {
      return '';
    }
  });
  const [selectedCampaignId, setSelectedCampaignId] = useState<string | null>(null);
  const [stoppingCampaignIds, setStoppingCampaignIds] = useState<Record<string, boolean>>({});
  const [stoppingNowCampaignIds, setStoppingNowCampaignIds] = useState<Record<string, boolean>>({});
  const [launchError, setLaunchError] = useState<string | null>(null);
  const [launchNotice, setLaunchNotice] = useState<string | null>(null);
  const [localCampaign, setLocalCampaign] = useState<ContinuousRunCampaign | null>(null);
  const [connectLabOpen, setConnectLabOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [rescanningModels, setRescanningModels] = useState(false);
  const [registerOpen, setRegisterOpen] = useState(false);
  const [regLabel, setRegLabel] = useState('');
  const [regLocalPath, setRegLocalPath] = useState('');
  const [regHfRepo, setRegHfRepo] = useState('');
  const [regQuant, setRegQuant] = useState('');
  const [regSubmitting, setRegSubmitting] = useState(false);
  const [regMessage, setRegMessage] = useState<string | null>(null);

  const showToast = (msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3200);
  };

  useEffect(() => {
    let cancelled = false;
    void cockpitApi
      .getModels()
      .then((data) => {
        if (cancelled) return;
        setCatalog(data);
        setCatalogError(null);
        if (!modelInitialized) {
          setPlan(defaultSimplePlan(data.models ?? [], 'bluezone-sm89'));
          setModelInitialized(true);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setCatalogError('Could not load available models from the Factory server. Check that the server is running and reachable.');
        }
      });
    return () => {
      cancelled = true;
    };
  }, [modelInitialized]);

  const compatibleModels = useMemo(() => {
    const all = catalog?.models ?? [];
    const matching = all.filter((m) => {
      const targets = Array.isArray(m?.compatible_targets) ? m.compatible_targets : [];
      return targets.length === 0 || targets.includes(plan.targetProfile);
    });
    return sortModelsForTargetProfile(matching.length > 0 ? matching : all, plan.targetProfile);
  }, [catalog, plan.targetProfile]);

  const allCampaigns = useMemo(() => {
    const serverCampaigns = snapshot?.continuous_runs?.campaigns ?? [];
    if (!localCampaign) return serverCampaigns;
    let matched = false;
    const merged = serverCampaigns.map((c) => {
      if (c.campaign_id !== localCampaign.campaign_id) return c;
      matched = true;
      const localNewer =
        localCampaign.updated_at > c.updated_at ||
        (localCampaign.updated_at === c.updated_at && localCampaign.status !== c.status);
      return localNewer ? localCampaign : c;
    });
    return matched ? merged : [localCampaign, ...serverCampaigns];
  }, [localCampaign, snapshot?.continuous_runs?.campaigns]);

  const runningCampaigns = useMemo(
    () =>
      allCampaigns.filter(
        (c) =>
          c.status === 'running' ||
          c.status === 'stopping_after_current' ||
          c.status === 'cancelling',
      ),
    [allCampaigns],
  );

  const queuedOrderIds = useMemo(
    () => snapshot?.continuous_runs?.queued_campaign_ids ?? [],
    [snapshot?.continuous_runs?.queued_campaign_ids],
  );

  const queuedCampaigns = useMemo(() => {
    const queued = allCampaigns.filter((c) => c.status === 'queued');
    if (queuedOrderIds.length === 0) return queued;
    return [...queued].sort((a, b) => {
      const ia = queuedOrderIds.indexOf(a.campaign_id);
      const ib = queuedOrderIds.indexOf(b.campaign_id);
      if (ia >= 0 && ib >= 0) return ia - ib;
      if (ia >= 0) return -1;
      if (ib >= 0) return 1;
      return 0;
    });
  }, [allCampaigns, queuedOrderIds]);

  const stripCampaigns = useMemo(() => {
    if (runningCampaigns.length > 0 || queuedCampaigns.length > 0) {
      return [...runningCampaigns, ...queuedCampaigns];
    }
    return allCampaigns.length > 1 ? allCampaigns.slice(0, 4) : [];
  }, [allCampaigns, queuedCampaigns, runningCampaigns]);

  const activeRunCount = runningCampaigns.length;
  const queuedRunCount = queuedCampaigns.length;
  const maxConcurrentRuns = snapshot?.continuous_runs?.max_concurrent_runs ?? Math.max(1, activeRunCount);

  const activeCampaign = useMemo(() => {
    if (selectedCampaignId) {
      const selected = allCampaigns.find((c) => c.campaign_id === selectedCampaignId);
      if (selected) return selected;
    }
    const activeId =
      snapshot?.continuous_runs?.active_campaign_id ??
      snapshot?.continuous_runs?.active_campaign_ids?.[0] ??
      null;
    const serverActive = activeId ? allCampaigns.find((c) => c.campaign_id === activeId) : null;
    if (serverActive) return serverActive;
    if (localCampaign) {
      const updated = allCampaigns.find((c) => c.campaign_id === localCampaign.campaign_id);
      return updated ?? localCampaign;
    }
    return allCampaigns[0] ?? null;
  }, [allCampaigns, localCampaign, selectedCampaignId, snapshot?.continuous_runs]);

  const handleOperatorLabelChange = (value: string) => {
    setOperatorLabel(value);
    try {
      if (value.trim()) {
        window.localStorage.setItem('sf_operator_label', value);
      } else {
        window.localStorage.removeItem('sf_operator_label');
      }
    } catch {
      // Ignore storage errors (private browsing / restricted storage)
    }
  };

  const blockerMessage = snapshot?.continuous_runs?.blocker?.message ?? null;
  const progress = useMemo(
    () => deriveSimpleProgressState(activeCampaign, blockerMessage),
    [activeCampaign, blockerMessage],
  );
  const bestResult = useMemo(
    () => extractBestSimpleResult(snapshot, plan.targetProfile, [plan.modelId, plan.modelLabel]),
    [snapshot, plan.targetProfile, plan.modelId, plan.modelLabel],
  );
  const recentImprovements = useMemo(
    () => extractRecentSimpleImprovements(snapshot, plan.targetProfile, 4),
    [snapshot, plan.targetProfile],
  );

  const handleChangeTarget = (nextTarget: HardwareProfileId) => {
    const nextHwLabel =
      (catalog?.targets ?? []).find((t) => t.target_profile === nextTarget)?.short_name ||
      (catalog?.targets ?? []).find((t) => t.target_profile === nextTarget)?.label ||
      undefined;
    setPlan((prev) =>
      resolvePlanForTargetSwitch(prev, catalog?.models ?? [], nextTarget, goalManuallyEdited, nextHwLabel),
    );
    setLaunchError(null);
  };

  const handleChangeModel = (nextModelId: string) => {
    const hwLabel =
      (catalog?.targets ?? []).find((t) => t.target_profile === plan.targetProfile)?.short_name ||
      (catalog?.targets ?? []).find((t) => t.target_profile === plan.targetProfile)?.label ||
      undefined;
    setPlan((prev) =>
      resolvePlanForModelSwitch(prev, compatibleModels, nextModelId, goalManuallyEdited, hwLabel),
    );
    setLaunchError(null);
  };

  const bestCertifiedParentWinner = useMemo(() => {
    const progression = snapshot?.cdr_waves?.carryover_progression ?? [];
    const MANAGED_WINNER_RE = /^gui-wave-crun-[0-9a-f]{12}-iter[1-9]\d*-[1-9]\d*$/;
    const selectedRefs = [plan.modelId, plan.modelLabel];

    let bestScore = -1;
    let bestCandidateId: string | null = null;
    for (const step of progression) {
      if (!step.best_candidate_id || !MANAGED_WINNER_RE.test(step.best_candidate_id)) continue;
      if (step.target_profile !== plan.targetProfile) continue;
      if (typeof step.best_decode_tok_s !== 'number' || step.best_decode_tok_s <= 0) continue;
      if (!matchesSelectedModel(step.model, selectedRefs)) continue;
      if (step.best_decode_tok_s > bestScore) {
        bestScore = step.best_decode_tok_s;
        bestCandidateId = step.best_candidate_id;
      }
    }
    return bestCandidateId;
  }, [plan.modelId, plan.modelLabel, plan.targetProfile, snapshot?.cdr_waves?.carryover_progression]);

  const handleStartOptimization = async () => {
    if (!plan.goal.trim()) {
      setLaunchError('Please enter a short optimization goal before starting.');
      return;
    }
    const budget = SIMPLE_BUDGET_PRESETS[plan.budgetId];
    setSubmitting(true);
    setLaunchError(null);
    setLaunchNotice('Starting optimization run…');
    try {
      const res = await cockpitApi.startContinuousRun({
        prompt: plan.goal.trim(),
        target_profile: plan.targetProfile,
        iterations_k: budget.iterationsK,
        deliveries_per_run: budget.deliveriesPerRun,
        dimension_shape: budget.dimensionShape,
        carry_over_best: true,
        initial_parent_winner: startFromBest ? bestCertifiedParentWinner : null,
        model_id: plan.modelId,
        ...(operatorLabel.trim() ? { submitted_by: operatorLabel.trim() } : {}),
      });
      if (res.ok && res.campaign) {
        setLocalCampaign(res.campaign);
        setSelectedCampaignId(res.campaign.campaign_id);
        setLaunchNotice(
          res.campaign.status === 'queued'
            ? 'Optimization queued — will start automatically when a slot opens.'
            : 'Optimization started — tracking live progress below.',
        );
        void refresh();
        return;
      }
      const formatted = formatRunLaunchError({
        status: res.status,
        code: res.code,
        detail: res.detail,
        message: res.message,
        conflicts: res.conflicts,
        surface: 'optimize',
      });
      setLaunchNotice(null);
      setLaunchError(formatted.message);
    } catch {
      setLaunchNotice(null);
      setLaunchError('Could not reach the Cockpit server. Verify the server is running and try again.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleStopCampaign = async (campaignId: string) => {
    setStoppingCampaignIds((prev) => ({ ...prev, [campaignId]: true }));
    try {
      const res = await cockpitApi.stopContinuousRunAfterCurrent(campaignId);
      if (res.ok && res.campaign) {
        if (activeCampaign?.campaign_id === campaignId || localCampaign?.campaign_id === campaignId) {
          setLocalCampaign(res.campaign);
        }
        setLaunchError(null);
        showToast('Will stop after the current round finishes.');
        void refresh();
        return;
      }
      const formatted = formatRunLaunchError({
        status: res.status,
        code: res.code,
        detail: res.detail,
        message: res.message,
        conflicts: res.conflicts,
        surface: 'optimize',
      });
      setLaunchError(formatted.message);
      showToast(formatted.message);
    } catch {
      const errMsg = 'Could not reach the Cockpit server to stop the optimization run.';
      setLaunchError(errMsg);
      showToast(errMsg);
    } finally {
      setStoppingCampaignIds((prev) => {
        const next = { ...prev };
        delete next[campaignId];
        return next;
      });
    }
  };

  const handleStopNowCampaign = async (campaignId: string) => {
    setStoppingNowCampaignIds((prev) => ({ ...prev, [campaignId]: true }));
    try {
      const res = await cockpitApi.stopContinuousRun(campaignId);
      if (res.ok) {
        if (res.campaign && (activeCampaign?.campaign_id === campaignId || localCampaign?.campaign_id === campaignId)) {
          setLocalCampaign(res.campaign);
        }
        setLaunchError(null);
        showToast(
          res.campaign?.status === 'cancelled'
            ? 'Optimization cancelled.'
            : 'Immediate stop requested — terminating active wave.',
        );
        void refresh();
        return;
      }
      const formatted = formatRunLaunchError({
        status: res.status,
        code: res.code,
        detail: res.detail,
        message: res.message,
        conflicts: res.conflicts,
        surface: 'optimize',
      });
      setLaunchError(formatted.message);
      showToast(formatted.message);
    } catch {
      const errMsg = 'Could not reach the Cockpit server to cancel the optimization run.';
      setLaunchError(errMsg);
      showToast(errMsg);
    } finally {
      setStoppingNowCampaignIds((prev) => {
        const next = { ...prev };
        delete next[campaignId];
        return next;
      });
    }
  };

  const activeStopping = Boolean(activeCampaign && stoppingCampaignIds[activeCampaign.campaign_id]);
  const activeStoppingNow = Boolean(activeCampaign && stoppingNowCampaignIds[activeCampaign.campaign_id]);

  const handleStopOptimization = async () => {
    if (!activeCampaign) return;
    await handleStopCampaign(activeCampaign.campaign_id);
  };

  const handleStopNowOptimization = async () => {
    if (!activeCampaign) return;
    await handleStopNowCampaign(activeCampaign.campaign_id);
  };

  const labOnline = snapshot?.loops.lab.status === 'live';

  const hardwareOptions = useMemo(() => {
    const serverTargets = catalog?.targets ?? [];
    if (serverTargets.length === 0) return SIMPLE_HARDWARE_OPTIONS;
    return serverTargets.map((t) => ({
      id: t.target_profile as HardwareProfileId,
      label: t.label || t.target_profile,
      shortLabel: t.short_name || t.label || t.target_profile,
    }));
  }, [catalog]);

  const activeTargetLabel = useMemo(
    () => hardwareOptions.find((h) => h.id === plan.targetProfile)?.shortLabel ?? plan.targetProfile,
    [hardwareOptions, plan.targetProfile],
  );

  const dynamicQuickPrompts = useMemo(() => {
    if (compatibleModels.length === 0) return QUICK_PROMPTS;
    const first = compatibleModels[0];
    const second = compatibleModels[1] ?? first;
    return [
      `Speed up ${first.label} on ${activeTargetLabel} without losing accuracy, I have 15 minutes`,
      `Optimize ${second.label} on ${activeTargetLabel} with exact accuracy (45 minutes)`,
      `Run a deep optimization on ${first.label} for maximum throughput`,
    ];
  }, [compatibleModels, activeTargetLabel]);

  const selectedModelEntry = useMemo(
    () => compatibleModels.find((m) => m.model_id === plan.modelId) ?? null,
    [compatibleModels, plan.modelId],
  );

  const handleRescanModels = async () => {
    setRescanningModels(true);
    try {
      const data = await cockpitApi.getModels();
      setCatalog(data);
      setCatalogError(null);
      showToast(`Catalog refreshed · ${(data.models ?? []).length} model(s) registered on server`);
    } catch {
      setCatalogError('Unable to refresh model catalog from server.');
    } finally {
      setRescanningModels(false);
    }
  };

  const handleRegisterModel = async () => {
    const localPath = regLocalPath.trim();
    const hfRepo = regHfRepo.trim();
    if (!localPath && !hfRepo) {
      setRegMessage('Enter either a server weight path (e.g. /home/tcpuser01/models/...) or a Hugging Face repo ID.');
      return;
    }
    setRegSubmitting(true);
    setRegMessage(null);
    try {
      const res = await cockpitApi.registerModel({
        ...(localPath ? { local_path: localPath } : {}),
        ...(hfRepo ? { hf_repo: hfRepo } : {}),
        ...(regLabel.trim() ? { label: regLabel.trim() } : {}),
        ...(regQuant.trim() ? { quant: regQuant.trim() } : {}),
        compatible_targets: [plan.targetProfile],
      });
      if (!res.ok) {
        setRegMessage(res.detail || `Registration failed (HTTP ${res.status})`);
        return;
      }
      if (res.catalog) {
        setCatalog(res.catalog);
      } else {
        const refreshed = await cockpitApi.getModels();
        setCatalog(refreshed);
      }
      const newId = res.entry?.model_id;
      const newLabel = res.entry?.label;
      if (newId) {
        setPlan((prev) => ({
          ...prev,
          modelId: newId,
          modelLabel: newLabel || newId,
        }));
      }
      setRegLabel('');
      setRegLocalPath('');
      setRegHfRepo('');
      setRegQuant('');
      setRegMessage(null);
      setRegisterOpen(false);
      showToast(`Registered ${newLabel || newId || 'model'} in server catalog`);
    } catch (err) {
      setRegMessage(err instanceof Error ? err.message : 'Failed to register model');
    } finally {
      setRegSubmitting(false);
    }
  };

  const serverWeightsHint =
    plan.targetProfile === 'spark-gb10'
      ? '/home/user2/models/<model-name>/<weights>.gguf'
      : '/home/tcpuser01/models/<model-name>/<weights>.gguf';

  return (
    <div
      className={embedded ? undefined : 'sf-cockpit'}
      data-testid="optimize-my-model-view"
      style={
        embedded
          ? {
              width: '100%',
              color: '#0f172a',
              display: 'flex',
              flexDirection: 'column',
            }
          : {
              minHeight: '100vh',
              height: '100%',
              background: '#f8fafc',
              color: '#0f172a',
              display: 'flex',
              flexDirection: 'column',
              overflowY: 'auto',
            }
      }
    >
      {/* Clean User-First Header (hidden when embedded inside unified CockpitShell) */}
      {!embedded && (
      <header
        style={{
          background: '#0f172a',
          color: '#f8fafc',
          padding: '12px 24px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 12,
          flexWrap: 'wrap',
          borderBottom: '1px solid #1e293b',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <div
            style={{
              width: 30,
              height: 30,
              borderRadius: 8,
              background: 'linear-gradient(135deg, #2563eb, #10b981)',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <Zap size={16} color="#fff" aria-hidden />
          </div>
          <div>
            <div style={{ fontSize: 14.5, fontWeight: 800, letterSpacing: '-0.01em' }}>
              Optimize My Model
            </div>
            <div style={{ fontSize: 11, color: '#94a3b8' }}>
              Simple 3-Step Inference Acceleration · JiuwenSwarm Software Factory
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <button
            type="button"
            onClick={() => {
              window.location.hash = cockpitHref('settings');
            }}
            data-testid="optimize-model-settings-btn"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '6px 11px',
              borderRadius: 8,
              border: '1px solid #334155',
              background: '#1e293b',
              color: '#e2e8f0',
              fontSize: 11.5,
              fontWeight: 600,
              cursor: 'pointer',
            }}
            title="Sign in to Codex, Gemini, or Antigravity (agy) and select which account runs Software Factory"
          >
            <span
              style={{
                width: 7,
                height: 7,
                borderRadius: '50%',
                background: modelPool ? (poolSummary.activeReady ? '#10b981' : '#f59e0b') : '#94a3b8',
              }}
            />
            <Settings size={12} aria-hidden />
            <span>
              {modelPool
                ? poolSummary.activeReady
                  ? `Settings · ${providerShortLabel(poolSummary.activeProvider)}`
                  : 'Settings · Sign In'
                : 'Settings'}
            </span>
          </button>

          <button
            type="button"
            onClick={() => setConnectLabOpen(true)}
            data-testid="optimize-connect-lab-btn"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '6px 11px',
              borderRadius: 8,
              border: '1px solid #334155',
              background: '#1e293b',
              color: '#e2e8f0',
              fontSize: 11.5,
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            <span
              style={{
                width: 7,
                height: 7,
                borderRadius: '50%',
                background: labOnline ? '#10b981' : '#f59e0b',
              }}
            />
            <Plug size={12} aria-hidden />
            <span>{labOnline ? 'GPU Lab Connected' : 'Connect GPU Lab'}</span>
          </button>

          <button
            type="button"
            onClick={onOpenDevCockpit}
            data-testid="optimize-open-dev-cockpit"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '6px 12px',
              borderRadius: 8,
              border: '1px solid #3b82f6',
              background: 'rgba(37, 99, 235, 0.16)',
              color: '#bfdbfe',
              fontSize: 11.5,
              fontWeight: 700,
              cursor: 'pointer',
            }}
          >
            <span>Open Developer Cockpit</span>
            <ArrowRight size={12} aria-hidden />
          </button>
        </div>
      </header>
      )}

      {(catalogError || snapshotError) && (
        <div
          role="alert"
          data-testid="optimize-server-error-banner"
          style={{
            background: '#fef2f2',
            borderBottom: '1px solid #fecaca',
            color: '#991b1b',
            padding: '10px 24px',
            fontSize: 12.5,
            fontWeight: 600,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
          }}
        >
          <span>{catalogError ?? snapshotError}</span>
          <button
            type="button"
            onClick={() => {
              setCatalogError(null);
              void refresh();
              void cockpitApi
                .getModels()
                .then((data) => {
                  setCatalog(data);
                  setCatalogError(null);
                  if (!modelInitialized) {
                    setPlan(defaultSimplePlan(data.models ?? [], plan.targetProfile));
                    setModelInitialized(true);
                  }
                })
                .catch(() => {
                  setCatalogError('Still unable to reach the Factory server. Verify the host URL and server status.');
                });
            }}
            style={{
              border: '1px solid #fca5a5',
              background: '#fff',
              color: '#991b1b',
              borderRadius: 6,
              padding: '4px 10px',
              fontSize: 11.5,
              fontWeight: 700,
              cursor: 'pointer',
            }}
          >
            Retry
          </button>
        </div>
      )}

      {/* Main 3-Step Container */}
      <main
        style={{
          width: '100%',
          maxWidth: 1080,
          margin: '0 auto',
          padding: embedded ? '8px 4px 40px' : '22px 20px 40px',
          display: 'flex',
          flexDirection: 'column',
          gap: 18,
          boxSizing: 'border-box',
          ...(embedded ? {} : { flex: '1 1 auto', minHeight: 0, overflowY: 'auto' as const }),
        }}
      >
        {/* STEP 1: Direct Optimization Setup */}
        <section
          className="ck-card"
          data-testid="optimize-step-1"
          style={{ padding: 18, borderTop: '3px solid #2563eb', display: 'flex', flexDirection: 'column', gap: 12 }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span className="ck-pill ck-pill-l1" style={{ fontWeight: 800 }}>STEP 1</span>
              <h1 style={{ margin: 0, fontSize: 16, fontWeight: 800, color: '#0f172a' }}>
                Pick Model &amp; Describe Your Goal
              </h1>
            </div>
            <span style={{ fontSize: 11.5, color: '#64748b' }}>
              Starts from the pinned engine baseline (llama.cpp) or carries over the best certified winner · exact parity guarded.
            </span>
          </div>

          {/* Inline Human-Readable Optimization Card */}
          <div
            data-testid="optimize-plan-card"
            style={{
              background: '#ffffff',
              border: '1px solid #bfdbfe',
              borderRadius: 10,
              padding: 16,
              display: 'flex',
              flexDirection: 'column',
              gap: 12,
            }}
          >
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 12 }}>
              <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 12, fontWeight: 700, color: '#0f172a' }}>
                <span>Model</span>
                <select
                  aria-label="Model"
                  data-testid="optimize-model-select"
                  value={plan.modelId}
                  onChange={(e) => handleChangeModel(e.target.value)}
                  style={{
                    padding: '9px 10px',
                    borderRadius: 8,
                    border: '1px solid #cbd5e1',
                    fontSize: 12.5,
                    background: '#fff',
                    color: '#0f172a',
                  }}
                >
                  {compatibleModels.length === 0 ? (
                    <option value={plan.modelId}>{plan.modelLabel}</option>
                  ) : (
                    compatibleModels.map((m) => (
                      <option key={m.model_id} value={m.model_id}>
                        {m.label}
                      </option>
                    ))
                  )}
                </select>
              </label>

              <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 12, fontWeight: 700, color: '#0f172a' }}>
                <span>Target Machine</span>
                <select
                  aria-label="Target Machine"
                  data-testid="optimize-target-select"
                  value={plan.targetProfile}
                  onChange={(e) => handleChangeTarget(e.target.value as HardwareProfileId)}
                  style={{
                    padding: '9px 10px',
                    borderRadius: 8,
                    border: '1px solid #cbd5e1',
                    fontSize: 12.5,
                    background: '#fff',
                    color: '#0f172a',
                  }}
                >
                  {hardwareOptions.map((hw) => (
                    <option key={hw.id} value={hw.id}>
                      {hw.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {/* Registered Models Status & Intuitive Add/Register Server Model Bar */}
            <div
              data-testid="optimize-model-registration-bar"
              style={{
                background: '#f8fafc',
                border: '1px solid #e2e8f0',
                borderRadius: 8,
                padding: '10px 12px',
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
                <div style={{ fontSize: 11.5, color: '#334155', display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <span>
                    <strong>{(catalog?.models ?? []).length}</strong> model(s) registered on server
                  </span>
                  {selectedModelEntry && (
                    <span className="ck-mono" style={{ color: '#059669', fontSize: 11 }}>
                      · {selectedModelEntry.packs?.length ?? 0} pack(s)
                      {selectedModelEntry.vram_gb ? ` · ~${selectedModelEntry.vram_gb} GB` : ''}
                    </span>
                  )}
                </div>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    onClick={() => void handleRescanModels()}
                    disabled={rescanningModels}
                    data-testid="optimize-rescan-models-btn"
                    className="ck-btn ck-btn-ghost"
                    style={{ padding: '4px 9px', fontSize: 11 }}
                  >
                    <RefreshCw size={11} aria-hidden />
                    <span>{rescanningModels ? 'Scanning…' : 'Rescan Server'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setRegisterOpen((v) => !v);
                      setRegMessage(null);
                    }}
                    data-testid="optimize-add-model-btn"
                    className="ck-btn ck-btn-ghost"
                    style={{ padding: '4px 9px', fontSize: 11 }}
                  >
                    <FolderPlus size={11} aria-hidden />
                    <span>{registerOpen ? 'Close' : 'Add / Register Model'}</span>
                  </button>
                </div>
              </div>

              {registerOpen && (
                <div
                  data-testid="optimize-register-model-panel"
                  style={{
                    borderTop: '1px solid #e2e8f0',
                    paddingTop: 10,
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 8,
                    fontSize: 11.5,
                  }}
                >
                  <div style={{ color: '#475569', lineHeight: 1.45 }}>
                    <strong>How to add a new model:</strong> Place the downloaded GGUF weights on the server under{' '}
                    <code className="ck-mono" style={{ background: '#e2e8f0', padding: '1px 5px', borderRadius: 4 }}>
                      {serverWeightsHint}
                    </code>
                    , then enter that server path below (or enter a Hugging Face repo ID to register a download request).
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 8 }}>
                    <input
                      type="text"
                      value={regLabel}
                      onChange={(e) => setRegLabel(e.target.value)}
                      placeholder="Display name (e.g. Qwen3-Coder-30B)"
                      style={{ padding: '7px 9px', borderRadius: 6, border: '1px solid #cbd5e1', fontSize: 12 }}
                    />
                    <input
                      type="text"
                      value={regLocalPath}
                      onChange={(e) => setRegLocalPath(e.target.value)}
                      placeholder={`Server path (e.g. ${serverWeightsHint})`}
                      data-testid="optimize-register-local-path"
                      style={{ padding: '7px 9px', borderRadius: 6, border: '1px solid #cbd5e1', fontSize: 12 }}
                    />
                    <input
                      type="text"
                      value={regHfRepo}
                      onChange={(e) => setRegHfRepo(e.target.value)}
                      placeholder="Or HF repo ID (e.g. org/model-GGUF)"
                      data-testid="optimize-register-hf-repo"
                      style={{ padding: '7px 9px', borderRadius: 6, border: '1px solid #cbd5e1', fontSize: 12 }}
                    />
                    <input
                      type="text"
                      value={regQuant}
                      onChange={(e) => setRegQuant(e.target.value)}
                      placeholder="Quant (optional, e.g. Q4_K_M)"
                      style={{ padding: '7px 9px', borderRadius: 6, border: '1px solid #cbd5e1', fontSize: 12 }}
                    />
                  </div>
                  {regMessage && (
                    <div role="alert" style={{ color: '#b91c1c', fontSize: 11.5, fontWeight: 600 }}>
                      {regMessage}
                    </div>
                  )}
                  <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
                    <button
                      type="button"
                      disabled={regSubmitting}
                      onClick={() => void handleRegisterModel()}
                      data-testid="optimize-register-submit-btn"
                      className="ck-btn ck-btn-l1"
                      style={{ padding: '5px 12px', fontSize: 11.5 }}
                    >
                      {regSubmitting ? 'Registering…' : 'Register Model'}
                    </button>
                  </div>
                </div>
              )}
            </div>

            <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 12, fontWeight: 700, color: '#0f172a' }}>
              <span>Optimization Goal</span>
              <textarea
                rows={2}
                value={plan.goal}
                onChange={(e) => {
                  setGoalManuallyEdited(true);
                  setPlan((prev) => ({ ...prev, goal: e.target.value }));
                }}
                data-testid="optimize-goal-input"
                style={{
                  padding: '9px 11px',
                  borderRadius: 8,
                  border: '1px solid #cbd5e1',
                  fontSize: 12.5,
                  color: '#0f172a',
                  resize: 'vertical',
                  fontFamily: 'inherit',
                }}
              />
            </label>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
              <span style={{ fontSize: 11, color: '#64748b' }}>Quick fill:</span>
              {dynamicQuickPrompts.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => {
                    setGoalManuallyEdited(true);
                    setPlan((prev) => ({ ...prev, goal: q }));
                  }}
                  style={{
                    border: '1px solid #e2e8f0',
                    background: '#f8fafc',
                    color: '#334155',
                    borderRadius: 999,
                    padding: '3px 10px',
                    fontSize: 11,
                    cursor: 'pointer',
                  }}
                >
                  {q}
                </button>
              ))}
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                <span style={{ fontSize: 11.5, fontWeight: 700, color: '#475569' }}>Time Budget:</span>
                {(Object.keys(SIMPLE_BUDGET_PRESETS) as SimpleBudgetPresetId[]).map((bid) => {
                  const preset = SIMPLE_BUDGET_PRESETS[bid];
                  const active = plan.budgetId === bid;
                  return (
                    <button
                      key={bid}
                      type="button"
                      onClick={() => setPlan((prev) => ({ ...prev, budgetId: bid }))}
                      data-testid={`optimize-budget-${bid}`}
                      style={{
                        padding: '5px 11px',
                        borderRadius: 999,
                        border: `1px solid ${active ? '#2563eb' : '#cbd5e1'}`,
                        background: active ? '#eff6ff' : '#fff',
                        color: active ? '#1d4ed8' : '#475569',
                        fontSize: 11.5,
                        fontWeight: active ? 700 : 500,
                        cursor: 'pointer',
                      }}
                    >
                      {preset.label}
                    </button>
                  );
                })}
                <span className="ck-pill ck-pill-l2" style={{ fontSize: 10.5 }}>
                  <ShieldCheck size={11} aria-hidden style={{ marginRight: 3 }} />
                  Exact Accuracy Guard
                </span>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                <span style={{ fontSize: 11.5, fontWeight: 700, color: '#475569' }}>Starting Point:</span>
                <button
                  type="button"
                  onClick={() => setStartFromBest(true)}
                  data-testid="optimize-start-best"
                  title={
                    bestCertifiedParentWinner
                      ? `Build on top of the best previously certified winner (${bestCertifiedParentWinner})`
                      : 'Starts from stock baseline until a certified winner exists'
                  }
                  style={{
                    padding: '5px 11px',
                    borderRadius: 999,
                    border: `1px solid ${startFromBest ? '#059669' : '#cbd5e1'}`,
                    background: startFromBest ? '#ecfdf5' : '#fff',
                    color: startFromBest ? '#047857' : '#475569',
                    fontSize: 11.5,
                    fontWeight: startFromBest ? 700 : 500,
                    cursor: 'pointer',
                  }}
                >
                  Continue from Best Winner
                </button>
                <button
                  type="button"
                  onClick={() => setStartFromBest(false)}
                  data-testid="optimize-start-stock"
                  title="Start fresh from the pinned stock llama.cpp baseline"
                  style={{
                    padding: '5px 11px',
                    borderRadius: 999,
                    border: `1px solid ${!startFromBest ? '#2563eb' : '#cbd5e1'}`,
                    background: !startFromBest ? '#eff6ff' : '#fff',
                    color: !startFromBest ? '#1d4ed8' : '#475569',
                    fontSize: 11.5,
                    fontWeight: !startFromBest ? 700 : 500,
                    cursor: 'pointer',
                  }}
                >
                  Fresh Stock Engine
                </button>
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
              <label
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 8,
                  fontSize: 11.5,
                  fontWeight: 700,
                  color: '#475569',
                  flex: '1 1 260px',
                  maxWidth: 420,
                }}
              >
                <span style={{ whiteSpace: 'nowrap' }}>Your Name:</span>
                <input
                  type="text"
                  value={operatorLabel}
                  onChange={(e) => handleOperatorLabelChange(e.target.value)}
                  placeholder="Your name (optional, for multi-user runs)"
                  data-testid="optimize-operator-label-input"
                  style={{
                    flex: '1 1 auto',
                    minWidth: 180,
                    padding: '6px 10px',
                    borderRadius: 7,
                    border: '1px solid #cbd5e1',
                    fontSize: 12,
                    color: '#0f172a',
                    background: '#fff',
                    fontWeight: 500,
                  }}
                />
              </label>

              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                {progress.isRunning && activeCampaign && (
                  <>
                    <button
                      type="button"
                      className="ck-btn ck-btn-ghost"
                      disabled={
                        activeStopping ||
                        activeStoppingNow ||
                        activeCampaign.stop_after_current ||
                        activeCampaign.status === 'cancelling'
                      }
                      onClick={() => void handleStopOptimization()}
                      data-testid="optimize-stop-btn"
                    >
                      <Square size={12} aria-hidden />
                      <span>
                        {activeStopping
                          ? 'Stopping…'
                          : activeCampaign.stop_after_current
                            ? 'Stopping After Round…'
                            : 'Stop After Round'}
                      </span>
                    </button>
                    <button
                      type="button"
                      className="ck-btn"
                      disabled={activeStoppingNow || activeCampaign.status === 'cancelling'}
                      onClick={() => void handleStopNowOptimization()}
                      data-testid="optimize-stop-now-btn"
                      style={{
                        background: '#fee2e2',
                        color: '#b91c1c',
                        border: '1px solid #fca5a5',
                      }}
                    >
                      <Square size={12} aria-hidden />
                      <span>
                        {activeStoppingNow || activeCampaign.status === 'cancelling'
                          ? 'Cancelling…'
                          : 'Stop Now'}
                      </span>
                    </button>
                  </>
                )}
                <button
                  type="button"
                  className="ck-btn ck-btn-l2"
                  disabled={submitting || Boolean(blockerMessage)}
                  title={blockerMessage ?? undefined}
                  onClick={() => void handleStartOptimization()}
                  data-testid="optimize-start-btn"
                  style={{ padding: '9px 18px', fontSize: 13, fontWeight: 800 }}
                >
                  <Play size={13} aria-hidden />
                  <span>
                    {submitting
                      ? 'Starting…'
                      : activeRunCount >= maxConcurrentRuns && activeRunCount > 0
                        ? 'Queue Optimization'
                        : activeRunCount > 0
                          ? 'Start Another Run'
                          : 'Start Optimization'}
                  </span>
                </button>
              </div>
            </div>

            {(launchError || blockerMessage) && (
              <div
                role="alert"
                data-testid="optimize-error-banner"
                style={{
                  padding: '10px 12px',
                  borderRadius: 8,
                  border: '1px solid #fca5a5',
                  background: '#fef2f2',
                  color: '#991b1b',
                  fontSize: 12,
                  fontWeight: 600,
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: 10,
                  flexWrap: 'wrap',
                }}
              >
                <span>{launchError || blockerMessage}</span>
                <button
                  type="button"
                  className="ck-btn ck-btn-ghost"
                  onClick={() => setConnectLabOpen(true)}
                  style={{ padding: '4px 10px', fontSize: 11 }}
                >
                  Open Connect Lab
                </button>
              </div>
            )}

            {launchNotice && !launchError && (
              <div
                role="status"
                data-testid="optimize-launch-status"
                style={{
                  padding: '8px 12px',
                  borderRadius: 8,
                  border: '1px solid #bbf7d0',
                  background: '#f0fdf4',
                  color: '#166534',
                  fontSize: 12,
                  fontWeight: 600,
                }}
              >
                {launchNotice}
              </div>
            )}
          </div>
        </section>

        {/* STEP 2: Plain-English 4-Step Progress */}
        <section className="ck-card" data-testid="optimize-step-2" style={{ padding: 20 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 14 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span className="ck-pill ck-pill-l1" style={{ fontWeight: 800 }}>STEP 2</span>
              <h2 style={{ margin: 0, fontSize: 15, fontWeight: 800, color: '#0f172a' }}>
                Live Optimization Progress
              </h2>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <span
                className={`ck-pill ${
                  progress.stage === 'ready'
                    ? 'ck-pill-l2'
                    : progress.stage === 'failed'
                      ? 'ck-pill-danger'
                      : progress.stage === 'awaiting_lifecycle'
                        ? 'ck-pill-amber'
                        : progress.isRunning
                          ? 'ck-pill-l1'
                          : 'ck-pill-muted'
                }`}
                data-testid="optimize-progress-badge"
              >
                {progress.headline}
              </span>
              <button
                type="button"
                className="ck-btn ck-btn-ghost"
                onClick={onOpenDevCockpit}
                data-testid="optimize-step2-inspect-cockpit-btn"
                style={{ padding: '5px 10px', fontSize: 11.5, fontWeight: 700, color: '#2563eb' }}
              >
                <span>Inspect Live Progress in Cockpit →</span>
              </button>
            </div>
          </div>

          {stripCampaigns.length > 0 && (
            <div
              data-testid="optimize-multi-run-strip"
              style={{
                marginBottom: 14,
                border: '1px solid #e2e8f0',
                borderRadius: 10,
                background: '#f8fafc',
                padding: '10px 12px',
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}
            >
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: 6,
                  fontSize: 11.5,
                  fontWeight: 700,
                  color: '#334155',
                }}
              >
                <span>
                  Active &amp; Queued Runs · {activeRunCount} running · {queuedRunCount} queued · max {maxConcurrentRuns} concurrent
                </span>
                {activeCampaign && (
                  <span style={{ fontSize: 11, fontWeight: 500, color: '#64748b' }}>
                    Viewing:{' '}
                    <code className="ck-mono" style={{ color: '#0f172a', fontWeight: 700 }}>
                      {String(activeCampaign.campaign_id ?? '').length > 18
                        ? `${String(activeCampaign.campaign_id ?? '').slice(0, 18)}…`
                        : String(activeCampaign.campaign_id ?? 'run')}
                    </code>
                  </span>
                )}
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {stripCampaigns.map((c) => {
                  const cid = String(c.campaign_id ?? '');
                  const isFocused = activeCampaign?.campaign_id === c.campaign_id;
                  const shortId = cid.length > 18 ? `${cid.slice(0, 18)}…` : cid;
                  const fifoIdx = queuedOrderIds.indexOf(c.campaign_id);
                  const queueIdx = c.status === 'queued'
                    ? (fifoIdx >= 0 ? fifoIdx : queuedCampaigns.findIndex((q) => q.campaign_id === c.campaign_id))
                    : -1;
                  const statusLabel =
                    c.status === 'running'
                      ? 'Running'
                      : c.status === 'queued'
                        ? `Queued #${queueIdx >= 0 ? queueIdx + 1 : 1}`
                        : c.status === 'stopping_after_current'
                          ? 'Stopping'
                          : c.status === 'cancelling'
                            ? 'Cancelling…'
                            : c.status === 'cancelled'
                              ? 'Cancelled'
                              : c.status === 'awaiting_lifecycle'
                                ? 'Awaiting Lifecycle'
                                : c.status === 'completed'
                                  ? 'Completed'
                                  : c.status === 'failed'
                                    ? 'Failed'
                                    : c.status === 'stopped_gracefully'
                                      ? 'Stopped'
                                      : c.status;
                  const statusPillClass =
                    c.status === 'running'
                      ? 'ck-pill-l1'
                      : c.status === 'queued' ||
                          c.status === 'stopping_after_current' ||
                          c.status === 'cancelling' ||
                          c.status === 'awaiting_lifecycle'
                        ? 'ck-pill-amber'
                        : c.status === 'completed'
                          ? 'ck-pill-l2'
                          : c.status === 'failed'
                            ? 'ck-pill-danger'
                            : 'ck-pill-muted';
                  const canStopGraceful = c.status === 'running' || c.status === 'queued';
                  const canStopNow =
                    c.status === 'running' || c.status === 'queued' || c.status === 'stopping_after_current';
                  const isStoppingThis = Boolean(stoppingCampaignIds[c.campaign_id]);
                  const isStoppingNowThis = Boolean(stoppingNowCampaignIds[c.campaign_id]);
                  return (
                    <div
                      key={c.campaign_id}
                      data-testid={`optimize-run-row-${c.campaign_id}`}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        flexWrap: 'wrap',
                        gap: 8,
                        padding: '5px 8px',
                        borderRadius: 8,
                        border: `1px solid ${isFocused ? '#2563eb' : '#e2e8f0'}`,
                        background: isFocused ? '#eff6ff' : '#ffffff',
                        fontSize: 11.5,
                      }}
                    >
                      <button
                        type="button"
                        onClick={() => setSelectedCampaignId(c.campaign_id)}
                        aria-pressed={isFocused}
                        title={`Focus progress tracker on ${c.campaign_id}`}
                        style={{
                          flex: '1 1 auto',
                          minWidth: 0,
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          flexWrap: 'wrap',
                          gap: 8,
                          padding: '2px 2px',
                          border: 'none',
                          background: 'transparent',
                          cursor: 'pointer',
                          textAlign: 'left',
                          color: 'inherit',
                          font: 'inherit',
                        }}
                      >
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', minWidth: 0 }}>
                          <code className="ck-mono" style={{ fontWeight: 700, color: '#0f172a', fontSize: 11.5 }} title={c.campaign_id}>
                            {shortId}
                          </code>
                          {c.submitted_by && c.submitted_by.trim() && (
                            <span
                              className="ck-pill ck-pill-muted"
                              style={{ fontSize: 10.5, fontWeight: 700, color: '#334155' }}
                            >
                              {c.submitted_by.trim()}
                            </span>
                          )}
                          {c.target_profile && (
                            <span style={{ fontSize: 11, color: '#64748b' }}>
                              {c.target_profile}
                            </span>
                          )}
                        </span>
                        <span className={`ck-pill ${statusPillClass}`} style={{ fontSize: 10.5 }}>
                          {statusLabel}
                        </span>
                      </button>
                      {canStopGraceful && (
                        <button
                          type="button"
                          className="ck-btn ck-btn-ghost"
                          disabled={isStoppingThis || isStoppingNowThis}
                          data-testid={`optimize-run-stop-${c.campaign_id}`}
                          onClick={() => void handleStopCampaign(c.campaign_id)}
                          style={{ padding: '3px 8px', fontSize: 11, flexShrink: 0 }}
                        >
                          <Square size={10} aria-hidden />
                          <span>{isStoppingThis ? 'Stopping…' : 'Stop'}</span>
                        </button>
                      )}
                      {canStopNow && (
                        <button
                          type="button"
                          className="ck-btn"
                          disabled={isStoppingNowThis}
                          data-testid={`optimize-run-stop-now-${c.campaign_id}`}
                          onClick={() => void handleStopNowCampaign(c.campaign_id)}
                          style={{
                            padding: '3px 8px',
                            fontSize: 11,
                            flexShrink: 0,
                            background: '#fee2e2',
                            color: '#b91c1c',
                            border: '1px solid #fca5a5',
                          }}
                        >
                          <Square size={10} aria-hidden />
                          <span>{isStoppingNowThis ? 'Cancelling…' : 'Stop Now'}</span>
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div
            data-testid="optimize-progress-stepper"
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(4, minmax(0, 1fr))',
              gap: 10,
              marginBottom: 12,
            }}
          >
            {PROGRESS_STEPS.map((step, idx) => {
              const isDone = progress.stage === 'ready' || (progress.activeStepIndex > idx && progress.stage !== 'failed');
              const isCurrent = progress.activeStepIndex === idx && progress.stage !== 'ready';
              const isFailed = progress.stage === 'failed' && progress.activeStepIndex === idx;
              return (
                <div
                  key={step.key}
                  data-testid={`optimize-stage-${step.key}`}
                  style={{
                    padding: '10px 12px',
                    borderRadius: 9,
                    border: `1.5px solid ${
                      isFailed ? '#ef4444' : isDone ? '#10b981' : isCurrent ? '#2563eb' : '#e2e8f0'
                    }`,
                    background: isFailed ? '#fef2f2' : isDone ? '#ecfdf5' : isCurrent ? '#eff6ff' : '#f8fafc',
                    display: 'flex',
                    alignItems: 'center',
                    gap: 8,
                  }}
                >
                  <span
                    style={{
                      width: 22,
                      height: 22,
                      borderRadius: '50%',
                      display: 'inline-flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      fontSize: 11,
                      fontWeight: 800,
                      flexShrink: 0,
                      background: isFailed ? '#dc2626' : isDone ? '#059669' : isCurrent ? '#2563eb' : '#cbd5e1',
                      color: '#fff',
                    }}
                  >
                    {isDone ? '✓' : idx + 1}
                  </span>
                  <span style={{ fontSize: 12, fontWeight: 700, color: isFailed ? '#991b1b' : '#0f172a' }}>
                    {step.label}
                  </span>
                </div>
              );
            })}
          </div>

          <div style={{ fontSize: 12.2, color: progress.stage === 'failed' ? '#991b1b' : '#475569' }}>
            {progress.detail}
          </div>
          {progress.remediationHint && (
            <div
              role="alert"
              style={{
                marginTop: 8,
                padding: '8px 10px',
                borderRadius: 8,
                background: '#fffbeb',
                border: '1px solid #fde68a',
                color: '#92400e',
                fontSize: 11.8,
              }}
            >
              {progress.remediationHint}
            </div>
          )}
        </section>

        {/* STEP 3: Results Card (Before vs After, Speedup, Parity Verified) */}
        <section className="ck-card" data-testid="optimize-step-3" style={{ padding: 20, borderTop: '3px solid #10b981' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 14 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span className="ck-pill ck-pill-l2" style={{ fontWeight: 800 }}>STEP 3</span>
              <h2 style={{ margin: 0, fontSize: 15, fontWeight: 800, color: '#0f172a' }}>
                Verified Speedup Results
              </h2>
            </div>
            {bestResult && (
              <span className="ck-pill ck-pill-l2" data-testid="optimize-parity-badge">
                <CheckCircle2 size={11} aria-hidden style={{ marginRight: 4 }} />
                {bestResult.parityVerified ? 'Parity Verified' : 'Measurement Recorded'}
              </span>
            )}
          </div>

          {!bestResult ? (
            <div
              data-testid={loading && !snapshot ? 'optimize-results-loading' : 'optimize-results-empty'}
              style={{
                padding: '22px 16px',
                borderRadius: 10,
                border: '1px dashed #cbd5e1',
                background: '#f8fafc',
                textAlign: 'center',
                color: '#475569',
              }}
            >
              <div style={{ fontSize: 13, fontWeight: 700, color: '#0f172a' }}>
                {loading && !snapshot
                  ? 'Loading verified GPU results…'
                  : 'No verified results for this hardware target yet'}
              </div>
              <div style={{ fontSize: 11.8, color: '#64748b', marginTop: 4 }}>
                {loading && !snapshot
                  ? 'Reading live benchmark measurements from the GPU Lab.'
                  : <>Click <strong>Start Optimization</strong> above to measure real Before vs. After token speed and accuracy parity on GPU.</>}
              </div>
            </div>
          ) : (
            <>
              <div
                data-testid="optimize-results-card"
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))',
                  gap: 12,
                }}
              >
                <div style={{ background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: 10, padding: '14px 16px' }}>
                  <div style={{ fontSize: 11, fontWeight: 700, color: '#64748b', textTransform: 'uppercase' }}>
                    Before (Stock Engine)
                  </div>
                  <div style={{ fontSize: 24, fontWeight: 800, color: '#334155', marginTop: 4 }} data-testid="optimize-before-toks">
                    {bestResult.beforeTokS.toFixed(1)} <span style={{ fontSize: 13, fontWeight: 600 }}>tok/s</span>
                  </div>
                  <div style={{ fontSize: 11, color: '#64748b', marginTop: 2 }}>Baseline measurement</div>
                </div>

                <div style={{ background: '#ecfdf5', border: '1px solid #a7f3d0', borderRadius: 10, padding: '14px 16px' }}>
                  <div style={{ fontSize: 11, fontWeight: 700, color: '#047857', textTransform: 'uppercase' }}>
                    After (Optimized)
                  </div>
                  <div style={{ fontSize: 24, fontWeight: 800, color: '#065f46', marginTop: 4 }} data-testid="optimize-after-toks">
                    {bestResult.afterTokS.toFixed(1)} <span style={{ fontSize: 13, fontWeight: 600 }}>tok/s</span>
                  </div>
                  <div style={{ fontSize: 11, color: '#047857', marginTop: 2 }}>{bestResult.modelLabel}</div>
                </div>

                <div style={{ background: '#eff6ff', border: '1px solid #bfdbfe', borderRadius: 10, padding: '14px 16px' }}>
                  <div style={{ fontSize: 11, fontWeight: 700, color: '#1d4ed8', textTransform: 'uppercase' }}>
                    Verified Speedup
                  </div>
                  <div style={{ fontSize: 24, fontWeight: 800, color: '#1e3a8a', marginTop: 4 }} data-testid="optimize-speedup-x">
                    {bestResult.speedupX.toFixed(2)}×
                  </div>
                  <div style={{ fontSize: 11, color: '#1d4ed8', marginTop: 2, display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                    <Cpu size={11} aria-hidden />
                    <span>{bestResult.hardwareLabel}</span>
                  </div>
                </div>
              </div>

              {recentImprovements.length > 1 && (
                <div
                  data-testid="optimize-recent-improvements"
                  style={{
                    marginTop: 12,
                    border: '1px solid #e2e8f0',
                    borderRadius: 10,
                    background: '#f8fafc',
                    padding: '10px 14px',
                  }}
                >
                  <div style={{ fontSize: 11, fontWeight: 700, color: '#475569', textTransform: 'uppercase', marginBottom: 6 }}>
                    Recent Measured Improvements
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {recentImprovements.map((row, idx) => (
                      <div
                        key={`${row.modelLabel}-${row.updatedAtIso ?? idx}`}
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          flexWrap: 'wrap',
                          gap: 8,
                          fontSize: 12,
                          color: '#0f172a',
                          paddingTop: idx > 0 ? 6 : 0,
                          borderTop: idx > 0 ? '1px solid #e2e8f0' : 'none',
                        }}
                      >
                        <span style={{ fontWeight: 700 }}>{row.modelLabel}</span>
                        <span style={{ color: '#475569' }}>
                          {row.beforeTokS.toFixed(1)} → <strong style={{ color: '#065f46' }}>{row.afterTokS.toFixed(1)} tok/s</strong>
                        </span>
                        <span className="ck-pill ck-pill-l2" style={{ fontSize: 10.5 }}>
                          {row.speedupX.toFixed(2)}× {row.parityVerified ? '· Parity Verified' : ''}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}

          <div
            style={{
              marginTop: 14,
              paddingTop: 12,
              borderTop: '1px solid #e2e8f0',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 8,
            }}
          >
            <span style={{ fontSize: 11.5, color: '#64748b' }}>
              Need full Roofline charts, TaskGraph verification, or Lab custody logs?
            </span>
            <button
              type="button"
              className="ck-btn ck-btn-ghost"
              onClick={onOpenDevCockpit}
              data-testid="optimize-footer-dev-cockpit-link"
              style={{ fontWeight: 700, color: '#2563eb' }}
            >
              <span>Open Developer Cockpit →</span>
            </button>
          </div>
        </section>
      </main>

      <ConnectLabModal
        open={connectLabOpen}
        currentLabStatus={snapshot?.loops.lab.status ?? null}
        onClose={() => setConnectLabOpen(false)}
        onSaved={(summary) => {
          showToast(summary);
          void refresh();
        }}
      />
      {toast && <div className="ck-toast">{toast}</div>}
    </div>
  );
}
