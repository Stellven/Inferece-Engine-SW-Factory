import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  KeyRound,
  LogIn,
  LogOut,
  Plug,
  RefreshCw,
  Settings,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import {
  cockpitApi,
  type ModelProviderId,
  type ModelProvidersSnapshot,
  type ModelProviderStatus,
  type ModelProviderTestResult,
} from './cockpitApi';
import {
  activePoolSummary,
  defaultModelForProvider,
  isProviderOAuthEnabled,
  providerBadgeSpec,
  providerDisplayTitle,
  providerErrorHint,
  providerShortLabel,
} from './modelSettingsModel';

interface CockpitSettingsPanelProps {
  onBackToFactory: () => void;
  onOpenConnectLab?: () => void;
  onNotify?: (message: string) => void;
  onPoolUpdated?: (snapshot: ModelProvidersSnapshot) => void;
}

const ROLE_LABELS: Array<{ key: string; label: string }> = [
  { key: 'intent', label: 'Intent Compiler' },
  { key: 'planner', label: 'TaskGraph Planner' },
  { key: 'scheduler', label: 'Scheduler' },
  { key: 'actor', label: 'Code Actor' },
  { key: 'reviewer', label: 'Reviewer' },
];

export function CockpitSettingsPanel({
  onBackToFactory,
  onOpenConnectLab,
  onNotify,
  onPoolUpdated,
}: CockpitSettingsPanelProps) {
  const [pool, setPool] = useState<ModelProvidersSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [busyProvider, setBusyProvider] = useState<ModelProviderId | 'routing' | null>(null);
  const [feedback, setFeedback] = useState<{ tone: 'ok' | 'error' | 'warn'; text: string } | null>(null);

  // Per-provider local UI state
  const [selectedModels, setSelectedModels] = useState<Record<ModelProviderId, string>>({
    codex: 'gpt-6.2-sol',
    gemini: 'gemini-3.1-pro-preview',
    agy: 'gemini-3.1-pro-preview',
  });
  const [oauthCode, setOauthCode] = useState('');
  const [showGeminiApiKey, setShowGeminiApiKey] = useState(false);
  const [geminiApiKey, setGeminiApiKey] = useState('');
  const [testResults, setTestResults] = useState<Partial<Record<ModelProviderId, ModelProviderTestResult>>>({});

  // Advanced routing drawer (collapsed by default for non-technical users)
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [failoverEnabled, setFailoverEnabled] = useState(false);
  const [roleModels, setRoleModels] = useState<Record<string, string>>({});

  const onPoolUpdatedRef = useRef(onPoolUpdated);
  useEffect(() => {
    onPoolUpdatedRef.current = onPoolUpdated;
  }, [onPoolUpdated]);

  const applySnapshot = useCallback((snap: ModelProvidersSnapshot) => {
    setPool(snap);
    setFailoverEnabled(Boolean(snap?.routing?.failover_enabled));
    setRoleModels({ ...(snap?.routing?.role_models || {}) });
    setSelectedModels((prev) => ({
      codex:
        snap?.routing?.default_provider === 'codex' && snap?.routing?.default_model
          ? snap.routing.default_model
          : snap?.providers?.codex?.models?.[0] || prev.codex || 'gpt-6.2-sol',
      gemini:
        snap?.routing?.default_provider === 'gemini' && snap?.routing?.default_model
          ? snap.routing.default_model
          : snap?.providers?.gemini?.models?.[0] || prev.gemini || 'gemini-3.1-pro-preview',
      agy:
        snap?.routing?.default_provider === 'agy' && snap?.routing?.default_model
          ? snap.routing.default_model
          : snap?.providers?.agy?.models?.[0] ||
            snap?.routing?.agy_models?.[0] ||
            prev.agy ||
            'gemini-3.1-pro-preview',
    }));
    onPoolUpdatedRef.current?.(snap);
  }, []);

  const inFlightRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);

  const fetchPool = useCallback(
    async (signal?: AbortSignal, options?: { skipIfInFlight?: boolean }) => {
      if (signal?.aborted) return;
      if (options?.skipIfInFlight && inFlightRef.current && !inFlightRef.current.signal.aborted) {
        return;
      }
      if (!options?.skipIfInFlight) {
        inFlightRef.current?.abort();
      }
      const ctrl = new AbortController();
      const abortOnExternal = () => ctrl.abort();
      signal?.addEventListener('abort', abortOnExternal, { once: true });
      inFlightRef.current = ctrl;
      try {
        const snap = await cockpitApi.getModelProviders(ctrl.signal);
        if (ctrl.signal.aborted || !mountedRef.current) return;
        applySnapshot(snap);
        setLoadError(null);
      } catch (err) {
        if (ctrl.signal.aborted || !mountedRef.current) return;
        setLoadError(err instanceof Error ? err.message : 'Failed to load model settings.');
      } finally {
        signal?.removeEventListener('abort', abortOnExternal);
        if (inFlightRef.current === ctrl) {
          inFlightRef.current = null;
        }
        if (mountedRef.current) setLoading(false);
      }
    },
    [applySnapshot],
  );

  useEffect(() => {
    mountedRef.current = true;
    const controller = new AbortController();
    void fetchPool(controller.signal);
    return () => {
      mountedRef.current = false;
      controller.abort();
      inFlightRef.current?.abort();
      inFlightRef.current = null;
    };
  }, [fetchPool]);

  // Poll automatically while any provider is in an active OAuth sign-in flow
  const anySigningIn =
    pool?.providers?.codex?.state === 'signing_in' ||
    pool?.providers?.gemini?.state === 'signing_in' ||
    pool?.providers?.agy?.state === 'signing_in';
  useEffect(() => {
    if (!anySigningIn) return;
    const controller = new AbortController();
    const timer = window.setInterval(() => {
      void fetchPool(controller.signal, { skipIfInFlight: true });
    }, 2500);
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [anySigningIn, fetchPool]);

  const summary = activePoolSummary(pool);

  const activateProvider = async (provider: ModelProviderId, explicitModel?: string) => {
    const model = explicitModel || selectedModels[provider] || defaultModelForProvider(pool, provider);
    setBusyProvider(provider);
    setFeedback(null);
    try {
      const res = await cockpitApi.saveModelProvidersRouting({
        default_provider: provider,
        default_model: model,
        failover_enabled: failoverEnabled,
        role_models: roleModels,
      });
      if (!res.ok) {
        setFeedback({ tone: res.readOnly ? 'warn' : 'error', text: res.detail || 'Could not switch active account.' });
        return;
      }
      if (res.snapshot) {
        applySnapshot(res.snapshot);
      } else {
        await fetchPool();
      }
      const msg = `Software Factory is now set to run with ${providerDisplayTitle(provider)} (${model}).`;
      setFeedback({ tone: 'ok', text: msg });
      onNotify?.(msg);
    } finally {
      setBusyProvider(null);
    }
  };

  const handleStartLogin = async (provider: ModelProviderId) => {
    setBusyProvider(provider);
    setFeedback(null);
    try {
      const res = await cockpitApi.loginModelProvider(provider);
      if (!res.ok) {
        const hint = providerErrorHint(res.detail, provider) || res.detail || `Could not start ${provider} sign-in.`;
        setFeedback({ tone: res.readOnly ? 'warn' : 'error', text: hint });
        return;
      }
      await fetchPool();
      if (res.providerStatus?.auth_url) {
        setFeedback({
          tone: 'ok',
          text:
            provider === 'gemini'
              ? 'Google sign-in link is ready below. Open it in your browser, then paste the code or callback URL to finish.'
              : 'ChatGPT / Codex sign-in link is ready below. Click Open Sign-In Page to sign in.',
        });
      }
    } finally {
      setBusyProvider(null);
    }
  };

  const handleCompleteGeminiLogin = async () => {
    if (!oauthCode.trim()) {
      setFeedback({ tone: 'error', text: 'Paste the code or callback link from your Google sign-in tab first.' });
      return;
    }
    setBusyProvider('gemini');
    setFeedback(null);
    try {
      const attemptId = pool?.providers.gemini?.login_attempt_id;
      const res = await cockpitApi.completeModelProviderLogin('gemini', {
        code: oauthCode.trim(),
        login_attempt_id: attemptId,
      });
      if (!res.ok) {
        setFeedback({
          tone: res.readOnly ? 'warn' : 'error',
          text: providerErrorHint(res.detail, 'gemini') || res.detail || 'Could not complete Google sign-in.',
        });
        return;
      }
      setOauthCode('');
      await fetchPool();
      // Auto-select Gemini right away so the user can immediately run Software Factory with the account they just signed into
      if (res.providerStatus?.logged_in) {
        await activateProvider('gemini', selectedModels.gemini);
      } else {
        setFeedback({ tone: 'ok', text: 'Google sign-in submitted. Refreshing status…' });
      }
    } finally {
      setBusyProvider(null);
    }
  };

  const handleCancelLogin = async (provider: ModelProviderId) => {
    setBusyProvider(provider);
    setFeedback(null);
    try {
      await cockpitApi.cancelModelProviderLogin(provider, pool?.providers?.[provider]?.login_attempt_id);
      setOauthCode('');
      await fetchPool();
    } finally {
      setBusyProvider(null);
    }
  };

  const handleSaveGeminiApiKey = async () => {
    const key = geminiApiKey.trim();
    if (!key) {
      setFeedback({ tone: 'error', text: 'Paste your Gemini API key first.' });
      return;
    }
    setBusyProvider('gemini');
    setFeedback(null);
    try {
      const res = await cockpitApi.saveModelProviderApiKey('gemini', key);
      if (!res.ok) {
        setFeedback({
          tone: res.readOnly ? 'warn' : 'error',
          text: providerErrorHint(res.detail, 'gemini') || res.detail || 'Could not save Gemini API key.',
        });
        return;
      }
      setGeminiApiKey('');
      setShowGeminiApiKey(false);
      await fetchPool();
      // Auto-select Gemini so signing in immediately makes it usable for Software Factory
      await activateProvider('gemini', selectedModels.gemini);
    } finally {
      setBusyProvider(null);
    }
  };

  const handleLogout = async (provider: ModelProviderId) => {
    setBusyProvider(provider);
    setFeedback(null);
    try {
      const res = await cockpitApi.logoutModelProvider(provider);
      if (!res.ok) {
        setFeedback({ tone: res.readOnly ? 'warn' : 'error', text: res.detail || 'Could not sign out.' });
        return;
      }
      setTestResults((prev) => ({ ...prev, [provider]: undefined }));
      await fetchPool();
      setFeedback({ tone: 'ok', text: `Signed out of ${providerDisplayTitle(provider)}.` });
    } finally {
      setBusyProvider(null);
    }
  };

  const handleTest = async (provider: ModelProviderId) => {
    setBusyProvider(provider);
    setFeedback(null);
    try {
      const res = await cockpitApi.testModelProvider(provider, selectedModels[provider]);
      setTestResults((prev) => ({ ...prev, [provider]: res }));
    } finally {
      setBusyProvider(null);
    }
  };

  const handleSaveAdvanced = async () => {
    setBusyProvider('routing');
    setFeedback(null);
    try {
      const res = await cockpitApi.saveModelProvidersRouting({
        default_provider: summary.activeProvider,
        default_model: selectedModels[summary.activeProvider] || summary.activeModel,
        failover_enabled: failoverEnabled,
        role_models: roleModels,
      });
      if (!res.ok) {
        setFeedback({ tone: res.readOnly ? 'warn' : 'error', text: res.detail || 'Could not save routing settings.' });
        return;
      }
      if (res.snapshot) applySnapshot(res.snapshot);
      const msg = 'Saved model pool routing & failover preferences.';
      setFeedback({ tone: 'ok', text: msg });
      onNotify?.(msg);
    } finally {
      setBusyProvider(null);
    }
  };

  const renderProviderCard = (provider: ModelProviderId) => {
    const status: ModelProviderStatus | undefined = pool?.providers?.[provider];
    const badge = providerBadgeSpec(status);
    const isActive = summary.activeProvider === provider;
    const isBusy = busyProvider === provider;
    const isSignedIn = Boolean(status?.logged_in || status?.state === 'ready');
    const isSigningIn = status?.state === 'signing_in';
    const oauthAllowed = isProviderOAuthEnabled(status);
    const geminiApiKeyVisible = provider === 'gemini' && (showGeminiApiKey || (!oauthAllowed && !isSignedIn));
    const models = status?.models?.length
      ? status.models
      : provider === 'gemini'
        ? ['gemini-3.1-pro-preview', 'gemini-3-pro-preview', 'gemini-3.8-flash', 'gemini-3.5-flash', 'gemini-2.5-pro']
        : provider === 'agy'
          ? pool?.routing?.agy_models?.length
            ? pool.routing.agy_models
            : [selectedModels.agy || 'gemini-3.1-pro-preview']
          : ['gpt-6.2-sol', 'gpt-5.4', 'gpt-5.3-codex'];
    const currentModel = models.includes(selectedModels[provider]) ? selectedModels[provider] : models[0];
    const testRes = testResults[provider];

    const badgeStyle =
      badge.tone === 'ready'
        ? { background: '#ecfdf5', color: '#047857', borderColor: '#a7f3d0' }
        : badge.tone === 'info'
          ? { background: '#eff6ff', color: '#1d4ed8', borderColor: '#bfdbfe' }
          : badge.tone === 'warn'
            ? { background: '#fffbeb', color: '#b45309', borderColor: '#fde68a' }
            : { background: '#f1f5f9', color: '#475569', borderColor: '#cbd5e1' };

    return (
      <section
        key={provider}
        className="ck-card"
        data-testid={`provider-card-${provider}`}
        style={{
          padding: 20,
          border: isActive ? '2px solid #2563eb' : '1px solid var(--ck-border, #e2e8f0)',
          display: 'flex',
          flexDirection: 'column',
          gap: 14,
          background: '#ffffff',
        }}
      >
        {/* Header */}
        <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 10 }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <h3 style={{ margin: 0, fontSize: 15.5, fontWeight: 800, color: '#0f172a' }}>
                {providerDisplayTitle(provider)}
              </h3>
              {isActive && (
                <span
                  data-testid={`provider-active-pill-${provider}`}
                  style={{
                    fontSize: 10.5,
                    fontWeight: 800,
                    padding: '2px 8px',
                    borderRadius: 999,
                    background: '#eff6ff',
                    color: '#1d4ed8',
                    border: '1px solid #bfdbfe',
                  }}
                >
                  ACTIVE FOR FACTORY
                </span>
              )}
            </div>
            <div style={{ fontSize: 12, color: '#64748b', marginTop: 3 }}>
              {provider === 'gemini'
                ? 'Sign in with your Google account (or Gemini API key) to run Gemini models.'
                : provider === 'agy'
                  ? 'Connect through the Antigravity (agy) relay bridge to run Antigravity-routed models.'
                  : 'Sign in with your ChatGPT / OpenAI Codex account to run GPT / Codex models.'}
            </div>
          </div>
          <span
            data-testid={`provider-badge-${provider}`}
            style={{
              fontSize: 11,
              fontWeight: 700,
              padding: '3px 9px',
              borderRadius: 999,
              border: '1px solid',
              whiteSpace: 'nowrap',
              ...badgeStyle,
            }}
          >
            {badge.label}
          </span>
        </div>

        {/* Account / CLI info strip */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 8,
            padding: '9px 12px',
            borderRadius: 8,
            background: '#f8fafc',
            border: '1px solid #e2e8f0',
            fontSize: 12,
            color: '#334155',
          }}
        >
          <span>
            <strong>Account:</strong> {status?.account_hint || (isSignedIn ? 'Signed In' : 'Not signed in')}
          </span>
          <span style={{ color: '#64748b', fontSize: 11.2 }}>
            {status?.installed
              ? status.cli_version || 'CLI Ready'
              : 'CLI not installed on host'}
          </span>
        </div>

        {/* Model Selector (always visible so user can pick their model cleanly) */}
        <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 12, fontWeight: 700, color: '#334155' }}>
          <span>Model</span>
          <select
            value={currentModel}
            onChange={(e) => {
              const nextModel = e.target.value;
              setSelectedModels((prev) => ({ ...prev, [provider]: nextModel }));
              if (isActive && isSignedIn) {
                void activateProvider(provider, nextModel);
              }
            }}
            data-testid={`provider-model-select-${provider}`}
            style={{
              padding: '8px 10px',
              borderRadius: 8,
              border: '1px solid #cbd5e1',
              background: '#fff',
              color: '#0f172a',
              fontSize: 13,
              fontWeight: 600,
            }}
          >
            {models.map((mid) => (
              <option key={mid} value={mid}>
                {mid}
              </option>
            ))}
          </select>
        </label>

        {/* Active OAuth Sign-In Step */}
        {isSigningIn && (
          <div
            data-testid={`provider-oauth-box-${provider}`}
            style={{
              padding: 12,
              borderRadius: 10,
              border: '1px solid #93c5fd',
              background: '#eff6ff',
              display: 'flex',
              flexDirection: 'column',
              gap: 10,
            }}
          >
            <div style={{ fontSize: 12.2, fontWeight: 700, color: '#1e3a8a' }}>
              Finish signing in to {providerDisplayTitle(provider)}
            </div>
            {status?.auth_url ? (
              <a
                href={status.auth_url}
                target="_blank"
                rel="noopener noreferrer"
                data-testid={`provider-auth-url-${provider}`}
                className="ck-btn ck-btn-l1"
                style={{ textDecoration: 'none', width: 'fit-content' }}
              >
                <ExternalLink size={13} aria-hidden />
                <span>
                  {provider === 'gemini'
                    ? 'Open Google Sign-In'
                    : provider === 'agy'
                      ? 'Open Antigravity Sign-In'
                      : 'Open ChatGPT / Codex Sign-In'}
                </span>
              </a>
            ) : (
              <div style={{ fontSize: 11.8, color: '#1e40af' }}>Waiting for sign-in link from server…</div>
            )}
            {status?.user_code && (
              <div style={{ fontSize: 12, color: '#1e3a8a' }}>
                One-time code: <code style={{ fontWeight: 800 }}>{status.user_code}</code>
              </div>
            )}
            {provider === 'gemini' && (
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <input
                  type="text"
                  value={oauthCode}
                  onChange={(e) => setOauthCode(e.target.value)}
                  placeholder="Paste the code or callback link from your browser here…"
                  data-testid="provider-oauth-code-gemini"
                  style={{
                    flex: '1 1 200px',
                    padding: '7px 10px',
                    borderRadius: 8,
                    border: '1px solid #93c5fd',
                    fontSize: 12.5,
                    background: '#fff',
                  }}
                />
                <button
                  type="button"
                  className="ck-btn ck-btn-l2"
                  disabled={isBusy}
                  onClick={() => void handleCompleteGeminiLogin()}
                  data-testid="provider-complete-gemini"
                >
                  Finish Sign-In
                </button>
              </div>
            )}
            <div>
              <button
                type="button"
                className="ck-btn ck-btn-ghost"
                disabled={isBusy}
                onClick={() => void handleCancelLogin(provider)}
                data-testid={`provider-cancel-${provider}`}
                style={{ fontSize: 11.5 }}
              >
                <X size={12} aria-hidden />
                <span>Cancel Sign-In</span>
              </button>
            </div>
          </div>
        )}

        {/* Primary Action Row */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          {!isSignedIn ? (
            <button
              type="button"
              className={`ck-btn ${oauthAllowed ? 'ck-btn-l1' : 'ck-btn-ghost'}`}
              disabled={isBusy || !oauthAllowed}
              onClick={() => void handleStartLogin(provider)}
              data-testid={`provider-login-${provider}`}
              title={
                !oauthAllowed
                  ? 'Google OAuth is explicitly disabled on this host (FACTORY_GEMINI_ALLOW_OAUTH is enabled by default unless set to 0; unset it or set FACTORY_GEMINI_ALLOW_OAUTH=1 to re-enable).'
                  : undefined
              }
              style={{ padding: '9px 15px', fontSize: 12.8 }}
            >
              <LogIn size={13} aria-hidden />
              <span>
                {isBusy
                  ? 'Opening…'
                  : provider === 'gemini'
                    ? oauthAllowed
                      ? 'Sign In with Google / Gemini'
                      : 'Google OAuth Disabled by Server'
                    : provider === 'agy'
                      ? 'Connect Antigravity (agy)'
                      : 'Sign In with Codex'}
              </span>
            </button>
          ) : (
            <button
              type="button"
              className={`ck-btn ${isActive ? 'ck-btn-l2' : 'ck-btn-l1'}`}
              disabled={isBusy || isActive}
              onClick={() => void activateProvider(provider, currentModel)}
              data-testid={`provider-use-${provider}`}
              style={{ padding: '9px 15px', fontSize: 12.8 }}
            >
              <CheckCircle2 size={13} aria-hidden />
              <span>
                {isActive
                  ? `Using ${providerShortLabel(provider)} for Factory`
                  : `Use ${providerShortLabel(provider)} for Factory`}
              </span>
            </button>
          )}

          <button
            type="button"
            className="ck-btn ck-btn-ghost"
            disabled={isBusy}
            onClick={() => void handleTest(provider)}
            data-testid={`provider-test-${provider}`}
          >
            <RefreshCw size={12} aria-hidden />
            <span>Test</span>
          </button>

          {isSignedIn && (
            <button
              type="button"
              className="ck-btn ck-btn-ghost"
              disabled={isBusy}
              onClick={() => void handleLogout(provider)}
              data-testid={`provider-logout-${provider}`}
            >
              <LogOut size={12} aria-hidden />
              <span>Sign Out</span>
            </button>
          )}
        </div>

        {/* Gemini API Key sign-in (expanded automatically when host disables OAuth) */}
        {provider === 'gemini' && (
          <div>
            {!oauthAllowed && !isSignedIn ? (
              <div
                data-testid="provider-oauth-policy-note-gemini"
                style={{ fontSize: 11.8, color: '#475569', marginBottom: 6, lineHeight: 1.45 }}
              >
                Google browser OAuth is explicitly disabled on this server (<code>FACTORY_GEMINI_ALLOW_OAUTH</code> is enabled by default unless set to <code>0</code>). Paste a <strong>Gemini API Key</strong> below to connect immediately, or unset <code>FACTORY_GEMINI_ALLOW_OAUTH=0</code> (or set <code>FACTORY_GEMINI_ALLOW_OAUTH=1</code>) on the host to re-enable OAuth.
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setShowGeminiApiKey((v) => !v)}
                data-testid="provider-toggle-apikey-gemini"
                style={{
                  background: 'none',
                  border: 'none',
                  padding: 0,
                  color: '#2563eb',
                  fontSize: 11.8,
                  fontWeight: 700,
                  cursor: 'pointer',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 4,
                }}
              >
                <KeyRound size={12} aria-hidden />
                <span>{showGeminiApiKey ? 'Hide Gemini API Key option' : 'Or sign in with a Gemini API Key'}</span>
              </button>
            )}
            {geminiApiKeyVisible && (
              <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                <input
                  type="password"
                  value={geminiApiKey}
                  onChange={(e) => setGeminiApiKey(e.target.value)}
                  placeholder="AIza…"
                  autoComplete="off"
                  data-testid="provider-apikey-input-gemini"
                  style={{
                    flex: '1 1 200px',
                    padding: '7px 10px',
                    borderRadius: 8,
                    border: '1px solid #cbd5e1',
                    fontSize: 12.5,
                  }}
                />
                <button
                  type="button"
                  className="ck-btn ck-btn-l2"
                  disabled={isBusy}
                  onClick={() => void handleSaveGeminiApiKey()}
                  data-testid="provider-apikey-save-gemini"
                >
                  Save &amp; Connect
                </button>
              </div>
            )}
          </div>
        )}

        {/* Provider error / test probe feedback */}
        {status?.error && (
          <div
            style={{
              fontSize: 11.8,
              color: '#991b1b',
              background: '#fef2f2',
              border: '1px solid #fecaca',
              borderRadius: 8,
              padding: '8px 10px',
            }}
          >
            {providerErrorHint(status.error, provider)}
          </div>
        )}

        {testRes && (
          <div
            data-testid={`provider-test-result-${provider}`}
            style={{
              fontSize: 12,
              borderRadius: 8,
              padding: '9px 11px',
              border: `1px solid ${testRes.ok ? '#a7f3d0' : '#fde68a'}`,
              background: testRes.ok ? '#ecfdf5' : '#fffbeb',
              color: testRes.ok ? '#065f46' : '#92400e',
            }}
          >
            <div style={{ fontWeight: 700 }}>
              {testRes.ok
                ? `Connection OK (${testRes.model}${typeof testRes.latency_ms === 'number' ? ` · ${testRes.latency_ms} ms` : ''})`
                : testRes.detail || `Test failed (${testRes.error_code})`}
            </div>
            {!testRes.ok && testRes.remediation && (
              <div style={{ marginTop: 3, fontSize: 11.4 }}>{testRes.remediation}</div>
            )}
          </div>
        )}
      </section>
    );
  };

  return (
    <div
      data-testid="cockpit-settings-panel"
      style={{
        maxWidth: 1080,
        margin: '0 auto',
        display: 'flex',
        flexDirection: 'column',
        gap: 18,
        paddingBottom: 28,
      }}
    >
      {/* Top Hero Banner: Zero-Jargon Summary + Return to Run */}
      <section
        className="ck-card"
        data-testid="settings-active-summary"
        style={{
          padding: 20,
          borderTop: '3px solid #2563eb',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 14,
        }}
      >
        <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <Settings size={17} color="#2563eb" aria-hidden />
            <h2 style={{ margin: 0, fontSize: 17, fontWeight: 800, color: '#0f172a' }}>
              Model Account Settings
            </h2>
            <span
              className={`ck-pill ${summary.activeReady ? 'ck-pill-l2' : 'ck-pill-amber'}`}
              data-testid="settings-ready-count"
            >
              {summary.readyCount}/{summary.totalCount} Connected
            </span>
          </div>
          <div style={{ fontSize: 12.8, color: '#475569' }}>
            Sign in with your <strong>Codex</strong>, <strong>Gemini</strong>, or <strong>Antigravity (agy)</strong> account below, click{' '}
            <strong>Use for Factory</strong>, and start optimizing right away.
          </div>
          <div style={{ fontSize: 12.5, color: '#0f172a', marginTop: 2 }} data-testid="settings-active-model-line">
            <ShieldCheck size={13} color={summary.activeReady ? '#059669' : '#d97706'} style={{ verticalAlign: '-2px', marginRight: 5 }} aria-hidden />
            Active model for Software Factory:{' '}
            <strong>
              {providerDisplayTitle(summary.activeProvider)} · {summary.activeModel}
            </strong>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          {onOpenConnectLab && (
            <button
              type="button"
              className="ck-btn ck-btn-ghost"
              onClick={onOpenConnectLab}
              data-testid="settings-open-lab-btn"
            >
              <Plug size={13} aria-hidden />
              <span>GPU Lab</span>
            </button>
          )}
          <button
            type="button"
            className="ck-btn ck-btn-ghost"
            onClick={() => void fetchPool()}
            disabled={loading}
            data-testid="settings-refresh-btn"
          >
            <RefreshCw size={12} aria-hidden />
            <span>Refresh</span>
          </button>
          <button
            type="button"
            className="ck-btn ck-btn-l2"
            onClick={onBackToFactory}
            data-testid="settings-run-factory-btn"
            style={{ padding: '9px 16px', fontSize: 12.8 }}
          >
            <Sparkles size={13} aria-hidden />
            <span>Run Software Factory</span>
            <ArrowRight size={13} aria-hidden />
          </button>
        </div>
      </section>

      {loadError && (
        <div
          role="alert"
          data-testid="settings-load-error"
          style={{
            padding: '11px 14px',
            borderRadius: 10,
            border: '1px solid #fca5a5',
            background: '#fef2f2',
            color: '#991b1b',
            fontSize: 12.5,
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}
        >
          <AlertTriangle size={14} aria-hidden />
          <span>{loadError}</span>
        </div>
      )}

      {feedback && (
        <div
          role={feedback.tone === 'error' ? 'alert' : 'status'}
          data-testid="settings-feedback-banner"
          style={{
            padding: '11px 14px',
            borderRadius: 10,
            fontSize: 12.5,
            fontWeight: 600,
            border: `1px solid ${feedback.tone === 'ok' ? '#a7f3d0' : feedback.tone === 'warn' ? '#fde68a' : '#fca5a5'}`,
            background: feedback.tone === 'ok' ? '#ecfdf5' : feedback.tone === 'warn' ? '#fffbeb' : '#fef2f2',
            color: feedback.tone === 'ok' ? '#065f46' : feedback.tone === 'warn' ? '#92400e' : '#991b1b',
          }}
        >
          {feedback.text}
        </div>
      )}

      {/* Main Account Grid: OpenAI/Codex + Google/Gemini (+ Antigravity when advertised) */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))',
          gap: 16,
        }}
      >
        {renderProviderCard('codex')}
        {renderProviderCard('gemini')}
        {(pool?.providers?.agy || summary.activeProvider === 'agy') && renderProviderCard('agy')}
      </div>

      {/* Optional Collapsed Advanced Routing Drawer */}
      <section className="ck-card" style={{ padding: 16 }}>
        <button
          type="button"
          onClick={() => setAdvancedOpen((v) => !v)}
          data-testid="settings-advanced-routing-toggle"
          style={{
            width: '100%',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            background: 'none',
            border: 'none',
            padding: 0,
            cursor: 'pointer',
            color: '#334155',
            fontSize: 13,
            fontWeight: 700,
          }}
        >
          <span>Advanced Pool Options (Failover &amp; Per-Stage Model Overrides)</span>
          {advancedOpen ? <ChevronUp size={15} aria-hidden /> : <ChevronDown size={15} aria-hidden />}
        </button>

        {advancedOpen && (
          <div style={{ marginTop: 14, display: 'flex', flexDirection: 'column', gap: 14 }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12.5, color: '#0f172a', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={failoverEnabled}
                onChange={(e) => setFailoverEnabled(e.target.checked)}
                data-testid="settings-failover-checkbox"
              />
              <span>
                <strong>Automatic Failover:</strong> If the active account hits quota limits, automatically fall back to the other connected account.
              </span>
            </label>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
                gap: 10,
              }}
            >
              {ROLE_LABELS.map((role) => (
                <label
                  key={role.key}
                  style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 11.5, fontWeight: 700, color: '#475569' }}
                >
                  <span>{role.label}</span>
                  <select
                    value={roleModels[role.key] || ''}
                    onChange={(e) => {
                      const val = e.target.value;
                      setRoleModels((prev) => {
                        const next = { ...prev };
                        if (val) next[role.key] = val;
                        else delete next[role.key];
                        return next;
                      });
                    }}
                    data-testid={`settings-role-select-${role.key}`}
                    style={{
                      padding: '7px 9px',
                      borderRadius: 7,
                      border: '1px solid #cbd5e1',
                      background: '#fff',
                      fontSize: 12,
                      color: '#0f172a',
                    }}
                  >
                    <option value="">Use Default ({summary.activeModel})</option>
                    {(pool?.models || []).map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.id} ({m.provider})
                      </option>
                    ))}
                  </select>
                </label>
              ))}
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
              <button
                type="button"
                className="ck-btn ck-btn-ghost"
                onClick={onBackToFactory}
              >
                <ArrowLeft size={12} aria-hidden />
                <span>Back</span>
              </button>
              <button
                type="button"
                className="ck-btn ck-btn-l1"
                disabled={busyProvider === 'routing'}
                onClick={() => void handleSaveAdvanced()}
                data-testid="settings-save-advanced-btn"
              >
                {busyProvider === 'routing' ? 'Saving…' : 'Save Advanced Routing'}
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
