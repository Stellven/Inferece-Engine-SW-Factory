"""Opt-in native screening for managed Bluezone waves. No promotion authority."""
from __future__ import annotations

import json
import math
import re
import time
from urllib.request import Request

from .capability_capsules.cuda_op_timer.run import HTTP
from .contract_v2 import HOST_PATH
from .fresh_bluezone import RUNTIME_FILE, RUNTIME_SWITCHES, speculation_launch
from .lab_quality import requires_quality
from .release_gate.contract import MODEL
from .targets import BLUEZONE, lab_profile

SCREEN = 'screen'
WINDOW = 32
SHORTLIST = 8
USAGE_ONLY = frozenset({'screen_failed', 'screen_error', 'screened_out', 'quality_pending', 'tier1_only',
                        'duplicate_runtime', 'inactive', 'build_failed', 'validation_failed'})
# A completed mismatch supplies negative parity evidence even though it cannot win.
UNRANKED = USAGE_ONLY | {'parity_failed'}

ENV_KEY_RE = re.compile(r'\A[A-Z][A-Z0-9_]{1,96}\Z')
SAFE_ENV_KEY_RE = re.compile(r'\A(?:LLAMA|GGML|AI4R|FACTORY_OPT)_[A-Z0-9_]{1,64}\Z')
# Match complete controls, so OFF does not also reject OFFLOAD, OFFSET or CUTOFF.
_OPT_OUT_OR_DEBUG = re.compile(r'(?:^|_)(?:DISABLE|OFF|DEBUG|VERBOSE|TRACE|LOG_LEVEL|DUMP)(?:_|$)')
ENV_VALUE_RE = re.compile(r'\A[A-Za-z0-9._:+,-]{1,128}\Z')
MAX_ENV_VALUE_LEN = 128
MAX_RUNTIME_BYTES = 4096
MAX_ACTIVATION_MARKERS = 32
MAX_MARKER_LEN = 128

FORBIDDEN_ENV_KEYS = frozenset({
    'PATH', 'HOME', 'TMPDIR', 'TEMP', 'TMP', 'SHELL', 'USER', 'LOGNAME', 'PWD', 'OLDPWD',
    'IFS', 'ENV', 'BASH_ENV', 'ZDOTDIR', 'TERM', 'LANG', 'LC_ALL', 'LOCPATH', 'HOSTALIASES',
    'SSL_CERT_FILE', 'SSL_CERT_DIR', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE',
    'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY',
    'EDITOR', 'VISUAL', 'PAGER',
    'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'CUDA_MODULE_LOADING', 'CUDA_CACHE_PATH',
    'NVIDIA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES',
    'OPENCL_VENDOR_PATH', 'VK_ICD_FILENAMES',
    'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'GEMINI_API_KEY',
    'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'GITHUB_TOKEN', 'GH_TOKEN',
    'AWS_SECRET_ACCESS_KEY', 'AWS_ACCESS_KEY_ID', 'AWS_SESSION_TOKEN',
})
FORBIDDEN_ENV_PREFIXES = (
    'LD_', 'DYLD_', 'PYTHON', 'CUDA_', 'NVIDIA_', 'COCKPIT_',
    'OPENAI_', 'ANTHROPIC_', 'HF_', 'HUGGING_FACE_', 'AWS_', 'AZURE_', 'GCP_', 'GOOGLE_',
    'LC_', 'GIT_', 'SSH_', 'PROXY_', 'GCONV_', 'MALLOC_', 'GLIBC_', 'LLAMA_ARG_',
)
FORBIDDEN_ENV_SUFFIXES = (
    '_API_KEY', '_TOKEN', '_SECRET', '_PASSWORD', '_CREDENTIAL', '_PRIVATE_KEY',
)

_FLAG_ALIASES = {
    '-b': '--batch-size',
    '-ub': '--ubatch-size',
    '-fa': '--flash-attn',
    '-t': '--threads',
    '-tb': '--threads-batch',
    '-ctk': '--cache-type-k',
    '-ctv': '--cache-type-v',
}
_KV_CACHE_TYPES = frozenset({
    'f32', 'f16', 'bf16', 'q8_0', 'q4_0', 'q4_1', 'iq4_nl', 'q5_0', 'q5_1',
})
_RUNTIME_KEYS = frozenset({'switches', 'env', 'speculation', 'launch', 'activation_markers'})


def _is_forbidden_env_key(key):
    if key in FORBIDDEN_ENV_KEYS or key.startswith(FORBIDDEN_ENV_PREFIXES) or key.endswith(FORBIDDEN_ENV_SUFFIXES):
        return True
    return key.startswith('FACTORY_') and not key.startswith('FACTORY_OPT_')


def _normalize_allowed_env_keys(allowed_env_keys):
    if allowed_env_keys is None:
        return frozenset()
    if isinstance(allowed_env_keys, (str, bytes)):
        raise ValueError('Unsupported Bluezone runtime environment declaration')
    allowed = set()
    for key in allowed_env_keys:
        if not isinstance(key, str) or not ENV_KEY_RE.fullmatch(key):
            raise ValueError('Unsupported Bluezone runtime environment declaration')
        if not _is_forbidden_env_key(key):
            allowed.add(key)
    return frozenset(allowed)


def _validate_env_key(key, allowed):
    if not isinstance(key, str) or not ENV_KEY_RE.fullmatch(key):
        raise ValueError('Unsupported Bluezone runtime environment')
    if _is_forbidden_env_key(key):
        raise ValueError(f'Forbidden Bluezone runtime environment variable: {key}')
    if not (SAFE_ENV_KEY_RE.fullmatch(key) or key in allowed):
        raise ValueError(f'Unsupported Bluezone runtime environment variable: {key}')
    if _OPT_OUT_OR_DEBUG.search(key):
        raise ValueError(f'Disallowed Bluezone opt-out or debug runtime environment variable: {key}')


def is_opt_in_env_key(key):
    """Return whether a patch can opt in to this flag without an explicit allowlist."""
    try:
        _validate_env_key(key, ())
    except ValueError:
        return False
    return True


def _validate_env_value(key, value):
    if not isinstance(value, str) or not value or len(value) > MAX_ENV_VALUE_LEN:
        raise ValueError(f'Invalid Bluezone runtime environment value for {key}')
    if '..' in value or not ENV_VALUE_RE.fullmatch(value):
        raise ValueError(f'Invalid Bluezone runtime environment value for {key}')
    if key in RUNTIME_SWITCHES and value not in ('0', '1'):
        raise ValueError(f'Invalid Bluezone runtime environment value for {key}')


def validate_runtime_env(env, *, allowed_env_keys=None):
    """Validate candidate opt-in runtime environment variables against namespace and denylist rules."""
    if not isinstance(env, dict):
        raise ValueError('Unsupported Bluezone runtime environment')
    allowed = _normalize_allowed_env_keys(allowed_env_keys)
    validated = {}
    for key, value in env.items():
        _validate_env_key(key, allowed)
        _validate_env_value(key, value)
        validated[key] = value
    return validated


def validate_activation_markers(markers):
    """Validate bounded single-line activation markers declared for a candidate arm."""
    if not isinstance(markers, (list, tuple)) or len(markers) > MAX_ACTIVATION_MARKERS:
        raise ValueError('Invalid Bluezone activation markers')
    validated, seen = [], set()
    for item in markers:
        if (not isinstance(item, str) or not item.strip() or len(item) > MAX_MARKER_LEN
                or any(ord(ch) < 0x20 or ord(ch) == 0x7f for ch in item)
                or '..' in item or item.startswith('/') or HOST_PATH.search(item)):
            raise ValueError('Invalid Bluezone activation marker')
        if item not in seen:
            seen.add(item)
            validated.append(item)
    return validated


def _bounded_int(value, low, high):
    return (isinstance(value, str) and value.isascii() and value.isdecimal()
            and low <= int(value) <= high and value == str(int(value)))


def _canonical_flags(values):
    if not isinstance(values, dict):
        raise ValueError('Expected Bluezone runtime arguments')
    canonical = {}
    for raw_flag, value in values.items():
        if not isinstance(raw_flag, str) or not isinstance(value, str):
            raise ValueError('Invalid Bluezone runtime arguments')
        if any(ord(ch) < 0x20 or ord(ch) == 0x7f for ch in raw_flag + value) or '..' in value:
            raise ValueError('Invalid Bluezone runtime arguments')
        flag = _FLAG_ALIASES.get(raw_flag, raw_flag)
        if flag in canonical:
            raise ValueError('Repeated Bluezone runtime argument')
        if flag in ('--batch-size', '--ubatch-size'):
            if not _bounded_int(value, 1, 4096):
                raise ValueError('Invalid Bluezone batch size')
        elif flag in ('--threads', '--threads-batch'):
            if not _bounded_int(value, 1, 256):
                raise ValueError('Invalid Bluezone thread count')
        elif flag == '--flash-attn':
            if value not in ('on', 'off', 'auto'):
                raise ValueError('Unsupported Bluezone runtime argument')
        elif flag in ('--cache-type-k', '--cache-type-v'):
            if value not in _KV_CACHE_TYPES:
                raise ValueError('Unsupported Bluezone runtime argument')
        else:
            raise ValueError(f'Unsupported Bluezone runtime argument: {raw_flag!r}')
        canonical[flag] = value
    return canonical


def _flags(values, *, mode='managed'):
    """Retain only bounded, context-local settings. Never forward arbitrary argv."""
    canonical = _canonical_flags(values)
    if mode == 'fresh':
        for axis, pin in MODEL['kv'].items():
            flag = f'--cache-type-{axis}'
            if canonical.get(flag, pin) != pin:
                raise ValueError(f'Fresh Bluezone requires {flag} {pin}')
    result = []
    for flag, value in sorted(canonical.items()):
        result.extend((flag, value))
    return result


def _speculation(flags, env):
    """Recognize only configurations generated by the bounded ngram capsule."""
    mode = flags.get('--spec-type')
    if mode is None:
        return None
    if mode not in ('ngram-simple', 'ngram-mod', 'ngram-map-k', 'ngram-cache'):
        raise ValueError('Unsupported Bluezone speculation mode')
    if mode == 'ngram-cache':
        # The capsule emits no proposal or lookup flags for cache mode.
        batch = env.get('LLAMA_M6_MAMBA_SPEC_BATCH')
        if not isinstance(batch, str) or len(batch) != 1 or batch not in '2345678':
            raise ValueError('Invalid Bluezone speculation environment batch for ngram-cache')
        spec = dict(mode=mode, lookup=4, batch=int(batch))
    else:
        if mode == 'ngram-mod':
            lookup = flags.get('--spec-ngram-mod-n-match')
            proposals = flags.get('--spec-ngram-mod-n-max')
        else:
            lookup = flags.get(f'--spec-{mode}-size-n')
            proposals = flags.get(f'--spec-{mode}-size-m')
        if not all(isinstance(n, str) and n.isascii() and n.isdecimal() and len(n) <= 2
                   for n in (lookup, proposals)):
            raise ValueError('Incomplete Bluezone ngram settings')
        spec = dict(mode=mode, lookup=int(lookup), batch=int(proposals) + 1)
    if env.get('LLAMA_M6_MAMBA_SPEC_EXACT') == '1':
        spec['exact'] = True
    args, switches = speculation_launch(spec)
    for flag, value in zip(args[::2], args[1::2], strict=True):
        if flags.pop(flag, None) != value:
            raise ValueError('Bluezone ngram settings differ from the capsule')
    for key, value in switches.items():
        if env.pop(key, value) != value:
            raise ValueError('Conflicting Bluezone speculation environment')
    return spec


def arm_runtime(arm, *, allowed_env_keys=None):
    """Decode the existing lab-task arm, without accepting paths, loader or device overrides."""
    if not isinstance(arm, dict):
        raise ValueError('Expected Bluezone runtime arm object')
    env, args = arm.get('env', {}), arm.get('args', [])
    if env is None:
        env = {}
    if args is None:
        args = []
    if not isinstance(env, dict):
        raise ValueError('Unsupported Bluezone runtime environment')
    if not isinstance(args, (list, tuple)) or len(args) % 2 or not all(isinstance(arg, str) for arg in args):
        raise ValueError('Invalid Bluezone runtime arguments')
    flags = dict(zip(args[::2], args[1::2], strict=True))
    if len(flags) * 2 != len(args):
        raise ValueError('Repeated Bluezone runtime argument')
    env = dict(env)
    speculation = _speculation(flags, env)
    validated_env = validate_runtime_env(env, allowed_env_keys=allowed_env_keys)
    canonical_flags = _canonical_flags(flags)
    markers = arm.get('activation_markers')
    validated_markers = validate_activation_markers(markers) if markers is not None else []
    runtime = {}
    if speculation:
        runtime['speculation'] = speculation
    switches = {k: v == '1' for k, v in validated_env.items() if v in ('0', '1')}
    extra_env = {k: v for k, v in validated_env.items() if v not in ('0', '1')}
    if switches:
        runtime['switches'] = switches
    if extra_env:
        runtime['env'] = extra_env
    if canonical_flags:
        runtime['launch'] = canonical_flags
    if validated_markers:
        runtime['activation_markers'] = validated_markers
    return runtime


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f'Duplicate field {key!r}')
        fields[key] = value
    return fields


def validate_runtime_mode(mode):
    if mode not in ('managed', 'fresh', 'release'):
        raise ValueError(f'Unsupported Bluezone runtime mode: {mode!r}')


def validate_runtime_file(blob_bytes, *, mode='managed'):
    """Validate the exact source blob. Return the settings retained in the build receipt."""
    validate_runtime_mode(mode)
    if len(blob_bytes) > MAX_RUNTIME_BYTES:
        raise ValueError(f'{RUNTIME_FILE} exceeds {MAX_RUNTIME_BYTES} bytes')
    try:
        runtime = json.loads(blob_bytes.decode('utf-8'), object_pairs_hook=_unique_fields)
        launch(runtime, mode=mode)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f'{RUNTIME_FILE} ({mode}): {exc}') from exc
    return runtime


def launch(runtime, *, allowed_env_keys=None, mode='managed'):
    validate_runtime_mode(mode)
    if not isinstance(runtime, dict):
        raise ValueError('Invalid Bluezone runtime settings')
    for key in runtime:
        if key not in _RUNTIME_KEYS:
            raise ValueError(f'Invalid Bluezone runtime settings: unknown field {key!r}')
    allowed = _normalize_allowed_env_keys(allowed_env_keys)
    flags = _flags(runtime.get('launch', {}), mode=mode)
    switches = runtime.get('switches', {})
    if not isinstance(switches, dict):
        raise ValueError('Bluezone runtime switches must be booleans')
    env_map = {}
    for key, enabled in switches.items():
        _validate_env_key(key, allowed)
        if type(enabled) is not bool:
            raise ValueError(f'Bluezone runtime switches must be booleans: {key}')
        env_map[key] = '1' if enabled else '0'
    extra_env = runtime.get('env', {})
    validated_extra = validate_runtime_env(extra_env, allowed_env_keys=allowed_env_keys)
    for key, value in validated_extra.items():
        if key in env_map and env_map[key] != value:
            raise ValueError(f'Conflicting Bluezone runtime environment variable: {key}')
        env_map[key] = value
    if 'activation_markers' in runtime:
        validate_activation_markers(runtime['activation_markers'])
    spec_args = []
    if 'speculation' in runtime:
        spec_args, spec_env = speculation_launch(runtime['speculation'])
        for key, value in spec_env.items():
            if key in env_map and env_map[key] != value:
                raise ValueError(f'Conflicting Bluezone speculation environment: {key}')
            env_map[key] = value
    return spec_args + flags, env_map


def merged_runtime(build, arm, *, allowed_env_keys=None):
    """Arm choices override defaults in the admitted source tree."""
    runtime = dict(build)
    if 'speculation' in arm:
        runtime['speculation'] = arm['speculation']
    if 'switches' in arm:
        runtime['switches'] = {**runtime.get('switches', {}), **arm['switches']}
        if 'env' in runtime:
            remaining = {k: v for k, v in runtime['env'].items() if k not in arm['switches']}
            if remaining:
                runtime['env'] = remaining
            else:
                runtime.pop('env')
    if 'env' in arm:
        runtime['env'] = {**runtime.get('env', {}), **arm['env']}
        if 'switches' in runtime:
            remaining = {k: v for k, v in runtime['switches'].items() if k not in arm['env']}
            if remaining:
                runtime['switches'] = remaining
            else:
                runtime.pop('switches')
    if 'launch' in arm:
        runtime['launch'] = dict(arm['launch'])
    if 'activation_markers' in arm or 'activation_markers' in runtime:
        combined = [*(runtime.get('activation_markers') or ()), *(arm.get('activation_markers') or ())]
        validated = validate_activation_markers(combined)
        if validated:
            runtime['activation_markers'] = validated
        else:
            runtime.pop('activation_markers', None)
    launch(runtime, allowed_env_keys=allowed_env_keys)
    return runtime


def delivery_key(row, *, allowed_env_keys=None):
    """Compare effective launches after applying the source defaults."""
    args, env = launch(row['runtime'], allowed_env_keys=allowed_env_keys)
    return (row['source']['base_commit'], row['source']['head_tree'], row.get('gate_policy', 'bit_exact'),
            tuple(args), tuple(sorted(env.items())))


def markers_observed(markers, devices):
    """Every marker needs positive candidate and negative stock evidence on each device."""
    return isinstance(devices, list) and bool(devices) and all(
        isinstance(sample, dict) and isinstance(sample.get('activation_markers'), dict)
        and isinstance(sample.get('stock_activation_markers'), dict)
        and all(sample['activation_markers'].get(marker) is True
                and sample['stock_activation_markers'].get(marker) is False for marker in markers)
        for sample in devices
    )


def substantive_treatment(candidate):
    """A runtime-only arm needs real launch options. A logging-only patch never qualifies."""
    substantive = candidate['substantive_patch_ok']
    if substantive is None and not any(launch(candidate.get('runtime', {}))):
        return False
    return substantive


def activation_verified(row, delivery=None):
    """Recheck the declared evidence at promotion, including retained leaderboards."""
    if (row.get('status') == 'inactive' or row.get('substantive_patch_ok') is False
            or row.get('activation_markers_ok') is False):
        return False
    runtime = (delivery or {}).get('runtime', {})
    if not isinstance(runtime, dict):
        return False
    declared = runtime.get('activation_markers', [])
    markers = row.get('activation_markers', [])
    if markers == [] and declared == []:
        return True
    if (not isinstance(markers, list) or not markers or row.get('activation_markers_ok') is not True
            or any(not isinstance(m, str) or not m.strip() for m in markers)
            or (declared != [] and markers != declared)):
        return False
    tiers = row.get('gpu_results') or {}
    required = ('tier1', 'tier2') if delivery is not None else ('tier1',)
    return isinstance(tiers, dict) and all(markers_observed(markers, tiers.get(tier)) for tier in required)


def verified_finalist(row, gpus, *, target_profile=BLUEZONE):
    expected = lab_profile(target_profile).expected_gpu_count
    results = row.get('gpu_results')
    samples = results.get(SCREEN) if isinstance(results, dict) else None
    return (row.get('screen_ok') is True and row.get('status') == 'certified'
            and isinstance(samples, list) and len(samples) == len(gpus) == expected
            and {s.get('gpu') for s in samples if isinstance(s, dict)
                 and s.get('parity') is True and 'error' not in s} == gpus)


def draft_counts(timings):
    """Absence of instrumentation is different from zero proposals."""
    if 'draft_n' not in timings and 'draft_n_accepted' not in timings:
        return {}
    n, accepted = timings.get('draft_n'), timings.get('draft_n_accepted')
    if type(n) is not int or type(accepted) is not int or not 0 <= accepted <= n:
        raise ValueError('Invalid speculative decode counters')
    return {'draft_n': n, 'draft_n_accepted': accepted}


def streamed_completion(endpoint, payload):
    """Read parity, client arrival times and native telemetry from one response."""
    request = Request(endpoint + '/completion', data=json.dumps(dict(payload, stream=True)).encode(),
                      headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    ids, pieces, arrivals = [], [], []
    final = None
    with HTTP.open(request, timeout=110) as response:
        for line in response:
            now = time.monotonic()
            if now - start > 110:
                raise ValueError('Streaming completion exceeded its time budget')
            if not line.startswith(b'data: '):
                continue
            event = json.loads(line[6:])
            if not isinstance(event, dict) or event.get('error') or event.get('truncated'):
                raise ValueError('Invalid or truncated completion')
            tokens = event.get('tokens', [])
            content = event.get('content', '')
            if (not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens)
                    or len(ids) + len(tokens) > payload['n_predict'] or not isinstance(content, str)):
                raise ValueError('Invalid streamed tokens or text')
            if tokens:
                ids.extend(tokens)
                arrivals.append((now, len(tokens)))
            pieces.append(content)
            if event.get('stop') is True:
                final = event
                break
    if not final or not isinstance(final.get('stop_type'), str) or not final['stop_type']:
        raise ValueError('Streaming completion ended without a stop receipt')
    count = final.get('tokens_predicted')
    timings = final.get('timings') or {}
    if not isinstance(timings, dict):
        raise ValueError('Invalid server timing')
    for value in (count, timings.get('predicted_n')):
        if value is not None and (type(value) is not int or value != len(ids)):
            raise ValueError('Streamed token count differs from server')
    text = ''.join(pieces)
    if len(arrivals) < 2 or arrivals[-1][0] <= arrivals[0][0]:
        raise ValueError('Insufficient distinct token arrivals for client timing')
    # The measured interval begins after the entire first chunk was delivered.
    # Later chunks can each contain several speculative tokens.
    first, initial_tokens = arrivals[0]
    elapsed = arrivals[-1][0] - first
    rate = (len(ids) - initial_tokens) / elapsed
    gaps = sorted((b - a) * 1000 for (a, _), (b, _) in zip(arrivals, arrivals[1:]))
    metrics = dict(client_decode_tok_s=rate, ttft_ms=(first - start) * 1000,
                   itl_p95_ms=gaps[math.ceil(.95 * len(gaps)) - 1])
    metrics.update(draft_counts(timings), stream_events=len(arrivals),
                   first_event_tokens=initial_tokens, decode_seconds=elapsed)
    speed = timings.get('predicted_per_second')
    if count is None or type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0:
        raise ValueError('Incomplete or invalid server decode timing')
    return dict(tokens=ids, text=text, stop_type=final['stop_type'], sampling='single_stream',
                decode_tok_s=rate, server_decode_tok_s=speed, **metrics)


def probes(workloads):
    return [dict(item, n_predict=WINDOW) for item in workloads if item['tier'] == 1]


def screen_wave(pool, measure_pair, stock, contenders, rank, *, target_profile=BLUEZONE):
    """Shortlist with same-device deltas. Never synthesize a Tier 1 or 2 record."""
    start = time.monotonic()
    base, refs = measure_pair(pool, stock, SCREEN)
    reference_seconds = time.monotonic() - start
    target = lab_profile(target_profile)
    if (len(refs) != target.expected_gpu_count or len(base) != len(refs)
            or {row['gpu'] for row in base if row['parity'] is True} != refs.keys()):
        raise RuntimeError(f'Incomplete {target.name} stock screen')
    screens, ranking = {}, []
    for candidate in contenders:
        name = candidate['id']
        # Known no-ops must not take a GPU probe or consume one of the shortlist slots.
        if 'substantive_patch_ok' in candidate and substantive_treatment(candidate) is False:
            screens[name] = dict(id=name, status='inactive', substantive_patch_ok=False, screen_ok=None,
                                 stage1_ok=None, parity=None, gpu_results={})
            continue
        quality = requires_quality(candidate.get('cdr_traits', ()), candidate.get('gate_policy', 'bit_exact'))
        rows, samples = measure_pair(pool, candidate, SCREEN, refs)
        if samples.keys() != refs.keys() or any('error' in row for row in rows):
            status, ok = 'screen_error', None
        elif quality:
            status, ok = 'quality_pending', None
        elif not all(row['parity'] for row in rows):
            status, ok = 'screen_failed', False
        else:
            status, ok = 'screened_out', True
            ranking.append(dict(id=name, gpu_results={'screen': rows}))
        screens[name] = dict(id=name, status=status, screen_ok=ok, stage1_ok=None, parity=None,
                             gpu_results={'screen': rows})
    selected = [row['id'] for row in rank(ranking, base, tier=SCREEN, target_profile=target.name)]
    for name in selected:
        screens[name]['status'] = 'shortlisted'
    summary = dict(stock=base, selected=selected, seconds=time.monotonic() - start,
                   stock_reference_seconds=reference_seconds,
                   candidates=[row for row in screens.values() if SCREEN in row['gpu_results']])
    return screens, summary
