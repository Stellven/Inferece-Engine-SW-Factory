"""Native Lab stock comparisons and two-tier greedy parity measurements."""
from contextlib import ExitStack, contextmanager
import ctypes
import json
import math
import os
import re
import socket
from statistics import mean, median, stdev
import subprocess
import sys
import tempfile
import time
from threading import Event, Thread
from pathlib import Path

from .capability_capsules.cuda_op_timer.run import _fetch
from .gui_wave_isolation import GpuLeaseBusy, check_gpu_release, gpu_locks, gpu_snapshot, lab_python
from .lab_process import exit_status, process_group
from . import bluezone_screen as screening
from .targets import BLUEZONE, lab_profile

LOOPBACK = '127.0.0.1'
_LONG_CONTEXT_DOC = "\n".join(
    f"[Section {i:02d}] Subsystem Telemetry & Kernel Scheduling Note {i}: "
    f"On Ada Lovelace (sm_89, 736 GB/s GDDR6X, 64 MiB L2), hybrid Mamba2 + GQA + sparse MoE inference "
    f"transitions from compute-bound prefill at batch sizes >= 512 tokens to memory-bandwidth-bound decode "
    f"at batch size 1. Layer {i} routes each token to top-K=6 experts out of 64 (active weight footprint "
    f"~1.0B parameters) while maintaining a fixed-size recurrent Mamba2 state tensor alongside grouped-query "
    f"attention KV blocks. Quantizing KV caches from FP16 to Q8_0 cuts attention bandwidth by ~48% but "
    f"requires Flash Attention kernels to avoid dequantization stalls. Speculative decoding via ngram-cache "
    f"achieves 1.4x-2.2x effective decode throughput on repetitive code or structured schemas only when "
    f"Mamba2 recurrent state supports exact sequence-position rollback on rejected draft tokens."
    for i in range(1, 8)
)

WORKLOADS = [
    {
        "id": "code_gen",
        "name": "Code Generation (C++/CUDA)",
        "tier": 1,
        "n_predict": 192,
        "prompt": (
            "Write a clean, self-contained CUDA C++ kernel and host launcher for a fused RMSNorm + SiLU-gated "
            "epilogue operating on FP16 activations with float32 accumulation, using warp shuffle reductions "
            "and vectorized half2 loads. Include boundary checks and brief inline comments."
        ),
    },
    {
        "id": "reasoning_long",
        "name": "Systems Reasoning (256 tok)",
        "tier": 1,
        "n_predict": 256,
        "prompt": (
            "A hybrid Mamba2 + sparse MoE model with 1.0B active parameters runs on an RTX 4080 SUPER "
            "(736 GB/s GDDR6X, 16 GiB VRAM). Step by step, derive the Roofline decode throughput ceiling "
            "for Q4_K_M vs Q2_K weights, explain why CUDA Graph capture matters for 40+ hybrid layers, "
            "and list the top three remaining bottlenecks once MoE FFN and Mamba2 scan are fused."
        ),
    },
    {
        "id": "long_ctx_rag",
        "name": "Long-Context RAG (~1.5k prefill)",
        "tier": 2,
        "n_predict": 192,
        "prompt": (
            f"{_LONG_CONTEXT_DOC}\n\n"
            "Question: Based strictly on the telemetry sections above, summarize (1) the exact memory-bandwidth "
            "tradeoff of Q8_0 KV caching and its required runtime flag, and (2) the exact prerequisite for "
            "speculative decoding to avoid parity regressions on hybrid Mamba2 layers."
        ),
    },
    {
        "id": "structured_json",
        "name": "Structured JSON Tool-Call",
        "tier": 2,
        "n_predict": 192,
        "prompt": (
            "Convert the following deployment spec into a single strict JSON object with keys "
            "`target_id`, `gpu_arch`, `vram_mib`, `bandwidth_gb_s`, `quant_options`, `runtime_flags`, "
            "and `acceptance_gates`: Target bluezone-sm89 uses two RTX 4080 SUPER GPUs (sm_89, 16376 MiB each, "
            "736 GB/s) evaluating Q4_K_M and Q2_K weights with cuda_graph, flash_attn, and spec_mamba_rollback, "
            "requiring bit-exact greedy parity and <= 16376 MiB VRAM."
        ),
    },
]


def _payload(workload):
    # The separate kernel profiler also uses this payload to bind its workload.
    return {
        'prompt': workload['prompt'], 'n_predict': workload['n_predict'], 'temperature': 0, 'seed': 42,
        'cache_prompt': False, 'return_tokens': True, 'stream': False,
    }


def _completion(endpoint, workload, *, warmup=False):
    if warmup:
        # Only the independent RSI experiment runner requests an explicit warmup.
        workload = {'prompt': 'Count from one to sixteen.', 'n_predict': 16}
    return screening.streamed_completion(endpoint, _payload(workload))


KV = {'k': 'f16', 'v': 'f16'}


def staged_quant(model):
    """Use the staged weights, never an inferred filename or a default quant."""
    from .model_catalog import inspect_gguf_metadata

    meta = inspect_gguf_metadata(model)
    if meta['quant_source'] not in ('general.file_type', 'tensor_ggml_type'):
        raise ValueError('Staged GGUF has no verifiable quantization metadata')
    return meta['detected_quant']


def isolated_server(binary, inputs, gpu, runtime=None):
    """Allocate the server and client endpoint in the worker's private network namespace."""
    with socket.socket() as sock:
        sock.bind((LOOPBACK, 0))
        host, port = sock.getsockname()
        command, env = _server(binary, inputs, gpu, host, runtime, port=port)
    return command, env, f'http://{host}:{port}'


def _server(binary, inputs, gpu, host, runtime=None, *, port=0):
    env = {key: os.environ[key] for key in ('PATH', 'LANG', 'LC_ALL') if key in os.environ}
    env.update(CUDA_VISIBLE_DEVICES=gpu, LD_LIBRARY_PATH=f'{binary.parent}:{inputs["cuda"] / "lib64"}')
    command = [str(binary), '-m', str(inputs['model']), '-ngl', '99', '-c', '4096', '-np', '1',
               '-ctk', KV['k'], '-ctv', KV['v'], '-lv', '4', '--host', host, '--port', str(port)]
    if runtime:
        args, switches = screening.launch(runtime)
        command.extend(args)
        env.update(switches)
    return command, env


def _marker_pattern(marker):
    """Match literal tokens, excluding 'inactive' and an explicit 'active = False'."""
    start = r'(?<!\w)' if marker[0].isalnum() else ''
    end = r'(?!\w)' if marker[-1].isalnum() else ''
    return re.compile(start + re.escape(marker) + end + r'(?!\s*[:=]\s*(?i:false|off|0)\b)')


def _server_log(path, markers):
    hits = dict.fromkeys(markers)
    if hits and not path.is_symlink() and path.is_file():
        # An empty log is missing evidence, including on the stock side.
        patterns = {marker: _marker_pattern(marker) for marker in hits}
        with path.open(encoding='utf-8', errors='replace') as stream:
            for line in stream:
                if line.strip():
                    for marker, pattern in patterns.items():
                        hits[marker] = hits[marker] or bool(pattern.search(line))
    return dict(file=path.name, activation_markers=hits)


def _log_path(directory, arm, tier, gpu, repeat):
    stage = 'screen' if tier == screening.SCREEN else f'tier{tier}'
    suffix = '' if repeat == 1 else f'-round{repeat}'
    return directory / f'{arm}-{stage}-{gpu}{suffix}.log'


def _tier_log(paths, markers, *, stock=False):
    rounds = [_server_log(path, markers) for path in paths]
    if len(rounds) == 1:
        return rounds[0]
    hits = {}
    for marker in markers:
        values = [item['activation_markers'][marker] for item in rounds]
        hits[marker] = None if None in values else (any(values) if stock else all(values))
    return dict(rounds=rounds, activation_markers=hits)


def _device_activation(markers, candidate_log, control_logs):
    return dict(activation_markers=candidate_log.get('activation_markers'),
                stock_activation_markers=_tier_log(control_logs, markers, stock=True)['activation_markers'],
                stock_log=control_logs[0].name, stock_logs=[path.name for path in control_logs])


def _activation(row, candidate, devices):
    """Keep measured parity independent of whether the claimed code was active."""
    runtime = candidate.get('runtime', {})
    if 'substantive_patch_ok' in candidate:
        substantive = candidate['substantive_patch_ok']
        # An unchanged source needs an actual runtime treatment for a comparison.
        row['substantive_patch_ok'] = False if substantive is None and not any(screening.launch(runtime)) else substantive
    markers = runtime.get('activation_markers')
    if markers:
        row['activation_markers'] = list(markers)
        row['activation_markers_ok'] = (row.get('activation_markers_ok', True)
                                        and screening.markers_observed(markers, devices))
    if row.get('substantive_patch_ok') is False or row.get('activation_markers_ok') is False:
        row['status'] = 'inactive'


def _formal_verdict(row, candidate, devices):
    """A completed mismatch and a missing device measurement have different remedies."""
    _activation(row, candidate, devices)
    if any('error' in device for device in devices):
        row['status'] = 'validation_failed'
    elif any(device['parity'] is False for device in devices):
        row['status'] = 'parity_failed'


def _ready(engine, endpoint, interval=0.2):
    deadline = time.monotonic() + 75
    while time.monotonic() < deadline and exit_status(engine) is None:
        try:
            if _fetch(endpoint + '/health').get('status') == 'ok':
                return
        except OSError:
            pass
        time.sleep(interval)
    code = exit_status(engine)
    reason = 'timeout' if code is None else f'exit={code}'
    raise RuntimeError(f'llama-server did not become healthy on {endpoint} ({reason})')


def _workloads(stage):
    if stage == screening.SCREEN:
        return screening.probes(WORKLOADS)
    if stage not in (1, 2):
        raise ValueError('Invalid Lab measurement tier')
    return [w for w in WORKLOADS if w['tier'] <= stage]


def _measure(binary, inputs, gpu, tier, runtime=None, libraries=None):
    """One round. Each formal request gets a new server, including its ngram table."""
    from .bluezone_runtime import loaded_libraries, verify_libraries

    if libraries is not None:
        app_libraries = {name: digest for name, digest in libraries.items() if '/' not in name}
        verify_libraries(binary, app_libraries)
    loaded, digests, samples = {}, {}, {}
    workloads = _workloads(tier)
    # The advisory screen has no repeats and cannot supply a formal timing.
    batches = [workloads] if tier == screening.SCREEN else ([w] for w in workloads)
    for batch in batches:
        command, env, endpoint = isolated_server(binary, inputs, gpu, runtime)
        with process_group(command, env=env, stdin=subprocess.DEVNULL,
                           stdout=sys.stderr, stderr=subprocess.STDOUT) as engine:
            _ready(engine, endpoint)

            def observe_mappings():
                if libraries is not None:
                    current = loaded_libraries(engine.pid, binary, inputs['cuda'], libraries, digests=digests)
                    if any(loaded.get(name, digest) != digest for name, digest in current.items()):
                        raise ValueError('Mapped code changed during measurement')
                    loaded.update(current)

            observe_mappings()
            for workload in batch:
                samples[workload['id']] = [_completion(endpoint, workload)]
                observe_mappings()
    if libraries is None:
        return samples
    verify_libraries(binary, app_libraries)
    return {'samples': samples, 'loaded_runtime_libraries': loaded}


def _signature(sample):
    return sample['tokens'], sample['text'], sample['stop_type']


def _rates(samples):
    return mean(median(sample['decode_tok_s'] for sample in repeats)
                for repeats in samples.values())


def _validate_screen(samples, *, target_profile=BLUEZONE):
    """The advisory lane probe and the shortlist require the same complete windows."""
    expected = {item['id'] for item in screening.probes(WORKLOADS)}
    if samples.keys() != expected or any(
            len(repeats) != 1 or len(repeats[0]['tokens']) != screening.WINDOW for repeats in samples.values()):
        label = target_profile.partition('-')[0].capitalize()
        raise ValueError(f'Incomplete {label} screen windows ({target_profile})')


def _parity(samples, control):
    return all(_signature(sample) == _signature(control[workload][0])
               for workload, repeats in samples.items() for sample in repeats)


def _measure_on_gpu(binary, inputs, gpu, device, tier, vram_limit, runtime=None, libraries=None, single=False,
                    resident=None):
    done = Event()
    usage = []
    errors = []

    def sample_memory():
        while True:
            try:
                reading = subprocess.check_output(
                    ['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                    timeout=5, text=True,
                )
                usage.append(int(reading.strip()))
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                errors.append(exc)
                return
            if done.wait(0.1 if resident else 0.5):
                return

    # A resident session owns its allocation across visits and checks it on close.
    baseline = None if resident else gpu_snapshot(gpu)
    monitor = Thread(target=sample_memory)
    monitor.start()
    try:
        args = ('measure-single' if single else 'measure', binary, inputs['model'], inputs['cuda'], gpu,
                tier, json.dumps(runtime or {}))
        if libraries is not None:
            args += (json.dumps(libraries),)
        if resident:
            card, candidate = resident
            samples, visits = card.measure(candidate, inputs, gpu, device, tier)
        else:
            samples = lab_python(
                'jiuwenswarm.factory.gui_wave_lab', args,
                stderr_path=inputs.get('server_log'),
                readonly=(binary.parent, inputs['model'], inputs['cuda']),
                devices=(f'/dev/nvidia{device}', '/dev/nvidiactl', '/dev/nvidia-uvm'), timeout=2100,
            )
    except RuntimeError as exc:
        if tier != screening.SCREEN:
            raise
        peak = f'{max(usage)} MiB' if usage else 'unavailable'
        raise RuntimeError(f'{exc} (observed GPU peak {peak})') from exc
    finally:
        done.set()
        monitor.join()
        if not resident:
            check_gpu_release(gpu, baseline)
    if errors or len(usage) < 2 or max(usage) > vram_limit:
        raise ValueError(f'GPU {gpu} VRAM sampling failed or exceeded the target budget')
    if resident:
        return samples, max(usage), visits
    if libraries is not None:
        return samples['samples'], max(usage), samples['loaded_runtime_libraries']
    return samples, max(usage)


def sample_result(gpu, samples, peak, control):
    observed = [sample for repeats in samples.values() for sample in repeats]
    stats = {}
    for name, repeats in samples.items():
        speeds = [r['decode_tok_s'] for r in repeats]
        stats[name] = dict(repeats_ok=sum(_signature(r) == _signature(control[name][0]) for r in repeats),
                           mean=mean(speeds), stdev=stdev(speeds) if len(speeds) > 1 else None)
        for key in ('draft_n', 'draft_n_accepted'):
            if all(key in r for r in repeats):
                stats[name][key] = sum(r[key] for r in repeats)
    return {'gpu': gpu, 'decode_tok_s': _rates(samples), 'vram_peak_mib': peak,
            'workload_stats': stats,
            'ttft_p95_ms': sorted(s['ttft_ms'] for s in observed)[math.ceil(.95 * len(observed)) - 1],
            'itl_p95_ms': max(s['itl_p95_ms'] for s in observed), 'parity': _parity(samples, control)}


def validate_fresh_samples(samples, tier, peak, budget):
    required = {workload['id']: workload['n_predict'] for workload in WORKLOADS if workload['tier'] <= tier}
    if not isinstance(samples, dict) or samples.keys() != required.keys():
        raise ValueError(f'Tier-{tier} device receipt lacks the required workloads')
    if type(peak) is not int or not 0 < peak <= budget:
        raise ValueError('Device receipt has invalid peak VRAM')
    metrics = ('decode_tok_s', 'server_decode_tok_s', 'client_decode_tok_s', 'ttft_ms', 'itl_p95_ms', 'decode_seconds')
    for workload, repeats in samples.items():
        if not isinstance(repeats, list) or len(repeats) != tier:
            raise ValueError(f'Tier-{tier} device receipt lacks the required repeats for {workload}')
        for sample in repeats:
            tokens = sample.get('tokens') if isinstance(sample, dict) else None
            if (not isinstance(tokens, list) or not 0 < len(tokens) <= required[workload]
                    or any(type(token) is not int or token < 0 for token in tokens)
                    or not isinstance(sample.get('text'), str)
                    or not isinstance(sample.get('stop_type'), str) or not sample['stop_type']
                    or any(type(sample.get(key)) not in (int, float) or not math.isfinite(sample[key])
                           or sample[key] <= 0 for key in metrics)
                    or sample['decode_tok_s'] != sample['client_decode_tok_s']):
                raise ValueError(f'Tier-{tier} device receipt has invalid native samples for {workload}')
            first, events = sample.get('first_event_tokens'), sample.get('stream_events')
            if (sample.get('sampling') != 'single_stream' or type(first) is not int or not 0 < first < len(tokens)
                    or type(events) is not int or not 2 <= events <= 1 + len(tokens) - first
                    or not math.isclose(sample['decode_tok_s'], (len(tokens) - first) / sample['decode_seconds'])):
                raise ValueError(f'Tier-{tier} {workload} timing differs from its single stream')
            screening.draft_counts(sample)


class GpuLeaseWait:
    """Share the physical GPU retry budget between queued and direct Lab entry."""

    def __init__(self, on_stage):
        self.on_stage = on_stage
        self.waiting = False
        self.deadline = None
        self.delay = 0.25

    def queued(self):
        if not self.waiting and self.on_stage is not None:
            self.on_stage('lab_queued')
        self.waiting = True

    def retry(self, busy):
        if self.deadline is None:
            self.deadline = time.monotonic() + 60
        self.queued()
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise busy
        # A lock can clear during the last sleep. Attempt acquisition once more on wake.
        time.sleep(min(self.delay, remaining))
        self.delay = min(self.delay * 2, 2)

    def finish(self):
        if self.waiting and self.on_stage is not None:
            self.on_stage('lab')
        self.waiting = False
        self.deadline = None
        self.delay = 0.25


@contextmanager
def _lab_gpu_locks(gpus, on_stage):
    """Retry only acquisition of the full device set, never the measurement body."""
    wait = GpuLeaseWait(on_stage)
    with ExitStack() as leases:
        try:
            while True:
                try:
                    leases.enter_context(gpu_locks(gpus))
                    break
                except GpuLeaseBusy as busy:
                    wait.retry(busy)
        finally:
            wait.finish()
        yield


def benchmark(directory, inputs, gpus, contenders, vram_limit, *, release=None, fresh=None, checkpoint=None,
              fast_screen=False, resident=False, on_stage=None, target_profile=BLUEZONE):
    from . import cdr_fast_build
    from .bluezone_runtime import cuda_library_manifest, verify_libraries, verify_trace
    from .gui_wave_executor import write_json
    from .lab_build import sha256_file

    target = lab_profile(target_profile)
    if target.name != BLUEZONE and (release is not None or fresh is not None):
        raise ValueError('Fresh and release qualification require Bluezone')
    target.check_gpus(gpus)
    target.check_gpus(gpus.values())
    evidence = directory / 'lab'
    evidence.mkdir()
    pins = {name: sha256_file(inputs[name]) for name in ('stock', 'model')}
    fast_screen = fast_screen and release is None and fresh is None
    resident = resident and release is None and fresh is None
    receipt = {'sha256': pins, 'gpu_ids': list(gpus), 'measurement_protocol': 'cold_single_stream'}
    if not (release or fresh):
        quant = staged_quant(inputs['model'])
        receipt.update(quant=quant, kv=KV, resident=resident)
    if fast_screen:
        receipt.update(kv=KV, screen_tokens=screening.WINDOW, shortlist=screening.SHORTLIST)
    if release:
        from .release_gate.contract import MODEL, campaign_id, wave_scope
        from .release_gate.deployment import check_window
        check_window(release['m2_sha'], cover_budget=False)
        if pins['model'] != MODEL['sha256'] or KV != MODEL['kv']:
            raise ValueError('Measured model or KV differs from the release pin')
        quant = MODEL['quant']
        scope = wave_scope(release, campaign_id(release['m2_sha']))
        receipt.update({'kv': KV, 'quant': quant, 'campaign_id': directory.name, 'model_size': inputs['model'].stat().st_size,
                        'scope': scope, 'execution_mode': 'live'})
    if fresh:
        from .release_gate.contract import MODEL
        if pins != {'model': MODEL['sha256'], 'stock': fresh['stock']['executable_sha256']} or KV != MODEL['kv']:
            raise ValueError('Measured model, stock executable or KV differs from fresh wave pins')
        verify_libraries(inputs['stock'], fresh['stock']['runtime_libraries'])
        cuda_libraries = fresh['cuda_runtime_libraries']
        if cuda_library_manifest(inputs['cuda']) != cuda_libraries:
            raise ValueError('Bluezone CUDA runtime libraries differ from the admitted manifest')
        quant = MODEL['quant']
        receipt.update(quant=quant, kv=KV, fresh_inputs=fresh, model_size=inputs['model'].stat().st_size)
    write_json(evidence / 'inputs.json', receipt)
    stock_launches = 0
    stock_logs = {}

    def visit(pool, candidate, tier, repeat=1):
        """Measure one round across the leased devices. Only the Lab controls repeat order."""
        nonlocal stock_launches
        binary = candidate['binary']
        if sha256_file(binary) != candidate['executable_sha256']:
            if repeat > 1:
                raise ValueError(f'{target.name} executable changed during measurement')
            raise ValueError('Lab executable differs from the admitted build')
        runtime = candidate.get('runtime', {})
        if fresh:
            app_libraries = candidate['runtime_libraries']
            verify_libraries(binary, app_libraries)
            args = (runtime, {**app_libraries, **cuda_libraries})
        elif tier == screening.SCREEN:
            args = (runtime, None, True)
        else:
            args = (runtime,) if runtime else ()
        elapsed = {}
        if candidate is stock:
            stock_launches += len(gpus) * (1 if tier == screening.SCREEN else len(_workloads(tier)))

        def measure(gpu):
            device = gpus[gpu]
            if sessions and candidate is stock:
                # Release retained candidate weights before measuring the adjacent control.
                sessions.cards[gpu].close()
            start = time.monotonic()
            paths = dict(inputs, server_log=_log_path(evidence, candidate['id'], tier, gpu, repeat))
            try:
                if sessions and candidate is not stock:
                    return _measure_on_gpu(binary, paths, gpu, device, tier, vram_limit,
                                           resident=(sessions.cards[gpu], candidate))
                return _measure_on_gpu(binary, paths, gpu, device, tier, vram_limit, *args)
            finally:
                elapsed[gpu] = time.monotonic() - start

        pending = pool(measure)
        return pending, elapsed

    def measure_pair(pool, candidate, tier, control=None, *, rounds=None):
        binary = candidate['binary']
        runtime = candidate.get('runtime', {})
        if fresh:
            app_libraries = candidate['runtime_libraries']
            libraries = {**app_libraries, **cuda_libraries}
        if rounds is None:
            rounds = [visit(pool, candidate, tier)]
        suffix = 'screen' if tier == screening.SCREEN else f'tier{tier}'
        prefix = f"{candidate['id']}-{suffix}"
        rows, samples, loaded = [], {}, {}
        for gpu in gpus:
            try:
                sample = {w['id']: [] for w in _workloads(tier)}
                visits, peaks = [], []
                for pending, _ in rounds:
                    current, peak, *trace = pending[gpu].result()
                    if tier == screening.SCREEN:
                        _validate_screen(current, target_profile=target.name)
                    if current.keys() != sample.keys() or any(len(group) != 1 for group in current.values()):
                        raise ValueError('Expected one cold measurement per workload and round')
                    for name, group in current.items():
                        sample[name].extend(group)
                    peaks.append(peak)
                    if fresh:
                        mappings, = trace
                        verify_trace(mappings, libraries, candidate['executable_sha256'])
                        loaded.setdefault(gpu, {}).update(mappings)
                    elif sessions and candidate is not stock:
                        round_visits, = trace
                        visits.extend(round_visits)
                peak = max(peaks)
                if tier != screening.SCREEN:
                    validate_fresh_samples(sample, tier, peak, vram_limit)
                rows.append(sample_result(gpu, sample, peak, control[gpu] if control else sample))
                if visits:
                    rows[-1].update(resident=visits[-1], resident_visits=visits)
                samples[gpu] = sample
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                if candidate is stock:
                    raise RuntimeError(f'Stock reference failed on {gpu}: {exc}') from exc
                rows.append({'gpu': gpu, 'parity': None if tier == screening.SCREEN else False, 'error': str(exc)})
            if not (release or fresh):
                rows[-1]['gpu_seconds'] = sum(elapsed[gpu] for _, elapsed in rounds)
        if tier == screening.SCREEN and screening.requires_quality(
                candidate.get('cdr_traits'), candidate.get('gate_policy')):
            for row in rows:
                row['parity'] = None
        markers = runtime.get('activation_markers', ())
        server_logs = {}
        for row in rows:
            gpu = row['gpu']
            paths = [_log_path(evidence, candidate['id'], tier, gpu, i + 1) for i in range(len(rounds))]
            if candidate is stock:
                stock_logs[gpu] = paths
            if any(path.is_file() for path in paths):
                server_logs[gpu] = _tier_log(paths, markers)
            if markers and tier != screening.SCREEN:
                row.update(_device_activation(markers, server_logs.get(gpu, {}), stock_logs[gpu]))
        measured = dict(results=rows, samples=samples, runtime=runtime, server_logs=server_logs)
        if release:
            measured.update(scope=scope, delivery=candidate.get('release_scope'), id=candidate['id'],
                            tier=tier, executable_sha256=candidate['executable_sha256'], input_sha256=pins)
        if fresh:
            if sha256_file(binary) != candidate['executable_sha256']:
                raise ValueError('Lab executable changed during measurement')
            verify_libraries(binary, app_libraries)
            measured.update(id=candidate['id'], tier=tier, cell=candidate.get('cell'),
                            executable_sha256=candidate['executable_sha256'], input_sha256=pins,
                            wave_id=directory.name, delivery=candidate.get('measurement_delivery'),
                            runtime_libraries=libraries, loaded_runtime_libraries=loaded)
        if not (release or fresh):
            if sha256_file(binary) != candidate['executable_sha256']:
                raise ValueError(f'{target.name} executable changed during measurement')
            measured.update(id=candidate['id'], tier=tier, wave_id=directory.name, input_sha256=pins,
                            executable_sha256=candidate['executable_sha256'],
                            gate_policy=candidate.get('gate_policy', 'bit_exact'))
        write_json(evidence / f'{prefix}.json', measured)
        return rows, samples

    stock = {'id': 'stock-' + quant.lower().replace('_', '-'), 'binary': inputs['stock'],
             'executable_sha256': pins['stock']}
    if fresh:
        stock['runtime_libraries'] = fresh['stock']['runtime_libraries']
    candidates = {}

    def register(stream):
        for row in stream:
            if row['id'] in candidates or row['id'] == stock['id']:
                raise ValueError(f'Duplicate {target.name} candidate identity')
            candidates[row['id']] = row
            yield row

    streaming = iter(contenders) is contenders
    contenders = register(contenders) if streaming else list(register(contenders))
    with (_lab_gpu_locks(gpus, on_stage),
          cdr_fast_build.paired_gpu_sweep(gpus, resident=resident, target_profile=target.name) as (pool, sessions)):
        started = time.monotonic()
        if fast_screen:
            ordered = sessions.order(contenders) if sessions and not streaming else contenders
            screens, summary = screening.screen_wave(pool, measure_pair, stock, ordered, rank_finalists,
                                                     target_profile=target.name)
            for row in screens.values():
                row['quant'] = quant
            write_json(evidence / 'screening.json', summary)
            contenders = [candidates[name] for name in summary['selected']]
            if not contenders:
                if any(sha256_file(inputs[name]) != digest for name, digest in pins.items()):
                    raise ValueError('Wave model or stock executable changed during screening')
                return list(screens.values())
        stock1, reference1 = measure_pair(pool, stock, 1)
        if not all(row['parity'] for row in stock1):
            raise RuntimeError(f'Tier-1 stock measurements failed on {target.name}')
        preliminary_stock = {'id': stock['id'], 'role': 'baseline', 'quant': quant, 'stage1_ok': True,
                             'gpu_results': {'tier1': stock1}}
        if checkpoint:
            checkpoint([preliminary_stock])
        results = []
        for candidate in (sessions.order(contenders) if sessions and (fast_screen or not streaming) else contenders):
            if resident and screening.requires_quality(candidate.get('cdr_traits'), candidate.get('gate_policy')):
                results.append(dict(id=candidate['id'], quant=quant, status='quality_pending',
                                    stage1_ok=None, parity=None, gpu_results={}))
                continue
            rows, _ = measure_pair(pool, candidate, 1, reference1)
            passed = all(row['parity'] for row in rows)
            results.append({'id': candidate['id'], 'quant': quant, 'stage1_ok': passed,
                            'gpu_results': {'tier1': rows},
                            **(dict(status='tier1_only', parity=None) if passed else dict(parity=False))})
            _formal_verdict(results[-1], candidate, rows)
            if fresh:
                results[-1]['cell'] = candidate.get('cell')
            if checkpoint:
                checkpoint([*results, preliminary_stock])
        if release or fresh:
            finalists = sorted((row for row in results if row['stage1_ok'] and screening.activation_verified(row)),
                               key=lambda row: -mean(sample['decode_tok_s'] for sample in row['gpu_results']['tier1']))
            if release:
                finalists = finalists[:4]
        else:
            finalists = rank_finalists(results, stock1, target_profile=target.name)
        if finalists or release or fresh:
            if sessions:
                by_id = {row['id']: row for row in finalists}
                finalists = [by_id[c['id']] for c in sessions.order([candidates[k] for k in by_id])]
            # Each round starts with its own stock control before the same finalist set.
            arms = [stock, *(candidates[row['id']] for row in finalists)]
            rounds = {arm['id']: [] for arm in arms}
            for repeat in (1, 2):
                for arm in arms:
                    rounds[arm['id']].append(visit(pool, arm, 2, repeat))
            stock2, reference2 = measure_pair(pool, stock, 2, rounds=rounds[stock['id']])
            if any(not _parity(reference1[gpu], reference2[gpu]) for gpu in gpus):
                raise RuntimeError('Stock formal references differ across stages')
            if not all(row['parity'] for row in stock2):
                raise RuntimeError(f'Tier-2 stock measurements failed on {target.name}')
            stock_rate = mean(row['decode_tok_s'] for row in stock2)
            baseline = {'id': stock['id'], 'role': 'baseline', 'quant': quant, 'parity': True,
                        'stage1_ok': True, 'decode_tok_s': stock_rate,
                        'gpu_results': {'tier1': stock1, 'tier2': stock2}}
            for row in finalists:
                pair, _ = measure_pair(pool, candidates[row['id']], 2, reference2, rounds=rounds[row['id']])
                row['gpu_results']['tier2'] = pair
                row.pop('status', None)
                row['parity'] = all(sample['parity'] for sample in pair)
                _formal_verdict(row, candidates[row['id']], pair)
                if row['parity'] and row.get('status') != 'inactive':
                    row['decode_tok_s'] = mean(sample['decode_tok_s'] for sample in pair)
                    row['ttft_ms_p95'] = max(sample['ttft_p95_ms'] for sample in pair)
                    row['itl_ms_p95'] = max(sample['itl_p95_ms'] for sample in pair)
                    row['vram_peak_mib'] = max(sample['vram_peak_mib'] for sample in pair)
                    row['speedup_vs_same_quant'] = row['decode_tok_s'] / stock_rate
                if checkpoint:
                    checkpoint([*results, baseline])
            results.append(baseline)
    if release is None and fresh is None:
        sweep = {
            'engine': 'cdr_fast_build.paired_gpu_sweep',
            'measurement_protocol': 'cold_single_stream',
            'elapsed_s': round(time.monotonic() - started, 3),
            'wave_id': directory.name, 'target_profile': target.name, 'resident': resident, 'fast_screen': fast_screen,
        }
        if resident:
            sweep.update(stock_sessions=stock_launches,
                         candidate_sessions={gpu: card.sessions for gpu, card in sessions.cards.items()})
        write_json(evidence / 'sweep.json', sweep)
    if fast_screen:
        for result in results:
            if result.get('role') == 'baseline':
                result['gpu_results']['screen'] = summary['stock']
                continue
            name = result['id']
            result['screen_ok'] = True
            result['gpu_results']['screen'] = screens[name]['gpu_results']['screen']
            if result.get('status') is None and result['parity'] is True:
                result['status'] = 'certified'
            screens[name] = result
        results = [*screens.values(), *(row for row in results if row.get('role') == 'baseline')]
    if any(sha256_file(inputs[name]) != digest for name, digest in pins.items()):
        raise ValueError('Wave model or stock executable changed during measurement')
    if fresh and cuda_library_manifest(inputs['cuda']) != cuda_libraries:
        raise ValueError('Bluezone CUDA runtime libraries changed during measurement')
    return results


def rank_finalists(rows, stock, *, tier='tier1', target_profile=BLUEZONE):
    from .cc_scorecard import device_pairs, paired_effect

    ranked = []
    for row in rows:
        if tier == screening.SCREEN or (row['stage1_ok'] and screening.activation_verified(row)):
            pairs = device_pairs(stock, row['gpu_results'][tier], target_profile=target_profile)
            delta = paired_effect(pairs, target_profile=target_profile)
            if delta is not None:
                ranked.append((-delta, row['id'], row))
    slots = screening.SHORTLIST if tier == screening.SCREEN else 4
    return [row for _, _, row in sorted(ranked, key=lambda item: item[:2])[:slots]]


def _bundle_runtime(bundle, cache, mode):
    from . import bluezone_runtime, lab_build

    # The bundle contains a Git base and a binary diff. Reuse the Lab's verified
    # mirror, including on cache hits where there may no longer be a source slot.
    with tempfile.TemporaryDirectory(dir=lab_build._mkdir(cache / 'tmp')) as scratch:
        files = Path(scratch)
        source = lab_build._unpack(bundle, files)['source']
        patch = files / source['patch']['name']
        bluezone_runtime.precheck_runtime_addition(patch, mode=mode)
        repo = lab_build._mirror(cache, source, files, {})
        return bluezone_runtime.inspect_patch(
            repo, source['base_commit'], patch, expected_tree=source['head_tree'], mode=mode,
        )


def _build(bundle, cache, cuda, mode=None, shared_ccache=None, jobs=None, *, target_profile=BLUEZONE):
    from .lab_build import RECIPES, assemble

    target = lab_profile(target_profile)
    if mode in ('fresh', 'release') and target.name != BLUEZONE:
        raise ValueError('Fresh and release qualification require Bluezone')
    runtime, substantive = _bundle_runtime(bundle, cache, mode or 'release')
    recipe = RECIPES['llama-server-cpu']
    recipe = dict(recipe, machine=target.machine, library_roots=[str(cuda)], flags=[
        *recipe['flags'], '-DGGML_CUDA=ON', f'-DCMAKE_CUDA_ARCHITECTURES={target.cuda_arch}-real',
        f'-DCMAKE_CUDA_COMPILER={cuda / "bin/nvcc"}',
    ], env={'PATH': f'{cuda / "bin"}:{{PATH}}'})
    env = dict(os.environ, LD_LIBRARY_PATH=str(cuda / 'lib64'))
    if shared_ccache:
        env['CCACHE_DIR'] = shared_ccache
    record = assemble(bundle, cache, recipes={'source-only': recipe}, image=False, jobs=jobs, build_env=env)
    record['substantive_patch_ok'] = substantive
    if mode in ('fresh', 'managed'):
        from .bluezone_runtime import library_manifest

        if runtime is not None:
            record['runtime'] = runtime
        record['runtime_libraries'] = library_manifest(Path(record['app']) / 'llama-server')
    return record


if __name__ == '__main__':
    # Prevent candidate descendants from opening the trusted driver's /proc PID file descriptors.
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    if prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
        raise OSError(ctypes.get_errno(), 'Unable to protect the isolated lab driver')
    action, *args = sys.argv[1:]
    # Reap descendants of the native launcher only inside the disposable PID namespace.
    if action in ('measure', 'measure-single', 'resident') and prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'Unable to supervise the isolated server group')
    if action == 'link-resident':
        from .bluezone_resident import link_driver
        result = link_driver(*map(Path, args))
    elif action == 'resident':
        from .bluezone_resident import isolated
        isolated(*map(Path, args[:3]), args[3])
        sys.exit(0)
    elif action == 'build':
        import argparse
        parser = argparse.ArgumentParser(allow_abbrev=False)
        parser.add_argument('--target-profile', default=BLUEZONE)
        parser.add_argument('bundle', type=Path)
        parser.add_argument('cache', type=Path)
        parser.add_argument('cuda', type=Path)
        parser.add_argument('mode', nargs='?')
        parser.add_argument('shared_ccache', nargs='?')
        parser.add_argument('jobs', nargs='?', type=int)
        try:
            result = _build(**vars(parser.parse_args(args)))
        except ValueError as exc:
            # Preserve the offending key within the wave's bounded diagnostic.
            raise SystemExit(str(exc)) from exc
    elif action == 'profile':
        from .gui_kernel_profile import isolated
        result = isolated(*args)
    elif action in ('measure', 'measure-single'):
        binary, model, cuda, gpu, tier, *runtime = args
        if tier != screening.SCREEN:
            tier = int(tier)
        result = _measure(Path(binary), {'model': Path(model), 'cuda': Path(cuda)}, gpu, tier,
                          *(json.loads(value) for value in runtime))
    else:
        raise ValueError('Unknown isolated lab operation')
    print(json.dumps(result))
