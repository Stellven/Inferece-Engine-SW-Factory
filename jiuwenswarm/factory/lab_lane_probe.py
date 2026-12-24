"""Short, advisory measurements of a single Actor checkout before wave delivery.

Only the managed Lab process has model paths, the compiler, and GPU leases.
Native capsule calls can finish before a cold CUDA build and poll the same
immutable request on a later turn. No request here can complete a graph node.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import threading
import time

from . import bluezone_runtime, bluezone_screen, gui_wave_lab, lab_build
from .contract import atomic_json
from .redact import sanitize
from .release import digest_of
from .store import ScopeDenied, Store


def _scope(store, task_id, node_id):
    from . import final_binding, scheduler, scheduler_actions, taskgraph

    scheduler_actions.require_running(store, task_id)
    taskgraph.dispatch_precondition(store, task_id, node_id)
    node = next(n for n in taskgraph.plan_get(store, task_id)['nodes'] if n['node_id'] == node_id)
    binding = final_binding.frozen_binding(store, task_id, node_id)
    if node['kind'] != 'integrate' or not binding:
        raise ScopeDenied('A lane probe requires a dispatched integration node')
    final_binding.require_binding_current(store, task_id, node_id, binding)
    if 'factory.lab_manager' not in binding['releases']:
        extra = scheduler.extra_capsules(store, binding).get('factory.lab_manager', {})
        if 'lane_probe' not in extra.get('capabilities', ()):
            raise ScopeDenied('The Lab Manager probe is not bound to this node')
    return binding['digest']


def _root(home, task_id):
    return Path(home) / 'lab-lane-probes' / digest_of(task_id)


def _settings(arm):
    if arm is None:
        return None
    if not isinstance(arm, dict) or arm.keys() - {'env', 'args', 'activation_markers'}:
        raise ValueError('A probe accepts only candidate env, args and activation_markers')
    return bluezone_screen.arm_runtime(arm)


def request_probe(manager, task_id, *, arm=None, probe_id=None):
    """Submit a task-owned source snapshot or poll one of this dispatch's probes."""
    from .source_workbench import Workbench, require_source_guard

    store = manager.store
    node_id = os.environ.get('FACTORY_NODE_ID')
    workspace = os.environ.get('FACTORY_WORKSPACE')
    if not node_id or not workspace or os.environ.get('FACTORY_AGENT_ROLE') != 'actor':
        raise ScopeDenied('Probe requires an assigned Actor workspace')
    binding = _scope(store, task_id, node_id)
    if os.environ.get('FACTORY_ACTOR_DISPATCH_DIGEST') != binding:
        raise ScopeDenied('Lane probe requires the current Actor dispatch')
    root = _root(store.home, task_id)
    if not (root / 'active').is_file():
        raise ScopeDenied('No managed Bluezone Lab is serving this task')
    inbox = root / json.loads((root / 'active').read_text())
    if inbox.parent != root or inbox.is_symlink() or not inbox.is_dir():
        raise ScopeDenied('Invalid Lab session')
    polling = probe_id is not None
    if polling:
        if arm is not None or not isinstance(probe_id, str) or not re.fullmatch('[0-9a-f]{64}', probe_id):
            raise ValueError('Poll with only the returned probe_id')
        path = inbox / (probe_id + '.request')
        if not path.is_file() or json.loads(path.read_text())['binding'] != binding:
            raise ScopeDenied('Unknown probe for this dispatch')
    else:
        runtime = _settings(arm)
        bench = Workbench(store, task_id, bound_node=node_id, actor_workspace=workspace)
        base = store.get_task(task_id)['source']['pre_integration_commit']
        require_source_guard(bench, 'verify_change', {'base_commit': base})
        receipt = bench.verify_change({'base_commit': base})
        request = dict(task_id=task_id, node_id=node_id, binding=binding, base_commit=base,
                       head_tree=receipt['head_tree'], diff_sha256=receipt['diff_sha256'], runtime=runtime)
        probe_id = digest_of([inbox.name, request])
        path = inbox / (probe_id + '.request')
        # Worktrees share the temporary base ref used by git bundle.
        with lab_build._locked(root / 'source.lock'):
            if not path.exists():
                bundle = manager.source_bundle(task_id, bench.root, base, include_base=True, receipt=receipt)
                atomic_json(path, dict(request, artifact_id=bundle['artifact_id'], sha256=bundle['sha256']))
    answer = inbox / (probe_id + '.result')
    # Stay below the native capsule timeout even when the compiler is cold.
    if polling and not answer.exists():
        deadline = time.monotonic() + 30
        while not answer.exists() and time.monotonic() < deadline:
            time.sleep(.2)
    if answer.exists():
        return json.loads(answer.read_text())
    return dict(probe_id=probe_id, status='pending', screen_only=True,
                next='Poll lane_probe with only probe_id in inputs. Omit the previous cc_call key.')


def _source(home, task_id, request):
    from .scheduler_direct import _extract_patch_opt_in_env_flags

    with Store(home) as store:
        if request['task_id'] != task_id or _scope(store, task_id, request['node_id']) != request['binding']:
            raise ScopeDenied('The probe dispatch changed before compilation')
        artifact = store.read_artifact(task_id, request['artifact_id'])
        bundle = (home / artifact['location']).resolve(strict=True)
        base = store.get_task(task_id)['source']['pre_integration_commit']
    if (not bundle.is_relative_to(home.resolve()) or artifact['sha256'] != request['sha256']
            or lab_build.sha256_file(bundle) != request['sha256']):
        raise ValueError('Changed probe bundle')
    document = lab_build.read_bundle(bundle)
    source = document['source']
    if (document['recipe'] != 'source-only' or document['extra_flags'] or document['deps']
            or not source.get('base_bundle') or base != source['base_commit'] or base != request['base_commit']
            or source['head_tree'] != request['head_tree'] or source['patch']['sha256'] != request['diff_sha256']):
        raise ValueError('Probe bundle differs from the assigned change')
    runtime = request['runtime']
    if runtime is None:
        with tarfile.open(bundle) as archive:
            flags = _extract_patch_opt_in_env_flags(archive.extractfile('patch.diff').read())
        runtime = bluezone_screen.arm_runtime({'env': flags})
    bluezone_screen.launch(runtime)
    return dict(id='candidate', source=source, bundle=bundle, bundle_sha256=artifact['sha256']), runtime


def _measure(directory, inputs, gpu, device, limit, binary, runtime):
    """Use the same card, short prompts, log level and single-stream reader for both arms."""
    markers = runtime.get('activation_markers', ())
    samples, rates, peaks, logs = {}, {}, {}, {}
    for name, executable, settings in (('stock', inputs['stock'], {}), ('candidate', binary, runtime)):
        log = directory / (name + '.log')
        rows, peaks[name] = gui_wave_lab._measure_on_gpu(
            executable, dict(inputs, server_log=log), gpu, device, bluezone_screen.SCREEN,
            limit, runtime=settings, single=True)
        gui_wave_lab._validate_screen(rows)
        samples[name] = rows
        rates[name] = gui_wave_lab._rates(rows)
        logs[name] = gui_wave_lab._server_log(log, markers)['activation_markers']
        atomic_json(directory / (name + '.json'), rows)
    same = gui_wave_lab._parity(samples['candidate'], samples['stock'])
    result = dict(status='measured', gpu=gpu, stock_tok_s=rates['stock'], candidate_tok_s=rates['candidate'],
                  short_tokens_match=same, activation_markers=logs['candidate'], peak_mib=peaks)
    if not all(logs['candidate'].values()):
        result['status'] = 'activation_missing'
    elif any(hit is not False for hit in logs['stock'].values()):
        result['status'] = 'activation_ambiguous'
    elif not same:
        result['status'] = 'output_changed'
    else:
        result['speedup'] = rates['candidate'] / rates['stock']
    return result


def _dispatch(probe_id, inputs, gpus, stop, measure):
    from .bluezone_wave_dispatch import BLUEZONE, _dispatcher

    def run(job):
        if job.payload != payload:
            raise ValueError('Unexpected lane probe job')
        gpu, = job.assigned_gpus
        return measure(gpu, gpus[gpu])

    run.wave_task_id = 'lane-probe-' + probe_id
    payload = dict(bluezone_wave_task=run.wave_task_id)
    dispatcher = _dispatcher(gpus, run)
    job = dispatcher.enqueue(run.wave_task_id, run.wave_task_id, BLUEZONE, inputs['model'].name,
                             payload, required_gpus=1, idempotency_key=run.wave_task_id)
    try:
        while job.state in ('queued', 'leased', 'running'):
            if stop.is_set():
                raise RuntimeError('Managed wave ended while waiting for the GPU')
            dispatcher.dispatch_next(target_profile=BLUEZONE)
            job = dispatcher.get_job(job.job_id)
            if job.state == 'queued':
                stop.wait(.5)
        if job.state != 'completed':
            raise RuntimeError(job.error or job.state)
        return dict(job.receipt, job_id=job.job_id)
    finally:
        if job.state in ('queued', 'leased', 'running'):
            dispatcher.abandon_bluezone_wave(run.wave_task_id)


def _pins(inputs):
    return {name: lab_build.sha256_file(inputs[name]) for name in ('stock', 'model')}


def _execute(home, task_id, directory, inputs, gpus, limit, path, stop):
    from . import gui_wave_executor as executor

    request = json.loads(path.read_text())
    probe_id = path.stem
    evidence = directory / 'lane-probes' / probe_id
    evidence.mkdir(parents=True)
    result = dict(probe_id=probe_id, screen_only=True, node_id=request['node_id'], base_commit=request['base_commit'],
                  head_tree=request['head_tree'], diff_sha256=request['diff_sha256'], model=inputs['model'].name)
    stage = 'source'
    try:
        row, runtime = _source(home, task_id, request)
        stage = 'build'
        # Private to this managed batch. The session removes its compiler cache
        # on exit, and the formal wave always builds from independent custody.
        cache = path.parent / 'cache'
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=evidence) as scratch:
            started = time.monotonic()
            build, binary = executor._stage_build(row, Path(scratch), cache, inputs['cuda'], 'managed', {})
            bluezone_runtime.verify_libraries(binary, build['runtime_libraries'])
            result.update(executable_sha256=build['executable_sha256'], build_reused=bool(build.get('reused')),
                          libraries_sha256=digest_of(build['runtime_libraries']),
                          build_seconds=round(time.monotonic() - started, 3))
            atomic_json(evidence / 'build.json', {k: v for k, v in build.items() if k not in ('app', 'artifacts')})
            stage = 'launch'
            runtime = bluezone_screen.merged_runtime(build.get('runtime', {}), runtime)
            result['runtime'] = runtime
            result['input_sha256'] = _pins(inputs)
            stage = 'measure'

            def measure(gpu, device):
                with Store(home) as store:
                    if _scope(store, task_id, request['node_id']) != request['binding']:
                        raise ScopeDenied('The Actor dispatch changed during compilation')
                return _measure(evidence, inputs, gpu, device, limit, binary, runtime)

            observed = _dispatch(probe_id, inputs, gpus, stop, measure)
            if _pins(inputs) != result['input_sha256']:
                raise ValueError('Model or stock binary changed during the probe')
            if lab_build.sha256_file(binary) != build['executable_sha256']:
                raise ValueError('Candidate executable changed during the probe')
            bluezone_runtime.verify_libraries(binary, build['runtime_libraries'])
            result.update(observed)
            if build.get('substantive_patch_ok') is False:
                result.update(status='inactive', substantive_patch_ok=False)
                result.pop('speedup', None)
    except (OSError, ValueError, RuntimeError, KeyError, ScopeDenied) as exc:
        result.update(status=stage + '_failed', error=lab_build.build_diagnostic(exc))
    atomic_json(evidence / 'result.json', result)
    return result


@contextmanager
def serve(home, task_id, directory, inputs, gpus, vram_limit):
    """One serial Lab worker per managed batch. No actor subprocess owns a GPU."""
    root = _root(home, task_id)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    stop = threading.Event()
    with tempfile.TemporaryDirectory(dir=root) as session:
        inbox = Path(session)

        def work():
            while not stop.wait(.25):
                for path in sorted(inbox.glob('*.request')):
                    answer = path.with_suffix('.result')
                    if stop.is_set() or answer.exists():
                        continue
                    try:
                        result = _execute(home, task_id, directory, inputs, gpus, vram_limit, path, stop)
                    except Exception as exc:
                        result = dict(probe_id=path.stem, status='probe_failed', screen_only=True,
                                      error=sanitize(str(exc))[-1200:])
                    atomic_json(answer, result)

        thread = threading.Thread(target=work, name='bluezone-lane-lab')
        thread.start()
        try:
            atomic_json(root / 'active', inbox.name)
            yield
        finally:
            (root / 'active').unlink(missing_ok=True)
            stop.set()
            thread.join()
