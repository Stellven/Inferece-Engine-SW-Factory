"""A real Actor capsule and task store. Only the CUDA build and GPU I/O are replaced."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event

import pytest

from jiuwenswarm.factory import (
    bluezone_screen, gui_wave_executor, gui_wave_lab, lab_lane_probe as probe,
    node_finalize, node_worker, scheduler, taskgraph,
)
from jiuwenswarm.factory.lab_dispatcher import default_dispatcher
from jiuwenswarm.factory.lab_manager import LabManager
from jiuwenswarm.factory.scheduler_brief import ccs_root
from jiuwenswarm.factory.store import ScopeDenied, Store


CC = 'factory.lab_manager'
NODE = 'integrate_compute'
GPUS = {f'GPU-0000000{i}-0123-4567-89ab-0123456789ab': str(i) for i in range(2)}


def _sample(prompt, speed, token):
    return dict(tokens=[token] * bluezone_screen.WINDOW, text=prompt, stop_type='limit', decode_tok_s=speed)


def _devices(tmp_path, monkeypatch):
    for gpu in GPUS:
        (tmp_path / (gpu + '.lock')).touch()
    monkeypatch.setenv('FACTORY_GPU_LOCK_DIR', str(tmp_path))
    monkeypatch.setenv('FACTORY_LAB_DISPATCH_DB', str(tmp_path / 'dispatch.sqlite'))
    monkeypatch.delenv('FACTORY_BLUEZONE_GPU_IDS', raising=False)


@contextmanager
def _actor(store, monkeypatch):
    repo = store.home / 'agent-workspace' / 'engine'
    repo.mkdir(parents=True)

    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()

    git('init', '-q')
    source = repo / 'kernel.cu'
    source.write_text('int x;\n')
    git('add', 'kernel.cu')
    git('-c', 'user.name=Test', '-c', 'user.email=test@localhost', 'commit', '-qm', 'baseline')
    grants = ['workspace.read', 'workspace.write', 'process.exec']
    task = store.create_task(dict(task_id='trial', objective='Test a CUDA change', target='bluezone-sm89',
                                  source=dict(subpath='engine', pre_integration_commit=git('rev-parse', 'HEAD')),
                                  allowed_effects=grants, constraints=dict(local_commits=True, lab_delivery='custody')))
    with store._transaction():
        taskgraph._apply_patch(store, 'trial', {'add': [dict(node_id=NODE, kind='integrate', title='Test candidate',
                                                             capability='factory.source_workbench.edit')]}, 0, 0, seed=True)
    node, = taskgraph.plan_get(store, 'trial')['nodes']
    final = node_finalize.draft_final(scheduler.preliminary_for(task, node, None))
    final['ccs'] = [dict(cc=cc, outputs=['result'], checker={'tools': []}) for cc in ('factory.source_workbench', CC)]
    admitted = scheduler.finalize(store, 'trial', NODE, final, 'Probe the current edit in Lab')
    assert admitted['admitted'], admitted
    scheduler.bind_dispatch(store, 'trial', taskgraph.plan_get(store, 'trial')['nodes'][0])
    actor = node_worker.actor_catalog([ccs_root()], store.home / 'ccstore', grants, repo, store.home, 'trial', NODE)
    env = dict(FACTORY_HOME=store.home, FACTORY_TASK_ID='trial', FACTORY_NODE_ID=NODE, FACTORY_WORKSPACE=repo,
               FACTORY_AGENT_ROLE='actor', FACTORY_ACTOR_DISPATCH_DIGEST=actor.dispatch_digest,
               FACTORY_PYTHON=sys.executable, PYTHONPATH=Path(__file__).resolve().parents[2])
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))

    def call(**inputs):
        receipt = actor.host.call(actor.release_for(CC), 'lane_probe', inputs)
        assert receipt['state'] == 'succeeded', receipt
        return receipt['outputs']['result']

    try:
        yield source, call
    finally:
        actor.stop_all()


@pytest.mark.skipif(os.name != 'posix', reason='The real Workbench and Bluezone locks use flock')
def test_actor_repairs_a_failed_build_and_polls_the_correct_source(tmp_path, monkeypatch):
    _devices(tmp_path, monkeypatch)
    inputs = dict(stock=tmp_path / 'stock', model=tmp_path / 'model.gguf', cuda=tmp_path)
    for name in ('stock', 'model'):
        inputs[name].write_text(name)
    trees, measured = [], []

    def build(row, builds, cache, cuda, mode, compiled):
        gui_wave_executor._verify_delivery_bundle(row, row['bundle'])
        trees.append(row['source']['head_tree'])
        if len(trees) == 1:
            raise RuntimeError('lab_build.BuildError: kernel.cu:2: error: undeclared name')
        binary = builds / 'llama-server'
        binary.write_text('candidate')
        return dict(executable_sha256=probe.lab_build.sha256_file(binary), runtime_libraries={},
                    substantive_patch_ok=len(trees) == 2,
                    seconds={'total': 3}), binary

    def measure(binary, paths, gpu, device, tier, limit, *, runtime, single):
        assert GPUS[gpu] == device and tier == bluezone_screen.SCREEN and single
        assert default_dispatcher().status()['targets']['bluezone-sm89']['leased_gpus'] == 1
        measured.append((gpu, bluezone_screen.launch(runtime)[1]))
        paths['server_log'].write_text('')
        return {w['id']: [_sample(w['id'], 10 if binary == inputs['stock'] else 12, 1)]
                for w in bluezone_screen.probes(gui_wave_lab.WORKLOADS)}, 100

    monkeypatch.setattr(gui_wave_executor, '_stage_build', build)
    monkeypatch.setattr(gui_wave_lab, '_measure_on_gpu', measure)
    with Store(tmp_path / 'home') as store, _actor(store, monkeypatch) as (source, call):
        manager = LabManager(store)
        with pytest.raises(ScopeDenied):
            probe.request_probe(manager, 'trial')
        with probe.serve(store.home, 'trial', tmp_path, inputs, GPUS, 1000):
            with monkeypatch.context() as stale, pytest.raises(ScopeDenied, match='current Actor'):
                stale.setenv('FACTORY_ACTOR_DISPATCH_DIGEST', 'prior-generation')
                probe.request_probe(manager, 'trial')
            with pytest.raises(ScopeDenied):
                probe.request_probe(manager, 'trial', probe_id='0' * 64)
            with pytest.raises(ValueError):
                probe.request_probe(manager, 'trial', probe_id='../other')
            source.write_text('int x = BAD;\n')
            first = call()['probe_id']
            failure = call(probe_id=first)
            assert failure['status'] == 'build_failed' and 'kernel.cu:2' in failure['error']
            assert 'speedup' not in failure and not measured
            source.write_text('const char *f = getenv("GGML_CUDA_TRY");\n')
            second = call()['probe_id']
            assert second != first
            result = call(probe_id=second)
            assert result['status'] == 'measured' and result['screen_only'] and result['speedup'] == 1.2
            assert result['short_tokens_match'] and 'parity' not in result
            assert call() == result and call(probe_id=first) == failure
            assert trees == [failure['head_tree'], result['head_tree']]
            assert measured == [(result['gpu'], {}), (result['gpu'], {'GGML_CUDA_TRY': '1'})]
            assert json.loads((tmp_path / 'lane-probes' / second / 'result.json').read_text()) == result
            source.write_text('GGML_LOG_INFO("active");\n')
            third = call(arm={})['probe_id']
            inactive = call(probe_id=third)
            assert inactive['status'] == 'inactive' and inactive['substantive_patch_ok'] is False
            assert 'speedup' not in inactive and inactive['screen_only']
            assert not default_dispatcher().status()['active_leases']
        assert taskgraph.plan_get(store, 'trial')['nodes'][0]['state'] != 'done'
        assert not (tmp_path / 'lab-report.json').exists()
        assert not list(probe._root(store.home, 'trial').glob('*/cache'))
        with pytest.raises(ScopeDenied):
            probe.request_probe(manager, 'trial', probe_id=second)


@pytest.mark.parametrize('arm', [{'env': {'LD_PRELOAD': 'bad'}}, {'args': ['-m', '/other/model']},
                                 {'command': ['make']}, {'activation_markers': ['two\nlines']}])
def test_lane_cannot_supply_a_host_command_model_or_unchecked_runtime(arm):
    with pytest.raises(ValueError):
        probe._settings(arm)


@pytest.mark.skipif(os.name != 'posix', reason='Bluezone leases use flock')
@pytest.mark.parametrize('cancelled', [True, False])
def test_abandoned_or_failed_probe_releases_its_gpu(tmp_path, monkeypatch, cancelled):
    _devices(tmp_path, monkeypatch)
    stop = Event()
    if cancelled:
        stop.set()

    def fail(gpu, device):
        assert not cancelled
        raise RuntimeError('server failed to start')

    with pytest.raises(RuntimeError, match='wave ended' if cancelled else 'server failed'):
        probe._dispatch('a' * 64, {'model': tmp_path / 'model.gguf'}, GPUS, stop, fail)
    status = default_dispatcher().status()
    assert not status['active_leases'] and not status['queue_depth']


@pytest.mark.parametrize('incomplete', ['stock', 'candidate'])
def test_incomplete_decode_cannot_produce_a_speed_ratio(tmp_path, monkeypatch, incomplete):
    def measure(binary, paths, *args, **kwargs):
        rows = {w['id']: [_sample(w['id'], 5, 1)] for w in bluezone_screen.probes(gui_wave_lab.WORKLOADS)}
        if binary.name == incomplete:
            next(iter(rows.values()))[0]['tokens'].pop()
        return rows, 100

    monkeypatch.setattr(gui_wave_lab, '_measure_on_gpu', measure)
    with pytest.raises(ValueError, match='Incomplete Bluezone screen windows'):
        probe._measure(tmp_path, {'stock': tmp_path / 'stock'}, 'gpu', '0', 1000, tmp_path / 'candidate', {})


@pytest.mark.parametrize('logs,match,status', [
    (('', ''), True, 'activation_missing'),
    (('enabled', 'enabled'), True, 'activation_ambiguous'),
    (('', 'enabled'), True, 'activation_ambiguous'),
    (('stock started', 'enabled'), False, 'output_changed'),
    (('stock started', 'enabled'), True, 'measured'),
])
def test_only_treat_a_candidate_marker_as_evidence(tmp_path, monkeypatch, logs, match, status):
    inputs = dict(stock=tmp_path / 'stock', model=tmp_path / 'model', cuda=tmp_path)
    runtime = probe._settings(dict(env={'LLAMA_TEST': '1'}, activation_markers=['enabled']))

    def measure(binary, paths, gpu, device, tier, limit, *, runtime, single):
        command, env = gui_wave_lab._server(binary, paths, gpu, '127.0.0.2', runtime)
        assert command[command.index('-lv') + 1] == '4'
        candidate = binary != paths['stock']
        assert ('LLAMA_TEST' in env) == candidate
        paths['server_log'].write_text(logs[int(candidate)])
        return {w['id']: [_sample(w['id'], 5, int(candidate and not match))]
                for w in bluezone_screen.probes(gui_wave_lab.WORKLOADS)}, 100

    monkeypatch.setattr(gui_wave_lab, '_measure_on_gpu', measure)
    result = probe._measure(tmp_path, inputs, 'gpu', '0', 1000, tmp_path / 'candidate', runtime)
    assert result['status'] == status and ('speedup' in result) == (status == 'measured')
    command = gui_wave_lab._server(inputs['stock'], inputs, 'gpu', 'localhost')[0]
    assert command.count('-lv') == 1 and command[command.index('-lv') + 1] == '4'
