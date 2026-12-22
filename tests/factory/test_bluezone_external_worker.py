"""Loopback HTTP coverage with fixture builds and GPU measurements."""
from copy import deepcopy
import time

import pytest

from jiuwenswarm.factory import bluezone_external_worker as worker, bluezone_wave_dispatch as dispatch
from jiuwenswarm.factory import fresh_bluezone, gui_wave_executor, gui_wave_isolation, gui_wave_lab
from jiuwenswarm.factory.lab_agent import LabAgent
from jiuwenswarm.factory.lab_build import sha256_file
from jiuwenswarm.factory.lab_http import RemoteError
from jiuwenswarm.factory.lab_manager import LabManager
from jiuwenswarm.factory.redact import sanitize
from jiuwenswarm.factory.store import Store
from test_bluezone_wave_dispatch import _assert_pair_held, mismatch_tier, wave  # noqa: F401
from test_lab_dispatcher import lock_dir  # noqa: F401
from test_lab_http import FACTORY, LAB, remote, server  # noqa: F401


@pytest.fixture
def external(wave, server, tmp_path, monkeypatch):
    args, calls = wave
    directory, inputs, gpus, _, handoff = args
    # M2 pins the rendered Scheduler profile separately from the raw CUDA JSON.
    profile_doc = directory / 'op-profile-sm89.md'
    profile_doc.write_text('# CUDA operation profile\n\n{}\n')
    handoff['profile_sha256'] = sha256_file(profile_doc)
    assert handoff['profile_sha256'] != sha256_file(inputs['profile'])
    url, _ = server
    monkeypatch.setenv('FACTORY_BLUEZONE_EXTERNAL_ROOT', str(tmp_path))
    monkeypatch.setenv('FACTORY_BLUEZONE_EXTERNAL_AGENT', 'isolated-worker')
    monkeypatch.setenv('FACTORY_BLUEZONE_LAB_MAILBOX_URL', url)
    monkeypatch.setenv('FACTORY_BLUEZONE_LAB_FACTORY_TOKEN', FACTORY)
    monkeypatch.setenv('FACTORY_BLUEZONE_LAB_AGENT_TOKEN', LAB)
    monkeypatch.setenv('FACTORY_BLUEZONE_GPU_IDS', ','.join(gpus))
    monkeypatch.setattr(worker, 'check_isolation', lambda: None)
    monkeypatch.setattr(gui_wave_executor, '_gpu_ids', lambda: dict(reversed(list(gpus.items()))))
    monkeypatch.setattr(gui_wave_executor, '_inputs', lambda root: inputs)
    factory = remote(url, FACTORY, tmp_path, 'factory')

    def start(handoff=None, *, seed=None, files=None):
        path, _, _, deliveries, original = args
        if seed:
            path = path / 'qualification'
            path.mkdir()
            deliveries = []
        handoff = sanitize(handoff or original)
        files = files or inputs
        with Store(path / 'wave-lab') as store:
            manager = LabManager(store, factory)
            task = dispatch.wave_task_id(path, handoff.get('attempt_id'))
            pins = dispatch._stage_external_inputs(path, files, deliveries, handoff)
            package_id = dispatch._compose(manager, task, files, deliveries, handoff, seed, external=pins)
            request_id = manager.send(task, package_id, 'fixture-job')['request_id']
        return request_id, task, path

    def agent(name='isolated-worker'):
        return worker.ExternalBluezoneWaveAgent(remote(url, LAB, tmp_path, name), name=name, kind='command',
                                                profile=gui_wave_executor.BLUEZONE, state=tmp_path / name)

    return start, agent, directory, factory, calls


def test_external_worker_returns_measured_report_and_ignores_other_agent_names(external, tmp_path):
    start, agent, _, factory, calls = external
    request_id, task, directory = start()
    assert not worker.run_request(agent('another-worker'), tmp_path, request_id)
    assert factory.thread(request_id)['state'] == 'requested'
    assert not calls

    running_agent = agent()
    assert worker.main(['--once', '--state', str(running_agent.state)]) == 0
    assert not worker.run_request(running_agent, tmp_path, request_id)
    with Store(directory / 'wave-lab') as store:
        observed = LabManager(store, factory).report(task, request_id)
    assert observed['valid'] and observed['report']['lab'] == running_agent.identity
    assert observed['report']['files'][0]['sha256'] == sha256_file(directory / dispatch.REPORT)
    assert calls.count('build') == 1 and len(calls) == 9


def test_worker_rejects_factory_token_before_claiming(external, tmp_path, monkeypatch, capsys):
    start, _, _, factory, calls = external
    request_id, _, _ = start()
    monkeypatch.setenv('FACTORY_BLUEZONE_LAB_AGENT_TOKEN', FACTORY)
    assert worker.main(['--once', '--state', str(tmp_path / 'worker')]) == 2
    assert 'requires a Lab mailbox token' in capsys.readouterr().err
    assert factory.thread(request_id)['state'] == 'requested'
    assert not calls


@pytest.mark.parametrize('missing', ['MAILBOX_URL', 'AGENT_TOKEN'])
def test_worker_requires_dedicated_mailbox_credentials(external, tmp_path, monkeypatch, missing):
    monkeypatch.delenv('FACTORY_BLUEZONE_LAB_' + missing)
    monkeypatch.setenv('FACTORY_LAB_MANAGER_URL', 'http://manager.test')
    monkeypatch.setenv('FACTORY_LAB_TOKEN', FACTORY)
    monkeypatch.setattr(worker, 'RemoteMailbox', lambda *a, **kw: pytest.fail('unexpected mailbox connection'))
    with pytest.raises(SystemExit) as error:
        worker.main(['--once', '--state', str(tmp_path / 'worker')])
    assert error.value.code == 2


def test_pair_heartbeat_publishes_the_limiting_gpu_and_detects_either_lease(external, wave, monkeypatch):
    _, agent, _, factory, _ = external
    args, _ = wave
    gpu0, gpu1 = args[2]
    rows = [f'{gpu0}, 10000, 0', f'{gpu1}, 9000, 0']

    def query(field, gpu):
        if field == '--query-gpu=uuid,memory.free,utilization.gpu':
            return '\n'.join(rows)
        assert field == '--query-compute-apps=pid' and gpu in args[2]
        return ''

    monkeypatch.setattr(worker.lab_device, '_query', query)
    with worker._pair_heartbeat(agent()):
        deadline = time.monotonic() + 5
        while not (device := factory.health().get('device')) and time.monotonic() < deadline:
            time.sleep(0.01)
    assert device['gpu_uuid'] == gpu1 and device['free_vram_bytes'] == 9000 << 20
    assert device['profile'] == gui_wave_executor.BLUEZONE and not device['busy']
    with gui_wave_isolation.gpu_locks([gpu0]):
        assert worker._pair_observation(None)['busy']
    rows.pop()
    assert worker._pair_observation(None) is None


@pytest.mark.parametrize('changed_receipt', [False, True])
def test_external_worker_staged_publication_recovers_after_restart(external, wave, tmp_path, monkeypatch, changed_receipt):
    start, agent, _, factory, calls = external
    request_id, _, directory = start()

    def unavailable(*args, **kwargs):
        raise RemoteError('Fixture report publication unavailable', status=503)

    with monkeypatch.context() as patch:
        patch.setattr(LabAgent, '_publish_report', unavailable)
        with pytest.raises(RemoteError, match='publication unavailable'):
            worker.run_request(agent(), tmp_path, request_id)
    assert factory.thread(request_id)['state'] == 'running'

    if changed_receipt:
        args, _ = wave
        path = directory / 'lab' / f"{args[3][0]['id']}-tier1.json"
        evidence = gui_wave_executor.read_object(path)
        del evidence['runtime']
        gui_wave_executor.write_json(path, evidence)

    monkeypatch.setattr(worker, 'share_gpu_locks', unavailable)
    assert worker.run_request(agent(), tmp_path, request_id)
    thread = factory.thread(request_id)
    assert thread['state'] == ('failed' if changed_receipt else 'reported')
    assert sum(m['type'] == 'report' for m in thread['messages']) == (0 if changed_receipt else 1)
    assert calls.count('build') == 1 and len(calls) == 9


@pytest.mark.parametrize('change', ['arm', 'runtime', 'gate_policy'])
def test_standard_external_wave_rejects_mismatched_arm_before_build(external, wave, tmp_path, change):
    start, agent, _, factory, calls = external
    args, _ = wave
    handoff = deepcopy(args[-1])
    delivery = handoff['deliveries'][0]
    if change == 'runtime':
        args[3][0]['runtime'] = {'switches': {'LLAMA_MAMBA_BLOCK_FUSE': True}}
        delivery['runtime'] = {'switches': {'LLAMA_MAMBA_BLOCK_FUSE': 1}}
    else:
        delivery[change] = 'arm2' if change == 'arm' else 'quality_non_inferiority'
    request_id, _, _ = start(handoff)
    assert worker.run_request(agent(), tmp_path, request_id)
    assert factory.thread(request_id)['state'] == 'rejected'
    assert not calls


def test_external_worker_loads_the_selected_staged_model(external, wave, tmp_path, monkeypatch):
    start, agent, _, factory, calls = external
    args, _ = wave
    _, inputs, _, _, _ = args
    selected = {'model_id': 'model/fixture', 'pack_id': 'fixture-q4'}
    request_id, _, _ = start(files=dict(inputs, model_meta=dict(selected, source='registered')))

    def read_catalog(root, *, spec):
        assert root == tmp_path and spec == selected
        return inputs

    monkeypatch.setattr(gui_wave_executor, '_inputs', read_catalog)
    assert worker.run_request(agent(), tmp_path, request_id)
    assert factory.thread(request_id)['state'] == 'reported'
    assert calls.count('build') == 1


@pytest.mark.parametrize('change', ['source', 'symlink', 'manifest', 'raw_profile', 'scheduler_profile'])
def test_external_worker_rejects_changed_staged_inputs(external, tmp_path, change):
    start, agent, _, factory, calls = external
    request_id, _, directory = start()
    manifest = directory / 'wave-lab' / 'external-inputs.json'
    if change == 'raw_profile':
        (tmp_path / 'profile.json').write_bytes(b'changed CUDA profile')
    elif change == 'scheduler_profile':
        (directory / 'op-profile-sm89.md').write_bytes(b'changed Scheduler profile')
    elif change == 'manifest':
        plan = gui_wave_executor.read_object(manifest)
        plan['vram_limit_mib'] += 1
        gui_wave_executor.write_json(manifest, plan)
    else:
        bundle, = (manifest.parent / 'source-bundles').iterdir()
        if change == 'source':
            bundle.write_bytes(b'changed custody')
        else:
            original = tmp_path / 'outside.bundle'
            bundle.rename(original)
            bundle.symlink_to(original)

    assert worker.run_request(agent(), tmp_path, request_id)
    assert factory.thread(request_id)['state'] == 'rejected'
    assert not calls


def test_external_worker_defers_busy_gpus_and_acknowledges_cancellation(external, wave, tmp_path):
    start, agent, _, factory, calls = external
    args, _ = wave
    request_id, task, directory = start()
    with gui_wave_isolation.gpu_locks(args[2]):
        assert not worker.run_request(agent(), tmp_path, request_id)
        assert factory.thread(request_id)['state'] == 'requested'
    with Store(directory / 'wave-lab') as store:
        LabManager(store, factory).cancel(task, request_id)
    assert worker.run_request(agent(), tmp_path, request_id)
    assert factory.thread(request_id)['state'] == 'cancelled'
    assert not calls


def test_external_worker_acknowledges_cancellation_before_posting_report(external, tmp_path, monkeypatch):
    start, agent, _, factory, calls = external
    request_id, task, directory = start()
    original = worker.ExternalBluezoneWaveAgent._publish_report

    def cancel_before_post(running_agent, rid, body, files):
        with Store(directory / 'wave-lab') as store:
            LabManager(store, factory).cancel(task, rid)
        return original(running_agent, rid, body, files)

    monkeypatch.setattr(worker.ExternalBluezoneWaveAgent, '_publish_report', cancel_before_post)
    assert worker.run_request(agent(), tmp_path, request_id)
    thread = factory.thread(request_id)
    assert thread['state'] == 'cancelled'
    assert all(message['type'] != 'report' for message in thread['messages'])
    assert calls.count('build') == 1 and len(calls) == 9


def test_external_worker_resolves_fresh_seed_qualification(external, wave, lock_dir, tmp_path, monkeypatch):
    start, agent, _, factory, calls = external
    args, _ = wave
    directory, inputs, gpus, _, original = args
    files = {key: value for key, value in inputs.items() if key != 'profile'}
    binary = directory / 'seed-server'
    binary.write_bytes(b'fixture-seed')
    seed_sha = sha256_file(binary)
    identity = dict(model=fresh_bluezone.MODEL,
                    seed=dict(commit='c' * 40, executable_sha256=seed_sha, runtime_libraries={}), seed_runtime={})
    staged = fresh_bluezone.Inputs(files, directory, binary, identity)
    monkeypatch.setattr(fresh_bluezone, 'inputs', lambda: staged)
    handoff = dict(deepcopy(original), campaign_id='qualification', continuous_campaign_id=directory.name,
                   fresh_inputs=identity, deliveries=[], profile_sha256=None)
    request_id, _, qualification = start(handoff, seed=staged.seed, files=files)

    def benchmark(path, inputs, devices, contenders, budget, *, fresh):
        _assert_pair_held(lock_dir)
        assert (path, inputs, devices, contenders, budget, fresh) == (
            qualification, files, gpus, [staged.seed], handoff['vram_limit_mib'], identity)
        calls.append('qualification')
        lab = path / 'lab'
        lab.mkdir()
        pins = {k: sha256_file(files[k]) for k in ('model', 'stock')}
        gui_wave_executor.write_json(lab / 'inputs.json', dict(gpu_ids=list(devices), sha256=pins, fresh_inputs=fresh))
        pair = [dict(gpu=g, parity=True, decode_tok_s=50) for g in devices]
        rows = []
        for arm, role in ((staged.seed['id'], 'candidate'), ('stock-q4-k-m', 'baseline')):
            rows.append(dict(id=arm, role=role, quant='Q4_K_M', gpu_results=dict(tier1=pair, tier2=pair)))
            for tier in (1, 2):
                gui_wave_executor.write_json(lab / f'{arm}-tier{tier}.json', dict(results=pair))
        return rows

    monkeypatch.setattr(gui_wave_lab, 'benchmark', benchmark)
    assert worker.run_request(agent(), tmp_path, request_id)
    assert factory.thread(request_id)['state'] == 'reported'
    assert calls == ['qualification']
