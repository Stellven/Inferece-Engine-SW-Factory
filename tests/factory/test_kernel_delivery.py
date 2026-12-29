"""Real manager-side scoring, mailbox admission bindings and independent diagnostic artifacts."""
import copy
import hashlib
import json
import threading
from pathlib import Path
import runpy
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from deploy.lab_agent import spark_command_adapter as adapter
from deploy.lab_agent.lab_loop_manager import NSparkLabManager
from jiuwenswarm.factory import kernel_delivery as kd, kernel_profile as kp, lab_packaging, release
from jiuwenswarm.factory.ccs.roofline_kernel_profiler.run import _profile_decode
from jiuwenswarm.factory.lab_agent import LabAgent
from jiuwenswarm.factory.lab_mailbox import Mailbox, canonical, request_id_for
from jiuwenswarm.factory.store import Store
from jiuwenswarm.factory.variant_matrix import SlotOption, SlotSpec, export_sealed_wave_bundle, plan_dimensional_wave

from test_bluezone_wave_dispatch import (  # noqa: F401
    isolate_wave_notifications, lock_dir, mismatch_tier, wave as dispatch_inputs,
)
from test_lab_http import FACTORY, LAB, server  # noqa: F401
from test_lab_device_dispatch import PC, cluster, package as device_package, rid  # noqa: F401

GPU = 'GPU-8541770f-4028-4dfb-ae75-2bfa8452646f'
TARGET = 'bluezone-sm89'


def wave(root, options=None):
    shape = dict(C=1, D=5, R=1)
    slots = (SlotSpec('D_choice', (), tuple(SlotOption(s) for s in ['stock', 'a', 'b', 'c', 'd'])),)
    return export_sealed_wave_bundle(root, campaign_id='wave', target_profile=TARGET,
                                     dimension_shape=shape, parent_winner=None, model_packs={},
                                     combos=plan_dimensional_wave(slots, dimension_shape=shape), profiling=options)


def test_plan(tmp_path):
    plain = wave(tmp_path)
    assert plain == wave(tmp_path, dict(kernel_profile=False))
    plan = wave(tmp_path, dict(profile_tier='tier3a'))
    assert kd.verify_wave(plan)['finalists'] == 1
    assert plan['sha256'] != plain['sha256']
    plan['comparison_plan']['profiling']['finalists'] = 3
    with pytest.raises(ValueError):
        kd.verify_wave(plan)


def setup(root, binary, model, gpu):
    prompt = b'Write a list of ten interesting facts about the planets in the solar system.'
    inputs = root / 'inputs' / 'workload'
    inputs.mkdir(parents=True)
    (inputs / 'prompt').write_bytes(prompt)
    sha = hashlib.sha256(prompt).hexdigest()
    view = dict(schema='factory.contract/2', contract_id='contract', target=dict(profile=TARGET),
                arms=[dict(id='candidate', role='candidate')], inputs=dict(prompt=dict(sha256=sha)),
                workload=dict(requests=[dict(id='decode', input='prompt', params=dict(
                    temperature=0, seed=42, n_predict=33, cache_prompt=False))]),
                measurement=dict(metrics=dict(decode_tokens_per_second=dict(unit='tokens/s'))))
    imagesha = 'sha256:' + 'b' * 64
    member = dict(name=model.name, sha256=kp.file_digest(model), size=model.stat().st_size)
    manifest = dict(name='pack.json', sha256=kp.digest(member), size=100)
    launch = release.launch_section(dict(candidate=dict(argv=[], env={}, mounts=[dict(role='pack', target='/pack')])))
    doc = dict(engine=dict(platform=dict(os='linux', architecture='amd64'), requires=dict(cuda='12.8'),
                           manifest=dict(digest=imagesha), executable=dict(path='/opt/llama-server',
                                                                          sha256=kp.file_digest(binary))),
               pack=dict(first=model.name, members=[member], bytes=member['size'], manifest=manifest),
               workload=dict(assets=[dict(name='prompt', sha256=sha, size=len(prompt))]), launch=launch)
    rec = dict(task_id='wave', contract=dict(id='contract', sha256=kp.digest(view), document=view),
               target_id='host', target_profile=TARGET, engine_id='b' * 64, role='candidate',
               arm=dict(id='candidate', args=[], env={}), stages={},
               release=dict(document=doc, digest=release.digest_of(doc)),
               assembly_receipt=dict(release_digest=release.digest_of(doc)),
               model=dict(pack_manifest_sha256=manifest['sha256'], pack_manifest_size=100),
               tests=[dict(id='measure', profiled=False, repeats=1, workload=dict(ref='prompt', sha256=sha),
                           benchmark=dict(ref='llama-server', sha256=kp.file_digest(adapter.__file__)))])
    return rec


def package(rec, name):
    rec.update(candidate_id=name, request_id='delivery-' + name, package_id='parent-' + name)
    pkg = lab_packaging.build_v2_execution_package(
        rec=rec, release_doc=rec['release']['document'], release_digest=rec['release']['digest'],
        container_entrypoint='/opt/llama-server', image_digest='sha256:' + 'b' * 64)
    rec['agent_request_id'] = request_id_for(rec['request_id'], rec['release']['digest'], 'agent-exec')
    return pkg


def publish(mb, rid, pkg, report, files):
    bundle = pkg['release']
    doc = bundle['document']
    agent = LabAgent(mb)
    if rid not in mb.requests():
        mb.open_request(rid, pkg)
        mb.post(rid, 'factory', 'request', dict(package_id=pkg['package_id'], release_digest=bundle['digest']))
    agent.accept(rid)
    report['admission'] = dict(schema='factory.admission/1', decision='admitted', request_id=rid,
                               package_id=pkg['package_id'], contract_sha256=pkg['contract']['sha256'],
                               release_digest=bundle['digest'], launch_digest=doc['launch']['digest'],
                               image=dict(manifest_digest=doc['engine']['manifest']['digest']),
                               executable_sha256=doc['engine']['executable']['sha256'],
                               pack=release.pack_identity(doc['pack']))
    agent.report(rid, report, files)
    return kd._sha(mb.latest(rid, 'report'))


def manager(mb, records):
    # Exercise actual custody, durable state, observation and reconciliation code with local transport.
    mgr = NSparkLabManager.__new__(NSparkLabManager)
    mgr._lock = threading.RLock()
    mgr._mailbox = lambda *_: mb
    mgr.deliveries = records
    mgr.factory_home = mb.root / 'factory'
    mgr.state_file = mb.root / 'state.json'
    for name in ('runs', 'req_custody', 'req_to_target', 'profile_waves', 'profile_bindings',
                 'delivery_views', 'retries', 'retry_intents'):
        setattr(mgr, name, {})
    with Store(mgr.factory_home) as store:
        store.create_task(dict(task_id='wave', objective='Diagnostic integration', contract_id='contract'))
    return mgr


@pytest.mark.parametrize('field', ['workload_sha256', 'target_profile'])
def test_incomparable_candidates_cannot_share_a_ranking(tmp_path, monkeypatch, field):
    plan = wave(tmp_path, dict(kernel_profile=True))
    requests = {r['combo_id']: 'delivery-' + r['combo_id'] for r in plan['deliveries'][1:]}
    records = {rid: dict(candidate_id=name, runtime_receipt={'valid': True}) for name, rid in requests.items()}
    context = dict(workload_sha256='a' * 64, target_profile=TARGET, gpu_uuid=GPU)

    def qualified(manager, row, rid, rec):
        ctx = dict(context)
        if row == plan['deliveries'][-1]:
            ctx[field] = 'b' * 64 if field == 'workload_sha256' else 'other'
        return dict(context=ctx, target='host', score=42)

    monkeypatch.setattr(kd, '_candidate', qualified)
    with pytest.raises(ValueError, match='incomparable'):
        kd.dispatch(SimpleNamespace(deliveries=records), plan, requests)


@pytest.mark.parametrize('finalists', [1, 3])
@pytest.mark.parametrize('workers', [1, 2])
def test_finalists_and_independent_report(tmp_path, monkeypatch, finalists, workers):
    gpus = {'host': GPU, 'second': GPU[:-1] + '0'}
    targets = list(gpus)[:workers]
    mail = {target: Mailbox(tmp_path / target) for target in targets}
    for box in mail.values():
        monkeypatch.setattr(box, 'blobs_missing', lambda *_: [])
    records = {}
    mgr = manager(mail['host'], records)
    mgr._mailbox = lambda target, role: mail[target]
    plan = wave(tmp_path, dict(kernel_profile=True, finalists=finalists))
    binary = tmp_path / 'llama-server'
    binary.write_bytes(b'engine')
    binary.chmod(0o700)
    model = tmp_path / 'granite.gguf'
    model.write_bytes(b'GGUF')
    template = setup(tmp_path, binary, model, GPU)
    candidates = [row['combo_id'] for row in plan['deliveries'][1:]]
    for i, (name, score) in enumerate(zip(candidates, [34, 52, 25, 50], strict=True)):
        rec = records['delivery-' + name] = copy.deepcopy(template)
        target = rec['target_id'] = targets[i % workers]
        mb = mail[target]
        pkg = package(rec, name)
        report = dict(outcome='completed', summary='Uninstrumented', setup={},
                      results=[dict(test_id='measure', arm='candidate', request='decode',
                                    metric='decode_tokens_per_second', unit='tokens/s', value=score)])
        meta = dict(execution_mode='native_bluezone_cuda', executable_sha256=kp.file_digest(binary),
                    cuda_visible_devices=gpus[target])
        summary = tmp_path / 'summary.json'
        summary.write_text(json.dumps(dict(
            execution=dict(compiled_tests=dict(measure=dict(arms=dict(candidate=meta)))),
            live=dict(compiled_tests=dict(measure=dict(requests=dict(decode=dict(completions=[
                dict(token_ids=list(range(33)))]))))))))
        sha = publish(mb, rec['agent_request_id'], pkg, report, {'summary.json': summary})
        rec['runtime_receipt'] = dict(valid=True, verdict='pass', outcome='completed', report_sha256=sha)
        parent = rec['agent_request_id']
        with Store(mgr.factory_home) as store:
            for aid, value in [(parent + ':report.json', mb.latest(parent, 'report')),
                               ('lab-package:' + pkg['package_id'], pkg)]:
                store.put_artifact('wave', aid, (canonical(value) + '\n').encode(), 'application/json', None)
            store.append_observation('wave', dict(obs_id=parent + ':report', kind='lab_report',
                source_artifacts=[parent + ':report.json'], values=dict(request_id=parent,
                package_id=pkg['package_id'], valid=True, verdict='pass')))
    request = dict(wave_handoff=plan, requests={n: 'delivery-' + n for n in candidates})
    with pytest.raises(ValueError):
        NSparkLabManager.profile_wave(mgr, dict(request, rank=[]))
    last = records['delivery-' + candidates[-1]]
    receipt = last.pop('runtime_receipt')
    assert NSparkLabManager.profile_wave(mgr, request)['state'] == 'waiting'
    assert sum(len(box.requests()) for box in mail.values()) == 4
    mgr.profile_waves.clear()
    mgr._load_state()
    assert mgr.profile_waves[plan['sha256']] == request
    last['runtime_receipt'] = receipt
    original = copy.deepcopy(records)
    result = NSparkLabManager.profile_wave(mgr, request)
    assert result == NSparkLabManager.profile_wave(mgr, request)
    jobs = result['diagnostics']
    assert sum(len(box.requests()) for box in mail.values()) == 4 + finalists
    assert [j['context']['candidate_id'] for j in jobs] == [candidates[i] for i in [1, 3, 0][:finalists]]
    assert [j['tier'] for j in jobs] == ['auto'] + ['tier3a'] * (finalists - 1)
    for job in jobs:
        parent = records[request['requests'][job['context']['candidate_id']]]
        target = parent['target_id']
        assert mgr.req_custody[job['request_id']]['target_id'] == target
        spec, _ = kd.validate_child(mail[target].package(job['request_id']))
        assert spec['parent_request_id'] == parent['agent_request_id']
        assert spec['context']['gpu_uuid'] == gpus[target]
    rid = jobs[0]['request_id']
    mb = mail[mgr.req_custody[rid]['target_id']]
    child = mb.package(rid)
    spec, _ = kd.validate_child(child)
    bad = copy.deepcopy(child)
    bad['lab_task']['tests'][0]['measure'].append('decode_tokens_per_second')
    with pytest.raises(ValueError):
        kd.validate_child(bad)
    doc = dict(schema=kp.SCHEMA, context=spec['context'], requested_tier=spec['tier'], status='unavailable',
               tier3a=dict(status='unavailable', top_kernels=[]), tier3b=dict(status='unavailable'))
    report = dict(kd.report_fields(spec, doc), summary='No counters', setup={})
    assert not report['results'] and report['outcome'] == 'partial'
    assert kd.report_fields(dict(spec, strict=True), doc)['outcome'] == 'failed'
    evidence = tmp_path / kp.FILE
    evidence.write_text(json.dumps(doc))
    publish(mb, rid, child, report, {kp.FILE: evidence})
    mgr._collect_profiles()
    mgr._collect_profiles()
    assert mgr.req_custody[rid]['profile_archived']
    with Store(mgr.factory_home) as store:
        trace = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                                   'packages/software-factory-rsi/integrations/m2/trace.py'))['Trace']
        reports = {row['obs_id']: row for row in store._db.execute(
            "SELECT * FROM observations WHERE task_id='wave' AND kind='lab_report'")}
        parent_id = spec['parent_request_id']
        compiled = {
            parent_id: dict(
                candidate_id=spec['context']['candidate_id'],
                report_status='valid',
                report_verdict='pass',
                report=dict(artifact=dict(sha256=spec['context']['parent_sha256'])),
            ),
        }
        profiles = trace(store._db, mgr.factory_home, 'wave', True).kernel_profiles(compiled)
        assert len(profiles) == 1 and len(reports) == 4
        with pytest.raises(ValueError, match='Invalid v2 diagnostic parent'):
            trace(store._db, mgr.factory_home, 'wave', True).kernel_profiles(
                {parent_id: dict(compiled[parent_id], candidate_id='elsewhere')},
            )
        assert store.artifact_bytes('wave', rid + ':' + kp.FILE) == evidence.read_bytes()
    status = NSparkLabManager.profile_wave(mgr, request)['diagnostics'][0]
    assert status['summary']['status'] == 'unavailable'
    assert records == original
    with pytest.raises(ValueError):
        kd.validate_attachment(child, report, lambda *_: json.dumps(dict(doc, context=dict(
            spec['context'], candidate_id='elsewhere'))))
    payload = dict(target_profile=TARGET, measured_tok_s=52, active_bytes_gb=3,
                   kernel_profile=doc, profile_context=spec['context'])
    profile = _profile_decode(payload)['profile']
    assert profile['launch_overhead_ms'] is None and profile['calibration'] == 'modeled'
    with pytest.raises(ValueError):
        _profile_decode(dict(payload, profile_context=dict(spec['context'], parent_sha256='9'*64)))


@pytest.mark.parametrize('invalid', ['0', '-1', 'nan', 'inf', 'bad'])
def test_sandbox_rejects_invalid_build_timeout(monkeypatch, invalid):
    from jiuwenswarm.factory import gui_wave_isolation, lab_build

    monkeypatch.setattr(gui_wave_isolation.shutil, 'which', lambda name: name)
    monkeypatch.setenv('FACTORY_LAB_BUILD_TIMEOUT_S', invalid)
    with pytest.raises(lab_build.BuildError, match='FACTORY_LAB_BUILD_TIMEOUT_S'):
        gui_wave_isolation.sandbox()


def test_sandbox_enforces_build_timeout_before_wave_deadline(tmp_path, monkeypatch):
    import os
    import shutil
    import subprocess
    from jiuwenswarm.factory import bluezone_wave_dispatch, gui_wave_isolation, lab_build
    from test_lab_build import git

    # Exercise an actual bundled build without requiring user namespaces on CI.
    root = tmp_path / 'engine'
    git(tmp_path, 'init', '-q', str(root))
    (root / 'CMakeLists.txt').write_text(
        'cmake_minimum_required(VERSION 3.10)\nproject(deadline NONE)\n'
        'add_custom_target(llama-server COMMAND ${CMAKE_COMMAND} -E sleep 4)\n')
    git(root, 'add', 'CMakeLists.txt')
    git(root, 'commit', '-qm', 'fixture')
    bundle = tmp_path / 'source.tar'
    lab_build.make_bundle(root, git(root, 'rev-parse', 'HEAD'), bundle, 'llama-server-cpu', include_base=True)
    # Hosted runners install CMake outside /usr/bin. Expose just the fixture's
    # build tool without copying the host environment into the child.
    tools = tmp_path / 'tools'
    tools.mkdir()
    (tools / 'cmake').symlink_to(shutil.which('cmake'))
    monkeypatch.setattr(gui_wave_isolation.shutil, 'which', lambda name: name)
    monkeypatch.setenv('FACTORY_BLUEZONE_WAVE_TIMEOUT_S', '15')
    monkeypatch.setenv('FACTORY_LAB_BUILD_TIMEOUT_S', '1')
    args = gui_wave_isolation.lab_command('jiuwenswarm.factory.lab_build',
                                          ['assemble', bundle, '--cache', tmp_path / 'cache', '--no-image'])
    # Apply only the environment explicitly allowed past bubblewrap's --clearenv.
    start, end = args.index('--clearenv'), args.index('--')
    env = {args[i + 1]: args[i + 2] for i in range(start, end) if args[i] == '--setenv'}
    env['PATH'] = str(tools) + os.pathsep + env['PATH']
    result = subprocess.run(args[end + 1:], env=env, text=True, capture_output=True,
                            timeout=bluezone_wave_dispatch._wave_timeout())
    assert result.returncode == 2 and 'compile timed out after 1s' in result.stderr, result.stderr


def test_worker_shares_explicit_leases_without_consuming_agent_environment(lock_dir, monkeypatch):
    import os
    from jiuwenswarm.factory.gui_wave_isolation import gpu_locks, share_gpu_locks
    from test_lab_dispatcher import GPU0, GPU1

    with gpu_locks([GPU0, GPU1]) as held:
        inherited = tuple(os.dup(fd) for fd in held)
        for fd in inherited:
            os.set_inheritable(fd, True)
        monkeypatch.setenv('FACTORY_LAB_BLUEZONE_LEASE_FD', 'unrelated')
        for invalid in (inherited[:1], inherited[::-1]):
            with pytest.raises(ValueError), share_gpu_locks([GPU0, GPU1], inherited_fds=invalid):
                pytest.fail('missing or swapped leases were accepted')
        with share_gpu_locks([GPU1, GPU0], inherited_fds=inherited):
            with gpu_locks([GPU0, GPU1]) as leases:
                assert leases == inherited
                assert not any(map(os.get_inheritable, leases))
        assert os.environ['FACTORY_LAB_BLUEZONE_LEASE_FD'] == 'unrelated'


@pytest.mark.parametrize('dispatch_inputs', ['subprocess'], indirect=True)
@pytest.mark.parametrize('delay', [0, 2.5])
def test_real_backend_slow_build_deadline(dispatch_inputs, lock_dir, monkeypatch, delay):
    import sys
    from jiuwenswarm.factory import bluezone_wave_dispatch as dispatch
    from jiuwenswarm.factory import gui_wave_isolation
    from jiuwenswarm.factory.lab_dispatcher import _job_id, default_dispatcher
    from test_lab_build import assert_processes_gone

    args, _ = dispatch_inputs
    root, inputs, gpus, _, _ = args
    inputs['model_meta'] = dict(model_id='offline')
    script = (f'import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); '
              f'from test_bluezone_wave_dispatch import _fixture_child; _fixture_child({delay})')
    monkeypatch.setattr(dispatch, '_WORKER', (sys.executable, '-c', script))
    monkeypatch.setenv('FACTORY_BLUEZONE_WAVE_TIMEOUT_S', '2' if delay else '30')
    dispatcher = default_dispatcher()
    if delay:
        with pytest.raises(TimeoutError, match='Bluezone.*timed out'):
            dispatch.dispatch_wave(*args)
        job = dispatcher.get_job(_job_id(dispatch.wave_task_id(root, None)))
        assert job.state == 'failed' and 'timed out' in job.error and job.receipt is None
        assert not (root / 'build-finished').exists()
        assert not (root / dispatch.REPORT).exists()
        mailbox = Mailbox(root / 'wave-lab' / 'mailbox')
        rid, = mailbox.requests()
        assert mailbox.thread(rid)['state'] == 'failed'
    else:
        receipt = dispatch.dispatch_wave(*args)[-1]
        assert dispatcher.get_job(receipt['job_id']).state == 'completed'
        assert (root / 'build-finished').exists()
    assert_processes_gone(int((root / 'worker.pid').read_text()))
    if delay:
        assert_processes_gone(int((root / 'descendant.pid').read_text()))
    assert not dispatcher.status()['active_leases']
    with gui_wave_isolation.gpu_locks(gpus, lock_dir=lock_dir):
        pass


@pytest.mark.parametrize('dispatch_inputs', ['subprocess'], indirect=True)
def test_deadline_stops_real_worker_and_blocked_sandbox(dispatch_inputs, tmp_path, monkeypatch, server):
    import os
    from jiuwenswarm.factory import bluezone_wave_dispatch as dispatch, gui_wave_isolation
    from jiuwenswarm.factory.lab_dispatcher import default_dispatcher
    from test_lab_build import assert_processes_gone

    args, _ = dispatch_inputs
    root, _, gpus, _, _ = args
    url, served = server
    monkeypatch.setenv('FACTORY_BLUEZONE_LAB_MAILBOX_URL', url)
    monkeypatch.setenv('FACTORY_BLUEZONE_LAB_FACTORY_TOKEN', FACTORY)
    monkeypatch.setenv('FACTORY_BLUEZONE_LAB_AGENT_TOKEN', LAB)
    # Keep the production Python module, runner and sandbox launch. Only the
    # external sandbox executable is replaced with a TERM-resistant sleeper.
    executable = tmp_path / 'bwrap'
    executable.write_text('''#!/bin/sh
trap '' TERM
echo "$PPID $$" > "$PID_FILE"
exec sleep 30
''')
    executable.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('PID_FILE', str(root / 'sandbox.pids'))
    monkeypatch.setenv('FACTORY_BLUEZONE_WAVE_TIMEOUT_S', '2')
    with pytest.raises(TimeoutError, match='Bluezone.*timed out'):
        dispatch.dispatch_wave(*args)
    worker, sandbox = map(int, (root / 'sandbox.pids').read_text().split())
    assert_processes_gone(worker, sandbox)
    box = Mailbox(served)
    request, = box.requests()
    assert box.thread(request)['state'] == 'failed'
    assert 'timed out' in box.latest(request, 'failed')['body']['reason']
    assert not (root / dispatch.REPORT).exists()
    assert not default_dispatcher().status()['active_leases']
    with gui_wave_isolation.gpu_locks(gpus):
        pass


@pytest.mark.parametrize('dispatch_inputs', ['subprocess'], indirect=True)
def test_profile_deadline_keeps_published_report_for_collection(dispatch_inputs, monkeypatch):
    import sys
    from jiuwenswarm.factory import bluezone_wave_dispatch as dispatch, gui_wave_isolation, kernel_profile
    from test_bluezone_wave_dispatch import _profile_tool
    from jiuwenswarm.factory.lab_dispatcher import _job_id, default_dispatcher

    args, _ = dispatch_inputs
    root, inputs, _, _, handoff = args
    handoff['profiling'] = kernel_profile.policy(dict(profile_tier='tier3a'))
    inputs['model_meta'] = dict(model_id='offline')
    script = (f'import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); '
              'from test_bluezone_wave_dispatch import _fixture_child; _fixture_child(0)')
    monkeypatch.setattr(dispatch, '_WORKER', (sys.executable, '-c', script))
    monkeypatch.setenv('FACTORY_BLUEZONE_WAVE_TIMEOUT_S', '4')
    monkeypatch.setenv('PROFILE_FIXTURE', str(root / 'profiler-started'))
    monkeypatch.setattr(gui_wave_isolation, 'lab_python', _profile_tool)
    dispatcher = default_dispatcher()
    with pytest.raises(TimeoutError, match='Bluezone.*timed out'):
        dispatch.dispatch_wave(*args)
    job = dispatcher.get_job(_job_id(dispatch.wave_task_id(root, None)))
    assert job.state == 'failed' and job.bluezone_collection_pending
    assert (root / 'profiler-started').exists()
    assert not (root / 'profiler-finished').exists()
    assert not dispatcher.status()['active_leases']
    # Resume only collection. The existing build directory cannot be rebuilt.
    monkeypatch.delenv('PROFILE_FIXTURE')
    monkeypatch.setenv('FACTORY_BLUEZONE_WAVE_TIMEOUT_S', '30')
    receipt = dispatch.dispatch_wave(*args)[-1]
    assert receipt['request_id'] == job.receipt['request_id']
    assert receipt['report_sha256'] == job.receipt['report_sha256']
    assert not dispatcher.status()['active_leases']


def _source_candidate(n):
    pkg = device_package(n, PC)
    pkg.update(schema='factory.lab-package/1', runtime={})
    pkg['origin'].update(campaign_id='campaign', wave_id='wave-1', combo_id=f'combo-{n}')
    pkg['subjects'] = {'patch': dict(kind='source', identity=dict(head_tree='a' * 40),
                                   payload=dict(format='source-bundle'))}
    pkg['lab_task'] = dict(arms={'candidate': dict(subject='patch')},
                           tests=[dict(arms=['candidate'])])
    seed = 'wave-1' + f'combo-{n}' + 'a' * 40 + '{}'
    pkg['idempotency_key'] = hashlib.sha256(seed.encode()).hexdigest()[:32]
    return pkg


def _submit_to_manager(api, n, body, *, publish=False):
    path = 'messages' if publish else 'package'
    request = Request(f'{api.url}/v1/requests/{rid(n)}/{path}', method='POST' if publish else 'PUT',
                      data=canonical(body).encode(), headers={'Authorization': 'Bearer factory',
                                                            'Content-Type': 'application/json'})
    try:
        response = urlopen(request, timeout=5)
    except HTTPError as exc:
        response = exc
    with response:
        if response.status == 503:
            assert int(response.headers['Retry-After']) > 0
        return response.status, json.load(response)


@pytest.mark.parametrize('arms', [0, 2, 3])
def test_invalid_source_never_reaches_dispatch(cluster, arms):
    manager, api, workers = cluster
    pkg = _source_candidate(1)
    pkg['lab_task']['arms'] = {f'cand-{i}': {'subject': 'patch'} for i in range(arms)}
    status, error = _submit_to_manager(api, 1, pkg)
    assert status == 400 and error['code'] == 'invalid_arm_count'
    assert not manager.dispatcher.inbox.requests()
    assert not manager.dispatcher.queue.pending()
    assert all(not box.requests() for box in workers.values())


def test_spark_requires_one_matching_arm_before_queueing(cluster):
    manager, api, workers = cluster
    pkg = _source_candidate(1)
    for arms in ('x', {'candidate': {}}, None, [], [{}, {}], ['candidate'], [{'id': 'other'}]):
        pkg['lab_task']['extensions'] = {'spark.agent-v1': {'arms': arms}}
        status, error = _submit_to_manager(api, 1, pkg)
        assert (status, error.get('code')) == (400, 'invalid_arm_count')
    assert not manager.dispatcher.inbox.requests()
    assert not manager.dispatcher.queue.pending()
    assert all(not box.requests() for box in workers.values())


@pytest.mark.parametrize('runtime', [None, [], {'unknown': 1}, {'switches': {'BAD': '1'}}])
def test_bad_runtime_rejected_before_staging(cluster, runtime):
    manager, api, _ = cluster
    status, error = _submit_to_manager(api, 1, dict(_source_candidate(1), runtime=runtime))
    assert status == 400 and error['code'] == 'invalid_runtime_schema'
    assert not manager.dispatcher.inbox.requests()


@pytest.mark.parametrize('wave', [False, True], ids=['direct', 'wave'])
@pytest.mark.parametrize(('args', 'valid'), [(['--batch-size', '0'], False), (['--batch-size'], False),
                                          (['--batch-size', '16'], True)],
                         ids=['zero', 'missing', 'valid'])
def test_native_arm_runtime_checked_before_staging(cluster, wave, args, valid):
    from jiuwenswarm.factory.lab_submission import candidate_key

    manager, api, workers = cluster
    pkg = _source_candidate(1)
    pkg['lab_task']['arms']['candidate']['args'] = args
    if wave:
        pkg['runtime'] = {'launch': {'--batch-size': '16'}}
        tree = pkg['subjects']['patch']['identity']['head_tree']
        pkg['idempotency_key'] = candidate_key(pkg['origin'], tree, pkg['runtime'])
    else:
        pkg['origin'] = {'task_id': 'task-1', 'node_id': 'deliver'}
        del pkg['runtime'], pkg['idempotency_key']

    status, result = _submit_to_manager(api, 1, pkg)
    if valid:
        expected = 200 if wave else 201
        assert status == expected
        body = dict(type='request', body={'package_id': pkg['package_id']})
        assert _submit_to_manager(api, 1, body, publish=True)[0] == expected
        assert [row['request_id'] for row in manager.dispatcher.queue.pending()] == [rid(1)]
    else:
        assert (status, result.get('code')) == (400, 'invalid_runtime_schema')
        assert not manager.dispatcher.inbox.requests()
        assert not manager.dispatcher.queue.pending()
    assert all(not box.requests() for box in workers.values())


def test_individual_candidates_are_fifo_and_identity_bound(cluster):
    manager, api, _ = cluster
    for n in (3, 1, 2):
        pkg = _source_candidate(n)
        body = dict(type='request', body={'package_id': pkg['package_id']})
        assert _submit_to_manager(api, n, pkg) == (200, {'created': True})
        posted = _submit_to_manager(api, n, body, publish=True)
        assert posted[0] == 200
        assert _submit_to_manager(api, n, pkg) == (200, {'created': False})
        assert _submit_to_manager(api, n, body, publish=True) == posted
    queue = manager.dispatcher.queue
    assert [row['request_id'] for row in queue.pending()] == [rid(3), rid(1), rid(2)]
    changed = dict(_source_candidate(1), package_id='modified')
    for n in (1, 4):
        status, error = _submit_to_manager(api, n, changed)
        assert status == 409 and error['code'] == 'idempotency_conflict'
    status, error = _submit_to_manager(api, 1, dict(type='request', body={'changed': True}), publish=True)
    assert status == 409 and error['code'] == 'idempotency_conflict'
    assert len(queue.pending()) == 3
    assert not manager.dispatcher.metadata(rid(4))


def test_compiled_comparison_requires_one_sealed_pair(tmp_path):
    box = Mailbox(tmp_path)
    pkg = _source_candidate(1)
    pkg['subjects'] = {'stock': dict(kind='stock', identity={'id': 'sha256:' + 'b' * 64}),
                       'engine': dict(kind='container_image', identity={'head_tree': 'a' * 40})}
    pair = dict(base='stock', candidate='candidate')
    pkg['lab_task'] = dict(extensions={'factory.lab-package-v2': {}},
                           arms={'stock': dict(subject='stock', role='baseline'),
                                 'candidate': dict(subject='engine', role='candidate')},
                           tests=[dict(arms=['stock', 'candidate'], compare=pair)])
    pkg['lab_task']['extensions']['factory.wave-comparison'] = dict(
        baseline=dict(id='stock', executable_sha256='b' * 64))
    pkg['release'] = dict(document=dict(engine=dict(executable=dict(sha256='c' * 64)),
                                        launch=dict(arms={'stock': {}, 'candidate': {}})))
    assert box.open_request(rid(1), pkg)
    for mutate in (lambda p: p['lab_task']['tests'][0].pop('compare'),
                   lambda p: p['lab_task']['tests'][0]['compare'].update(base='candidate'),
                   lambda p: p['lab_task']['tests'][0]['arms'].reverse(),
                   lambda p: p['lab_task']['arms'].pop('stock'),
                   lambda p: p['release']['document']['launch']['arms'].pop('stock'),
                   lambda p: p['subjects']['stock']['identity'].clear(),
                   lambda p: p['lab_task']['extensions'].pop('factory.wave-comparison'),
                   lambda p: p['lab_task']['extensions']['factory.wave-comparison']['baseline'].clear(),
                   lambda p: p['release']['document']['engine']['executable'].update(sha256='b' * 64),
                   lambda p: p['release']['document']['engine'].clear()):
        bad = copy.deepcopy(pkg)
        mutate(bad)
        with pytest.raises(ValueError, match='invalid_arm_count'):
            Mailbox(tmp_path / 'bad').open_request(rid(2), bad)


def test_submission_checks_what_the_agent_will_build_and_launch(cluster):
    manager, api, _ = cluster
    pkg = _source_candidate(1)
    pkg['subjects']['patch']['payload']['head_tree'] = 'f' * 40
    assert _submit_to_manager(api, 1, pkg)[0] == 400
    pkg = _source_candidate(1)
    pkg['lab_task']['arms']['candidate']['args'] = ['--port', '8080']
    status, error = _submit_to_manager(api, 1, pkg)
    assert (status, error['code']) == (400, 'invalid_runtime_schema')
    pkg = _source_candidate(1)
    del pkg['lab_task']['arms']
    assert _submit_to_manager(api, 1, pkg)[0] == 400
    pkg = _source_candidate(1)
    del pkg['origin']['combo_id']
    assert _submit_to_manager(api, 1, pkg)[0] == 400
    assert not manager.dispatcher.inbox.requests()


def test_key_and_message_replay_survive_mailbox_restart(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    pkg = _source_candidate(1)
    body = {'package_id': pkg['package_id']}

    def publish(_):
        box = Mailbox(tmp_path)
        box.open_request(rid(1), pkg)
        return box.post(rid(1), 'factory', 'request', body)

    with ThreadPoolExecutor(max_workers=4) as pool:
        messages = list(pool.map(publish, range(8)))
    assert all(message == messages[0] for message in messages)
    box = Mailbox(tmp_path)
    assert len(box.delivery_queue()) == 1
    assert len(box.thread(rid(1))['messages']) == 1
    with pytest.raises(ValueError, match='idempotency_conflict'):
        box.open_request(rid(2), pkg)
    with pytest.raises(ValueError, match='idempotency_conflict'):
        box.post(rid(1), 'factory', 'request', dict(body, changed=True))


def test_interrupted_reservation_rejects_keyless_writer_after_restart(tmp_path, monkeypatch):
    from jiuwenswarm.factory import lab_mailbox
    from jiuwenswarm.factory.lab_submission import SubmissionError

    original = _source_candidate(1)
    legacy = _source_candidate(2)
    legacy['origin'] = {'task_id': 'task-2'}
    del legacy['runtime'], legacy['idempotency_key']

    def interrupt_install(directory, name, data):
        assert name == 'package.json'
        raise OSError('interrupted install')

    with monkeypatch.context() as patch:
        patch.setattr(lab_mailbox, '_install', interrupt_install)
        with pytest.raises(OSError, match='interrupted install'):
            Mailbox(tmp_path).open_request(rid(1), original)

    restarted = Mailbox(tmp_path)
    with pytest.raises(SubmissionError) as exc:
        restarted.open_request(rid(1), legacy)
    assert (exc.value.status, exc.value.code) == (409, 'idempotency_conflict')
    assert not restarted.requests()
    assert restarted.open_request(rid(1), original)
    assert not restarted.open_request(rid(1), original)
    assert restarted.package(rid(1)) == original
    assert restarted.open_request(rid(2), legacy)


@pytest.mark.parametrize('candidate_first', [True, False])
def test_keyless_and_candidate_writers_cannot_race_package_install(tmp_path, monkeypatch, candidate_first):
    from concurrent.futures import ThreadPoolExecutor
    from jiuwenswarm.factory import lab_mailbox
    from jiuwenswarm.factory.lab_submission import SubmissionError

    reserved, resume = threading.Event(), threading.Event()
    install = lab_mailbox._install
    original, contender = _source_candidate(1), device_package(2, PC)
    if not candidate_first:
        original, contender = contender, original

    def pause_install(directory, name, data):
        if name == 'package.json' and json.loads(data) == original:
            reserved.set()
            assert resume.wait(5)
        return install(directory, name, data)

    monkeypatch.setattr(lab_mailbox, '_install', pause_install)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(Mailbox(tmp_path).open_request, rid(1), original)
        try:
            assert reserved.wait(5)
            with pytest.raises(SubmissionError, match='idempotency_conflict'):
                Mailbox(tmp_path).open_request(rid(1), contender)
        finally:
            resume.set()
        assert first.result()
    assert Mailbox(tmp_path).package(rid(1)) == original


def test_device_queue_saturation_is_retryable(cluster):
    manager, api, _ = cluster
    manager.dispatcher.queue.capacity = 1
    for n in (1, 2):
        assert _submit_to_manager(api, n, _source_candidate(n))[0] == 200
    assert _submit_to_manager(api, 1, {'type': 'request'}, publish=True)[0] == 200
    status, err = _submit_to_manager(api, 2, {'type': 'request'}, publish=True)
    assert (status, err['code']) == (503, 'target_busy')
    assert not api.latest(rid(2), 'request')
    api.post(rid(1), 'factory', 'cancel', {})
    assert _submit_to_manager(api, 2, {'type': 'request'}, publish=True)[0] == 200
