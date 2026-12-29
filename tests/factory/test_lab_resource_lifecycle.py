"""Lab resource ownership with real Linux locks, processes and state files."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import signal
import ssl
import subprocess
import sys
import threading
import time
from unittest.mock import Mock

import pytest

from deploy.lab_agent import lab_loop_manager as loop
from jiuwenswarm.factory import gui_wave_isolation as isolation, gui_wave_lab as lab
from jiuwenswarm.factory.store import Store

GPU0, GPU1 = (f'GPU-00000000-0000-0000-0000-{i:012d}' for i in (0, 1))
LEASE = 'FACTORY_LAB_BLUEZONE_LEASE_FD'
linux = pytest.mark.skipif(sys.platform != 'linux', reason='Native Lab uses Linux flock and waitid')


@pytest.fixture
def locks(tmp_path, monkeypatch):
    root = tmp_path / 'locks'
    root.mkdir(mode=0o700)
    for gpu in (GPU0, GPU1):
        (root / f'{gpu}.lock').touch(mode=0o600)
    monkeypatch.setenv('FACTORY_GPU_LOCK_DIR', str(root))
    monkeypatch.delenv(LEASE, raising=False)
    return root


@linux
@pytest.mark.parametrize('spec', ['both', 'legacy-second', 'partial'])
def test_inherited_gpu_descriptors_follow_the_device_and_close_on_exit(locks, spec):
    devices = [GPU0, GPU1] if spec == 'both' else [GPU1]
    with isolation.gpu_locks(devices) as fds:
        value = str(fds[0]) if spec == 'legacy-second' else ','.join(
            f'{gpu}={fd}' for gpu, fd in reversed(list(zip(devices, fds))))
        script = f"""
import os
from jiuwenswarm.factory.gui_wave_isolation import gpu_locks, share_gpu_locks
gpus = {[GPU0, GPU1]!r}
with share_gpu_locks(reversed(gpus)) as fds:
    assert fds[-1] == {fds[-1]}
    assert {LEASE!r} not in os.environ and not any(map(os.get_inheritable, fds))
    with gpu_locks(gpus) as nested:
        assert nested == fds
for fd in fds:
    try: os.fstat(fd)
    except OSError: continue
    raise AssertionError('leaked fd')
"""
        subprocess.run([sys.executable, '-c', script], check=True, pass_fds=fds,
                       env=dict(os.environ, **{LEASE: value}), timeout=10)
        with pytest.raises(isolation.GpuLeaseBusy), isolation.gpu_locks([GPU1]):
            pytest.fail('worker released the Agent lock')
    with isolation.gpu_locks([GPU0, GPU1]):
        pass


@linux
def test_busy_second_card_preserves_inherited_first_card_across_retry(locks, monkeypatch):
    with ExitStack() as parent:
        fd, = parent.enter_context(isolation.gpu_locks([GPU0]))
        busy = ExitStack()
        parent.enter_context(busy)
        busy.enter_context(isolation.gpu_locks([GPU1]))
        inherited = os.dup(fd)
        os.set_inheritable(inherited, True)
        monkeypatch.setenv(LEASE, str(inherited))
        retries = []

        def retry(wait, exc):
            assert not retries and exc.gpu == GPU1
            retries.append(exc.gpu)
            busy.close()

        monkeypatch.setattr(lab.GpuLeaseWait, 'retry', retry)
        with lab._lab_gpu_locks([GPU0, GPU1], None):
            assert retries == [GPU1] and LEASE not in os.environ
            assert not os.get_inheritable(inherited)
        with pytest.raises(OSError):
            os.fstat(inherited)


@linux
@pytest.mark.parametrize('value', ['{a}={fd},{a}={fd}', '{a}={fd},{b}={fd}', '{b}={fd}', '{a}=2', '{a}=bad'])
def test_invalid_gpu_descriptor_map_is_rejected(locks, monkeypatch, value):
    with (locks / f'{GPU0}.lock').open() as stream:
        os.set_inheritable(stream.fileno(), True)
        monkeypatch.setenv(LEASE, value.format(a=GPU0, b=GPU1, fd=stream.fileno()))
        with pytest.raises(ValueError, match='Inherited GPU lease'), isolation.gpu_locks([GPU0, GPU1]):
            pytest.fail('descriptor mismatch')


@pytest.fixture
def manager(tmp_path):
    config = tmp_path / 'manager.json'
    config.write_text(json.dumps(dict(
        factory_home=str(tmp_path / 'factory'), factory_token_file='unused', rsi_token_file='unused',
        targets=[dict(target_id='worker', team_id='team', profile='spark-gb10', enabled=True,
                      mailbox_url='http://worker.invalid')],
    )))
    instance = loop.NSparkLabManager(config)
    instance.runs['r'] = dict(run_id='r', task_id='task', request_id='req', target_id='worker', state='queued',
                              _notification_authorized=True, _instructions={'private': True})
    try:
        yield instance
    finally:
        instance.close()


def test_concurrent_state_replacement_and_readback(manager, monkeypatch):
    manager._save_state()
    paths = []
    replace = os.replace

    def record(src, dest):
        if Path(dest) == manager.state_file:
            paths.append(Path(src))
        return replace(src, dest)

    monkeypatch.setattr(os, 'replace', record)
    barrier = threading.Barrier(6, timeout=10)

    def exercise(i):
        barrier.wait()
        for n in range(8):
            if i < 2:
                manager._save_state()
            elif i < 4:
                manager._update_run('r', **{f'field{i}': n})
            else:
                assert json.loads(manager.state_file.read_bytes())['runs']['r']['run_id'] == 'r'
                assert '_instructions' not in manager.list_runs()[0]

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(exercise, range(6)))
    assert len(paths) == len(set(paths)) == 32
    assert all(p.parent == manager.state_file.parent and p.match('.state-*.tmp') for p in paths)
    persisted = json.loads(manager.state_file.read_bytes())['runs']
    assert persisted == manager.runs and persisted['r']['field2'] == persisted['r']['field3'] == 7


@pytest.mark.parametrize('step', ['fsync', 'replace'])
def test_failed_save_preserves_previous_snapshot(manager, monkeypatch, step):
    manager._save_state()
    previous = manager.state_file.read_bytes()
    manager.runs['r']['state'] = 'running'
    monkeypatch.setattr(os, step, Mock(side_effect=OSError('disk unavailable')))
    with pytest.raises(OSError, match='disk unavailable'):
        manager._save_state()
    assert manager.state_file.read_bytes() == previous
    assert not list(manager.state_file.parent.glob('*.tmp'))


@pytest.mark.parametrize('view', ['list_runs', 'list_experiments'])
def test_slow_notification_lookup_does_not_block_state_writes(manager, monkeypatch, view):
    started, release = threading.Event(), threading.Event()

    def status(*args):
        started.set()
        assert release.wait(8)
        return {'status': 'pending'}

    monkeypatch.setattr(manager.discord_outbox, 'status', status)
    with ThreadPoolExecutor(max_workers=2) as pool:
        read = pool.submit(getattr(manager, view))
        assert started.wait(5)
        try:
            pool.submit(manager._update_run, 'r', state='running').result(timeout=2)
        finally:
            release.set()
        result = read.result(timeout=5)
    row, = result if view == 'list_runs' else result['active_experiments']
    assert row['state'] == 'queued' and row['discord_notification']['status'] == 'pending'
    assert not any(k.startswith('_') for k in row)


def test_corrupt_report_warns_and_keeps_index_available(manager, capsys):
    with Store(manager.factory_home) as store:
        store.create_task(dict(task_id='task', objective='Measure', contract_id='contract'))
        store.put_artifact('task', 'req:report.json', b'{bad', 'application/json', None)
    assert manager.index.index_request('task', 'req') == 0
    warning = json.loads(capsys.readouterr().err)
    assert warning['request_id'] == 'req' and warning['task_id'] == 'task'
    assert warning['operation'] == 'index_report' and 'JSONDecodeError' in warning['error']


@pytest.mark.parametrize('attachment', ['spark-telemetry.json', 'measurement-record.json'])
def test_corrupt_attachment_preserves_valid_measurement(manager, capsys, attachment):
    report = dict(body=dict(schema='factory.lab-report/1', results=[
        dict(metric='decode_tokens_per_second', value=25.0, test_id='measure', arm='candidate')]))
    aid = f'req:file:{attachment}'
    with Store(manager.factory_home) as store:
        store.create_task(dict(task_id='task', objective='Measure', contract_id='contract'))
        store.put_artifact('task', 'req:report.json', json.dumps(report).encode(), 'application/json', None)
        store.put_artifact('task', aid, b'{bad', 'application/json', None)
    assert manager.index.index_request('task', 'req') == 1
    warning = json.loads(capsys.readouterr().err)
    assert warning['operation'] == 'index_attachment' and warning['artifact_id'] == aid


def test_profile_and_gateway_errors_are_actionable_and_redacted(manager, capsys, monkeypatch):
    manager.req_custody['req'] = dict(request_id='req', target_id='worker', profile_pending=True)
    error = ('connection lost Bearer secretvalue1234567890\nhttps://u:hidden@worker.invalid '
             '"access_token": "short value" Authorization: Basic wrapped-credential\n'
             'Proxy-Authorization: Digest other-credential ' + 'x' * 500)
    monkeypatch.setattr(manager, '_mailbox', Mock(side_effect=OSError(error)))
    manager._collect_profiles()
    manager.reconcile_gateway_state()
    record = json.loads(manager.state_file.read_bytes())['req_custody']['req']
    assert record['profile_pending'] and record['profile_error'].startswith('OSError: connection lost')
    assert len(record['profile_error']) <= 260
    logs = capsys.readouterr().err
    assert 'credential' not in logs + record['profile_error']
    assert all(secret not in logs + record['profile_error'] for secret in ('secretvalue', 'hidden', 'short', 'value'))
    warnings = [json.loads(line) for line in logs.splitlines()]
    assert {w['operation'] for w in warnings} == {'collect_profile', 'reconcile_requests'}
    assert all(w['target_id'] == 'worker' for w in warnings)


@pytest.mark.parametrize('status,header,pending', [
    (503, 'Authorization: Basic', True),
    (403, 'Proxy-Authorization: Basic', False),
    (503, 'Authorization: Bearer', True),
])
def test_remote_profile_error_keeps_only_safe_context(manager, monkeypatch, capsys, status, header, pending):
    marker = 'synthetic-profile-marker'
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response_only(status)
            self.end_headers()
            self.wfile.write(json.dumps({'error': f'upstream detail {header} {marker}'}).encode())

    manager.req_custody['req'] = dict(request_id='req', target_id='worker', profile_pending=True)
    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        client = loop.RemoteMailbox(f'http://127.0.0.1:{server.server_port}', token='test-only', retries=1, timeout_s=3)
        monkeypatch.setattr(manager, '_mailbox', lambda target, role: client)
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            manager._collect_profiles()
            manager._collect_profiles()
        finally:
            server.shutdown()
            thread.join(timeout=3)

    state = manager.state_file.read_text(encoding='utf-8')
    stderr = capsys.readouterr().err
    assert marker not in state and marker not in stderr
    assert 'upstream detail' not in state + stderr
    record = json.loads(state)['req_custody']['req']
    warning = json.loads(stderr)  # Identical retries must not produce duplicate warnings.
    assert warning['operation'] == 'collect_profile'
    assert warning['request_id'] == 'req' and warning['target_id'] == 'worker'
    assert record['profile_error'] == warning['error'] == f'RemoteError: HTTP {status}'
    assert record['profile_pending'] is pending
    assert requests == ['/v1/requests/req/messages'] * (2 if pending else 1)


@pytest.mark.parametrize('refused_first', [False, True])
def test_profile_tls_failure_ends_retries_even_with_identical_warning(manager, monkeypatch, capsys, refused_first):
    manager.req_custody['req'] = dict(request_id='req', target_id='worker', profile_pending=True)
    client = loop.RemoteMailbox('https://worker.invalid', token='test-only', retries=1)
    connection = Mock()
    errors = [ConnectionRefusedError()] if refused_first else []
    connection.request.side_effect = [*errors, ssl.SSLCertVerificationError('invalid certificate')]
    monkeypatch.setattr(client, '_connection', lambda: connection)
    monkeypatch.setattr(manager, '_mailbox', lambda target, role: client)
    for pending in ([True, False, False] if refused_first else [False, False]):
        manager._collect_profiles()
        record = json.loads(manager.state_file.read_bytes())['req_custody']['req']
        assert record['profile_pending'] is pending
    assert connection.request.call_count == 1 + int(refused_first)
    assert json.loads(capsys.readouterr().err)['error'] == record['profile_error']


def test_publication_recovery_discards_remote_body_before_wrapping(manager, monkeypatch, tmp_path, capsys):
    from jiuwenswarm.factory import lab_http, lab_mailbox

    marker = 'TEST_ONLY_SENTINEL'
    manager.runs.clear()
    mailbox = lab_mailbox.Mailbox(tmp_path / 'served')
    token = 'factory-token-0123'
    with lab_http.MailboxServer(('127.0.0.1', 0), mailbox, dict(factory=token, lab='lab-token-4567')) as server:
        client = loop.RemoteMailbox(f'http://127.0.0.1:{server.server_port}', token=token, retries=1, timeout_s=3)
        token_file = tmp_path / 'factory.token'
        token_file.write_text(token)
        manager.targets_cfg['worker'].update(mailbox_url=client.url, factory_token_file=str(token_file))
        monkeypatch.setattr(manager, '_mailbox', lambda target, role: client)
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            run_id = manager.submit_experiment(dict(wait=False, idem_key='recover'))['run_id']
            bind = manager._bind_request_custody

            def checkpoint(*args, **kwargs):
                if kwargs.get('published'):
                    raise OSError('checkpoint lost')
                return bind(*args, **kwargs)

            monkeypatch.setattr(manager, '_bind_request_custody', checkpoint)
            with pytest.raises(OSError, match='checkpoint lost'):
                manager._publish_experiment(manager.runs[run_id])
            monkeypatch.setattr(manager, '_bind_request_custody', bind)
            paths = []

            def unavailable(handler):
                paths.append(handler.path)
                handler._error(503, f'untrusted upstream Set-Cookie: session={marker}')

            monkeypatch.setattr(server.RequestHandlerClass, 'do_GET', unavailable)
            monkeypatch.setattr(manager._stop, 'wait', lambda seconds: manager._stop.set())
            manager._work_experiments(publish=True)
        finally:
            server.shutdown()
            thread.join(timeout=3)
    path, = paths
    assert path.endswith('/package')
    request_id = path.split('/')[-2]
    saved = json.loads(manager.state_file.read_bytes())['runs'][run_id]
    warning = json.loads(capsys.readouterr().err)
    assert warning['run_id'] == run_id and warning['operation'] == 'publish_experiment'
    for output in (warning['error'], saved['summary'], manager.run(run_id)['summary']):
        assert marker not in output and 'untrusted upstream' not in output
        assert request_id in output and 'HTTP 503' in output


def test_startup_failure_is_visible_without_stopping_other_workers(manager, monkeypatch, capsys):
    monkeypatch.setattr(manager.discord_outbox, 'start', Mock())
    monkeypatch.setattr(manager, 'reconcile_gateway_state', Mock(side_effect=RuntimeError('gateway offline')))
    start = Mock()
    monkeypatch.setattr(threading.Thread, 'start', start)
    manager.start()
    assert start.called
    warning = json.loads(capsys.readouterr().err)
    assert warning['operation'] == 'reconcile_gateway_state' and 'gateway offline' in warning['error']


@pytest.mark.parametrize('kind,field,state', [(OSError, 'error', 'queued'), (ValueError, 'summary', 'failed')])
def test_publish_failure_keeps_retry_policy_and_safe_details(manager, monkeypatch, capsys, kind, field, state):
    manager.runs['r']['created_at'] = '2026-12-24T00:00:00Z'

    def fail(record):
        manager._stop.set()
        raise kind('bad connection password=private')

    monkeypatch.setattr(manager, '_publish_experiment', fail)
    manager._work_experiments(publish=True)
    warning = json.loads(capsys.readouterr().err)
    record = json.loads(manager.state_file.read_bytes())['runs']['r']
    assert warning['operation'] == 'publish_experiment' and warning['run_id'] == 'r'
    assert record['state'] == state and record[field] == warning['error']
    assert 'bad connection' in record[field] and 'private' not in record[field]


def test_forwarded_report_retains_safe_reason_and_suppresses_identical_retries(manager, monkeypatch, capsys):
    manager.req_custody['req'] = dict(request_id='req', task_id='task', target_id='worker', published=True,
                                      _forwarded_notification_authorized=True)
    with Store(manager.factory_home) as store:
        store.create_task(dict(task_id='task', objective='Measure', contract_id='contract'))
    monkeypatch.setattr(manager.discord_outbox, 'register', Mock(side_effect=RuntimeError('bad token=private')))
    manager._collect_forwarded_reports()
    manager._collect_forwarded_reports()
    warning = json.loads(capsys.readouterr().err)
    error = json.loads(manager.state_file.read_bytes())['req_custody']['req']['forwarded_collection_error']
    assert warning['operation'] == 'collect_forwarded_report' and warning['error'] == error
    assert 'RuntimeError: bad' in error and 'private' not in error


@linux
def test_isolated_startup_failure_reaps_stubborn_gpu_child(tmp_path):
    # The leader exits before readiness. Its child ignores TERM and inherits stderr.
    engine = tmp_path / 'llama-server'
    engine.write_text(f'#!{sys.executable}\n' + """
import os, signal, time
from pathlib import Path
child = os.fork()
marker = Path(__file__).with_name('child.pid')
if child == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    marker.write_text(str(os.getpid()))
    time.sleep(12)
    os._exit(0)
while not marker.exists():
    time.sleep(.01)
os._exit(19)
""")
    engine.chmod(0o755)
    result = subprocess.run([sys.executable, '-m', 'jiuwenswarm.factory.gui_wave_lab', 'measure',
                             engine, tmp_path / 'model', tmp_path, GPU0, '1'],
                            text=True, capture_output=True, timeout=10)
    assert result.returncode and 'exit=19' in result.stderr
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / 'child.pid').read_text()), 0)


@linux
@pytest.mark.parametrize('failure', [False, True])
def test_server_group_is_owned_on_return_and_error(tmp_path, monkeypatch, failure):
    from jiuwenswarm.factory import lab_process
    seen = []
    monkeypatch.setattr(lab, 'isolated_server', lambda *args: (
        [sys.executable, '-c', 'import time; time.sleep(30)'], dict(os.environ), 'unused'))

    def ready(proc, endpoint):
        assert os.getpgid(proc.pid) == proc.pid
        seen.append(proc)

    def measure(*args):
        if failure:
            raise ValueError('measurement failed')
        return {'ok': True}

    monkeypatch.setattr(lab, '_ready', ready)
    monkeypatch.setattr(lab, '_completion', measure)
    if failure:
        with pytest.raises(ValueError, match='measurement failed'):
            lab._measure(tmp_path / 'engine', {}, GPU0, 1)
    else:
        assert lab._measure(tmp_path / 'engine', {}, GPU0, 1) == {w['id']: [{'ok': True}] for w in lab._workloads(1)}
    assert len(seen) == (1 if failure else 2)
    monkeypatch.setattr(os, 'killpg', Mock(side_effect=AssertionError('signal after reap')))
    for process in seen:
        assert process.returncode is not None
        assert lab_process.stop_group(process) == process.returncode


@linux
def test_stubborn_leader_is_killed_after_grace_period(tmp_path):
    from jiuwenswarm.factory import lab_process
    ready = tmp_path / 'ready'
    command = [sys.executable, '-c', 'import pathlib, signal, sys, time; '
               'signal.signal(signal.SIGTERM, signal.SIG_IGN); pathlib.Path(sys.argv[1]).touch(); time.sleep(15)',
               str(ready)]
    with lab_process.process_group(command) as process:
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert ready.exists()
        assert lab_process.stop_group(process, grace=.05) == -signal.SIGKILL


@linux
def test_externally_reaped_process_cannot_be_signalled(monkeypatch):
    from jiuwenswarm.factory import lab_process
    process = lab_process.start_group([sys.executable, '-c', 'pass'])
    os.waitpid(process.pid, 0)
    monkeypatch.setattr(os, 'killpg', Mock(side_effect=AssertionError('signal after external reap')))
    with pytest.raises(ChildProcessError):
        lab_process.stop_group(process)
    process.wait(timeout=1)


@linux
def test_timed_out_build_kills_its_children_and_releases_tree_lock(tmp_path, monkeypatch):
    from jiuwenswarm.factory import cdr_fast_build as cdr
    cmake = tmp_path / 'cmake'
    marker = tmp_path / 'started'
    cmake.write_text(f'#!{sys.executable}\n' + """
import os, signal, sys, time
from pathlib import Path
if '--build' in sys.argv:
    child = os.fork()
    if child == 0:
        Path(__file__).with_name('started').write_text(str(os.getpid()))
        time.sleep(20)
        os._exit(0)
    def reap(signum, frame):
        os.waitpid(child, 0)
        sys.exit(1)
    signal.signal(signal.SIGTERM, reap)
    time.sleep(20)
""")
    cmake.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    with pytest.raises(subprocess.TimeoutExpired):
        cdr.lookup_or_build_binary(tmp_path, 'tree', cache_root=tmp_path, build_timeout=1)
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)
    assert not list(tmp_path.rglob('.staging-*'))
    assert not list(tmp_path.rglob('.ready'))
    with (tmp_path / 'by-tree' / '.lock-tree').open() as lock:
        isolation.fcntl.flock(lock, isolation.fcntl.LOCK_EX | isolation.fcntl.LOCK_NB)


def test_release_ignores_preexisting_processes_and_waits_for_vram(monkeypatch, capsys):
    probe = Mock(side_effect=[({1, 9}, 500), ({1}, 500), ({1}, 110)])
    monkeypatch.setattr(isolation, 'gpu_snapshot', probe)
    isolation.check_gpu_release(GPU0, ({1}, 100))
    assert probe.call_count == 3 and not capsys.readouterr().err


@pytest.mark.parametrize('pids,used', [({1, 9}, 100), ({1}, 700)])
def test_release_reports_persistent_pid_or_memory(pids, used, monkeypatch, capsys):
    monkeypatch.setattr(isolation, 'gpu_snapshot', lambda gpu: (pids, used))
    isolation.check_gpu_release(GPU1, ({1}, 100), timeout=0)
    warning = json.loads(capsys.readouterr().err)
    assert warning['operation'] == 'gpu_release' and warning['gpu'] == GPU1
    assert warning['new_pids'] == sorted(pids - {1}) and warning['used_mib'] == used


def test_resident_cleanup_error_does_not_mask_the_measurement_failure(monkeypatch, capsys):
    from jiuwenswarm.factory import bluezone_resident as resident
    card = resident._Card()
    card.process = Mock()
    card.key = 'session'
    monkeypatch.setattr(resident, 'group_key', lambda candidate: card.key)
    monkeypatch.setattr(resident, '_read', Mock(side_effect=ValueError('invalid receipt')))
    monkeypatch.setattr(resident, '_close', Mock(side_effect=OSError('close failed token=private')))
    with pytest.raises(ValueError, match='invalid receipt'):
        card.measure({'binary': 'unused'}, {}, GPU0, '0', 1)
    warning = json.loads(capsys.readouterr().err)
    assert warning['operation'] == 'close_resident' and warning['gpu'] == GPU0
    assert 'close failed' in warning['error'] and 'private' not in warning['error']
    assert card.process is None


def test_missing_memory_probe_keeps_process_evidence(monkeypatch, capsys):
    monkeypatch.setattr(isolation, '_query', Mock(side_effect=['12\n48', OSError('counter offline')]))
    isolation.check_gpu_release(GPU0, ({12}, 100), timeout=0)
    failed, release = map(json.loads, capsys.readouterr().err.splitlines())
    assert failed['operation'] == 'gpu_memory' and 'counter offline' in failed['error']
    assert release['new_pids'] == [48] and release['used_mib'] is None


def test_unified_memory_still_checks_processes(monkeypatch, capsys):
    query = Mock(side_effect=['12', '[N/A]', '12\n48', '[N/A]'])
    monkeypatch.setattr(isolation, '_query', query)
    isolation.check_gpu_release(GPU1, isolation.gpu_snapshot(GPU1), timeout=0)
    warning = json.loads(capsys.readouterr().err)
    assert warning['new_pids'] == [48] and warning['used_mib'] is None


@linux
def test_release_check_runs_before_unlock_even_on_failed_measurement(locks, monkeypatch, tmp_path):
    baseline = ({37}, 100)
    monkeypatch.setattr(lab, 'gpu_snapshot', lambda gpu: baseline)
    monkeypatch.setattr(lab.subprocess, 'check_output', lambda *args, **kwargs: '150')
    monkeypatch.setattr(lab, 'lab_python', Mock(side_effect=RuntimeError('launch failed')))
    checks = []

    def check(gpu, snapshot):
        checks.append((gpu, snapshot))
        with pytest.raises(isolation.GpuLeaseBusy), isolation.gpu_locks([gpu]):
            pytest.fail('lease dropped before GPU check')

    monkeypatch.setattr(lab, 'check_gpu_release', check)
    with lab._lab_gpu_locks([GPU0], None):
        with pytest.raises(RuntimeError, match='launch failed'):
            lab._measure_on_gpu(tmp_path / 'engine', dict(model=tmp_path / 'model', cuda=tmp_path), GPU0, '0', 1, 1000)
    assert checks == [(GPU0, baseline)]
