"""Operator-confirmed continuation of a settled Fresh Bluezone Factory pause."""
from contextlib import ExitStack, nullcontext, suppress
from dataclasses import dataclass
import hashlib
import json
import os
import re
from socket import socket
import stat
import subprocess
from typing import BinaryIO

from . import fresh_bluezone as fresh, fresh_bluezone_evidence as evidence, run_pause
from .contract import atomic_json
from .file_lock import exclusive_file_lock
from .gui_wave_attempts import CampaignHistory, wave_spec
from .store import Store, encoded


def require(condition):
    if not condition:
        raise ValueError('Fresh Factory checkpoint is unavailable or has changed')


def digest(data):
    return hashlib.sha256(data if isinstance(data, bytes) else encoded(data).encode()).hexdigest()


def file(path):
    require(path.resolve(strict=True) == path and path.is_file())
    return path


def read(path):
    data = json.loads(file(path).read_bytes())
    require(isinstance(data, dict))
    return data


def _paths(root, cid):
    require(isinstance(cid, str) and re.fullmatch(r'crun-[a-f0-9]{12}', cid))
    folder = root / '.campaigns'
    require(not folder.is_symlink())
    return folder / f'{cid}.json', folder / f'{cid}.start.json', folder / f'{cid}.cockpit-recovery.json'


def _start(campaign):
    fields = {key: campaign[key] for key in fresh.PUBLIC_FIELDS if key in campaign}
    return dict(schema='factory.fresh-start/1', campaign_id=campaign['campaign_id'],
                request_sha256=digest(fresh.request(fields, retained=True)),
                inputs_sha256=digest(campaign[fresh.MODE]), model_sha256=digest(campaign.get('model_snapshot')))


def reserve_start(root, campaign):
    """Keep the original Start even if Cockpit restarts while the worker is paused."""
    path, start, _ = _paths(root, campaign['campaign_id'])
    start.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    record = _start(campaign)
    with exclusive_file_lock(start.parent / 'fresh-start.lock'):
        require(not path.exists() and not start.exists() and not start.is_symlink())
        for prior in start.parent.glob('crun-*.start.json'):
            other = read(prior)
            if other.get('request_sha256') == record['request_sha256']:
                ledger, expected, _ = _paths(root, other['campaign_id'])
                if expected != prior or not ledger.exists() or read(ledger)['status'] not in (
                        'failed', 'completed', 'stopped_gracefully'):
                    raise ValueError('This Fresh Bluezone request has already started. Use the original campaign.')
        history = CampaignHistory(root, campaign['campaign_id'])
        try:
            atomic_json(start, record)
            history.save(campaign)
        except (OSError, ValueError):
            # Neither a queue entry nor a worker exists while this lock is held.
            start.unlink(missing_ok=True)
            raise
        return history


def abandon_unlaunched(root, campaign, history):
    """Release only our own failed reservation, never an existing attempt or a pause."""
    from .gui_wave_executor import wave_id

    cid = campaign['campaign_id']
    path, start, _ = _paths(root, cid)
    wave = root / wave_id(cid, 1)
    with exclusive_file_lock(start.parent / 'fresh-start.lock'):
        if wave.exists() or wave.is_symlink() or not start.exists() or history.last != history._version():
            return
        prior = read(path)
        if (prior['campaign_id'] == cid and not prior.get('wave_attempts')
                and read(start) == _start(campaign) == _start(prior)):
            start.unlink()


def _home(directory, index):
    require(type(index) is int and index > 0)
    home = directory / f'factory-{index}'
    file(home / 'factory.sqlite')
    return home


def _pins(directory, index):
    """Pin bytes, including the original Start, prepared Q4 profile and admitted batch inputs."""
    request = read(directory / 'wave-request.json')
    _, start, _ = _paths(directory.parent, request['campaign_id'])
    paths = [start, directory / 'wave-request.json', directory / 'op-profile-sm89.md',
             directory / 'requested-cells.json', directory / 'intent.json',
             directory / 'ontology/examples/specs/bluezone-sm89.target.yaml']
    for number in range(1, index + 1):
        paths.append(directory / f'batch-{number}.json')
    return digest([digest(file(path).read_bytes()) for path in paths])


def _native(store, task_id):
    require(isinstance(task_id, str) and re.fullmatch(r'[A-Za-z0-9_-]+', task_id))
    session = store.home / 'sessions' / f'{task_id}.state.json'
    return digest([digest(file(session).read_bytes()), store.dump(task_id)])


def pause_marker(directory, index, store, task_id):
    """Only a finished Controller session can publish a resumable marker."""
    require(store.home == _home(directory, index))
    native = _native(store, task_id)
    state = read(store.home / 'sessions' / f'{task_id}.state.json')
    pause = run_pause.current(store, task_id)
    require(pause and state.get('outcome') == 'paused' and state.get('tick') is None
            and not state.get('pending_attempts') and not state.get('scheduler_end_record')
            and state.get('finished', 0) >= pause['at']
            and str(state.get('stop_reason')).startswith(run_pause.describe(pause) + ' (PAUSE.md;'))
    row = store._db.execute('SELECT host_run FROM observations WHERE task_id=? AND obs_id=?',
                            (task_id, pause['obs_id'])).fetchone()
    require(row and json.loads(row[0]) == {'module': run_pause.__name__, 'by': pause['by']})
    return dict(schema='factory.fresh-pause/1', status='paused', terminal=False, batch_index=index,
                task_id=task_id, pause_id=pause['obs_id'], native_sha256=native, inputs_sha256=_pins(directory, index))


def _identity(request):
    return {key: request[key] for key in ('campaign_id', 'wave_id', 'iteration', 'attempt_id')}


def verify_marker(directory, marker, request, store=None, *, first_release=False):
    index, task_id = marker['batch_index'], marker['task_id']
    home = _home(directory, index)
    *_, batch = evidence.retained_batches(directory, request[fresh.MODE], paused_index=index)
    require(batch['task_id'] == task_id)
    with Store.open_readonly(home) if store is None else nullcontext(store) as native:
        expected = dict(pause_marker(directory, index, native, task_id), **_identity(request))
        require(encoded(marker) == encoded(expected))
        if first_release:
            require(len(run_pause.records(native, task_id)) == 1)


def _receipt_path(root, cid, follow_up):
    first = _paths(root, cid)[2]
    return first.with_suffix('.follow-up.json') if follow_up else first


def _archive(directory, follow_up):
    return directory / ('wave-result.follow-up.paused.json' if follow_up else 'wave-result.paused.json')


def worker_result(directory, follow_up):
    return directory / ('follow-up-worker-result.json' if follow_up else 'recovery-worker-result.json')


def _inspect(root, cid, store=None, *, follow_up=False):
    from .gui_wave_executor import wave_id

    path, start, first = _paths(root, cid)
    second = _receipt_path(root, cid, True)
    require(not second.exists() and not second.is_symlink())
    require(follow_up or (not first.exists() and not first.is_symlink()))
    ledger = file(path).read_bytes()
    campaign = json.loads(ledger)
    directory = root / wave_id(cid, 1)
    request = read(directory / 'wave-request.json')
    marker = read(directory / 'wave-result.json')
    require(isinstance(campaign, dict) and campaign['schema'] == 'factory.continuous-run/1'
            and campaign['campaign_id'] == cid
            and campaign['status'] == 'paused' and campaign['current_iteration'] == 1
            and ('recovery_receipt' in campaign) == follow_up and 'follow_up_receipt' not in campaign
            and not campaign.get('stop_after_current')
            and campaign['completed_iterations'] == 0 and campaign['iterations_k'] == 1
            and campaign['wave_id'] == directory.name and not campaign.get('release_gate')
            and not request.get('release_gate') and not request.get('parent')
            and request['campaign_id'] == cid and request['wave_id'] == directory.name
            and type(request['iteration']) is int and request['iteration'] == 1
            and read(start) == _start(campaign) == _start(request))
    iteration, = campaign['iterations']
    attempt, = campaign['wave_attempts']
    require(iteration['status'] == attempt['status'] == 'paused' and attempt['terminal'] is False
            and attempt['source'] == 'recorded' and attempt['stage'] == 'factory'
            and iteration['wave_id'] == directory.name and iteration['iteration'] == 1
            and _identity(request) == _identity(attempt) and campaign['factory_pause'] == marker
            and campaign['pause_sha256'] == digest((directory / 'wave-result.json').read_bytes()))
    spec = wave_spec(campaign, 1, campaign['initial_parent_winner'], campaign['initial_parent_winner'])
    expected = dict(spec, **_identity(attempt), parent=None)
    expected[fresh.MODE] = campaign[fresh.MODE]
    require(encoded(expected) == encoded(request))
    current_result = worker_result(directory, False) if follow_up else directory / 'worker-result.json'
    require(read(current_result) == marker)
    require(not any(p.exists() or p.is_symlink() for p in (
        directory / 'wave-handoff.json', directory / 'lab-report.json', directory / 'lab/inputs.json',
        _archive(directory, follow_up), worker_result(directory, follow_up))))
    verify_marker(directory, marker, request, store, first_release=not follow_up)
    preview = dict(_identity(request), task_id=marker['task_id'], pause_id=marker['pause_id'])
    pins = [digest(ledger), campaign['pause_sha256'], marker]
    if follow_up:
        from .fresh_followup import follow_up_proof
        home = _home(directory, marker['batch_index'])
        with Store.open_readonly(home) if store is None else nullcontext(store) as native:
            proof = follow_up_proof(directory, request, marker, native, campaign['recovery_receipt'])
        preview.update(proof)
        pins.append(proof)
    preview['checkpoint'] = digest(pins)
    return preview, campaign, request, directory, ledger


def preview(root, cid, *, follow_up=False):
    return _inspect(root, cid, follow_up=follow_up)[0]


def check_lease(fd, path):
    import fcntl

    require(stat.S_ISREG(os.fstat(fd).st_mode) and os.path.samestat(os.fstat(fd), file(path).stat()))
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


@dataclass
class WaitingWorker:
    process: subprocess.Popen
    log: BinaryIO
    gate: socket
    timeout: int


@dataclass
class Recovery:
    campaign: dict
    request: dict
    receipt: dict
    history: CampaignHistory
    wave_lock: BinaryIO
    request_lock: BinaryIO
    controller_lock: BinaryIO
    locks: ExitStack
    worker: WaitingWorker
    follow_up: bool


def recovery_inputs(directory, request):
    """Repeat retained admission in the launching host and the waiting worker."""
    require(request['wave_id'] == directory.name and request['iteration'] == 1
            and not request.get('release_gate') and not request.get('parent'))
    fresh.request({key: request[key] for key in fresh.PUBLIC_FIELDS if key in request}, retained=True)
    configured = fresh.preflight(directory.parent)
    require(configured.identity == request[fresh.MODE])
    return configured


def claim(root, confirmation, *, launch, follow_up=False):
    """Verify again under the wave, attempt, Controller, GPU and SQLite write leases."""
    from .gui_wave_executor import _gpu_ids, gpu_locks, wave_lock_path

    cid = confirmation['campaign_id']
    checked, campaign, request, directory, ledger = _inspect(root, cid, follow_up=follow_up)
    require(encoded(checked) == encoded(confirmation))
    history = CampaignHistory(root, cid)
    index = campaign['factory_pause']['batch_index']
    home = _home(directory, index)
    task = checked['task_id']
    receipt_path = _receipt_path(root, cid, follow_up)
    with ExitStack() as locks:
        paths = [wave_lock_path(directory), directory / 'wave-request.json', home / 'controller.lock']
        streams = []
        for path in paths:
            stream = locks.enter_context(file(path).open('rb'))
            check_lease(stream.fileno(), path)
            streams.append(stream)
        configured = recovery_inputs(directory, request)
        gpus = _gpu_ids()
        profile = measured_profile(directory, configured, gpus)
        worker = locks.enter_context(launch(directory, request, worker_result(directory, follow_up), streams))
        with gpu_locks(gpus), Store(home) as store, ExitStack() as rollback:
            with store._transaction():
                require(_inspect(root, cid, store, follow_up=follow_up)[0] == checked)
                archive = _archive(directory, follow_up)
                raw = file(directory / 'wave-result.json').read_bytes()
                require(digest(raw) == campaign['pause_sha256'])
                with archive.open('xb') as backup:
                    rollback.callback(archive.unlink, missing_ok=True)
                    backup.write(raw)
                    backup.flush()
                    os.fsync(backup.fileno())
                history.adopt(ledger)
                require(file(directory / 'wave-result.json').read_bytes() == raw)
                for path, stream in zip(paths, streams, strict=True):
                    check_lease(stream.fileno(), path)
                receipt_id = 'recovery-' + checked['checkpoint']
                release = run_pause.record_resume(store, task, f'Cockpit recovery {receipt_id}')
                require(release and release['pause'] == checked['pause_id'])
                receipt = dict(checked, schema='factory.cockpit-recovery/1', receipt_id=receipt_id,
                               pause_sha256=campaign['pause_sha256'],
                               release_id=release['obs_id'], released_at=release['at'], status='released',
                               batch_index=index, native_sha256=_native(store, task), profile_sha256=digest(profile))
                require(not receipt_path.exists() and not receipt_path.is_symlink())
                rollback.callback(receipt_path.unlink, missing_ok=True)
                atomic_json(receipt_path, receipt)
                campaign['follow_up_receipt' if follow_up else 'recovery_receipt'] = receipt
                campaign['status'] = 'running'
                campaign.pop('factory_pause')
                campaign.pop('pause_sha256')
                campaign['iterations'][0].update(status='running', note='')
                campaign['wave_attempts'][0]['status'] = 'running'
                history.save(campaign)
                rollback.callback(history.save, json.loads(ledger))
                require(worker.process.poll() is None)
            rollback.pop_all()
            # The committed native observation is authoritative even if notice cleanup fails.
            with suppress(OSError, UnicodeError):
                run_pause.clear_notice(store, task)
        return Recovery(campaign, request, receipt, history, *streams, locks.pop_all(), worker, follow_up)


def measured_profile(directory, configured, gpus):
    raw = file(directory / 'op-profile-sm89.md').read_bytes()
    header, _, body = raw.partition(b'\n')
    profile = json.loads(body)
    require(header == b'# Paired Bluezone decode profile' and profile['inputs'] == configured.identity
            and profile['schema'] == 'factory.bluezone-measured-profile/1'
            and set(profile['gpu_ids']) == set(gpus) and len(gpus) == 2
            and profile['seed']['parity'] is True and profile['seed']['id'] == configured.seed['id']
            and profile['stock']['role'] == 'baseline' and isinstance(profile['receipts'], dict))
    mirror = directory / 'seed-source'
    require(mirror.is_dir() and mirror.resolve(strict=True) == mirror)
    try:
        fresh._build_pin(mirror, configured.seed_binary, configured.identity['seed'])
    except subprocess.SubprocessError:
        raise ValueError('Retained seed mirror cannot be verified') from None
    for name, sha in profile['receipts'].items():
        if name == 'seed-kernel-profile.json':
            require(fresh._verified_seed_kernel_profile(configured)[1] == sha)
        else:
            require(re.fullmatch(r'[A-Za-z0-9_.-]+\.json', name))
            require(digest(file(directory / 'qualification' / 'lab' / name).read_bytes()) == sha)
    return profile


def released(directory, request, receipt_sha, controller_fd):
    """Bind the isolated worker to the exact release. No new admission is allowed."""
    cid = request['campaign_id']
    second = _receipt_path(directory.parent, cid, True)
    follow_up = second.exists() or second.is_symlink()
    receipt_path = _receipt_path(directory.parent, cid, follow_up)
    receipt = read(receipt_path)
    require(digest(receipt) == receipt_sha and _identity(receipt) == _identity(request))
    original = file(_archive(directory, follow_up)).read_bytes()
    require(digest(original) == receipt['pause_sha256'] and file(directory / 'wave-result.json').read_bytes() == original)
    archive = json.loads(original)
    index = receipt['batch_index']
    require(archive['pause_id'] == receipt['pause_id']
            and archive['task_id'] == receipt['task_id'] and _pins(directory, index) == archive['inputs_sha256'])
    home = _home(directory, index)
    check_lease(controller_fd, home / 'controller.lock')
    with Store.open_readonly(home) as store:
        task = receipt['task_id']
        release = run_pause.records(store, task)[-1]
        require(release['action'] == 'resume' and release['obs_id'] == receipt['release_id']
                and release['pause'] == receipt['pause_id'] and _native(store, task) == receipt['native_sha256'])
        if follow_up:
            from .fresh_followup import follow_up_proof
            ledger = read(_paths(directory.parent, cid)[0])
            require(ledger['follow_up_receipt'] == receipt and ledger['status'] == 'running')
            proof = follow_up_proof(directory, request, archive, store, ledger['recovery_receipt'], released=receipt)
            require(all(receipt[key] == value for key, value in proof.items()))
    return receipt
