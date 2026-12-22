"""Run sealed paired waves from a dedicated HTTP mailbox on the Bluezone host."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import stat
import subprocess
import sys
import threading
import time

from . import bluezone_screen, bluezone_wave_dispatch, bluezone_wave_worker, fresh_bluezone
from . import gui_wave_executor, lab_build, lab_device
from .gui_wave_isolation import GpuLeaseBusy, check_isolation, gpu_locks, share_gpu_locks
from .lab_http import RemoteError, RemoteMailbox, read_token
from .lab_mailbox import MailboxError, REQUEST_ID, TERMINAL, now, request_published
from .redact import sanitize
from .release import digest_of


class _WaveCancelled(RuntimeError):
    pass


class ExternalBluezoneWaveAgent(bluezone_wave_dispatch.BluezoneWaveAgent):
    """Run the native Agent with cancellation at the mailbox boundaries."""

    lease_owner = None

    def _check_cancel(self, request_id):
        if self.mailbox.thread(request_id)['state'] == 'cancel_requested':
            self.cancelled(request_id)
            raise _WaveCancelled('Factory cancelled the paired wave')

    def accept(self, request_id, note=None):
        self._check_cancel(request_id)
        return super().accept(request_id, note)

    def progress(self, request_id, note, data=None):
        self._check_cancel(request_id)
        return super().progress(request_id, note, data)

    def _publish_report(self, request_id, body, files):
        self._check_cancel(request_id)
        return super()._publish_report(request_id, body, files)


@dataclass(frozen=True)
class _Wave:
    directory: Path
    inputs: dict
    gpus: dict
    deliveries: list
    handoff: dict
    fresh: dict | None
    seed: dict | None
    release = None

    def check_handoff(self, observed):
        bluezone_wave_dispatch.check_handoff(self.handoff, observed)


def _read_file(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError('External wave input must be a regular file in the configured workspace')
    return path


def _directory(root, pins):
    wave_id = pins['wave_id']
    qualification = wave_id == 'qualification'
    leaf = pins['campaign_id'] if qualification else wave_id
    if not isinstance(leaf, str) or not gui_wave_executor.WAVE_ID.fullmatch(leaf):
        raise ValueError('Invalid external Bluezone wave ID')
    directory = root / leaf / 'qualification' if qualification else root / leaf
    if directory.resolve(strict=True) != directory or not directory.is_dir():
        raise ValueError('External wave directory differs from the configured workspace')
    return directory


def _deliveries(directory, package, rows, handoff, seed):
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('External wave contains duplicate candidate IDs')
    subjects = package['subjects']
    expected_arms = {'stock', *(row['id'] for row in rows)}
    if seed:
        expected_arms.add(seed['id'])
        if subjects[seed['id']]['identity'] != {'executable_sha256': seed['executable_sha256']}:
            raise ValueError('External qualification seed differs from the sealed package')
    if set(subjects) != expected_arms:
        raise ValueError('External wave candidates differ from the sealed subjects')

    deliveries = []
    for row, delivery in zip(rows, handoff['deliveries'], strict=True):
        name = row['id']
        if (not lab_build.NAME.fullmatch(name) or name == 'stock' or delivery['combo_id'] != name
                or any(row[key] != delivery[key] for key in ('package_id', 'source', 'bundle_sha256'))):
            raise ValueError('External wave candidate differs from the pinned handoff')
        identity = {key: row[key] for key in ('package_id', 'custody_id', 'bundle_sha256')}
        identity.update({key: row['source'][key] for key in ('base_commit', 'head_tree')})
        if bluezone_wave_worker.is_managed(handoff):
            if (not isinstance(row.get('arm'), str) or not row['arm'] or row['arm'] != delivery['arm']
                    or digest_of(row['runtime']) != digest_of(delivery['runtime'])
                    or row.get('gate_policy', 'bit_exact') != delivery.get('gate_policy', 'bit_exact')
                    or delivery.get('executable_sha256') is not None or 'resident' in delivery):
                raise ValueError('External managed candidate differs from the pinned handoff')
            bluezone_screen.launch(row['runtime'])
            identity.update(arm=row['arm'], runtime=row['runtime'], gate_policy=row.get('gate_policy', 'bit_exact'))
        if subjects[name]['kind'] != 'source' or digest_of(subjects[name]['identity']) != digest_of(identity):
            raise ValueError('External candidate differs from the sealed source custody')
        relative = Path(row['bundle'])
        if relative.is_absolute() or not relative.parts or '..' in relative.parts:
            raise ValueError('External candidate bundle must use a wave-relative path')
        bundle = _read_file(directory / relative)
        if lab_build.sha256_file(bundle) != identity['bundle_sha256']:
            raise ValueError('External candidate source bundle differs from the sealed digest')
        deliveries.append(dict(row, bundle=bundle))
    return deliveries


def _load_wave(root, directory, manifest, package, pins):
    handoff = manifest['handoff']
    uuid_list = manifest['gpu_ids']
    limit = manifest['vram_limit_mib']
    if (handoff['campaign_id'] != pins['wave_id'] or handoff['continuous_campaign_id'] != pins['campaign_id']
            or handoff['target_profile'] != gui_wave_executor.BLUEZONE
            or handoff.get('attempt_id') != pins.get('attempt_id')
            or uuid_list != pins['gpu_ids'] or handoff['gpu_ids'] != uuid_list
            or not isinstance(uuid_list, list) or len(set(uuid_list)) != len(uuid_list) or len(uuid_list) != 2
            or not gui_wave_executor._speed(limit) or limit != pins['vram_limit_mib']
            or limit != handoff['vram_limit_mib']):
        raise ValueError('External wave identity or GPU allocation differs from the sealed contract')
    task_id = bluezone_wave_dispatch.wave_task_id(directory, handoff.get('attempt_id'))
    if package['origin']['task_id'] != task_id or package['lab_task']['lab_task_id'] != task_id:
        raise ValueError('External wave task does not identify the configured workspace')

    qualification = directory.name == 'qualification'
    fresh = handoff.get('fresh_inputs')
    seed = None
    if fresh is not None:
        staged = fresh_bluezone.inputs()
        if staged.identity != fresh:
            raise ValueError('External worker certified inputs differ from the wave')
        inputs = staged.files
        if qualification:
            seed = staged.seed
    else:
        selection = manifest.get('model_selection')
        if selection:
            if not isinstance(selection, dict) or set(selection) - {'model_id', 'pack_id'}:
                raise ValueError('External model selection must identify a staged catalog entry')
            inputs = gui_wave_executor._inputs(root, spec=selection)
        else:
            inputs = gui_wave_executor._inputs(root)
    if qualification and (seed is None or manifest['deliveries']):
        raise ValueError('External seed qualification needs certified inputs and no source candidates')

    local_model = inputs['model']
    stock_sha = lab_build.sha256_file(inputs['stock'])
    profile_sha = lab_build.sha256_file(inputs['profile']) if fresh is None else None
    actual = dict(model=dict(name=local_model.name, size=local_model.stat().st_size,
                             sha256=lab_build.sha256_file(local_model)),
                  stock_sha256=stock_sha, profile_sha256=profile_sha)
    contract = package['contract']['document']
    subject = contract['subject']
    if (manifest['inputs'] != actual or subject['engine']['revision'] != stock_sha
            or subject['model']['files'] != [actual['model']] or handoff['model'] != local_model.name
            or contract['target']['profile'] != gui_wave_executor.BLUEZONE
            or package['subjects']['stock']['identity'] != {'executable_sha256': stock_sha}):
        raise ValueError('External worker model, stock or profile differs from the sealed wave')

    devices = gui_wave_executor._gpu_ids()
    if set(devices) != set(uuid_list):
        raise ValueError('External worker GPUs differ from the sealed Bluezone pair')
    gpus = {uuid: devices[uuid] for uuid in uuid_list}
    deliveries = _deliveries(directory, package, manifest['deliveries'], handoff, seed)
    return _Wave(directory, inputs, gpus, deliveries, handoff, fresh, seed)


@contextmanager
def _worker_lock(directory):
    state_dir = directory / 'wave-lab'
    if state_dir.resolve(strict=True) != state_dir or not state_dir.is_dir():
        raise ValueError('External wave state must be in the configured workspace')
    path = state_dir / 'external-worker.lock'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('Invalid external worker lock file')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True
    finally:
        os.close(fd)


def _active_state(agent, thread):
    owner = next((m['body'].get('lab') for m in thread['messages'] if m['type'] == 'accepted'), None)
    if request_published(thread) and owner in (None, agent.identity) and thread['state'] not in TERMINAL:
        return thread['state']
    return None


def _failure(agent, request_id, exc):
    state = _active_state(agent, agent.mailbox.thread(request_id))
    message = sanitize(str(exc), extra_secrets=(getattr(agent.mailbox, 'token', None),),
                       encoding_errors='replace')[:300]
    if state == 'cancel_requested':
        agent.cancelled(request_id)
    elif state == 'requested':
        agent.reject(request_id, message)
    elif state in ('accepted', 'running'):
        agent.fail(request_id, message)


def _run_locked(agent, root, directory, request_id, package, pins):
    thread = agent.mailbox.thread(request_id)
    state = _active_state(agent, thread)
    if not state:
        return False
    if state == 'cancel_requested':
        agent.cancelled(request_id)
        return True

    published = next(m for m in thread['messages'] if m['sender'] == 'factory' and m['type'] == 'request')
    content = {k: v for k, v in package.items() if k != 'package_id'}
    if (package['package_id'] != 'labpkg-' + digest_of(content)[:32]
            or published['body']['package_id'] != package['package_id']):
        raise ValueError('External mailbox request differs from the sealed package')

    agent.publication = None
    manifest = gui_wave_executor.read_object(_read_file(directory / 'wave-lab' / 'external-inputs.json'))
    if digest_of(manifest) != pins['external']['manifest_sha256']:
        raise ValueError('External Bluezone manifest differs from the sealed contract')
    handoff = manifest['handoff']
    if not isinstance(handoff, dict) or digest_of(handoff) != pins['handoff_sha256']:
        raise ValueError('External Bluezone handoff differs from the sealed contract')
    # Qualification produces the profile. Subsequent handoffs pin the rendered
    # Scheduler document, while manifest.inputs separately pins the raw CUDA JSON.
    if directory.name != 'qualification':
        profile = _read_file(directory / 'op-profile-sm89.md')
        if lab_build.sha256_file(profile) != handoff.get('profile_sha256'):
            raise ValueError('External Scheduler profile differs from the sealed handoff')
    if handoff.get('release_gate') is not None or handoff.get('profiling'):
        raise ValueError('External Bluezone does not support the release gate or profiler')
    for mode in ('fast_screen', 'resident'):
        enabled = handoff.get(mode, False)
        if (type(enabled) is not bool or enabled is not pins.get(mode, False)
                or (enabled and not bluezone_wave_worker.is_managed(handoff))):
            raise ValueError('Invalid external Bluezone measurement mode')
    if state in ('accepted', 'running'):
        digest = agent.restore_publication(request_id)
        if not digest:
            raise ValueError('External worker stopped before staging its report')
        # Apply current provenance checks before publishing even a locally staged envelope.
        bluezone_wave_dispatch.verified_results(directory, handoff, package, agent.publication['report_sha256'])
        agent.retry_report(request_id, digest)
        agent.check_publication(request_id, package)
        return True

    wave = _load_wave(root, directory, manifest, package, pins)
    check_isolation()
    with share_gpu_locks(wave.gpus):
        agent.lease_owner = request_id
        try:
            agent.serve_wave(wave, {'request_id': request_id, 'state': 'requested'}, package)
        finally:
            agent.lease_owner = None
    return True


def _recover_conflict(agent, request_id, exc):
    if exc.status != 409:
        raise exc
    state = _active_state(agent, agent.mailbox.thread(request_id))
    if state == 'cancel_requested':
        agent.cancelled(request_id)
        return True
    if state is None:
        return False  # Another Agent or a completed publication owns the request.
    raise exc


def run_request(agent, root, request_id):
    """Run or reconcile one request for this dedicated Agent identity."""
    if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
        raise MailboxError('Invalid external Bluezone request ID')
    if not _active_state(agent, agent.mailbox.thread(request_id)):
        return False
    package = agent.mailbox.package(request_id)
    try:
        if package.get('schema') != 'factory.lab-package/1' or not agent.matches(package):
            return False
        pins = package['contract']['document'].get('extensions', {}).get('factory.bluezone-wave')
    except (AttributeError, KeyError, TypeError):
        return False  # A malformed package for another route cannot stop the worker.
    external = pins.get('external') if isinstance(pins, dict) else None
    if not isinstance(external, dict) or external.get('agent') != agent.name:
        return False
    try:
        directory = _directory(root, pins)
        with _worker_lock(directory) as held:
            if not held:
                return False
            try:
                return _run_locked(agent, root, directory, request_id, package, pins)
            except GpuLeaseBusy:
                return False
            except _WaveCancelled:
                return True
            except RemoteError as exc:
                return _recover_conflict(agent, request_id, exc)
            except (KeyError, TypeError, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
                _failure(agent, request_id, exc)
                return True
    except RemoteError:
        raise
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        _failure(agent, request_id, exc)
        return True


def _request_ids(mailbox):
    try:
        rows = mailbox.delivery_queue()
    except NotImplementedError:
        return mailbox.requests()
    # Resume in-flight ownership before starting another wave; keep receipt order within each group.
    rows = sorted(rows, key=lambda row: row['state'] == 'requested')
    return [row['request_id'] for row in rows if row['state'] not in TERMINAL
            and (row['state'] != 'requested' or row['readiness'] == 'ready')]


def _pair_observation(owner):
    gpus = gui_wave_executor._gpu_ids()
    if os.environ.get('FACTORY_BLUEZONE_GPU_IDS') and set(bluezone_wave_dispatch.external_gpus()) != set(gpus):
        return None
    samples = {}
    for line in lab_device._query('--query-gpu=uuid,memory.free,utilization.gpu', None).splitlines():
        gpu, memory, utilization = (field.strip() for field in line.split(','))
        if gpu in gpus:
            samples[gpu] = (int(memory) << 20, int(utilization))
    if samples.keys() != gpus.keys() or len(samples) != 2:
        return None
    busy = bool(owner or any(utilization for _, utilization in samples.values())
                or any(lab_device._query('--query-compute-apps=pid', gpu) for gpu in gpus))
    if not busy:
        try:
            with gpu_locks(gpus):
                pass  # Both provisioned UUIDs must be available for a paired wave.
        except GpuLeaseBusy:
            busy = True
    # The existing mailbox schema holds one GPU. Publish the pair's limiting device and joint availability.
    gpu = min(samples, key=lambda gpu: (samples[gpu][0], gpu))
    return dict(gpu_uuid=gpu, observed_at=now(), free_vram_bytes=samples[gpu][0],
                busy=busy, lease_owner=owner, profile=gui_wave_executor.BLUEZONE)


@contextmanager
def _pair_heartbeat(agent):
    stopped = threading.Event()

    def publish():
        while not stopped.is_set():
            owner = agent.lease_owner
            try:
                sample = _pair_observation(owner)
                if sample and owner == agent.lease_owner and not stopped.is_set():
                    agent.mailbox.publish_device(sample)
            except RemoteError as exc:
                if exc.status in {403, 404, 405, 501}:
                    return  # Managers and older mailboxes may supply their own target observations.
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                pass  # Let the last observation expire if either device or its lock becomes inaccessible.
            stopped.wait(lab_device.HEARTBEAT_S)

    monitor = threading.Thread(target=publish, name='bluezone-pair-heartbeat', daemon=True)
    monitor.start()
    try:
        yield
    finally:
        stopped.set()
        monitor.join(timeout=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true', help='Poll the dedicated mailbox once.')
    parser.add_argument('--interval', type=float, default=3.0, help='Seconds between mailbox scans.')
    parser.add_argument('--state', type=Path, help='Private, persistent Agent report state directory.')
    args = parser.parse_args(argv)
    root_env = os.environ.get('FACTORY_BLUEZONE_EXTERNAL_ROOT')
    name = os.environ.get('FACTORY_BLUEZONE_EXTERNAL_AGENT', '').strip()
    url = os.environ.get('FACTORY_BLUEZONE_LAB_MAILBOX_URL', '').strip()
    try:
        token = read_token(env='FACTORY_BLUEZONE_LAB_AGENT_TOKEN')
    except (OSError, ValueError):
        parser.error('Cannot read the dedicated Bluezone Agent token file.')
    if not (root_env and lab_build.NAME.fullmatch(name) and url and token):
        parser.error('Configure the external wave root, Agent name, HTTP mailbox URL and Agent token.')
    if not 0 < args.interval < float('inf'):
        parser.error('--interval must be finite and positive')
    root = Path(root_env).expanduser().resolve(strict=True)
    if not root.is_dir():
        parser.error('FACTORY_BLUEZONE_EXTERNAL_ROOT must name the shared wave directory')
    state = args.state or Path.home() / '.jiuwenswarm-factory' / 'external-bluezone-worker' / name
    state = state.expanduser().resolve()
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        mailbox = RemoteMailbox(url, token, cache=state / 'cache', timeout_s=10, retries=2)
    except ValueError:
        parser.error('Configure FACTORY_BLUEZONE_LAB_MAILBOX_URL with the dedicated HTTP mailbox URL.')
    agent = ExternalBluezoneWaveAgent(mailbox, name=name, kind='command',
                                      profile=gui_wave_executor.BLUEZONE, state=state)
    authenticated = False
    with nullcontext() if args.once else _pair_heartbeat(agent):
        while True:
            try:
                if not authenticated:
                    health = mailbox.health()
                    if not isinstance(health, dict) or health.get('role') != 'lab':
                        print('External Bluezone requires a Lab mailbox token.', file=sys.stderr)
                        return 2
                    authenticated = True
                for request_id in _request_ids(mailbox):
                    try:
                        run_request(agent, root, request_id)
                    except MailboxError as exc:
                        if isinstance(exc, RemoteError) and exc.status not in {400, 404, 409, 422}:
                            raise
                        print(sanitize(str(exc), extra_secrets=(token,), encoding_errors='replace'), file=sys.stderr)
            except RemoteError as exc:
                print(sanitize(str(exc), extra_secrets=(token,), encoding_errors='replace'), file=sys.stderr)
                if args.once or not exc.retryable:
                    return 2
            if args.once:
                return 0
            time.sleep(args.interval)


if __name__ == '__main__':
    raise SystemExit(main())
