"""Host isolation and exclusive device leases for Bluezone lab processes."""
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
from threading import Lock
import time

from .lab_device import _query
from .lab_diagnostics import warn

try:
    import fcntl
except ImportError:
    fcntl = None


DEFAULT_LAB_AGENT_STATE = Path('~/.local/state/factory-lab-agent')
GPU_UUID = re.compile(r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}')
_shared_leases = ContextVar('bluezone_shared_leases', default={})
_LEASE_ENV = 'FACTORY_LAB_BLUEZONE_LEASE_FD'
_handoff_lock = Lock()


def installed_bluezone_lock_dir() -> str | None:
    """Find the local Agent's provisioned lock root without creating a second lease domain."""
    config = DEFAULT_LAB_AGENT_STATE.expanduser() / 'config.json'
    try:
        if not stat.S_ISREG(config.lstat().st_mode):
            return None
        settings = json.loads(config.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if (not isinstance(settings, dict) or settings.get('cpu_only') is not False
            or settings.get('target_profile') != 'bluezone-sm89'):
        return None
    root = settings.get('gpu_lock_dir')
    return root if isinstance(root, str) and Path(root).is_absolute() and '\0' not in root else None


class GpuLeaseBusy(RuntimeError):
    def __init__(self, gpu):
        self.gpu = gpu
        super().__init__(f'Bluezone GPU is already reserved ({gpu})')


def _inherited_fds(files):
    """Bind Agent descriptors to the provisioned UUID files, independent of device order."""
    value = os.environ.get(_LEASE_ENV)
    if value is None:
        return {}
    result = {}
    for item in value.split(','):
        gpu, sep, raw = item.partition('=')
        if not sep:
            # Existing single-device Agents pass just the descriptor number.
            gpu, raw = None, item
        if not re.fullmatch(r'[0-9]{1,10}', raw) or (not sep and ',' in value):
            raise ValueError('Inherited GPU lease has invalid descriptor syntax')
        fd = int(raw)
        if not (2 < fd < 2**31) or fd in result.values() or gpu in result:
            raise ValueError('Inherited GPU lease has invalid or duplicate descriptors')
        try:
            if gpu is None:
                gpu = next((key for key, opened in files.items() if os.path.sameopenfile(opened, fd)), None)
            if gpu not in files or not os.get_inheritable(fd) or not os.path.sameopenfile(files[gpu], fd):
                raise ValueError('Inherited GPU lease does not match the provisioned UUID lock')
        except OSError as exc:
            raise ValueError('Inherited GPU lease descriptor is unavailable') from exc
        result[gpu] = fd
    return result


@contextmanager
def gpu_locks(gpus, *, lock_dir=None):
    if fcntl is None:
        raise RuntimeError('Bluezone GPU leases require a POSIX lab host')
    root = lock_dir or os.environ.get('FACTORY_GPU_LOCK_DIR')
    if not root:
        raise RuntimeError('FACTORY_GPU_LOCK_DIR must name the shared GPU lock directory')
    root = Path(root).absolute()
    leased = _shared_leases.get()
    devices = sorted(set(gpus))
    files = {}
    with ExitStack() as stack:
        try:
            directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, directory)
            for gpu in devices:
                if not GPU_UUID.fullmatch(gpu):
                    raise ValueError('GPU locks require NVIDIA GPU UUIDs')
                if (root, gpu) in leased:
                    continue
                fd = os.open(f'{gpu}.lock', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                stack.callback(os.close, fd)
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError('GPU lock must be a regular file')
                files[gpu] = fd
            # Consume the process-wide handoff only after the full nonblocking
            # acquisition succeeds. A busy sibling must leave it available for retry.
            with _handoff_lock:
                inherited = _inherited_fds(files) if files else {}
                files.update(inherited)
                for gpu, fd in files.items():
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if inherited:
                    os.environ.pop(_LEASE_ENV)
                    for fd in inherited.values():
                        stack.callback(os.close, fd)
                        os.set_inheritable(fd, False)
        except BlockingIOError as exc:
            raise GpuLeaseBusy(gpu) from exc
        except OSError as exc:
            raise RuntimeError('Bluezone GPU lock directory or provisioned lock file is unavailable') from exc
        # Inherit the same open file descriptions in supervised native children.
        yield tuple(files[gpu] if gpu in files else leased[root, gpu] for gpu in devices)


@contextmanager
def share_gpu_locks(gpus, *, lock_dir=None):
    """Allow a synchronous runner to reuse its already-held Bluezone locks."""
    root = lock_dir or os.environ.get('FACTORY_GPU_LOCK_DIR')
    gpus = sorted(set(gpus))
    with gpu_locks(gpus, lock_dir=root) as leases:
        root = Path(root).absolute()
        token = _shared_leases.set({**_shared_leases.get(), **{(root, gpu): fd for gpu, fd in zip(gpus, leases)}})
        try:
            yield leases
        finally:
            _shared_leases.reset(token)


def gpu_snapshot(gpu):
    """Use host PIDs. A server inside bwrap has a different PID namespace."""
    try:
        pids = {int(pid) for pid in _query('--query-compute-apps=pid', gpu).splitlines()}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        warn('gpu_processes', exc, gpu=gpu)
        return None
    try:
        memory = _query('--query-gpu=memory.used', gpu)
        # GB10 can expose process IDs but no discrete VRAM counter.
        return pids, None if memory in ('N/A', '[N/A]') else int(memory)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        warn('gpu_memory', exc, gpu=gpu)
        return pids, None


def check_gpu_release(gpu, baseline, *, timeout=2, tolerance_mib=64):
    """Allow delayed driver accounting to settle while we still hold the lease."""
    if baseline is None:
        return
    original, before = baseline
    deadline = time.monotonic() + timeout
    while True:
        current = gpu_snapshot(gpu)
        if current is None:
            return
        pids, used = current
        remaining = sorted(pids - original)
        if not remaining and (before is None or used is None or used <= before + tolerance_mib):
            return
        delay = deadline - time.monotonic()
        if delay <= 0:
            # A new PID may belong to another user. Never signal it based on telemetry.
            warn('gpu_release', 'GPU processes or memory still above baseline', gpu=gpu,
                 new_pids=remaining, baseline_mib=before, used_mib=used)
            return
        time.sleep(min(0.1, delay))


def sandbox(*, readonly=(), writable=(), devices=()):
    launcher = shutil.which('bwrap')
    if launcher is None:
        raise RuntimeError('Bluezone lab requires bubblewrap isolation')
    args = [launcher, '--unshare-all', '--unshare-user', '--die-with-parent', '--new-session', '--disable-userns',
            '--cap-drop', 'ALL', '--clearenv', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
            '--setenv', 'PATH', '/usr/bin:/bin', '--setenv', 'HOME', '/tmp',
            '--setenv', 'PYTHONDONTWRITEBYTECODE', '1', '--setenv', 'GIT_ALLOW_PROTOCOL', 'file']
    for path in ('/usr', '/bin', '/lib', '/lib64', '/etc/ld.so.cache', '/etc/alternatives'):
        args.extend(('--ro-bind-try', path, path))
    if devices:
        args.extend(('--ro-bind', '/sys', '/sys'))
        for device in devices:
            args.extend(('--dev-bind', device, device))
    for option, paths in (('--ro-bind', readonly), ('--bind', writable)):
        for path in paths:
            args.extend((option, str(path), str(path)))
    return args


def check_isolation():
    result = subprocess.run([*sandbox(), '--', '/usr/bin/true'], capture_output=True, timeout=10)
    if result.returncode:
        raise RuntimeError('Bluezone lab could not start the required isolated process')


def lab_command(module, arguments, *, readonly=(), writable=(), devices=()):
    package = Path(__file__).resolve().parents[1]
    runtime = {Path(sys.base_prefix), Path(sys.prefix)}
    mounts = [package, *sorted(path for path in runtime if not path.is_relative_to('/usr')), *readonly]
    args = sandbox(readonly=mounts, writable=writable, devices=devices)
    return [*args, '--setenv', 'PYTHONPATH', os.pathsep.join((str(package.parent), sysconfig.get_path('purelib'))),
            '--', str(Path(sys.executable).resolve()), '-m', module, *map(str, arguments)]


def lab_python(module, arguments, *, readonly=(), writable=(), devices=(), timeout, stderr_path=None):
    # Give the process a log descriptor without mounting the host evidence directory.
    with stderr_path.open('x+b') if stderr_path else nullcontext(subprocess.PIPE) as stderr:
        result = subprocess.run(
            lab_command(module, arguments, readonly=readonly, writable=writable, devices=devices),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=stderr, text=True, timeout=timeout,
        )
        if result.returncode:
            detail = result.stderr
            if stderr_path:
                stderr.seek(max(0, stderr.tell() - 600))
                detail = stderr.read(600).decode(errors='replace')
            raise RuntimeError(f'Isolated lab process failed: {detail[-600:].strip()}')
    return json.loads(result.stdout)
