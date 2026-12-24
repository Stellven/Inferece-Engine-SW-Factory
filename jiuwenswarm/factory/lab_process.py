"""Bounded process groups for the Linux Lab. Only the owner reaps the leader."""
from contextlib import contextmanager, suppress
import os
import signal
import subprocess
import time


def start_group(command, **kwargs):
    return subprocess.Popen(command, start_new_session=True, **kwargs)


def exit_status(process, timeout=0):
    """Observe exit without freeing the PID while descendants may still need a signal."""
    if process.returncode is not None:
        return process.returncode
    deadline = time.monotonic() + timeout
    while True:
        state = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if state is not None:
            return state.si_status if state.si_code == os.CLD_EXITED else -state.si_status
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(remaining, 0.05))


def stop_group(process, *, grace=4, kill_timeout=5):
    """Signal only a still-owned group, including children of an already exited leader."""
    if process.returncode is not None:
        return process.returncode
    # A separate SIGCHLD handler could have reaped this PID outside Popen.
    # Confirm it is still our child before using the numeric process group ID.
    exit_status(process)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    exit_status(process, grace)
    # A wrapper may have exited while its CUDA child ignored TERM. The unreaped
    # leader still pins the PGID. Never signal it again after wait().
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    deadline = time.monotonic() + kill_timeout
    code = process.wait(timeout=kill_timeout)
    # Isolated workers adopt orphaned grandchildren. Only drain this group.
    while True:
        try:
            child, _ = os.waitpid(-process.pid, os.WNOHANG)
        except ChildProcessError:
            return code
        if not child:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(process.args, kill_timeout)
            time.sleep(0.01)


@contextmanager
def process_group(command, **kwargs):
    process = start_group(command, **kwargs)
    try:
        yield process
    finally:
        stop_group(process)


def run_checked(command, *, env, timeout):
    """Bound a non-interactive build and terminate its entire process group on failure."""
    with process_group(command, env=env, stdin=subprocess.DEVNULL) as process:
        code = exit_status(process, timeout)
        if code is None:
            raise subprocess.TimeoutExpired(command, timeout)
        if code:
            raise subprocess.CalledProcessError(code, command)
