"""Build admitted Bluezone sources and measure them under a paired Lab lease."""
from pathlib import Path
import subprocess

from . import bluezone_resident, bluezone_runtime, bluezone_screen, fresh_bluezone, gui_wave_lab, lab_build
from .redact import sanitize


def _deliveries(deliveries, handoff):
    for row, delivery in zip(deliveries, handoff['deliveries'], strict=True):
        if (not lab_build.NAME.fullmatch(row['id']) or row['id'] != delivery['combo_id']
                or row['bundle_sha256'] != delivery['bundle_sha256']
                or any(row['source'][key] != delivery['source'][key] for key in ('base_commit', 'head_tree'))):
            raise ValueError('Bluezone build delivery differs from the wave handoff')
        yield row, delivery


def is_managed(handoff):
    # Standard, screened and resident waves all admit distinct runtime arms.
    return handoff.get('fresh_inputs') is None and handoff.get('release_gate') is None


def _verified_binary(builds, owner, row, build, *, resident):
    if resident and 'tree_cache_hit' in build:
        from .cdr_fast_build import cached_binary_path
        base, tree = row['source']['base_commit'], row['source']['head_tree']
        if not all(lab_build.COMMIT.fullmatch(sha) for sha in (base, tree)):
            raise ValueError('Invalid resident source identity')
        binary = cached_binary_path(builds / '.resident' / base, tree)
    else:
        binary = builds / f".{owner}" / 'app' / 'llama-server'
    app = binary.parent
    if Path(build['app']) != app or binary.resolve(strict=True) != binary or not binary.is_file():
        raise ValueError('Isolated build returned an invalid executable path')
    if lab_build.sha256_file(binary) != build['executable_sha256']:
        raise ValueError('Isolated build executable differs from its receipt')
    if (build.get('status') != 'succeeded' or build.get('image_built') is not False
            or any(build.get(key) != row['source'][key] for key in ('base_commit', 'head_tree'))):
        raise ValueError('Native build does not match the admitted source')
    return binary


def _contender(row, build, binary, *, managed, resident):
    candidate = dict(row, binary=binary, executable_sha256=build['executable_sha256'])
    if 'measurement_delivery' in row:
        fresh_bluezone.runtime_launch(build['runtime'])
    if managed or 'measurement_delivery' in row:
        bluezone_runtime.verify_libraries(binary, build['runtime_libraries'])
        candidate.update(runtime=build['runtime'], runtime_libraries=build['runtime_libraries'])
    if resident:
        driver = binary.parent / bluezone_resident.DRIVER
        if (driver.is_symlink() or not driver.is_file()
                or lab_build.sha256_file(driver) != build['resident']['driver_sha256']):
            raise ValueError('Resident driver differs from its build receipt')
        candidate['resident'] = build['resident']
    return candidate


def _bind_receipt(row, candidate, build_path):
    row['executable_sha256'] = candidate['executable_sha256']
    if 'measurement_delivery' in row:
        candidate['measurement_delivery'] = dict(row['measurement_delivery'],
                                                 build_sha256=lab_build.sha256_file(build_path))


def restore_contenders(directory, deliveries, handoff):
    """Reopen staged builds for profiling and winner retention, including after replay."""
    from .gui_wave_executor import _unique_launches, read_object

    contenders = []
    builds = directory / 'builds'
    resident = handoff.get('resident', False)
    managed = is_managed(handoff)
    sources = {}
    for row, delivery in _deliveries(deliveries, handoff):
        key = row['source']['base_commit'], row['source']['head_tree']
        digest = delivery['executable_sha256']
        if digest is None:
            sources[row['id']] = key
            continue
        path = builds / f"{row['id']}.json"
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError('Bluezone build receipt must belong to this wave')
        build = read_object(path)
        if build['executable_sha256'] != digest:
            raise ValueError('Bluezone build executable differs from the wave handoff')
        if 'measurement_delivery' in row and (
                build['delivery'] != sanitize(row['measurement_delivery']) or build['cell'] != list(row['cell'])):
            raise ValueError('Bluezone native build differs from the admitted cell')
        if 'release_scope' in row and build['release_scope'] != sanitize(row['release_scope']):
            raise ValueError('Bluezone native build differs from the release scope')
        if lab_build.sha256_file(row['bundle']) != row['bundle_sha256']:
            raise ValueError('Lab source bundle changed after batch admission')
        owner = build.get('reused_from', row['id'])
        if owner != row['id'] and (not managed or sources.get(owner) != key):
            raise ValueError('Staged application belongs to a different source')
        sources[row['id']] = key
        binary = _verified_binary(builds, owner, row, build, resident=resident)
        if managed and (build['runtime'] != delivery['runtime'] or build.get('resident') != delivery.get('resident')):
            raise ValueError('Bluezone runtime differs from the wave handoff')
        candidate = _contender(row, build, binary, managed=managed, resident=resident)
        _bind_receipt(row, candidate, path)
        contenders.append(candidate)
    return _unique_launches(contenders)[0] if managed else contenders


def _stream_builds(produce, measure):
    """Start Lab on the first ready tree. Only ranking needs the entire wave."""
    from concurrent.futures import ThreadPoolExecutor
    from itertools import chain
    from queue import SimpleQueue

    ready = SimpleQueue()
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(produce, ready.put)
        job.add_done_callback(lambda _: ready.put(None))
        first = ready.get()
        results = [] if first is None else measure(chain([first], iter(ready.get, None)))
        job.result()
        return results


def run_native(directory, inputs, gpus, deliveries, handoff, *, release=None, fresh=None):
    """Run one native wave synchronously inside the dispatcher's GPU lock context."""
    from .gui_wave_executor import (
        BLUEZONE, _prebuild_shared_sources, _stage_build, _unique_launches, _verify_delivery_bundle,
        read_object, write_json,
    )

    measured = fresh is not None
    fast_screen = handoff.get('fast_screen', False)
    resident = handoff.get('resident', False)
    managed = is_managed(handoff)
    if (fast_screen or resident) and not managed:
        raise ValueError('Managed runtime options cannot be used for fresh or release qualification')
    mode = 'fresh' if measured else 'managed' if managed else None
    compiled = {}
    cuda = inputs['cuda']
    contenders = []
    failures = []
    head_trees = set()
    builds = directory / 'builds'
    builds.mkdir()
    warm_cache = builds / '.warm-cache'
    warm_cache.mkdir(mode=0o700)
    prebuild_errors = {}
    admitted = list(_deliveries(deliveries, handoff))
    archives = {}
    duplicates = []

    def process(row, delivery):
        build_path = builds / f"{row['id']}.json"
        if measured:
            tree = row['source']['head_tree']
            if tree in head_trees:
                failure = {'id': row['id'], 'cell': row['cell'], 'quant': delivery['quant'],
                           'status': 'duplicate_source', 'stage1_ok': False, 'parity': False}
                write_json(build_path, failure)
                failures.append(failure)
                return
            head_trees.add(tree)
        try:
            _verify_delivery_bundle(row, row['bundle'])
            key = row['source']['base_commit'], row['source']['head_tree']
            if key in prebuild_errors:
                raise RuntimeError(prebuild_errors[key])
            build, binary = _stage_build(row, builds, warm_cache, cuda, mode, compiled,
                                         release=release, resident=resident)
            if measured:
                build.setdefault('runtime', fresh['seed_runtime'])
                build['cell'] = row['cell']
                build['delivery'] = row['measurement_delivery']
            if managed or row.get('runtime'):
                build['runtime'] = bluezone_screen.merged_runtime(build.get('runtime', {}), row['runtime'])
            candidate = _contender(row, build, binary, managed=managed, resident=resident)
            if managed:
                # One archive per source. Runtime options live in each arm's receipt.
                if key not in archives:
                    archive = bluezone_runtime.package_managed_build(build, binary, builds / 'archives')
                    staged = bluezone_runtime.unpack_managed_build(archive, builds / ('.unpacked-' + row['id']))
                    archives[key] = archive, staged
                build['local_archive'], staged = archives[key]
                if not resident:
                    candidate['binary'] = staged
        except (KeyError, OSError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError) as exc:
            failure = {'id': row['id'], 'status': 'build_failed', 'stage1_ok': False, 'parity': False,
                       'error': str(exc)[:600]}
            if measured:
                failure.update(cell=row['cell'], quant=delivery['quant'])
            write_json(build_path, {**failure, 'release_scope': row['release_scope']} if release else failure)
            failures.append(failure)
            return
        if release:
            build['release_scope'] = row['release_scope']
        write_json(build_path, build)
        _bind_receipt(row, candidate, build_path)
        delivery['executable_sha256'] = candidate['executable_sha256']
        if managed:
            delivery['runtime'] = candidate['runtime']
        if resident:
            delivery['resident'] = candidate['resident']
        contenders.append(candidate)

        write_json(directory / 'wave-handoff.json', handoff)

    if managed:
        for row, _ in admitted:
            _verify_delivery_bundle(row, row['bundle'])
        groups = {}
        for row, delivery in admitted:
            key = row['source']['base_commit'], row['source']['head_tree']
            groups.setdefault(key, []).append((row, delivery))

        def ready(key, result, emit):
            if not result['ok']:
                prebuild_errors[key] = result['error']
            for row, delivery in groups[key]:
                process(row, delivery)
            # Equivalent runtime launches always share a source key.
            unique, repeated = _unique_launches(contenders)
            duplicates.extend(repeated)
            contenders.clear()
            for candidate in unique:
                emit(candidate)

        def produce(emit):
            _prebuild_shared_sources(deliveries, builds, warm_cache, cuda, compiled,
                                     resident=resident, on_ready=lambda k, r: ready(k, r, emit))
    else:
        for row, delivery in admitted:
            process(row, delivery)

    board_path = directory / f'{directory.name}-leaderboard.json'

    def leaderboard(results):
        return {'campaign_id': directory.name, 'target': BLUEZONE, 'results': [*results, *duplicates, *failures]}

    options = {}
    if measured:
        options.update(fresh=fresh, checkpoint=lambda rows: write_json(board_path, leaderboard(rows)))
    elif release:
        options['release'] = release
    elif managed:
        options.update(fast_screen=fast_screen, resident=resident)
    results = []
    if managed:
        results = _stream_builds(produce, lambda stream: gui_wave_lab.benchmark(
            directory, inputs, gpus, stream, handoff['vram_limit_mib'], **options))
    elif contenders or measured:
        results = gui_wave_lab.benchmark(directory, inputs, gpus, contenders, handoff['vram_limit_mib'], **options)
    write_json(directory / 'wave-handoff.json', handoff)
    # A screen can reject the entire wave before either formal tier runs.
    # Retain the actual stock observations without inventing a Tier 1 pair.
    if results and not any(row.get('role') == 'baseline' for row in results):
        lab = directory / 'lab'
        quant = read_object(lab / 'inputs.json')['quant'] if managed else results[0]['quant']
        stock = 'stock-' + quant.lower().replace('_', '-')
        pairs = {}
        if fast_screen:
            screening = read_object(lab / 'screening.json')
            pairs['screen'] = screening['stock']
        if not fast_screen or screening['selected']:
            pairs['tier1'] = read_object(lab / f'{stock}-tier1.json')['results']
        results.append(dict(id=stock, role='baseline', quant=quant,
                            stage1_ok=True if 'tier1' in pairs else None, gpu_results=pairs))
    board = leaderboard(results)
    if release:
        board['scope'] = handoff['scope']
    write_json(board_path, board)
    return board


def qualify_seed(directory, inputs, gpus, handoff, seed):
    from .gui_wave_executor import BLUEZONE, write_json

    rows = gui_wave_lab.benchmark(directory, inputs, gpus, [seed], handoff['vram_limit_mib'],
                                  fresh=handoff['fresh_inputs'])
    board = dict(campaign_id=directory.name, target=BLUEZONE, results=rows)
    write_json(directory / 'wave-handoff.json', handoff)
    write_json(directory / f'{directory.name}-leaderboard.json', board)
    return board


def _measure(directory, inputs, gpus, deliveries, handoff, release, fresh, seed):
    if seed:
        board = qualify_seed(directory, inputs, gpus, handoff, seed)
    else:
        board = run_native(directory, inputs, gpus, deliveries, handoff, release=release, fresh=fresh)
    return handoff, board


def _profile(directory, inputs, gpus, deliveries, handoff, ranked):
    from .gui_kernel_profile import finalists

    contenders = restore_contenders(directory, deliveries, handoff)
    return finalists(directory, inputs, gpus, contenders, ranked, handoff['profiling'])


def _main(argv):
    """Private child of dispatch. All host inputs arrive on inherited descriptors."""
    from contextlib import ExitStack
    import json
    import os
    import signal
    from threading import Thread
    import time

    from .gui_wave_isolation import share_gpu_locks
    from .release_gate.contract import GateError

    parent, source, destination, *leases = map(int, argv)
    if os.getpgrp() != os.getpid():
        raise RuntimeError('Native measurements require their own process group')

    def watch_owner():
        # A forced Cockpit shutdown may kill the dispatcher without unwinding
        # its process_group context. Never continue in a detached GPU session.
        while os.getppid() == parent:
            time.sleep(0.25)
        os.killpg(os.getpid(), signal.SIGKILL)

    Thread(target=watch_owner, daemon=True).start()
    with os.fdopen(source) as stream:
        job = json.load(stream)
    job['directory'] = Path(job['directory'])
    for name in ('cuda', 'model', 'stock', 'profile'):
        if name in job['inputs']:
            job['inputs'][name] = Path(job['inputs'][name])
    for row in job['deliveries']:
        row['bundle'] = Path(row['bundle'])
    if job['seed']:
        job['seed']['binary'] = Path(job['seed']['binary'])
    with os.fdopen(destination, 'w') as result, ExitStack() as stack:
        # The existing inherited-FD path checks the provisioned file and flock.
        # Reuse the same open file descriptions instead of acquiring a new pair.
        for gpu, fd in zip(sorted(job['gpus']), leases, strict=True):
            os.environ['FACTORY_LAB_BLUEZONE_LEASE_FD'] = str(fd)
            stack.enter_context(share_gpu_locks([gpu]))
        try:
            if 'ranked' in job:
                profiles = _profile(job['directory'], job['inputs'], job['gpus'], job['deliveries'],
                                    job['handoff'], job['ranked'])
                reply = dict(profiles=profiles)
            else:
                handoff, board = _measure(**job)
                reply = dict(handoff=handoff, board=board)
        except GateError as exc:
            reply = dict(gate=[exc.state, exc.reason])
        except Exception as exc:
            reply = dict(error=sanitize(f'{type(exc).__name__}: {exc}', encoding_errors='replace'))
        json.dump(reply, result, allow_nan=False)


if __name__ == '__main__':
    import sys
    _main(sys.argv[1:])
