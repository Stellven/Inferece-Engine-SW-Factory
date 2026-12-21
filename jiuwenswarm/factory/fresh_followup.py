"""Read-only eligibility checks for the single protected continuation after a Fresh recovery."""
from datetime import datetime
import json
import os
from pathlib import Path
import time

from . import component_seals, final_binding, fresh_bluezone as fresh, run_pause, scheduler_actions, taskgraph
from .controller import ACTIVE, TERMINAL
from .fresh_recovery import _archive, _identity, _receipt_path, digest, file, read, require, worker_result
from .loop import owned_attempts


def _release(record, receipt, pause):
    require(record['action'] == 'resume' and record['obs_id'] == receipt['release_id']
            and record['pause'] == pause['obs_id'] == receipt['pause_id']
            and record['at'] == receipt['released_at'] and record['at'] >= pause['at']
            and record['by'] == 'operator' and record['reason'] == 'Cockpit recovery ' + receipt['receipt_id'])


def _prior(directory, request, marker, store, prior, released):
    """Cross-check both durable copies of the first receipt against the native journal."""
    path = _receipt_path(directory.parent, request['campaign_id'], False)
    raw = file(path).read_bytes()
    require(json.loads(raw) == prior and prior['schema'] == 'factory.cockpit-recovery/1'
            and prior['status'] == 'released' and prior['receipt_id'] == 'recovery-' + prior['checkpoint']
            and _identity(prior) == _identity(request))
    original = file(_archive(directory, False)).read_bytes()
    first = json.loads(original)
    task = marker['task_id']
    require(digest(original) == prior['pause_sha256'] and first == read(directory / 'worker-result.json')
            and first['schema'] == marker['schema'] and first['status'] == 'paused' and first['terminal'] is False
            and _identity(first) == _identity(marker) and first['pause_id'] == prior['pause_id']
            and first['task_id'] == prior['task_id'] == task
            and first['batch_index'] == prior['batch_index'] == marker['batch_index']
            and first['inputs_sha256'] == marker['inputs_sha256']
            and read(worker_result(directory, False)) == marker)
    records = run_pause.records(store, task)
    require(len(records) == (4 if released else 3))
    for record in records:
        host = store._db.execute('SELECT host_run FROM observations WHERE task_id=? AND obs_id=?',
                                 (task, record['obs_id'])).fetchone()
        require(host and json.loads(host[0]) == {'module': run_pause.__name__, 'by': record['by']})
    initial, release, current = records[:3]
    require(initial['action'] == current['action'] == 'pause' and current['by'] == 'operator'
            and current['obs_id'] == marker['pause_id'] != initial['obs_id'] and current['at'] > release['at'])
    _release(release, prior, initial)
    if released:
        _release(records[-1], released, current)
    return digest(raw), current


def _dispatch(store, task):
    """Use the existing frozen final. Never create a binding or re-finalize on preview."""
    require(not scheduler_actions.run_end(store, task))
    latest = max(store.dump(task)['decisions'], key=lambda row: row['rev'], default={})
    require((latest.get('action') or {}).get('type') not in TERMINAL)
    require(not any(row['state'] in ACTIVE | {'unknown'} for row in owned_attempts(store, task)))
    candidates = []
    for node in taskgraph.plan_get(store, task)['nodes']:
        if node['state'] not in ('ready', 'running', 'proposed') or node.get('hold') or not node.get('final_contract'):
            continue
        binding = final_binding.frozen_binding(store, task, node['node_id'])
        if binding:
            candidates.append((node, binding))
    require(len(candidates) == 1)
    node, binding = candidates[0]
    require(binding['task_id'] == task and binding['final_digest'] == node['final_contract']
            and binding['digest'] == final_binding._sha(
                {key: value for key, value in binding.items() if key not in ('digest', 'compat_digest')}))
    final_binding.require_binding_current(store, task, node['node_id'], binding)
    return node, binding


def _correction(root, node, dispatch, pause):
    """Only a host verification receipt for this pause and deployed component can authorize follow-up."""
    path = Path(os.environ.get('FACTORY_RECOVERY_SEALS_FILE', component_seals.DEFAULT_REGISTRY))
    require(path.is_absolute() and not file(path).is_relative_to(root))
    registry = component_seals.load_registry(path)
    scope = f"correction:{pause['obs_id']}:{dispatch}"
    require(isinstance(registry['components'], dict))
    components = ['scheduler_integration']
    if node['kind'] == 'inspect':
        components.append('inspect_engine')
    for name in components:
        entry = registry['components'].get(name)
        if not entry:
            continue
        require(isinstance(entry, dict) and isinstance(entry['receipts'], list))
        if not entry['receipts']:
            continue
        receipt = entry['receipts'][-1]
        if receipt['run_kind'] != scope:
            continue
        files = component_seals.DEFAULT_COMPONENTS[name]['files']
        current, sources = component_seals.compute_component_digest(files)
        timestamp = datetime.fromisoformat(receipt['recorded_at'])
        require(entry['files'] == files and all(sources.values()) and entry['status'] in ('sealed', 'unsealed')
                and receipt['passed'] is True and receipt['digest'] == current
                and timestamp.tzinfo is not None and int(pause['at']) <= timestamp.timestamp() <= time.time()
                and isinstance(receipt['receipt_id'], str) and receipt['receipt_id'].strip()
                and isinstance(receipt['evidence'], str) and receipt['evidence'].strip())
        return digest([name, receipt])
    raise ValueError('No current runtime correction receipt for this dispatch and pause')


def _prepared(directory, request, prior):
    profile_file = file(directory / 'op-profile-sm89.md').read_bytes()
    header, _, body = profile_file.partition(b'\n')
    profile = json.loads(body)
    require(header == b'# Paired Bluezone decode profile' and profile['inputs'] == request[fresh.MODE]
            and request['weight_quant'] == profile['inputs']['model']['quant'] == fresh.MODEL['quant']
            and profile['schema'] == 'factory.bluezone-measured-profile/1'
            and digest(profile) == prior['profile_sha256'])
    proofs = profile['receipts']
    receipts = {path.name: digest(file(path).read_bytes()) for path in (directory / 'qualification/lab').glob('*.json')}
    require(receipts and 'seed-kernel-profile.json' not in receipts)
    if 'seed-kernel-profile.json' in proofs:
        kernel = Path(os.environ['FACTORY_BLUEZONE_SEED_KERNEL_PROFILE'].strip()).expanduser().resolve(strict=True)
        receipts['seed-kernel-profile.json'] = digest(file(kernel).read_bytes())
    require(receipts == proofs)
    return digest([digest(profile_file), receipts])


def follow_up_proof(directory, request, marker, store, prior, *, released=None):
    prior_sha, pause = _prior(directory, request, marker, store, prior, released)
    node, binding = _dispatch(store, marker['task_id'])
    correction = _correction(directory.parent, node, binding['digest'], pause)
    return dict(previous_receipt_id=prior['receipt_id'], previous_receipt_sha256=prior_sha,
                previous_release_id=prior['release_id'], node_id=node['node_id'],
                dispatch_digest=binding['digest'], final_digest=binding['final_digest'],
                correction_sha256=correction, prepared_sha256=_prepared(directory, request, prior))
