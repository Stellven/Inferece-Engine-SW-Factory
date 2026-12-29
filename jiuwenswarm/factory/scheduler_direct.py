"""Host-direct zero-LLM execution for deterministic non-agent CCs and custody delivery nodes.

Not all CCs need an agent turn: coding/research CCs benefit from agent builders, while
deterministic operations (cross-run read-only inspect reuse, CDR matrix expansion/composition,
and verified multi-arm source-diff delivery to Lab Manager) execute directly in host Python
in milliseconds with zero model calls.

SCHEDULER DOCTRINE (anti-fragility & generalization):
1. Host Python carries known facts forward: deterministic matrix expansion (combine_cdr),
   opt-in env switch propagation, source-tree composition, and Lab custody delivery run in
   host code with 0 LLM turns.
2. Never hardcode model names, hardware profiles, or candidate env-var names. Extract each
   lane's declared opt-in env switches dynamically from its verified diff and validate them
   against bluezone_screen.SAFE_ENV_KEY_RE so default-off guarded kernels actually activate
   during Lab benchmarking while stock controls stay default-off.
3. Fault-isolate sibling lanes: one failed/conflicting patch never blocks healthy siblings
   from composing, building, and measuring in Lab.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from pathlib import Path
from uuid import uuid4


def plan_matrix_batch(slots, **exploration):
    """Plan an opted-in batch from sealed Actor options and prior Lab measurements."""
    from .scheduler import plan_matrix_batch

    return plan_matrix_batch(slots, **exploration)


def compose_matrix(base_repo, base_ref, combos, worktree_root, *, enqueue=None):
    """Compose the planned batch and hand clean variants to the caller's native queue.

    The host supplies enqueue(result, *, idem_key) to dispatch through its existing
    admitted Builder/Lab workflow. The callback receives the committed checkout
    and launch settings. It must use the variant key for replay in its queue
    scope and retain the checkout until its consumer has captured the source.
    A failed candidate is returned with its conflict receipt and is never queued.
    """
    from .variant_matrix import _rev, compose_variant_tree

    combos = tuple(combos)
    if not combos:
        return []
    base = _rev(base_repo, f'{base_ref}^{{commit}}')
    root = Path(worktree_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    batch = []
    # The reservation prevents concurrent batches from choosing the same name.
    # Keep checkouts as direct children so Factory's worktree cleanup can find them.
    with tempfile.TemporaryDirectory(prefix='matrix-', dir=root) as reservation:
        prefix = Path(reservation).name
        for index, combo in enumerate(combos):
            result = compose_variant_tree(base_repo, base, combo, root / f'{prefix}-{index}')
            batch.append(dict(
                composition=result,
                queued=enqueue(result, idem_key=result.variant_id) if enqueue is not None and result.ok else None,
            ))
    return batch


def enqueue_matrix_build(host, task_id, node_id, request, result, *, idem_key):
    """Dispatch a clean variant to an admitted Builder node using its usual limits.

    Pass this as the enqueue callback (bound to the task, build node and build
    request). Compose against the task's pinned source with worktree_root set to
    parallel.worktree_root(host.home) / task_id. The build request supplies the
    operator's normal toolchain inputs. Launch settings travel in the matrix
    result for the subsequent Lab task, where the Lab contract validates them.
    """
    from . import scheduler
    from .builder import Builder
    from .parallel import _register, worktree_root
    from .store import ScopeDenied
    from .variant_matrix import _git, _rev

    task = host.get_task(task_id)
    if not {'workspace.write', 'process.exec'} <= set(task.get('allowed_effects', ())):
        raise ScopeDenied('Matrix builds require workspace.write and process.exec')
    if not result.ok or idem_key != result.variant_id or not node_id:
        raise ValueError('Matrix build requires a clean, identified variant and a build node')
    source = task['source']
    owned = host.home / 'agent-workspace' / source['subpath']
    path = result.worktree_dir
    if (path.parent != worktree_root(host.home) / task_id
            or result.base_commit != _rev(owned, f'{source["pre_integration_commit"]}^{{commit}}')
            or _rev(path, 'HEAD^{tree}') != result.tree
            or _rev(path, 'HEAD') != result.commit):
        raise ValueError('Matrix build requires a committed worktree of the pinned task source')

    def common_git_dir(checkout):
        return _git(checkout, 'rev-parse', '--path-format=absolute', '--git-common-dir').stdout.decode().strip()

    if common_git_dir(path) != common_git_dir(owned):
        raise ScopeDenied('Matrix worktree must share the task-owned Git metadata')
    key = f'matrix:{node_id}:{idem_key}'
    build = dict(request, source=dict(path=str(path), commit=result.commit))
    with scheduler.admitted(host, task_id, 'builder.submit', dict(node_id=node_id, request=build, idem_key=key)):
        # Replay using the original source path because Builder fingerprints it.
        previous = next((row for _, row, _ in scheduler._host_records(host, task_id, 'matrix_build_source')
                         if row['key'] == key), None)
        if previous:
            if previous['tree'] != result.tree or previous['commit'] != result.commit:
                raise ValueError('Retained matrix build differs from the composed variant')
            build['source']['path'] = previous['path']
            if path != Path(previous['path']):
                _register(host.home, path, task_id, node_id)
        else:
            _register(host.home, path, task_id, node_id)
            scheduler.host_record(host, task_id, 'matrix_build_source',
                                  dict(key=key, path=str(path), tree=result.tree, commit=result.commit),
                                  by='scheduler', module=__name__,
                                  limitations='Source worktree reserved for Builder submission.')
        return Builder(host).submit(task_id, build, key, node_id=node_id,
                                    host_worktree=Path(build['source']['path']))


def _archived_source_identity(host, task_id, measurement):
    """Resolve the accepted patch's tree without staging the live checkout."""
    import hashlib
    import os
    import subprocess
    import tempfile

    checkout, base, digest = (measurement.get(key) for key in ('checkout', 'head', 'diff_sha256'))
    if not (checkout and base and digest and measurement.get('key')):
        return None
    artifact_id = f'node-check-{measurement["key"][:24]}-diff'
    if artifact_id not in measurement.get('source_artifacts', ()):
        return None
    from .store import NotFound
    try:
        patch = host.artifact_bytes(task_id, artifact_id)
        if hashlib.sha256(patch).hexdigest() != digest:
            return None
        with tempfile.TemporaryDirectory(prefix='accepted-patch-') as tmp:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / 'index'))
            git = ['git', '-C', checkout]
            kwargs = dict(env=env, check=True, capture_output=True)
            subprocess.run([*git, 'read-tree', base], **kwargs)
            subprocess.run([*git, 'apply', '--cached', '--binary', '-'], input=patch, **kwargs)
            tree = subprocess.run([*git, 'write-tree'], **kwargs).stdout.decode('ascii').strip()
    except (NotFound, OSError, subprocess.SubprocessError):
        return None
    return dict(checkout=checkout, base_commit=base, head_tree=tree, diff_sha256=digest)


def _upstream_diff_receipt(host, task_id, node):
    """Use the exact source identity from a current accepted Source Workbench check."""
    from .node_check import CheckError, accepted_groups, accepted_tool_receipts
    from .taskgraph import plan_get

    receipts = {}
    for parent in plan_get(host, task_id)['nodes']:
        if parent['node_id'] not in node.get('depends_on', ()) or parent['state'] != 'done':
            continue
        try:
            for output, checks in accepted_groups(host, task_id, parent, kind='diff'):
                verified = set()
                for check in accepted_tool_receipts(host, task_id, parent, output):
                    verifier = check.get('verifier') or {}
                    source = verifier.get('source_receipt')
                    checkout = check.get('checkout') or checks[0].get('checkout')
                    if verifier.get('passed') and source and checkout:
                        key = (checkout, source['base_commit'], source['head_tree'], source['diff_sha256'])
                        receipts[key] = dict(source, checkout=checkout)
                        verified.add((checkout, source['base_commit'], source['diff_sha256']))
                for check in checks:
                    subject = (check.get('checkout'), check.get('head'), check.get('diff_sha256'))
                    if subject in verified:
                        continue
                    if identity := _archived_source_identity(host, task_id, check):
                        key = tuple(identity[k] for k in ('checkout', 'base_commit', 'head_tree', 'diff_sha256'))
                        receipts[key] = identity
        except CheckError:
            return None
    return next(iter(receipts.values())) if len(receipts) == 1 else None


def _materialized_delivery_source(host, task, node):
    """Replay the accepted source ancestry when nodes use separate worktrees."""
    import hashlib

    from .lab_build import _git
    from .parallel import merge_records, node_worktree

    source = task['source']
    base = source['pre_integration_commit']
    checkout = host.home / 'agent-workspace' / source['subpath']
    path, failure = node_worktree(host, task['task_id'], node['node_id'], checkout, base)
    if failure:
        raise ValueError('The accepted source ancestry could not be materialized cleanly')
    materialized = next((row for row in reversed(merge_records(host, task['task_id'], node['node_id']))
                         if row.get('path') == str(path)), None)
    tree = _git(path, 'rev-parse', 'HEAD^{tree}')
    if not materialized or materialized.get('unmerged') or tree != materialized.get('tree'):
        raise ValueError('The delivery tree differs from the recorded source ancestry')
    diff = _git(path, 'diff', '--binary', '--full-index', '--no-renames', base, tree, binary=True)
    if not diff:
        raise ValueError('The materialized delivery has no source change')
    return dict(checkout=str(path), base_commit=base, head_tree=tree, diff_sha256=hashlib.sha256(diff).hexdigest())


def try_direct_reuse_inspect(host, task_id, node):
    """Reuse a compatible receipt or run an eligible host-verified source inspection."""
    if node.get('kind') != 'inspect' or node.get('state') not in {'proposed', 'ready', 'running'}:
        return None
    from .node_check import ClosureBlocked, pending
    from .scheduler import check_cross_run_reuse, host_record
    from .store import FactoryError
    from .taskgraph import plan_get, _apply_patch

    decision = check_cross_run_reuse(host, task_id, node['node_id'])
    if decision['action'] == 'reuse_receipt':
        compat_key = decision['compat_key']
        obs_id = f'reuse:{node["node_id"]}:{compat_key[:16]}'
        task = host.get_task(task_id)
        probe = dict(node, state='done', evidence_ids=[obs_id])
        blocked_reason = pending(host, task, probe, closing=True)
        if blocked_reason:
            host_record(
                host, task_id, 'direct_reuse_blocked',
                dict(node_id=node['node_id'], compat_key=compat_key, reason=str(blocked_reason)[:400]),
                by='controller', module=__name__,
                limitations='Cross-run inspect reuse lacks passing checks for this finalized node; using normal execution.',
            )
            return None
        graph = plan_get(host, task_id)
        try:
            with host._transaction():
                _apply_patch(host, task_id, {'complete': [dict(node_id=node['node_id'], evidence_ids=[obs_id])]},
                             graph['rev'], 0, scheduler=True)
            return dict(mode='direct_reuse_inspect', node_id=node['node_id'], evidence_id=obs_id,
                        reused_from=decision['record'])
        except ClosureBlocked as exc:
            host_record(
                host, task_id, 'direct_reuse_blocked',
                dict(node_id=node['node_id'], compat_key=compat_key, reason=str(exc)[:400]),
                by='controller', module=__name__,
                limitations='Cross-run inspect reuse was refused by node_check.gate; using normal execution.',
            )
            return None
    if (decision['action'] != 'dispatch' or node['node_id'] != 'inspect_engine'
            or os.getenv('FACTORY_FAST_INSPECT_ENGINE', '').strip().lower() not in ('1', 'true', 'yes')):
        return None
    try:
        return _fast_inspect_engine(host, task_id, node)
    except (ValueError, OSError, FactoryError) as exc:
        logging.getLogger(__name__).warning('direct_fast_inspect failed for %s: %s', node['node_id'], exc)
        return None


def _fast_inspect_engine(host, task_id, node):
    """Submit a clean, pinned checkout through the normal deterministic node verifier."""
    from .final_binding import require_for_node
    from .inspector import Inspector
    from .node_check import NodeChecks, closure_checks
    from .node_contract import dispatched_catalog
    from .scheduler import bind_dispatch, check_ceiling
    from .taskgraph import _apply_patch, dispatch_precondition, plan_get

    check = node.get('check') or {}
    outputs = check.get('outputs') or []
    ccs = check.get('ccs') or []
    if (not node.get('final_contract') or (check.get('verifier') or {}).get('review') is not False
            or len(outputs) != 1 or outputs[0].get('name') != 'engine_map' or outputs[0].get('kind') != 'evidence'
            or len(ccs) != 1 or ccs[0].get('cc') != 'factory.engine_inspector'):
        return None
    tools = (ccs[0].get('checker') or {}).get('tools')
    if not tools or any(t['tool'] != 'factory.engine_inspector.verify_source' for t in tools):
        return None
    task = host.get_task(task_id)
    source = task.get('source') or {}
    if (not isinstance(source, dict) or not source.get('subpath') or not source.get('pre_integration_commit')
            or not {'workspace.read', 'process.exec'}.issubset(task.get('allowed_effects') or ())):
        return None
    graph = plan_get(host, task_id)
    if node.get('hold') or node not in graph['nodes']:
        return None
    context = require_for_node(host, task, node, purpose='direct inspection', graph=graph)
    check_ceiling(context['final'], 'engine_inspector', 'inspect')
    dispatch_precondition(host, task_id, node['node_id'])
    binding = bind_dispatch(host, task_id, node)
    inspection = Inspector(host.home).inspect(
        dict(source='owned', subpath=source['subpath']),
        dict(resources={'owned': dict(kind='workspace', path=str(host.home / 'agent-workspace'))}),
    )
    observed = inspection['source']
    if observed['dirty'] or observed['commit'] != source['pre_integration_commit']:
        return None

    node_id = node['node_id']
    artifact = host.put_artifact(task_id, None, json.dumps(inspection, sort_keys=True).encode(),
                                 'application/json', None)
    receipt = host.append_observation(task_id, dict(
        kind='direct_fast_inspect', source_artifacts=[artifact['artifact_id']],
        host_run=dict(by='controller', module=__name__, node_id=node_id, dispatch_digest=binding['digest']),
        values=dict(node_id=node_id, source=observed),
    ))
    candidate = dict(refs=dict(evidence_ids=[receipt['obs_id']]),
                     verifier_inputs=dict(observed_commit=observed['commit']))
    verdict = NodeChecks(host).start(task_id, node_id, output='node', candidates={'engine_map': candidate},
                                    background=False)
    if not verdict.get('passed'):
        logging.getLogger(__name__).warning('direct_fast_inspect check failed for %s: %s', node_id, verdict.get('reason'))
        return None
    completion = dict(node_id=node_id, evidence_ids=[receipt['obs_id'], verdict['obs_id']])
    # Recheck the live checkout before taking the graph writer lock, as in plan_patch.
    update = {'update': [dict(completion, state='done')]}
    with dispatched_catalog(host, task_id), closure_checks(host, task_id, update), host._transaction():
        _apply_patch(host, task_id, {'complete': [completion]}, graph['rev'], 0, scheduler=True)
    return dict(mode='direct_fast_inspect', node_id=node_id, evidence_id=receipt['obs_id'],
                artifact_id=artifact['artifact_id'], verdict_id=verdict['obs_id'])


def _deliver_compiled(host, task, node, attempts, manager):
    """Seal and transfer the one retained compiled candidate for this delivery node."""
    from . import lab_compiled_delivery, scheduler
    from .lab_manager import LabManager
    from .store import FactoryError

    if len(attempts) != 1:
        return None  # The actor must identify which retained build this arm uses.
    task_id, node_id = task['task_id'], node['node_id']
    lm = manager or LabManager(host)
    try:
        contract, _ = lm._contract(task, task.get('contract_id'))
        lab_task = lab_compiled_delivery.pinned_task(contract, arm_id=node.get('arm'))
        scheduler.bind_dispatch(host, task_id, node)
        composed = lm.compose(task_id, lab_task, node_id=node_id, actor_node=node_id)
        sent = lm.send(task_id, composed['package_id'], f'compiled:{node_id}:{composed["package_id"]}',
                       actor_node=node_id)
    except (FactoryError, OSError, ValueError) as exc:
        # The actor can recover the handoff without substituting a source bundle.
        from . import telemetry
        telemetry.emit(host.home, 'lab.compiled_delivery_blocked', task_id, node_id=node_id,
                       reason=str(exc))
        return None
    if not sent.get('evidence_id'):
        return None
    return dict(mode='direct_compiled_deliver', node_id=node_id, request_id=sent['request_id'],
                package_id=composed['package_id'], evidence_id=sent['evidence_id'])


def _upstream_cdr_manifest(host, task_id, node):
    """Return composed CDR manifest dict from a completed upstream combine_cdr node, if any."""
    import json
    from .scheduler import _host_records

    if not hasattr(host, '_db'):
        return None
    deps = set(node.get('depends_on') or ())
    if not deps:
        return None
    for _, record, _ in reversed(_host_records(host, task_id, 'direct_combine_cdr')):
        if record.get('node_id') not in deps:
            continue
        manifest_info = (record.get('artifacts') or {}).get('manifest')
        if isinstance(manifest_info, dict) and manifest_info.get('id'):
            try:
                return json.loads(host.artifact_bytes(task_id, manifest_info['id']))
            except Exception:
                pass
        mpath = record.get('manifest_path')
        if mpath and Path(mpath).is_file():
            try:
                return json.loads(Path(mpath).read_text(encoding='utf-8'))
            except Exception:
                pass
    return None


def classify_search_outcome(
    *,
    qualified_winners: int,
    desired_deliveries: int = 1,
    attempt_budget: int | None = None,
    attempts_used: int = 0,
    unresolved_running: int = 0,
    infrastructure_error: str | None = None,
) -> dict:
    """Honest search outcome classification per #578 failure semantics.

    - Task-wide infrastructure/configuration failures stay distinct from candidate failures.
    - Unresolved running jobs remain pending until drained or cancelled.
    - Completed search with zero winners emits ``no_qualified_candidate`` without fabricating a winner.
    - Missing desired winner count reports ``partial_winners`` honestly while keeping usable engines valid.
    """
    if infrastructure_error:
        return {
            'outcome': 'infrastructure_failure',
            'completed': False,
            'qualified_winners': int(qualified_winners),
            'desired_deliveries': int(desired_deliveries),
            'attempt_budget': attempt_budget,
            'attempts_used': int(attempts_used),
            'unresolved_running': int(unresolved_running),
            'usable_engines_valid': qualified_winners > 0,
            'error': str(infrastructure_error),
        }
    if unresolved_running > 0:
        return {
            'outcome': 'pending',
            'completed': False,
            'qualified_winners': int(qualified_winners),
            'desired_deliveries': int(desired_deliveries),
            'attempt_budget': attempt_budget,
            'attempts_used': int(attempts_used),
            'unresolved_running': int(unresolved_running),
            'usable_engines_valid': qualified_winners > 0,
        }
    if qualified_winners <= 0:
        return {
            'outcome': 'no_qualified_candidate',
            'completed': True,
            'qualified_winners': 0,
            'desired_deliveries': int(desired_deliveries),
            'attempt_budget': attempt_budget,
            'attempts_used': int(attempts_used),
            'unresolved_running': 0,
            'usable_engines_valid': False,
        }
    if qualified_winners < desired_deliveries:
        return {
            'outcome': 'partial_winners',
            'completed': True,
            'qualified_winners': int(qualified_winners),
            'desired_deliveries': int(desired_deliveries),
            'shortfall': int(desired_deliveries - qualified_winners),
            'attempt_budget': attempt_budget,
            'attempts_used': int(attempts_used),
            'unresolved_running': 0,
            'usable_engines_valid': True,
        }
    return {
        'outcome': 'completed',
        'completed': True,
        'qualified_winners': int(qualified_winners),
        'desired_deliveries': int(desired_deliveries),
        'attempt_budget': attempt_budget,
        'attempts_used': int(attempts_used),
        'unresolved_running': 0,
        'usable_engines_valid': True,
    }


def _delivery_budget(task, *, deliveries_budget=None, default=16):
    if type(deliveries_budget) is int and 1 <= deliveries_budget <= 4096:
        return deliveries_budget
    try:
        from .scheduler_contracts import delivery_budget
        try:
            val = delivery_budget(task, deliveries_budget=deliveries_budget, default=default)
        except TypeError:
            val = delivery_budget(task)
        if type(val) is int and 1 <= val <= 4096:
            return val
    except ImportError:
        pass
    if not isinstance(task, dict):
        return default
    constraints = {**(task.get('constraints') or {}), **(task.get('execution_constraints') or {})}
    for key in ('attempt_budget', 'deliveries_budget', 'deliveries_per_run', 'deliveries'):
        val = constraints.get(key)
        if type(val) is int and 1 <= val <= 4096:
            return val
    delivery = constraints.get('delivery')
    if isinstance(delivery, dict):
        for key in ('attempt_budget', 'max_deliveries', 'min_deliveries'):
            val = delivery.get(key)
            if type(val) is int and 1 <= val <= 4096:
                return val
    return default


def _task_target_profile(task, *, explicit=None, selection_options=None):
    try:
        from .scheduler_contracts import task_target_profile
        try:
            resolved = task_target_profile(task, explicit=explicit, selection_options=selection_options)
        except TypeError:
            resolved = task_target_profile(task)
        if resolved:
            return str(resolved).strip()
    except ImportError:
        pass
    if explicit:
        return str(explicit).strip()
    sel = (selection_options or {}).get('target_profile')
    if sel:
        return str(sel).strip()
    if isinstance(task, dict):
        constraints = {**(task.get('constraints') or {}), **(task.get('execution_constraints') or {})}
        raw = (
            constraints.get('target_profile')
            or ((task.get('target') or {}).get('profile') if isinstance(task.get('target'), dict) else task.get('target'))
        )
        if raw:
            return str(raw).strip()
    from . import targets
    return next(iter(targets.PROFILES))


def _row_arm_runtime(row):
    env_flags = {str(k): str(v) for k, v in sorted((row.get('env_flags') or {}).items())}
    launch_args = []
    for flag, val in sorted((row.get('launch_flags') or {}).items()):
        if val is None:
            launch_args.append(str(flag))
        else:
            launch_args.extend((str(flag), str(val)))
    rt = {}
    if env_flags:
        rt['env'] = env_flags
    if launch_args:
        rt['args'] = launch_args
    if row.get('activation_markers'):
        rt['activation_markers'] = list(row['activation_markers'])
    return rt or None


def _cdr_row_identity(arm_id, subject_name, head_tree, row):
    env_items = sorted((str(k), str(v)) for k, v in (row.get('env_flags') or {}).items())
    launch_items = sorted(
        (str(k), None if v is None else str(v))
        for k, v in (row.get('launch_flags') or {}).items()
    )
    return [str(arm_id), str(subject_name), str(head_tree), env_items, launch_items]


def _custody_manifest_kind() -> str:
    from . import lab_manager
    return str(getattr(lab_manager, 'CUSTODY_MANIFEST_KIND', 'custody_delivery_manifest'))


def _custody_complete(store, task, node, evidence_ids=None):
    """Return all current custody receipt obs_ids only once every expected fan-out key is published."""
    from . import lab_manager
    complete_fn = getattr(lab_manager, 'custody_complete', None)
    if callable(complete_fn):
        return complete_fn(store, task, node, evidence_ids=evidence_ids)
    if not lab_manager.custody_delivery(task, node):
        return []
    from .final_binding import frozen_binding, require_binding_current
    task_id, node_id = task['task_id'], node['node_id']
    binding = frozen_binding(store, task_id, node_id)
    if not binding:
        return []
    require_binding_current(store, task_id, node_id, binding)
    allowed = set(evidence_ids) if evidence_ids is not None else None
    receipts = []
    seen = set()
    cursor = 0
    while True:
        page = store.query(task_id, kinds=['lab_request', 'lab_compiled_custody'], since=cursor)
        if not page['items']:
            break
        cursor = page['cursor']
        for item in page['items']:
            obs_id = item['id']
            if obs_id in seen or (allowed is not None and obs_id not in allowed):
                continue
            receipt = store.read(task_id, obs_id)
            if lab_manager.matches_custody_receipt(receipt, binding):
                seen.add(obs_id)
                receipts.append(obs_id)
    if not receipts:
        return []
    manifest_kind = _custody_manifest_kind()
    latest_manifest = None
    cursor = 0
    while True:
        page = store.query(task_id, kinds=[manifest_kind], since=cursor)
        if not page['items']:
            break
        cursor = page['cursor']
        for item in page['items']:
            obs = store.read(task_id, item['id'])
            if not obs.get('host_run'):
                continue
            vals = obs.get('values') or {}
            if (vals.get('node_id') == binding['node_id']
                    and vals.get('dispatch') == binding['digest']
                    and vals.get('final_digest') == binding['final_digest']):
                latest_manifest = vals
    if not latest_manifest:
        return receipts
    expected_keys = [k for k in (latest_manifest.get('expected_idem_keys') or ()) if isinstance(k, str) and k]
    expected_count = max(int(latest_manifest.get('expected_count') or 0), len(expected_keys))
    if expected_count > 0 and len(receipts) < expected_count:
        return []
    if expected_keys:
        published_keys = {
            (store.read(task_id, obs_id).get('values') or {}).get('idem_key')
            for obs_id in receipts
        }
        if not all(key in published_keys for key in expected_keys):
            return []
    return receipts


def _validate_bluezone_runtime_json(raw: bytes) -> None:
    from . import bluezone_screen
    parser = getattr(bluezone_screen, 'parse_runtime_json', None)
    if callable(parser):
        parser(raw)
        return
    if len(raw) > 4096:
        raise ValueError('Bluezone runtime settings exceed 4096 bytes')
    try:
        data = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'Invalid JSON in factory-bluezone-runtime.json: {exc}') from None
    if not isinstance(data, dict):
        raise ValueError('Bluezone runtime settings must be a JSON object')
    allowed_keys = getattr(
        bluezone_screen,
        '_RUNTIME_KEYS',
        frozenset({'switches', 'env', 'speculation', 'launch', 'activation_markers'}),
    )
    unknown = sorted(set(data) - set(allowed_keys))
    if unknown:
        raise ValueError(f'Invalid Bluezone runtime settings: unknown top-level key(s) {unknown}')
    normalized = dict(data)
    if 'switches' in normalized and isinstance(normalized['switches'], dict):
        switches = {}
        for key, val in normalized['switches'].items():
            if type(val) is bool:
                switches[key] = val
            elif type(val) is int and val in (0, 1):
                switches[key] = bool(val)
            else:
                raise ValueError(f'Bluezone runtime switch {key} must be a boolean')
        normalized['switches'] = switches
    if 'env' in normalized and isinstance(normalized['env'], dict):
        import math
        env = {}
        for key, val in normalized['env'].items():
            if isinstance(val, bool):
                env[key] = '1' if val else '0'
            elif isinstance(val, int):
                env[key] = str(val)
            elif isinstance(val, float):
                if not math.isfinite(val):
                    raise ValueError(f'Invalid Bluezone runtime environment value for {key}')
                env[key] = str(val)
            else:
                env[key] = val
        normalized['env'] = env
    if 'launch' in normalized and isinstance(normalized['launch'], dict):
        normalized['launch'] = {
            k: (str(v) if type(v) is int else v) for k, v in normalized['launch'].items()
        }
    bluezone_screen.launch(normalized)


def _native_source_delivery(contract):
    # Direct source delivery supplies no OCI release. IFBench alone uses
    # its own sealed plan instead of lab_source_models.native_source_subject.
    plan = (contract.get('extensions') or {}).get('factory.ifbench')
    return not (isinstance(plan, dict) and (plan.get('bundle') or plan.get('config')))


def _check_native_stock(contract, required, subject, checkout, base):
    """Do not replace a pinned parent or a different source with implicit stock."""
    from .lab_build import _git
    stock = {arm['id'] for arm in contract['arms'] if arm.get('role') == 'baseline'}
    identity = subject.get('identity') or {}
    if (not required.issubset(stock) or subject.get('kind') not in {'stock', 'source'}
            or identity.get('base_commit', base) != base
            or identity.get('head_tree') != _git(checkout, 'rev-parse', base + '^{tree}')):
        raise ValueError('Native source delivery requires the pinned baseline to match host stock')


def _deliver_cdr_manifest(host, task_id, node, manifest, *, lm, loaded_contract, cand_arms, required_baselines,
                          baseline_subject, shared_stock, recipe):
    """Seal and send Lab custody package(s) for a composed CDR matrix wave with compile-once bundle dedup."""
    import hashlib
    from . import requirements as req, scheduler as _sched

    task_obj = host.get_task(task_id) if host is not None and hasattr(host, 'get_task') else {}
    task_constraints = {
        **((task_obj or {}).get('constraints') or {}),
        **((task_obj or {}).get('execution_constraints') or {}),
    }
    deliv_cfg = task_constraints.get('delivery') if isinstance(task_constraints.get('delivery'), dict) else {}
    attempt_budget = req.effective_attempt_budget(deliv_cfg) or len(cand_arms)
    desired_deliveries = deliv_cfg.get('desired_deliveries')
    if not (type(desired_deliveries) is int and desired_deliveries >= 1):
        desired_deliveries = 1

    sources = manifest.get('sources') or {}
    all_rows = list(manifest.get('deliveries') or [])
    failed_rows = [row for row in all_rows if 'composition_error' in row]
    valid_rows = [
        row for row in all_rows
        if 'composition_error' not in row
        and isinstance(sources.get(row.get('source_key')), dict)
        and sources[row['source_key']].get('ok')
        and sources[row['source_key']].get('worktree_dir')
        and Path(sources[row['source_key']]['worktree_dir']).is_dir()
    ]
    if not valid_rows:
        if host is not None and hasattr(host, '_db'):
            outcome = classify_search_outcome(
                qualified_winners=0,
                desired_deliveries=desired_deliveries,
                attempt_budget=attempt_budget,
                attempts_used=len(all_rows),
            )
            _sched.host_record(
                host, task_id, 'cdr_search_outcome',
                dict(outcome, node_id=node['node_id'], failed_combinations=len(failed_rows)),
                by='controller', module=__name__,
                limitations='All composed CDR combinations failed; no candidate was delivered.',
            )
        return None
    if required_baselines and not shared_stock:
        ref_tree = (baseline_subject.get('identity') or {}).get('head_tree') if isinstance(baseline_subject, dict) else None
        # Keep stock/control strictly distinct from candidates: a candidate must differ
        # either in source tree OR in explicit runtime/env launch flags.
        non_stock = [
            row for row in valid_rows
            if sources[row['source_key']].get('tree') != ref_tree
            or bool(row.get('env_flags'))
            or bool(row.get('launch_flags'))
        ]
        if not non_stock:
            if host is not None and hasattr(host, '_db'):
                outcome = classify_search_outcome(
                    qualified_winners=0,
                    desired_deliveries=desired_deliveries,
                    attempt_budget=attempt_budget,
                    attempts_used=len(all_rows),
                )
                _sched.host_record(
                    host, task_id, 'cdr_search_outcome',
                    dict(outcome, node_id=node['node_id'], reason='all_candidates_stock_identical'),
                    by='controller', module=__name__,
                    limitations='No candidate differed from stock control; nothing was delivered.',
                )
            return None
        valid_rows = non_stock

    budget = _delivery_budget(task_obj)
    selected_rows = valid_rows[:budget]
    if not selected_rows:
        return None

    native = _native_source_delivery(loaded_contract)
    bundles_by_key = {}

    def _bundle_for(skey):
        if skey not in bundles_by_key:
            src = sources[skey]
            receipt = dict(base_commit=src['base_commit'], head_tree=src['tree'])
            bundles_by_key[skey] = lm.source_bundle(
                task_id,
                checkout=src['worktree_dir'],
                base=src['base_commit'],
                recipe=recipe,
                receipt=receipt,
                include_base=True,
                worktree=True,
            )
            if native and required_baselines and not shared_stock:
                _check_native_stock(loaded_contract, required_baselines, baseline_subject,
                                    src['worktree_dir'], src['base_commit'])
        return bundles_by_key[skey]

    # A contract may name several candidate slots. Native Lab executes one
    # per request with implicit host stock. Keep the original slot ordering,
    # including across budget-sized waves, and reuse the sealed source.
    chunk_size = 1 if native else len(cand_arms)
    purpose = node.get('objective') or node.get('title') or 'CDR matrix source delivery'

    prepared = []
    seen_idem_keys = set()
    delivered_rows = 0
    for start in range(0, len(selected_rows), chunk_size):
        chunk = selected_rows[start:start + chunk_size]
        subjects = {}
        chunk_subj_by_key = {}
        arm_subjects = {}
        arm_runtimes = {}
        canonical_rows = []
        for offset, row in enumerate(chunk):
            arm_id = cand_arms[(start + offset) % len(cand_arms)]
            skey = row['source_key']
            bundle = _bundle_for(skey)
            if skey not in chunk_subj_by_key:
                subj_name = 'candidate' if chunk_size == 1 else f'candidate_{len(chunk_subj_by_key) + 1}'
                chunk_subj_by_key[skey] = subj_name
                subjects[subj_name] = bundle['subject']
            subj_name = chunk_subj_by_key[skey]
            arm_subjects[arm_id] = subj_name
            rt = _row_arm_runtime(row)
            if rt is not None:
                arm_runtimes[arm_id] = rt
            canonical_rows.append(_cdr_row_identity(arm_id, subj_name, sources[skey]['tree'], row))

        if required_baselines and not shared_stock and not native:
            subjects['baseline'] = baseline_subject
            arm_subjects[next(iter(required_baselines))] = 'baseline'

        digest = hashlib.sha256(
            json.dumps(canonical_rows, separators=(',', ':'), sort_keys=True).encode('utf-8')
        ).hexdigest()[:24]
        idem_key = f'{task_id}:{node["node_id"]}:cdr:{digest}'
        if idem_key in seen_idem_keys:
            continue
        seen_idem_keys.add(idem_key)

        draft = lm.draft_task(
            task_id,
            arm_subjects,
            subjects,
            purpose=purpose,
            arm_runtimes=arm_runtimes or None,
        )
        if not isinstance(draft, dict) or draft.get('problems') or not draft.get('lab_task'):
            raise ValueError(f"Lab task draft rejected: {draft.get('problems') if isinstance(draft, dict) else None}")
        composed = lm.compose(task_id, draft['lab_task'], node_id=node['node_id'])
        prepared.append((composed['package_id'], idem_key, len(chunk)))
        delivered_rows += len(chunk)

    if not prepared:
        return None

    binding = _sched.bind_dispatch(host, task_id, node)
    expected_idem_keys = [idem_key for _, idem_key, _ in prepared]
    manifest_kind = _custody_manifest_kind()
    if (len(prepared) > 1 and hasattr(host, '_db') and isinstance(binding, dict)
            and binding.get('digest') and binding.get('final_digest')):
        manifest_rec = dict(
            node_id=node['node_id'],
            dispatch=binding['digest'],
            final_digest=binding['final_digest'],
            expected_count=len(expected_idem_keys),
            expected_idem_keys=expected_idem_keys,
        )
        existing_manifests = [
            rec for _, rec, _ in _sched._host_records(host, task_id, manifest_kind)
            if rec.get('node_id') == binding['node_id']
            and rec.get('dispatch') == binding['digest']
            and rec.get('final_digest') == binding['final_digest']
        ]
        if not existing_manifests or existing_manifests[-1] != manifest_rec:
            _sched.host_record(
                host, task_id, manifest_kind, manifest_rec,
                by='controller', module=__name__,
                limitations='Expected multi-request CDR custody fan-out keys for crash-idempotent completion.',
            )

    request_ids = []
    package_ids = []
    for package_id, idem_key, _ in prepared:
        sent = lm.send(
            task_id,
            package_id,
            idem_key,
            wait_for_report=False,
            actor_node=node['node_id'],
        )
        request_ids.append(sent['request_id'])
        package_ids.append(package_id)

    search_outcome = classify_search_outcome(
        qualified_winners=delivered_rows,
        desired_deliveries=desired_deliveries,
        attempt_budget=attempt_budget,
        attempts_used=len(all_rows),
    )
    return dict(
        mode='direct_source_deliver',
        node_id=node['node_id'],
        request_id=request_ids[0],
        request_ids=request_ids,
        package_id=package_ids[0],
        package_ids=package_ids,
        expected_count=len(expected_idem_keys),
        expected_idem_keys=expected_idem_keys,
        delivery_count=delivered_rows,
        unique_bundles=len(bundles_by_key),
        failed_combinations=len(failed_rows),
        search_outcome=search_outcome,
    )


def try_direct_source_deliver(host, task_id, node, *, manager=None):
    """SC-01 / LM-01: Execute a pure source-only custody delivery directly in host Python (0 LLM turns).

    Requires:
    - node['kind'] == 'deliver'
    - task is in custody delivery mode (or delivery node does not require a Lab report wait)
    - upstream diff node already produced a verified (checkout, base_commit, head_tree) receipt
      OR upstream combine_cdr node produced a composed CDR manifest
    - no Lab request already recorded for this node's delivery key
    Returns the durable custody receipt dict on success, or None to fall back to an actor turn.
    """
    if node.get('kind') != 'deliver' or node.get('state') not in {'proposed', 'ready', 'running'}:
        return None
    task = host.get_task(task_id)
    from . import scheduler as _sched
    from .lab_manager import LabManager, custody_delivery
    if not custody_delivery(task, node):
        return None
    if _custody_complete(host, task, node):
        return None  # Already delivered; complete_verified_node will close it.
    from .lab_compiled_delivery import predecessor_attempts
    if predecessor_attempts(host, task_id, node['node_id']):
        return None
    from .parallel import settings
    max_nodes, _, worktrees = settings(task)
    cumulative = max_nodes > 1 and worktrees
    receipt = None
    stage = 'verify_source'
    try:
        cdr_manifest = _upstream_cdr_manifest(host, task_id, node)
        if cdr_manifest is not None:
            stage = 'load_contract'
            from . import contract_v2 as _cv2
            lm = manager or LabManager(host)
            loaded_contract = lm._contract(task, task['contract_id'])[0] if task.get('contract_id') else None
            cand_arms = _cv2.arms_for(loaded_contract, ['candidate']) if isinstance(loaded_contract, dict) else []
            if not cand_arms and isinstance(loaded_contract, dict):
                cand_arms = _cv2.arms_for(loaded_contract, ['combined'])
            if not cand_arms:
                return None
            baseline_arms = _cv2.arms_for(loaded_contract, ['baseline', 'reference']) if isinstance(loaded_contract, dict) else []
            checks = (loaded_contract.get('correctness') or {}).get('checks', [])
            required_baselines = {arm for check in checks
                                  for arm in _cv2.arms_for(loaded_contract, check.get('applies_to', []))
                                  if arm in baseline_arms}
            baseline_subject = (task.get('source') or {}).get('baseline_subject')
            shared_stock = bool((task.get('constraints') or {}).get('shared_stock_policy'))
            if required_baselines and not shared_stock and (len(required_baselines) != 1 or not isinstance(baseline_subject, dict)):
                return None
            engine = ((loaded_contract.get('subject') or {}).get('engine') or {}).get('name')
            profile = (loaded_contract.get('target') or {}).get('profile')
            recipe = 'llama-server-cuda-sm121' if (engine, profile) == ('llama.cpp', 'spark-gb10') else 'source-only'
            stage = 'deliver_cdr_manifest'
            return _deliver_cdr_manifest(
                host, task_id, node, cdr_manifest,
                lm=lm, loaded_contract=loaded_contract, cand_arms=cand_arms,
                required_baselines=required_baselines, baseline_subject=baseline_subject,
                shared_stock=shared_stock, recipe=recipe,
            )
        receipt = (_materialized_delivery_source(host, task, node) if cumulative
                   else _upstream_diff_receipt(host, task_id, node))
        if (not receipt or not receipt.get('checkout') or not receipt.get('base_commit')
                or not receipt.get('head_tree') or not Path(receipt['checkout']).is_dir()):
            return None
        stage = 'load_contract'
        from . import contract_v2 as _cv2
        lm = manager or LabManager(host)
        loaded_contract = lm._contract(task, task['contract_id'])[0] if task.get('contract_id') else None
        cand_arms = _cv2.arms_for(loaded_contract, ['candidate']) if isinstance(loaded_contract, dict) else []
        if not cand_arms and isinstance(loaded_contract, dict):
            cand_arms = _cv2.arms_for(loaded_contract, ['combined'])
        if not cand_arms:
            return None
        preferred_arm = node.get('arm') if isinstance(node.get('arm'), str) else None
        if preferred_arm in cand_arms:
            cand_arm = preferred_arm
        elif len(cand_arms) == 1:
            cand_arm = cand_arms[0]
        else:
            norm_node = node['node_id'].lower().replace('_', '-')
            matched = [a for a in cand_arms if a.lower() in norm_node
                       or (a.lower().startswith('candidate-') and norm_node.endswith('-' + a.lower()[len('candidate-'):]))]
            if len(matched) == 1:
                cand_arm = matched[0]
            else:
                from . import taskgraph as _tg
                deliver_nodes = [n['node_id'] for n in _tg.plan_get(host, task_id)['nodes'] if n.get('kind') == 'deliver']
                if node['node_id'] in deliver_nodes and len(deliver_nodes) == len(cand_arms):
                    cand_arm = cand_arms[deliver_nodes.index(node['node_id'])]
                else:
                    return None
        baseline_arms = _cv2.arms_for(loaded_contract, ['baseline', 'reference']) if isinstance(loaded_contract, dict) else []

        checks = (loaded_contract.get('correctness') or {}).get('checks', [])
        required_baselines = {arm for check in checks
                              for arm in _cv2.arms_for(loaded_contract, check.get('applies_to', []))
                              if arm in baseline_arms}
        baseline_subject = (task.get('source') or {}).get('baseline_subject')
        shared_stock = bool((task.get('constraints') or {}).get('shared_stock_policy'))
        if required_baselines and not shared_stock and (len(required_baselines) != 1 or not isinstance(baseline_subject, dict)):
            return None
        engine = ((loaded_contract.get('subject') or {}).get('engine') or {}).get('name')
        profile = (loaded_contract.get('target') or {}).get('profile')
        recipe = 'llama-server-cuda-sm121' if (engine, profile) == ('llama.cpp', 'spark-gb10') else 'source-only'
        stage = 'seal_source'
        bundle = lm.source_bundle(
            task_id,
            checkout=receipt['checkout'],
            base=receipt['base_commit'],
            recipe=recipe,
            receipt=receipt,
            include_base=True,
            worktree=not cumulative and (Path(receipt['checkout']) / '.git').is_file(),
        )
        subjects = {'candidate': bundle['subject']}
        arm_subjects = {cand_arm: 'candidate'}
        if required_baselines and not shared_stock:
            reference_identity = baseline_subject.get('identity') or {}
            candidate_identity = bundle['subject']['identity']
            if (reference_identity == candidate_identity or any(
                    reference_identity.get(key) == candidate_identity[key]
                    for key in ('head_tree', 'artifact_id') if key in candidate_identity)):
                return None
            if _native_source_delivery(loaded_contract):
                _check_native_stock(loaded_contract, required_baselines, baseline_subject,
                                    receipt['checkout'], receipt['base_commit'])
            else:
                subjects['baseline'] = baseline_subject
                arm_subjects[next(iter(required_baselines))] = 'baseline'
        stage = 'draft_lab_task'
        draft = lm.draft_task(
            task_id,
            arm_subjects,
            subjects,
            purpose=node.get('objective') or node.get('title') or 'source delivery',
        )
        if not isinstance(draft, dict) or draft.get('problems') or not draft.get('lab_task'):
            raise ValueError(f"Lab task draft rejected: {draft.get('problems') if isinstance(draft, dict) else None}")
        stage = 'compose_package'
        composed = lm.compose(task_id, draft['lab_task'], node_id=node['node_id'])
        stage = 'bind_dispatch'
        _sched.bind_dispatch(host, task_id, node)
        idem_key = f'{task_id}:{node["node_id"]}:{receipt["head_tree"]}'
        stage = 'send_package'
        sent = lm.send(
            task_id,
            composed['package_id'],
            idem_key,
            wait_for_report=False,
            actor_node=node['node_id'],
        )
        return dict(mode='direct_source_deliver', node_id=node['node_id'],
                    request_id=sent['request_id'], package_id=composed['package_id'],
                    bundle_artifact_id=bundle['artifact_id'])
    except Exception as exc:
        from .redact import sanitize

        _sched.host_record(host, task_id, 'direct_delivery_failure', dict(
            node_id=node['node_id'], final_contract=node.get('final_contract'),
            generation=node.get('checks_after'), stage=stage, error_type=type(exc).__name__,
            diagnostic=sanitize(str(exc))[:1000], head_tree=(receipt or {}).get('head_tree')),
            by='controller', module=__name__,
            limitations='Direct delivery failed. Recovery may use the normal dispatch path.')
        return None


_OPT_IN_GETENV_RE = re.compile(
    r'''(?:std::)?getenv\s*\(\s*"([A-Z][A-Z0-9_]{2,96})"\s*\)|os\.(?:getenv|environ\.get)\s*\(\s*['"]([A-Z][A-Z0-9_]{2,96})['"]'''
)
_OPT_OUT_OR_DEBUG_TOKENS = ('DISABLE', 'OFF', 'DEBUG', 'VERBOSE', 'TRACE', 'LOG_LEVEL', 'DUMP')


def _extract_patch_opt_in_env_flags(raw_patch: bytes) -> dict[str, str]:
    """Extract safe opt-in env switches introduced on added lines of a verified patch.

    Actors guard new kernels default-off behind env vars (e.g. ``std::getenv("LLAMA_...")``).
    Forwarding those switches on the lane's ``SlotOption.env_flags`` ensures Bluezone Lab
    actually activates the compiled kernels while keeping the stock control arm default-off.
    """
    from . import bluezone_screen

    text = raw_patch.decode('utf-8', errors='replace') if isinstance(raw_patch, (bytes, bytearray)) else str(raw_patch)
    found: set[str] = set()
    for line in text.splitlines():
        if not line.startswith('+') or line.startswith('+++'):
            continue
        for match in _OPT_IN_GETENV_RE.finditer(line):
            key = match.group(1) or match.group(2)
            if not key or not bluezone_screen.SAFE_ENV_KEY_RE.fullmatch(key):
                continue
            if bluezone_screen._is_forbidden_env_key(key):
                continue
            if any(tok in key for tok in _OPT_OUT_OR_DEBUG_TOKENS):
                continue
            found.add(key)
    return {k: '1' for k in sorted(found)}


def _extract_sealed_patch(checkout: Path, base_commit: str, head_tree: str | None = None) -> tuple[bytes, str, tuple[str, ...]]:
    """Seal the checked tree as a mail patch without changing the checkout."""
    import hashlib
    from .variant_matrix import _git, _rev

    head = _rev(checkout, f'{head_tree or "HEAD"}^{{tree}}')
    changed_raw = _git(checkout, 'diff', '--name-only', '--no-renames', '-z', base_commit, head).stdout
    paths = tuple(sorted(p.decode(errors='surrogateescape') for p in changed_raw.split(b'\0') if p))
    if not paths:
        return b'', '', ()
    diff = _git(checkout, 'diff', '--binary', '--full-index', '--no-renames', '--no-ext-diff',
                base_commit, head).stdout
    # Use stable mail metadata so the verified tree yields the same patch identity on replay.
    raw = (f'From {base_commit} Mon Sep 17 00:00:00 2001\n'
           'From: Factory Matrix <factory-matrix@localhost>\n'
           'Date: Mon, 17 Sep 2001 00:00:00 +0000\n'
           'Subject: [PATCH] Apply checked CDR lane\n\n---\n').encode('ascii') + diff
    return raw, hashlib.sha256(raw).hexdigest(), paths


def _verified_node_merge_base(host, task_id: str, node_id: str, checkout: Path, base_commit: str, resolved_base: str, variant_matrix) -> bool:
    """Return True iff ``base_commit`` is a clean latest host-recorded ``node_merge`` commit on ``resolved_base``."""
    if host is None or not hasattr(host, '_db'):
        return False
    from .parallel import merge_records

    try:
        records = merge_records(host, task_id, node_id)
        if not records or records[-1].get('outcome') != 'merged':
            return False
        rec = records[-1]
        if rec.get('unmerged') or rec.get('resolving') or not rec.get('applied'):
            return False
        rec_base, rec_commit, rec_tree = rec.get('base'), rec.get('commit'), rec.get('tree')
        if not rec_base or not rec_commit or not rec_tree:
            return False
        return (
            variant_matrix._rev(checkout, f'{rec_base}^{{commit}}') == resolved_base
            and variant_matrix._rev(checkout, f'{rec_commit}^{{commit}}') == base_commit
            and variant_matrix._rev(checkout, f'{base_commit}^{{tree}}') == rec_tree
        )
    except Exception:
        return False


def _base_matches_pinned(host, task_id: str, dep_id: str, checkout: Path, base: str, resolved_base: str | None, variant_matrix) -> tuple[bool, str]:
    base_commit = variant_matrix._rev(checkout, f'{base}^{{commit}}')
    if not resolved_base or base_commit == resolved_base:
        return True, base_commit
    if _verified_node_merge_base(host, task_id, dep_id, checkout, base_commit, resolved_base, variant_matrix):
        return True, base_commit
    return False, base_commit


def _cdr_artifact_id(node):
    name = f'cdr-combine:{node["node_id"]}'
    if node.get('final_contract'):
        return f'{name}:{node["final_contract"][:16]}:{node.get("checks_after") or 0}'
    return name


def _maybe_complete_direct_combine_cdr(host, task_id, node, result, *, matrix_prediction=None):
    """Complete a bound combine_cdr node directly in the task graph once its manifest is ready."""
    if (host is not None and hasattr(host, '_db') and hasattr(host, '_transaction')
            and matrix_prediction is None and isinstance(result, dict) and result.get('selected_count')
            and node.get('state') in {'proposed', 'ready', 'running'}
            and node.get('node_id') and is_direct_cdr_node(node)):
        from .scheduler import host_record
        from .taskgraph import _apply_patch, plan_get

        try:
            graph = plan_get(host, task_id)
            if any(n['node_id'] == node['node_id'] and n.get('state') in {'proposed', 'ready', 'running'}
                   for n in graph['nodes']):
                rec = host_record(
                    host, task_id, 'direct_combine_cdr', result,
                    by='controller', module=__name__,
                    limitations='Host-direct CDR matrix selection and source composition.',
                )
                obs_id = rec['obs_id']
                with host._transaction():
                    _apply_patch(
                        host, task_id,
                        {'complete': [dict(node_id=node['node_id'], evidence_ids=[obs_id])]},
                        graph['rev'], 0, scheduler=True,
                    )
                result = dict(result, completed=True, evidence_id=obs_id)
        except Exception:
            pass
    return result


def try_direct_combine_cdr(
    host,
    task_id: str,
    node: dict,
    *,
    wave_dir: str | Path | None = None,
    base_repo: str | Path | None = None,
    base_ref: str | None = None,
    data_slot: object | None = None,
    runtime_slot: object | None = None,
    deliveries_budget: int | None = None,
    target_profile: str | None = None,
    tactics_ledger: list | None = None,
    predictor=None,
    matrix_prediction=None,
    sealed_slots=(),
    selection_options=None,
) -> dict | None:
    """Host-direct 0-LLM execution for the terminal ``combine_cdr`` (``kind: merge``) DAG node.

    Uses the official ``scheduler.select_cdr_wave`` (Actor + Checker) and ``cdr_pipeline`` to:
      1. Collect sealed patches from healthy upstream ``integrate_*`` lanes (fault-isolating any
         failed/empty lane so it never stalls the wave).
      2. Run the 3-stage pre-compile filter (Traits -> Tactics Ledger/VRAM -> Roofline/RSI Top-K)
         and verify with ``scheduler.select_cdr_wave.verify``.
      3. Compose each unique C-patch source tree ONCE (compile-once dedup via ``compose_unique_sources``).
      4. Persist ``cdr-filter-report.json``, ``predicted-heatmap.json``, and ``cdr-composed-manifest.json``.
    """
    import json
    from . import cdr_pipeline, variant_matrix
    from .ccs.cdr_wave_selector import run as selector_cc
    from .rsi_predictor_bridge import DefaultRooflinePredictor
    from .redact import sanitize
    from .store import NotFound
    from .variant_matrix import SlotOption, SlotSpec

    artifact_id = _cdr_artifact_id(node)
    if hasattr(host, 'artifact_bytes') and node.get('final_contract'):
        try:
            cached = json.loads(host.artifact_bytes(task_id, artifact_id))
            return _maybe_complete_direct_combine_cdr(
                host, task_id, node, cached, matrix_prediction=matrix_prediction,
            )
        except NotFound:
            pass
    task = host.get_task(task_id) if host is not None else {}
    out_dir = Path(wave_dir) if wave_dir is not None else (Path(host.home) / 'cdr-waves' / task_id)
    wave_id = (selection_options or {}).get('wave_id') or out_dir.name
    if wave_dir is None and node.get('final_contract'):
        out_dir /= Path(node['node_id']) / f'{node["final_contract"][:16]}-{node.get("checks_after") or 0}'
    out_dir.mkdir(parents=True, exist_ok=True)
    constraints = {**(task.get('constraints') or {}), **(task.get('execution_constraints') or {})}
    target = _task_target_profile(task, explicit=target_profile, selection_options=selection_options)
    budget = _delivery_budget(task, deliveries_budget=deliveries_budget)

    # 1. Fault-isolated patch collection across upstream integrate_* lanes
    deps = list(node.get('depends_on') or ())
    c_slots: list[SlotSpec] = []
    skipped_lanes: list[dict] = []
    activated_env_flags: dict[str, dict[str, str]] = {}
    seen_owned: set[str] = set()
    resolved_repo: Path | None = Path(base_repo) if base_repo else None
    resolved_base: str | None = base_ref
    source = task.get('source') or {}
    task_source = host is not None and source.get('subpath') and source.get('pre_integration_commit')
    if task_source:
        owned = host.home / 'agent-workspace' / source['subpath']
        pinned_base = variant_matrix._rev(owned, f'{source["pre_integration_commit"]}^{{commit}}')
        if ((resolved_repo is not None and resolved_repo.resolve() != owned.resolve())
                or (resolved_base is not None and variant_matrix._rev(owned, f'{resolved_base}^{{commit}}') != pinned_base)):
            raise ValueError('CDR matrix must use the task-owned source and pinned base commit')
        resolved_repo, resolved_base = owned, pinned_base
    elif resolved_repo is not None and resolved_base is not None:
        resolved_base = variant_matrix._rev(resolved_repo, f'{resolved_base}^{{commit}}')

    for dep_id in deps:
        receipt = _upstream_diff_receipt(host, task_id, {'node_id': dep_id, 'depends_on': [dep_id]})
        if not receipt or not receipt.get('checkout') or not receipt.get('base_commit'):
            skipped_lanes.append({'node_id': dep_id, 'reason': 'no_verified_diff_receipt'})
            continue
        checkout = Path(receipt['checkout'])
        base = str(receipt['base_commit'])
        if not checkout.is_dir():
            skipped_lanes.append({'node_id': dep_id, 'reason': 'checkout_missing'})
            continue
        try:
            ok_base, base_commit = _base_matches_pinned(
                host, task_id, dep_id, checkout, base, resolved_base, variant_matrix,
            )
            if not ok_base:
                skipped_lanes.append({'node_id': dep_id, 'reason': 'different_pinned_base'})
                continue
            raw_patch, sha, touched = _extract_sealed_patch(checkout, base_commit, receipt.get('head_tree'))
        except Exception as exc:
            skipped_lanes.append({'node_id': dep_id, 'reason': f'patch_extract_failed: {sanitize(str(exc))[:400]}'})
            continue
        if not raw_patch or not touched:
            skipped_lanes.append({'node_id': dep_id, 'reason': 'empty_patch'})
            continue
        overlap = seen_owned & set(touched)
        if overlap:
            skipped_lanes.append({'node_id': dep_id, 'reason': f'overlapping_paths: {sorted(overlap)}'})
            continue
        seen_owned.update(touched)
        if resolved_repo is None:
            resolved_repo = checkout
        if resolved_base is None:
            resolved_base = base_commit
        opt_in_env = _extract_patch_opt_in_env_flags(raw_patch)
        if opt_in_env:
            activated_env_flags[dep_id] = dict(opt_in_env)
        c_slots.append(SlotSpec(
            name=f'C_{dep_id}',
            dimension='C',
            owned_paths=touched,
            options=(
                SlotOption(name='stock'),
                SlotOption(
                    name=dep_id,
                    patch=raw_patch,
                    patch_sha256=sha,
                    env_flags=opt_in_env,
                    cdr_traits=(f'patch:{dep_id}',),
                ),
            ),
        ))

    supplied_compute = [slot for slot in sealed_slots if variant_matrix._slot_dimension(slot) == 'C']
    if supplied_compute:
        if c_slots:
            raise ValueError('Retained Compute options cannot replace verified upstream patches')
        if any(option.patch for slot in supplied_compute for option in slot.options) and resolved_repo is None:
            raise ValueError('Compute patches require a source repository for composition')
        c_slots.extend(supplied_compute)
    if not c_slots:
        c_slots.append(SlotSpec(name='C_base', dimension='C', owned_paths=(), options=(SlotOption(name='stock'),)))

    d_slot = data_slot if isinstance(data_slot, SlotSpec) else SlotSpec(
        name='D_data', dimension='D', owned_paths=(), options=(SlotOption(name='stock'),),
    )
    r_slot = runtime_slot if isinstance(runtime_slot, SlotSpec) else SlotSpec(
        name='R_runtime',
        dimension='R',
        owned_paths=(),
        options=(
            SlotOption(name='stock'),
            SlotOption(name='cuda_graph', env_flags={'GGML_CUDA_GRAPH_OPT': '1'}, cdr_traits=('cuda_graph',)),
            SlotOption(name='flash_attn', launch_flags={'-fa': 'on'}, cdr_traits=('flash_attn',)),
            SlotOption(
                name='graph_fa_ub512',
                launch_flags={'-fa': 'on', '-ub': '512'},
                env_flags={'GGML_CUDA_GRAPH_OPT': '1'},
                cdr_traits=('cuda_graph', 'flash_attn'),
            ),
        ),
    )
    dimensions = {dim: [slot for slot in sealed_slots if variant_matrix._slot_dimension(slot) == dim] for dim in 'DR'}
    all_slots = [*c_slots, *(dimensions['D'] or [d_slot]), *(dimensions['R'] or [r_slot])]

    from .scheduler import matrix_wave_options

    selection_options = selection_options or {}
    # Hydrate live tactics ledger/history, kernel profile, and residency flag from host/constraints.
    tactic_history = selection_options.get('tactic_history')
    if (tactic_history is None or tactics_ledger is None) and host is not None and hasattr(host, '_db'):
        from . import tactics_ledger as tactics_ledger_mod
        if tactic_history is None:
            try:
                tactic_history = tactics_ledger_mod.list_tactics(host, limit=None)
            except Exception:
                tactic_history = None
        if tactics_ledger is None:
            try:
                tactics_ledger = tactics_ledger_mod.matrix_negative_rules(host)
            except Exception:
                tactics_ledger = None

    kernel_profile = selection_options.get('kernel_profile')
    if kernel_profile is None and host is not None and hasattr(host, 'artifact_bytes'):
        try:
            from . import profile_measurements
            raw_kp = host.artifact_bytes(task_id, 'gui:kernel-profile.json')
            parsed_kp = json.loads(raw_kp)
            if isinstance(parsed_kp, dict):
                # Validate schema now, but pass the raw envelope dict to
                # cdr_pipeline -> variant_matrix.plan_dimensional_wave, which
                # calls profile_measurements.load_profile(kernel_profile) itself.
                profile_measurements.load_profile(parsed_kp)
                kernel_profile = parsed_kp
        except (NotFound, ValueError, TypeError, KeyError, OSError):
            kernel_profile = None

    wave_context = {}
    if host is not None and hasattr(host, 'artifact_bytes'):
        try:
            raw_wc = host.artifact_bytes(task_id, 'gui:wave-context.json')
            parsed_wc = json.loads(raw_wc)
            if isinstance(parsed_wc, dict):
                wave_context = parsed_wc
        except (NotFound, ValueError, TypeError, KeyError, OSError):
            wave_context = {}

    model_fully_resident = selection_options.get('model_fully_resident')
    if model_fully_resident is None and type(wave_context.get('model_fully_resident')) is bool:
        model_fully_resident = wave_context['model_fully_resident']
    if model_fully_resident is None and type(constraints.get('model_fully_resident')) is bool:
        model_fully_resident = constraints['model_fully_resident']

    raw_parent_tok_s = selection_options.get(
        'parent_tok_s',
        wave_context.get('parent_tok_s', constraints.get('parent_tok_s')),
    )
    parent_tok_s = (
        float(raw_parent_tok_s)
        if type(raw_parent_tok_s) in (int, float) and raw_parent_tok_s > 0
        else None
    )
    model_id = (
        selection_options.get('model_id')
        or wave_context.get('model_id')
        or constraints.get('model_id')
        or (source.get('model_id') if isinstance(source, dict) else None)
    )
    predictor_history = []
    for row in (tactic_history or ()):
        if not isinstance(row, dict):
            continue
        vals = row.get('values') if isinstance(row.get('values'), dict) else row
        if vals.get('target_profile') and vals['target_profile'] != target:
            continue
        if model_id and vals.get('model_id') and vals['model_id'] != model_id:
            continue
        predictor_history.append(vals)

    # 2. Actor + Checker via cdr_pipeline + official scheduler.select_cdr_wave.verify
    if predictor is None:
        from .perf_predictor import latest_calibration
        calibration = latest_calibration(host, target_profile=target) if host is not None else None
        roofline = DefaultRooflinePredictor()
        predictor = lambda c: roofline.score(
            c,
            target_profile=target,
            history=predictor_history,
            calibration=calibration,
            parent_tok_s=parent_tok_s,
        ).predicted_tok_s
    wave_options = matrix_wave_options(constraints, deliveries=budget)
    # A lane is a binary choice, not an axis width. Bound the scoring pool
    # before ranking when the campaign specifies a smaller Cartesian product.
    if isinstance(wave_options.get('dimension_shape'), dict) and matrix_prediction is None:
        from math import prod
        wave_options['cartesian_cap'] = min(4096, prod(wave_options['dimension_shape'].values()))
    if constraints.get('dimension_shape') == 'auto' and not constraints.get('fixed_axes'):
        wave_options['dimension_shape'] = 'auto'

    composed = {}
    rejected = {}
    if task_source:
        from .parallel import _register, worktree_root
        composition_root = worktree_root(host.home) / task_id
    else:
        composition_root = out_dir / 'composed-worktrees'
    composition_prefix = f'src-{uuid4().hex[:16]}'

    def compose_candidate(combo):
        from dataclasses import replace as _dc_replace
        key = cdr_pipeline.source_signature_digest(combo)
        try:
            variant_matrix._merge_fields(combo.selections, 'env_flags')
            variant_matrix._merge_fields(combo.selections, 'launch_flags')
        except ValueError as exc:
            rejected[tuple(sorted(combo.choices.items()))] = dict(stage='flags', reason=sanitize(str(exc))[:400])
            return False
        new_source = key not in composed
        cdr_pipeline.compose_unique_sources(resolved_repo, resolved_base, [combo], composition_root,
                                            composed=composed, prefix=composition_prefix)
        result = composed[key]
        if result.ok and new_source and result.worktree_dir:
            rt_file = Path(result.worktree_dir) / 'factory-bluezone-runtime.json'
            if rt_file.exists() or rt_file.is_symlink():
                try:
                    if rt_file.is_symlink() or not rt_file.is_file():
                        raise ValueError('Invalid Bluezone runtime settings file')
                    _validate_bluezone_runtime_json(rt_file.read_bytes())
                except (OSError, ValueError) as exc:
                    receipt = dict(stage='runtime_json', reason=sanitize(str(exc))[:400])
                    rejected[tuple(sorted(combo.choices.items()))] = receipt
                    composed[key] = _dc_replace(result, conflict_receipt=receipt)
                    import shutil
                    shutil.rmtree(result.worktree_dir, ignore_errors=True)
                    return False
        if result.ok and new_source and task_source:
            _register(host.home, result.worktree_dir, task_id, node['node_id'])
        if not result.ok:
            rejected[tuple(sorted(combo.choices.items()))] = result.conflict_receipt
            if new_source and result.worktree_dir:
                import shutil
                shutil.rmtree(result.worktree_dir, ignore_errors=True)
        return result.ok

    selected, report, heatmap = cdr_pipeline.run_cdr_selection(
        all_slots,
        wave_id=wave_id,
        target_profile=target,
        deliveries_budget=budget,
        **wave_options,
        base_commit=resolved_base,
        matrix_prediction=matrix_prediction,
        tactics_ledger=tactics_ledger,
        tactic_history=tactic_history,
        kernel_profile=kernel_profile,
        model_fully_resident=model_fully_resident,
        predictor=predictor,
        accept_combo=compose_candidate if resolved_repo is not None and resolved_base is not None
        and matrix_prediction is None else None,
    )
    verify_res = selector_cc.verify({
        'selected': [{'choices': dict(c.choices)} for c in selected],
        'max_combos': budget,
        'expected_anchor': selection_options.get('expected_anchor'),
    })
    if not verify_res.get('done'):
        raise ValueError(f"scheduler.select_cdr_wave.verify failed: {verify_res.get('checks')}")
    if matrix_prediction is not None and matrix_prediction.action in {'prepare', 'enroll'}:
        if matrix_prediction.preparation is None:
            raise ValueError('Matrix prediction requires a positive native planning budget')
        return {**matrix_prediction.preparation, 'cdr_report': report, 'verification': verify_res}

    # 3. Compile-once source composition
    composed_manifest: dict = {'unique_count': 0, 'total_combos': len(selected), 'sources': {},
                               'deliveries': [
                                   {'combo_id': row['combo_id'], 'choices': row['choices'],
                                    'source_key': row['source_key'],
                                    **({'prediction_candidate': row['prediction_candidate']}
                                       if 'prediction_candidate' in row else {})}
                                   for row in report['matrix']
                               ]}
    if resolved_repo is not None and resolved_base is not None:
        for row, combo in zip(composed_manifest['deliveries'], selected, strict=True):
            if not compose_candidate(combo):
                row['composition_error'] = rejected[tuple(sorted(combo.choices.items()))]
                continue
            row['env_flags'] = variant_matrix._merge_fields(combo.selections, 'env_flags')
            row['launch_flags'] = variant_matrix._merge_fields(combo.selections, 'launch_flags')
        selected_keys = {row['source_key'] for row in composed_manifest['deliveries'] if 'composition_error' not in row}
        composed_manifest['unique_count'] = len(selected_keys)
        for skey, res in composed.items():
            composed_manifest['sources'][skey] = {
                'ok': res.ok,
                'worktree_dir': str(res.worktree_dir),
                'base_commit': res.base_commit,
                'tree': res.tree,
                'commit': res.commit,
                'variant_id': res.variant_id,
                'conflict_receipt': res.conflict_receipt,
            }

    report['skipped_lanes'] = skipped_lanes
    report['activated_env_flags'] = activated_env_flags
    report['predictor_context'] = {
        'tactic_history_count': len(tactic_history or ()),
        'tactics_rules_count': len(tactics_ledger or ()),
        'has_kernel_profile': kernel_profile is not None,
        'model_fully_resident': model_fully_resident,
    }
    report['composition_rejections'] = [dict(choices=dict(choices), conflict=conflict)
                                        for choices, conflict in rejected.items()]
    report_path, heatmap_path = cdr_pipeline.write_cdr_artifacts(out_dir, report, heatmap)
    manifest_path = out_dir / 'cdr-composed-manifest.json'
    manifest_path.write_text(json.dumps(composed_manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    result = {
        'mode': 'direct_combine_cdr',
        'node_id': node.get('node_id', 'combine_cdr'),
        'wave_id': wave_id,
        'selected_count': len(selected),
        'unique_builds': (composed_manifest['unique_count'] if resolved_repo is not None and resolved_base is not None
                          else report['funnel']['unique_source_builds']),
        'patch_count': sum(1 for s in all_slots for o in s.options if o.patch),
        'raw_total': report['funnel']['raw_total'],
        'skipped_lanes': skipped_lanes,
        'checks': verify_res.get('checks') or [],
        'report_path': str(report_path),
        'heatmap_path': str(heatmap_path),
        'manifest_path': str(manifest_path),
        **({'prediction_digest': report['prediction']['decision_digest']} if 'prediction' in report else {}),
    }
    if host is not None and hasattr(host, 'put_artifact'):
        if matrix_prediction is not None or sealed_slots or task_source:
            artifacts = {}
            for kind, path in [('report', report_path), ('heatmap', heatmap_path), ('manifest', manifest_path)]:
                detail_id = f'{artifact_id}:{kind}'
                stored = host.put_artifact(task_id, detail_id, path, 'application/json', None)
                artifacts[kind] = {'id': detail_id, 'sha256': stored['sha256']}
            result['artifacts'] = artifacts
        host.put_artifact(
            task_id, artifact_id,
            json.dumps(result, sort_keys=True).encode('utf-8'),
            'application/json', None,
        )
    return _maybe_complete_direct_combine_cdr(
        host, task_id, node, result, matrix_prediction=matrix_prediction,
    )


def bind_direct_matrix_prediction(host, task_id, node_id, *, context, slots=(), selection=None):
    """Pin matrix inputs and optional ``builds`` by admitted downstream Builder node.

    Each build binding supplies the exact selected ``combo_id`` and the normal
    Builder ``request``. The binding itself grants no build or Lab authority.
    """
    from .scheduler import _host_records, host_record

    from contextlib import nullcontext

    binding = {'node_id': node_id, 'context': context, 'slots': list(slots), 'selection': selection or {}}
    transaction = host._transaction if hasattr(host, '_transaction') else nullcontext
    with transaction():
        existing = [row for _, row, _ in _host_records(host, task_id, 'direct_matrix_prediction')
                    if row.get('node_id') == node_id]
        if existing:
            if existing != [binding]:
                raise ValueError('Direct matrix prediction is already bound to different inputs')
            return
        host_record(host, task_id, 'direct_matrix_prediction', binding, by='host',
                    module='scheduler_direct', limitations='Planning inputs; does not authorize Lab submissions.')


def _direct_matrix_options(host, task_id, node):
    from .scheduler import _host_records

    if not hasattr(host, '_db'):
        return {}
    records = [row for _, row, _ in _host_records(host, task_id, 'direct_matrix_prediction')
               if row.get('node_id') == node.get('node_id')]
    if not records:
        return {}
    if len(records) != 1:
        raise ValueError('Direct matrix prediction requires one frozen host binding')
    from .ccs.cdr_wave_selector.run import _parse_slots
    from .matrix_prediction import MatrixPrediction
    record = records[0]
    options = record['selection']
    return {'matrix_prediction': MatrixPrediction(record['context']) if record['context'] is not None else None,
            'sealed_slots': _parse_slots(record['slots']), 'selection_options': options,
            'base_ref': options.get('base_commit'), 'tactics_ledger': options.get('tactics_rules')}


def _try_direct_matrix_build(host, task_id, node):
    """Hand a host-pinned matrix row to an already admitted Builder node."""
    import json
    from .scheduler import _host_records
    from .store import NotFound
    from .taskgraph import plan_get
    from .variant_matrix import CompositionResult

    if not node.get('final_contract'):
        return None
    parents = set(node.get('depends_on') or ())
    matches = [(record['node_id'], spec) for _, record, _ in _host_records(host, task_id, 'direct_matrix_prediction')
               if record['node_id'] in parents
               if (spec := record['selection'].get('builds', {}).get(node['node_id'])) is not None]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError('Matrix build requires one host-pinned selection')
    parent_id, spec = matches[0]
    parent = next(row for row in plan_get(host, task_id)['nodes'] if row['node_id'] == parent_id)
    if parent['state'] != 'done':
        return None
    try:
        manifest = json.loads(host.artifact_bytes(task_id, f'{_cdr_artifact_id(parent)}:manifest'))
    except NotFound:
        return None
    row = next((row for row in manifest['deliveries'] if row['combo_id'] == spec['combo_id']), None)
    if row is None or 'composition_error' in row:
        return None
    source = manifest['sources'][row['source_key']]
    if not source['ok']:
        return None
    result = CompositionResult(source['variant_id'], Path(source['worktree_dir']), source['base_commit'],
                               row['env_flags'], row['launch_flags'], row['choices'], source['commit'], source['tree'])
    attempt = enqueue_matrix_build(host, task_id, node['node_id'], spec['request'], result, idem_key=result.variant_id)
    return dict(mode='direct_matrix_build', node_id=node['node_id'], attempt_id=attempt['attempt_id'],
                combo_id=row['combo_id'], source_key=row['source_key'])


def is_direct_cdr_node(node):
    return (
        node.get('kind') == 'merge' and (
            node.get('node_id') == 'combine_cdr'
            or 'scheduler.select_cdr_wave' in (node.get('capsules') or ())
        )
        or node.get('kind') == 'integrate'
        and node.get('capability') == 'scheduler.select_cdr_wave.select_wave'
    )


def execute_direct_node(host, task_id, node, *, manager=None):
    """Run any eligible non-agent node deterministically in host Python (0 LLM turns)."""
    if node.get('kind') == 'inspect':
        return try_direct_reuse_inspect(host, task_id, node)
    if is_direct_cdr_node(node):
        return try_direct_combine_cdr(host, task_id, node, **_direct_matrix_options(host, task_id, node))
    if node.get('kind') == 'build':
        from .store import FactoryError
        try:
            return _try_direct_matrix_build(host, task_id, node)
        except (FactoryError, OSError, ValueError) as exc:
            from .redact import sanitize
            from .scheduler import host_record

            host_record(host, task_id, 'direct_matrix_build_failure',
                        dict(node_id=node['node_id'], final_contract=node.get('final_contract'),
                             reason=sanitize(str(exc))[:400]), by='controller', module=__name__,
                        limitations='The native Builder refused the bound matrix source; the actor may recover.')
            return None
    if node.get('kind') == 'deliver':
        from .lab_compiled_delivery import predecessor_attempts
        from .lab_manager import custody_delivery, custody_receipt

        attempts = predecessor_attempts(host, task_id, node['node_id'])
        if not attempts:
            return try_direct_source_deliver(host, task_id, node, manager=manager)
        task = host.get_task(task_id)
        if (node.get('state') in {'proposed', 'ready', 'running'}
                and custody_delivery(task, node) and not custody_receipt(host, task, node)):
            return _deliver_compiled(host, task, node, attempts, manager)
    return None


def build_agent_context(host, task, node, final=None):
    """Build compact, high-signal context for coding/research agents (better utilization, less waste).

    Surfaces:
    - callable_tools: actor-callable tools on bound CCs (e.g. locate_hooks, local_patch_check, verify_change)
    - prior_lessons: recent cross-run lab outcomes & stable failures so agents never repeat dead ends
    - branch_role: explicit hypothesis/differentiation for multi-delivery concurrent branches
    """
    from .controller import read_tasks
    from .redact import sanitize
    from .scheduler import catalog
    from .tactics_ledger import list_tactics
    known = catalog(store=host, task_id=task.get('task_id'))
    callable_tools = {}
    for entry in (final or {}).get('ccs') or ():
        cc_id = entry.get('cc')
        info = known.get(cc_id) or {}
        roles = info.get('capability_roles') or {}
        actor_caps = sorted(cap for cap, aud in roles.items() if aud in {'actor', 'both'})
        if actor_caps:
            callable_tools[cc_id] = actor_caps

    cur_tid = task.get('task_id')
    try:
        allowed_tasks = set(read_tasks(task))
    except ValueError:
        allowed_tasks = set()
    if cur_tid:
        allowed_tasks.add(cur_tid)
    if hasattr(host, 'readable'):
        scoped_allowed = set(host.readable)
        if getattr(host, 'task_id', None):
            scoped_allowed.add(host.task_id)
        allowed_tasks &= scoped_allowed
    ordered_allowed = sorted(allowed_tasks)

    prior_lessons = []
    try:
        db = getattr(host, '_store', host)._db
        rows = []
        if ordered_allowed:
            placeholders = ','.join('?' for _ in ordered_allowed)
            rows = db.execute(
                f'SELECT kind, task_id, node_id, state, metadata FROM reuse_index '
                f'WHERE task_id IN ({placeholders}) AND state IN (?, ?) ORDER BY created DESC LIMIT 8',
                (*ordered_allowed, 'succeeded', 'stable_failure'),
            ).fetchall()
        import json
        for row in rows:
            meta = json.loads(row['metadata']) if row['metadata'] else {}
            prior_lessons.append(dict(
                kind=row['kind'], task_id=row['task_id'], node_id=row['node_id'],
                state=row['state'],
                reason=meta.get('reason') or meta.get('summary') or meta.get('cause') or meta.get('error'),
                owner=meta.get('owner'),
            ))
    except Exception:
        pass

    from .node_contract import node_review
    context = dict(
        callable_tools=callable_tools,
        prior_lessons=prior_lessons[:5],
        tactics_lessons=[
            dict(tactic_id=row.get('tactic_id'), outcome=row.get('outcome'),
                 lesson=sanitize(str(row.get('lesson') or row.get('hypothesis') or ''))[:500],
                 obs_id=row.get('obs_id'))
            for row in list_tactics(host, task_ids=ordered_allowed, limit=5)
        ],
        branch=(node['branch'].get('hypothesis') if isinstance(node.get('branch'), dict) else node.get('branch')),
        branch_id=node.get('node_id'),
        branch_objective=node.get('objective') or node.get('title'),
        deterministic_verify=bool(final and not node_review(final)),
    )

    if is_direct_cdr_node(node):
        from .store import NotFound
        artifact_id = _cdr_artifact_id(node)
        try:
            host.read_artifact(cur_tid, artifact_id)
        except NotFound:
            pass
        else:
            context['cdr_selection_artifact'] = artifact_id

    if node.get('kind') == 'deliver' and task.get('task_id'):
        from .scheduler import _host_records

        for obs_id, failure, _ in reversed(_host_records(host, task['task_id'], 'direct_delivery_failure')):
            if (failure['node_id'], failure['final_contract'], failure['generation']) == (
                    node.get('node_id'), node.get('final_contract'), node.get('checks_after')):
                context['direct_delivery_failure'] = dict(failure, obs_id=obs_id)
                break
    return context
