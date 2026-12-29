"""Validate candidate identity and execution shape before staging or leasing."""

import hashlib
import re

from .lab_mailbox import MailboxError, SHA256, canonical


class SubmissionError(MailboxError):
    def __init__(self, code, reason):
        self.code = code
        self.status = 409 if code == 'idempotency_conflict' else 400
        super().__init__(f'{code}: {reason}')


def conflict():
    return SubmissionError('idempotency_conflict', 'Lab request id or key already names a different package')


def _arms_error():
    return SubmissionError('invalid_arm_count', 'Expected one candidate or one sealed baseline/candidate comparison')


def candidate_key(origin, head_tree, runtime):
    """The Scheduler and receiver use the same canonical identity for a wave candidate."""
    if (not isinstance(origin, dict)
            or not all(isinstance(origin.get(k), str) and origin[k].strip()
                       for k in ('campaign_id', 'wave_id', 'combo_id'))
            or not isinstance(head_tree, str) or not re.fullmatch('[a-f0-9]{40}', head_tree)):
        raise SubmissionError('invalid_candidate_identity', 'Expected campaign, wave, combo and Git head tree')
    from .bluezone_screen import launch
    try:
        launch(runtime)
        encoded = canonical(runtime)
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError) as exc:
        raise SubmissionError('invalid_runtime_schema', 'Invalid candidate runtime') from exc
    seed = origin['wave_id'] + origin['combo_id'] + head_tree + encoded
    return hashlib.sha256(seed.encode()).hexdigest()[:32]


def _compiled_pair(package, arms, tests):
    """Match the adapter's two ordered test arms to both sealed launch identities."""
    release = package.get('release', {}).get('document', {})
    launches = release.get('launch', {}).get('arms', {})
    if not tests or len(arms) != 2 or set(launches) != set(arms):
        raise _arms_error()
    task = package['lab_task']
    comparison = task.get('extensions', {}).get('factory.wave-comparison')
    subjects = package['subjects']
    contract = package['contract']['document']
    if comparison is not None:
        # The adapter uses this pin (not a subject label) to select stock.
        # Without it the candidate executable would be launched twice.
        stock = comparison['baseline']
        base = stock['id']
        candidate = tests[0]['compare']['candidate']
        pair = dict(base=base, candidate=candidate)
        stock_sha = stock['executable_sha256']
        if (not SHA256.fullmatch(stock_sha)
                or subjects[arms[base]['subject']]['identity']['id'] != 'sha256:' + stock_sha
                or any(t.get('compare') != pair or t.get('arms') != [base, candidate] for t in tests)):
            raise _arms_error()
    else:
        # The pinned Stage 1 correctness screen has per-check arm subsets.
        from .lab_manager import paired_stock_arm
        base = paired_stock_arm(contract, task, subjects)
        if base is None or not all(t.get('arms') and set(t['arms']) <= set(arms) for t in tests):
            raise _arms_error()
        candidate, = set(arms) - {base}
        stock_sha = subjects[arms[base]['subject']]['identity']['id'].removeprefix('sha256:')
    executable = release['engine']['executable']['sha256']
    roles = {a['id']: a['role'] for a in contract.get('arms', [])}
    if (base == candidate or {base, candidate} != set(arms)
            or roles.get(base, 'baseline') != 'baseline' or roles.get(candidate, 'candidate') != 'candidate'
            or arms[base].get('role', 'baseline') != 'baseline'
            or arms[candidate].get('role', 'candidate') != 'candidate'
            or arms[candidate]['subject'] not in subjects or arms[base]['subject'] == arms[candidate]['subject']
            or not SHA256.fullmatch(executable) or stock_sha == executable):
        raise _arms_error()
    return candidate


def _candidate(package, task, *, for_wave):
    arms = task.get('arms')
    if not isinstance(arms, dict) or not arms or not all(isinstance(a, dict) for a in arms.values()):
        raise _arms_error()
    if 'runtime' in task or any('runtime' in arm for arm in arms.values()):
        raise SubmissionError('invalid_runtime_schema', 'Use the sealed candidate runtime')
    subjects = package.get('subjects', {})
    contract = package.get('contract', {}).get('document', {})
    sources = {name for name, sub in subjects.items()
               if sub.get('payload', {}).get('format') == 'source-bundle'}
    extensions = task.get('extensions', {})
    tests = task.get('tests', [])
    compiled = 'factory.lab-package-v2' in extensions or package.get('origin', {}).get('v2_request_id')
    spark = 'spark.agent-v1' in extensions
    if sources:
        # An OCI delivery can include source purely for release provenance.
        # Use the exact same route decision as the native command adapter.
        from .lab_source_models import SourceModelError, native_source_subject
        try:
            native = native_source_subject(package)
        except SourceModelError as exc:
            raise _arms_error() from exc
    else:
        native = None
    if native or spark:
        if compiled or 'factory.wave-comparison' in extensions or len(arms) != 1 or (native and sources != {native}):
            raise _arms_error()
        if spark:
            # The Spark bridge indexes the list and resolves its sole ID against task arms.
            plan = extensions['spark.agent-v1']
            planned = plan.get('arms') if isinstance(plan, dict) else None
            if (not isinstance(planned, list) or len(planned) != 1 or not isinstance(planned[0], dict)
                    or planned[0].get('id') != next(iter(arms))):
                raise _arms_error()
    elif 'factory.wave-comparison' in extensions or (compiled and len(arms) != 1):
        if not compiled:
            raise _arms_error()
        return _compiled_pair(package, arms, tests)
    elif compiled:
        if set(package['release']['document']['launch']['arms']) != set(arms):
            raise _arms_error()
    elif len(arms) > 1:
        # The local #420 wave is a report over retained custody references.
        # It never transfers or executes source bundles via CommandAdapter.
        wave = contract.get('extensions', {}).get('factory.bluezone-wave') or {}
        if (SHA256.fullmatch(wave.get('handoff_sha256', '')) and set(arms) == set(subjects)
                and subjects.get('stock', {}).get('kind') == 'stock'
                and all(a.get('subject') == name for name, a in arms.items())
                and all(s.get('transfer', 'none') == 'none' and 'payload' not in s for s in subjects.values())):
            return None
        # Legacy manual comparisons have no compiled launch, but still only one candidate.
        if len(arms) != 2 or 'idempotency_key' in package:
            raise _arms_error()
        roles = {a['id']: a['role'] for a in contract.get('arms', []) if isinstance(a, dict)}
        if (roles and sum(roles.get(a) == 'baseline' for a in arms) != 1
                or not roles and package.get('contract', {}).get('format') != 1
                and sum(a.get('role') == 'baseline' for a in arms.values()) != 1):
            raise _arms_error()
        return None
    arm = next(iter(arms))
    if any('compare' in test or test.get('arms', [arm]) != [arm] for test in tests):
        raise _arms_error()
    if native and not for_wave:
        # Wave requests decode the arm when binding the replay key. Direct
        # native requests have no such key, so validate the same inputs here.
        _arm_runtime(arms[arm])
    return arm


def _arm_runtime(arm):
    from .bluezone_screen import arm_runtime
    try:
        return arm_runtime(arm)
    except (ValueError, TypeError, AttributeError) as exc:
        raise SubmissionError('invalid_runtime_schema', 'Invalid arm runtime') from exc


def _wave_inputs(package, arm):
    subject = package['subjects'][arm['subject']]
    runtime = _arm_runtime(arm)
    tree = subject.get('identity', {}).get('head_tree')
    if subject.get('payload', {}).get('head_tree', tree) != tree:
        raise SubmissionError('invalid_candidate_identity', 'Source payload differs from the candidate tree')
    return tree, runtime


def bind_candidate(package, origin):
    """Called by LabManager.compose before sealing a Scheduler wave delivery."""
    if not isinstance(origin, dict) or set(origin) != {'campaign_id', 'wave_id', 'combo_id'}:
        raise SubmissionError('invalid_candidate_identity', 'Expected only campaign_id, wave_id and combo_id')
    task = package['lab_task']
    arm = _candidate(package, task, for_wave=True)
    if arm is None:
        raise _arms_error()
    tree, runtime = _wave_inputs(package, task['arms'][arm])
    package['idempotency_key'] = candidate_key(origin, tree, runtime)
    package['origin'].update(origin)
    package['runtime'] = runtime


def validate_submission(package):
    """Accept legacy transport metadata, validate executable tasks and bind wave replay."""
    if not isinstance(package, dict):
        raise _arms_error()
    task = package.get('lab_task', {})
    origin = package.get('origin', {})
    if not isinstance(task, dict) or not isinstance(origin, dict):
        raise _arms_error()
    wave = bool({'campaign_id', 'wave_id', 'combo_id'} & origin.keys() or {'runtime', 'idempotency_key'} & package.keys())
    if ('arms' not in task and not wave and task.get('schema') != 'factory.lab-task/1'
            and not (package.get('schema') == 'factory.lab-package/1' and ('subjects' in package or task))):
        return None  # Opaque attachments and v2 custody records are not executable v1 tasks.
    try:
        if (not wave and task.get('arms') == {} and package.get('subjects') == {}
                and not task.get('subjects') and not package.get('contract', {}).get('document')
                and not (package.get('release', {}).get('document', {}).get('engine') or task.get('tests'))):
            return None  # Non-executable pack staging and historical mailbox metadata.
        arm = _candidate(package, task, for_wave=wave)
        if not wave:
            return None
        tree, runtime = _wave_inputs(package, task['arms'][arm])
    except (AttributeError, KeyError, TypeError, IndexError) as exc:
        raise _arms_error() from exc
    key = candidate_key(origin, tree, package.get('runtime'))
    if canonical(package['runtime']) != canonical(runtime):
        raise SubmissionError('invalid_runtime_schema', 'Runtime differs from the sealed candidate arm')
    if key != package.get('idempotency_key'):
        raise SubmissionError('invalid_candidate_identity', 'Candidate key differs from its sealed inputs')
    return key
