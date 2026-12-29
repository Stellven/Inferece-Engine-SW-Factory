"""History of managed wave attempts. Receipts are descriptive, never recovery instructions."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import uuid

from .contract import atomic_json
from .redact import sanitize


STAGES = ('setup', 'source', 'intent', 'planner', 'factory', 'lab_queued', 'lab', 'worker')
ATTEMPT_STATUSES = ('running', 'awaiting_lifecycle', 'paused', 'completed', 'failed', 'abandoned', 'superseded', 'incomplete')
STAGE_STATUSES = ('running', 'succeeded', 'failed', 'rejected', 'awaiting_cc')
DELIVERY_FIELDS = ('requested_deliveries', 'actual_deliveries', 'unsettled_batches', 'batch_failures')
_REMEDIES = {
    'source_clone_failed': 'Source clone failed. Check access to the pinned revision and source mirror.',
    'invalid_path_input': 'Setup received a list where a single path was required. Check the wave inputs.',
    'intent_failed': 'Intent compilation failed. Check the target and input requirements.',
    'intent_rejected': 'Intent was rejected. Check the submitted requirements.',
    'intent_clarification_required': 'Intent Compiler required clarification: prompt wording or selected quant/pack conflicts with the target profile. Align prompt with the selected Model/Quant (or leave Advanced Quant on Auto) and retry.',
    'intent_ontology_not_ready': 'Intent Compiler target spec or ontology is not ready on this worker. Check the target profile and workspace ontology directory.',
    'planner_rejected': 'Planner rejected the plan. Check the graph requirements and delivery budget.',
    'planner_failed': 'Planning failed. Check the retained Planner status and proof setup.',
    'planner_awaiting_cc': 'Planner awaiting missing capability capsules',
    'planner_java_unavailable': 'Check the worker Java runtime and FACTORY_JAVA.',
    'planner_tlc_unavailable': 'Check FACTORY_TLA2TOOLS and the worker temporary directory.',
    'model_endpoint_unavailable': 'Configure FACTORY_AGENT_OPENAI_BASE_URL for the worker.',
    'reviewer_model_unavailable': 'Configure FACTORY_REVIEW_MODEL and FACTORY_REVIEW_OPENAI_BASE_URL for the shared Factory reviewer.',
    'model_bridge_quota_depleted': 'Model bridge reported quota depletion or TURN_FAILED. Replenish credits or switch the active model route.',
    'model_api_bad_request': 'Model endpoint rejected the request (HTTP 400). Verify the configured model name and context size match the active OpenAI-compatible server.',
    'model_api_auth_failed': 'Model endpoint rejected authentication (HTTP 401/403). Check FACTORY_AGENT_API_KEY / API key file.',
    'model_api_unreachable': 'Model endpoint could not be reached or timed out (HTTP 502/503/504 or connection error). Verify the model server is running and reachable.',
    'model_file_missing': 'Pinned GGUF model file is missing on the worker. Check FACTORY_BLUEZONE_MODEL or register a local GGUF.',
    'stock_binary_missing': 'Stock inference binary is missing on the worker. Check FACTORY_BLUEZONE_STOCK_BINARY.',
    'gpu_lock_unavailable': 'Worker GPU lock is busy or FACTORY_GPU_LOCK_DIR is not provisioned. Wait for active GPU runs to finish or provision locks.',
    'lab_mailbox_unavailable': 'Lab mailbox could not be reached. Check FACTORY_LAB_MAILBOX and Lab Manager status.',
    'lab_build_failed': 'No admitted candidate built successfully. Check the Lab build receipts before retrying.',
    'lab_pair_incomplete': 'No paired candidate measurements were returned. Check both device receipts and GPU availability.',
    'iteration_exhausted': 'Scheduler stopped with iteration_exhausted. Check the paused node and its budget.',
    'incomplete_delivery': 'Factory did not finish all requested deliveries. Check the failed batches before retrying.',
    'scheduler_replan': 'Scheduler paused for replanning. Review the revised plan and source scope before retrying.',
    'malformed_tool_call': 'The model returned invalid tool-call JSON. Check the argument size and escaping.',
    'model_bridge_unavailable': 'The model request failed. Check model availability before retrying.',
    'report_mismatch': 'Lab report does not match the submitted campaign',
    'worker_exited': 'The worker stopped without a wave result. Check the last recorded stage.',
    'worker_timeout': 'The worker exceeded its execution budget. Check the last recorded stage.',
    'invalid_result': 'Wave evidence could not be verified. Check the request, result and leaderboard.',
    'superseded': 'A different attempt now owns this wave.',
    'history_unavailable': 'Campaign history could not be saved. Check storage and permissions.',
}


def diagnostic(code, stage, exit_code=None):
    """Use a fixed vocabulary even for messages read back from an external worker."""
    row = dict(stage=stage if stage in STAGES else 'worker', error_id=code,
               reason=_REMEDIES.get(code, 'Unclassified wave error. Use the attempt and error IDs to investigate.'))
    if type(exit_code) is int and -255 <= exit_code <= 255:
        row['exit_code'] = exit_code
    return row


def model_bridge_failed(error, *, stage) -> bool:
    text = error.lower() if isinstance(error, str) else ''
    # Intent and Planner record bridge outages as transport failures. The Scheduler
    # uses that same classification for an unreachable model endpoint.
    return ('model bridge retries exhausted' in text or 'model bridge unavailable after' in text
            or (stage in ('intent', 'planner') and 'model_transport_failed' in text))


def failure_details(error: str, *, stage='worker', exit_code=None) -> dict:
    """Classify legacy worker errors without copying exception text, argv or paths."""
    text = str(error).lower()
    if text == _REMEDIES['report_mismatch'].lower():
        return diagnostic('report_mismatch', 'lab')
    if text.startswith('scheduler did not settle ') and 'iteration_exhausted' in text:
        return diagnostic('iteration_exhausted', 'factory')
    if text.startswith('scheduler did not settle ') and re.search(r': replan (?:request )?[0-9a-f]{32}:', text):
        return diagnostic('scheduler_replan', 'factory')
    if 'invalid tool-call json' in text or 'failed to parse tool call arguments as json' in text:
        # A provider can quote an earlier 500 in a 400 or 503 response. Keep the outer status.
        status = re.search(r'\b(?:error code:|http)\s*(\d{3})\b', text)
        if not status or status[1] == '500':
            return diagnostic('malformed_tool_call', 'factory' if text.startswith('scheduler did not settle ') else stage)
    if model_bridge_failed(text, stage=stage):
        return diagnostic('model_bridge_unavailable', 'factory' if text.startswith('scheduler did not settle ') else stage)
    if 'clone' in text and ('git' in text or 'source' in text):
        code = re.search(r'(?:exit(?:ed)?(?: (?:code|status))?|returned non-zero exit status|returncode)\s*[=:]?\s*(\d{1,3})\b', text)
        return diagnostic('source_clone_failed', 'source', int(code[1]) if code else exit_code)
    if 'list' in text and ('pathlike' in text or 'expected a path' in text):
        return diagnostic('invalid_path_input', 'setup')
    for setting, code in (('factory_tla2tools', 'planner_tlc_unavailable'), ('factory_java', 'planner_java_unavailable'),
                          ('factory_agent_openai_base_url', 'model_endpoint_unavailable'),
                          ('factory_review_model', 'reviewer_model_unavailable'),
                          ('factory_review_openai_base_url', 'reviewer_model_unavailable'),
                          ('factory_bluezone_model', 'model_file_missing'),
                          ('factory_bluezone_stock_binary', 'stock_binary_missing'),
                          ('factory_gpu_lock_dir', 'gpu_lock_unavailable'),
                          ('factory_lab_mailbox', 'lab_mailbox_unavailable')):
        if setting in text:
            return diagnostic(code, 'planner' if stage == 'planner' else 'setup')
    if 'clarification_required' in text or 'clarification is required' in text or 'mismatches target' in text:
        return diagnostic('intent_clarification_required', 'intent', exit_code)
    if 'ontology not ready' in text or 'not found in workspace' in text:
        return diagnostic('intent_ontology_not_ready', 'intent', exit_code)
    if 'no staged local gguf' in text:
        return diagnostic('model_file_missing', 'setup', exit_code)
    if 'already reserved' in text or 'provisioned lock' in text:
        return diagnostic('gpu_lock_unavailable', stage if stage in STAGES else 'setup', exit_code)
    if 'no admitted candidate built successfully' in text:
        return diagnostic('lab_build_failed', 'lab', exit_code)
    if 'no paired candidate measurements' in text:
        return diagnostic('lab_pair_incomplete', 'lab', exit_code)
    if ('bluezone report collection pending' in text or 'bluezone http requires separate' in text
            or 'factory_bluezone_lab_mailbox' in text):
        return diagnostic('lab_mailbox_unavailable', 'lab', exit_code)
    if 'turn_failed' in text or 'quota' in text or 'insufficient_quota' in text or 'credit' in text:
        return diagnostic('model_bridge_quota_depleted', stage if stage in STAGES else 'worker', exit_code)
    if ('badrequesterror' in text or 'error code: 400' in text or 'invalid_completion_request' in text
            or 'exceeds the available context size' in text or 'context_length_exceeded' in text):
        return diagnostic('model_api_bad_request', stage if stage in STAGES else 'worker', exit_code)
    if 'authenticationerror' in text or 'error code: 401' in text or 'error code: 403' in text:
        return diagnostic('model_api_auth_failed', stage if stage in STAGES else 'worker', exit_code)
    if ('apiconnectionerror' in text or 'apitimeouterror' in text or 'readtimeout' in text
            or 'connecterror' in text or 'error code: 502' in text or 'error code: 503' in text
            or 'error code: 504' in text or 'bad gateway' in text or 'model_transport_failed' in text):
        return diagnostic('model_api_unreachable', stage if stage in STAGES else 'worker', exit_code)
    if 'lab mailbox' in text or ('19225' in text and 'refused' in text):
        return diagnostic('lab_mailbox_unavailable', 'lab', exit_code)
    for name in ('planner', 'intent'):
        if text.startswith(name) or stage == name:
            if 'reject' in text or 'unrealizable_requirement' in text:
                return diagnostic(name + '_rejected', name)
            if 'fail' in text:
                return diagnostic(name + '_failed', name)
    identity = hashlib.sha256(str(error).encode('utf-8', errors='replace')).hexdigest()[:16]
    return diagnostic('unclassified-' + identity, stage, exit_code)


def _known(code):
    return isinstance(code, str) and (code in _REMEDIES or re.fullmatch('unclassified-[0-9a-f]{16}', code))


def delivery_progress(result, wave, requested):
    """Only publish bounded counts, scoped batch IDs and known reasons from a worker."""
    if not any(key in result for key in DELIVERY_FIELDS):
        return {}  # Legacy workers have no batch accounting.
    actual = result.get('actual_deliveries')
    unsettled = result.get('unsettled_batches', [])
    failures = result.get('batch_failures', [])
    batch = re.compile(re.escape(wave) + r'-batch[1-9][0-9]{0,3}')
    if (type(result.get('requested_deliveries')) is not int or result['requested_deliveries'] != requested
            or type(actual) is not int or not 0 <= actual <= requested
            or not isinstance(unsettled, list) or len(unsettled) > requested
            or any(not isinstance(item, str) or not batch.fullmatch(item) for item in unsettled)
            or not isinstance(failures, list) or len(failures) > 2 * requested):
        raise WaveAttemptError(diagnostic('invalid_result', 'worker'), 'incomplete')
    rows = []
    reasons = {'planner': ('model_call_failed', 'rounds_exhausted', 'tlc_timeout'),
               'scheduler': ('unsettled', 'partial', 'short', 'skipped')}
    for row in failures:
        if (not isinstance(row, dict) or not isinstance(row.get('batch_id'), str)
                or not batch.fullmatch(row['batch_id']) or not isinstance(row.get('phase'), str)
                or row.get('reason') not in reasons.get(row['phase'], ())):
            raise WaveAttemptError(diagnostic('invalid_result', 'worker'), 'incomplete')
        rows.append({key: row[key] for key in ('batch_id', 'phase', 'reason')})
    if not unsettled:
        unsettled = [row['batch_id'] for row in rows if row['reason'] == 'unsettled']
    return dict(requested_deliveries=requested, actual_deliveries=actual, unsettled_batches=unsettled,
                batch_failures=rows)


def incomplete_delivery(progress):
    if not progress:
        return False
    return (progress['actual_deliveries'] != progress['requested_deliveries']
            or bool(progress['unsettled_batches'])
            or any(row['phase'] == 'scheduler' for row in progress['batch_failures']))


class WaveAttemptError(RuntimeError):
    """A safe worker diagnostic, including whether a terminal result was actually observed."""

    def __init__(self, details, status='failed', *, progress=None):
        super().__init__(details['reason'])
        self.details = dict(details, status=status, terminal=status == 'failed')
        self.progress = progress or {}


def exception_details(exc):
    if isinstance(exc, WaveAttemptError):
        return exc.details
    if isinstance(exc.__cause__, WaveAttemptError):
        return exc.__cause__.details
    # A launch or certification exception alone does not prove the worker's outcome.
    return dict(failure_details(str(exc), stage='setup'), status='incomplete', terminal=False)


def record_exception(campaign, exc, when):
    details = exception_details(exc)
    attempts = campaign.get('wave_attempts')
    if attempts and attempts[-1]['status'] == 'running':
        attempts[-1].update(details, finished_at=when)
    return details['reason']


def worker_failure(result, directory, code, *, progress=None):
    from .gui_wave_archives import stage_evidence

    if not result:
        evidence = stage_evidence(directory)
        return WaveAttemptError({**diagnostic('worker_exited', evidence['stage'], code), **evidence}, 'abandoned')
    if result.get('status') != 'failed' or result.get('terminal', True) is not True:
        return WaveAttemptError(diagnostic('invalid_result', 'worker', code), 'incomplete')
    return WaveAttemptError(failed_result(result), progress=progress)


def failed_result(result):
    stage = result.get('stage', 'worker')
    if _known(result.get('error_id')):
        details = diagnostic(result['error_id'], stage, result.get('exit_code'))
    else:
        details = failure_details(result.get('error') or 'worker failed', stage=stage, exit_code=result.get('exit_code'))
    raw_stage_status = result.get('stage_status')
    details['stage_status'] = raw_stage_status if raw_stage_status in STAGE_STATUSES else 'failed'
    return details


def begin(campaign, iteration):
    """Allocate once before dispatch. Do not reuse an earlier attempt's winning or failed result."""
    attempts = campaign.setdefault('wave_attempts', [])
    for old in attempts:
        if old['iteration'] == iteration['iteration'] and old['status'] == 'running':
            old.update(diagnostic('superseded', old['stage']), status='superseded', finished_at=iteration['started_at'])
    row = dict(attempt_id='attempt-' + uuid.uuid4().hex, campaign_id=campaign['campaign_id'],
               wave_id=iteration['wave_id'], iteration=iteration['iteration'], started_at=iteration['started_at'],
               source='recorded', status='running', stage='setup', terminal=False)
    attempts.append(row)
    return row


def wave_spec(camp, idx, parent_token, resolved_parent):
    """Build the same worker inputs for dispatch and for pre-release validation."""
    dimensions = camp.get('dimension_schedule')
    deliveries = camp.get('deliveries_schedule')
    return {
        'iteration': idx,
        'iterations_k': camp['iterations_k'],
        'prompt': camp['prompt'],
        'target_profile': camp['target_profile'],
        'dimension_shape': dimensions[min(idx, len(dimensions)) - 1] if dimensions else camp['dimension_shape'],
        'deliveries_per_run': deliveries[min(idx, len(deliveries)) - 1] if deliveries else camp['deliveries_per_run'],
        **({'weight_quant': camp['weight_quant']} if camp.get('weight_quant') else {}),
        **({'kv_cache': camp['kv_cache']} if camp.get('kv_cache') else {}),
        **({'model_id': camp['model_id']} if camp.get('model_id') else {}),
        **({'pack_id': camp['pack_id']} if camp.get('pack_id') else {}),
        **({'model_path': camp['model_path']} if camp.get('model_path') else {}),
        **({'profiling': camp['profiling']} if camp.get('profiling') else {}),
        **({'bluezone_resident': True} if camp.get('bluezone_resident') else {}),
        **({'submitted_by': camp['submitted_by']} if camp.get('submitted_by') else {}),
        **({'model_snapshot': json.loads(json.dumps(camp['model_snapshot']))} if camp.get('model_snapshot') else {}),
        'parent_winner': parent_token,
        'resolved_parent_winner': resolved_parent,
    }


class CampaignHistory:
    """Write only campaigns this controller created. A replaced ledger belongs to the new owner."""

    def __init__(self, root: Path, campaign_id: str):
        self.path = root / '.campaigns' / (campaign_id + '.json')
        self.last = None

    def adopt(self, expected):
        """Retain the same replacement guard when a paused campaign changes owners."""
        version = self._version()
        if self.path.is_symlink() or self.path.read_bytes() != expected or self._version() != version:
            raise OSError('Campaign history changed externally')
        self.last = version

    def save(self, campaign):
        if self.path.parent.is_symlink() or self.path.is_symlink():
            raise OSError('Invalid campaign history path')
        if self.last is None:
            if self.path.exists():
                raise FileExistsError('Campaign history already exists')
        elif self._version() != self.last:
            raise OSError('Campaign history changed externally')
        atomic_json(self.path, sanitize(campaign))
        self.last = self._version()

    def _version(self):
        info = self.path.stat()
        return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size


def valid_time(value):
    return type(value) in (int, float) and 0 < value < 1e11 and math.isfinite(value)


def _recorded(campaign):
    """Rebuild public fields from a scoped record. Ignore malformed rows and arbitrary messages."""
    records = campaign.get('wave_attempts', [])
    if not isinstance(records, list):
        return
    seen = set()
    for row in records:
        if not isinstance(row, dict):
            continue
        aid, number = row.get('attempt_id'), row.get('iteration')
        status, stage = row.get('status'), row.get('stage')
        if (row.get('source') != 'recorded' or row.get('campaign_id') != campaign['campaign_id']
                or type(number) is not int or not 1 <= number <= campaign['iterations_k']
                or row.get('wave_id') != f"gui-wave-{campaign['campaign_id']}-iter{number}"
                or not isinstance(aid, str) or not re.fullmatch('attempt-[a-f0-9]{32}', aid) or aid in seen
                or stage not in STAGES or not valid_time(row.get('started_at'))
                or status not in ATTEMPT_STATUSES
                or row.get('terminal') is not (status in ('failed', 'completed'))):
            continue
        seen.add(aid)
        public = {key: row[key] for key in ('campaign_id', 'wave_id', 'iteration', 'attempt_id', 'started_at',
                                             'status', 'stage', 'source', 'terminal')}
        if row.get('stage_status') in STAGE_STATUSES:
            public['stage_status'] = row['stage_status']
        if valid_time(row.get('finished_at')):
            public['finished_at'] = row['finished_at']
        if _known(row.get('error_id')):
            public.update(diagnostic(row['error_id'], stage, row.get('exit_code')))
        yield public


def with_history(root, campaign, *, managed=False):
    """Overlay archived evidence on a copy. This must not release, retry or advance the wave."""
    from .gui_wave_archives import archived_attempts, observe_start

    records = [observe_start(root, row, managed=managed) if row['status'] == 'running' else row
               for row in _recorded(campaign)]
    seen = {(row['wave_id'], row['attempt_id']) for row in records}
    archived = [row for row in archived_attempts(root, campaign) if (row['wave_id'], row['attempt_id']) not in seen]
    view = dict(campaign)
    if archived or records or 'wave_attempts' in campaign:
        view['wave_attempts'] = archived + records
    if not managed:
        # Older ledgers copied arbitrary worker exceptions to both of these fields.
        def public_error(message):
            return message if message in _REMEDIES.values() else failure_details(message)['reason']

        if view.get('error'):
            view['error'] = public_error(view['error'])
        # Preadmission ledgers can lack measurements and a note entirely.
        view['iterations'] = []
        for iteration in campaign.get('iterations', []):
            item = {'note': '', 'best_decode_tok_s': None, **iteration}
            raw_note = item.get('note')
            item['note'] = raw_note if isinstance(raw_note, str) else ('' if raw_note is None else str(raw_note))
            if item.get('status') == 'failed' and item['note']:
                item['note'] = public_error(item['note'])
            view['iterations'].append(item)
    return view
