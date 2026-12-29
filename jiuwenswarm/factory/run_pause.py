"""Run-wide operator pause: stop a task's controller cleanly at its next check, fix the run, then resume.

``pause`` and ``resume`` are host operator records (observations of kind ``operator_pause``, written only by the
host CLI, never by the agent). The latest record decides: a run is paused while its latest record is a pause.
FACTORY_HOME/PAUSE.md tells a person what is paused, why, by whom and since when, and how to resume.

The controller looks for a pause at the top of every loop iteration, while it waits on active jobs, before the
scheduler agent finalizes a node and before every agent turn. It then stops with outcome ``paused`` and a
stop_reason naming the pause. Running jobs are left to finish (``--cancel-jobs`` cancels them through the
controller's ordinary cancel path); the next run reconciles them. While paused every operator fix works:
revise, note, hold, release, reopen, excuse, retire.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

KIND = 'operator_pause'
ACTOR_UNAVAILABLE = 'actor_turn_unavailable'
FILE = 'PAUSE.md'


def records(host, task_id, *, include_settled=False):
    rows = host._db.execute('SELECT obs_id, "values" FROM observations WHERE task_id=? AND kind=? ORDER BY created, rowid',
                            (task_id, KIND))
    out = [dict(json.loads(values), obs_id=obs_id) for obs_id, values in rows]
    if include_settled:
        return out
    return [row for row in out if row.get('action') != 'pause_settled']


def _resolve_active(rows):
    """Resolve the active pause record (with settled checkpoint metadata if settled) from chronological rows."""
    active = None
    settled_rec = None
    for row in rows:
        action = row.get('action')
        if action == 'pause':
            active = dict(row)
            active.setdefault('state', 'requested')
            active['settled'] = False
            settled_rec = None
        elif action == 'pause_settled':
            if active is not None and (not row.get('pause') or row.get('pause') == active.get('obs_id')):
                settled_rec = row
                active = dict(active)
                active['state'] = 'settled'
                active['settled'] = True
                active['settled_at'] = row.get('at')
                active['settled_by'] = row.get('by')
                active['settled_obs_id'] = row.get('obs_id')
                if row.get('checkpoint') is not None:
                    active['checkpoint'] = row.get('checkpoint')
        elif action == 'resume':
            active = None
            settled_rec = None
    return active, settled_rec


def current(host, task_id):
    """The pause record in force (with settled metadata if settled), or None."""
    active, _ = _resolve_active(records(host, task_id, include_settled=True))
    return active


def current_in(data):
    """The pause in force from a store dump or read-only snapshot (status without the live store)."""
    task_id = data['tasks'][0]['task_id']
    rows = [dict(r['values'], obs_id=r['obs_id']) for r in data.get('observations', [])
            if r.get('kind') == KIND and r.get('task_id', task_id) == task_id]
    rows.sort(key=lambda r: r.get('at', 0))
    active, _ = _resolve_active(rows)
    return active


def status(host, task_id):
    """Structured pause lifecycle status: none | requested | settled."""
    active, settled_rec = _resolve_active(records(host, task_id, include_settled=True))
    if active is None:
        return {'state': 'none', 'pause': None, 'settled': None}
    state = 'settled' if active.get('settled') else 'requested'
    return {'state': state, 'pause': active, 'settled': settled_rec}


def describe(record):
    return (f"paused by {record['by']} at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(record['at']))}: "
            f"{record['reason']}")


def _write(host, task_id, record):
    lines = [f'# Run paused: {task_id}', '', describe(record), '',
             'Running jobs were ' + ('cancelled.' if record.get('cancel_jobs') else 'left to finish; the next run records them.'),
             '', 'While paused, fix the run with the operator commands (all record host operator records):',
             f'    jiuwenswarm-factory revise {task_id} "<reason>" [--dry-run]   # apply the current contract revision',
             f'    jiuwenswarm-factory note|hold|release|reopen|retire|excuse {task_id} ...',
             '', 'Then resume (lifts the pause and runs the controller again):',
             f'    jiuwenswarm-factory resume {task_id} "<reason>"', '']
    Path(host.home, FILE).write_text('\n'.join(lines), encoding='utf-8')


def _record(host, task_id, values):
    from .scheduler import host_record
    host.get_task(task_id)
    return host_record(host, task_id, KIND, values, by=values['by'], module=__name__,
                       limitations='Operator record: pauses or resumes the controller of this task; it changes no evidence.')


def unworked_turns(host, task_id, node_id=None):
    """Unavailable actor turns keep their identities without charging the turn budget."""
    from .scheduler import _host_records
    return {v['turn'] for _, v, _ in _host_records(host, task_id, ACTOR_UNAVAILABLE)
            if node_id is None or v.get('node_id') == node_id}


def pause(host, task_id, reason, by='operator', cancel_jobs=False, *, condition=None, unworked=None):
    """Record a pause (once: pausing a paused run returns the pause in force)."""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('Say why the run is paused')
    with host._transaction():
        if condition is not None and not condition():
            return None
        if unworked is not None:
            from .scheduler import host_record
            host_record(host, task_id, ACTOR_UNAVAILABLE, unworked, by='controller', module=__name__,
                        limitations='The actor service was unavailable. Its turn reservation is uncharged.')
        now = current(host, task_id)
        if now:
            return dict(now, already=True)
        record = _record(host, task_id, dict(action='pause', state='requested', reason=reason.strip(), by=by,
                                             at=time.time(), cancel_jobs=bool(cancel_jobs)))
    _write(host, task_id, record)
    return record


def settle(host, task_id, *, pause_id=None, by='controller', checkpoint=None):
    """Record that the controller cleanly parked at a settled checkpoint for the active pause."""
    with host._transaction():
        active, settled_rec = _resolve_active(records(host, task_id, include_settled=True))
        if active is None:
            return None
        target_pause = pause_id or active['obs_id']
        if target_pause != active['obs_id']:
            return None
        if settled_rec is not None and (not settled_rec.get('pause') or settled_rec.get('pause') == target_pause):
            return dict(settled_rec, already=True)
        values = dict(action='pause_settled', state='settled', pause=target_pause, by=by, at=time.time())
        if checkpoint is not None:
            values['checkpoint'] = checkpoint
        return _record(host, task_id, values)


def resume(host, task_id, reason='', by='operator'):
    """Record the end of the pause in force; None when the run is not paused."""
    record = record_resume(host, task_id, reason, by)
    if record:
        clear_notice(host, task_id)
    return record


def record_resume(host, task_id, reason='', by='operator'):
    """Allow recovery to commit the release and its receipt before clearing PAUSE.md."""
    now = current(host, task_id)
    if not now:
        return None
    return _record(host, task_id, dict(action='resume', reason=(reason or '').strip() or 'resumed by operator', by=by,
                                       at=time.time(), pause=now['obs_id']))


def clear_notice(host, task_id):
    path = Path(host.home, FILE)
    if path.exists() and not current(host, task_id) and path.read_text(encoding='utf-8').startswith(f'# Run paused: {task_id}\n'):
        path.unlink()
