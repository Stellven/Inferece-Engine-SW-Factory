# CR-357 evidence

Verified on 2026-12-21 against M2 `016430dd9` in separate, network-isolated Linux checkouts.

| Acceptance | Evidence |
| --- | --- |
| AC-01, AC-02 | 30 passes in `tests/factory/test_fresh_recovery.py` including Chromium, session settlement, task identity, authorization, lease contention and a checkpoint change during preflight. |
| AC-03 | The same suite checks byte preservation, SQLite and receipt write rollback, one native release, repeat Start rejection and a second pause. The browser sends preview and confirm to the recovery route and never calls Start. |
| AC-04 | The normal worker entry point runs in a subprocess on synthetic 2-cell and retained 64-cell inputs. The original Controller pauses again before any model work. Fresh 64-cell admission remains disallowed. |
| Operator view | 4 recovery, 20 Cockpit and 2 paired Lab frontend tests passed. TypeScript, Vite and formatting checks for the new files passed. |

The same 159 existing tests on clean M2 and on this branch produced 156 passes and three failures each. The Controller tests expect 15-second polling and a particular CUDA timer wrapper. The existing optional SPA smoke test expects the old `optimize-open-dev-cockpit` control. The new browser test uses the visible Software Factory navigation.

The fixtures substitute staged model and GPU inputs, the admitted graph and the second pause. No live campaign, model request or Lab job was used. Compatibility with the original December 15 directory is unverified. Recovery requires matching retained evidence and never creates missing Start or pause records for older campaigns.
