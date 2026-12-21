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

## Review follow-up on d0864be32

The 17 new failure cases reproduced before the repair. The additional journal replay case exercises a later pause with no local receipt. The isolated Linux run on Python 3.12 passed 47 non-browser recovery cases covering AC-01 through AC-04. The built-SPA case and the simple paused-state test run in Factory CI. An additional 88 tests passed for concurrent queues, pause handling, worker attempts, delivery status, Bluezone inputs and HTTP routes. The route mount case requires OpenJiuwen and was excluded in the minimal container.

Read-only inspection of the reported 64-cell archive found two existing native pause/release pairs matching two recovery receipts, then another pause. The old ledger is running and lacks the new Start and attempt records. Neither of the original two pauses is eligible for replay. No live task was resumed. Verification of the original pre-release snapshot would require that earlier snapshot.
