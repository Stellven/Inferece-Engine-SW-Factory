# CR-362 evidence

Verified on 2026-12-21 with M2 `f82628912` and CR-357 `b8577c34f` (the changes from [#533](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/533)). Commands for the two recovery suites and browser checks are in the [plan](plan.md).

| Acceptance | Verification before submission |
| --- | --- |
| AC-01, AC-02 | The recovery suites passed 60 tests on isolated Linux with Python 3.12.16. They exercise host receipts, journal identity, frozen dispatch, terminal states, measured Q4 files and external seed profile drift. Two Chromium tests require the built SPA and run separately in Factory CI. |
| AC-03 | The same suites reject stale previews, changed receipts before and after release, a duplicate confirmation, a concurrent claim, occupied leases and a receipt write failure. They check the actual native release count and the retained pause after rollback. |
| AC-04 | Both 2-cell and retained 64-cell fixtures use a native Store, frozen dispatch, subprocess worker and Controller. Assertions cover one attempt, the same task, final binding, prior receipt bytes, turn and revision counts, task budget and the next pause. |
| Operator view | 6 recovery, 20 Cockpit and 2 paired Lab tests passed on Node 22.22.1. Prettier, TypeScript and the production Vite build passed. Both browser flows passed during development. The required PR job runs them against the submitted code. |

## Regression scope

The clean M2 baseline passed 100 tests. On this candidate, 92 passed in the offline Linux container. The web route mount test required OpenJiuwen, which the container lacked. It passed separately on Windows with Python 3.12.14 and OpenJiuwen. The seven Source Workbench handoff tests passed on an earlier isolated Linux snapshot before the last recovery checks and test additions. They are separate from the 93 candidate passes.

```sh
PYTHONPATH=. pytest -o addopts="" -q tests/factory/test_{run_pause,component_seals,fresh_bluezone,fresh_bluezone_kernel_profile,fresh_bluezone_build_failed,gui_wave_attempts,gui_wave_delivery_status,factory_cockpit_http,node_evidence_roots}.py
PYTHONPATH=. pytest -o addopts="" -q tests/factory/test_source_claim_handoff.py
```

The fixtures use synthetic qualification inputs, staged verification receipts and a controlled pause before any model turn. No live campaign, model, GPU or Lab run was used. The original December 15 campaign directory was unavailable for verification. Recovery fails closed when its records are incomplete.

## Review follow-up

Synced the first-recovery changes from #533 at `fef6ef77b`. Both release paths now wait for the same worker readiness signal and recheck the complete worker request and Scheduler contract before recording a release. The follow-up path checks the original receipt again and writes its own result.

All 84 non-browser tests in the two recovery suites passed on isolated Linux with Python 3.12. The follow-up tests inject thread, spawn, early child exit and ledger write failures. Restarting Cockpit and retrying the same confirmation preserves the first receipt and gives exactly one further release. A changed model or missing handoff contract prevents both preview and confirmation. The two built-SPA tests run separately in CI.

The reported 64-cell run was inspected read-only. Its native journal contains two pause/release pairs with matching receipts, followed by a third pause. It is already past both eligible checkpoints and uses an older ledger layout. Do not reconstruct missing admission records or replay either release. The positive cases use disposable 2-cell and retained 64-cell fixtures.

## December 29 · M2 6057bf2a3 via #533 1074d6c6f

AC-01 through AC-04. The protected recovery now follows #533 directly. It uses the same per-wave lock as dispatch and the initial resume. The contention test locks that actual path. The independent Scheduler changes on M2 remain intact.

Python 3.12.16, Linux, offline, tree bdd61e088342. With COCKPIT_TEST_BUILT_SPA=1, 165 tests passed across test_fresh_recovery, test_fresh_followup, test_cockpit_598_backend, test_gui_wave_attempts, test_fresh_bluezone and test_cockpit_multi_user_runs. This includes both Chromium journeys against the built Vite bundle. The frontend fresh-recovery and cockpit-day5 scripts passed 6 and 29 tests. The campaigns were temporary. No existing task was resumed.
