# LAB-455 · Work and evidence

[Task](TASK.md) · Revision 2 · 2026-12-21

| Acceptance | Implementation and verification | Status |
| --- | --- | --- |
| AC1 | Independent paired Agent, loopback mailbox, sealed report retrieval, dropped request replies, restart and cancellation. `test_bluezone_external_worker.py`, `test_bluezone_wave_dispatch.py`, `test_lab_dispatcher.py`. | Local fixture coverage passed |
| AC2 | Safe target metadata, dedicated Agent heartbeat, and Cockpit target selector. `test_lab_target_discovery_*` and the built-SPA Chromium test in `test_cockpit_tailnet_server.py`. | Local fixture coverage passed |
| AC3 | The worker writes an actionable mailbox-auth failure to the wave result and logs without copying the token. `test_http_wave_worker_reports_a_safe_mailbox_auth_error`. | Local fixture coverage passed |
| AC4 | Live paired Bluezone GPU run, GitHub CI and M2 integration. Spark package dispatch remains separate. | Open |

The December 17 candidate was `feat/455-http-lab-handoff` based on PR #435 at
`879c554905ac2d9385956786dd7e897e90511fdc`. Loopback fixtures use real HTTP
with fixture builds and GPU samples. The live run requires an isolated Cockpit, dedicated Agent
and mailbox, shared wave directory and provisioned Bluezone GPU pair. HTTP
transfers the sealed package and Lab report. The separate hosts must be able
to read the same staged wave directory to use this implementation.

## Local verification on 2026-12-17

Applied the branch changes to a temporary integration tree combining PR #435
and M2 `9062394cc99d2eb8bdd7c4f788d912d15fa2ec06`. All patches applied cleanly.
Testing ran on Linux aarch64 with Python 3.12.3, Node 22.24.0 and Chromium.

- `BLUEZONE_LIVE_E2E=0 COCKPIT_TEST_BUILT_SPA=1 python -m pytest -o addopts= -q`
  across dispatcher, external worker, Bluezone wave, verification, screening,
  Cockpit HTTP, browser, model catalog and launch tests passed 258 checks.
- A separate pytest invocation for `test_lab_manager.py`, `test_lab_http.py`
  and `test_lab_delivery_queue.py` passed 77 checks. The pre-existing M2
  `test_issue_453_and_471_active_graph_model_order_and_remote_lab_endpoints`
  leaves `FACTORY_LAB_MANAGER_URL` set in process, which interferes with the
  legacy local-mailbox tests if those modules run after it in the same process.
- `npm run test:cockpit-day5` passed 16 checks and `vite build` succeeded. The
  build reported an asset size warning.

## M2 integration on 2026-12-21

Local branch `fix/455-http-handoff` on M2 `a43fe4cab`. The original December 17
checkout is unchanged. Linux arm64, Python 3.12.3, Node 22.24.0 and Chromium.
The SHA-256 of the binary Git diff for `jiuwenswarm tests .github deploy/lab_agent/verify_bluezone_wave.py`
against that base was `33a3429d5d260c0a968a659b552a8468cae964f09fb14b8cd0a526945b902c94`.

- AC1. The HTTP test removed the Factory's lock directory setting and Agent
  credential. The worker alone took the fixture GPU locks. Dropped replies
  preserved one request and one build. Restart rejected modified device
  evidence. The worker now verifies the rendered Scheduler profile and raw
  CUDA profile separately. A test with distinct hashes reproduced rejection
  before this fix. The corrected worker passed all 22 external Agent checks.
- AC2. The built SPA showed available hardware and queue status. Discovery
  checked its own mailbox credentials. Seven overlapping files integrated
  without conflicts with #520 at `458116562`. A separate combined build
  passed 57 selected checks covering discovery, authentication, lock
  provisioning, browser launch and HTTP receipt retrieval.
- AC3. Missing settings and rejected tokens returned fixed Lab diagnostics.
  A persistent outage stopped submission or collection after three failed
  mailbox operations and held the reservation until confirmed cancellation.
- AC4. Pending. At 18:56 UTC the deployed Bluezone server returned HTTP 404
  for `/api/lab/targets`. The latest observed wave
  `gui-wave-crun-b7572790dc80-iter1` failed before Lab with
  `model_bridge_unavailable`. No deployment, paid run, real GPU receipt or
  GitHub Actions run for this branch occurred.

The proposed Factory CI selection passed 576 tests locally. Four replay
checks passed and the opt-in live test was skipped. The frontend passed
`test:cockpit-day3`, `test:cockpit-day5` and `test:paired-lab` (25 tests),
`tsc --noEmit` and `vite build`. The following additional suite passed
529 checks. These selections overlap. Run from a complete checkout after
building the frontend, using an isolated home directory.

```bash
export BLUEZONE_LIVE=0 BLUEZONE_LIVE_E2E=0 COCKPIT_TEST_BUILT_SPA=1
export PYTHONPATH=.:jiuwenbox/src
python -m pytest -p no:cacheprovider -o addopts='' -o log_cli=false -q --tb=short -ra \
  tests/factory/test_bluezone_external_worker.py tests/factory/test_bluezone_wave_dispatch.py \
  tests/factory/test_bluezone_wave_notifications.py tests/factory/test_bluezone_wave_verification.py \
  tests/factory/test_lab_dispatcher.py tests/factory/test_lab_dispatcher_manager.py \
  tests/factory/test_lab_manager.py tests/factory/test_lab_http.py \
  tests/factory/test_lab_delivery_queue.py tests/factory/test_lab_manager_readiness.py \
  tests/factory/test_lab_device_dispatch.py tests/factory/test_gui_wave_attempts.py \
  tests/factory/test_gui_wave_delivery_status.py tests/factory/test_bluezone_fast_screen.py \
  tests/factory/test_fresh_bluezone.py tests/factory/test_cockpit_tailnet_server.py \
  tests/factory/test_factory_cockpit_http.py tests/factory/test_cockpit_device_queue.py \
  tests/factory/test_multi_user_parallel_runs.py tests/factory/test_cockpit_model_catalog.py \
  tests/factory/test_cockpit_launch_unblock.py
```


## Desktop and M2 preflight on 2026-12-21

The review branch builds on M2 `016430dd9` including #529. The desktop
proxy returned 404 on the discovery route, direct discovery tried to import
Linux GPU locking code, and a read-only server could use mailbox credentials
after explicitly opting out. All three cases have regression tests. The
proxy forwards only the discovery GET from the Lab namespace. Desktop tests
ran on Linux, including a subprocess with `fcntl` disabled.

The expanded Factory test selection passed 579 checks. The frontend passed
25 tests, TypeScript and the Vite production build. Four deterministic replay
checks passed and the live gate stayed off. Real paired GPU evidence remains
open under AC4.

## Review branch verification

The three loopback HTTP cases run in the existing CI module
`test_bluezone_e2e_handoff_239.py` as
`test_dispatch_collects_from_the_independent_http_worker`. They cover a
successful exchange, a failed package upload and a dropped acknowledgement
after acceptance. The existing workflow is unchanged. Its Factory selection
passed 512 tests locally. The 19 other external worker tests, three HTTP cases
and three desktop and credential regression checks passed together. The broader
integration selection above with `test_windows_desktop_compat.py` passed 549
checks before moving the three HTTP cases.

## Desktop authentication and queue validation on 2026-12-22

On PR #531 at `1bf7de6d4` with the local changes, AC2 covers a writable
desktop using a separate Factory operator credential. It checks both
credential sources, file precedence, launch cookie isolation and origin
rejection. Discovery now checks the same device queue as the Lab workbench.
A missing or malformed queue cannot make an advertised device appear ready.
A dedicated mailbox can still supply a live heartbeat and receipt history.

On Linux with Python 3.12, Node 22 and Chromium, the candidate applied
cleanly alongside #520 at `458116562` and the local #439 changes on M2
`1071f242d`. The Factory CI test selection passed 536 tests. In the
frontend directory, `npm ci`, `npm run test:cockpit-day5` (21 passed)
and `npm run build` succeeded. With the built SPA, 256 tests passed using

```bash
COCKPIT_TEST_BUILT_SPA=1 python -m pytest \
  tests/factory/test_{windows_desktop_compat,cockpit_tailnet_server,cockpit_device_queue,bluezone_external_worker,bluezone_wave_dispatch}.py \
  tests/factory/test_{lab_diagnostic_source,spark_diagnostic_runners,multi_user_parallel_runs,cdr_build_streaming,installers_and_lab_bootstrap}.py
```

The replay and unattended frontend modules passed four local checks after
shortening the temporary Unix socket path. The opt-in paid Bluezone test
was skipped. A separate integration with #527 at `98ae23bc7` applied
cleanly and passed 24 authentication and compatibility checks. The live
paired GPU run and CI on the updated branch remain open.
