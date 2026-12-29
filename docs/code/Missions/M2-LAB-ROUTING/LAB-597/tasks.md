# LAB-597 · Local verification

[Agreement](TASK.md#lab-if-597-r1) · [Acceptance](spec.md) · [Plan](plan.md)

Tested 2026-12-24 on Linux arm64 with Python 3.12, M2
`d7b89baf2e79d01d8c7579ce163fcef0bede70b2` plus local edits.

| Acceptance | Local evidence |
| --- | --- |
| 1. Enqueue and replay | `test_kernel_delivery.py`, `test_lab_dispatcher.py` and `test_transport.py` cover rejection before dispatch, three isolated requests in receipt order, sealed executable pins, replay across restart, conflicts and retryable unavailability. |
| 2. Process ownership | `test_lab_build.py` and `test_spark_command_adapter.py` exercise real process groups with sleeping children and a profiler wrapper. The timeout checks include child disappearance and build lock reuse. |
| 3. Command recovery | `test_spark_command_adapter.py` verifies terminal checkpoints after unsuccessful recovery, retry of interrupted publication, retirement of a poisoned queue head and progress of the next request. |
| 4. Spark reconciliation | `test_service.py` and `test_journal.py` cover audited release of orphan pins after inventory checks and quarantine when an object remains. Docker tests cover local socket and tool path configuration. |
| 5. Dispatch deadline | `test_bluezone_wave_dispatch.py` covers invalid runtime and a running job that exceeds a two-second polling deadline. |

On unchanged M2, the initial negative controls produced nine submission
failures, six worker failures and eleven wave failures. The initial focused
run passed **280 tests and 37 subtests**. The command below also includes
the seven existing kernel delivery cases. Run in a configured test environment
with the repository and `jiuwenbox/src` on `PYTHONPATH` using Bash.

```bash
python -m pytest -o addopts='' -o filterwarnings=default -o log_cli=false -p no:cacheprovider -p pytest_asyncio.plugin --tb=short -q -r fEsx \
  tests/factory/test_{bluezone_wave_dispatch,lab_build,lab_compiled_delivery,lab_dispatcher,spark_command_adapter,kernel_delivery}.py \
  tests/unit_tests/lab_agent/test_{service,journal,transport,factory_bridge,muk_integration}.py
```

The additional boundary run passed **82 tests** with six loopback socket
resource warnings. It used the same flags with
`tests/factory/test_lab_{device_dispatch,device_v2,http,delivery_queue,manager_readiness,manager_e2e_issues}.py`
and `tests/factory/test_bluezone_e2e_handoff_239.py`. Separate overlapping
checks passed for the Lab regression selection (173 tests and five subtests), the GUI
and deployment selection (185 tests) and delivery and restart (21 tests).

## Round 2 controls

At `fa9d42b9c`, the real synchronous dispatcher accepted a 2.5-second build
delay under a two-second deadline and completed the job. A keyless writer
could replace an interrupted reservation. A string of length one was accepted
as a Spark arm list.

The following tests in `test_kernel_delivery.py` exercise those cases in the
existing Factory CI selection. The slow build runs in the native interpreter
with fixture devices. A second test uses the production module and replaces
only the external sandbox executable.

- `test_real_backend_slow_build_deadline` checks completion and expiry, the
  worker and descendant PIDs, mailbox failure, the queue and both GPU locks.
- `test_deadline_stops_real_worker_and_blocked_sandbox` exercises escalation
  against a TERM-resistant child and checks the authenticated HTTP failure.
- `test_profile_deadline_keeps_published_report_for_collection` checks that
  optional profiling cannot overrun the remaining budget or discard a
  published receipt. A retry recovers the same request and report digest.
- `test_interrupted_reservation_rejects_keyless_writer_after_restart` and
  `test_keyless_and_candidate_writers_cannot_race_package_install` verify 409
  on conflicts, identical retries and both writer orders.
- `test_spark_requires_one_matching_arm_before_queueing` checks 400 and
  empty queues for malformed plans, including one-character strings.

The fresh-runtime negative control now uses `--batch-size 0`. The runtime
policy in #602 permits a positive batch size of 16.

### M2 integration

After #579, the #578 planner test expected Lab to accept one native
request containing stock and two source candidates. That request fails
with `invalid_arm_count` under this contract. The test now checks that it
publishes nothing, then exercises two separate calls through the direct
delivery path with implicit host stock. It reads both real mailbox packages
and checks different runtime arguments against the same source artifact.
The fixture splits the input explicitly. Automatic scheduler fan-out and
per-combination origin propagation remain outstanding in #582.

## Wider checks

Fourteen failures or setup errors also occurred on unchanged M2.

| File | Count | Observed cause |
| --- | ---: | --- |
| `test_lab.py` | 1 | Missing JavaScript export `compareSealedArms` |
| `test_lab_protocol_schemas.py` | 1 | Missing `diagnosis_advisory` fixture |
| `test_single_task_option_a_multidelivery.py` | 1 | Worktree key expectation differs from hashed key |
| `test_x86_local_lab_adapter.py` | 6 | ABI check rejects a text fixture named `libfixture.so` |
| `test_mimo_roster_and_multi_delivery.py` | 4 | Source contract, catalog and tool declaration expectations |
| `test_independent_delivery_and_optional_cc.py` | 1 | Source evidence authentication |

Four additional checks skipped for missing offline data or unconfigured
live Docker, llama-benchy and infer-check clients.

## Round 3 review checks · 2026-12-29

Linux arm64, Python 3.12, PR head `5556022d6` plus local edits. The focused
command above passed 309 tests and 37 subtests. The branch’s Factory CI
selection passed 653 tests. The boundary selection with
`tests/factory/test_lab_device_heartbeat.py` passed 134 tests. These sets overlap.

- Direct source requests previously staged `--batch-size 0` and a missing
  value with HTTP 201. The Manager now returns 400 `invalid_runtime_schema`
  before staging on both direct and wave requests. Size 16 reaches the queue.
- A four-second CMake target previously ran past a one-second build limit.
  The child now reports a compile timeout before the 15-second wave limit.
  The test applies the environment from the real sandbox command. This host
  denied bubblewrap user namespaces, so it does not exercise namespace setup.
- The native worker passes both inherited descriptors explicitly. Tests
  reject missing and swapped descriptors, check reuse of the locked files
  and preserve the separate single-device Agent environment handoff.
- The Spark adapter uses the Agent blob cache default for both OCI and native
  releases. The configured cache still takes precedence.

### Scheduler handoff

On a temporary integration with M2 `6057bf2a3` after #613, Factory CI passed
763 tests and failed the two cases below. Both recorded `invalid_arm_count`
at native admission. To reproduce, run the following with the flags above.

```bash
python -m pytest -o addopts='' -q tests/factory/test_planner_revisable_work_orders_578.py \
  tests/factory/test_scheduler_delivery_and_runtime_boundary.py
```

Unchanged M2 passed all 27 cases. With #607, the eight-row single-arm
fan-out and restart cases pass. Issue #597 assigns `scheduler_direct.py`
to the Scheduler owner. The following producer changes remain outside this PR.

- `test_deliver_cdr_manifest_keeps_pure_runtime_variants_and_drops_noop_stock`
  sends an explicit baseline with the source candidate. Keep the stock
  comparison on the host and preserve the no-op filter.
- `test_600_multi_arm_idem_key_includes_runtime_flags_without_collision`
  bundles two candidates per request. Send one candidate per request and
  preserve distinct replay identities for runtime variants.

The three frontend suites in Factory CI passed 42 tests, Vite built, and
the offline replay passed four tests. The paid Bluezone gate was skipped.
In a separate temporary pairing with #602 `567236dee`, 254 tests passed
after reconciling overlapping descriptor handling in `gui_wave_isolation.py`.
Recheck the overlap against the revision that lands first.

## Remaining acceptance

- Verify the remaining Scheduler cases and origin propagation after #582 and the GUI
  integration with #596. Existing Bluezone dispatch remains in place for #420.
- Run Granite and LFM2.5 on a frozen Bluezone staging revision. Verify one
  request per candidate, FIFO progress, no surviving GPU processes after
  timeout or cancellation, NVCC build, `-lv 4`, four-arm token parity and
  cold performance against stock. This local run provides no GPU measurements.
