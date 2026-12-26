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

## Remaining acceptance

- Verify Scheduler fan-out and origin propagation with #582 and the GUI
  integration with #596. Existing Bluezone dispatch remains in place for #420.
- Run Granite and LFM2.5 on a frozen Bluezone staging revision. Verify one
  request per candidate, FIFO progress, no surviving GPU processes after
  timeout or cancellation, NVCC build, `-lv 4`, four-arm token parity and
  cold performance against stock. This local run provides no GPU measurements.
