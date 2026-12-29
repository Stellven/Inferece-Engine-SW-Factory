# Phase 1 evidence · 2026-12-24

Candidate on `codex/596-runtime-prebuild` from M2 `d7b89baf2`. V01 ran in a network-isolated Linux container with Python 3.12, Git, CMake and the local Factory test dependencies.

The 19-file regression run passed all 495 tests, including V01. Each of the 18 invalid-file cases took at most 0.11 seconds in the focused run with small Git fixtures. Reproduce the regression from the repository root in Bash.

```sh
python -m pytest -o addopts="" -q tests/factory/test_{fresh_bluezone,fresh_bluezone_build_failed,bluezone_screening_regressions,lab_dispatcher,lab_measurement_index,cdr_build_streaming,activation_envelope,bluezone_fast_screen,bluezone_wave_dispatch,gui_wave_cdr_wiring,node_check,bluezone_runtime_prebuild,direct_source_deliver_multicandidate,bluezone_e2e_handoff_239,cdr_patch_checks,fresh_bluezone_kernel_profile,source_workbench,local_llm_intent_and_node_check,lab_build}.py
```

| Acceptance | Implementation and verification | Result |
| --- | --- | --- |
| AC-001 | B01, V01 · run the same five-field object through both launch paths | Passed. Invalid environment keys, conflicting settings and malformed files were refused. |
| AC-002 | B02, V01 · use explicit and working diffs, inherited, changed and deleted files, and cached builds | Passed. The initial 23 cases failed on M2. All 30 final cases passed. The 18 malformed-source cases made zero calls to `assemble`. The C fixture built once and reused its receipt. |
| AC-003 | V02 · live Granite wave | Pending. The local C fixture does not measure GPU or GUI latency. |

## Integration with concurrent changes

The two runtime tests from #561 at `553e1e52f` passed. Of the 84 tests from #567 at `efcd2825f`, 80 passed. Two expect the seed entry point to reject boolean and integer environment values that #561 accepts. Two expect it to reject `launch` and `activation_markers`, which #596 requires. Preserve strict string values in source files and keep the debug and opt-out guard. Reconcile these four assertions when integrating #567.

# Phase 2 evidence · 2026-12-24

Same branch and M2 base. V03 used a network-isolated Linux container with Python 3.12 and a read-only snapshot of the checkout. The initial test selection had 17 failures and one pass. Routing already worked through the local queue and fixture mailbox. Inventory, target parameters, port allocation and deadlines needed changes.

| Acceptance | Verification | Observed |
| --- | --- | --- |
| AC-004 | B03 · dispatcher, build CLI and CDR cache | Granite and LFM2.5 reached local devices. MiMo used one remote slot. The CLI refused the wrong CPU before CMake. A small C program compiled twice from the same tree reported SM settings 89 and 121. Each subsequent lookup reused the matching binary. |
| AC-005 | B04 · simulated GPU observations with real ranking, receipt checks and loopback socket binds | One GB10 device completed screening and both tiers against stock in the fixtures. Bluezone refused a missing or repeated GPU. A single-device receipt failed replay as Bluezone. Two live socket binds used separate ports. |
| AC-006 | B03 · configure and build timeouts | Both simulated timeouts raised `TimeoutExpired` and removed staging. A separate sleeping build process timed out in 0.506 seconds with a 0.5-second limit. The child exited and the cache contained no partial publication. |

## Regression commands

The main run passed all 801 tests, including the 58 checks in the six files requested by #596 and all 28 focused checks. Across both commands, 818 of 820 distinct tests passed. Single-device replay runs in both commands and counts once. Reproduce from the repository root in Bash with the Factory test dependencies installed.

```sh
PYTHONPATH=. python -m pytest -o addopts="" -q \
  tests/factory/test_{fresh_bluezone,fresh_bluezone_build_failed,bluezone_screening_regressions,lab_dispatcher,lab_measurement_index,cdr_build_streaming}.py \
  tests/factory/test_{activation_envelope,bluezone_fast_screen,bluezone_wave_dispatch,gui_wave_cdr_wiring,node_check,bluezone_runtime_prebuild}.py \
  tests/factory/test_{direct_source_deliver_multicandidate,bluezone_e2e_handoff_239,cdr_patch_checks,fresh_bluezone_kernel_profile,source_workbench,local_llm_intent_and_node_check}.py \
  tests/factory/test_{lab_build,lab_gpu_targets,bluezone_wave_verification,combinatorial_cdr_node,kernel_profile,kernel_delivery}.py \
  tests/factory/test_{gui_wave_objective_model_binding,gui_wave_delivery_status,spark_command_adapter,stage0_target_binding,post_cartesian_predictor,roofline_and_draft_spec_ccs}.py \
  tests/factory/test_cc_290_roi_scorecard_lifecycle.py::test_device_evidence_is_bound_to_the_target_on_replay
PYTHONPATH=. python -m pytest -o addopts="" -q tests/factory/test_cc_290_roi_scorecard_lifecycle.py
```

The full lifecycle suite passed 18 of 20 tests, including single-device replay. Both `test_exhausted_catalog_is_a_lifecycle_stop` cases (`archive`, `rsi_repair`) also failed on a clean archive of M2 `d7b89baf2`. The resumed MiMo plan requested a merge with fewer than two code changes. This occurred during planning, before Lab admission.

## Integration still pending

The GUI executor in #582 and #598 still selects Bluezone for the local build and requires two devices for publication. When those changes land, pass the admitted profile through the staged build command, resident cache, ranking and scorecard calls. #597 owns the remote builder and the local Bluezone dispatch protocol. No live GPU, CUDA compilation, staging GUI or shared service was used for V03.

# Phase 3 evidence · 2026-12-24

V04 ran on Linux with Python 3.12 in network-isolated containers. The first 16 checks reproduced the lease, state and logging faults before the changes. All 35 resource lifecycle cases now pass and run in Factory CI.

The final selection passed 977 distinct tests. The 19-file regression passed 503 in 150.09 seconds. The remaining selection passed 474 in 151.04 seconds, including the 35 lifecycle cases. Both runs used the same code and workflow snapshot. The earlier 975-case run is excluded from this count.

| Acceptance | Verification | Observed |
| --- | --- | --- |
| AC-007 | B05 · inherited GPU leases | Real child processes reused one or two descriptors, including the legacy descriptor for the second card. A busy sibling allowed retry. Duplicate and mismatched mappings failed. The parent kept its lease after the child exited. |
| AC-008 | B06 · Manager state | Six threads exercised 32 distinct atomic replacements and concurrent reads. Failed file sync and replacement left the previous snapshot intact. A stalled notification query let an update finish in both list views. |
| AC-009 | B05 · process lifetime | A server wrapper exited before readiness and left a child ignoring TERM. The isolated driver killed and reaped the child. A timed-out build released its lock and staging area. No signal was sent to a reaped process. Simulated PID and memory checks ran before unlock. |
| AC-010 | B06 · errors | A corrupt report logged its request and artifact IDs. Bad telemetry and measurement attachments left a valid measurement available. Collection retries retained a redacted reason. A failed resident shutdown logged a separate warning and preserved the measurement error. |

## Reproduction

Run the 19-file phase 1 command above and the following selection from the repository root in Bash. Factory dependencies must remain visible when the Agent bootstrap test changes `HOME`. The offline image used `PYTHONPATH=.:"$(python -m site --user-site)"` for its locally installed wheels. Without that path, the child also failed to import `openai` on unmodified M2.

```sh
PYTHONPATH=.:"$(python -m site --user-site)" BLUEZONE_LIVE_E2E=0 python -m pytest -o addopts="" -q \
  tests/factory/test_lab_resource_lifecycle.py \
  tests/factory/test_cockpit_tailnet_server.py::test_gpu_locks_fail_closed_and_release_the_pair \
  tests/factory/test_installers_and_lab_bootstrap.py::test_cockpit_worker_uses_agent_provisioned_gpu_locks \
  tests/factory/test_installers_and_lab_bootstrap.py::test_init_gpu_state_and_check \
  tests/factory/test_{lab_gpu_targets,bluezone_wave_verification,combinatorial_cdr_node,kernel_profile,kernel_delivery}.py \
  tests/factory/test_{gui_wave_objective_model_binding,gui_wave_delivery_status,spark_command_adapter,stage0_target_binding,post_cartesian_predictor,roofline_and_draft_spec_ccs}.py \
  tests/factory/test_cc_290_roi_scorecard_lifecycle.py::test_device_evidence_is_bound_to_the_target_on_replay \
  tests/factory/test_{lab_device_heartbeat,lab_device_experiments,lab_async_gateway,lab_discord_notifications,lab_manager_e2e_issues,lab_dispatcher_manager,lab_manager_readiness}.py
```

## Remaining integration

The M2 base at `d7b89baf2` did not export the [#597](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/597) process helper. The Lab callers share `lab_process.py` pending that export. It starts a private session, observes exit without releasing the leader PID, sends TERM and then KILL to the group, and bounds the final wait at five seconds. Consolidate the entry points with #597 when its implementation is available. No #597 files changed.

Host probes allow up to two seconds for driver accounting to settle and warn about remaining new PIDs or memory more than 64 MiB above baseline. A missing memory counter still allows PID checks. These thresholds need live hardware verification. V04 used real Linux processes and file locks with simulated GPU readings. No live CUDA run, staging GUI session or shared M2 deployment took place.

## Review follow-up on M2 de24d162c

Replayed the runtime change on M2 including #561 and #603. Retained the scalar normalization, speculation handling and installed lock directory fallback. The only Scheduler edit is the opt-in discovery call requested in [the pre-scan](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/602#pullrequestreview-6499790482). It consumes the runtime key policy and drops its duplicate token list.

Before the fix the Linux run reproduced five false rejections, six skipped custody checks and one invalid mode acceptance. The separate Scheduler control missed both valid optimization switches. After the fix all 56 focused cases passed, with the same two lifecycle-stop failures reproduced separately on unmodified M2. Reproduce from the repository root with the Factory test dependencies installed.

```sh
python -m pytest -o addopts="" -q tests/factory/test_bluezone_runtime_prebuild.py \
  tests/factory/test_node_check.py::test_bluezone_custody_checks_the_captured_runtime_diff_before_verification \
  tests/factory/test_node_check.py::test_runtime_custody_rejects_invalid_profile \
  tests/factory/test_cdr_patch_checks.py::test_extract_patch_opt_in_env_flags_generalizes_and_filters
```

## December 29 review on M2 6057bf2a3

AC-001, AC-002 and AC-010. The pre-fix loopback mailbox exposed the synthetic cookie after a committed POST and failed local checkpoint. A refusal followed by a certificate error stayed pending. All four conflicting Fresh cache aliases reached assembly and a conflicting merged arm reached the measurement boundary.

The recovery error now carries safe request and HTTP context plus a transport cause for both dispatchers. Profile retry decisions use each exception. Fresh validation compares normalized cache settings with the model pins before building and again at measurement. Managed quantized KV and Fresh flash attention remain supported.

Linux Python 3.12.16 in an offline container passed 493 checks on code tree 33423b76d636, including eight new tests in the two suites below. Wider coverage included Manager, dispatch, published-report replay, screening, model catalog and kernel profiling. The TLS control injects transport exceptions into the real mailbox client. The publication control uses a loopback HTTP server. No GPU run or deployment was performed on this revision.

```sh
python -m pytest -o addopts="" -q tests/factory/test_lab_resource_lifecycle.py tests/factory/test_bluezone_runtime_prebuild.py
```
