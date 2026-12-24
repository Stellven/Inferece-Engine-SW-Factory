# LAB-121 · Work and evidence

[Task](TASK.md) · [Plan](plan.md) · Revision 1 · 2026-12-16

| Work | Acceptance | Verification |
| --- | --- | --- |
| Probe discovery and execution | AC1–3 | V1 passed 59 tests. A 1000 ms first request preceded the measured 10, 20 and 30 ms fixture. Median 20 ms, range 20 ms and sample CV 50% survived indexing. A tokenless stream produced no client TTFT. |
| Source, queue and evidence | AC4–6 | V2 passed 812 tests. Both Agent and Manager rejected a mismatched source. Rebuilding SQLite preserved only the valid report. A queued request retained its admitted settings after a catalog change. |
| Baseline consumers | AC5 | V3 passed 66 Cockpit tests including Chromium and the #425 regressions from #438. A diagnostic row at 3 ms sorted first. The overview and detail views both retained the 136 ms baseline. |
| End to end | AC1–5 | V4 passed twice. The real engine returned 12 tokens and all three timings. Each variance series had five measured samples after warm-up. The source link and measurements survived restart and rebuild. Three local webhook deliveries stayed deduplicated. |

## Candidate and environment

Base M2 `4d54047e319ba40023113ed438a1601ea2922d95` includes #438.
The code, test and schema diff has SHA-256
`2df508be4cdaf0f7e6d19a02fa75ca171edc010011c571905d45ba4004e6578a`.
Reproduce with `git diff --binary --abbrev=9 4d54047e3...HEAD -- '*.py' '*.schema.json' | sha256sum`.
Linux aarch64, Python 3.12.3, pytest 9.2.0, Node 22.24.0.

## Reproduction

Use Bash at the repository root. Run the [Factory workflow](../../../../../.github/workflows/factory-ci.yml)
test steps with their respective dependencies. The local Cockpit build used
`npm ci --prefer-offline --no-fund --no-audit` and `./node_modules/.bin/vite build`
in `jiuwenswarm/channels/web/frontend`. Factory passed 310 tests. Deterministic
replay passed four with the live Bluezone frontend gate skipped as configured.
V1 also ran in the Factory workflow environment using `PYTHONPATH=.`.

The wider suites used the local Factory test environment with Playwright
Chromium and temporary HTTP workers, mailboxes and SQLite stores.

```bash
export BLUEZONE_LIVE=0 BLUEZONE_LIVE_E2E=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=.:jiuwenbox/src
run_lab_checks() {
  python -m pytest -p no:cacheprovider -o addopts='' -o log_cli=false -q --tb=short -ra "$@"
}
run_lab_checks tests/factory/test_{lab_rsi_features,spark_diagnostic_runners,lab_diagnostic_source}.py
run_lab_checks \
  tests/factory/test_{lab_async_gateway,lab_compiled_abi,lab_compiled_contracts,lab_compiled_delivery,lab_concurrent_reads}.py \
  tests/factory/test_{lab_control_e2e,lab_control_history,lab_control_policy,lab_control_service,lab_control_targets,lab_deploy_spark}.py \
  tests/factory/test_{lab_device_dispatch,lab_device_experiments,lab_device_heartbeat,lab_device_queue,lab_device_v2}.py \
  tests/factory/test_{lab_discord_notifications,lab_dispatcher,lab_dispatcher_manager,lab_evidence,lab_forwarded_http_e2e,lab_http}.py \
  tests/factory/test_{lab_manager,lab_manager_e2e_issues,lab_manager_readiness,lab_measurement_index,lab_model_routing,lab_observed_report}.py \
  tests/factory/test_{lab_protocol_schemas,lab_queue_api,lab_queue_storage,lab_report_context,lab_report_receipts,lab_report_subject_notifications}.py \
  tests/factory/test_{lab_report_wait,lab_sol_integration,lab_source_models,spark_command_adapter,spark_engine_routes}.py
COCKPIT_TEST_BUILT_SPA=1 run_lab_checks --confcutdir=tests/factory \
  tests/factory/test_{cockpit_tailnet_server,cockpit_benchmark_provenance,factory_cockpit_http,cockpit_issue_425}.py \
  tests/factory/test_cockpit_ux_e2e.py::test_issue_425_quant_kv_batch_progress_and_bridge_quota_banner
```

The first V2 run exposed missing RSI advisory coverage in the protocol
fixture and JSON schema. The same test failed against unmodified M2.
The updated test posts an actual advisory, checks every sender and message
kind, and verifies that the thread remains reported. The runtime permissions
are unchanged. After rebasing on #438, the V2 suite ran in four groups with
separate temporary directories. Applying the patch to a clean export of the relevant M2 files
and running V1 plus `tests/factory/test_lab_protocol_schemas.py` in the
Factory workflow environment passed all 60 tests.

For V4 set `FACTORY_LAB_E2E_LLAMA_SERVER` and `FACTORY_LAB_E2E_MODEL` to
the local assets per the [operator guide](../../../../../deploy/lab_agent/README.md#investigate-an-existing-lab-report).
Use an isolated temporary home and loopback HTTP only.

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 NO_PROXY=localhost,127.0.0.1
for hook in 0 1; do
  FACTORY_LAB_E2E_DISCORD=$hook run_lab_checks -s tests/factory/test_lab_rsi_live_e2e.py
done
```

The engine was llama.cpp `ba3c05f`, SHA-256
`93104a3f1294288c66cd857c138cdd03c9a74db3d09cde1e0c2c06c9a99b7197`.
The one-layer F32 GGUF used the llama.cpp SPM vocabulary and synthetic
weights from NumPy seed 121, SHA-256
`8faaa2aa108a1f67b516612bcf98539c6ea0acee496a12ff1c95da4289bc6b02`.
These runs check measurement and delivery. Nsight reported unavailable.
No live Bluezone, GPU, production mailbox or external webhook was used.

## Local review follow-up · 2026-12-21

Tested an isolated candidate on M2 `1826be15a91d59845c4f17dcc572a64602467658`.
The code and schema SHA-256 is `3eb02006bc92af453e9777383e8b21ea1a036dba26620268e7209969de7968a3`
using the diff command above with this base. The earlier V1–V4 counts describe
the original revision.

On PR head `8e4d0d81a`, replacing a streaming or variance result with just
its ID left the report valid and preserved respectively 9 or 10 rows after
rebuild. The candidate rejects both at the agent and manager and indexes
zero rows. It also requires observations for completed sweep, long-context
and profiler probes. The profiler fixture simulates the capture tool.
V2 receipts bind attachment IDs to the hashed report envelope. The four
delivery cases again index both expected measurements after restart.

Use the environment and `run_lab_checks` helper above with the Factory test
dependencies. For Cockpit, use the web dependencies, built SPA and Chromium
with a standard temporary directory under `/tmp`. The first run used a
`/run/user` path and lacked the web dependencies. Two path redaction
assertions and one import failed on both clean M2 and the candidate. The
browser cases skipped until the browser was configured.

```bash
run_lab_checks \
  tests/factory/test_{lab_diagnostic_source,lab_measurement_index,lab_rsi_features,lab_protocol_schemas,spark_diagnostic_runners}.py \
  tests/factory/test_{lab_manager_e2e_issues,managed_engine_failure,lab_observed_report,lab_report_receipts,spark_command_adapter}.py \
  tests/factory/test_cockpit_tailnet_server.py::test_lab_bridge_ingests_runs_and_measurements_when_requests_returns_401
COCKPIT_TEST_BUILT_SPA=1 run_lab_checks --confcutdir=tests/factory \
  tests/factory/test_{factory_cockpit_http,cockpit_benchmark_provenance}.py
```

The Lab group passed all 258 checks. The Cockpit group passed all 39,
including the two Chromium cases. The V4 command above passed with both
local notification settings using
the same CPU engine and synthetic model. Linked requests
`labreq-7fbc48229fcd5fb1483fbbee` and `labreq-e04d788f7992fdf7794ad22a`
retained the three timings and five measured runs. GitHub CI on the
updated branch and a real agent wave through Bluezone still need verification.

## Repeat variance verification on 2026-12-22

On PR #439 at `48abcc33e` with the local changes, the worker computes
timing summaries from the stored runs. Collection and index rebuild now
recalculate the sample coefficient of variation from the runs. They reject
a 42% claim for three identical decode rates even when the metric, stats
and measurement record agree. A timing-only rounding bound preserves
reports from older workers that rounded timings after computing the CV.

On Linux with Python 3.12, the focused command below passed 62 tests.
Both V4 local CPU cases passed with the synthetic model, once with
notifications disabled and once with the local webhook fixture enabled.

```bash
python -m pytest tests/factory/test_{lab_diagnostic_source,spark_diagnostic_runners}.py
```

The Factory CI test selection also passed 536 tests on M2 `1071f242d`
with #520 at `458116562` and the local #531 changes. The Bluezone GPU
wave and GitHub CI on the updated branch remain unverified.
