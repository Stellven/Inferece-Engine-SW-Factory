# Phase 1 verification · 2026-12-24

Local branch `codex/588-activation-gates` starts at [#602](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/602), commit `81c5c6f3022699e9d020ab22f221b1dd0702900d`. The final container snapshot and Bluezone copy used identical production Python files. The SHA-256 of the sorted `sha256sum` manifest for the ten changed production files is `1a5ce9fca40a30c2abe873df6bf69e50e2654155ebcbe40e19742a1a657c673a`.

| Acceptance | Verification | Observed |
| --- | --- | --- |
| AC-001 | B01 · V01 and V02 | Stock and candidate use one `-lv 4` argument. The same reader serves the probe and the formal visits. |
| AC-002 | B01, B02 · V01 | Missing and empty logs, a disabled flag, matching stock, a hit only during screening and a single missing Tier 2 device all blocked promotion. Screened and resident paths preserved the original stock logs. |
| AC-003 | B02, B03 · V01 | Verified source fixtures distinguished logging, guarded and multiline diagnostics, code after logging, runtime-only changes and no treatment. Fresh replay rejected changed evidence. A faster Tier 2 control with matching output and a missing marker stayed out of both winner selections and the Pareto set. |
| AC-004 | B03 · V02 | Chromium showed two exact first-tier results, one certified result, the active winner and the previous false winner marked `inactive`. |

## V01 · Regression

The first 16 negative and positive controls failed on the base. The final Python 3.12 run in an offline Linux container passed 546 tests. The three built-SPA tests skipped in that container passed in Chromium on Bluezone. Both paired Lab frontend tests passed. An intermediate attempt to replay an existing Agent receipt failed its time check once. Three isolated runs on each revision and both later regression runs passed without changing the time check.

```sh
python -m pytest -p no:cacheprovider -o addopts="" -q --tb=short --log-cli-level=WARNING \
  tests/factory/test_bluezone_screening_regressions.py tests/factory/test_bluezone_fast_screen.py \
  tests/factory/test_bluezone_runtime_prebuild.py tests/factory/test_fresh_bluezone_build_failed.py \
  tests/factory/test_bluezone_wave_dispatch.py tests/factory/test_activation_envelope.py \
  tests/factory/test_lab_gpu_targets.py tests/factory/test_lab_resource_lifecycle.py \
  tests/factory/test_bluezone_wave_verification.py tests/factory/test_fresh_bluezone.py \
  tests/factory/test_cdr_build_streaming.py tests/factory/test_gui_wave_cdr_wiring.py \
  tests/factory/test_combinatorial_cdr_node.py tests/factory/test_fresh_bluezone_kernel_profile.py \
  tests/factory/test_cc_290_roi_scorecard_lifecycle.py::test_device_evidence_is_bound_to_the_target_on_replay tests/factory/test_cdr_matrix_pipeline.py \
  tests/factory/test_cockpit_cdr_endpoint.py tests/factory/test_engineering_report.py \
  tests/factory/test_cockpit_benchmark_provenance.py tests/factory/test_cockpit_evidence_rejection.py --durations=8

# Run with the branch's Vite build and Chromium available.
COCKPIT_TEST_BUILT_SPA=1 python -m pytest -c /dev/null -p no:cacheprovider -q -rs --tb=short \
  tests/factory/test_cockpit_benchmark_provenance.py::test_built_cockpit_benchmark_source_filters_tooltip_and_stale_state \
  tests/factory/test_cockpit_evidence_rejection.py::test_scheduler_shows_evidence_history_and_parent_in_the_matching_row
(cd jiuwenswarm/channels/web/frontend && npm run test:paired-lab)
```

Probe compatibility was checked separately. In a disposable overlay with `lab_lane_probe.py` and its test from [#562](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/562) at `a77d12778`, six cases passed. Four passed their marker verdicts and failed the last assertion on line 206 that forbids `-lv` on formal stock. Requiring one `-lv 4` there gave 10 passes. Use the shared launcher and remove #562's conditional append when rebasing. The probe remains advisory.

```sh
python -m pytest -o addopts="" -q tests/factory/test_lab_lane_probe.py \
  -k "only_treat_a_candidate_marker or incomplete_decode or lane_cannot_supply"
```

## V02 · Real Cockpit and Bluezone

The private loopback Cockpit used the branch's Vite 5.4.21 build and a fixed-input worker selected through `FACTORY_CONTINUOUS_RUN_EXECUTOR`. From Chromium, select Granite 4.0 H Tiny Q4_K_M on `bluezone-sm89`, one iteration and two deliveries, shape `2x1x1`, no carryover, screening or resident reuse. Submit the run, open Live Benchmarking, select the wave and compare the matrix and downloaded Lab report. The isolated harness ran with `runtime/bin/python -B -u browser.py` in the operator's private test directory.

The worker supplied prebuilt Dec 23 four-arm binaries with matched hashes, checked the libraries and source diffs, and called the branch's paired Lab and CDR reporting code. The marker was `mamba_block_fuse: active`. The model hash begins `5a38b08c441a` and stock begins `8f00f68dace4`.

| Arm | Executable SHA-256 prefix | Evidence on two RTX 4080 SUPER cards |
| --- | --- | --- |
| `seed_code_only` | `2656f3fcd8ba` | Both cards hit the marker at both tiers. Stock had no hits. Four exact Tier 2 workloads on each card. Sole certified winner. |
| `iter1_5_mamba_fuse` | `057d86cbfbe0` | Both cards passed Tier 1 parity. Neither hit the marker. The Lab stopped this arm at Tier 1 and the matrix displayed `inactive`. |

Final wave `gui-wave-crun-d29e6aab68d3-iter1`. The Cockpit report link matched the on-disk SHA-256 `913ab7f56d6a1b3b8e8693622b3fb53c2339dcfccae90d9a79334ba92d7ff6be`. All ten device logs matched the recorded statuses. The private service exited and both devices returned to their original memory use.

This exercise covers activation and promotion with pinned binaries. Candidate generation, a live CUDA rebuild, the cold single-stream protocol, live Spark and full #562 integration remain outside this run. The displayed rates use the existing measurement protocol.

# Phase 2 verification · 2026-12-24

## V03 · Sampling and replay

The original implementation failed both cold regressions. The first measured prompt produced two HTTP requests. The Tier 2 server test also exposed reuse across prompts. The corrected runner makes one request, even if another request would double the rate. A missing timing, token count mismatch or invalid arrival interval ends that sample.

| Acceptance | Verification | Observed |
| --- | --- | --- |
| AC-005 | B04 · V03 | One stream provided the signature, timestamps and draft counters. Multi-token chunks excluded the entire first chunk. Fresh replay rejected a paired sample, a changed duration and an invalid first chunk. |
| AC-006 | B05 · V03 | On each GPU, stock preceded the same finalists twice. The tests rejected a changed binary, a lost second-round marker, a missing or reused context, a changed launcher and an out-of-order receipt. Speculative resident visits started new processes. |
| AC-007 | B06 · V03 | Different rates yielded a mean of 110 and sample deviation of 14.14 for 100 and 120 tok/s. The two repeats preserved 17 accepted tokens out of 44 proposed. Altering one token reduced the matching count to one and prevented certification. |
| AC-008 | B04–B06 · V04 | Two Chromium campaigns returned the same winner and excluded the inactive control. Per campaign the logs showed 64 independent servers and 64 requests. |

Run V01 with the two additional suites `tests/factory/test_engine_wave_feedback.py` and `tests/factory/test_engine_experiment_worker.py`. The offline Python 3.12 suite passed 558 tests in 79.79 seconds. All three skipped built-SPA cases passed in Chromium on Bluezone. Both Paired Lab frontend tests passed. The final test snapshot and Bluezone service used the same eleven changed production files. Their sorted SHA-256 manifest has digest `20456c323bcd707a8e0246caa40a3452c3a8afed72899c5334c325351c50a231`.

For #562 at `a77d12778`, the V01 overlay used the same one-assertion adjustment for the unconditional stock log level. The 12 probe tests selected by `-k "not actor_repairs"` passed, including cancellation and lease cleanup. No change was pushed to #562. Actor repair and integration into the build path remain in phase 3. M2 was at `d7b89baf2` and the #602 base remained at `81c5c6f30`.

## V04 · Cold GUI comparison

Use the same isolated setup as V02 with `runtime/bin/python -B -u cold-browser.py`, one iteration, three deliveries, shape `3x1x1` and resident mode off. The fixed-input executor added the pinned Granite `seed_plus_m6_ngram_mod` arm using the runtime declaration reader. Chromium submitted the wave and checked the winning row, inactive control, report link and digest in Live Benchmarking. The exercise used prebuilt binaries on two RTX 4080 SUPER cards. It did not run the Planner, rebuild CUDA, deploy to shared services or exercise live Spark or resident mode.

| Campaign | Stock tok/s | Seed tok/s | Seed with ngram-mod tok/s | Lab time | Whole wave |
| --- | ---: | ---: | ---: | ---: | ---: |
| `crun-b472c5106e8e` | 292.85 | 334.78 | 309.69 | 73.72 s | 84.16 s |
| `crun-6bcd95475d2f` (final) | 293.02 | 334.01 | 307.55 | 73.83 s | 84.34 s |

The final `seed_code_only` result was 1.14× stock. Both active candidates matched all four Tier 2 outputs on each GPU in each round. The `iter1_5_mamba_fuse` control matched Tier 1 output and was marked `inactive`. Each of the four final `code_gen` ngram observations accepted 9 of 24 proposed tokens. On the first GPU the two rates were 327.66 and 323.47 tok/s. On the second they were 320.38 and 317.13 tok/s.

For each campaign, 20 device logs covered 16 Tier 1 and 48 Tier 2 requests. Every new listener handled exactly one task numbered zero. Each saved stream matched stock token IDs, text and stop reason. The rate reconstructed from token count, first chunk size and elapsed time agreed with the saved client rate. The final report SHA-256 was `10ffa622e213b8f23301466238bcad60a6bae168615eac058031a919af9b5868`. The private service exited and both GPUs returned to their initial memory use.

# Phase 3 verification · 2026-12-24

## V05 · Candidate isolation

The implementation incorporates the managed Actor kit from [#562](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/562) at `a77d12778` on the #602 base. Both the short probe and the formal wave use the cold request and unconditional level 4 logging. The advisory session wraps the managed Controller only. Scheduler combination, dispatch leases and the campaign query interface remain with their respective owners. The integration was checked against M2 `d7b89baf2`, #579 `a891c0615` and #603 `9a13facc6`.

| Acceptance | Verification | Observed |
| --- | --- | --- |
| AC-009 | B07 · V05 | The native capsule test submits an invalid edit, polls the compiler failure, changes the source, polls its new ID and reads the original error again. Cross-dispatch access, arbitrary commands, incomplete decodes and ambiguous stock logs fail closed. No short result completes a node. |
| AC-010 | B08 · V05 | The dispatcher test runs six arms over five source trees. Two arms share one failed compile. The wrong output appears in either tier. A logging-only edit and a missing marker stay inactive. Only the healthy source qualifies. Replaying the receipt preserves the board without another build. |

Reproduce the central regressions in the Linux test environment with

```sh
pytest -o addopts="" -q tests/factory/test_lab_lane_probe.py \
  tests/factory/test_bluezone_screening_regressions.py tests/factory/test_bluezone_fast_screen.py \
  tests/factory/test_fresh_bluezone_build_failed.py tests/factory/test_bluezone_wave_dispatch.py \
  tests/factory/test_lab_build.py
```

The first broader run caught four scorecard failures. Separating usage-only outcomes from a completed mismatch restored negative parity attribution. The subsequent offline Python 3.12 run passed 762 tests in 175.12 seconds. All three skipped built-SPA tests passed in Chromium on Bluezone. Both Paired Lab frontend tests passed. The SHA-256 of the sorted manifest covering the 17 production and kit files was `0f45e86c61885bd8814955d6211fc5da77cd5805fc66091969e6dc2585e9c57e`.

## V06 · CUDA and Chromium on Bluezone

Use Granite 4.0 H Tiny Q4_K_M with f16 KV on two RTX 4080 SUPER cards. The private Chromium session opened the M2 Cockpit on loopback port 19588, selected one managed iteration with four deliveries and resident mode off, then submitted via the run launcher. The private worker supplied four pinned source bundles to the real `dispatch_wave` entry point. It bypassed Planner and Actor generation so both runs had the same source changes. Lab built with CUDA 13.2 under isolation, checked the binaries and libraries, acquired the GPU leases, measured cold streams, published the native report and selected the winner. No shared services were deployed or edited.

The first campaign `crun-75db31366ac5` completed the Lab measurements. The controller rejected the test adapter's winner because it returned the leaderboard row without the verified runtime and source identifiers. Replaying the original evidence produced the same diagnostic ID. The corrected adapter retained the winning source and returned the launch details from the actual contender, following the managed worker contract. The controller's checks stayed intact.

For AC-011, the second run `crun-006a280e0550` started in an empty run directory with a new build cache. Campaign, iteration and attempt all completed. Lab returned a partial receipt covering three measured deliveries out of four, two exact Tier 1 candidates and a single certified Tier 2 winner. The wave took 557.20 s, including 251.27 s of paired measurements overlapping compilation. Chromium verified the result rows, winner, report link, displayed SHA-256 and byte-for-byte agreement between the download and the native report.

| Source tree prefix | Candidate | Observed result |
| --- | --- | --- |
| `7e2c67c8d181` | `G_moe_fuse` | The original 11,513 byte patch failed in `granite-moe-fuse.cu(27)` with incomplete type `ggml_cuda_stream_context`. The matrix showed `build_failed`, with no GPU result. |
| `4322395b7089` | `seed_code_only` | The seed from `4767f8f5a26a` compiled 321 units. Every Tier 2 prompt matched on both GPUs in both rounds, with activation absent on stock. It won at 334.85 vs 292.02 tok/s, or 1.1467×. |
| `1845187762ef` | `granite_neg_ctrl` | Both markers appeared. Output diverged on both GPUs in Tier 1. The matrix showed `parity_failed`. No Tier 2 requests ran for this source. |
| `a7aab54d2888` | `iter1_5_mamba_fuse` | Exact first-tier output with a missing activation marker. The matrix showed `inactive`, and the arm stayed out of Tier 2. |

The 16 device logs covered 48 fresh servers and 48 requests. The audit checked all 12 native evidence digests and reconstructed each rate from one stream. The final Lab report SHA-256 was `0d494b83c3dc12fcf61e9224200dfca74ec3c94bf0fda98758ef2e94fe0e5957`.

### Independent controls

The original `four_arm_gate.py --verify-build` returned a 1.1461× seed with 4/4 parity but rejected it for missing activation. Its server process discarded stderr while `ssm-scan.cu` writes the marker with `fprintf(stderr, ...)`. The formal Lab captured that stream. For a separate check on the second run's builds, a private copy saved stderr and scanned it alongside the log file. Its command line, prompts, warmup, three interleaved rounds and scoring were unchanged. With this diagnostic change, the seed passed 4/4 at 1.1518×, the active negative control failed 0/4, the inactive patch failed activation despite 4/4 output and the broken source failed compilation. These numbers are independent checks. Only the cold Lab samples contributed to the GUI score.

In a separate live check the native Actor capsule submitted the broken patch and received `build_failed` through polling. The same checkout then submitted the seed and got a new ID. Its independent build took 186.28 s and the advisory rate was 334.82 vs 293.76 tok/s. Re-polling preserved each immutable response. The task stayed open, no formal report appeared and the session released its lease and cache. A direct short probe of the three GUI binaries returned `measured`, `output_changed` and `activation_missing` respectively. Only the matching active seed had a speed ratio. A prior short run on the negative control had also rejected inconsistent stream counts. This exercise used fixed source edits with a real tool invocation, without model-generated repairs.

### Catalog and adjacent checks

An additional 23 suites passed 406 checks and failed six. The one deselected test was in V05. The same six failures reproduced on the untouched #602 parent. Two exercise resuming an exhausted Planner catalog, three exercise catalog-wide release records, and one expects the Scheduler to return `ITERATION_EXHAUSTED`.

The base also had a stale Lab Manager release. The default path history stopped at a shallow merge, so the repository reseal tool used the full merge history to locate the exact 1.1.7 predecessor at `796520eb35ffd8ae2af0acaccfc0cdc2920c5cb1`. The new [1.2.0 record](../../../../../jiuwenswarm/factory/ccs/lab-manager-lane-probe-migration.json) matches the files in #562. Linux and Bluezone both returned `verified` for release `7265c5bf212b5526efa7fca6862e760ff584df844fccb7bdcfe9ec78c71846ed`. Lab Manager disappeared from the catalog drift list. The remaining capsule discrepancies belong to other components.

A focused rerun after recording the release passed 239 checks and reproduced the same six baseline failures. The ledger was the only production addition after the cold build. The private service verified its checksum along with the 17 other files. Chromium reopened the completed campaign and checked the same report and winner. Both GPUs returned to idle, the dispatcher reported zero active leases and the private port closed.

### AC-003 follow-up on the updated #596 base

The merged parent rejected malformed new runtime files before importing the bundle. A successful precheck still requires a verified final tree. The new regression cases reproduced a false activation with a semicolon inside a diagnostic string and with a conditional log. Compiled C controls also reproduced both cases. The classifier now masks literals and comments while retaining computations after a log.

With eight faster no-op arms, the only real treatment originally fell outside the shortlist. Known inactive arms now retain a reason on the leaderboard without consuming a slot or producing a GPU receipt. A replay checks the skip against the build. Mixed and all-inactive dispatcher controls passed, including publication and replay. Formal marker evidence still comes from the paired device logs.

## December 29 · M2 6057bf2a3 and #602 893ebc04e

AC-003, AC-009 and AC-010. Use the merged #608 readback helper with the complete Lab outcome set so inactive, failed and Tier-1-only candidates retain their labels without introducing a blank status. Keep the shared runtime precheck and the verified source activation checks together. This branch includes the #562 probe with the isolated compiler diagnostic, executable checks and cold measurements.

The first Linux selection passed 601 of 602. M2 now rejects an unregistered target name used by a negative control. Test cross-target reuse with Bluezone and Spark, then separately assert rejection of the unknown target. All 60 cases passed in test_bluezone_screening_regressions, test_cockpit_598_backend and test_lab_lane_probe with python -m pytest -o addopts="" -q on 1f58df070c82. The actual CUDA wave receipts above refer to the earlier branch and were not regenerated here.
