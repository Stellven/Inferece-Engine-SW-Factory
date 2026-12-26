# Verification

## Automated checks

AC-001 to AC-003 passed on Linux on 2026-12-22. Run `python -m pytest -o addopts= -q tests/factory/test_lab_lane_probe.py` for the 13 focused cases. The native capsule, task store, Git checkout and device leases are real. Compiler and GPU I/O are simulated. Coverage includes stale dispatches, repeat polling, changed source, runtime restrictions, incomplete windows, ambiguous markers and cleanup after cancellation or failure.

## Live Bluezone check

AC-004 passed on 2026-12-22 on M2 `693a27089` plus the Lab changes. Task `lane-actor-693a2` used one isolated integration node with explicitly bound Workbench and Lab Manager kits. The Qwen3 Coder 30B A3B Actor had a guided repair prompt and permission to correct one member name. This exercises the Lab tool path. Automatic kit selection and full campaigns remain outside this check.

1. Probe `417e41ac9387` returned the nvcc diagnostic for a deliberately invalid `view_source` member at `ggml-cuda.cu:2469`. The Actor read the file and changed the field to `view_src`.
2. Probe `2b872224f5dd` compiled the new tree with CUDA 13.2. Job `6fb81f0f1a13da27286ce2178e455beb` compared Granite 4.0 H Tiny Q4_K_M on one RTX 4080 SUPER. Only the candidate emitted the requested marker. The two 32-token responses matched stock. The Actor received both rates, 296.35 tok/s for stock and 294.18 tok/s for the candidate (0.9927×). This single screen showed no gain.
3. The job completed with no outstanding leases. Both Actor receipts matched the saved Lab results. The recorded samples also passed the final full-window check.
