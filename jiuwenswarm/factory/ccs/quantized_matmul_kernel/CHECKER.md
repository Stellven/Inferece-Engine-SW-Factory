# Quantized Matmul Kernel Checker (DGX Spark SM121)

## Job

Verify that the actor's quantized matmul / dispatch patch in the owned `llama.cpp` (`9048bad8d`) checkout is clean, gated, strictly within the allowed `ggml/src/ggml-cuda/` mutable surface, and safe for `sm_121` compilation and `lab_quality` evaluation.

## Verification Rules

1. **Scope & Protection**: Every changed file must be inside the `ALLOWED_PATHS` / `ALLOWED_GLOBS` allowlist in `run.py`. Reject any edit to `tests/`, `benchmarks/`, `src/`, `tools/`, `common/`, `vecdotq.cuh`, or `convert.*`.
2. **No Artificial Line-Count Cap**: Substantive CUDA kernel, tile/warp, staging, and dispatch edits are permitted; judge correctness, numerical safety, and CUDA-graph capture safety rather than diff size.
3. **Gate & Quiet Stock Fallback**: Verify cached `static` `LLAMA_QMM_SWITCH` gating (`default_off` or `default_on`), zero work/logging on the disabled path (`gate_unset_silence`), required INFO markers (`active`, `inactive (`, `stats` with all 5 fields), and safe counter lifetime (`counter_lifetime`).
4. **Allocation Safety**: Any added host allocation must sit behind a recovery/null-check boundary (`allocation_fallback`).
5. **Downstream Quality & Hardware Gates**: Source-stage `verify` establishes static eligibility only. Final acceptance requires clean `sm_121` compilation, paired GB10 throughput measurement, and passing `lab_quality` (≥368 paired GSM8K cases + held-out perplexity ratio).
