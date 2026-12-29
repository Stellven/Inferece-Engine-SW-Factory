# Quantized Matmul Kernel Builder Guide (DGX Spark SM121)

Target repository pin: `ggml-org/llama.cpp` commit `9048bad8d6e3a0f9f1726e238e451181c7e02613`.
Target hardware: `spark-gb10` (single NVIDIA GB10 GPU, `sm_121`, ARM64 Grace host, 121 GiB unified memory, 273 GB/s bandwidth).

## Objective

Author a real, self-contained C++/CUDA optimization for quantized matrix multiplication (`MMVQ`, `MMQ-few`, `MMQ`) and/or its dispatch logic on GB10 SM121. Both host-side dispatch threshold tuning and device-side kernel/tile/staging optimizations are permitted within the verified `ggml/src/ggml-cuda/` allowlist. Do not rely on a pre-baked patch; inspect the actual `9048bad8d` code first via `locate_hooks` and `cc_source_find`.

## Gate & Quiet Stock Fallback

Keep every candidate path behind a cached `static` `LLAMA_QMM_SWITCH` check:

```cpp
static const char * gate = std::getenv("LLAMA_QMM_SWITCH");
static const bool enabled = gate != nullptr && std::strcmp(gate, "1") == 0;
if (!enabled) {
    // Stock path: zero extra allocations, locks, counter updates, or logs.
}
```

When `activation_policy == default_on`, unset enables the optimization and literal `"0"` restores the quiet stock path.

## Required Markers (Enabled Path Only)

- `quantized_matmul_kernel: active arch=<cc> formats=<list>` (once on first eligible activation)
- `quantized_matmul_kernel: inactive (<reason>)` (if enabled but bypassed/ineligible)
- `quantized_matmul_kernel: stats calls=<n> vector_path=<n> tile_path=<n> fallback_path=<n> switch_changed=<n>` (once at final owner teardown; do not print per-call or leak on unused probes)

## Verification & Quality Bar

1. All edited files must belong to the `9048bad8d` allowlist in `SOURCE-MAP.md` (never touch `tests/`, `benchmarks/`, `src/`, `tools/`, `common/`, or reference `vecdotq.cuh` / `convert.*`).
2. Guard any fallible host allocation with a no-throw boundary and clean fallback to stock.
3. Must compile cleanly with CUDA 13 (`-DCMAKE_CUDA_ARCHITECTURES=121`) and pass `lab_quality` lossless certification (≥368 paired GSM8K cases + perplexity ratio threshold) on DGX Spark before claiming improvement.
