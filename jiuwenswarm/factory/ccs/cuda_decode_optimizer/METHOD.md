# CUDA Decode Execution Path & Operator Fusion Optimization for DGX Spark (SM121)

## Hardware Profile & Bottleneck Context

- **Target**: `spark-gb10` — single-GPU NVIDIA GB10 (Blackwell, `sm_121`, ARM64 Grace host), **121 GiB unified LPDDR5x memory**, **273 GB/s peak bandwidth**.
- **Primary Bottleneck**: In single-request and small-batch decode (`batch = 1..8`), latency is acutely sensitive to two costs:
  1. **Fragmented kernel launches & host-side dispatch overhead** across dozens of transformer/MoE layers when CUDA Graph capture breaks or recaptures unnecessarily.
  2. **Intermediate tensor round-trips through unified memory** caused by unfused adjacent lightweight operations (e.g., residual add + RMSNorm + scale/quantize, gated elementwise activations, RoPE, MoE routing/weighted reduction).

## Actor Workflow & Callable Tools

1. **Anchor decode & fusion hooks first** with `backend.build_cuda_decode_optimizer.locate_hooks` on the owned `llama.cpp` checkout (`9048bad8d`).
2. **Design & author your own C++/CUDA optimization** using `cc_source_edit` strictly within the verified `9048bad8d` mutable whitelist (see `SOURCE-MAP.md`). No final patch is pre-prescribed and there is **no artificial line-count cap**.
3. **Self-verify locally** with `backend.build_cuda_decode_optimizer.local_patch_check` before handing off.
4. **Source-only delivery boundary**: deliver the verified source diff/commit on the owned checkout (no Factory Docker image build is required here); SM121 compilation and hardware evaluation run in Lab.

## Optimization Directions to Explore on GB10 (SM121)

- **Reduce Fragmented Decode Kernel Launches**: Eliminate redundant small-kernel boundaries on the `n_tokens <= 8` decode path in `ggml/src/ggml-cuda/ggml-cuda.cu` and `src/llama-graph.cpp`.
- **Adjacent Lightweight Operator Fusion**: Utilize or extend existing fused kernels (`ggml_cuda_op_rms_norm_fused`, `ggml_cuda_op_rms_norm_fused_add`, `ggml_cuda_op_rms_norm_scale_fused` in `norm.cu`; `quantize.cu`; `unary.cu`; `binbcast.cu`; `rope.cu`; `topk-moe.cu`; `moe-weighted-reduction.cu`) so intermediate activations stay in registers/shared memory instead of writing back to unified memory and reading again. Preserve exact float accumulation, scale/sum rounding, and incomplete-block handling.
- **CUDA Graph Capture & Update Eligibility**: Inspect `ggml_cuda_graph_check_compability`, `ggml_cuda_graph_update_required`, and `ggml_cuda_graph_update_executable` (`ggml-cuda.cu`, `graph.cuh`) to prevent unnecessary graph invalidations, host syncs, or capture fallbacks during steady-state single-GPU decode.
- **Decode Buffer Reuse & Graph Construction**: Optimize decode-time scratch/activation buffer reuse and fusion-friendly graph topology in `src/llama-context.cpp` / `src/llama-graph.cpp` without altering prefill or KV cache semantics.

## Gate, Logging & Correctness Boundaries

- **Opt-In Runtime Gate**: Guard candidate behavior behind a cached literal `LLAMA_CUDA_DECODE_OPT=1` check (`std::getenv("LLAMA_CUDA_DECODE_OPT")`) at the eligible decode entry point, and emit `cuda_decode_optimizer: active` via the native INFO logger (`GGML_LOG_INFO` / `LLAMA_LOG_INFO`) when engaged. Keep unsupported shapes, prefill, and disabled-gate execution on the untouched stock path.
- **Strict Scope & Integrity Guard**:
  - Edit ONLY files in the verified `9048bad8d` `SOURCE_PATHS` whitelist in `SOURCE-MAP.md` / `run.py`.
  - **Forbidden**: touching any test, benchmark, scoring, or quality-gate path (`tests/`, `benchmarks/`, `tools/`, `common/`), or creating legacy Bluezone runtime JSON files (`factory-bluezone-runtime.json`).
- **Verification Requirements**:
  1. Static checks via `verify` (`done: true`, `local_patch_check`, `source_scope`, opt-in gate, INFO marker).
  2. Clean `nvcc` compilation and linking targeting `sm_121`.
  3. Lossless held-out verification under **`lab_quality`** (≥368 paired GSM8K accuracy cases passing the two-sided 95% Newcombe CI non-inferiority margin + held-out perplexity ratio gate) and paired single-GPU GB10 throughput measurement against stock.
