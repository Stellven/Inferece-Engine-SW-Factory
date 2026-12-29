# Quantized Matmul & Dispatch Optimization for DGX Spark (SM121)

## Hardware Profile & Bottleneck Context

- **Target**: `spark-gb10` — single-GPU NVIDIA GB10 (Blackwell, `sm_121`, ARM64 Grace host), **121 GiB unified LPDDR5x memory**, **273 GB/s peak bandwidth**.
- **Primary Bottleneck**: Single-request and small-batch decode (`batch = 1..8`) is strongly **memory-bandwidth bound**. Quantized weight fetches (`mmvq`, `mmq-few`, `mmq`) dominate step time; unnecessary memory re-reads, sub-optimal warp/tile shapes, register spills, or mis-calibrated `mmvq` ↔ `mmq-few` ↔ `mmq` dispatch cutoffs directly degrade tokens/sec.

## Actor Workflow & Callable Tools

1. **Locate hooks first** with `backend.build_quantized_matmul_kernel.locate_hooks` on the owned `llama.cpp` checkout (`9048bad8d`) to anchor dispatch and kernel sites (`ggml_cuda_should_use_mmvq`, `get_mmvq_mmid_max_batch`, `ggml_cuda_should_use_mmq`, `ggml_cuda_should_use_mmq_few`, `mmq-config-blackwell.cuh`, `mmq-load-tiles.cuh`, `mmvq.cu`, `mmq.cu`).
2. **Design & implement your own C++/CUDA optimization** via `cc_source_edit` strictly within the allowed quantized matmul files (see `SOURCE-MAP.md`). No final code patch is pre-prescribed, and there is **no artificial line-count limit** — judge scope strictly by engineering necessity, cleanliness, and measurable gain on GB10.
3. **Self-check locally** with `backend.build_quantized_matmul_kernel.local_patch_check` before handing off.
4. **Source-only delivery boundary**: deliver the verified diff/commit in the owned checkout (no Factory Docker image build is required here); compilation (`nvcc` `sm_121`) and hardware evaluation run in Lab.

## Optimization Directions to Explore on GB10 (SM121)

- **Quantized Weight Load Coalescing & Dequantization Staging**: Improve coalesced vector loads of contiguous quantized blocks in `mmvq.cu` / `mmq-load-tiles.cuh` / `mmq.cuh` to approach GB10's 273 GB/s unified-memory ceiling while avoiding wasted L2/unified-memory transactions and shared-memory bank conflicts.
- **MMVQ / MMQ-Few / MMQ Dispatch Cutoffs**: Analyze and tune `ggml_cuda_should_use_mmvq`, `get_mmvq_mmid_max_batch`, `ggml_cuda_should_use_mmq_few`, and `ggml_cuda_should_use_mmq` for SM121 (`cc == 1210`) across dense (`MUL_MAT`) and MoE (`MUL_MAT_ID`) batch widths. Ensure dispatch, fusion, and CUDA-graph sync predicates (`ggml_cuda_mul_mat_id_needs_sync`) remain mutually consistent.
- **Blackwell Tile / Warp Geometry & Occupancy**: Tune SM121 tile dimensions, warp counts, launch bounds, and shared-memory vs. register pressure in `mmq-config-blackwell.cuh`, `mmq.cuh`, `mmq-few.cu`, and `template-instances/mmq-instance-*.cu` to minimize register spills and maximize active warps per SM on GB10.
- **Preserve Whole-Step CUDA Graph Capture**: Never introduce per-layer host synchronization inside `ggml_cuda_mul_mat`, `ggml_cuda_mul_mat_id`, `mmvq`, or `mmq` dispatch on decode.

## Gate, Logging & Correctness Boundaries

- **Runtime Gate (`LLAMA_QMM_SWITCH`)**: Honor the task's `activation_policy` (`default_off`: literal `"1"` enables; `default_on`: unset enables, literal `"0"` disables) using a cached `static` `getenv` check on hot paths. On the disabled path, execute stock code untouched with zero extra work and zero `quantized_matmul_kernel:` log lines.
- **Observability Markers** (`GGML_LOG_INFO`, enabled path only):
  - `quantized_matmul_kernel: active arch=<cc> formats=<list>`
  - `quantized_matmul_kernel: inactive (<reason>)`
  - `quantized_matmul_kernel: stats calls=<n> vector_path=<n> tile_path=<n> fallback_path=<n> switch_changed=<n>`
- **Strict Scope & Integrity Guard**:
  - Edit ONLY files inside the verified `llama.cpp` (`9048bad8d`) quantized matmul allowlist in `SOURCE-MAP.md`.
  - **Forbidden**: modifying any test, benchmark, scoring, or quality-gate path (`tests/`, `benchmarks/`, `src/`, `tools/`, `common/`, `vecdotq.cuh`, `convert.*`).
- **Verification Requirements**:
  1. Static checks via `verify` (`done: true`, allowed paths, cached gate, markers, allocation safety).
  2. Clean `nvcc` compilation and linking targeting `sm_121`.
  3. Lossless held-out verification under **`lab_quality`** (≥368 paired GSM8K accuracy cases passing the two-sided 95% Newcombe CI non-inferiority margin + held-out perplexity ratio gate) and paired GB10 throughput measurement against stock under identical launch flags.
