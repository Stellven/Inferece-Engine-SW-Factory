# Engine Source Map — Quantized Matmul & Dispatch (`llama.cpp` `9048bad8d`)

All file paths and line anchors below are verified against `ggml-org/llama.cpp` commit `9048bad8d6e3a0f9f1726e238e451181c7e02613`.

| Verified Source File (`9048bad8d`) | Key Symbols & Line Anchors | Role in GB10 SM121 Optimization |
| --- | --- | --- |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `2262, 2274, 2279, 2438–2443, 2451, 2496–2505, 2528–2598` | Dense (`ggml_cuda_mul_mat`) and MoE (`ggml_cuda_mul_mat_id`) dispatch between MMVQ, MMQ-few, MMQ, and cuBLAS; fusion & sync predicates. |
| `ggml/src/ggml-cuda/mmvq.cu` | `143–449` (`get_mmvq_mmid_max_batch`, `ggml_cuda_should_use_mmvq`), `mul_mat_vec_q`, `ggml_cuda_op_mul_mat_vec_q` | Quantized matrix-vector kernels & SM121 batch cutoffs for small-batch memory-bound decode. |
| `ggml/src/ggml-cuda/mmvq.cuh` | `MMVQ_MAX_BATCH_SIZE`, declarations | Compiled MMVQ batch ceiling and host/device dispatch interfaces. |
| `ggml/src/ggml-cuda/mmq.cu` | `8, 164, 395` (`ggml_cuda_mul_mat_q`, `ggml_cuda_should_use_mmq`) | Tiled quantized matmul dispatch and eligibility rules. |
| `ggml/src/ggml-cuda/mmq.cuh` | `289, 746, 960, 1038, 1681` (`BLACKWELL_MMA_AVAILABLE`, tile/warp templates) | Core MMQ kernel templates, shared-memory staging, and warp/MMA scheduling. |
| `ggml/src/ggml-cuda/mmq-few.cu` / `mmq-few.cuh` | `799, 909` (`ggml_cuda_mul_mat_q_few`, `ggml_cuda_should_use_mmq_few`) | Few-row tiled quantized matmul for small/medium decode & MoE batch widths. |
| `ggml/src/ggml-cuda/mmq-config-blackwell.cuh` | Blackwell (`sm_120`/`sm_121`) tile/warp configuration | Tile sizes, warps per CTA, and register/shared-memory occupancy tuning for GB10. |
| `ggml/src/ggml-cuda/mmq-load-tiles.cuh` | Quantized tile loaders | Coalesced global-to-shared tile loading and dequantization staging. |
| `ggml/src/ggml-cuda/template-instances/mmq-instance-*.cu` | Per-quantization MMQ instantiations (`q4_k`, `q2_k`, `q8_0`, `iq2_xs`, `iq2_xxs`, `mxfp4`, etc.) | Format-specific template instantiations compiled by `nvcc`. |

## Allowed Mutable Files (CUDA target)

Verified existing files in `9048bad8d`:
- `ggml/src/ggml-cuda/ggml-cuda.cu`
- `ggml/src/ggml-cuda/mmvq.cu`
- `ggml/src/ggml-cuda/mmvq.cuh`
- `ggml/src/ggml-cuda/mmq.cu`
- `ggml/src/ggml-cuda/mmq.cuh`
- `ggml/src/ggml-cuda/mmq-few.cu`
- `ggml/src/ggml-cuda/mmq-few.cuh`
- `ggml/src/ggml-cuda/mmq-config-blackwell.cuh`
- `ggml/src/ggml-cuda/mmq-load-tiles.cuh`
- `ggml/src/ggml-cuda/template-instances/mmq-instance-*.cu`

Optional additive header (only if needed by candidate):
- `ggml/src/ggml-cuda/qmm-switch.cuh` (not present in stock `9048bad8d`)

*(For `target: arm64_cpu`, only `ggml/src/ggml-cpu/arch/arm/quants.c` and `ggml/src/ggml-cpu/ggml-cpu.c` are allowed; for `target: x86_64_cpu`, only `ggml/src/ggml-cpu/arch/x86/quants.c`.)*

## Protected / Read-Only Paths

- `tests/`, `benchmarks/`, `src/`, `include/`, `tools/`, `common/`: strictly forbidden (no test, eval, scoring, or graph/server modifications in this capsule).
- `ggml/src/ggml-cuda/vecdotq.cuh`, `ggml/src/ggml-cuda/convert.cu`, `ggml/src/ggml-cuda/convert.cuh`: reference dot-product and dequantization semantics remain read-only.
