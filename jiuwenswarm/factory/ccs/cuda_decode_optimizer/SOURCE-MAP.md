# Engine Source Map — CUDA Decode Execution Path & Fusion (`llama.cpp` `9048bad8d`)

All file paths and line anchors below are verified against `ggml-org/llama.cpp` commit `9048bad8d6e3a0f9f1726e238e451181c7e02613`.

| Verified Source File (`9048bad8d`) | Key Symbols & Line Anchors | Role in GB10 SM121 Decode Optimization |
| --- | --- | --- |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `796, 817, 2451, 2554, 2918–2921, 3224–3339` | Main CUDA compute dispatch, multi-op fusion matching, CUDA Graph compatibility/capture/update (`ggml_cuda_graph_check_compability`, `ggml_cuda_graph_update_required`). |
| `ggml/src/ggml-cuda/graph.cuh` | `ggml_cuda_graph`, `node_properties`, `ggml_cuda_graph_instance` | CUDA Graph node-property tracking and executable reuse metadata. |
| `ggml/src/ggml-cuda/norm.cu` / `norm.cuh` | `637, 661, 687, 745` (`ggml_cuda_op_rms_norm`, `_scale_fused`, `_fused`, `_fused_add`) | RMSNorm and fused residual-add / scale / multiply kernels. |
| `ggml/src/ggml-cuda/quantize.cu` / `quantize.cuh` | `559` (`quantize_row_q8_1_cuda`) | Q8_1 activation quantization preceding quantized matmul; candidate for norm+quantize fusion. |
| `ggml/src/ggml-cuda/unary.cu` / `unary.cuh` | Elementwise & gated unary activations (SiLU/GELU/SwiGLU) | Lightweight activation kernels that cause unified-memory round-trips when unfused. |
| `ggml/src/ggml-cuda/binbcast.cu` / `binbcast.cuh` | Residual add, mul, broadcast elementwise ops | Adjacent binary ops around norms, projections, and MoE gates. |
| `ggml/src/ggml-cuda/rope.cu` / `rope.cuh` | Rotary positional embedding decode kernels | Small-batch Q/K RoPE kernels on decode path. |
| `ggml/src/ggml-cuda/mmvf.cu` / `mmvf.cuh` | Float matrix-vector decode kernels | Non-quantized decode matvec dispatch and reductions. |
| `ggml/src/ggml-cuda/mmid.cu` / `mmid.cuh` | MoE expert-ID prepass and token-to-expert index mapping | Small-batch MoE dispatch overhead and sync elimination. |
| `ggml/src/ggml-cuda/topk-moe.cu` / `topk-moe.cuh` | `9, 156, 359` (`topk_moe_cuda`, `launch_topk_moe_cuda`) | Fused MoE softmax/sigmoid + top-k expert routing. |
| `ggml/src/ggml-cuda/moe-weighted-reduction.cu` / `moe-weighted-reduction.cuh` | Weighted expert output accumulation | Final MoE expert reduction avoiding extra buffer passes. |
| `src/llama-context.cpp` / `src/llama-context.h` | `2140, 3016, 5074` (`llama_context::decode`, `graph_reserve`) | Decode orchestration, graph reservation, and buffer lifecycle/reuse. |
| `src/llama-graph.cpp` / `src/llama-graph.h` | `1814, 1979, 2204–2252` (`build_norm`, `build_ffn`, `build_moe_ffn`) | Computation graph construction exposing fusible patterns for CUDA backend. |

## Allowed Mutable Files (`SOURCE_PATHS` in `run.py`)

Strictly limited to the 24 verified `9048bad8d` files above:
- `ggml/src/ggml-cuda/{ggml-cuda.cu,graph.cuh,norm.cu,norm.cuh,quantize.cu,quantize.cuh,unary.cu,unary.cuh,binbcast.cu,binbcast.cuh,rope.cu,rope.cuh,mmvf.cu,mmvf.cuh,mmid.cu,mmid.cuh,topk-moe.cu,topk-moe.cuh,moe-weighted-reduction.cu,moe-weighted-reduction.cuh}`
- `src/{llama-context.cpp,llama-context.h,llama-graph.cpp,llama-graph.h}`

## Protected / Disallowed Paths

- `tests/`, `benchmarks/`, `tools/`, `common/`, and any quality-gate / scoring files are strictly forbidden.
- Legacy Bluezone artifacts (`factory-bluezone-runtime.json`, `ggml/src/ggml-cuda/granite-moe-fuse.cu`) do not exist in `9048bad8d` and are rejected by `verify`.
