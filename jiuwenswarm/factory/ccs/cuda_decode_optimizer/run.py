#!/usr/bin/env python3
"""Source discovery and static checks for DGX Spark (SM121) CUDA decode path & fusion changes."""
from fnmatch import fnmatchcase
import hashlib
import json
import sys

from jiuwenswarm.factory.cc_mimo_tools import (
    added_c_source,
    check_opt_in_source,
    dispatch_actor_tool,
    local_patch_check,
    snapshot_diff,
)

HOOKS = (
    'ggml_cuda_op_rms_norm',
    'ggml_cuda_op_rms_norm_fused',
    'ggml_cuda_op_rms_norm_fused_add',
    'ggml_cuda_op_rms_norm_scale_fused',
    'quantize_row_q8_1_cuda',
    'ggml_cuda_graph_check_compability',
    'ggml_cuda_graph_update_required',
    'ggml_cuda_graph_update_executable',
    'cudaGraphLaunch',
    'ggml_cuda_mul_mat_id',
    'topk_moe_cuda',
    'moe_weighted',
    'llama_context::decode',
    'llama_context::graph_reserve',
    'llm_graph_context::build_norm',
    'llm_graph_context::build_ffn',
    'llm_graph_context::build_moe_ffn',
)

# Verified existing files in ggml-org/llama.cpp commit 9048bad8d6e3a0f9f1726e238e451181c7e02613.
SOURCE_PATHS = (
    'ggml/src/ggml-cuda/ggml-cuda.cu',
    'ggml/src/ggml-cuda/graph.cuh',
    'ggml/src/ggml-cuda/norm.cu',
    'ggml/src/ggml-cuda/norm.cuh',
    'ggml/src/ggml-cuda/quantize.cu',
    'ggml/src/ggml-cuda/quantize.cuh',
    'ggml/src/ggml-cuda/unary.cu',
    'ggml/src/ggml-cuda/unary.cuh',
    'ggml/src/ggml-cuda/binbcast.cu',
    'ggml/src/ggml-cuda/binbcast.cuh',
    'ggml/src/ggml-cuda/rope.cu',
    'ggml/src/ggml-cuda/rope.cuh',
    'ggml/src/ggml-cuda/mmvf.cu',
    'ggml/src/ggml-cuda/mmvf.cuh',
    'ggml/src/ggml-cuda/mmid.cu',
    'ggml/src/ggml-cuda/mmid.cuh',
    'ggml/src/ggml-cuda/topk-moe.cu',
    'ggml/src/ggml-cuda/topk-moe.cuh',
    'ggml/src/ggml-cuda/moe-weighted-reduction.cu',
    'ggml/src/ggml-cuda/moe-weighted-reduction.cuh',
    'src/llama-context.cpp',
    'src/llama-context.h',
    'src/llama-graph.cpp',
    'src/llama-graph.h',
)

# Primary Spark-clean gate; legacy gate kept accepted for backward-compatible replay tests.
GATE_PROFILES = (
    ('LLAMA_CUDA_DECODE_OPT', 'cuda_decode_optimizer'),
    ('LLAMA_BLUEZONE_CUDA_DECODE', 'bluezone_cuda_decode'),
)


def _check_opt_in_any(added: str) -> list[dict]:
    best: list[dict] | None = None
    best_score = -1
    for env_gate, marker_prefix in GATE_PROFILES:
        rows = check_opt_in_source(added, env_gate, marker_prefix)
        score = sum(1 for row in rows if row['status'] == 'pass')
        if score == len(rows):
            return rows
        if score > best_score:
            best = rows
            best_score = score
    return best or check_opt_in_source(added, *GATE_PROFILES[0])


def main() -> None:
    try:
        packet = json.load(sys.stdin)
        capability, inputs = packet['capability'], packet['inputs']
        reply = dispatch_actor_tool(capability, inputs, domain_patterns=HOOKS)
        if reply is None:
            if capability != 'verify':
                raise ValueError('Unknown capability')
            checkout = inputs['checkout']
            patch = local_patch_check(checkout, base_commit=inputs['base_commit'])
            checks = [dict(
                name='local_patch_check',
                status='pass' if patch['passed'] else 'fail',
                detail=dict(diff_sha256=patch['diff_sha256'], issues=patch['issues'][:4]),
            )]
            if patch['passed']:
                outside = [
                    path for path in patch['paths']
                    if not any(fnmatchcase(path, pattern) for pattern in SOURCE_PATHS)
                ]
                checks.append(dict(
                    name='source_scope',
                    status='fail' if outside else 'pass',
                    detail=outside[:12],
                ))
                candidate = snapshot_diff(checkout, base=patch['base_commit'])
                if hashlib.sha256(candidate).hexdigest() != patch['diff_sha256']:
                    raise ValueError('Checkout changed during verification')
                checks.extend(_check_opt_in_any(added_c_source(candidate)))
            for check in checks:
                check['stage'] = 'native CC execution'
            done = all(check['status'] == 'pass' for check in checks)
            reply = dict(outcome='ok', outputs=dict(done=done, checks=checks))
    except (KeyError, OSError, TypeError, ValueError):
        reply = dict(
            outcome='error',
            error=dict(code='INVALID_INPUT', message='Invalid capability request or unreadable or changed checkout'),
        )
    print(json.dumps(reply))


if __name__ == '__main__':
    main()
