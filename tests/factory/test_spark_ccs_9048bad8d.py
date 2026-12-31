"""Verification tests for the DGX Spark (SM121 / llama.cpp 9048bad8d) upgraded CCs."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from jiuwenswarm.factory import cc_declaration, cc_roles, plan_catalog, plan_select

CCS = Path(__file__).resolve().parents[2] / 'jiuwenswarm' / 'factory' / 'ccs'


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ['git', '-C', str(repo), *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def _run_cc(cc_dir: str, packet: dict) -> dict:
    run_py = CCS / cc_dir / 'run.py'
    proc = subprocess.run(
        [sys.executable, '-B', str(run_py)],
        input=json.dumps(packet),
        capture_output=True,
        text=True,
        cwd=run_py.parent,
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout)


def test_plan_catalog_loads_both_spark_ccs_as_realizable_builders():
    cat = plan_catalog.load()
    by_id = cat['capsules']

    for cc_id, cc_dir in (
        ('backend.build_quantized_matmul_kernel', 'quantized_matmul_kernel'),
        ('backend.build_cuda_decode_optimizer', 'cuda_decode_optimizer'),
    ):
        assert cc_id in by_id
        entry = by_id[cc_id]
        assert entry['builder'] is True
        assert entry['realizable'] is True
        assert {'locate_hooks', 'local_patch_check', 'verify'} <= set(entry['capabilities'])
        touches = (entry.get('component') or {}).get('touches') or []
        assert touches
        assert 'factory-bluezone-runtime.json' not in touches
        assert 'ggml/src/ggml-cuda/granite-moe-fuse.cu' not in touches
        assert not any(t.startswith(('tests/', 'benchmarks/')) for t in touches)

        parsed = cc_declaration.parse_declaration((CCS / cc_dir / 'cc.yaml').read_text(encoding='utf-8'))
        actor = cc_roles.release_kit(parsed, CCS / cc_dir, 'actor')
        checker = cc_roles.release_kit(parsed, CCS / cc_dir, 'checker')
        assert {'locate_hooks', 'local_patch_check'} <= set(actor['capabilities'])
        assert 'verify' in checker['capabilities']
        assert 'verify' not in actor['capabilities']


def test_quantized_matmul_kernel_allows_9048bad8d_mmq_files_and_blocks_eval_paths(tmp_path: Path):
    repo = tmp_path / 'llama'
    repo.mkdir()
    _git(repo, 'init', '-q')
    _git(repo, 'config', 'user.name', 'Test')
    _git(repo, 'config', 'user.email', 'test@example.invalid')
    for rel in (
        'ggml/src/ggml-cuda/mmq-few.cu',
        'ggml/src/ggml-cuda/mmq-load-tiles.cuh',
        'ggml/src/ggml-cuda/template-instances/mmq-instance-q4_k.cu',
        'ggml/src/ggml-cuda/vecdotq.cuh',
        'tests/test-eval.cpp',
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('// base\n', encoding='utf-8')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '-qm', 'base')

    # Valid edit touching newly enabled 9048bad8d quantized matmul files
    (repo / 'ggml/src/ggml-cuda/mmq-few.cu').write_text(
        '// base\n'
        'void sm121_dispatch() {\n'
        '    static const char * gate = std::getenv("LLAMA_QMM_SWITCH");\n'
        '    static const bool enabled = gate != nullptr && std::strcmp(gate, "1") == 0;\n'
        '    if (!gate) return;\n'
        '    if (!enabled) {\n'
        '        GGML_LOG_INFO("quantized_matmul_kernel: inactive (disabled)");\n'
        '        return;\n'
        '    }\n'
        '    GGML_LOG_INFO("quantized_matmul_kernel: active arch=121 formats=q4_k");\n'
        '    GGML_LOG_INFO("quantized_matmul_kernel: stats calls=1 vector_path=1 tile_path=0 fallback_path=0 switch_changed=1");\n'
        '}\n',
        encoding='utf-8',
    )
    (repo / 'ggml/src/ggml-cuda/mmq-load-tiles.cuh').write_text('// base\n// tuned sm121 tile load\n', encoding='utf-8')
    (repo / 'ggml/src/ggml-cuda/template-instances/mmq-instance-q4_k.cu').write_text('// base\n// q4_k inst\n', encoding='utf-8')

    reply = _run_cc('quantized_matmul_kernel', {'capability': 'verify', 'inputs': {'checkout': str(repo)}})
    assert reply['outcome'] == 'ok'
    checks = {c['name']: c for c in reply['outputs']['checks']}
    assert checks['allowed_paths']['status'] == 'pass', checks
    assert checks['protected_paths']['status'] == 'pass', checks
    assert reply['outputs']['done'] is True, reply

    # Disallowed edit to test path must fail
    (repo / 'tests/test-eval.cpp').write_text('// tampered\n', encoding='utf-8')
    bad = _run_cc('quantized_matmul_kernel', {'capability': 'verify', 'inputs': {'checkout': str(repo)}})
    bad_checks = {c['name']: c for c in bad['outputs']['checks']}
    assert bad['outputs']['done'] is False
    assert bad_checks['allowed_paths']['status'] == 'fail'
    assert bad_checks['protected_paths']['status'] == 'fail'


@pytest.mark.parametrize(
    ('rel_path', 'gate_env', 'marker', 'expect_done'),
    [
        ('ggml/src/ggml-cuda/norm.cu', 'LLAMA_CUDA_DECODE_OPT', 'cuda_decode_optimizer: active', True),
        ('src/llama-graph.cpp', 'LLAMA_CUDA_DECODE_OPT', 'cuda_decode_optimizer: active', True),
        ('ggml/src/ggml-cuda/ggml-cuda.cu', 'LLAMA_BLUEZONE_CUDA_DECODE', 'bluezone_cuda_decode: active', True),
        ('factory-bluezone-runtime.json', 'LLAMA_CUDA_DECODE_OPT', 'cuda_decode_optimizer: active', False),
        ('ggml/src/ggml-cuda/granite-moe-fuse.cu', 'LLAMA_CUDA_DECODE_OPT', 'cuda_decode_optimizer: active', False),
        ('tests/test-quality.cpp', 'LLAMA_CUDA_DECODE_OPT', 'cuda_decode_optimizer: active', False),
    ],
)
def test_cuda_decode_optimizer_verify_enforces_9048bad8d_whitelist(
    tmp_path: Path, rel_path: str, gate_env: str, marker: str, expect_done: bool,
):
    repo = tmp_path / 'llama'
    repo.mkdir()
    _git(repo, 'init', '-q')
    _git(repo, 'config', 'user.name', 'Test')
    _git(repo, 'config', 'user.email', 'test@example.invalid')
    (repo / 'README.md').write_text('base\n', encoding='utf-8')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '-qm', 'base')
    base = _git(repo, 'rev-parse', 'HEAD')

    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    if rel_path.endswith('.json'):
        target.write_text('{"LLAMA_CUDA_DECODE_OPT": "1"}\n', encoding='utf-8')
    else:
        target.write_text(
            'void decode_opt() {\n'
            f'    static const char * flag = std::getenv("{gate_env}");\n'
            '    if (flag && std::strcmp(flag, "1") == 0) {\n'
            f'        GGML_LOG_INFO("{marker}\\n");\n'
            '    }\n'
            '}\n',
            encoding='utf-8',
        )

    reply = _run_cc('cuda_decode_optimizer', {
        'capability': 'verify',
        'inputs': {'checkout': str(repo), 'base_commit': base},
    })
    assert reply['outcome'] == 'ok', reply
    assert reply['outputs']['done'] is expect_done, reply
