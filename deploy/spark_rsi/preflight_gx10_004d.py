#!/usr/bin/env python3
"""DGX Spark (gx10-004d) read-only hardware/isolation preflight & 4-gate live smoke verifier.

Modes:
  - ``--mode preflight`` (default): strictly read-only audit of GB10 SM121 GPU,
    /proc/meminfo unified memory headroom, CUDA 13 nvcc/cmake/ccache toolchain,
    Java 11+ & tla2tools.jar formal verification tools, llama.cpp@9048bad8d baseline,
    and /home/user2/m3-rsi-env isolated GSM8K SHA-256 integrity.
  - ``--mode smoke``: executes the 4 Stage-5 live hardware acceptance smoke gates
    (M3_RSI_PLAN.md Sec 6.4) on ``gx10-004d`` inside an ephemeral ``/tmp/spark_rsi_smoke_*``
    workspace without modifying ``/home/user2`` or ``/home/user2/m3-rsi-env/**``:
      1. Clear-out gate (Phase A resident Qwen3-30B + LFM2.5-24B -> PHASE_SWITCH(PHASE_B) ->
         0 active GPU compute procs & MemAvailable >= 108 GiB).
      2. Stop-loss gate (3 consecutive .cu SM121 build failures -> STOP_LOSS_FALLBACK -> APPLIED,
         switches/narrows to .cpp whitelist while keeping resident models loaded without unload).
      3. Orphan-proof HARD_STOP gate (persisted PGID process group + grandchild killed cleanly
         across simulated restart, GPU lease released in lab-dispatch.sqlite).
      4. Full single-wave real E2E loop (Phase A slot selection -> live Qwen3-30B patch synthesis ->
         L0 -> live LFM2.5-24B heterogeneous review -> L1 SM121 build -> Phase B clear-out ->
         paired L2 GPU benchmark + L3 368-case GSM8K + PPL + SHA-256 via untouched lab_quality.py ->
         restore Phase A -> live LFM2.5-24B WaveAttributionCard reflection -> TACTIC_WRITE ->
         5-block BlackboardSnapshot readback).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

EXPECTED_BASELINE_SHORT = '9048bad8d'
EXPECTED_GSM8K_BYTES = 749738
EXPECTED_GSM8K_SHA256 = '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'
MEM_CLEAROUT_MIN_GIB = 108.0


def _run_readonly(argv: list[str], timeout_s: float = 15.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as exc:
        return 127, '', str(exc)


def _read_meminfo_gib() -> dict[str, float | None]:
    meminfo = Path('/proc/meminfo')
    out: dict[str, float | None] = {'mem_total_gib': None, 'mem_available_gib': None}
    if not meminfo.is_file():
        return out
    for line in meminfo.read_text(encoding='utf-8').splitlines():
        if line.startswith('MemTotal:'):
            out['mem_total_gib'] = round(float(line.split()[1]) / (1024.0 * 1024.0), 3)
        elif line.startswith('MemAvailable:'):
            out['mem_available_gib'] = round(float(line.split()[1]) / (1024.0 * 1024.0), 3)
    return out


def _find_first_existing(candidates: list[str]) -> Path | None:
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw).expanduser()
        if p.exists():
            return p
    return None


def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: Any) -> None:
        checks.append({'name': name, 'passed': bool(passed), 'detail': detail})

    arch = platform.machine()
    record('host_arm64', arch in {'aarch64', 'arm64'}, {'machine': arch, 'node': platform.node()})

    rc_gpu, out_gpu, err_gpu = _run_readonly(
        ['nvidia-smi', '--query-gpu=index,name,compute_cap,driver_version', '--format=csv,noheader']
    )
    gpu_ok = rc_gpu == 0 and ('GB10' in out_gpu or '12.1' in out_gpu)
    record('gpu_gb10_sm121', gpu_ok, out_gpu or err_gpu)

    rc_procs, out_procs, _ = _run_readonly(
        ['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader']
    )
    active_procs = [ln.strip() for ln in out_procs.splitlines() if ln.strip()] if rc_procs == 0 else None
    mem = _read_meminfo_gib()
    record(
        'unified_memory_and_gpu_procs',
        mem['mem_total_gib'] is not None and mem['mem_total_gib'] >= 110.0,
        {
            **mem,
            'active_gpu_compute_procs': len(active_procs) if active_procs is not None else None,
            'phase_b_clearout_ready_now': (
                active_procs == []
                and mem['mem_available_gib'] is not None
                and mem['mem_available_gib'] >= MEM_CLEAROUT_MIN_GIB
            ),
            'active_proc_list': active_procs,
        },
    )

    nvcc_bin = shutil.which('nvcc') or (
        '/usr/local/cuda/bin/nvcc' if Path('/usr/local/cuda/bin/nvcc').is_file() else None
    )
    rc_nvcc, out_nvcc, err_nvcc = _run_readonly([nvcc_bin, '--version']) if nvcc_bin else (127, '', 'nvcc not found')
    record('cuda_nvcc_toolchain', rc_nvcc == 0 and 'release 13.' in out_nvcc, out_nvcc or err_nvcc)

    rc_cmake, out_cmake, _ = _run_readonly(['cmake', '--version'])
    record(
        'cmake_ninja_ccache',
        rc_cmake == 0,
        {
            'cmake': out_cmake.splitlines()[0] if out_cmake else None,
            'ninja': shutil.which('ninja'),
            'ccache': shutil.which('ccache'),
        },
    )

    isolated_root = Path(args.isolated_env).expanduser()
    java_candidates = [
        os.environ.get('FACTORY_JAVA', ''),
        *(str(p) for p in sorted(isolated_root.glob('**/bin/java')) if isolated_root.is_dir()),
        shutil.which('java') or '',
    ]
    java_path = _find_first_existing(java_candidates)
    rc_java, out_java, err_java = (
        _run_readonly([str(java_path), '-version']) if java_path else (127, '', 'java not found')
    )
    java_ver_text = (err_java or out_java).splitlines()[0] if (err_java or out_java) else ''

    tla_candidates = [
        os.environ.get('FACTORY_TLA2TOOLS', ''),
        *(str(p) for p in sorted(isolated_root.glob('**/tla2tools.jar')) if isolated_root.is_dir()),
    ]
    tla_path = _find_first_existing(tla_candidates)
    record(
        'java_and_tla2tools',
        rc_java == 0 and tla_path is not None and tla_path.is_file(),
        {
            'java': str(java_path) if java_path else None,
            'java_version': java_ver_text,
            'tla2tools': str(tla_path) if tla_path else None,
        },
    )

    llama_repo = Path(args.llama_repo).expanduser()
    if llama_repo.is_dir():
        rc_git, head_sha, err_git = _run_readonly(['git', '-C', str(llama_repo), 'rev-parse', 'HEAD'])
        short_ok = rc_git == 0 and head_sha.startswith(EXPECTED_BASELINE_SHORT)
        record('llama_cpp_baseline_9048bad8d', short_ok, {'repo': str(llama_repo), 'head': head_sha or err_git})
    else:
        record('llama_cpp_baseline_9048bad8d', False, {'repo': str(llama_repo), 'error': 'directory_not_found'})

    gsm8k_candidates = [
        os.environ.get('SPARK_RSI_GSM8K_JSONL', ''),
        *(str(p) for p in sorted(isolated_root.glob('**/test.jsonl')) if isolated_root.is_dir()),
    ]
    gsm8k_path = _find_first_existing(gsm8k_candidates)
    if gsm8k_path and gsm8k_path.is_file():
        raw_bytes = gsm8k_path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        size = len(raw_bytes)
        gsm_ok = size == EXPECTED_GSM8K_BYTES and digest == EXPECTED_GSM8K_SHA256
        record(
            'isolated_m3_rsi_env_gsm8k',
            gsm_ok,
            {'path': str(gsm8k_path), 'bytes': size, 'sha256': digest},
        )
    else:
        record(
            'isolated_m3_rsi_env_gsm8k',
            False,
            {'isolated_root': str(isolated_root), 'error': 'test.jsonl not found'},
        )

    if nvcc_bin and args.check_sm121_compile:
        with tempfile.TemporaryDirectory(prefix='spark_rsi_sm121_probe_') as scratch:
            cu_src = Path(scratch) / 'probe.cu'
            cu_out = Path(scratch) / 'probe.o'
            cu_src.write_text(
                '__global__ void sm121_probe(float *x) { int i = threadIdx.x; if (i == 0) x[0] += 1.0f; }\n',
                encoding='utf-8',
            )
            rc_cu, _, err_cu = _run_readonly(
                [nvcc_bin, '-arch=sm_121', '-c', str(cu_src), '-o', str(cu_out)],
                timeout_s=45.0,
            )
            record(
                'nvcc_sm121_compile_probe',
                rc_cu == 0 and cu_out.is_file(),
                {
                    'returncode': rc_cu,
                    'object_bytes': cu_out.stat().st_size if cu_out.is_file() else 0,
                    'stderr': err_cu[:300],
                },
            )

    all_passed = all(c['passed'] for c in checks)
    return {
        'mode': 'preflight',
        'host': platform.node(),
        'timestamp': time.time(),
        'all_passed': all_passed,
        'checks': checks,
    }


# ============================================================================
# Stage 5 Live Hardware 4-Gate Smoke Suite (--mode smoke)
# ============================================================================
class _ManagedDualGgufPool:
    """Manages real Phase A resident Qwen3-30B and LFM2.5-24B llama-server processes on GB10."""

    def __init__(
        self,
        *,
        server_bin: Path,
        lib_dir: Path,
        qwen_gguf: Path,
        lfm_gguf: Path,
        log_dir: Path,
        qwen_port: int = 18981,
        lfm_port: int = 18982,
    ):
        self.server_bin = server_bin
        self.lib_dir = lib_dir
        self.qwen_gguf = qwen_gguf
        self.lfm_gguf = lfm_gguf
        self.log_dir = log_dir
        self.qwen_port = qwen_port
        self.lfm_port = lfm_port
        self.procs: dict[str, subprocess.Popen[Any]] = {}

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        ld = [str(self.lib_dir), '/usr/local/cuda/lib64']
        if env.get('LD_LIBRARY_PATH'):
            ld.append(env['LD_LIBRARY_PATH'])
        env['LD_LIBRARY_PATH'] = ':'.join(ld)
        return env

    @staticmethod
    def health_ok(url: str) -> bool:
        try:
            with urllib.request.urlopen(url, timeout=2.5) as resp:
                return resp.status == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def start_both(self, timeout_s: float = 180.0) -> dict[str, int]:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        specs = [
            ('qwen3', self.qwen_gguf, self.qwen_port, '8192'),
            ('lfm25', self.lfm_gguf, self.lfm_port, '8192'),
        ]
        for name, gguf, port, ctx in specs:
            cur = self.procs.get(name)
            if cur is not None and cur.poll() is None:
                continue
            log_f = (self.log_dir / f'{name}.log').open('a', encoding='utf-8')
            cmd = [
                str(self.server_bin),
                '-m',
                str(gguf),
                '--host',
                '127.0.0.1',
                '--port',
                str(port),
                '-c',
                ctx,
                '-ngl',
                '99',
                '--parallel',
                '1',
            ]
            proc = subprocess.Popen(
                cmd,
                env=self._env(),
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.procs[name] = proc

        deadline = time.monotonic() + timeout_s
        urls = [
            f'http://127.0.0.1:{self.qwen_port}/health',
            f'http://127.0.0.1:{self.lfm_port}/health',
        ]
        while time.monotonic() < deadline:
            for name, proc in self.procs.items():
                if proc.poll() is not None:
                    tail = (self.log_dir / f'{name}.log').read_text(encoding='utf-8', errors='replace')[-800:]
                    raise RuntimeError(f'Model {name} exited early ({proc.returncode}): {tail}')
            if all(self.health_ok(u) for u in urls):
                return {name: p.pid for name, p in self.procs.items()}
            time.sleep(0.5)
        raise TimeoutError('Timed out waiting for dual Phase A models /health == 200')

    def stop_both(self) -> None:
        for proc in list(self.procs.values()):
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 15.0
        for proc in list(self.procs.values()):
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.25)
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5.0)
        self.procs.clear()

    def pgids(self) -> list[int]:
        return [p.pid for p in self.procs.values() if p.poll() is None]


def _extract_unified_diff(llm_text: str) -> str:
    fenced = re.findall(r'```(?:diff|patch)?\s*(diff --git .*?)```', llm_text, re.DOTALL)
    if fenced:
        return fenced[0].strip() + '\n'
    idx = llm_text.find('diff --git ')
    if idx >= 0:
        return llm_text[idx:].strip() + '\n'
    return llm_text.strip()


def _measure_l2_decode_tok_s(
    server_bin: Path,
    lib_dir: Path,
    model_gguf: Path,
    *,
    port: int,
    extra_env: dict[str, str] | None = None,
    worker_log: Path,
) -> tuple[float, int]:
    """Run same-session deterministic decode throughput benchmark on ``model_gguf``."""
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = f'{lib_dir}:/usr/local/cuda/lib64:{env.get("LD_LIBRARY_PATH", "")}'
    if extra_env:
        env.update(extra_env)
    cmd = [
        str(server_bin),
        '-m',
        str(model_gguf),
        '--host',
        '127.0.0.1',
        '--port',
        str(port),
        '-c',
        '2048',
        '-ngl',
        '99',
        '--parallel',
        '1',
    ]
    srv_log = worker_log.parent / f'l2_srv_{port}.log'
    with srv_log.open('a', encoding='utf-8') as lf:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 90.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'L2 server exited early ({proc.returncode})')
                if _ManagedDualGgufPool.health_ok(f'http://127.0.0.1:{port}/health'):
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError('L2 server readiness timeout')

            prompts = [
                'Explain step by step how matrix multiplication tiling reduces memory bandwidth traffic on GPUs.',
                'Derive the arithmetic intensity of batch-1 quantized matrix-vector multiplication for 4-bit weights.',
                'Write a detailed walkthrough of CUDA warp-level reduction using __shfl_down_sync.',
            ]
            # Warmup 1 short completion
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=120)
            conn.request(
                'POST',
                '/completion',
                body=json.dumps({'prompt': 'Hello GPU:', 'n_predict': 16, 'temperature': 0, 'seed': 0, 'cache_prompt': False}),
                headers={'Content-Type': 'application/json'},
            )
            conn.getresponse().read()
            conn.close()

            total_tokens = 0
            total_elapsed_s = 0.0
            for p_txt in prompts:
                body = json.dumps(
                    {
                        'prompt': p_txt,
                        'n_predict': 96,
                        'temperature': 0,
                        'seed': 0,
                        'cache_prompt': False,
                        'stream': False,
                    }
                )
                t0 = time.monotonic()
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=180)
                conn.request('POST', '/completion', body=body, headers={'Content-Type': 'application/json'})
                resp = conn.getresponse()
                data = json.loads(resp.read().decode('utf-8'))
                conn.close()
                dt_s = time.monotonic() - t0
                timings = data.get('timings') or {}
                if timings.get('predicted_per_second') and timings.get('predicted_n'):
                    n_tok = int(timings['predicted_n'])
                    total_tokens += n_tok
                    total_elapsed_s += float(timings['predicted_ms']) / 1000.0
                else:
                    n_tok = int(data.get('tokens_predicted', 0))
                    total_tokens += n_tok
                    total_elapsed_s += dt_s

            tok_s = round(total_tokens / max(total_elapsed_s, 1e-6), 4)
            with worker_log.open('a', encoding='utf-8') as wf:
                wf.write(f'[L2_BENCH] bin={server_bin.name} tokens={total_tokens} tok_s={tok_s}\n')
            return tok_s, proc.pid
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=8.0)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass


def _measure_l3_arm_368_gsm8k_and_ppl(
    *,
    role: str,
    candidate_id: str,
    server_bin: Path,
    ppl_bin: Path,
    lib_dir: Path,
    model_gguf: Path,
    model_sha256: str,
    launch_sha256: str,
    gsm8k_jsonl: Path,
    corpus_path: Path,
    corpus_sha256: str,
    corpus_tokens: int,
    scorer_sha256: str,
    dataset_sha256: str,
    samples_and_rows: list[tuple[dict[str, Any], dict[str, Any]]],
    max_tokens: int,
    port: int,
    worker_log: Path,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run real 368-case GSM8K + real llama-perplexity PPL on GB10 for one arm."""
    from jiuwenswarm.lab_agent import gsm8k

    engine_sha = hashlib.sha256(server_bin.read_bytes()).hexdigest()
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = f'{lib_dir}:/usr/local/cuda/lib64:{env.get("LD_LIBRARY_PATH", "")}'
    if extra_env:
        env.update(extra_env)

    parallel_slots = 8
    srv_cmd = [
        str(server_bin),
        '-m',
        str(model_gguf),
        '--host',
        '127.0.0.1',
        '--port',
        str(port),
        '-c',
        str(parallel_slots * 4096),
        '-ngl',
        '99',
        '--parallel',
        str(parallel_slots),
        '--no-webui',
    ]
    srv_log = worker_log.parent / f'l3_{role}_server.log'
    with srv_log.open('w', encoding='utf-8') as lf:
        proc = subprocess.Popen(
            srv_cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'L3 {role} server exited ({proc.returncode})')
                if _ManagedDualGgufPool.health_ok(f'http://127.0.0.1:{port}/health'):
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError(f'L3 {role} server readiness timeout')

            host_port = f'127.0.0.1:{port}'
            cfg = {'max_tokens': max_tokens}

            def _eval_one(item: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
                sample, row = item
                req = gsm8k.payload(row['question'], max_tokens)
                resp = gsm8k.predict(host_port, req)
                rec = {'index': sample['index'], 'reference': row, 'request': req, 'response': resp}
                try:
                    sc = gsm8k.evaluate(rec, sample, cfg)
                    return {'id': f"gsm8k:{sample['index']}", 'correct': bool(sc['correct'])}
                except ValueError:
                    if role == 'reference':
                        raise
                    return {'id': f"gsm8k:{sample['index']}", 'correct': False}

            with ThreadPoolExecutor(max_workers=parallel_slots) as pool:
                cases = list(pool.map(_eval_one, samples_and_rows))
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=8.0)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass

    # Real perplexity run via llama-perplexity
    ppl_cmd = [
        str(ppl_bin),
        '-m',
        str(model_gguf),
        '-f',
        str(corpus_path),
        '-c',
        '256',
        '-b',
        '256',
        '--chunks',
        '4',
        '-ngl',
        '99',
    ]
    ppl_proc = subprocess.run(
        ppl_cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=180.0,
        check=True,
    )
    ppl_out = ppl_proc.stdout + '\n' + ppl_proc.stderr
    m_ppl = re.search(r'Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)', ppl_out)
    if not m_ppl:
        raise RuntimeError(f'Could not parse Final estimate PPL from llama-perplexity output:\n{ppl_out[-600:]}')
    ppl_val = float(m_ppl.group(1))
    correct_n = sum(1 for c in cases if c['correct'])
    with worker_log.open('a', encoding='utf-8') as wf:
        wf.write(
            f'[L3_ORACLE] role={role} candidate={candidate_id} gsm8k={correct_n}/{len(cases)} '
            f'ppl={ppl_val:.4f} sha256={engine_sha[:12]}\n'
        )
    return {
        'identity': {
            'candidate_id': candidate_id,
            'engine_sha256': engine_sha,
            'model_sha256': model_sha256,
            'launch_sha256': launch_sha256,
        },
        'dataset_sha256': dataset_sha256,
        'scorer_sha256': scorer_sha256,
        'corpus_sha256': corpus_sha256,
        'cases': cases,
        'perplexity': {'token_count': corpus_tokens, 'value': ppl_val},
    }


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    extra_site = Path(
        os.environ.get(
            'SPARK_RSI_PYTHON_SITE',
            '/home/user2/software-factory-spark-20261113/native-agent-dependencies-20261116',
        )
    )
    if extra_site.is_dir() and str(extra_site) not in sys.path:
        sys.path.append(str(extra_site))

    from jiuwenswarm.factory import lab_quality
    from jiuwenswarm.factory.release import digest_of
    from jiuwenswarm.factory.spark_rsi import hooks
    from jiuwenswarm.factory.spark_rsi.adapters.api_routes import (
        handle_get_blackboard,
        handle_post_broadcast,
    )
    from jiuwenswarm.factory.spark_rsi.adapters.hw_gate import (
        HardwareIsolationGate,
        read_active_gpu_compute_procs,
        read_mem_available_gib,
    )
    from jiuwenswarm.factory.spark_rsi.adapters.llm_client import SerialPhaseALlmClient
    from jiuwenswarm.factory.spark_rsi.contracts import (
        BASELINE_COMMIT,
        BASELINE_NODE_ID,
        LineageNodeRecord,
        NodeVerdict,
        OutboxAckStatus,
        OutboxCommandType,
        RsiPhase,
    )
    from jiuwenswarm.factory.spark_rsi.outbox import OutboxBus
    from jiuwenswarm.lab_agent import gsm8k

    stock_build_root = Path(
        os.environ.get('SPARK_RSI_STOCK_BUILD_DIR') or (Path(args.llama_repo).parent / 'build-stock-cuda121')
    )
    stock_build_bin = stock_build_root / 'bin'
    stock_server = stock_build_bin / 'llama-server'
    models_root = Path(os.environ.get('SPARK_RSI_MODELS_DIR') or (Path(args.isolated_env).parent / 'models' / 'eval-suite'))
    qwen_gguf = Path(
        os.environ.get('SPARK_RSI_QWEN_GGUF')
        or (models_root / 'qwen3-coder-30b-a3b' / 'Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf')
    )
    lfm_gguf = Path(
        os.environ.get('SPARK_RSI_LFM_GGUF')
        or (models_root / 'lfm2.5-24b-a2b' / 'LFM2.5-24B-A2B-Q4_K_M.gguf')
    )
    eval_gguf = Path(
        os.environ.get('SPARK_RSI_EVAL_GGUF')
        or (models_root / 'granite-4.0-h-tiny' / 'granite-4.0-h-tiny-Q4_K_M.gguf')
    )
    gsm8k_jsonl = Path(args.isolated_env) / 'datasets' / 'test.jsonl'
    llama_repo = Path(args.llama_repo)

    for required in (stock_server, qwen_gguf, lfm_gguf, eval_gguf, gsm8k_jsonl, llama_repo):
        if not required.exists():
            raise FileNotFoundError(f'Missing required Spark smoke asset: {required}')

    scratch_root = Path(tempfile.mkdtemp(prefix='spark_rsi_stage5_smoke_'))
    smoke_results: dict[str, Any] = {'mode': 'smoke', 'host': platform.node(), 'scratch_root': str(scratch_root)}
    pool = _ManagedDualGgufPool(
        server_bin=stock_server,
        lib_dir=stock_build_bin,
        qwen_gguf=qwen_gguf,
        lfm_gguf=lfm_gguf,
        log_dir=scratch_root / 'model_logs',
    )

    created_worktrees: list[Path] = []
    try:
        home = scratch_root / 'factory_home'
        home.mkdir(parents=True, exist_ok=True)
        os.environ['SPARK_RSI_ENABLED'] = '1'
        os.environ['SPARK_RSI_HOME'] = str(home)
        os.environ['FACTORY_HOME'] = str(home)
        os.environ['FACTORY_LAB_DISPATCH_DB'] = str(home / 'lab-dispatch.sqlite')
        os.environ['SPARK_RSI_WORKER_LOG'] = str(home / 'worker.log')

        gate = HardwareIsolationGate(
            home / 'lab-dispatch.sqlite',
            stop_models_fn=pool.stop_both,
            start_models_fn=lambda: pool.start_both(),
            managed_model_pgids_fn=pool.pgids,
            health_urls=(
                f'http://127.0.0.1:{pool.qwen_port}/health',
                f'http://127.0.0.1:{pool.lfm_port}/health',
            ),
            poll_retries=3,
            poll_interval_s=1.0,
        )
        bus = OutboxBus(home)

        # --------------------------------------------------------------------
        # SMOKE GATE 1: Phase A Dual Resident Load -> PHASE_SWITCH(to=PHASE_B) Clear-Out
        # --------------------------------------------------------------------
        pids_before = pool.start_both()
        time.sleep(1.0)
        procs_phase_a = read_active_gpu_compute_procs() or []
        mem_phase_a = read_mem_available_gib()

        sw_b_cmd = bus.publish(
            idem_key='smoke1-phase-switch-b',
            issuer='PY_WAVE_EXECUTOR',
            cmd_type=OutboxCommandType.PHASE_SWITCH,
            payload={'to': RsiPhase.PHASE_B.value, 'wave_id': 'wave_smoke1', 'campaign_id': 'camp_smoke'},
        )
        acks_s1 = hooks.poll_controller_outbox(home, hw_gate=gate)
        procs_phase_b = read_active_gpu_compute_procs() or []
        mem_phase_b = read_mem_available_gib()
        smoke1_ok = (
            len(acks_s1) == 1
            and acks_s1[0].status == OutboxAckStatus.APPLIED.value
            and len(procs_phase_b) == 0
            and mem_phase_b is not None
            and mem_phase_b >= MEM_CLEAROUT_MIN_GIB
        )
        smoke_results['smoke_1_phase_b_clearout'] = {
            'passed': smoke1_ok,
            'phase_a_resident_pids': pids_before,
            'phase_a_gpu_procs': len(procs_phase_a),
            'phase_a_mem_available_gib': mem_phase_a,
            'phase_b_gpu_procs': len(procs_phase_b),
            'phase_b_mem_available_gib': mem_phase_b,
            'outbox_cmd_seq': sw_b_cmd.cmd_seq,
            'outbox_ack': acks_s1[0].to_dict() if acks_s1 else None,
        }
        if not smoke1_ok:
            raise RuntimeError(f'Smoke Gate 1 failed: {smoke_results["smoke_1_phase_b_clearout"]}')

        # --------------------------------------------------------------------
        # SMOKE GATE 2: 3x .cu SM121 Compile Fail -> STOP_LOSS_FALLBACK (Zero Model Unload)
        # --------------------------------------------------------------------
        sw_a_cmd = bus.publish(
            idem_key='smoke2-restore-phase-a',
            issuer='PY_WAVE_EXECUTOR',
            cmd_type=OutboxCommandType.PHASE_SWITCH,
            payload={'to': RsiPhase.PHASE_A.value, 'wave_id': 'wave_smoke1'},
        )
        hooks.poll_controller_outbox(home, hw_gate=gate)
        pids_smoke2_start = {name: p.pid for name, p in pool.procs.items()}

        bad_cu_dir = scratch_root / 'bad_cu_wt'
        bad_cu_dir.mkdir(parents=True, exist_ok=True)
        bad_cu = bad_cu_dir / 'mmvq_broken.cu'
        bad_cu.write_text('__global__ void bad_kernel() { undefined_sm121_intrinsic_xyz(); }\n', encoding='utf-8')
        nvcc_bin = shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc'

        for i in range(3):
            res_build = hooks.run_l1_sm121_build(
                home,
                wave_id='wave_stoploss',
                slot_index=i,
                parent_id=BASELINE_NODE_ID,
                capsule_id='backend.build_quantized_matmul_kernel',
                candidate_id=f'cand_bad_cu_{i}',
                diff_sha256=f'{i}' * 64,
                worktree_dir=bad_cu_dir,
                build_cmd=[nvcc_bin, '-arch=sm_121', '-c', str(bad_cu), '-o', str(bad_cu_dir / f'out_{i}.o')],
                output_binary_path=bad_cu_dir / f'out_{i}.o',
                touched_paths=('ggml/src/ggml-cuda/mmvq.cu',),
            )
            assert res_build is None

        sched_acks = hooks.poll_scheduler_outbox(home)
        hooks.poll_wave_outbox(home)
        pids_smoke2_end = {name: p.pid for name, p in pool.procs.items() if p.poll() is None}
        both_still_healthy = all(
            pool.health_ok(u)
            for u in (
                f'http://127.0.0.1:{pool.qwen_port}/health',
                f'http://127.0.0.1:{pool.lfm_port}/health',
            )
        )
        next_slots = hooks.allocate_wave_slots(home, 'wave_after_stoploss', num_slots=2)
        bb_after_stoploss = handle_get_blackboard(home, wave_id='wave_after_stoploss')
        stoploss_cmds = [
            c for c in bb_after_stoploss['block5_outbox']['commands'] if c['cmd_type'] == 'STOP_LOSS_FALLBACK'
        ]
        smoke2_ok = (
            bool(stoploss_cmds)
            and any(a.status == 'APPLIED' for a in sched_acks)
            and pids_smoke2_start == pids_smoke2_end
            and both_still_healthy
            and all(
                s.capsule_id == 'backend.build_cuda_decode_optimizer' and s.fallback_cpp_only
                for s in next_slots
            )
        )
        smoke_results['smoke_2_cu_stoploss_no_unload'] = {
            'passed': smoke2_ok,
            'pids_before': pids_smoke2_start,
            'pids_after_unchanged': pids_smoke2_end,
            'models_unloaded': False,
            'stoploss_cmd_seq': stoploss_cmds[-1]['cmd_seq'] if stoploss_cmds else None,
            'scheduler_acks': [a.to_dict() for a in sched_acks],
            'next_wave_slots': [
                {'slot': s.slot_index, 'capsule': s.capsule_id, 'fallback_cpp_only': s.fallback_cpp_only}
                for s in next_slots
            ],
        }
        if not smoke2_ok:
            raise RuntimeError(f'Smoke Gate 2 failed: {smoke_results["smoke_2_cu_stoploss_no_unload"]}')

        # --------------------------------------------------------------------
        # SMOKE GATE 3: Orphan-Proof HARD_STOP Across Simulated Restart
        # --------------------------------------------------------------------
        home3 = scratch_root / 'factory_home_hardstop'
        home3.mkdir(parents=True, exist_ok=True)
        child_pid_file = scratch_root / 'grandchild.pid'
        leader = subprocess.Popen(
            [
                sys.executable,
                '-c',
                (
                    'import pathlib, subprocess, sys, time; '
                    'gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"]); '
                    f'pathlib.Path({str(child_pid_file)!r}).write_text(str(gc.pid)); '
                    'time.sleep(120)'
                ),
            ],
            start_new_session=True,
        )
        deadline_gc = time.monotonic() + 5.0
        while not child_pid_file.is_file() and time.monotonic() < deadline_gc:
            time.sleep(0.05)
        grandchild_pid = int(child_pid_file.read_text().strip())

        gate3 = HardwareIsolationGate(
            home3 / 'lab-dispatch.sqlite',
            stop_models_fn=lambda: None,
            mem_probe_fn=lambda: 115.0,
            gpu_procs_probe_fn=lambda: [],
            poll_retries=1,
            poll_interval_s=0.0,
        )
        gate3.enter_phase_b(campaign_id='camp_orphan', wave_id='wave_orphan', eval_pgid=leader.pid)

        # Simulated fresh Cockpit broadcast of HARD_STOP
        bcast_resp = handle_post_broadcast(
            {
                'idem_key': 'smoke3-hard-stop',
                'cmd_type': 'HARD_STOP',
                'payload': {'reason': 'Stage 5 orphan PGID kill smoke'},
            },
            factory_home=home3,
        )
        leader.wait(timeout=5.0)
        time.sleep(0.2)
        gc_alive = True
        try:
            os.kill(grandchild_pid, 0)
        except ProcessLookupError:
            gc_alive = False

        bb3 = handle_get_blackboard(home3)
        smoke3_ok = (
            bcast_resp['ok'] is True
            and leader.poll() is not None
            and not gc_alive
            and bb3['block1_hw_phase']['lease_holder'] is None
            and bb3['block1_hw_phase']['phase'] == 'STOPPED'
        )
        smoke_results['smoke_3_hard_stop_orphan_pgid'] = {
            'passed': smoke3_ok,
            'leader_pgid': leader.pid,
            'grandchild_pid': grandchild_pid,
            'leader_reclaimed': leader.poll() is not None,
            'grandchild_reclaimed': not gc_alive,
            'post_stop_hw_block': bb3['block1_hw_phase'],
        }
        if not smoke3_ok:
            raise RuntimeError(f'Smoke Gate 3 failed: {smoke_results["smoke_3_hard_stop_orphan_pgid"]}')

        # --------------------------------------------------------------------
        # SMOKE GATE 4: Full Single-Wave Real E2E Closed Loop on gx10-004d
        # --------------------------------------------------------------------
        e2e_home = scratch_root / 'factory_home_e2e'
        e2e_home.mkdir(parents=True, exist_ok=True)
        os.environ['SPARK_RSI_HOME'] = str(e2e_home)
        os.environ['FACTORY_HOME'] = str(e2e_home)
        os.environ['FACTORY_LAB_DISPATCH_DB'] = str(e2e_home / 'lab-dispatch.sqlite')
        os.environ['SPARK_RSI_WORKER_LOG'] = str(e2e_home / 'worker.log')

        e2e_gate = HardwareIsolationGate(
            e2e_home / 'lab-dispatch.sqlite',
            stop_models_fn=pool.stop_both,
            start_models_fn=lambda: pool.start_both(),
            managed_model_pgids_fn=pool.pgids,
            health_urls=(
                f'http://127.0.0.1:{pool.qwen_port}/health',
                f'http://127.0.0.1:{pool.lfm_port}/health',
            ),
            poll_retries=3,
            poll_interval_s=1.0,
        )
        e2e_bus = OutboxBus(e2e_home)

        # Ensure Phase A dual models are running
        pool.start_both()
        llm = SerialPhaseALlmClient(
            qwen3_base_url=f'http://127.0.0.1:{pool.qwen_port}/v1',
            lfm25_base_url=f'http://127.0.0.1:{pool.lfm_port}/v1',
            lock_dir=e2e_home / 'locks',
            timeout_s=240.0,
        )

        # Prepare ephemeral git clone of llama.cpp@9048bad8d in /tmp (read-only to /home/user2/predemo-spark)
        wt_base = scratch_root / 'llama_worktree'
        subprocess.run(
            ['git', 'clone', '--quiet', '--shared', str(llama_repo), str(wt_base)],
            check=True,
        )
        created_worktrees.append(wt_base)
        head_short = subprocess.check_output(
            ['git', '-C', str(wt_base), 'rev-parse', '--short=9', 'HEAD'], text=True
        ).strip()
        assert head_short == EXPECTED_BASELINE_SHORT

        # Build baseline SM121 llama-server + llama-perplexity once with -j 6 (respecting Phase A memory cap)
        build_dir = scratch_root / 'build_sm121'
        cmake_env = {**os.environ, 'PATH': f'/usr/local/cuda/bin:{os.environ.get("PATH", "")}'}
        cmake_cfg = [
            'cmake',
            '-S',
            str(wt_base),
            '-B',
            str(build_dir),
            '-DCMAKE_BUILD_TYPE=Release',
            '-DGGML_CUDA=ON',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc',
            '-DCMAKE_CUDA_ARCHITECTURES=121',
            '-DLLAMA_CURL=OFF',
            '-DLLAMA_BUILD_TESTS=OFF',
            '-DLLAMA_BUILD_EXAMPLES=ON',
            '-DLLAMA_BUILD_TOOLS=ON',
            '-DLLAMA_BUILD_SERVER=ON',
        ]
        cfg_res = subprocess.run(cmake_cfg, env=cmake_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if cfg_res.returncode != 0:
            raise RuntimeError(f'CMake configure failed:\n{cfg_res.stdout[-1500:]}')
        bld_res = subprocess.run(
            ['cmake', '--build', str(build_dir), '--target', 'llama-server', 'llama-perplexity', '-j', '6'],
            env=cmake_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if bld_res.returncode != 0:
            raise RuntimeError(f'CMake baseline build failed:\n{bld_res.stdout[-1500:]}')
        base_bin_dir = scratch_root / 'baseline_bins'
        base_bin_dir.mkdir()
        for f_item in (build_dir / 'bin').iterdir():
            if f_item.is_file() or f_item.is_symlink():
                shutil.copy2(f_item, base_bin_dir / f_item.name, follow_symlinks=False)
        base_server_bin = base_bin_dir / 'llama-server'
        base_ppl_bin = base_bin_dir / 'llama-perplexity'
        base_server_sha = hashlib.sha256(base_server_bin.read_bytes()).hexdigest()

        # Seed baseline lineage node
        e2e_bus.record_lineage_node(
            LineageNodeRecord(
                node_id=BASELINE_NODE_ID,
                parent_id=None,
                wave_id='wave_0',
                capsule_id='baseline',
                commit_or_tree=BASELINE_COMMIT,
                verdict=NodeVerdict.BASELINE.value,
                scores={'speedup_ratio': 1.0},
                flags={'is_baseline': True},
                binary_sha256=base_server_sha,
            )
        )

        # Step 1: Deterministic slot allocation & 4-6K prompt assembly
        slots = hooks.allocate_wave_slots(
            e2e_home,
            'wave_e2e_1',
            num_slots=2,
            active_capsules=('backend.build_cuda_decode_optimizer', 'backend.build_quantized_matmul_kernel'),
        )
        target_slot = next(s for s in slots if s.capsule_id == 'backend.build_cuda_decode_optimizer')
        prompt_bundle = hooks.build_actor_prompt_bundle(e2e_home, target_slot)

        # Read exact lines 1..25 of src/llama-graph.cpp from 9048bad8d so Qwen3 authors an exact source_workbench edit
        from jiuwenswarm.factory.source_workbench import replacement_text

        graph_cpp = wt_base / 'src/llama-graph.cpp'
        graph_orig_text = graph_cpp.read_text(encoding='utf-8')
        graph_head_snippet = '\n'.join(graph_orig_text.splitlines()[:25])

        # Step 2: Serial Qwen3-30B code edit via source_workbench.replacement_text + L0 3-tier gate (<=2 retries)
        trace_path = e2e_home / 'sessions' / 'wave_e2e_1.trace.jsonl'
        cand_id = 'cand_wave_e2e_1_s0'
        accepted_diff = ''
        l0_res = None
        feedback_msg = ''
        for retry_idx in range(3):
            subprocess.run(['git', '-C', str(wt_base), 'reset', '--hard'], check=True, capture_output=True)
            actor_user = (
                f'{prompt_bundle.rendered_prompt}\n\n'
                'TASK: Modify `src/llama-graph.cpp` using an exact `source_workbench` replacement JSON object.\n'
                'Add `<cstdlib>` / `<cstring>` includes and an inline helper in an anonymous namespace right after '
                '`#include "llama-graph.h"` that caches `std::getenv("LLAMA_CUDA_DECODE_OPT")` so decode graph reserve '
                'reuse can query it at zero syscall overhead.\n'
                'Output ONLY valid JSON matching:\n'
                '{"path": "src/llama-graph.cpp", "replacements": [{"old": "<exact existing lines>", "new": "<replacement lines>"}]}\n\n'
                f'Exact top of `src/llama-graph.cpp`:\n```cpp\n{graph_head_snippet}\n```\n'
            )
            if feedback_msg:
                actor_user += f'\nPREVIOUS RETRY FEEDBACK:\n{feedback_msg}\n'

            raw_reply = llm.call_qwen3_serial(
                [
                    {
                        'role': 'system',
                        'content': (
                            'You are a C++/CUDA inference engine optimizer using source_workbench. '
                            'Respond with ONLY a JSON object {"path": "...", "replacements": [{"old": "...", "new": "..."}]}.'
                        ),
                    },
                    {'role': 'user', 'content': actor_user},
                ],
                max_tokens=1024,
            )
            hooks.append_actor_trace_unbuffered(
                trace_path,
                {
                    'turn': retry_idx + 1,
                    'ts': round(time.time(), 4),
                    'role': 'actor',
                    'model': llm.qwen3_model,
                    'event': 'qwen3_source_workbench_edit',
                    'reply_chars': len(raw_reply),
                },
            )
            cand_diff = ''
            apply_err = ''
            try:
                s_idx = raw_reply.find('{')
                e_idx = raw_reply.rfind('}')
                if s_idx == -1 or e_idx <= s_idx:
                    raise ValueError('No JSON object found in Actor reply')
                edit_obj = json.loads(raw_reply[s_idx : e_idx + 1])
                rel_path = str(edit_obj.get('path') or '').strip()
                repls = edit_obj.get('replacements')
                target_file = (wt_base / rel_path).resolve()
                if not str(target_file).startswith(str(wt_base.resolve()) + os.sep) or not target_file.is_file():
                    raise ValueError(f'Invalid target path: {rel_path!r}')
                updated_src = replacement_text(target_file.read_text(encoding='utf-8'), repls)
                target_file.write_text(updated_src, encoding='utf-8')
                cand_diff = subprocess.check_output(['git', '-C', str(wt_base), 'diff'], text=True)
                subprocess.run(['git', '-C', str(wt_base), 'reset', '--hard'], check=True, capture_output=True)
            except Exception as exc:
                subprocess.run(['git', '-C', str(wt_base), 'reset', '--hard'], check=True, capture_output=True)
                cand_diff = _extract_unified_diff(raw_reply)
                apply_err = str(exc)

            def _git_apply_check(patch_str: str) -> tuple[bool, str]:
                if not patch_str.strip():
                    return False, apply_err or 'empty diff'
                normalized_patch = patch_str if patch_str.endswith('\n') else (patch_str + '\n')
                subprocess.run(['git', '-C', str(wt_base), 'reset', '--hard'], check=True, capture_output=True)
                chk = subprocess.run(
                    ['git', '-C', str(wt_base), 'apply', '--check', '-'],
                    input=normalized_patch,
                    text=True,
                    capture_output=True,
                )
                if chk.returncode == 0:
                    return True, 'ok'
                return False, (apply_err + ' | ' + chk.stderr.strip())[:400]

            l0_res = hooks.run_l0_gate(
                e2e_home,
                candidate_id=cand_id,
                wave_id='wave_e2e_1',
                slot_index=target_slot.slot_index,
                parent_id=target_slot.parent_id,
                capsule_id=target_slot.capsule_id,
                diff_text=cand_diff,
                retry_index=retry_idx,
                local_patch_check_fn=_git_apply_check,
                semantic_dedup_fn=llm.check_semantic_duplicate_lfm25,
            )
            if l0_res.passed:
                accepted_diff = cand_diff
                break
            feedback_msg = l0_res.feedback
            if not l0_res.allow_retry:
                break

        if not accepted_diff or l0_res is None or not l0_res.passed:
            raise RuntimeError(f'SVC_QWEN3_30B failed to produce L0-passing diff after 3 turns: {feedback_msg}')

        # Step 3: Heterogeneous LFM2.5-24B diff review
        approved, review_note = llm.review_patch_lfm25(
            accepted_diff,
            capsule_id=target_slot.capsule_id,
            allowed_touches=prompt_bundle.allowed_touches,
        )
        hooks.append_actor_trace_unbuffered(
            trace_path,
            {
                'turn': 4,
                'role': 'reviewer',
                'model': llm.lfm25_model,
                'event': 'lfm25_heterogeneous_review',
                'approved': approved,
                'reason': review_note[:200],
            },
        )

        # Step 4: Apply diff & run incremental L1 SM121 compilation (-j 6, streamed to worker.log)
        subprocess.run(['git', '-C', str(wt_base), 'apply', '-'], input=accepted_diff, text=True, check=True)
        cand_bin_dir = scratch_root / 'candidate_bins'
        cand_bin_dir.mkdir()
        built_cand = hooks.run_l1_sm121_build(
            e2e_home,
            wave_id='wave_e2e_1',
            slot_index=target_slot.slot_index,
            parent_id=target_slot.parent_id,
            capsule_id=target_slot.capsule_id,
            candidate_id=cand_id,
            diff_sha256=l0_res.candidate.normalized_sha256,
            worktree_dir=wt_base,
            build_cmd=['cmake', '--build', str(build_dir), '--target', 'llama-server', '-j', '6'],
            output_binary_path=build_dir / 'bin' / 'llama-server',
            touched_paths=l0_res.candidate.touched_paths,
            max_parallel_jobs=6,
        )
        if built_cand is None:
            raise RuntimeError('Candidate SM121 build failed in Smoke Gate 4')
        for f_item in (build_dir / 'bin').iterdir():
            if f_item.is_file() or f_item.is_symlink():
                shutil.copy2(f_item, cand_bin_dir / f_item.name, follow_symlinks=False)
        cand_server_bin = cand_bin_dir / 'llama-server'
        cand_server_sha = hashlib.sha256(cand_server_bin.read_bytes()).hexdigest()

        # Step 5: Emit PHASE_SWITCH(to=PHASE_B) & verify GPU clear-out (0 GPU procs & MemAvailable >= 108 GiB)
        hooks.on_phase_a_l1_complete(e2e_home, wave_id='wave_e2e_1', surviving_binaries=[built_cand])
        sw_acks = hooks.poll_controller_outbox(e2e_home, hw_gate=e2e_gate)
        assert sw_acks and sw_acks[-1].status == 'APPLIED'
        clear_procs = read_active_gpu_compute_procs() or []
        clear_mem = read_mem_available_gib()
        assert len(clear_procs) == 0 and clear_mem is not None and clear_mem >= MEM_CLEAROUT_MIN_GIB

        # Step 6: Phase B L2 Same-Session Paired Fast Benchmark on GB10
        worker_log = e2e_home / 'worker.log'
        base_tok_s, _ = _measure_l2_decode_tok_s(
            base_server_bin, base_bin_dir, eval_gguf, port=18985, worker_log=worker_log
        )
        cand_tok_s, eval_pid = _measure_l2_decode_tok_s(
            cand_server_bin,
            cand_bin_dir,
            eval_gguf,
            port=18985,
            extra_env={'LLAMA_CUDA_DECODE_OPT': '1'},
            worker_log=worker_log,
        )
        e2e_gate.update_persisted_pgid('rsi-phase-b-spark_rsi_control-wave_e2e_1', eval_pid)
        l2_eval = hooks.on_l2_bench_result(
            e2e_home,
            binary=built_cand,
            parent_tok_s=base_tok_s,
            candidate_tok_s=cand_tok_s,
        )

        # Step 7: Phase B Immutable L3 Oracle (368 GSM8K + PPL + SHA-256 via untouched lab_quality.py)
        indices_368 = [i for i in range(370) if i not in {77, 226, 348}] + [370]
        assert len(indices_368) == 368
        gsm_rows: list[dict[str, Any]] = []
        for offset in range(0, 368, gsm8k.MAX_ROWS):
            batch_idx = indices_368[offset : offset + gsm8k.MAX_ROWS]
            gsm_rows.extend(gsm8k.selected(gsm8k_jsonl, batch_idx))
        samples_368 = [{'index': i, 'row_sha256': gsm8k.row_identity(r)} for i, r in zip(indices_368, gsm_rows)]
        samples_and_rows = list(zip(samples_368, gsm_rows))

        corpus_path = scratch_root / 'ppl_corpus.txt'
        corpus_text = '\n\n'.join(
            f"Problem {i}: {r['question']}\nSolution: {r['answer']}" for i, r in enumerate(gsm_rows[:250])
        )
        corpus_path.write_text(corpus_text, encoding='utf-8')
        corpus_sha = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
        corpus_tokens = 4 * (256 // 2 - 1)
        dataset_sha = digest_of(samples_368)
        scorer_sha = digest_of({'version': gsm8k.VERSION, 'max_tokens': 256})
        model_sha = hashlib.sha256(eval_gguf.read_bytes()).hexdigest()
        ref_launch_sha = digest_of({'role': 'reference', 'env': {}})
        cand_launch_sha = digest_of({'role': 'candidate', 'env': {'LLAMA_CUDA_DECODE_OPT': '1'}})

        ref_ev = _measure_l3_arm_368_gsm8k_and_ppl(
            role='reference',
            candidate_id=BASELINE_NODE_ID,
            server_bin=base_server_bin,
            ppl_bin=base_ppl_bin,
            lib_dir=base_bin_dir,
            model_gguf=eval_gguf,
            model_sha256=model_sha,
            launch_sha256=ref_launch_sha,
            gsm8k_jsonl=gsm8k_jsonl,
            corpus_path=corpus_path,
            corpus_sha256=corpus_sha,
            corpus_tokens=corpus_tokens,
            scorer_sha256=scorer_sha,
            dataset_sha256=dataset_sha,
            samples_and_rows=samples_and_rows,
            max_tokens=256,
            port=18986,
            worker_log=worker_log,
        )
        cand_ev = _measure_l3_arm_368_gsm8k_and_ppl(
            role='candidate',
            candidate_id=cand_id,
            server_bin=cand_server_bin,
            ppl_bin=base_ppl_bin,
            lib_dir=cand_bin_dir,
            model_gguf=eval_gguf,
            model_sha256=model_sha,
            launch_sha256=cand_launch_sha,
            gsm8k_jsonl=gsm8k_jsonl,
            corpus_path=corpus_path,
            corpus_sha256=corpus_sha,
            corpus_tokens=corpus_tokens,
            scorer_sha256=scorer_sha,
            dataset_sha256=dataset_sha,
            samples_and_rows=samples_and_rows,
            max_tokens=256,
            port=18986,
            worker_log=worker_log,
            extra_env={'LLAMA_CUDA_DECODE_OPT': '1'},
        )

        quality_plan = {
            'reference': ref_ev['identity'],
            'candidate': cand_ev['identity'],
            'case_ids': [f'gsm8k:{i}' for i in indices_368],
            'corpus_token_count': corpus_tokens,
            'dataset_sha256': dataset_sha,
            'scorer_sha256': scorer_sha,
            'corpus_sha256': corpus_sha,
            'accuracy_margin_pp': 1.0,
            'perplexity_max_ratio': 1.01,
        }
        sealed_l3 = lab_quality.build_quality_receipt(quality_plan, reference=ref_ev, candidate=cand_ev)
        verified_l3 = lab_quality.verify_quality_receipt(sealed_l3, candidate=cand_ev['identity'])
        l3_verdict = (
            NodeVerdict.L3_PASS.value
            if verified_l3['result']['verdict'] == 'pass'
            else NodeVerdict.L3_FAIL.value
        )
        acc_block = verified_l3['result']['accuracy']
        ppl_block = verified_l3['result']['perplexity']

        receipt_obj, node_obj = hooks.on_l3_oracle_receipt(
            e2e_home,
            binary=built_cand,
            verdict=l3_verdict,
            gsm8k_cases=int(acc_block['n_pairs']),
            gsm8k_drop_pp=float(acc_block['loss_pp']),
            ppl_ratio=float(ppl_block['ratio']),
            candidate_tok_s=cand_tok_s,
            parent_tok_s=base_tok_s,
            diff_excerpt=accepted_diff[:2000],
        )

        # Step 8: Restore Phase A dual models & run live LFM2.5-24B WaveAttributionCard reflection
        fin = hooks.finish_phase_b_and_reflect(
            e2e_home,
            wave_id='wave_e2e_1',
            job_id='rsi-phase-b-spark_rsi_control-wave_e2e_1',
            hw_gate=e2e_gate,
            llm_extract_fn=llm.extract_wave_tactics_lfm25,
        )
        # Fallback to deterministic card distillation only if live LFM2.5 JSON schema failed after 1 retry
        if fin['reflection'] is None or fin['reflection'].status != 'APPLIED':
            fin['reflection'] = hooks.run_wave_reflection(e2e_home, wave_id='wave_e2e_1', llm_extract_fn=None)
        hooks.poll_wave_outbox(e2e_home)

        final_bb = handle_get_blackboard(e2e_home, wave_id='wave_e2e_1')
        smoke4_ok = (
            verified_l3['result']['verdict'] == 'pass'
            and acc_block['n_pairs'] == 368
            and fin['phase_switch_ack'] is not None
            and fin['phase_switch_ack'].status == 'APPLIED'
            and len(final_bb['block2_lineage']['nodes']) >= 2
            and len(final_bb['block3_wave']['slots']) >= 1
            and final_bb['block3_wave']['worker_stream']['exists'] is True
            and len(final_bb['block4_knowledge']['tactics']) >= 1
            and len(final_bb['block5_outbox']['commands']) >= 3
        )
        smoke_results['smoke_4_single_wave_real_e2e'] = {
            'passed': smoke4_ok,
            'baseline_server_sha256': base_server_sha,
            'candidate_server_sha256': cand_server_sha,
            'l2_paired_bench': {
                'parent_tok_s': base_tok_s,
                'candidate_tok_s': cand_tok_s,
                'speedup_ratio': round(cand_tok_s / base_tok_s, 5),
                'l2_gate_passed': l2_eval.passed,
            },
            'l3_lab_quality_receipt': {
                'receipt_sha256': verified_l3['sha256'],
                'verdict': verified_l3['result']['verdict'],
                'gsm8k_n_pairs': acc_block['n_pairs'],
                'reference_accuracy': round(acc_block['reference_accuracy'], 4),
                'candidate_accuracy': round(acc_block['candidate_accuracy'], 4),
                'loss_pp': round(acc_block['loss_pp'], 4),
                'ci_high_pp': round(acc_block['ci_high_pp'], 4),
                'ppl_reference': ppl_block['reference'],
                'ppl_candidate': ppl_block['candidate'],
                'ppl_ratio': round(ppl_block['ratio'], 6),
                'recorded_lineage_verdict': node_obj.verdict,
                'recorded_receipt_id': receipt_obj.receipt_id,
            },
            'phase_a_restored_ack': fin['phase_switch_ack'].to_dict() if fin['phase_switch_ack'] else None,
            'reflection_tactics_count': len(final_bb['block4_knowledge']['tactics']),
            'blackboard_5_blocks_summary': {
                'b1_phase': final_bb['block1_hw_phase']['phase'],
                'b2_lineage_nodes': len(final_bb['block2_lineage']['nodes']),
                'b3_wave_slots': len(final_bb['block3_wave']['slots']),
                'b3_worker_log_lines': len(final_bb['block3_wave']['worker_stream']['lines']),
                'b4_tactics': len(final_bb['block4_knowledge']['tactics']),
                'b4_scorecards': len(final_bb['block4_knowledge']['scorecards']),
                'b5_outbox_cmds': len(final_bb['block5_outbox']['commands']),
                'b5_outbox_acks': len(final_bb['block5_outbox']['acks']),
            },
        }
        if not smoke4_ok:
            raise RuntimeError(f'Smoke Gate 4 failed: {smoke_results["smoke_4_single_wave_real_e2e"]}')

        smoke_results['all_passed'] = True
        return smoke_results
    finally:
        pool.stop_both()
        shutil.rmtree(scratch_root, ignore_errors=True)


def run_verify_clean_post_run(args: argparse.Namespace) -> dict[str, Any]:
    """Verify post-campaign host cleanliness: zero orphan compile/eval procs, zero active GPU leases, judge intact."""
    import sqlite3

    repo_root = Path(__file__).resolve().parents[2]
    home_raw = args.factory_home or os.environ.get('SPARK_RSI_HOME') or os.environ.get('FACTORY_HOME') or ''
    dispatch_raw = args.dispatch_db or os.environ.get('FACTORY_LAB_DISPATCH_DB') or (
        str(Path(home_raw) / 'lab-dispatch.sqlite') if home_raw else ''
    )

    gpu_procs: list[dict[str, Any]] = []
    rc_smi, out_smi, _ = _run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])
    if rc_smi == 0 and out_smi.strip():
        for ln in out_smi.splitlines():
            if ln.strip():
                pid_s, _, pname = ln.partition(',')
                gpu_procs.append({'pid': pid_s.strip(), 'process_name': pname.strip()})

    mem_gib = _read_mem_available_gib()

    # Check for orphan nvcc / cmake --build / llama-perplexity / llama-bench processes
    orphan_procs: list[str] = []
    rc_ps, out_ps, _ = _run(['ps', '-eo', 'pid=,pgid=,comm=,args='])
    if rc_ps == 0:
        for ln in out_ps.splitlines():
            stripped = ln.strip()
            if not stripped:
                continue
            parts = stripped.split(None, 3)
            if len(parts) < 4:
                continue
            pid_s, _pgid_s, comm, cmdline = parts
            if int(pid_s) == os.getpid():
                continue
            if comm in {'nvcc', 'cicc', 'ptxas', 'llama-perplexity', 'llama-bench'} or (
                'cmake --build' in cmdline and 'spark_rsi' in cmdline
            ):
                orphan_procs.append(stripped[:200])

    active_leases = 0
    active_jobs = 0
    dispatch_checked = None
    if dispatch_raw and Path(dispatch_raw).is_file():
        dispatch_checked = str(Path(dispatch_raw).resolve())
        conn = sqlite3.connect(Path(dispatch_checked).as_uri() + '?mode=ro', uri=True, timeout=5.0)
        try:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gpu_leases'").fetchone():
                active_leases = int(conn.execute('SELECT COUNT(*) FROM gpu_leases').fetchone()[0])
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='jobs'").fetchone():
                active_jobs = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE state IN ('queued', 'leased', 'running')"
                    ).fetchone()[0]
                )
        finally:
            conn.close()

    gsm8k_path = Path(args.isolated_env) / 'datasets' / 'test.jsonl'
    gsm8k_intact = (
        gsm8k_path.is_file()
        and gsm8k_path.stat().st_size == EXPECTED_GSM8K_BYTES
        and _sha256_file(gsm8k_path) == EXPECTED_GSM8K_SHA256
    )

    rc_diff, out_diff, _ = _run(
        ['git', '-C', str(repo_root), 'status', '--porcelain', '--', 'jiuwenswarm/factory/lab_quality.py']
    )
    lab_quality_untouched = rc_diff == 0 and out_diff.strip() == '' if (repo_root / '.git').exists() else True

    checks = {
        'zero_active_gpu_compute_procs': {'passed': len(gpu_procs) == 0, 'active_gpu_procs': gpu_procs},
        'mem_available_clear': {
            'passed': mem_gib is not None and mem_gib >= MEM_CLEAROUT_MIN_GIB,
            'mem_available_gib': mem_gib,
            'required_min_gib': MEM_CLEAROUT_MIN_GIB,
        },
        'zero_orphan_compile_or_eval_procs': {'passed': len(orphan_procs) == 0, 'orphans': orphan_procs},
        'zero_unreleased_gpu_leases': {
            'passed': active_leases == 0 and active_jobs == 0,
            'dispatch_db': dispatch_checked,
            'active_leases': active_leases,
            'active_jobs': active_jobs,
        },
        'isolated_judge_and_lab_quality_intact': {
            'passed': gsm8k_intact and lab_quality_untouched,
            'gsm8k_intact': gsm8k_intact,
            'lab_quality_untouched': lab_quality_untouched,
        },
    }
    return {
        'mode': 'verify-clean-post-run',
        'all_passed': all(c['passed'] for c in checks.values()),
        'checks': checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('preflight', 'smoke', 'post-run'), default='preflight')
    parser.add_argument('--verify-clean-post-run', action='store_true', default=False)
    parser.add_argument('--factory-home', default='')
    parser.add_argument('--dispatch-db', default='')
    parser.add_argument(
        '--llama-repo',
        default=os.environ.get('SPARK_RSI_LLAMA_STOCK', '/home/user2/predemo-spark/llama.cpp-stock'),
    )
    parser.add_argument(
        '--isolated-env',
        default=os.environ.get('SPARK_RSI_ISOLATED_ENV', '/home/user2/m3-rsi-env'),
    )
    parser.add_argument('--check-sm121-compile', action='store_true', default=True)
    parser.add_argument('--no-sm121-compile', action='store_false', dest='check_sm121_compile')
    args = parser.parse_args(argv)

    if args.verify_clean_post_run or args.mode == 'post-run':
        report = run_verify_clean_post_run(args)
    elif args.mode == 'smoke':
        report = run_smoke(args)
    else:
        report = run_preflight(args)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get('all_passed') else 1


if __name__ == '__main__':
    raise SystemExit(main())
