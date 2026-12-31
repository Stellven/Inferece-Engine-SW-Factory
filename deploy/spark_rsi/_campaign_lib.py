"""Shared production helpers for Stage 7 DGX Spark (gx10-004d) baseline anchoring, campaign run, and cold reproduction.

Strict redlines enforced here:
  - Zero random sampling anywhere.
  - Zero mock/bypass/smoke switches accepted.
  - Read-only usage of /home/user2/m3-rsi-env/** and untouched lab_quality.py.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Sequence

EXPECTED_GSM8K_BYTES = 749_738
EXPECTED_GSM8K_SHA256 = '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'
FORBIDDEN_ENV_PREFIXES = ('SMOKE_', 'BYPASS_', 'MOCK_')
SMOKE_CONTAMINATION_TOKENS = (
    'camp_smoke',
    'camp_orphan',
    'wave_smoke',
    'wave_stoploss',
    'wave_after_stoploss',
    'wave_e2e_1',
    'cand_bad_cu_',
)

# Fixed deterministic L2 decode benchmark prompts tagged with standard M2 4-category workload labels
DETERMINISTIC_L2_WORKLOADS: tuple[tuple[str, str], ...] = (
    (
        'code_gen',
        'Explain in clear technical prose how warp-level matrix-vector reduction and vectorized int8 memory loads interact with L2 cache lines on an ARM64 unified-memory GPU.',
    ),
    (
        'reasoning_long',
        'Write a step-by-step derivation of online softmax rescaling across tiled attention blocks, showing every running maximum and denominator update explicitly.',
    ),
    (
        'long_ctx_rag',
        'Describe five concrete sources of kernel launch overhead during autoregressive batch-1 token decoding and how CUDA graph capture mitigates or fails to mitigate each one.',
    ),
    (
        'structured_json',
        'Derive the memory bandwidth roofline bound in tokens per second for a 30B parameter model quantized to 4.5 bits per weight on a 273 GB/s unified memory bus.',
    ),
)
DETERMINISTIC_L2_PROMPTS: tuple[str, ...] = tuple(prompt for _, prompt in DETERMINISTIC_L2_WORKLOADS)


def ensure_repo_and_site_on_syspath() -> Path:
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
    return repo_root


def load_env_file(env_path: str | Path | None, *, override: bool = False) -> dict[str, str]:
    loaded: dict[str, str] = {}
    if not env_path:
        return loaded
    path = Path(env_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Environment file not found: {path}')
    for raw_line in path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[len('export ') :].strip()
        if '=' not in line:
            continue
        key, _, val = line.partition('=')
        k = key.strip()
        v = val.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in {'"', "'"}:
            v = v[1:-1]
        if not k:
            continue
        loaded[k] = v
        if override or k not in os.environ:
            os.environ[k] = v
    return loaded


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class SparkRsiRuntimeConfig:
    repo_root: Path
    env_file: Path | None
    factory_home: Path
    dispatch_db: Path
    worker_log: Path
    lock_dir: Path
    llama_stock_repo: Path
    worktree_root: Path
    models_dir: Path
    qwen3_model: str
    qwen3_base_url: str
    qwen3_port: int
    lfm25_model: str
    lfm25_base_url: str
    lfm25_port: int
    eval_gguf: Path
    isolated_env: Path
    gsm8k_jsonl: Path
    stock_build_dir: Path
    manage_models_script: Path


def resolve_runtime_config(env_path: str | Path | None = None) -> SparkRsiRuntimeConfig:
    repo_root = ensure_repo_and_site_on_syspath()
    resolved_env: Path | None = None
    if env_path:
        resolved_env = Path(env_path).expanduser().resolve()
        load_env_file(resolved_env, override=False)

    factory_home = Path(
        os.environ.get('SPARK_RSI_HOME')
        or os.environ.get('FACTORY_HOME')
        or '/tmp/spark_rsi_runtime/factory_home'
    ).expanduser().resolve()
    dispatch_db = Path(
        os.environ.get('SPARK_RSI_DISPATCH_DB') or (factory_home / 'spark-rsi-dispatch.sqlite')
    ).expanduser().resolve()
    worker_log = Path(
        os.environ.get('SPARK_RSI_WORKER_LOG') or (factory_home / 'worker.log')
    ).expanduser().resolve()
    lock_dir = Path(
        os.environ.get('SPARK_RSI_LOCK_DIR') or (factory_home / 'locks')
    ).expanduser().resolve()

    llama_stock_repo = Path(
        os.environ.get('SPARK_RSI_LLAMA_STOCK', '/home/user2/predemo-spark/llama.cpp-stock')
    ).expanduser().resolve()
    worktree_root = Path(
        os.environ.get('SPARK_RSI_WORKTREE_ROOT', '/tmp/spark_rsi_worktrees')
    ).expanduser().resolve()
    models_dir = Path(
        os.environ.get('SPARK_RSI_MODELS_DIR', '/home/user2/models/eval-suite')
    ).expanduser().resolve()

    qwen3_model = os.environ.get('SPARK_RSI_QWEN3_MODEL', 'qwen3-coder-30b-a3b').strip()
    qwen3_base_url = os.environ.get('SPARK_RSI_QWEN3_BASE_URL', 'http://127.0.0.1:18081/v1').strip()
    lfm25_model = os.environ.get('SPARK_RSI_LFM25_MODEL', 'lfm2.5-24b-a2b').strip()
    lfm25_base_url = os.environ.get('SPARK_RSI_LFM25_BASE_URL', 'http://127.0.0.1:18082/v1').strip()

    q_port_m = re.search(r':(\d+)', qwen3_base_url)
    l_port_m = re.search(r':(\d+)', lfm25_base_url)
    qwen3_port = int(os.environ.get('SPARK_RSI_QWEN3_PORT') or (q_port_m.group(1) if q_port_m else 18081))
    lfm25_port = int(os.environ.get('SPARK_RSI_LFM25_PORT') or (l_port_m.group(1) if l_port_m else 18082))

    eval_gguf_raw = os.environ.get('SPARK_RSI_EVAL_GGUF', '').strip()
    if eval_gguf_raw:
        eval_gguf = Path(eval_gguf_raw).expanduser().resolve()
    else:
        q4 = models_dir / 'granite-4.0-h-tiny' / 'granite-4.0-h-tiny-Q4_K_M.gguf'
        q2 = models_dir / 'granite-4.0-h-tiny' / 'granite-4.0-h-tiny-Q2_K.gguf'
        eval_gguf = q4 if q4.is_file() else q2

    isolated_env = Path(
        os.environ.get('SPARK_RSI_ISOLATED_ENV', '/home/user2/m3-rsi-env')
    ).expanduser().resolve()
    gsm8k_jsonl = Path(
        os.environ.get('SPARK_RSI_GSM8K_JSONL', str(isolated_env / 'datasets' / 'test.jsonl'))
    ).expanduser().resolve()
    stock_build_dir = Path(
        os.environ.get('SPARK_RSI_STOCK_BUILD_DIR', '/home/user2/predemo-spark/build-stock-cuda121')
    ).expanduser().resolve()
    manage_models_script = (repo_root / 'deploy' / 'spark_rsi' / 'manage_phase_a_models.sh').resolve()

    return SparkRsiRuntimeConfig(
        repo_root=repo_root,
        env_file=resolved_env,
        factory_home=factory_home,
        dispatch_db=dispatch_db,
        worker_log=worker_log,
        lock_dir=lock_dir,
        llama_stock_repo=llama_stock_repo,
        worktree_root=worktree_root,
        models_dir=models_dir,
        qwen3_model=qwen3_model,
        qwen3_base_url=qwen3_base_url,
        qwen3_port=qwen3_port,
        lfm25_model=lfm25_model,
        lfm25_base_url=lfm25_base_url,
        lfm25_port=lfm25_port,
        eval_gguf=eval_gguf,
        isolated_env=isolated_env,
        gsm8k_jsonl=gsm8k_jsonl,
        stock_build_dir=stock_build_dir,
        manage_models_script=manage_models_script,
    )


def assert_frozen_contracts_and_judge_integrity(cfg: SparkRsiRuntimeConfig) -> dict[str, Any]:
    """Sec 7.1.3 hard startup assertions: zero bypass switches, untouched contracts & lab_quality, intact GSM8K."""
    ensure_repo_and_site_on_syspath()
    from jiuwenswarm.factory.spark_rsi import contracts

    forbidden_vars = sorted(
        k for k in os.environ if any(k.upper().startswith(prefix) for prefix in FORBIDDEN_ENV_PREFIXES)
    )
    if forbidden_vars:
        raise RuntimeError(f'Forbidden bypass/smoke/mock environment variables detected: {forbidden_vars}')

    expected_constants = {
        'BASELINE_COMMIT': '9048bad8d',
        'BASELINE_NODE_ID': 'baseline_9048bad8d',
        'MEM_AVAILABLE_MIN_GIB': 108.0,
        'ACTIVE_GPU_PROCS_REQUIRED': 0,
        'PHASE_A_MIN_BUILD_MEM_GIB': 18.0,
        'L0_NGRAM_THRESHOLD': 0.80,
        'L0_MAX_RETRIES': 2,
        'L1_STDERR_MAX_BYTES': 1536,
        'L1_CU_FAIL_STOPLOSS': 3,
        'L2_MIN_SPEEDUP': 1.005,
        'L3_MIN_GSM8K': 368,
        'L3_MAX_DROP_PP': 1.0,
        'STAGNATION_WAVES': 2,
        'DEFAULT_LAMBDA': 20.0,
        'WAVE_ATTRIBUTION_MAX_BYTES': 8192,
    }
    for attr_name, expected_val in expected_constants.items():
        actual_val = getattr(contracts, attr_name, None)
        if actual_val != expected_val:
            raise RuntimeError(
                f'Frozen contract tampering detected on contracts.{attr_name}: '
                f'expected {expected_val!r}, got {actual_val!r}'
            )

    if (cfg.repo_root / '.git').exists():
        diff_chk = subprocess.run(
            [
                'git',
                '-C',
                str(cfg.repo_root),
                'diff',
                '--name-only',
                '--',
                'jiuwenswarm/factory/lab_quality.py',
                'jiuwenswarm/factory/lab_quality_gate.py',
                'jiuwenswarm/factory/lab_quality_report.py',
                'jiuwenswarm/factory/lab_quality_run.py',
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if diff_chk.returncode == 0 and diff_chk.stdout.strip():
            raise RuntimeError(
                f'DO NOT TOUCH lab_quality files have local modifications: {diff_chk.stdout.strip().splitlines()}'
            )
        store_diff = subprocess.run(
            ['git', '-C', str(cfg.repo_root), 'diff', '--', 'jiuwenswarm/factory/store.py'],
            capture_output=True,
            text=True,
            check=False,
        )
        if store_diff.returncode == 0 and store_diff.stdout:
            ddl_tokens = ('CREATE TABLE', 'CREATE TRIGGER', 'CREATE INDEX', 'ALTER TABLE', 'DROP TABLE')
            for dline in store_diff.stdout.splitlines():
                if dline.startswith(('+', '-')) and not dline.startswith(('+++', '---')):
                    upper_ln = dline.upper()
                    if any(tok in upper_ln for tok in ddl_tokens):
                        raise RuntimeError(f'Forbidden physical DDL modification in store.py: {dline}')

    if not cfg.gsm8k_jsonl.is_file():
        raise FileNotFoundError(f'Missing canonical GSM8K dataset in isolated judge area: {cfg.gsm8k_jsonl}')
    gsm_size = cfg.gsm8k_jsonl.stat().st_size
    gsm_sha = sha256_file(cfg.gsm8k_jsonl)
    if gsm_size != EXPECTED_GSM8K_BYTES or gsm_sha != EXPECTED_GSM8K_SHA256:
        raise RuntimeError(
            f'Canonical GSM8K integrity check failed: size={gsm_size} (expected {EXPECTED_GSM8K_BYTES}), '
            f'sha256={gsm_sha} (expected {EXPECTED_GSM8K_SHA256})'
        )

    return {
        'contracts_verified': True,
        'forbidden_env_vars': [],
        'gsm8k_bytes': gsm_size,
        'gsm8k_sha256': gsm_sha,
    }


def detect_smoke_contamination(factory_home: Path) -> list[str]:
    """Return any smoke/test markers found in factory.sqlite or lab-dispatch.sqlite (Sec 7.0.3 & 7.1.1)."""
    hits: list[str] = []
    db_file = factory_home / 'factory.sqlite'
    if db_file.is_file():
        conn = sqlite3.connect(db_file.as_uri() + '?mode=ro', uri=True, timeout=5.0)
        try:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='observations'").fetchone():
                for (vals_txt,) in conn.execute('SELECT "values" FROM observations'):
                    txt = str(vals_txt or '')
                    for tok in SMOKE_CONTAMINATION_TOKENS:
                        if tok in txt and tok not in hits:
                            hits.append(tok)
        finally:
            conn.close()
    disp_file = factory_home / 'lab-dispatch.sqlite'
    if disp_file.is_file():
        conn = sqlite3.connect(disp_file.as_uri() + '?mode=ro', uri=True, timeout=5.0)
        try:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='jobs'").fetchone():
                for (cid, wid) in conn.execute('SELECT campaign_id, wave_id FROM jobs'):
                    blob = f'{cid} {wid}'
                    for tok in SMOKE_CONTAMINATION_TOKENS:
                        if tok in blob and tok not in hits:
                            hits.append(tok)
        finally:
            conn.close()
    return hits


def archive_smoke_and_init_clean_wal_home(factory_home: Path, *, force_archive: bool = False) -> Path | None:
    """Sec 7.1.1: Move any prior smoke artifacts into backups/pre_stage7_smoke_<ts>/ and initialize WAL DB."""
    ensure_repo_and_site_on_syspath()
    from jiuwenswarm.factory import store as m2_store

    factory_home.mkdir(parents=True, exist_ok=True)
    contamination = detect_smoke_contamination(factory_home)
    archive_dir: Path | None = None
    if force_archive or contamination:
        ts = time.strftime('%Y%m%d_%H%M%S', time.gmtime())
        archive_dir = factory_home / 'backups' / f'pre_stage7_smoke_{ts}'
        archive_dir.mkdir(parents=True, exist_ok=True)
        relocate_names = (
            'factory.sqlite',
            'factory.sqlite-wal',
            'factory.sqlite-shm',
            'lab-dispatch.sqlite',
            'lab-dispatch.sqlite-wal',
            'lab-dispatch.sqlite-shm',
            'worker.log',
            'TACTICS.md',
            'cc-scorecard.json',
            'sessions',
            'patches',
            'binaries',
            'campaign_state.json',
        )
        for name in relocate_names:
            target = factory_home / name
            if target.exists():
                shutil.move(str(target), str(archive_dir / name))

    # Initialize clean WAL factory.sqlite
    with m2_store.Store(factory_home) as st:
        st._db.execute('PRAGMA journal_mode=WAL')
        st._db.execute('PRAGMA synchronous=NORMAL')
        st._db.execute('PRAGMA busy_timeout=5000')
    (factory_home / 'sessions').mkdir(parents=True, exist_ok=True)
    (factory_home / 'patches').mkdir(parents=True, exist_ok=True)
    (factory_home / 'binaries').mkdir(parents=True, exist_ok=True)
    (factory_home / 'locks').mkdir(parents=True, exist_ok=True)
    (factory_home / 'spark_rsi.enabled').write_text('1\n', encoding='utf-8')
    return archive_dir


def ensure_clean_worktree_slots(
    llama_stock_repo: Path,
    worktree_root: Path,
    *,
    num_slots: int = 4,
    baseline_commit: str = '9048bad8d',
) -> list[Path]:
    """Sec 7.1.2: Reset /tmp/spark_rsi_worktrees/slot_{0..3} cleanly to detached 9048bad8d."""
    if not (llama_stock_repo / '.git').exists():
        raise FileNotFoundError(f'Stock llama.cpp git repo not found: {llama_stock_repo}')
    worktree_root.mkdir(parents=True, exist_ok=True)
    slots: list[Path] = []
    for idx in range(num_slots):
        slot_dir = worktree_root / f'slot_{idx}'
        if not (slot_dir / '.git').exists():
            if slot_dir.exists():
                shutil.rmtree(slot_dir)
            subprocess.run(
                ['git', 'clone', '--quiet', '--shared', str(llama_stock_repo), str(slot_dir)],
                check=True,
            )
        subprocess.run(
            ['git', '-C', str(slot_dir), 'checkout', '--quiet', '--detach', baseline_commit],
            check=True,
        )
        subprocess.run(
            ['git', '-C', str(slot_dir), 'reset', '--quiet', '--hard', baseline_commit],
            check=True,
        )
        subprocess.run(
            ['git', '-C', str(slot_dir), 'clean', '-fdx', '--quiet'],
            check=True,
        )
        short_head = subprocess.check_output(
            ['git', '-C', str(slot_dir), 'rev-parse', '--short=9', 'HEAD'],
            text=True,
        ).strip()
        if short_head != baseline_commit:
            raise RuntimeError(
                f'Worktree {slot_dir} HEAD mismatch: expected {baseline_commit}, got {short_head}'
            )
        slots.append(slot_dir)
    return slots


def ensure_cmake_sm121_configured(source_dir: Path, build_dir: Path) -> list[str]:
    """Configure SM121 Release CMake build dir (with ccache if present) and return build command."""
    if '/usr/local/cuda/bin' not in os.environ.get('PATH', ''):
        os.environ['PATH'] = f'/usr/local/cuda/bin:{os.environ.get("PATH", "")}'
    build_dir.mkdir(parents=True, exist_ok=True)
    ccache_bin = shutil.which('ccache')
    nvcc_bin = '/usr/local/cuda/bin/nvcc' if Path('/usr/local/cuda/bin/nvcc').is_file() else (shutil.which('nvcc') or 'nvcc')
    cache_file = build_dir / 'CMakeCache.txt'
    need_configure = not cache_file.is_file()
    if cache_file.is_file():
        txt = cache_file.read_text(encoding='utf-8', errors='replace')
        if f'CMAKE_HOME_DIRECTORY:INTERNAL={source_dir}' not in txt:
            shutil.rmtree(build_dir)
            build_dir.mkdir(parents=True, exist_ok=True)
            need_configure = True

    if need_configure:
        cfg_cmd = [
            'cmake',
            '-S',
            str(source_dir),
            '-B',
            str(build_dir),
            '-DCMAKE_BUILD_TYPE=Release',
            '-DGGML_CUDA=ON',
            f'-DCMAKE_CUDA_COMPILER={nvcc_bin}',
            '-DCMAKE_CUDA_ARCHITECTURES=121',
            '-DLLAMA_CURL=OFF',
            '-DLLAMA_BUILD_TESTS=OFF',
            '-DLLAMA_BUILD_EXAMPLES=ON',
            '-DLLAMA_BUILD_TOOLS=ON',
            '-DLLAMA_BUILD_SERVER=ON',
        ]
        if ccache_bin:
            cfg_cmd.extend([
                f'-DCMAKE_C_COMPILER_LAUNCHER={ccache_bin}',
                f'-DCMAKE_CXX_COMPILER_LAUNCHER={ccache_bin}',
                f'-DCMAKE_CUDA_COMPILER_LAUNCHER={ccache_bin}',
            ])
        cfg_res = subprocess.run(cfg_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if cfg_res.returncode != 0:
            raise RuntimeError(f'CMake SM121 configure failed in {build_dir}:\n{cfg_res.stdout[-1500:]}')
    return ['cmake', '--build', str(build_dir), '--target', 'llama-server', 'llama-perplexity', '-j', '6']


def snapshot_built_binaries(build_dir: Path, dest_dir: Path) -> tuple[Path, Path, str]:
    """Copy built llama-server, llama-perplexity, and shared libraries into an immutable snapshot folder."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    bin_src = build_dir / 'bin'
    for item in bin_src.iterdir():
        if item.is_file() or item.is_symlink():
            shutil.copy2(item, dest_dir / item.name, follow_symlinks=False)
    server_bin = dest_dir / 'llama-server'
    ppl_bin = dest_dir / 'llama-perplexity'
    if not server_bin.is_file():
        raise FileNotFoundError(f'Missing built llama-server in {dest_dir}')
    return server_bin, ppl_bin, sha256_file(server_bin)


def make_phase_a_model_callbacks(cfg: SparkRsiRuntimeConfig):
    """Build stop_fn, start_fn, and pgids_fn wrapping deploy/spark_rsi/manage_phase_a_models.sh."""
    script = str(cfg.manage_models_script)
    env_args = ['--env', str(cfg.env_file)] if cfg.env_file else []

    def stop_fn() -> None:
        subprocess.run([script, 'stop', *env_args], check=True)

    def start_fn() -> None:
        subprocess.run([script, 'start', *env_args], check=True)

    def pgids_fn() -> Sequence[int]:
        pool_dir = cfg.factory_home / 'phase_a_pool'
        out: list[int] = []
        for name in ('qwen3.pgid', 'lfm25.pgid'):
            p = pool_dir / name
            if p.is_file():
                try:
                    val = int(p.read_text(encoding='utf-8').strip())
                    if val > 1:
                        out.append(val)
                except ValueError:
                    pass
        return out

    return stop_fn, start_fn, pgids_fn


def http_health_ok(url: str, timeout_s: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _sample_process_peak_mem_mib(pid: int) -> float | None:
    """Read Linux ``VmHWM`` / ``VmRSS`` (and optional ``nvidia-smi`` compute memory) in MiB."""
    host_mib: float | None = None
    status_file = Path(f'/proc/{pid}/status')
    if status_file.is_file():
        try:
            text = status_file.read_text(encoding='utf-8', errors='ignore')
            m_hwm = re.search(r'^VmHWM:\s+(\d+)\s+kB', text, re.MULTILINE)
            m_rss = re.search(r'^VmRSS:\s+(\d+)\s+kB', text, re.MULTILINE)
            kb = int(m_hwm.group(1)) if m_hwm else (int(m_rss.group(1)) if m_rss else 0)
            if kb > 0:
                host_mib = round(kb / 1024.0, 2)
        except OSError:
            pass
    gpu_mib: float | None = None
    try:
        res = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if res.returncode == 0:
            for raw_line in res.stdout.splitlines():
                parts = [p.strip() for p in raw_line.split(',')]
                if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                    try:
                        val = float(parts[1])
                        if val > 0:
                            gpu_mib = round(val, 2)
                    except ValueError:
                        pass
    except (OSError, subprocess.SubprocessError):
        pass
    candidates = [v for v in (host_mib, gpu_mib) if v is not None and v > 0]
    return max(candidates) if candidates else None


def measure_l2_metrics(
    server_bin: Path,
    lib_dir: Path,
    model_gguf: Path,
    *,
    port: int = 18985,
    extra_env: dict[str, str] | None = None,
    worker_log: Path | None = None,
    timeout_s: float = 300.0,
    on_server_pgid: Any = None,
) -> dict[str, Any]:
    """Run paired L2 fast bench collecting natural ``tok/s``, ``prefill_tok_s``, streaming ``ttft_ms``, ``tpot_ms``, ``peak_mem_mib``, and 4-category workloads."""
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = f'{lib_dir}:/usr/local/cuda/lib64:{env.get("LD_LIBRARY_PATH", "")}'
    if extra_env:
        env.update(extra_env)
    srv_cmd = [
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
        '--no-webui',
    ]
    srv_log = (worker_log.parent if worker_log else Path('/tmp')) / f'l2_{server_bin.parent.name}.log'
    with srv_log.open('w', encoding='utf-8') as lf:
        proc = subprocess.Popen(
            srv_cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        if callable(on_server_pgid):
            on_server_pgid(proc.pid)
        try:
            deadline = time.monotonic() + min(90.0, timeout_s)
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'L2 llama-server exited early with code {proc.returncode}')
                if http_health_ok(f'http://127.0.0.1:{port}/health'):
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError('L2 llama-server readiness timed out')

            def _complete_stream(prompt: str, n_predict: int) -> dict[str, float | int | None]:
                body = json.dumps(
                    {
                        'prompt': prompt,
                        'n_predict': n_predict,
                        'temperature': 0.0,
                        'seed': 42,
                        'cache_prompt': False,
                        'stream': True,
                    }
                ).encode('utf-8')
                req = urllib.request.Request(
                    f'http://127.0.0.1:{port}/completion',
                    data=body,
                    headers={'Content-Type': 'application/json'},
                    method='POST',
                )
                t0 = time.monotonic()
                first_token_ms: float | None = None
                final_data: dict[str, Any] = {}
                raw_lines: list[bytes] = []
                with urllib.request.urlopen(req, timeout=120.0) as resp:
                    for raw_line in resp:
                        raw_lines.append(raw_line)
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        if stripped.startswith(b'data:'):
                            payload_bytes = stripped[5:].strip()
                            if payload_bytes == b'[DONE]':
                                continue
                            try:
                                chunk = json.loads(payload_bytes.decode('utf-8'))
                            except ValueError:
                                continue
                            if first_token_ms is None and (chunk.get('content') or chunk.get('tokens')):
                                first_token_ms = (time.monotonic() - t0) * 1000.0
                            if chunk.get('stop') or chunk.get('timings'):
                                final_data = chunk
                dt_s = time.monotonic() - t0
                if not final_data and raw_lines:
                    try:
                        final_data = json.loads(b''.join(raw_lines).decode('utf-8'))
                    except ValueError:
                        final_data = {}

                timings = final_data.get('timings') or {}
                pred_n = int(timings.get('predicted_n') or final_data.get('tokens_evaluated') or n_predict)
                pred_ms = float(timings.get('predicted_ms') or 0.0)
                prompt_n = int(timings.get('prompt_n') or 0)
                prompt_ms = float(timings.get('prompt_ms') or 0.0)
                prompt_per_s = float(timings.get('prompt_per_second') or 0.0)
                if prompt_per_s <= 0 and prompt_n > 0 and prompt_ms > 0:
                    prompt_per_s = prompt_n / (prompt_ms / 1000.0)
                tpot_ms = float(timings.get('predicted_per_token_ms') or 0.0)
                if tpot_ms <= 0 and pred_n > 0 and pred_ms > 0:
                    tpot_ms = pred_ms / pred_n
                elapsed_s = (pred_ms / 1000.0) if (pred_ms > 0 and pred_n > 0) else max(dt_s, 1e-4)
                return {
                    'predicted_n': pred_n,
                    'elapsed_s': elapsed_s,
                    'prompt_n': prompt_n,
                    'prompt_ms': prompt_ms if prompt_ms > 0 else None,
                    'prefill_tok_s': round(prompt_per_s, 4) if prompt_per_s > 0 else None,
                    'tpot_ms': round(tpot_ms, 4) if tpot_ms > 0 else None,
                    'ttft_ms': round(first_token_ms, 3) if first_token_ms is not None else None,
                }

            # Two warmup passes to lock GB10 clocks at P0 before timed measurement (excluded from measurement)
            _complete_stream('Warmup pass 1 on GB10 unified memory to stabilize P0 clocks.', 64)
            _complete_stream('Warmup pass 2 on GB10 unified memory to stabilize L2 cache state.', 64)

            total_tokens = 0
            total_elapsed_s = 0.0
            total_prompt_n = 0
            total_prompt_ms = 0.0
            prefill_rates: list[float] = []
            ttft_samples: list[float] = []
            tpot_samples: list[float] = []
            workloads: dict[str, dict[str, Any]] = {}

            for w_label, prompt in DETERMINISTIC_L2_WORKLOADS:
                sample = _complete_stream(prompt, 160)
                n_tok = int(sample['predicted_n'] or 0)
                el_s = float(sample['elapsed_s'] or 1e-4)
                total_tokens += n_tok
                total_elapsed_s += el_s
                if sample['prompt_n'] and sample['prompt_ms']:
                    total_prompt_n += int(sample['prompt_n'])
                    total_prompt_ms += float(sample['prompt_ms'])
                if isinstance(sample['prefill_tok_s'], float):
                    prefill_rates.append(sample['prefill_tok_s'])
                if isinstance(sample['ttft_ms'], float):
                    ttft_samples.append(sample['ttft_ms'])
                if isinstance(sample['tpot_ms'], float):
                    tpot_samples.append(sample['tpot_ms'])
                workloads[w_label] = {
                    'tok_s': round(n_tok / max(el_s, 1e-6), 4),
                    'prefill_tok_s': sample['prefill_tok_s'],
                    'ttft_ms': sample['ttft_ms'],
                    'tpot_ms': sample['tpot_ms'],
                }

            peak_mem_mib = _sample_process_peak_mem_mib(proc.pid)
            tok_s = round(total_tokens / max(total_elapsed_s, 1e-6), 4)
            if total_prompt_n > 0 and total_prompt_ms > 0:
                agg_prefill = round(total_prompt_n / (total_prompt_ms / 1000.0), 4)
            elif prefill_rates:
                agg_prefill = round(sum(prefill_rates) / len(prefill_rates), 4)
            else:
                agg_prefill = None
            mean_ttft = round(sum(ttft_samples) / len(ttft_samples), 3) if ttft_samples else None
            mean_tpot = (
                round((total_elapsed_s * 1000.0) / total_tokens, 4)
                if total_tokens > 0
                else (round(sum(tpot_samples) / len(tpot_samples), 4) if tpot_samples else None)
            )
            mean_prompt_ms = round(total_prompt_ms / len(DETERMINISTIC_L2_WORKLOADS), 3) if total_prompt_ms > 0 else None

            if worker_log is not None:
                with worker_log.open('a', encoding='utf-8') as wf:
                    wf.write(
                        f'[L2_BENCH] target={server_bin.parent.name} tokens={total_tokens} '
                        f'elapsed_s={total_elapsed_s:.3f} tok_s={tok_s} prefill_tok_s={agg_prefill} '
                        f'ttft_ms={mean_ttft} tpot_ms={mean_tpot} peak_mem_mib={peak_mem_mib}\n'
                    )
                    wf.flush()
            return {
                'tok_s': tok_s,
                'prefill_tok_s': agg_prefill,
                'prompt_ms': mean_prompt_ms,
                'ttft_ms': mean_ttft,
                'ttft_provenance': (
                    {'timing_source': 'client_stream_first_token', 'boundary': 'client_request_to_first_token'}
                    if mean_ttft is not None
                    else None
                ),
                'tpot_ms': mean_tpot,
                'peak_mem_mib': peak_mem_mib,
                'workloads': workloads,
                'pid': proc.pid,
            }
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


def measure_l2_decode_tok_s(
    server_bin: Path,
    lib_dir: Path,
    model_gguf: Path,
    *,
    port: int = 18985,
    extra_env: dict[str, str] | None = None,
    worker_log: Path | None = None,
    on_server_pgid: Any = None,
    timeout_s: float = 300.0,
) -> tuple[float, int]:
    """Compatibility wrapper returning ``(tok_s, pid)`` from ``measure_l2_metrics``."""
    metrics = measure_l2_metrics(
        server_bin,
        lib_dir,
        model_gguf,
        port=port,
        extra_env=extra_env,
        worker_log=worker_log,
        timeout_s=timeout_s,
        on_server_pgid=on_server_pgid,
    )
    return float(metrics['tok_s']), int(metrics['pid'])


def scan_shared_library_digests(lib_dir: Path) -> dict[str, str]:
    """Hash inference shared libraries in ``lib_dir`` for ``gsm8k-ppl/2`` protocol pinning."""
    libs: dict[str, str] = {}
    if not lib_dir.is_dir():
        return libs
    for p in sorted(lib_dir.glob('lib*.so*')):
        if p.is_file():
            libs[p.name] = sha256_file(p)
    return libs


def detect_gpu_uuid() -> str:
    try:
        res = subprocess.run(
            ['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if res.returncode == 0:
            first = next((ln.strip() for ln in res.stdout.splitlines() if ln.strip()), '')
            if first:
                return first
    except (OSError, subprocess.SubprocessError):
        pass
    return 'GPU-spark-gb10'


def build_l3_quality_protocol(
    *,
    ref_ppl_bin: Path,
    ref_lib_dir: Path,
    cand_ppl_bin: Path,
    cand_lib_dir: Path,
    ref_ev: dict[str, Any] | None = None,
    cand_ev: dict[str, Any] | None = None,
    gpu_uuid: str | None = None,
) -> dict[str, Any]:
    """Construct canonical ``gsm8k-ppl/2`` protocol dict compatible with ``lab_quality._validate_protocol``."""
    resolved_gpu = gpu_uuid or (ref_ev or {}).get('gpu_uuid') or (cand_ev or {}).get('gpu_uuid') or detect_gpu_uuid()
    ref_ppl_sha = (ref_ev or {}).get('perplexity_sha256') or sha256_file(ref_ppl_bin)
    cand_ppl_sha = (cand_ev or {}).get('perplexity_sha256') or sha256_file(cand_ppl_bin)
    ref_libs = dict((ref_ev or {}).get('libraries') or scan_shared_library_digests(ref_lib_dir))
    cand_libs = dict((cand_ev or {}).get('libraries') or scan_shared_library_digests(cand_lib_dir))
    return {
        'version': 'gsm8k-ppl/2',
        'context': 256,
        'batch': 256,
        'chunks': 4,
        'gpu_uuid': resolved_gpu,
        'reference': {
            'perplexity_sha256': ref_ppl_sha,
            'libraries': ref_libs,
        },
        'candidate': {
            'perplexity_sha256': cand_ppl_sha,
            'libraries': cand_libs,
        },
    }


def prepare_l3_gsm8k_368_suite(gsm8k_jsonl: Path, corpus_out_path: Path, *, max_tokens: int = 256) -> dict[str, Any]:
    """Load canonical 368 GSM8K rows + deterministic perplexity corpus and compute cryptographic bindings."""
    ensure_repo_and_site_on_syspath()
    from jiuwenswarm.factory.release import digest_of
    from jiuwenswarm.lab_agent import gsm8k

    indices_368 = [i for i in range(370) if i not in {77, 348}]
    assert len(indices_368) == 368
    gsm_rows: list[dict[str, Any]] = []
    for offset in range(0, len(indices_368), gsm8k.MAX_ROWS):
        batch_idx = indices_368[offset : offset + gsm8k.MAX_ROWS]
        gsm_rows.extend(gsm8k.selected(gsm8k_jsonl, batch_idx))
    samples_368 = [{'index': i, 'row_sha256': gsm8k.row_identity(r)} for i, r in zip(indices_368, gsm_rows)]
    samples_and_rows = list(zip(samples_368, gsm_rows))

    corpus_out_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_text = '\n\n'.join(
        f"Problem {i}: {r['question']}\nSolution: {r['answer']}" for i, r in enumerate(gsm_rows[:250])
    )
    corpus_out_path.write_text(corpus_text, encoding='utf-8')
    corpus_sha = sha256_file(corpus_out_path)
    corpus_tokens = 4 * (256 // 2 - 1)
    dataset_sha = digest_of(samples_368)
    scorer_sha = digest_of({'version': gsm8k.VERSION, 'max_tokens': max_tokens})

    return {
        'indices_368': indices_368,
        'samples_and_rows': samples_and_rows,
        'corpus_path': corpus_out_path,
        'corpus_sha256': corpus_sha,
        'corpus_tokens': corpus_tokens,
        'dataset_sha256': dataset_sha,
        'scorer_sha256': scorer_sha,
        'max_tokens': max_tokens,
    }


def measure_l3_arm_368_gsm8k_and_ppl(
    *,
    role: str,
    candidate_id: str,
    server_bin: Path,
    ppl_bin: Path,
    lib_dir: Path,
    model_gguf: Path,
    model_sha256: str,
    suite: dict[str, Any],
    port: int = 18986,
    worker_log: Path | None = None,
    extra_env: dict[str, str] | None = None,
    on_eval_pgid: Any = None,
) -> dict[str, Any]:
    """Run full 368-case GSM8K + llama-perplexity PPL in Phase B for untouched lab_quality.py verification."""
    ensure_repo_and_site_on_syspath()
    from jiuwenswarm.factory.release import digest_of
    from jiuwenswarm.lab_agent import gsm8k

    engine_sha = sha256_file(server_bin)
    launch_sha = digest_of({'role': role, 'env': dict(extra_env or {})})
    env = dict(os.environ)
    env['LD_LIBRARY_PATH'] = f'{lib_dir}:/usr/local/cuda/lib64:{env.get("LD_LIBRARY_PATH", "")}'
    if extra_env:
        env.update(extra_env)

    # Match benchmarks/ifbench/quality_native.py: sequential --parallel 1 eliminates continuous-batching FP race jitter
    srv_cmd = [
        str(server_bin),
        '-m',
        str(model_gguf),
        '--host',
        '127.0.0.1',
        '--port',
        str(port),
        '-c',
        '4096',
        '-ngl',
        '99',
        '--parallel',
        '1',
        '--no-webui',
    ]
    srv_log = (worker_log.parent if worker_log else Path('/tmp')) / f'l3_{role}_{candidate_id}.log'
    with srv_log.open('w', encoding='utf-8') as lf:
        proc = subprocess.Popen(
            srv_cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        if callable(on_eval_pgid):
            on_eval_pgid(proc.pid)
        try:
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'L3 {role} server exited early ({proc.returncode})')
                if http_health_ok(f'http://127.0.0.1:{port}/health'):
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError(f'L3 {role} server readiness timed out')

            host_port = f'127.0.0.1:{port}'
            max_tokens = int(suite['max_tokens'])
            cfg = {'max_tokens': max_tokens}

            cases: list[dict[str, Any]] = []
            for sample, row in suite['samples_and_rows']:
                req = gsm8k.payload(row['question'], max_tokens)
                resp = gsm8k.predict(host_port, req)
                rec = {'index': sample['index'], 'reference': row, 'request': req, 'response': resp}
                try:
                    sc = gsm8k.evaluate(rec, sample, cfg)
                    cases.append({'id': f"gsm8k:{sample['index']}", 'correct': bool(sc['correct'])})
                except ValueError:
                    if role == 'reference':
                        raise
                    cases.append({'id': f"gsm8k:{sample['index']}", 'correct': False})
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

    ppl_cmd = [
        str(ppl_bin),
        '-m',
        str(model_gguf),
        '-f',
        str(suite['corpus_path']),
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
        timeout=240.0,
        check=True,
    )
    ppl_out = ppl_proc.stdout + '\n' + ppl_proc.stderr
    m_ppl = re.search(r'Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)', ppl_out)
    if not m_ppl:
        raise RuntimeError(f'Failed to parse Final estimate PPL from llama-perplexity:\n{ppl_out[-600:]}')
    ppl_val = float(m_ppl.group(1))
    correct_n = sum(1 for c in cases if c['correct'])
    if worker_log is not None:
        with worker_log.open('a', encoding='utf-8') as wf:
            wf.write(
                f'[L3_ORACLE] role={role} candidate={candidate_id} gsm8k={correct_n}/{len(cases)} '
                f'ppl={ppl_val:.4f} sha256={engine_sha[:12]}\n'
            )
            wf.flush()

    ppl_sha = sha256_file(ppl_bin)
    libs = scan_shared_library_digests(lib_dir)
    gpu_uuid = detect_gpu_uuid()
    return {
        'identity': {
            'candidate_id': candidate_id,
            'engine_sha256': engine_sha,
            'model_sha256': model_sha256,
            'launch_sha256': launch_sha,
        },
        'dataset_sha256': suite['dataset_sha256'],
        'scorer_sha256': suite['scorer_sha256'],
        'corpus_sha256': suite['corpus_sha256'],
        'cases': cases,
        'perplexity': {'token_count': int(suite['corpus_tokens']), 'value': ppl_val},
        'perplexity_sha256': ppl_sha,
        'libraries': libs,
        'gpu_uuid': gpu_uuid,
        'runtime': {
            'server': {'@executable': engine_sha, **libs},
            'perplexity': {'@executable': ppl_sha, **libs},
        },
    }
