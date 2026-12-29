"""Native Lab target, cache and isolated launcher contracts without a CUDA driver."""
from pathlib import Path
import socket
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from jiuwenswarm.factory import cdr_fast_build as cdr, gui_wave_lab as lab, lab_build, targets


@pytest.mark.parametrize('profile,architecture,machines,sm', [
    ('bluezone-sm89', 'amd64', ('x86_64',), '89'),
    ('spark-gb10', 'arm64', ('aarch64', 'arm64'), '121'),
])
def test_native_recipe_matches_target(monkeypatch, tmp_path, profile, architecture, machines, sm):
    monkeypatch.setattr(lab, '_bundle_runtime', lambda *_: (None, None))
    assemble = Mock(return_value={})
    monkeypatch.setattr(lab_build, 'assemble', assemble)
    lab._build(tmp_path / 'bundle', tmp_path, tmp_path, target_profile=profile)
    recipe = assemble.call_args.kwargs['recipes']['source-only']
    assert recipe['machine'] == machines
    assert [f for f in recipe['flags'] if f.startswith('-DCMAKE_CUDA_ARCHITECTURES=')] == [
        f'-DCMAKE_CUDA_ARCHITECTURES={sm}-real']
    assert targets.PROFILES[profile]['architecture'] == architecture


@pytest.mark.parametrize('profile', ['typo', 'x86-64-cpu', 'jetson-orin', {'profile': 'spark-gb10', 'sm': '89'}])
def test_unadmitted_target_cannot_reuse_or_build(monkeypatch, tmp_path, profile):
    monkeypatch.setattr(lab, '_bundle_runtime', lambda *_: pytest.fail('read bundle before target check'))
    cache = tmp_path / 'cache'
    with pytest.raises(ValueError, match='[Tt]arget'):
        lab._build(tmp_path / 'bundle', cache, tmp_path, target_profile=profile)
    with pytest.raises(ValueError, match='[Tt]arget'):
        cdr.lookup_or_build_binary(tmp_path, 'tree', cache_root=cache, target_profile=profile)
    assert not cache.exists()


def test_spark_cannot_replace_bluezone_for_fresh_qualification(tmp_path):
    with pytest.raises(ValueError, match='require Bluezone'):
        lab._build(tmp_path / 'bundle', tmp_path, tmp_path, mode='fresh', target_profile='spark-gb10')
    with pytest.raises(ValueError, match='require Bluezone'):
        lab.benchmark(tmp_path, {}, {'gb10': '0'}, [], 100, fresh={}, target_profile='spark-gb10')


def test_same_tree_compiles_for_both_targets_without_cross_reuse(monkeypatch, tmp_path):
    commands = []

    def run(cmd, *, env, timeout):
        if '--build' in cmd:
            assert timeout == 1800
            binary = Path(cmd[2]) / 'bin' / 'llama-server'
            binary.parent.mkdir(parents=True)
            binary.write_text(str(len(commands)))
            binary.chmod(0o755)
        else:
            assert timeout == 300
            commands.append(cmd)

    monkeypatch.setattr(cdr, 'run_checked', run)
    cache = tmp_path / 'cache'
    paths = []
    for profile, sm in [('bluezone-sm89', '89'), ('spark-gb10', '121')]:
        result = cdr.lookup_or_build_binary(tmp_path, 'tree', cache_root=cache, target_profile=profile)
        assert not result['cache_hit']
        assert f'-DCMAKE_CUDA_ARCHITECTURES={sm}' in commands[-1]
        again = cdr.lookup_or_build_binary(tmp_path, 'tree', cache_root=cache, target_profile=profile)
        assert again['cache_hit'] and result['binary'] == again['binary']
        paths.append(Path(result['binary']))
    assert [p.read_text() for p in paths] == ['1', '2']
    assert len(commands) == 2 and commands[0][4] != commands[1][4]


def test_parallel_build_and_screen_honor_spark_target(tmp_path):
    def build(source, dest):
        dest.write_bytes(b'candidate')
        dest.chmod(0o755)
        return dest

    source = SimpleNamespace(tree='tree', worktree_dir=tmp_path, ok=True)
    result = cdr.build_unique_sources_parallel({'one': source}, cache_root=tmp_path, build_fn=build,
                                               target_profile='spark-gb10')
    binary = Path(result['builds']['one']['binary'])
    assert binary == cdr.cached_binary_path(tmp_path, 'tree', target_profile='spark-gb10')
    assert not cdr.cached_binary_path(tmp_path, 'tree').exists()
    sweep = cdr.run_dual_gpu_screened_sweep(
        ['one', 'two'], wave_id='spark', target_profile='spark-gb10',
        screen_fn=lambda *args: dict(parity=True, decode_tok_s=10))
    assert sweep['timing']['gpus_used'] == 1
    assert [row['gpu'] for row in sweep['results']] == ['0', '0']


@pytest.mark.parametrize('timeout', [None, 0, -1, float('inf'), float('nan')])
def test_cdr_cannot_disable_deadlines(tmp_path, timeout):
    with pytest.raises(ValueError, match='timeout'):
        cdr.lookup_or_build_binary(tmp_path, 'tree', cache_root=tmp_path, build_timeout=timeout)


@pytest.mark.parametrize('fail_configure', [True, False])
def test_timeout_propagates_and_discards_incomplete_cdr_build(monkeypatch, tmp_path, fail_configure):
    calls = []

    def hang(cmd, *, env, timeout):
        calls.append(timeout)
        if fail_configure or '--build' in cmd:
            stage, = tmp_path.rglob('.staging-*')
            (stage / 'llama-server').write_bytes(b'partial')
            raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(cdr, 'run_checked', hang)
    with pytest.raises(subprocess.TimeoutExpired) as failure:
        cdr.lookup_or_build_binary(tmp_path, 'tree', cache_root=tmp_path, configure_timeout=7, build_timeout=11)
    assert calls == ([7] if fail_configure else [7, 11])
    assert failure.value.timeout == calls[-1]
    assert not list(tmp_path.rglob('.staging-*'))
    assert not list(tmp_path.rglob('.ready')) and not list(tmp_path.rglob('llama-server'))


def test_each_isolated_measurement_uses_its_own_loopback_port(monkeypatch, tmp_path):
    engines = []
    endpoints = []

    def launch(command, **kwargs):
        host = command[command.index('--host') + 1]
        port = int(command[command.index('--port') + 1])
        assert host == '127.0.0.1' and port > 0 and port != 5175
        server = socket.socket()
        engines.append(server)
        server.bind((host, port))
        return MagicMock()

    monkeypatch.setattr(lab.subprocess, 'Popen', launch)
    monkeypatch.setattr(lab, '_ready', lambda engine, url: endpoints.append(url))
    monkeypatch.setattr(lab, '_completion', lambda url, *_: url)
    try:
        for gpu in ('one', 'two'):
            result = lab._measure(tmp_path / 'engine', dict(model='m', cuda=tmp_path), gpu, 1)
            assert result == {w['id']: [url] for w, url in zip(lab._workloads(1), endpoints[-2:], strict=True)}
            assert endpoints[-1] == 'http://%s:%d' % engines[-1].getsockname()
        assert len(set(endpoints)) == 4
    finally:
        for server in engines:
            server.close()
