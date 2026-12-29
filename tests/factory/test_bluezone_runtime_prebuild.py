"""Exercise the sealed Git source and the actual Lab entry point, without CUDA."""
import json
from pathlib import Path
import platform
import subprocess
import sys
from unittest.mock import Mock

import pytest

from jiuwenswarm.factory import bluezone_screen as screen, fresh_bluezone as fresh, gui_wave_lab, lab_build


VALID = {
    'switches': {'LLAMA_BLUEZONE_CUDA_DECODE': True},
    'env': {'GGML_FUTURE_TILE': '64'},
    'launch': {'-fa': 'on'},
    'activation_markers': ['mamba_block_fuse: active = True'],
    'speculation': {'mode': 'ngram-mod', 'batch': 3},
}


def _bundle(tmp_path, content, *, base=None, executable=False, buildable=False, code=None):
    src = tmp_path / 'source'
    src.mkdir()

    def git(*args):
        subprocess.run(['git', '-C', str(src), '-c', 'user.name=test', '-c', 'user.email=test@example.org',
                        *args], check=True, capture_output=True)

    git('init', '-q')
    if buildable:
        (src / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.10)\nproject(test C)\n'
            'set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)\n'
            'add_executable(llama-server main.c)\n')
        (src / 'main.c').write_text('int main(void) { return 0; }\n')
    path = src / fresh.RUNTIME_FILE
    if base is not None:
        path.write_bytes(base)
    git('add', '-A')
    git('commit', '--allow-empty', '-qm', 'base')
    if code is not None:
        (src / 'kernel.cu').write_text(code)
    if content is None:
        path.unlink(missing_ok=True)
    else:
        path.write_bytes(content)
    git('add', '-A')
    if executable:
        git('update-index', '--chmod=+x', fresh.RUNTIME_FILE)
    git('commit', '--allow-empty', '-qm', 'candidate')
    archive = tmp_path / 'candidate.tar'
    lab_build.make_bundle(src, 'HEAD^', archive, include_base=True, worktree=False)
    return archive


@pytest.mark.parametrize('mode', ['managed', 'fresh'])
@pytest.mark.parametrize('content, error', [
    (b'{"LLAMA_BLUEZONE_CUDA_DECODE":true}', 'LLAMA_BLUEZONE_CUDA_DECODE'),
    (b'{"env":{"LD_PRELOAD":"/tmp/x.so"}}', 'LD_PRELOAD'),
    (b'{"env":{"GGML_TILE":1}}', 'GGML_TILE'),
    (b'{"env":{"LLAMA_FUTURE_OPT":true}}', 'LLAMA_FUTURE_OPT'),
    (b'{"switches":{"LLAMA_DEBUG_KERNEL":true}}', 'LLAMA_DEBUG_KERNEL'),
    (b'{"launch":{"--port":"1234"}}', '--port'),
    (b'{"env":{}, "env":{}}', 'env'),
    (b'{"switches":', fresh.RUNTIME_FILE),
    (b'{}' + b' ' * 4095, fresh.RUNTIME_FILE),
])
def test_invalid_source_never_reaches_assemble(tmp_path, monkeypatch, mode, content, error):
    bundle = _bundle(tmp_path, content)
    assemble = Mock(side_effect=AssertionError('invalid candidate reached the compiler'))
    monkeypatch.setattr(lab_build, 'assemble', assemble)
    with pytest.raises(ValueError, match=error):
        gui_wave_lab._build(bundle, tmp_path / 'cache', tmp_path, mode)
    assemble.assert_not_called()
    # A newly added file needs no cold import of the engine's Git history to reject it.
    assert not (tmp_path / 'cache' / 'git').exists()


@pytest.mark.parametrize('flag', ['-ctk', '--cache-type-k', '-ctv', '--cache-type-v'])
def test_fresh_kv_pin_precedes_compilation_and_applies_to_seeds(tmp_path, monkeypatch, flag):
    runtime = {'launch': {flag: 'q8_0', '-fa': 'on'}}
    blob = json.dumps(runtime).encode()
    bundle = _bundle(tmp_path, blob)
    assemble = Mock(side_effect=AssertionError('conflicting Fresh KV reached compiler'))
    monkeypatch.setattr(lab_build, 'assemble', assemble)
    with pytest.raises(ValueError, match='cache-type-.*f16'):
        gui_wave_lab._build(bundle, tmp_path / 'cache', tmp_path, 'fresh')
    assemble.assert_not_called()
    with pytest.raises(ValueError, match='cache-type-.*f16'):
        fresh.runtime_launch(runtime)
    assert screen.validate_runtime_file(blob, mode='managed') == runtime
    assert 'q8_0' in screen.launch(runtime)[0]
    runtime['launch'][flag] = 'f16'
    assert screen.validate_runtime_file(json.dumps(runtime).encode(), mode='fresh') == runtime
    assert '--flash-attn' in fresh.runtime_launch(runtime)[0]


def test_fresh_merged_runtime_cannot_override_cache_pins():
    from jiuwenswarm.factory import bluezone_wave_worker as worker

    merged = screen.merged_runtime(VALID, {'launch': {'--cache-type-v': 'q4_0'}})
    with pytest.raises(ValueError, match='cache-type-v.*f16'):
        worker._contender({'measurement_delivery': 'd'}, {'executable_sha256': 'a' * 64, 'runtime': merged,
                           'runtime_libraries': {}}, Path('unused'), managed=False, resident=False)


@pytest.mark.skipif(sys.platform != 'linux', reason='The isolated build CLI requires Linux prctl')
def test_isolated_runtime_error_survives_wave_diagnostic_limit(tmp_path):
    bundle = _bundle(tmp_path, b'{"LLAMA_BLUEZONE_CUDA_DECODE":true}')
    result = subprocess.run([sys.executable, '-m', 'jiuwenswarm.factory.gui_wave_lab', 'build',
                             bundle, tmp_path / 'cache', tmp_path, 'managed'],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode
    # lab_python retains the last 600 characters. The wave saves the first 600 including its prefix.
    error = f'Isolated lab process failed: {result.stderr[-600:].strip()}'
    assert 'LLAMA_BLUEZONE_CUDA_DECODE' in error[:600]


@pytest.mark.parametrize('base,content,expected', [
    (None, json.dumps(VALID).encode(), VALID),
    (b'{"bad":true}', b'{}', {}),
    (b'{}', json.dumps(VALID).encode(), VALID),
    (b'{"bad":true}', None, None),
    (json.dumps(VALID).encode(), json.dumps(VALID).encode(), VALID),
    (None, None, None),
])
def test_build_uses_final_tree_even_when_no_cached_checkout_exists(tmp_path, monkeypatch, base, content, expected):
    bundle = _bundle(tmp_path, content, base=base)
    source = lab_build.read_bundle(bundle)['source']
    # A cache hit has an app and a receipt, but need not retain a working checkout.
    assemble = Mock(return_value=dict(app=str(tmp_path), head_tree=source['head_tree'], base_commit=source['base_commit']))
    monkeypatch.setattr(lab_build, 'assemble', assemble)
    receipt = gui_wave_lab._build(bundle, tmp_path / 'cache', tmp_path, 'managed')
    assemble.assert_called_once()
    assert receipt.get('runtime') == expected
    assert ('runtime' in receipt) == (expected is not None)
    assert receipt['runtime_libraries'] == {}


@pytest.mark.parametrize('code,expected', [
    ('static bool logged = false;\nif (!logged) {\n logged = true;\n GGML_LOG_INFO("active");\n}\n', False),
    ('// diagnostics only\nfprintf(stderr, "active");\n', False),
    ('if (enabled) { GGML_LOG_INFO("active"); }\n', False),
    ('GGML_LOG_INFO("%s",\n    marker);\n', False),
    ('GGML_LOG_INFO("active; parameters loaded");\n', False),
    (r'GGML_LOG_INFO("active \"; // \""); /* comment; */', False),
    ('GGML_LOG_INFO(R"msg(active "; parameters)msg");\n', False),
    ('if (getenv("LLAMA_PRINT")) { GGML_LOG_INFO("active"); }\n', False),
    ('if (trace && (n > 0))\n  std::cerr << "active;" << n << std::endl;\n', False),
    ('if (getenv("LOG")) { GGML_LOG_INFO("active;"); compute(); }\n', True),
    ('/* comment; */ output[0] = 42;\n', True),
    ('if (enabled) {\n    compute();\n    GGML_LOG_INFO("done;");\n}\n', True),
    ('GGML_LOG_INFO("active"); output[i] += a[i] * b[i];\n', True),
    ('if (enabled) { compute(); }\n', True),
    ('GGML_LOG_INFO("active");\noutput[i] += a[i] * b[i];\n', True),
    (None, None),
])
def test_build_classifies_verified_changes_independently_of_runtime(tmp_path, monkeypatch, code, expected):
    bundle = _bundle(tmp_path, json.dumps(VALID).encode(), code=code)
    monkeypatch.setattr(lab_build, 'assemble', Mock(return_value=dict(app=str(tmp_path))))
    receipt = gui_wave_lab._build(bundle, tmp_path / 'cache', tmp_path, 'managed')
    assert receipt['runtime'] == VALID and receipt['substantive_patch_ok'] is expected


@pytest.mark.parametrize('substantive,runtime,eligible', [
    (None, {}, False), (None, {'launch': {'-fa': 'on'}}, True), (False, {'launch': {'-fa': 'on'}}, False),
    (True, {}, True),
])
def test_worker_distinguishes_runtime_experiments_from_trivial_patches(tmp_path, substantive, runtime, eligible):
    from jiuwenswarm.factory import bluezone_wave_worker as worker

    build = dict(executable_sha256='a' * 64, runtime_libraries={}, runtime=runtime, substantive_patch_ok=substantive)
    arm = worker._contender({}, build, tmp_path / 'server', managed=True, resident=False)
    row = {}
    gui_wave_lab._activation(row, arm, [])
    assert (row.get('status') != 'inactive') is eligible


@pytest.mark.parametrize('base', [b'{}', b'{"env":{"LLAMA_DEBUG_KERNEL":"1"}}'], ids=['modified', 'inherited'])
def test_bad_runtime_still_checked_against_base(tmp_path, monkeypatch, base):
    bundle = _bundle(tmp_path, b'{"env":{"LLAMA_DEBUG_KERNEL":"1"}}', base=base)
    monkeypatch.setattr(lab_build, 'assemble', lambda *a, **kw: pytest.fail('unexpected compile'))
    with pytest.raises(ValueError, match='LLAMA_DEBUG_KERNEL'):
        gui_wave_lab._build(bundle, tmp_path / 'cache', tmp_path, 'managed')
    assert (tmp_path / 'cache' / 'git').is_dir()


def test_executable_runtime_file_rejected_before_build(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, b'{}', executable=True)
    monkeypatch.setattr(lab_build, 'assemble', lambda *a, **kw: pytest.fail('unexpected compile'))
    with pytest.raises(ValueError, match=fresh.RUNTIME_FILE):
        gui_wave_lab._build(bundle, tmp_path / 'cache', tmp_path, 'managed')


def test_preflight_rejects_wrong_source_tree(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, b'{}')
    unpack = lab_build._unpack

    def wrong_tree(*args):
        document = unpack(*args)
        document['source']['head_tree'] = 'a' * 40
        return document

    monkeypatch.setattr(lab_build, '_unpack', wrong_tree)
    monkeypatch.setattr(lab_build, 'assemble', lambda *a, **kw: pytest.fail('unexpected compile'))
    with pytest.raises(ValueError, match='admitted tree'):
        gui_wave_lab._build(bundle, tmp_path / 'cache', tmp_path, 'managed')


@pytest.mark.parametrize('mode', ['managd', ''])
def test_bad_mode_rejected_at_build_entry(tmp_path, mode, monkeypatch):
    monkeypatch.setattr(gui_wave_lab, '_bundle_runtime', Mock(side_effect=AssertionError('unexpected unpack')))
    monkeypatch.setattr(lab_build, 'assemble', Mock(side_effect=AssertionError('unexpected compile')))
    with pytest.raises(ValueError, match='Unsupported Bluezone runtime mode'):
        gui_wave_lab._build(tmp_path / 'unused.tar', tmp_path / 'cache', tmp_path, mode)


@pytest.mark.skipif(sys.platform != 'linux', reason='The isolated build CLI requires Linux prctl')
@pytest.mark.parametrize('content', [None, b'{}'], ids=['absent', 'present'])
@pytest.mark.parametrize('mode', ['managd', 'managed', None], ids=['typo', 'managed', 'omitted'])
def test_build_cli_validates_mode_independently_of_runtime_file(tmp_path, mode, content):
    bundle = _bundle(tmp_path, content, buildable=True)
    cache = tmp_path / 'cache'
    profile = 'spark-gb10' if platform.machine() in ('aarch64', 'arm64') else 'bluezone-sm89'
    command = [sys.executable, '-m', 'jiuwenswarm.factory.gui_wave_lab', 'build', bundle, cache, tmp_path]
    if mode is not None:
        command.append(mode)
    result = subprocess.run([*command, '--target-profile', profile], capture_output=True, text=True, timeout=60)
    if mode == 'managd':
        assert result.returncode and 'Unsupported Bluezone runtime mode' in result.stderr
        assert not (cache / 'slots').exists()
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)['status'] == 'succeeded'


def test_valid_source_compiles_once_and_reuses_the_verified_receipt(tmp_path):
    # A real CMake build exercises Lab's checkout, compilation and cache without a CUDA toolchain.
    bundle = _bundle(tmp_path, json.dumps(VALID).encode(), buildable=True)
    cache = tmp_path / 'cache'
    target = 'spark-gb10' if platform.machine() in ('aarch64', 'arm64') else 'bluezone-sm89'
    first = gui_wave_lab._build(bundle, cache, tmp_path, 'managed', target_profile=target)
    again = gui_wave_lab._build(bundle, cache, tmp_path, 'managed', target_profile=target)
    assert first['status'] == 'succeeded' and 'compile' in first['seconds']
    assert again['reused'] and again['build_key'] == first['build_key']
    assert first['runtime'] == again['runtime'] == VALID
    assert lab_build.sha256_file(Path(again['app']) / 'llama-server') == first['executable_sha256']


@pytest.mark.skipif(sys.platform != 'linux', reason='The isolated build CLI requires Linux prctl')
def test_isolated_build_cli_checks_the_selected_machine_before_cmake(tmp_path):
    bundle = _bundle(tmp_path, b'{}', buildable=True)
    cache = tmp_path / 'cache'
    command = [sys.executable, '-m', 'jiuwenswarm.factory.gui_wave_lab', 'build',
               bundle, cache, tmp_path, 'managed', tmp_path / 'ccache', '2', '--target-profile']
    native, foreign = ('bluezone-sm89', '89'), ('spark-gb10', '121')
    if platform.machine() in ('aarch64', 'arm64'):
        native, foreign = foreign, native
    rejected = subprocess.run([*command, foreign[0]], capture_output=True, text=True, timeout=30)
    assert rejected.returncode and 'Recipe source-only builds on' in rejected.stderr
    assert not (cache / 'slots').exists()
    # Build the same tiny C project through the worker CLI, without a GPU.
    result = subprocess.run([*command, native[0]], check=True, capture_output=True, text=True, timeout=60)
    record = json.loads(result.stdout)
    assert record['machine'] == platform.machine() and record['status'] == 'succeeded'
    assert f'-DCMAKE_CUDA_ARCHITECTURES={native[1]}-real' in record['flags']


@pytest.mark.parametrize('key', [
    'LLAMA_KV_OFFLOAD', 'LLAMA_MOE_OFFLOAD', 'GGML_CUDA_OFFSET', 'GGML_OFFLOAD_EXPERTS', 'LLAMA_CUTOFF_K',
])
def test_optimization_names_are_not_opt_out_tokens(key):
    runtime = {'env': {key: '1'}}
    assert screen.validate_runtime_file(json.dumps(runtime).encode()) == runtime
    assert fresh.runtime_launch(runtime) == ([], runtime['env'])
    assert screen.launch(screen.arm_runtime(runtime)) == ([], runtime['env'])


@pytest.mark.parametrize('key', [
    'LLAMA_FOO_OFF', 'LLAMA_OFF_KERNEL', 'LLAMA_DEBUG_KERNEL', 'GGML_DISABLE_FUSION',
    'GGML_LOG_LEVEL', 'LLAMA_LOG_LEVEL_OVERRIDE', 'LLAMA_DUMP_TENSORS', 'GGML_TRACE', 'AI4R_VERBOSE',
])
def test_explicit_opt_out_and_debug_controls_stay_blocked(key):
    with pytest.raises(ValueError, match=key):
        screen.launch({'switches': {key: True}}, allowed_env_keys=[key])
    with pytest.raises(ValueError, match=key):
        screen.arm_runtime({'env': {key: '1'}})


def test_runtime_file_rejects_unknown_mode():
    with pytest.raises(ValueError, match='managd'):
        screen.validate_runtime_file(b'{}', mode='managd')


def test_fresh_and_managed_use_identical_launch_rules():
    for mode in ('fresh', 'managed'):
        assert screen.validate_runtime_file(json.dumps(VALID).encode(), mode=mode) == VALID
    args, env = fresh.runtime_launch(VALID)
    assert (args, env) == screen.launch(VALID)
    assert args[-2:] == ['--flash-attn', 'on']
    assert env['LLAMA_BLUEZONE_CUDA_DECODE'] == '1'
    assert env['LLAMA_M6_MAMBA_SPEC_BATCH'] == '3'
    assert env['GGML_FUTURE_TILE'] == '64'


def test_seed_env_compatibility_and_no_conflicting_overrides():
    _, env = fresh.runtime_launch({'env': {'GGML_TILE': 64, 'LLAMA_OPT': False, 'GGML_GAIN': 0.5}})
    assert env == {'GGML_TILE': '64', 'LLAMA_OPT': '0', 'GGML_GAIN': '0.5'}
    for bad in (
        {'env': {'GGML_TILE': float('inf')}},
        {'env': {'LLAMA_KERNEL_DUMP': '1'}},
        {'env': {'LLAMA_M6_MAMBA_SPEC_BATCH': '2'}, 'speculation': VALID['speculation']},
        {'switches': VALID['switches'], 'env': {'LLAMA_BLUEZONE_CUDA_DECODE': '0'}},
        {'activation_markers': ['bad\nmarker']},
    ):
        with pytest.raises(ValueError):
            fresh.runtime_launch(bad)
