"""Regression and negative-control tests for fresh_bluezone.runtime_launch() (T6-F1)."""
from __future__ import annotations

import json
import pytest

from jiuwenswarm.factory import bluezone_screen, fresh_bluezone, scheduler_direct


@pytest.mark.parametrize('payload,expected_env', [
    ({'env': {'LLAMA_BLUEZONE_CUDA_GRAPH_REPLAY': '1'}}, {'LLAMA_BLUEZONE_CUDA_GRAPH_REPLAY': '1'}),
    ({'env': {'LLAMA_BLUEZONE_CUDA_DECODE': '1'}}, {'LLAMA_BLUEZONE_CUDA_DECODE': '1'}),
    ({'env': {'LLAMA_BLUEZONE_CUDA_EXPERT_PACK': '1'}}, {'LLAMA_BLUEZONE_CUDA_EXPERT_PACK': '1'}),
    ({'env': {'LLAMA_BLUEZONE_CUDA_COALESCE': '1'}}, {'LLAMA_BLUEZONE_CUDA_COALESCE': '1'}),
    ({'env': {'GGML_FUTURE_KERNEL_OPT': '1'}}, {'GGML_FUTURE_KERNEL_OPT': '1'}),
    ({'env': {'AI4R_FUSE_SSM': '1'}}, {'AI4R_FUSE_SSM': '1'}),
    ({'env': {'FACTORY_OPT_CUSTOM': '1'}}, {'FACTORY_OPT_CUSTOM': '1'}),
    ({'env': {'LLAMA_WORKSPACE_BUDGET_MIB': '2048'}}, {'LLAMA_WORKSPACE_BUDGET_MIB': '2048'}),
    ({'env': {'LLAMA_EXPERT_PRELOAD_MAX_SHARE': '0.50'}}, {'LLAMA_EXPERT_PRELOAD_MAX_SHARE': '0.50'}),
    ({'env': {'LLAMA_GQA_ROPE_OPT': '0'}}, {'LLAMA_GQA_ROPE_OPT': '0'}),
])
def test_runtime_launch_accepts_safe_top_level_env(payload, expected_env):
    parsed = json.loads(json.dumps(payload))
    argv, env = fresh_bluezone.runtime_launch(parsed)
    assert argv == []
    assert env == expected_env


@pytest.mark.parametrize('switches,expected_env', [
    ({'LLAMA_BLUEZONE_CUDA_EXPERT_PACK': True}, {'LLAMA_BLUEZONE_CUDA_EXPERT_PACK': '1'}),
    ({'LLAMA_BLUEZONE_CUDA_GRAPH_REPLAY': False}, {'LLAMA_BLUEZONE_CUDA_GRAPH_REPLAY': '0'}),
    ({'LLAMA_FUTURE_ARBITRARY_SWITCH': True}, {'LLAMA_FUTURE_ARBITRARY_SWITCH': '1'}),
    ({'GGML_FUTURE_TENSOR_CORE_PATH': True}, {'GGML_FUTURE_TENSOR_CORE_PATH': '1'}),
    ({'AI4R_FUTURE_PATH': False}, {'AI4R_FUTURE_PATH': '0'}),
    ({'FACTORY_OPT_FUTURE_PATH': True}, {'FACTORY_OPT_FUTURE_PATH': '1'}),
    ({'LLAMA_GQA_ROPE_OPT': True, 'LLAMA_MAMBA_BLOCK_FUSE': False},
     {'LLAMA_GQA_ROPE_OPT': '1', 'LLAMA_MAMBA_BLOCK_FUSE': '0'}),
])
def test_runtime_launch_accepts_safe_switches_generically(switches, expected_env):
    argv, env = fresh_bluezone.runtime_launch({'switches': switches})
    assert argv == []
    assert env == expected_env


@pytest.mark.parametrize('forbidden_key', [
    'LD_PRELOAD',
    'LD_LIBRARY_PATH',
    'DYLD_INSERT_LIBRARIES',
    'PATH',
    'PYTHONPATH',
    'CUDA_VISIBLE_DEVICES',
    'CUDA_DEVICE_ORDER',
    'OPENAI_API_KEY',
    'HF_TOKEN',
    'COCKPIT_OPERATOR_TOKEN',
    'FACTORY_AGENT_API_KEY',
    'LLAMA_ARG_MODEL',
    'LLAMA_ARG_PORT',
    'LLAMA_API_KEY',
])
def test_runtime_launch_rejects_forbidden_keys_in_env_and_switches(forbidden_key):
    with pytest.raises(ValueError, match='Forbidden Bluezone runtime environment variable'):
        fresh_bluezone.runtime_launch({'env': {forbidden_key: '/tmp/x.so'}})
    with pytest.raises(ValueError, match='Forbidden Bluezone runtime environment variable'):
        fresh_bluezone.runtime_launch({'switches': {forbidden_key: True}})


@pytest.mark.parametrize('bad_key', [
    'BAD-KEY',
    'UNPREFIXED_KEY',
    'llama_bluezone_cuda_decode',
    'LLAMA_',
    'LLAMA_FOO\nBAR',
])
def test_runtime_launch_rejects_invalid_keys_in_env_and_switches(bad_key):
    with pytest.raises(ValueError, match='Unsupported Bluezone runtime environment'):
        fresh_bluezone.runtime_launch({'switches': {bad_key: True}})
    with pytest.raises(ValueError, match='Unsupported Bluezone runtime environment'):
        fresh_bluezone.runtime_launch({'env': {bad_key: '1'}})


@pytest.mark.parametrize('token', scheduler_direct._OPT_OUT_OR_DEBUG_TOKENS)
def test_runtime_launch_rejects_opt_out_and_debug_tokens(token):
    key = f'LLAMA_{token}_FLAG'
    with pytest.raises(ValueError, match='opt-out or debug'):
        fresh_bluezone.runtime_launch({'env': {key: '1'}})
    with pytest.raises(ValueError, match='opt-out or debug'):
        fresh_bluezone.runtime_launch({'switches': {key: True}})


@pytest.mark.parametrize('bad_value', ['true', '1', '0', 1, 0, None, [], {}])
def test_runtime_launch_rejects_non_bool_switch_values(bad_value):
    with pytest.raises(ValueError, match='booleans'):
        fresh_bluezone.runtime_launch({'switches': {'LLAMA_GQA_ROPE_OPT': bad_value}})


@pytest.mark.parametrize('key,bad_value', [
    ('LLAMA_FUTURE_OPT', {'nested': '1'}),
    ('LLAMA_FUTURE_OPT', ['1']),
    ('LLAMA_FUTURE_OPT', object()),
    ('LLAMA_FUTURE_OPT', float('nan')),
    ('LLAMA_FUTURE_OPT', float('inf')),
    ('LLAMA_FUTURE_OPT', True),
    ('LLAMA_FUTURE_OPT', 1),
    ('LLAMA_FUTURE_OPT', None),
    ('LLAMA_FUTURE_OPT', ''),
    ('LLAMA_FUTURE_OPT', '1' * (bluezone_screen.MAX_ENV_VALUE_LEN + 1)),
    ('LLAMA_FUTURE_OPT', '1\nLD_PRELOAD=/tmp/x.so'),
    ('LLAMA_FUTURE_OPT', '1\r\nfoo'),
    ('LLAMA_FUTURE_OPT', '1\x00evil'),
    ('LLAMA_FUTURE_OPT', '../etc/passwd'),
    ('LLAMA_FUTURE_OPT', '/tmp/evil.so'),
    ('LLAMA_FUTURE_OPT', '$(whoami)'),
    ('LLAMA_FUTURE_OPT', '1;id'),
    ('LLAMA_GQA_ROPE_OPT', 'yes'),
    ('LLAMA_GQA_ROPE_OPT', 'true'),
])
def test_runtime_launch_rejects_invalid_env_values(key, bad_value):
    with pytest.raises(ValueError, match='Invalid Bluezone runtime environment value'):
        fresh_bluezone.runtime_launch({'env': {key: bad_value}})


@pytest.mark.parametrize('bad_runtime', [
    None,
    [],
    'env',
    {'launch': {'--batch-size': '8'}},
    {'activation_markers': ['active']},
    {'unknown': {}},
    {'env': 'not-a-mapping'},
    {'switches': ['LLAMA_GQA_ROPE_OPT']},
])
def test_runtime_launch_rejects_invalid_top_level_shapes(bad_runtime):
    with pytest.raises(ValueError):
        fresh_bluezone.runtime_launch(bad_runtime)


def test_runtime_launch_rejects_conflicting_switch_and_env_and_accepts_matching():
    argv, env = fresh_bluezone.runtime_launch({
        'switches': {'LLAMA_GQA_ROPE_OPT': True},
        'env': {'LLAMA_GQA_ROPE_OPT': '1', 'GGML_FUTURE_TILE': '64'},
    })
    assert argv == []
    assert env == {'LLAMA_GQA_ROPE_OPT': '1', 'GGML_FUTURE_TILE': '64'}
    with pytest.raises(ValueError, match='Conflicting Bluezone runtime environment variable'):
        fresh_bluezone.runtime_launch({
            'switches': {'LLAMA_GQA_ROPE_OPT': True},
            'env': {'LLAMA_GQA_ROPE_OPT': '0'},
        })


@pytest.mark.parametrize('mode', ['ngram-mod', 'ngram-cache', 'ngram-simple', 'ngram-map-k'])
def test_runtime_launch_preserves_speculation_validation_and_env_merging(mode):
    spec = {'mode': mode, 'lookup': 4, 'batch': 4}
    argv, env = fresh_bluezone.runtime_launch({
        'env': {'LLAMA_BLUEZONE_CUDA_GRAPH_REPLAY': '1'},
        'speculation': spec,
    })
    assert '--spec-type' in argv and mode in argv
    assert env['LLAMA_BLUEZONE_CUDA_GRAPH_REPLAY'] == '1'
    spec_argv, spec_env = bluezone_screen.launch({'speculation': spec})
    assert spec_argv == argv
    for key, val in spec_env.items():
        assert env[key] == val
    with pytest.raises(ValueError, match='Conflicting Bluezone speculation environment'):
        fresh_bluezone.runtime_launch({
            'env': {'LLAMA_M6_MAMBA_SPEC_BATCH': '2'},
            'speculation': {'mode': 'ngram-cache', 'batch': 4},
        })
    with pytest.raises(ValueError, match='ngram modes'):
        fresh_bluezone.runtime_launch({'speculation': {'mode': 'bad-mode', 'batch': 4}})


def test_public_fields_keeps_attachments_managed_only():
    assert 'attachments' not in fresh_bluezone.PUBLIC_FIELDS
