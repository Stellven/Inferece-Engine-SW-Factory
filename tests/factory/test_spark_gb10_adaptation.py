"""Unit tests verifying DGX Spark (spark-gb10) adaptation across build, sweep, screening, and quality."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from benchmarks.ifbench import quality_native
from jiuwenswarm.factory import (
    bluezone_resident as resident,
    bluezone_runtime,
    cdr_fast_build,
    lab_quality_run,
    lab_screening_wave,
    release,
)
from jiuwenswarm.factory.lab_packaging import WAVE_COMPARISON_EXTENSION
from jiuwenswarm.factory.lab_screening import QUALITY
from jiuwenswarm.factory.lab_screening_wave import LabScreenings
from jiuwenswarm.lab_agent import gsm8k
from tests.factory.test_bluezone_e2e_handoff_239 import campaign, report


SPARK_GPU = 'GPU-af0921f3-eab6-7d17-90e8-a6d1e2298fa9'


def test_cuda_arch_resolves_from_target_profile(monkeypatch):
    monkeypatch.delenv('FACTORY_TARGET_PROFILE', raising=False)
    assert cdr_fast_build.cuda_architectures_for_target() == '89'
    assert cdr_fast_build.cuda_architectures_for_target('bluezone-sm89') == '89'
    assert cdr_fast_build.cuda_architectures_for_target('spark-gb10') == '121'
    assert cdr_fast_build.cuda_architectures_for_target('jetson-orin') == '87'
    monkeypatch.setenv('FACTORY_TARGET_PROFILE', 'spark-gb10')
    assert cdr_fast_build.cuda_architectures_for_target() == '121'
    assert cdr_fast_build.cuda_architectures_for_target('spark-gb10', '121-real') == '121-real'


def test_lookup_or_build_binary_uses_target_cuda_arch(tmp_path, monkeypatch):
    wt = tmp_path / 'wt'
    wt.mkdir()
    captured = []

    def fake_run(cmd, env=None, check=False):
        captured.append(list(cmd))
        if '--build' in cmd:
            out_bin = wt / 'build-cdr' / 'bin' / 'llama-server'
            out_bin.parent.mkdir(parents=True, exist_ok=True)
            out_bin.write_bytes(b'#!/bin/sh\necho ok\n')
            out_bin.chmod(0o755)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cdr_fast_build.subprocess, 'run', fake_run)
    info = cdr_fast_build.lookup_or_build_binary(
        wt, 'tree121', cache_root=tmp_path / 'cache', target_profile='spark-gb10',
    )
    assert info['cache_hit'] is False
    assert Path(info['binary']).is_file()
    cmake_cmd = captured[0]
    assert '-DCMAKE_CUDA_ARCHITECTURES=121' in cmake_cmd
    assert '-DCMAKE_CUDA_ARCHITECTURES=89' not in cmake_cmd


def test_paired_gpu_sweep_supports_single_gpu_sequential_mode(monkeypatch):
    closed = []
    monkeypatch.setattr(resident, '_close', lambda worker: closed.append(worker))
    order = []

    with cdr_fast_build.paired_gpu_sweep([SPARK_GPU], resident=True) as (dispatch, group):
        assert list(group.cards.keys()) == [SPARK_GPU]
        for label in ('stock', 'candidate'):
            pending = dispatch(lambda gpu, tag=label: (order.append((tag, gpu, threading.get_ident())), tag)[1])
            assert list(pending.keys()) == [SPARK_GPU]
            assert pending[SPARK_GPU].result() == label

    assert [tag for tag, _, _ in order] == ['stock', 'candidate']
    assert len({tid for _, _, tid in order}) == 1
    with pytest.raises(ValueError, match='distinct'):
        with cdr_fast_build.paired_gpu_sweep([], resident=False):
            pass
    with pytest.raises(ValueError, match='distinct'):
        with cdr_fast_build.paired_gpu_sweep(['g0', 'g0'], resident=False):
            pass


def test_spark_gb10_screening_and_quality_run_populates_arm64_sm121(tmp_path, monkeypatch):
    manager, plan = campaign(tmp_path, count=1)
    manager.factory_home = tmp_path / 'store'
    manifest = plan['handoff_manifest']
    manifest['target_profile'] = 'spark-gb10'
    selection = plan['deliveries'][0]
    for row in manifest['screening_plan']['tier1_main_effects']:
        if row['choices'] == selection['choices']:
            row.update(cdr_traits=['D:D5.kv'], gate_policy=QUALITY)
    manifest.pop('manifest_sha256')
    manifest['manifest_sha256'] = release.digest_of(manifest)

    binary = tmp_path / 'llama-server'
    binary.write_bytes(b'spark-arm64-binary')
    binary.chmod(0o700)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

    profile = dict(
        target_profile='spark-gb10',
        gpu_uuid=SPARK_GPU,
        cuda_root=str(tmp_path),
        choices=selection['choices'],
        perplexity_max_ratio=1.05,
        corpus=str(tmp_path / 'corpus.txt'),
    )
    Path(profile['corpus']).write_text('Independent Spark corpus')
    profile.update(
        dataset='test.jsonl',
        indices=list(range(400)),
        max_tokens=32,
        context=102,
        chunks=2,
        corpus_sha256=digest(Path(profile['corpus'])),
    )
    for role in ('candidate', 'reference'):
        model = tmp_path / f'{role}.gguf'
        model.write_bytes(role.encode())
        argv = ['-m', '{pack}/candidate.gguf', '-np', '1'] if role == 'candidate' else []
        launch = dict(
            argv=argv + ['--ctx-size', '9216'],
            env={'LLAMA_ENABLE_KERNEL': '1'} if role == 'candidate' else {},
            mounts=[dict(role='pack', target='/pack', readonly=True)],
        )
        profile[role] = dict(
            candidate_id='choice0' if role == 'candidate' else 'stock-q8',
            engine_sha256=digest(binary),
            server=str(binary),
            model=str(model),
            model_sha256=digest(model),
            launch=launch,
            libraries={},
            perplexity=str(binary),
            perplexity_sha256=digest(binary),
        )

    for stage, rid in selection['requests'].items():
        record = manager.deliveries[rid]
        record['target_profile'] = 'spark-gb10'
        record['contract']['document']['target'] = {'profile': 'spark-gb10'}
        record['assembly_receipt']['executable']['sha256'] = digest(binary)
        record['arm']['args'] = profile['candidate']['launch']['argv']
        if stage != 'stage1':
            record['extensions'][WAVE_COMPARISON_EXTENSION]['gate_policy'] = QUALITY
        if stage == 'stage2b':
            doc = record['release']['document']
            doc['engine'] = dict(executable=dict(sha256=digest(binary)))
            doc['launch']['arms']['candidate'] = profile['candidate']['launch']
            doc['pack']['members'] = [dict(sha256=profile['candidate']['model_sha256'])]
            record['release']['digest'] = release.digest_of(doc)
        record['contract']['sha256'] = release.digest_of(record['contract']['document'])
        res = report(stage, memory=2**30)
        if stage == 'stage1':
            res['evidence']['gate_policy'] = QUALITY
            res['evidence']['checks'].pop('greedy_token_parity')
        else:
            for arm in res['evidence']['execution']['compiled_tests'][stage]['arms'].values():
                arm['native_gpu']['device_uuid'] = SPARK_GPU
                arm['libraries_sha256'] = release.digest_of({})
        manager.reports[rid] = res

    profile_path = tmp_path / 'spark-quality.json'
    profile_path.write_text(json.dumps(profile))
    manager.config = {'held_out_quality': {'choice0': str(profile_path)}}
    (tmp_path / f'{SPARK_GPU}.lock').touch()
    monkeypatch.setenv('FACTORY_GPU_LOCK_DIR', str(tmp_path))

    @contextmanager
    def server(b, m, argv, env, log, deadline, settings, observe):
        command = quality_native._server_command(b, m, argv, 12345)
        log.write_text(json.dumps(command) + '\n' + json.dumps(dict(pid=1, gpu_uuid=SPARK_GPU)) + '\n')
        observe(SimpleNamespace(pid=1), 'server')
        yield lambda payload: dict(content='#### 0', tokens_predicted=3, tokens_evaluated=12, truncated=False)

    @contextmanager
    def child(command, env, stream, settings):
        print('perplexity: calculating perplexity over 2 chunks, n_ctx=102, batch_size=102, n_seq=1', file=stream)
        print('Final estimate: PPL = 5 +/- 0.1', file=stream)
        yield SimpleNamespace(pid=2, poll=iter([None, 0]).__next__, returncode=0)

    monkeypatch.setattr(gsm8k, 'selected', lambda d, idx: [dict(question=f'Q {i}', answer=f'#### {i % 2}') for i in idx])
    monkeypatch.setattr(quality_native, '_server', server)
    monkeypatch.setattr(quality_native, '_child', child)
    monkeypatch.setattr(quality_native, '_environment', lambda settings, arm: arm)
    monkeypatch.setattr(quality_native, '_on_gpu', lambda *a: True)
    monkeypatch.setattr(bluezone_runtime, 'loaded_libraries', lambda *a, **k: {'@executable': digest(binary)})

    screenings = LabScreenings(manager, tmp_path / 'campaigns')
    try:
        state = screenings.register(plan)
        assert state['target_profile'] == 'spark-gb10'
        for _ in range(4):
            screenings.tick()
        job, = screenings._quality_jobs.values()
        job.result(timeout=20)
        screenings.tick()
        final = screenings.get(state['screening_id'])
        assert final['state'] == 'completed'
        cand, = final['candidates'].values()
        assert cand['quality_gate'] == 'pass'
        assert cand['target_profile'] == 'spark-gb10'

        handoff = json.loads((screenings.directory / state['screening_id'] / 'wave-handoff.json').read_text())
        board = json.loads((screenings.directory / state['screening_id'] / 'stage2b-leaderboard.json').read_text())
        assert handoff['target_profile'] == 'spark-gb10'
        assert board['results'][0]['target_profile'] == 'spark-gb10'

        # Verify persisted quality contract & release package used spark-gb10 / arm64 / sm=121 / native_arm64
        contract_files = list((manager.factory_home / 'quality-runs').glob('*/contract.json'))
        assert len(contract_files) == 2
        for cf in contract_files:
            c = json.loads(cf.read_text())
            assert c['target']['profile'] == 'spark-gb10'
    finally:
        screenings.close()
