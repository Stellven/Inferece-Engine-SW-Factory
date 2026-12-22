import threading

from jiuwenswarm.factory.cdr_fast_build import build_unique_sources_parallel


def test_ready_callback_runs_before_sibling_finishes(tmp_path):
    released = threading.Event()
    seen = []

    def slow():
        assert released.wait(5)
        return {'tree_sha': 'slow'}

    def ready(key, result):
        seen.append((key, result['ok']))
        if key == 'fast':
            released.set()

    result = build_unique_sources_parallel(
        {'slow': slow, 'fast': lambda: {'tree_sha': 'fast'}},
        cache_root=tmp_path, max_workers=2, on_result=ready,
    )
    assert seen == [('fast', True), ('slow', True)]
    assert len(result['builds']) == 2



def test_lab_can_measure_before_last_tree_and_propagates_producer_errors():
    import pytest
    from jiuwenswarm.factory.bluezone_wave_worker import _stream_builds

    measured = threading.Event()

    def produce(emit):
        emit('first')
        assert measured.wait(5)
        emit('second')

    def measure(ready):
        assert next(ready) == 'first'
        measured.set()
        return list(ready)

    assert _stream_builds(produce, measure) == ['second']
    assert _stream_builds(lambda emit: None, measure) == []

    def fail(emit):
        raise RuntimeError('worker failed')

    with pytest.raises(RuntimeError, match='worker failed'):
        _stream_builds(fail, measure)


def test_local_engine_archive_round_trip(tmp_path):
    import json
    import tarfile
    from jiuwenswarm.factory import bluezone_runtime

    app = tmp_path / 'app'
    app.mkdir()
    binary = app / 'llama-server'
    binary.write_bytes(b'executable')
    binary.chmod(0o755)
    library = app / 'libfoo.so'
    library.write_bytes(b'library')
    digest = bluezone_runtime.sha256_file
    build = dict(status='succeeded', image_built=False, base_commit='a' * 40,
                 head_tree='b' * 40, executable_sha256=digest(binary),
                 runtime_libraries={'libfoo.so': digest(library)},
                 recipe='source-only', flags=['-DGGML_CUDA=ON'], toolchain={'cmake': 'actual'})
    archive = bluezone_runtime.package_managed_build(build, binary, tmp_path / 'archives')
    assert archive == bluezone_runtime.package_managed_build(build, binary, tmp_path / 'archives')
    restored = bluezone_runtime.unpack_managed_build(archive, tmp_path / 'unpacked')
    assert restored.read_bytes() == binary.read_bytes()
    assert (restored.parent / 'libfoo.so').read_bytes() == library.read_bytes()
    with tarfile.open(archive['path']) as tar:
        manifest = json.load(tar.extractfile('manifest.json'))
    assert manifest['source'] == {'base_commit': 'a' * 40, 'head_tree': 'b' * 40}
    assert manifest['flags'] == build['flags']
