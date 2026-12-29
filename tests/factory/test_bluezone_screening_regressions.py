"""Offline regressions adapted from the independent PR #273 functional probes."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from threading import Event, Lock
import subprocess
import sys

import pytest

from deploy.lab_agent import activation_parity_prefix, lab_loop_manager
from deploy.lab_agent import spark_command_adapter as adapter
from deploy.lab_agent import spark_benchmark_router
from jiuwenswarm.factory import contract_v2, lab_packaging, scheduler_direct
from jiuwenswarm.factory.lab_manager import PAIRED_VERIFICATION_EXTENSION
from jiuwenswarm.factory.release import digest_of
from jiuwenswarm.factory.variant_matrix import SlotOption, SlotSpec, VariantCombo, export_screening_handoff
from test_bluezone_wave_dispatch import isolate_wave_notifications, lock_dir, mismatch_tier, wave  # noqa: F401
from test_lab_compiled_abi import _bluezone_delivery
from test_lab_release import oci_layout


@pytest.mark.parametrize('runtime', [None, {'activation_markers': ['mamba_block_fuse: active']}])
def test_formal_stock_and_candidate_enable_info_markers(tmp_path, runtime):
    from jiuwenswarm.factory import gui_wave_lab
    command, _ = gui_wave_lab._server(tmp_path / 'llama-server', dict(model='model', cuda=tmp_path),
                                      'gpu', '127.0.0.1', runtime, port=5191)
    assert command.count('-lv') == 1 and command[command.index('-lv') + 1] == '4'


def test_formal_rate_is_first_stream_even_if_repeating_would_double_speed(monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace
    from jiuwenswarm.factory import gui_wave_lab as lab, bluezone_screen as screen

    requests = []
    # The second call would see a warm table and take half as long per token.
    ticks = iter([0, .01, .02, .03])
    monkeypatch.setattr(screen, 'time', SimpleNamespace(monotonic=lambda: next(ticks) / max(1, len(requests))))

    def request(req, timeout):
        requests.append(json.loads(req.data))
        events = [dict(tokens=[1], content='a'), dict(tokens=[2], content='b'),
                  dict(stop=True, stop_type='limit', tokens_predicted=2, timings=dict(
                      predicted_per_second=100 * len(requests), predicted_n=2, draft_n=4, draft_n_accepted=1))]
        return BytesIO(b''.join(b'data: ' + json.dumps(e).encode() + b'\n' for e in events))

    def prime(url, data, timeout):
        requests.append(data)
        return dict(tokens=[1, 2], content='ab', stop=True, stop_type='limit',
                    timings=dict(predicted_per_second=100))

    monkeypatch.setattr(lab, '_fetch', prime)
    monkeypatch.setattr(screen.HTTP, 'open', request)
    sample = lab._completion('http://localhost', lab.WORKLOADS[0])
    assert len(requests) == 1 and requests[0]['stream'] is requests[0]['return_tokens'] is True
    assert requests[0]['cache_prompt'] is False and requests[0]['temperature'] == 0
    assert sample['decode_tok_s'] == pytest.approx(100) and sample['server_decode_tok_s'] == 100
    assert (sample['draft_n'], sample['draft_n_accepted']) == (4, 1)
    assert lab._signature(sample) == ([1, 2], 'ab', 'limit')


def test_statistics_preserve_cold_repeats_and_draft_totals():
    from jiuwenswarm.factory import gui_wave_lab as lab

    first = dict(tokens=[1, 2], text='ab', stop_type='limit', decode_tok_s=100,
                 ttft_ms=2, itl_p95_ms=10, draft_n=24, draft_n_accepted=9)
    second = dict(first, decode_tok_s=120, draft_n=20, draft_n_accepted=8)
    row = lab.sample_result('gpu', {'a': [first, second]}, 100, {'a': [first]})
    assert row['workload_stats']['a'] == dict(repeats_ok=2, mean=110, stdev=pytest.approx(200 ** .5),
                                              draft_n=44, draft_n_accepted=17)
    assert row['parity'] and row['decode_tok_s'] == 110
    assert 'warm_repeat_tok_s' not in row
    second['tokens'] = [1, 3]
    row = lab.sample_result('gpu', {'a': [first, second]}, 100, {'a': [first]})
    assert not row['parity'] and row['workload_stats']['a']['repeats_ok'] == 1


def test_each_formal_prompt_runs_in_a_new_server_without_warming_the_measured_request(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from jiuwenswarm.factory import gui_wave_lab as lab

    endpoints, calls = [], []

    def launch(*args):
        endpoints.append(str(len(endpoints)))
        return [], {}, endpoints[-1]

    def complete(endpoint, workload, **kwargs):
        calls.append((endpoint, workload['id'], kwargs.get('warmup', False)))
        return dict(tokens=[1], text='ok', stop_type='limit')

    monkeypatch.setattr(lab, 'isolated_server', launch)
    monkeypatch.setattr(lab, 'process_group', lambda *a, **kw: nullcontext())
    monkeypatch.setattr(lab, '_ready', lambda *a: None)
    monkeypatch.setattr(lab, '_completion', complete)
    for _ in range(2):
        samples = lab._measure(tmp_path / 'server', {}, 'gpu', 2)
        assert all(len(repeats) == 1 for repeats in samples.values())
    assert [name for _, name, _ in calls] == [w['id'] for w in lab.WORKLOADS] * 2
    assert len({endpoint for endpoint, _, _ in calls}) == 8
    assert not any(warmup for _, _, warmup in calls)


@pytest.mark.parametrize('screened,drift', [(False, 1), (False, 2), (True, 2)])
def test_bad_sources_cannot_displace_a_healthy_sibling(wave, monkeypatch, screened, drift):
    """The real dispatcher, archive, paired measurement, publication and replay run around fixture GPUs."""
    from copy import deepcopy
    from jiuwenswarm.factory import (
        bluezone_runtime, bluezone_wave_dispatch as dispatch, gui_wave_executor as gui,
        gui_wave_lab as lab, lab_build,
    )
    from test_bluezone_fast_screen import stage_samples

    args, _ = wave
    directory, inputs, _, deliveries, handoff = args
    original, admitted = deliveries.pop(), handoff['deliveries'].pop()
    builds = []
    trees = {}
    marker = 'mamba_block_fuse: active'
    for index, name in enumerate(('broken', 'broken-alt', 'wrong', 'inactive', 'logging', 'healthy')):
        tree = name.split('-')[0]
        bundle = directory / f'{name}.tar'
        bundle.write_text(tree)
        trees[tree] = dict(original['source'], head_tree=sha(tree.encode())[:40])
        runtime = dict(activation_markers=[marker])
        if name == 'broken-alt':
            runtime['launch'] = {'--batch-size': '16'}
        binding = dict(source=trees[tree], runtime=runtime, arm=name, bundle_sha256=lab_build.sha256_file(bundle),
                       package_id='package-' + name)
        deliveries.append(dict(original, id=name, bundle=bundle, custody_id=f'custody-{index}', **binding))
        handoff['deliveries'].append(dict(admitted, combo_id=name, **binding))
    handoff.update(fast_screen=screened, dimension_shape=dict(C=len(deliveries), D=1, R=1))

    def build(module, args, **kwargs):
        tree = args[1].read_text()
        builds.append(tree)
        if tree == 'broken':
            raise RuntimeError('isolated traceback\nlab_build.BuildError: compile failed (2): '
                               '/private/slots/abcdef/src/kernel.cu(27): error: incomplete type')
        app = args[2] / 'app'
        app.mkdir()
        binary = app / 'llama-server'
        binary.write_text(tree)
        binary.chmod(0o755)
        diff = b'+GGML_LOG_INFO("active");' if tree == 'logging' else b'+kernel();'
        return dict(trees[tree], app=str(app), executable_sha256=lab_build.sha256_file(binary),
                    status='succeeded', image_built=False, runtime={}, runtime_libraries={},
                    substantive_patch_ok=bluezone_runtime.substantive_patch(diff),
                    recipe='source-only', flags=['-DGGML_CUDA=ON'], toolchain={'compiler': 'fixture'})

    def measure(binary, paths, gpu, device, tier, limit, *args):
        name = 'stock' if binary == inputs['stock'] else binary.read_text()
        paths['server_log'].write_text('started' if name in ('stock', 'inactive') else marker)
        speed = {'stock': 100, 'healthy': 110}.get(name, 200)
        return stage_samples(tier, speed, token=int(name == 'wrong' and tier == drift)), 100

    monkeypatch.setattr(gui, 'lab_python', build)
    monkeypatch.setattr(lab, '_measure_on_gpu', measure)
    bound, board, _, receipt = dispatch.dispatch_wave(*deepcopy(args))
    rows = {row['id']: row for row in board['results']}
    assert sorted(builds) == sorted(trees)
    assert receipt['outcome'] == 'partial'
    for name in ('broken', 'broken-alt'):
        assert rows[name]['status'] == 'build_failed' and not rows[name].get('gpu_results')
        assert rows[name]['error'] == 'compile failed (2): kernel.cu(27): error: incomplete type'
    for name in ('inactive', 'logging'):
        assert rows[name]['status'] == 'inactive' and 'tier2' not in rows[name]['gpu_results']
    assert rows['logging']['substantive_patch_ok'] is False
    if screened:
        assert not rows['logging']['gpu_results']
        assert not (directory / 'lab/logging-screen.json').exists()
    assert rows['wrong']['status'] == 'parity_failed' and rows['wrong']['parity'] is False
    assert ('tier2' in rows['wrong']['gpu_results']) == (drift == 2)
    for device in rows['wrong']['gpu_results'][f'tier{drift}']:
        assert len(device['workload_stats']) == 2 * drift
        assert all(item['repeats_ok'] == 0 for item in device['workload_stats'].values())
    assert gui._ranked(bound, board) == [rows['healthy']]
    assert rows['healthy']['speedup_vs_same_quant'] == 1.1
    assert dispatch.dispatch_wave(*deepcopy(args))[1] == board
    assert sorted(builds) == sorted(trees)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def description(path):
    return dict(sha256=sha(path.read_bytes()), size=path.stat().st_size)


@pytest.fixture
def deliveries(tmp_path, monkeypatch, request):
    from jiuwenswarm.factory.lab_screening_wave import LabScreenings, performance_packages

    archive, builder, recipe, archive_path = _bluezone_delivery(tmp_path, "13.2")
    builder_path = tmp_path / "builder.json"
    builder_path.write_text(json.dumps(builder))
    model = b"GGUF"
    model_path = tmp_path / "tiny.gguf"
    model_path.write_bytes(model)
    manifest_path = tmp_path / "pack.json"
    manifest_path.write_text(json.dumps(dict(
        format="factory.pack-manifest/1",
        files=[dict(name=model_path.name, bytes=len(model), sha256=sha(model))],
    )))
    pack_sha = sha(manifest_path.read_bytes())
    parsed_pack = lab_packaging.verify_pack_manifest_blob(manifest_path, expected_sha256=pack_sha)
    release_pack_sha = digest_of(parsed_pack["members"])
    case = getattr(request, "param", "valid")
    prefix = "Existing prefix"
    extended = "Unrelated second prompt" if case == "bad_prefix" else prefix + " with extra text"
    choice = {"C_kernel": "tuned"}
    slot = SlotSpec("C_kernel", ("kernel.cpp",), (SlotOption("stock"), SlotOption("tuned", patch=b"fixture A")))
    handoff = export_screening_handoff(
        tmp_path / "handoff.json", campaign_id="review", model_id="tiny", model_sha256=pack_sha,
        base_commit="a" * 40, slots=(slot,), tier1_combos=[VariantCombo(((slot, slot.options[1]),))],
        target_profile="bluezone-sm89", compiled_receipts={
            "tuned": {"engine_id": archive["archive_sha256"], "candidate_id": "tuned"},
        },
    )
    if case in {"different_build", "different_builder_receipt", "different_candidate"}:
        pin, value = {"different_build": ("engine_id", "f" * 64),
                      "different_builder_receipt": ("builder_receipt_sha256", "f" * 64),
                      "different_candidate": ("candidate_id", "unrelated")}[case]
        handoff["screening_plan"]["tier1_main_effects"][0]["compiled_receipt"][pin] = value
        unsigned = {k: v for k, v in handoff.items() if k != "manifest_sha256"}
        handoff["manifest_sha256"] = sha(json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode())
    launch = ["-m", "{pack}/tiny.gguf", "-np", "1", "--ctx-size", "9216"]
    stock = dict(id="stock", executable_sha256="d" * 64, args=launch, env={"LLAMA_TEST_GATE": "0"})
    document = dict(
        schema="factory.contract/2", contract_id="review-stage1", version=1, title="Check activity",
        purpose="Check that a tiny assembled candidate passes the gate", scope=dict(covers=["Gate"], excludes=[]),
        target=dict(profile="bluezone-sm89"), subject=dict(engine=dict(name="llama-server", revision="fixture")),
        execution=dict(by="lab_agent"),
        arms=[dict(id="stock", role="baseline", summary="Stock"),
              dict(id="candidate", role="candidate", summary="Candidate")],
        workload=dict(tool="llama-server", argv=launch, requests=[
            dict(id=f"probe-{i}", params=dict(prompt=prompt, n_predict=16, seed=42,
                                               temperature=1 if case == "bad_greedy" else 0))
            for i, prompt in enumerate([prefix, extended])
        ]),
        extensions={PAIRED_VERIFICATION_EXTENSION: dict(
            env_gate="LLAMA_TEST_GATE", marker="test marker", pack_sha256=release_pack_sha,
            baseline_image_id="sha256:" + stock["executable_sha256"],
            handoff_manifest=handoff, handoff_choices=choice,
        )},
        correctness=dict(equivalence="bit_exact_tokens", reference=dict(arm="stock"), checks=[]),
        measurement=dict(primary="client_ttft_ms", protocol=dict(repeats=1, order="sequential"),
                         metrics={"client_ttft_ms": dict(unit="ms", better="lower", how="Client stream")}),
    )
    contract_v2.validate(document)
    benchmark = dict(ref="llama-server", sha256=sha(Path(adapter.__file__).read_bytes()))
    stage1 = lab_packaging.seal_lab_package_v2(dict(
        schema=lab_packaging.PACKAGE_V2_SCHEMA, origin=dict(run_id="run", task_id="task", node_id="node",
                                                           candidate_id="tuned"),
        contract=dict(id=document["contract_id"], document=document),
        compiled_engine=dict(archive=description(archive_path), builder_receipt=description(builder_path)),
        lab_task=dict(lab_task_id="screen-review", purpose="verify", lab_profile="bluezone-sm89",
                      assembly_recipe={"ref": recipe["ref"], "sha256": recipe["sha256"]},
                      model=dict(pack_manifest_size=manifest_path.stat().st_size, pack_manifest_sha256=pack_sha),
                      arm=dict(id="candidate", role="candidate", args=launch, env={"LLAMA_TEST_GATE": "1"}),
                      tests=[dict(id="stage1", profiled=False, repeats=1, benchmark=benchmark,
                                  workload=dict(ref="probe", sha256="e" * 64))]),
    ))
    panels = dict(
        stage2a=[dict(prompt=f"short prompt {i}", tokens=10 + i) for i in range(3)],
        stage2b=[dict(prompt=f"held-out prompt {i}", tokens=count)
                 for i, count in enumerate((512, 2048, 8192))],
    )
    packages = {"stage1": stage1, **performance_packages(stage1, stock, panels, benchmark["sha256"])}

    def export(context, directory, platform_name, *, reproducible):
        executable = context / "rootfs" / "opt" / "llamacpp" / "llama-server"
        oci_layout(directory, executable=executable.read_bytes(), arch="amd64", base_layer=True)

    monkeypatch.setattr(lab_packaging, "build_oci_layout", export)
    manager = object.__new__(lab_loop_manager.NSparkLabManager)
    manager.deliveries = lab_packaging.SourceDeliveryPipeline(tmp_path / "deliveries.json")
    manager.screenings = LabScreenings(manager, tmp_path / "campaigns")
    ids, assembled = {}, {}
    for stage, package in packages.items():
        request_id = manager.deliveries.accept_v2_compiled_package(package)["request_id"]
        ids[stage] = request_id
        assembled[stage] = manager.deliveries.assemble_v2_package(
            request_id, archive_path=archive_path, builder_receipt_path=builder_path,
            pack_manifest_path=manifest_path,
            on_release_built=lambda **kw: dict(agent_request_id=kw["exec_package"]["package_id"]),
        )
        manager.deliveries.set_target_binding(request_id, "bluezone-slot")
        manager.deliveries.record_cached_model_readiness(request_id, pack_manifest_sha256=pack_sha, shard_count=1)
    plan = dict(handoff_manifest=handoff, deliveries=[dict(choices=choice, requests=ids)])
    return manager, plan, assembled


def test_generated_native_packages_assemble_and_register(deliveries):
    manager, plan, assembled = deliveries
    assert len(assembled) == 3
    activation_parity_prefix._fixture(assembled["stage1"]["exec_package"], native=True)
    state = manager.screenings.register(plan)
    assert state["state"] == "registered"
    assert state['handoff_sha256'] == plan['handoff_manifest']['manifest_sha256']
    candidate, = state['candidates'].values()
    receipt = manager.deliveries.get(plan['deliveries'][0]['requests']['stage1'])['assembly_receipt']
    assert candidate['build'] == dict(engine_id=receipt['engine_id'], executable_sha256=receipt['executable']['sha256'],
                                      builder_receipt_sha256=receipt['builder_receipt_sha256'])


@pytest.mark.parametrize("deliveries", ["different_build", "different_builder_receipt", "different_candidate"], indirect=True)
def test_reject_an_archive_other_than_the_handoff_build(deliveries):
    manager, plan, _ = deliveries
    with pytest.raises(ValueError, match="engine|build|receipt"):
        manager.screenings.register(plan)
    assert all(manager.screenings.owner(rid) is None for rid in plan['deliveries'][0]['requests'].values())


@pytest.mark.parametrize(('deliveries', 'message'), [('bad_prefix', 'strict text prefix'),
                                                    ('bad_greedy', 'bounded greedy requests')], indirect=['deliveries'])
def test_reject_an_invalid_stage1_fixture_before_dispatch(deliveries, message):
    manager, plan, assembled = deliveries
    with pytest.raises(activation_parity_prefix.VerificationError, match=message):
        activation_parity_prefix._fixture(assembled["stage1"]["exec_package"], native=True)
    with pytest.raises(ValueError, match=message):
        manager.screenings.register(plan)
    assert all(manager.screenings.owner(rid) is None for rid in plan['deliveries'][0]['requests'].values())


def test_removed_target_does_not_stop_screening_reconciler(tmp_path, monkeypatch):
    from test_bluezone_e2e_handoff_239 import campaign
    from jiuwenswarm.factory.lab_screening_wave import LabScreenings

    fixture_manager, plan = campaign(tmp_path / 'retired', count=1)
    other_manager, other_plan = campaign(tmp_path / 'healthy', count=1, delivery_offset=1)
    manager = object.__new__(lab_loop_manager.NSparkLabManager)
    dispatched = []

    class Deliveries(dict):
        def record_runtime_dispatch(self, rid, *, target_id, mailbox_request_id):
            dispatched.append((target_id, rid, mailbox_request_id))
            self[rid]['stages']['runtime_evaluation']['status'] = 'queued'

    class Mailbox:
        def thread(self, rid):
            return dict(state='queued', messages=[dict(sender='factory', type='request')])

    manager.deliveries = Deliveries(fixture_manager.deliveries | other_manager.deliveries)
    manager.targets_cfg = {'gpu-slot-0': {}, 'gpu-slot-1': {}}
    manager._lock = Lock()
    manager.req_custody = {}
    manager._stop = Event()
    monkeypatch.setattr(manager, '_mailbox', lambda target, _: Mailbox() if target in manager.targets_cfg
                        else pytest.fail(f'unconfigured target accessed: {target}'))
    manager.screenings = LabScreenings(manager, tmp_path / "campaigns")
    state = manager.screenings.register(plan)
    manager.screenings.register(other_plan)
    removed, healthy = [item['deliveries'][0]['requests']['stage1'] for item in (plan, other_plan)]
    del manager.targets_cfg['gpu-slot-0']
    manager.screenings = LabScreenings(manager, tmp_path / "campaigns")
    manager._stop.wait = lambda _: manager._stop.set()
    manager._work_screenings()
    assert manager._stop.is_set()
    assert dispatched == [('gpu-slot-1', healthy, healthy)]

    def entry():
        candidates = manager.screenings.get(state['screening_id'])['candidates']
        return next(row['stages']['stage1'] for row in candidates.values() if row['target_id'] == 'gpu-slot-0')

    assert entry() == dict(request_id=removed, status='waiting', retry_error="Delivery target 'gpu-slot-0' is not configured")
    manager.targets_cfg['gpu-slot-0'] = {}
    manager.screenings.tick()
    assert dispatched == [('gpu-slot-1', healthy, healthy), ('gpu-slot-0', removed, removed)]
    assert entry() == dict(request_id=removed, status='queued')
    del manager.targets_cfg['gpu-slot-0']
    manager.screenings.tick()
    assert entry()['status'] == 'queued' and 'gpu-slot-0' in entry()['retry_error']
    manager.targets_cfg['gpu-slot-0'] = {}
    manager.screenings.tick()
    assert len(dispatched) == 2
    assert entry() == dict(request_id=removed, status='queued')


def test_matching_receipt_does_not_prune_rebuilt_option(tmp_path):
    from test_bluezone_e2e_handoff_239 import campaign, report
    from jiuwenswarm.factory.lab_screening_wave import LabScreenings

    manager, plan = campaign(tmp_path, count=1)
    screening = LabScreenings(manager, tmp_path / "campaigns")
    state = screening.register(plan)
    screening.tick()
    stage1_id = plan["deliveries"][0]["requests"]["stage1"]
    manager.reports[stage1_id] = report("stage1", gate_pass=False)
    screening.tick()
    receipt = screening.get(state["screening_id"])
    rejection, = receipt['screened_out']
    assert (rejection['slot'], rejection['option'], rejection['reason']) == ('C_kernel', 'choice0', 'stage1_gate_failed')
    context = {key: rejection[key] for key in ('base_commit', 'pack_manifest_sha256', 'target_profile')}
    stock, measured = SlotOption('stock'), SlotOption('choice0')
    original = SlotSpec('C_kernel', ('kernel.cpp',), (stock, measured))

    def choices(slot, scope, excluded=receipt['screened_out']):
        return [combo.choices['C_kernel'] for combo in scheduler_direct.plan_matrix_batch(
            (slot,), screened_out=excluded, screening_context=scope,
        )]

    assert choices(original, context) == ['stock']
    patched = replace(original, options=(stock, replace(measured, patch=b'new patch')))
    assert 'choice0' in choices(patched, context)
    for rebuilt in (replace(measured, launch_flags={'-ngl': '99'}), replace(measured, env_flags={'LLAMA_NEW': '1'})):
        assert 'choice0' in choices(replace(original, options=(stock, rebuilt)), context)
    assert context['target_profile'] == 'bluezone-sm89'
    for field, new_value in [('pack_manifest_sha256', '2' * 64), ('base_commit', 'new-base'),
                             ('target_profile', 'spark-gb10')]:
        assert 'choice0' in choices(original, {**context, field: new_value})
    with pytest.raises(ValueError, match='Unsupported target profile'):
        choices(original, {**context, 'target_profile': 'other-target'})
    assert 'choice0' in choices(original, None)
    assert 'choice0' in choices(original, context, [{k: rejection[k] for k in ('slot', 'option', 'reason')}])


def test_worker_routes_an_old_compiled_pin_to_exact_retained_adapter(tmp_path):
    retained = tmp_path / 'adapters'
    retained.mkdir()
    code = b'import sys; print("historical benchmark", *sys.argv[1:])\n'
    digest = sha(code)
    path = retained / f'{digest}.py'
    path.write_bytes(code)
    pin = dict(profiled=False, benchmark=dict(ref='llama-server', sha256=digest))
    package = {'contract': {'document': {}}, 'lab_task': {'extensions': {'factory.lab-package-v2': {'tests': [pin]}}}}
    package_path = tmp_path / 'package.json'
    package_path.write_text(json.dumps(package))
    assert spark_benchmark_router.adapter_for_package(package, retained) == path

    command = [sys.executable, str(Path(spark_benchmark_router.__file__)), '--preflight', str(package_path)]
    result = subprocess.run(command, env={**os.environ, 'FACTORY_LAB_BENCHMARK_ADAPTERS': str(retained)},
                            text=True, capture_output=True, check=True)
    assert result.stdout.strip() == f'historical benchmark --preflight {package_path}'
    command[-2:] = [str(package_path), str(tmp_path / 'out')]
    result = subprocess.run(command, env={**os.environ, 'FACTORY_LAB_BENCHMARK_ADAPTERS': str(retained)},
                            text=True, capture_output=True, check=True)
    assert result.stdout.strip() == f'historical benchmark {package_path} {tmp_path / "out"}'

    path.write_bytes(code + b'# changed')
    with pytest.raises(ValueError, match='does not match SHA-256'):
        spark_benchmark_router.adapter_for_package(package, retained)
    path.unlink()
    assert spark_benchmark_router.adapter_for_package(package, retained) == spark_benchmark_router.CURRENT


@pytest.mark.parametrize('damage', [None, 'missing_sample', 'wrong_parity', 'wrong_gpu'])
def test_observed_stage2a_parity_failure_is_excluded(deliveries, tmp_path, monkeypatch, damage):
    from jiuwenswarm.factory.lab_manager import report_problems, verdict_of
    from test_bluezone_e2e_handoff_239 import report

    manager, plan, assembled = deliveries
    package = assembled["stage2a"]["exec_package"]
    wrapper = package["release"]
    path = tmp_path / "stage2a.json"
    path.write_text(json.dumps(package))
    release_path = tmp_path / "release.json"
    release_path.write_text(json.dumps(wrapper))
    monkeypatch.setenv("FACTORY_LAB_RELEASE", str(release_path))
    monkeypatch.setattr(adapter, "_checked_binary", lambda *args: (None, None))
    monkeypatch.setattr(adapter, "_native_candidate", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(adapter, "gpu_telemetry", lambda: {})
    device = "GPU-fixture"
    boundary = "nvidia_smi_sampled_process_vram"

    def launch(*args, arm_name, pinned_requests, **kwargs):
        token = 1 if arm_name == "stock" else 2
        return dict(
            peak_memory=[4096], peak_memory_boundary=boundary,
            requests={pin["id"]: dict(
                completions=[dict(repeat=i, token_ids=[token] * 128, tokens_predicted=128,
                                  tokens_evaluated=pin["expect"]["rendered_prompt_tokens"],
                                  decode_tokens_per_second=40, client_ttft_ms=20) for i in range(1, 4)],
                decode_tokens_per_second=[40] * 3, client_ttft_ms=[20] * 3,
            ) for pin in pinned_requests},
        ), dict(native_gpu=dict(device_uuid=device, offloaded_layers=1),
                peak_memory_bytes=4096, peak_memory_boundary=boundary, model_member="tiny.gguf")

    monkeypatch.setattr(adapter, "run_native_x86_engine", launch)
    output = tmp_path / "output"
    assert adapter._run_package(package, path, output, None, "bluezone-sm89", gpu={"device_uuid": device}) == 0
    body = json.loads((output / "report.json").read_text())
    assert body["outcome"] == "failed"
    assert body["not_run"] == []
    body.update(schema="factory.lab-report/1", request_id="report", package_id=package["package_id"],
                lab_task_id=package["lab_task"]["lab_task_id"],
                contract={"id": package["contract"]["id"], "sha256": package["contract"]["sha256"]},
                lab={"name": "bluezone-test", "kind": "command"}, files=[])
    assert report_problems(body, package) == []
    evidence = json.loads((output / "files/summary.json").read_text())
    arm = evidence["live"]["compiled_tests"]["stage2a"]["arms"]["candidate"]
    assert all(row["bit_exact_parity"] == [0, 0, 0] for row in arm["requests"].values())

    if damage == 'missing_sample':
        next(iter(arm['requests'].values()))['completions'].pop()
    elif damage == 'wrong_parity':
        next(iter(arm['requests'].values()))['bit_exact_parity'] = [1, 1, 1]
    elif damage == 'wrong_gpu':
        evidence['execution']['compiled_tests']['stage2a']['arms']['stock']['native_gpu']['device_uuid'] = 'GPU-other'

    ids = plan["deliveries"][0]["requests"]
    results = {ids["stage1"]: report("stage1")}
    results[ids["stage2a"]] = dict(state="reported", valid=True, verdict=verdict_of(body), body=body,
                                  evidence=evidence, report_sha256=digest_of(body))
    executed = []
    monkeypatch.setattr(manager, "dispatch_v2_delivery", lambda rid, **kw: executed.append(rid))
    monkeypatch.setattr(manager, "screening_report", lambda rid, _stage: results[rid])
    state = manager.screenings.register(plan)
    for _ in range(3):
        manager.screenings.tick()
    final = manager.screenings.get(state["screening_id"])
    stage = next(iter(final["candidates"].values()))["stages"]["stage2a"]
    print(f"stage2a={stage}, screened_out={final['screened_out']}")
    assert executed == [ids["stage1"], ids["stage2a"]]
    if damage is None:
        assert stage['status'] == 'rejected' and stage['reason'] == 'stage2a_token_parity_failed'
        rejection, = final['screened_out']
        assert (rejection['slot'], rejection['option']) == ('C_kernel', 'tuned')
    else:
        assert stage['status'] == 'failed'
        assert final['screened_out'] == []
