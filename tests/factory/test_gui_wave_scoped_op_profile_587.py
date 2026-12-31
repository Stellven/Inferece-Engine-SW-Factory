"""Regression & seeded negative-control tests for Issue #587.

Verifies that ``gui_wave_executor`` scopes Bluezone CUDA op profiles by
``(model_id, quant)`` / architecture, never cross-feeds Granite's Mamba2/SSM
``op_profile_sm89.json`` to non-Granite models (e.g., LFM2.5-24B-A2B,
Qwen2.5-1.5B-Instruct), and omits the profile with a neutral diagnostic when no
matching profile exists.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from jiuwenswarm.factory import gui_wave_executor, model_catalog


def _write_synthetic_gguf(
    path: Path,
    *,
    arch: str = "lfm2moe",
    name: str = "LFM2.5-24B-A2B",
    file_type: int = 15,
    ggml_type: int = 12,
) -> Path:
    def _str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, _str(arch)),
        ("general.name", 8, _str(name)),
        ("general.file_type", 4, struct.pack("<I", file_type)),
    ]
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 1, len(kvs))
    for k, vtype, vbytes in kvs:
        buf += _str(k) + struct.pack("<I", vtype) + vbytes
    buf += _str("token_embd.weight") + struct.pack("<IQQIQ", 2, 16, 16, ggml_type, 0)
    path.write_bytes(bytes(buf))
    return path


def _stage_common_lab_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "wave-root"
    root.mkdir()
    stock_bin = tmp_path / "llama-server"
    stock_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    cuda_root = tmp_path / "cuda"
    (cuda_root / "bin").mkdir(parents=True)
    (cuda_root / "bin" / "nvcc").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("FACTORY_BLUEZONE_STOCK_BINARY", str(stock_bin))
    monkeypatch.setenv("FACTORY_BLUEZONE_CUDA_ROOT", str(cuda_root))
    monkeypatch.delenv("FACTORY_BLUEZONE_OP_PROFILE", raising=False)
    monkeypatch.delenv("FACTORY_BLUEZONE_MODEL", raising=False)
    return root


@pytest.mark.parametrize(
    ("filename", "arch", "name", "model_id"),
    [
        ("LFM2.5-24B-A2B-QAD-Q2_K_L.gguf", "lfm2moe", "LFM2.5-24B-A2B", "model/lfm2.5-24b-a2b"),
        ("Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", "qwen2", "Qwen2.5-1.5B-Instruct", "model/qwen2.5-1.5b-instruct"),
    ],
)
def test_non_granite_models_never_receive_granite_op_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    arch: str,
    name: str,
    model_id: str,
):
    root = _stage_common_lab_env(tmp_path, monkeypatch)
    model_path = _write_synthetic_gguf(tmp_path / filename, arch=arch, name=name)

    # Seed Granite Mamba2/SSM op_profile_sm89.json in both default path and env var
    granite_profile = root / "op_profile_sm89.json"
    granite_profile.write_text(
        json.dumps(
            {
                "command": "llama-server -m /models/granite-4.0-h-tiny-Q2_K.gguf",
                "top_ops": [
                    {"op": "SSM_SCAN", "shape": [2048, 1, 1, 1], "gpu_us_per_token": 42.0},
                    {"op": "MUL_MAT_ID", "shape": [1536, 1, 1, 1], "gpu_us_per_token": 31.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("FACTORY_BLUEZONE_OP_PROFILE", str(granite_profile))

    reg_path = model_catalog.default_registry_path([root])
    entry = model_catalog.register_model_entry(
        {"local_path": str(model_path), "model_id": model_id, "pack_id": "test-pack"},
        registry_path=reg_path,
    )
    inputs = gui_wave_executor._inputs(
        root,
        spec={"target_profile": "bluezone-sm89", "model_id": entry["model_id"], "pack_id": entry["pack_id"]},
    )
    assert inputs["profile"] is None, f"{model_id} must NOT inherit Granite op_profile_sm89.json"
    diag = inputs.get("profile_diagnostic") or ""
    assert diag and ("omitted" in diag.lower() or "no model-matched" in diag.lower())
    assert "granite" not in diag.lower() or "mismatch" in diag.lower() or "skipped" in diag.lower()


def test_unlabelled_legacy_op_profile_not_fed_to_non_granite_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = _stage_common_lab_env(tmp_path, monkeypatch)
    qwen_model = _write_synthetic_gguf(
        tmp_path / "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        arch="qwen2",
        name="Qwen2.5-1.5B-Instruct",
    )
    # Legacy op_profile_sm89.json without explicit model_id metadata
    legacy = root / "op_profile_sm89.json"
    legacy.write_text(
        json.dumps({"top_ops": [{"op": "MUL_MAT", "shape": [1536, 1, 1, 1], "gpu_us_per_token": 12.0}]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("FACTORY_BLUEZONE_MODEL", str(qwen_model))

    inputs = gui_wave_executor._inputs(root, spec={"target_profile": "bluezone-sm89"})
    assert inputs["profile"] is None
    assert inputs.get("profile_diagnostic")


def test_scoped_model_and_quant_op_profile_selected_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = _stage_common_lab_env(tmp_path, monkeypatch)
    lfm_model = _write_synthetic_gguf(
        tmp_path / "LFM2.5-24B-A2B-Q4_K_M.gguf",
        arch="lfm2moe",
        name="LFM2.5-24B-A2B",
    )
    # Stage generic legacy Granite file, model-only LFM file, AND model+quant LFM file
    (root / "op_profile_sm89.json").write_text(
        json.dumps({"model_id": "model/granite-4.0-h-tiny", "top_ops": []}),
        encoding="utf-8",
    )
    model_only = root / "op_profile_sm89.lfm2.5-24b-a2b.json"
    model_only.write_text(
        json.dumps({"model_id": "model/lfm2.5-24b-a2b", "top_ops": []}),
        encoding="utf-8",
    )
    model_quant = root / "op_profile_sm89.lfm2.5-24b-a2b.q4_k_m.json"
    model_quant.write_text(
        json.dumps({"model_id": "model/lfm2.5-24b-a2b", "quant": "Q4_K_M", "top_ops": []}),
        encoding="utf-8",
    )
    monkeypatch.setenv("FACTORY_BLUEZONE_MODEL", str(lfm_model))

    inputs = gui_wave_executor._inputs(root, spec={"target_profile": "bluezone-sm89"})
    assert inputs["profile"] == model_quant.resolve()
    assert not inputs.get("profile_diagnostic")

    # Removing quant-specific file falls back to model-scoped file (not Granite legacy file)
    model_quant.unlink()
    inputs_model_only = gui_wave_executor._inputs(root, spec={"target_profile": "bluezone-sm89"})
    assert inputs_model_only["profile"] == model_only.resolve()


def test_missing_op_profile_is_optional_for_non_release_waves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = _stage_common_lab_env(tmp_path, monkeypatch)
    lfm_model = _write_synthetic_gguf(
        tmp_path / "LFM2.5-24B-A2B-Q4_K_M.gguf",
        arch="lfm2moe",
        name="LFM2.5-24B-A2B",
    )
    monkeypatch.setenv("FACTORY_BLUEZONE_MODEL", str(lfm_model))

    # Zero op_profile files anywhere on disk -> must NOT raise ValueError
    inputs = gui_wave_executor._inputs(root, spec={"target_profile": "bluezone-sm89"})
    assert inputs["model"] == lfm_model.resolve()
    assert inputs["profile"] is None
    assert inputs.get("profile_diagnostic")


def test_granite_model_still_uses_matching_granite_op_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = _stage_common_lab_env(tmp_path, monkeypatch)
    granite_model = _write_synthetic_gguf(
        tmp_path / "granite-4.0-h-tiny-Q2_K.gguf",
        arch="granitehybrid",
        name="Granite 4.0 H Tiny",
        file_type=10,
        ggml_type=10,
    )
    profile_path = root / "op_profile_sm89.json"
    profile_path.write_text(
        json.dumps({"top_ops": [{"op": "MUL_MAT", "shape": [1536, 1, 1, 1], "gpu_us_per_token": 12.0}]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("FACTORY_BLUEZONE_OP_PROFILE", str(profile_path))
    monkeypatch.setenv("FACTORY_BLUEZONE_MODEL", str(granite_model))

    inputs = gui_wave_executor._inputs(root, spec={"target_profile": "bluezone-sm89"})
    assert inputs["profile"] == profile_path.resolve()


def test_build_objective_omits_cuda_op_profile_instructions_when_profile_absent():
    diag = "No model-matched CUDA op profile staged for model/lfm2.5-24b-a2b (Q4_K_M); inspect model architecture directly."
    obj = gui_wave_executor._build_objective(
        {"prompt": "Optimize LFM2.5-24B-A2B decode throughput."},
        model_display="lfm2.5-24b-a2b",
        quant="Q4_K_M",
        timing_context=diag,
        managed=True,
        measured=False,
        has_cuda_profile=False,
    )
    assert diag in obj
    assert "gui-cuda-op-profile" not in obj
    assert "cuda-op-profile" not in obj
    assert "wave-kernel-profile" not in obj


def test_command_executable_name_never_cross_feeds_qwen_profile_to_llama(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = _stage_common_lab_env(tmp_path, monkeypatch)
    llama_model = _write_synthetic_gguf(
        tmp_path / "Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        arch="llama",
        name="Llama-3.1-8B-Instruct",
    )
    qwen_profile = root / "op_profile_sm89.json"
    qwen_profile.write_text(
        json.dumps(
            {
                "command": "llama-server -m /models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf --port 8080",
                "top_ops": [{"op": "MUL_MAT", "shape": [1536, 1, 1, 1], "gpu_us_per_token": 10.0}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("FACTORY_BLUEZONE_MODEL", str(llama_model))

    inputs = gui_wave_executor._inputs(root, spec={"target_profile": "bluezone-sm89"})
    assert inputs["profile"] is None, "llama-server executable name must not match Qwen2.5 profile to Llama"
    assert inputs.get("profile_diagnostic")


def test_distinct_parameter_sizes_in_same_family_do_not_cross_feed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = _stage_common_lab_env(tmp_path, monkeypatch)
    qwen_1_5b = _write_synthetic_gguf(
        tmp_path / "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        arch="qwen2",
        name="Qwen2.5-1.5B-Instruct",
    )
    qwen_7b_profile = root / "op_profile_sm89.json"
    qwen_7b_profile.write_text(
        json.dumps(
            {
                "model_id": "model/qwen2.5-7b-instruct",
                "architecture": "qwen2",
                "command": "llama-server -m /models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
                "top_ops": [{"op": "MUL_MAT", "shape": [3584, 1, 1, 1], "gpu_us_per_token": 18.0}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("FACTORY_BLUEZONE_MODEL", str(qwen_1_5b))

    inputs = gui_wave_executor._inputs(root, spec={"target_profile": "bluezone-sm89"})
    assert inputs["profile"] is None, "Qwen2.5-7B profile must NOT cross-feed into Qwen2.5-1.5B"
    assert inputs.get("profile_diagnostic")


def test_auto_weight_quant_falls_back_to_meta_quant_and_explicit_env_override_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = _stage_common_lab_env(tmp_path, monkeypatch)
    lfm_model = _write_synthetic_gguf(
        tmp_path / "LFM2.5-24B-A2B-Q4_K_M.gguf",
        arch="lfm2moe",
        name="LFM2.5-24B-A2B",
    )
    model_only = root / "op_profile_sm89.lfm2.5-24b-a2b.json"
    model_only.write_text(json.dumps({"model_id": "model/lfm2.5-24b-a2b", "top_ops": []}), encoding="utf-8")
    model_quant = root / "op_profile_sm89.lfm2.5-24b-a2b.q4_k_m.json"
    model_quant.write_text(
        json.dumps({"model_id": "model/lfm2.5-24b-a2b", "quant": "Q4_K_M", "top_ops": []}),
        encoding="utf-8",
    )
    monkeypatch.setenv("FACTORY_BLUEZONE_MODEL", str(lfm_model))

    # weight_quant='auto' must not short-circuit meta['quant'] ('Q4_K_M')
    inputs_auto = gui_wave_executor._inputs(
        root,
        spec={"target_profile": "bluezone-sm89", "weight_quant": "auto"},
    )
    assert inputs_auto["profile"] == model_quant.resolve()

    # Explicit non-legacy env override matching the requested model takes precedence over root defaults
    explicit_override = tmp_path / "custom_lfm_profile.json"
    explicit_override.write_text(
        json.dumps({"model_id": "model/lfm2.5-24b-a2b", "quant": "Q4_K_M", "top_ops": []}),
        encoding="utf-8",
    )
    monkeypatch.setenv("FACTORY_BLUEZONE_OP_PROFILE", str(explicit_override))
    inputs_env = gui_wave_executor._inputs(root, spec={"target_profile": "bluezone-sm89"})
    assert inputs_env["profile"] == explicit_override.resolve()


def test_execute_wave_handoff_serialization_succeeds_when_op_profile_is_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Integration regression test: execute_wave() must assemble handoff with profile_sha256=None without TypeError."""
    import asyncio
    from contextlib import nullcontext
    from jiuwenswarm.factory import (
        agent_runtime,
        ai_planner,
        bluezone_wave_dispatch,
        controller as controller_mod,
        intent_compiler,
        profile_gaps,
        requirements,
        reviewer_preflight,
        scheduler_handoff,
        tla_check,
    )

    root = _stage_common_lab_env(tmp_path, monkeypatch)
    wave_dir = root / "gui-wave-crun-deadbeef0001-iter1"
    wave_dir.mkdir()
    lfm_model = _write_synthetic_gguf(
        tmp_path / "LFM2.5-24B-A2B-Q4_K_M.gguf",
        arch="lfm2moe",
        name="LFM2.5-24B-A2B",
    )
    # Seed Granite op_profile_sm89.json so real _inputs() omits it (profile=None)
    (root / "op_profile_sm89.json").write_text(
        json.dumps(
            {
                "command": "llama-server -m /models/granite-4.0-h-tiny-Q2_K.gguf",
                "top_ops": [{"op": "SSM_SCAN", "shape": [2048, 1, 1, 1], "gpu_us_per_token": 42.0}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("FACTORY_BLUEZONE_MODEL", str(lfm_model))
    monkeypatch.delenv("FACTORY_GPU_LOCK_DIR", raising=False)

    spec = {
        "campaign_id": "crun-deadbeef0001",
        "target_profile": "bluezone-sm89",
        "prompt": "Optimize LFM2.5-24B-A2B decode throughput.",
        "dimension_shape": "1x1x1",
        "deliveries_per_run": 1,
        "weight_quant": "Q4_K_M",
        "profiling": False,
    }
    captured: dict = {}

    async def fake_compile_intent(grounding, intent_dir, **kwargs):
        captured["intent_docs"] = kwargs.get("docs")
        intent_dir.mkdir(parents=True, exist_ok=True)
        (intent_dir / "contract.yaml").write_text(
            "schema: intent.contract/2\n"
            "engine:\n  repository: https://github.com/ggml-org/llama.cpp\n  revision: abc1234\n"
            "target:\n  profile: bluezone-sm89\n",
            encoding="utf-8",
        )
        return {"state": "succeeded"}

    async def fake_synthesize(contract, plan_dir, **kwargs):
        plan_dir.mkdir(parents=True, exist_ok=True)
        (plan_dir / "graph.json").write_text(json.dumps({"nodes": []}), encoding="utf-8")
        (plan_dir / "plan-record.json").write_text(json.dumps({"qualified_capsules": {}}), encoding="utf-8")
        return {"state": "succeeded", "round": 1}

    class FakeStore:
        def __init__(self):
            self.artifacts = {}
        def get_task(self, tid):
            return {"task_id": tid, "allowed_effects": [], "source": {"pre_integration_commit": "abc1234"}}
        def put_artifact(self, tid, aid, data, media, meta):
            self.artifacts[aid] = data
        def close(self):
            pass

    fake_store = FakeStore()

    class FakeController:
        def __init__(self, home, grants=None):
            self.store = fake_store
        async def run(self, tid):
            return {"outcome": "delivered"}

    def fake_dispatch_wave(directory, inputs, gpus, deliveries, handoff, **kwargs):
        captured["handoff"] = dict(handoff)
        combo_id = handoff["deliveries"][0]["combo_id"]
        gpu_sample = lambda gpu: {
            "gpu": gpu,
            "parity": True,
            "decode_tok_s": 250.0,
            "vram_peak_mib": 8000.0,
            "ttft_p95_ms": 20.0,
            "itl_p95_ms": 4.0,
        }
        board = {
            "results": [
                {
                    "id": combo_id,
                    "role": "candidate",
                    "status": "completed",
                    "parity": True,
                    "stage1_ok": True,
                    "decode_tok_s": 250.0,
                    "gpu_results": {
                        "tier1": [gpu_sample("GPU-0"), gpu_sample("GPU-1")],
                        "tier2": [gpu_sample("GPU-0"), gpu_sample("GPU-1")],
                    },
                }
            ]
        }
        dispatch = {"report_sha256": "0" * 64}
        return handoff, board, list(deliveries), dispatch

    monkeypatch.setattr(agent_runtime, "runtime_problems", lambda *a, **k: [])
    monkeypatch.setattr(tla_check, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(reviewer_preflight, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(gui_wave_executor, "_gpu_ids", lambda: {"GPU-0": "0", "GPU-1": "1"})
    monkeypatch.setattr(gui_wave_executor, "check_isolation", lambda *a, **k: None)
    monkeypatch.setattr(gui_wave_executor, "gpu_locks", lambda *a, **k: nullcontext())
    monkeypatch.setattr(gui_wave_executor, "_source_revision", lambda s, d: "abc1234")
    monkeypatch.setattr(gui_wave_executor, "_default_profiling_policy", lambda s, enrollment=None: False)
    monkeypatch.setattr(gui_wave_executor, "_infer_model_fully_resident", lambda i, v, resident=False: True)
    monkeypatch.setattr(gui_wave_executor, "_record_lane_offers", lambda *a, **k: None)
    monkeypatch.setattr(gui_wave_executor, "_lane_offer_history", lambda *a, **k: [])
    monkeypatch.setattr(gui_wave_executor, "_wave_receipt_history", lambda *a, **k: [])
    monkeypatch.setattr(gui_wave_executor, "_safe_update_cc_scorecard", lambda *a, **k: None)
    monkeypatch.setattr(gui_wave_executor, "_retain_winner_source", lambda *a, **k: "abc1234")
    monkeypatch.setattr(gui_wave_executor, "_ensure_wave_cdr_report", lambda *a, **k: None)
    monkeypatch.setattr(profile_gaps, "offer_releases", lambda *a, **k: None)
    monkeypatch.setattr(profile_gaps, "route_campaign_profiles", lambda *a, **k: None)
    monkeypatch.setattr(profile_gaps, "qualified_releases", lambda *a, **k: {})
    monkeypatch.setattr(controller_mod, "Controller", FakeController)
    monkeypatch.setattr(
        gui_wave_executor,
        "_delivery_sources",
        lambda store, tid, scorecard=True: [
            {
                "node_id": "deliver_1",
                "package_id": "pkg-1",
                "bundle_sha256": "a" * 64,
                "source": {"base_commit": "abc1234", "head_tree": "tree-1"},
                "runtime": {},
                "arm": {"id": "arm-1"},
            }
        ],
    )
    monkeypatch.setattr(intent_compiler, "compile_intent", fake_compile_intent)
    monkeypatch.setattr(ai_planner, "synthesize", fake_synthesize)
    monkeypatch.setattr(requirements, "load", lambda p: {"engine": {"revision": "abc1234"}, "target": {"profile": "bluezone-sm89"}})
    monkeypatch.setattr(requirements, "engine_info", lambda c: {"repository": "https://github.com/ggml-org/llama.cpp", "revision": "abc1234"})
    monkeypatch.setattr(requirements, "target_info", lambda c: {"profile": "bluezone-sm89"})
    monkeypatch.setattr(
        scheduler_handoff,
        "ingest_graph_for_scheduler",
        lambda *a, **k: {"task_id": "task-1", "run_id": "run-1"},
    )
    monkeypatch.setattr(bluezone_wave_dispatch, "dispatch_wave", fake_dispatch_wave)

    result = asyncio.run(gui_wave_executor.execute_wave(spec, wave_dir, on_stage=lambda *a: None))
    assert result["status"] == "completed"
    assert captured["intent_docs"] == []
    assert "handoff" in captured
    assert captured["handoff"]["profile_sha256"] is None
    assert not (wave_dir / "op-profile-sm89.md").exists()
    ctx = json.loads(fake_store.artifacts["gui:wave-context.json"].decode("utf-8"))
    assert ctx.get("op_profile_diagnostic")
