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
    assert diag and "omitted" in diag.lower() or "no model-matched" in diag.lower()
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
