"""Regression & seeded negative-control tests for Issue #583.

Verifies that generic ``bluezone-sm89.target.yaml`` is model- and quantization-agnostic
(zero Granite / Q2_K pins), resolves new models without ``model_mismatch`` when explicitly
selected as fallback target, preserves fail-closed hardware/unknown-model guards, and stays
compatible with ``release_gate.ontology.prepare_ontology``.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from jiuwenswarm.factory.release_gate import ontology as release_ontology

ROOT = Path(__file__).resolve().parents[2]
ONTO_ROOT = ROOT / "system-ontology"
TOOLS_DIR = ONTO_ROOT / "tools"
BLUEZONE_SPEC = ONTO_ROOT / "examples" / "specs" / "bluezone-sm89.target.yaml"
GRANITE_TARGET = "spec/granite-4.0-h-tiny-on-bluezone-sm89/target"
MUSE_TARGET = "spec/muse-spark-open-on-dgx-spark/target"


def _load_so_modules():
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import so_binding
    import so_check
    return so_binding, so_check


def test_bluezone_sm89_target_yaml_has_zero_granite_or_q2k_pins():
    raw = BLUEZONE_SPEC.read_text(encoding="utf-8")
    low = raw.lower()
    assert "granite" not in low, "bluezone-sm89.target.yaml must not hardcode Granite"
    assert "q2_k" not in low and "q2-k" not in low, "bluezone-sm89.target.yaml must not lock Q2_K"
    assert ".gguf" not in low

    doc = yaml.safe_load(raw)
    assert doc["id"] == "bluezone-sm89"
    assert doc["spec_level"] == "target"
    assert doc["given"]["hardware"] == "hw/bluezone-sm89"
    assert doc["given"]["environment"] == "env/bluezone-sm89-cuda132"
    assert doc["delivery"]["model_checkpoint"]["value"] == doc["given"]["model"]
    req_by_id = {r["id"]: r for r in doc["contract"]["requirements"]}
    assert req_by_id["c-mem"]["value"] == 16376
    assert "c-quant-lock" in req_by_id
    assert "c-quality" in req_by_id
    assert doc["given"]["model"] in req_by_id["c-quality"]["baseline"]


@pytest.mark.parametrize(
    "prompt",
    [
        "Optimize Qwen2.5-1.5B-Instruct Q4_K_M decode throughput on bluezone-sm89 with exact greedy parity.",
        "Optimize LiquidAI LFM2.5-24B-A2B QAD-Q2_K_L on Bluezone 2x RTX 4080 SUPER (sm_89).",
        "Optimize DeepSeek-R1-Distill-Qwen-7B Q4_K_M on bluezone-sm89.",
    ],
)
def test_new_model_fallback_to_bluezone_sm89_does_not_trigger_model_mismatch(prompt):
    so_binding, so_check = _load_so_modules()
    ws = so_check.Workspace(ONTO_ROOT)
    catalog = so_binding.build_binding_catalog(ws)

    res = so_binding.resolve_target_binding(
        prompt,
        {"target": "bluezone-sm89"},
        {},
        catalog,
    )
    assert res.status == "resolved", f"Expected generic bluezone-sm89 fallback to resolve, got: {res}"
    assert res.target is not None and res.target["id"] == "bluezone-sm89"
    assert res.to_clarification() is None


def test_generic_bluezone_target_preserves_fail_closed_guards():
    so_binding, so_check = _load_so_modules()
    ws = so_check.Workspace(ONTO_ROOT)
    catalog = so_binding.build_binding_catalog(ws)

    # 1. Hardware mismatch against explicit bluezone-sm89 still fails closed.
    hw_res = so_binding.resolve_target_binding(
        "Optimize Qwen2.5-1.5B-Instruct Q4_K_M on DGX Spark GB10.",
        {"target": "bluezone-sm89"},
        {},
        catalog,
    )
    assert hw_res.status == "mismatch" and hw_res.mismatch is not None
    assert hw_res.mismatch["kind"] == "hardware_mismatch"

    # 2. Unknown model without explicit target must NEVER auto-bind to bluezone-sm89.
    unk_res = so_binding.resolve_target_binding(
        "Optimize FakeModel-9.0-Tiny inference throughput",
        {},
        {},
        catalog,
        default_target_id=MUSE_TARGET,
    )
    assert unk_res.status == "unknown"

    # 3. Explicit Granite target still rejects non-Granite models (model_mismatch).
    granite_mm = so_binding.resolve_target_binding(
        "Optimize Qwen2.5-1.5B-Instruct Q4_K_M on bluezone-sm89.",
        {"target": GRANITE_TARGET},
        {},
        catalog,
    )
    assert granite_mm.status == "mismatch" and granite_mm.mismatch is not None
    assert granite_mm.mismatch["kind"] == "model_mismatch"

    # 4. Granite Q2_K prompt without explicit target resolves cleanly to dedicated Granite target.
    g_q2 = so_binding.resolve_target_binding(
        "Optimize llama.cpp for Granite-4.0-H-Tiny Q2_K with F16 KV on Bluezone",
        {},
        {},
        catalog,
        default_target_id=MUSE_TARGET,
    )
    assert g_q2.status == "resolved"
    assert g_q2.target is not None and g_q2.target["id"] == GRANITE_TARGET


def test_release_gate_prepare_ontology_remains_compatible_with_generic_bluezone_target(tmp_path: Path):
    dest = tmp_path / "release-onto"
    spec_path = release_ontology.prepare_ontology(ONTO_ROOT, dest)
    assert spec_path.is_file()
    doc = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert doc["given"]["model"] == release_ontology.CHECKPOINT
    assert doc["delivery"]["model_checkpoint"]["value"] == release_ontology.CHECKPOINT
    clauses = {row["id"]: row for row in doc["contract"]["requirements"]}
    assert "Q4_K_M" in clauses["c-quant-lock"]["text"]
    assert release_ontology.CHECKPOINT in clauses["c-quality"]["baseline"]


def test_ontology_validate_and_check_generic_bluezone_target():
    v_proc = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "so_check.py"), "--root", str(ONTO_ROOT), "validate"],
        capture_output=True,
        text=True,
    )
    assert v_proc.returncode == 0, v_proc.stdout + v_proc.stderr

    c_proc = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "so_check.py"), "--root", str(ONTO_ROOT), "check", "bluezone-sm89"],
        capture_output=True,
        text=True,
    )
    # bluezone-sm89 intentionally leaves allowed_transformations UNSET (1 blocking gap),
    # and must have zero schema, missing-model, or Granite reference errors.
    combined = c_proc.stdout + c_proc.stderr
    assert "Spec bluezone-sm89 (target)" in combined, combined
    assert "granite" not in combined.lower(), combined
    assert "Blocking issues (1)" in combined and "contract.allowed_transformations" in combined, combined
