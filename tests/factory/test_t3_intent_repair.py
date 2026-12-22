"""T3 regression tests & seeded negative controls for Intent Compiler repair-loop diagnostics."""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
import shutil
from typing import Any

import pytest
import yaml

from jiuwenswarm.factory import ai_planner, intent_compiler, requirements as req

REPO_ROOT = Path(__file__).resolve().parents[2]
ONTO_ROOT = REPO_ROOT / "system-ontology"
BLUEZONE_FIXTURE = Path(__file__).with_name("fixtures") / "bluezone-source-only.decision.yaml"
DECISION_SCHEMA = json.loads(
    (ONTO_ROOT / "compiler" / "references" / "decision.schema.json").read_text(encoding="utf-8")
)
STOCK_REV = "9048bad8d6e3a0f9f1726e238e451181c7e02613"
BASE_REPO = "https://github.com/ggml-org/llama.cpp"


def _bluezone_input() -> dict[str, Any]:
    return {
        "schema": "intent.task-input/1",
        "task_id": "t3-repair-check",
        "intent": {
            "goal": "Optimize Granite 4.0 H Tiny on bluezone-sm89. Keep Q2_K and f16 KV.",
            "kind_hint": "improve",
        },
        "anchors": {
            "target_spec": "bluezone-sm89",
            "engine": {"repository": BASE_REPO, "revision": STOCK_REV},
        },
    }


def _load_bluezone_decision(request_id: str) -> dict[str, Any]:
    dec = yaml.safe_load(BLUEZONE_FIXTURE.read_text(encoding="utf-8"))
    dec["request_id"] = request_id
    return dec


def _make_invoke(round_builder, *, session_capable: bool):
    prompts: list[dict[str, Any]] = []
    call_idx = 0

    if session_capable:
        async def _invoke(
            prompt: str,
            system: str,
            *,
            session_id: str | None = None,
            is_delta: bool = False,
        ) -> dict[str, Any]:
            nonlocal call_idx
            call_idx += 1
            prompts.append({"prompt": prompt, "system": system, "session_id": session_id, "is_delta": is_delta})
            return {"text": round_builder(call_idx)}

        _invoke.supports_session = True  # type: ignore[attr-defined]
        return _invoke, prompts

    async def _invoke(prompt: str, system: str) -> dict[str, Any]:
        nonlocal call_idx
        call_idx += 1
        prompts.append({"prompt": prompt, "system": system, "session_id": None, "is_delta": False})
        return {"text": round_builder(call_idx)}

    return _invoke, prompts


def _copy_ontology_with_renamed_requirement(tmp_path: Path, old_id: str, new_id: str) -> Path:
    dest = tmp_path / "onto-renamed"
    shutil.copytree(ONTO_ROOT, dest)
    spec_path = dest / "examples" / "specs" / "bluezone-sm89.target.yaml"
    spec_doc = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    renamed = False
    for item in spec_doc["contract"]["requirements"]:
        if item.get("id") == old_id:
            item["id"] = new_id
            renamed = True
    assert renamed, f"requirement {old_id!r} not found in {spec_path}"
    spec_path.write_text(yaml.safe_dump(spec_doc, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n")
    return dest


def _extract_targeted_section(prompt: str) -> str:
    for marker in ("Targeted repair guidance:", "Repair hint"):
        idx = prompt.find(marker)
        if idx >= 0:
            end = prompt.find("\n\nVerifier output:", idx)
            return prompt[idx:end] if end > idx else prompt[idx:]
    return ""


def _extract_inventory_section(prompt: str) -> str:
    idx = prompt.find("Retry Preservation Inventory")
    if idx < 0:
        return ""
    end = prompt.find("\n\nVerifier output:", idx)
    return prompt[idx:end] if end > idx else prompt[idx:]


@pytest.mark.parametrize("session_capable", [False, True], ids=["full-retry", "delta-retry"])
def test_root_level_stays_rejected_with_schema_derived_placement_guidance(tmp_path: Path, session_capable: bool):
    run_dir = tmp_path / "root-stays"

    def build_reply(round_no: int) -> str:
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        dec = _load_bluezone_decision(meta["request_id"])
        if round_no == 1:
            dec["stays"] = {"forms": ["unchanged runtime contract"]}
        return req.dump_yaml(dec)

    invoke, prompts = _make_invoke(build_reply, session_capable=session_capable)
    status = asyncio.run(
        intent_compiler.compile_intent(
            _bluezone_input(),
            run_dir,
            target="bluezone-sm89",
            ontology_dir=ONTO_ROOT,
            delivery_mode="source_only",
            delivery_count=1,
            invoke=invoke,
            rounds=2,
        )
    )
    assert status["state"] == "succeeded", status
    assert status["round"] == 2
    assert len(prompts) == 2
    assert prompts[1]["is_delta"] is session_capable

    r1_result = json.loads((run_dir / "rounds" / "1" / "result.json").read_text(encoding="utf-8"))
    assert r1_result["passed"] is False
    assert "[DECISION-SHAPE]" in r1_result["errors"]
    assert "stays" in r1_result["errors"]

    # Round 1 decision must NOT have guessed which scope part owns root-level `stays`.
    r1_dec = yaml.safe_load((run_dir / "rounds" / "1" / "decision.yaml").read_text(encoding="utf-8"))
    assert "stays" in r1_dec
    assert r1_dec["scope"]["parts"] == []

    # Round 2 retry prompt must contain non-empty schema-derived placement guidance.
    r2_guidance = _extract_targeted_section(prompts[1]["prompt"])
    assert r2_guidance, f"missing targeted repair guidance in round 2 prompt:\n{prompts[1]['prompt']}"
    assert "stays" in r2_guidance
    assert "/" in r2_guidance
    assert "scope.parts[]" in r2_guidance
    assert "relied_on" in r2_guidance

    # Round 2 succeeds with unrelated obligations unchanged (matches normalized fixture and round 1).
    base_dec = _load_bluezone_decision(status["request_id"])
    _, expected_dec, _, err = intent_compiler.parse_decision_reply(
        req.dump_yaml(base_dec), inventory_matches_pinned=True
    )
    assert err is None and expected_dec is not None
    r2_dec = yaml.safe_load((run_dir / "decision.yaml").read_text(encoding="utf-8"))
    assert "stays" not in r2_dec
    assert r2_dec["obligations"] == expected_dec["obligations"]
    assert r2_dec["obligations"] == r1_dec["obligations"]
    raw = (run_dir / "contract.yaml").read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)
    adm = ai_planner.admit_contract(doc, raw_contract_yaml=raw, expected_contract_digest=status["contract_sha256"])
    assert adm["admitted"] is True, adm


@pytest.mark.parametrize("session_capable", [False, True], ids=["full-retry", "delta-retry"])
@pytest.mark.parametrize("with_build", [False, True], ids=["no-build", "with-build"])
def test_orphan_evidence_source_only_stays_strict_with_delivery_aware_feedback(
    tmp_path: Path, session_capable: bool, with_build: bool
):
    run_dir = tmp_path / "orphan-ev"

    def _add_build_node(dec: dict[str, Any]) -> None:
        dec["obligations"].append({
            "id": "O11",
            "form": "provide",
            "statement": "Build the engine binary with the guarded optimization for the target hardware.",
            "from": {"origin": "kind", "item": "BUILD"},
            "deliverable": {"kind": "build"},
            "arms": ["candidate"],
            "depends_on": ["O3"],
            "judged_by": "inspection",
            "verdict": {
                "rule": "Build completes cleanly from the pinned revision and records its digest.",
                "instrument": "Build system receipt and binary digest check.",
            },
        })

    def build_reply(round_no: int) -> str:
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        dec = _load_bluezone_decision(meta["request_id"])
        ev = next(o for o in dec["obligations"] if o["id"] == "O4")
        if with_build:
            _add_build_node(dec)
        if round_no == 1:
            ev.pop("depends_on", None)
        elif with_build:
            ev["depends_on"] = ["O11"]
        return req.dump_yaml(dec)

    invoke, prompts = _make_invoke(build_reply, session_capable=session_capable)
    status = asyncio.run(
        intent_compiler.compile_intent(
            _bluezone_input(),
            run_dir,
            target="bluezone-sm89",
            ontology_dir=ONTO_ROOT,
            delivery_mode="source_only",
            delivery_count=1,
            invoke=invoke,
            rounds=2,
        )
    )
    assert status["state"] == "succeeded", status
    assert status["round"] == 2
    assert prompts[1]["is_delta"] is session_capable

    r1_result = json.loads((run_dir / "rounds" / "1" / "result.json").read_text(encoding="utf-8"))
    assert r1_result["passed"] is False
    assert "[DEPENDENCY]" in r1_result["errors"]

    r1_check = json.loads((run_dir / "rounds" / "1" / "check.json").read_text(encoding="utf-8"))
    dep_findings = [f for f in r1_check if f.get("tag") == "DEPENDENCY" and f.get("obligation_id") == "O4"]
    assert dep_findings, r1_check
    dep = dep_findings[0]
    assert dep["delivery_mode"] == "source_only"
    assert dep["missing_ancestor_class"] == ("build" if with_build else "source_change")
    assert dep["available_obligations"]["source_change"] == ["O3"]
    assert dep["available_obligations"]["evidence"] == ["O4"]
    assert dep["existing_build_ids"] == (["O11"] if with_build else [])

    r2_guidance = _extract_targeted_section(prompts[1]["prompt"])
    assert r2_guidance, f"missing targeted repair guidance in round 2 prompt:\n{prompts[1]['prompt']}"
    assert "[DEPENDENCY]" in r2_guidance
    assert "source_only" in r2_guidance
    assert ("build" if with_build else "source_change") in r2_guidance
    assert "O3" in r2_guidance
    assert "O4" in r2_guidance
    if with_build:
        assert "O11" in r2_guidance
    else:
        assert "existing_build_ids" in r2_guidance or "build: []" in r2_guidance or "no build" in r2_guidance.lower()


@pytest.mark.parametrize("session_capable", [False, True], ids=["full-retry", "delta-retry"])
def test_dropped_evidence_and_renamed_mandatory_requirement_inventory(tmp_path: Path, session_capable: bool):
    renamed_req = "custom_greedy_guard_x9"
    temp_onto = _copy_ontology_with_renamed_requirement(tmp_path, "c-quality", renamed_req)
    run_dir = tmp_path / "missing-ev-cover"

    def _rewire_to_renamed(dec: dict[str, Any]) -> None:
        ev = next(o for o in dec["obligations"] if o["id"] == "O4")
        ev["deliverable"]["verifies"] = [
            renamed_req if rid == "c-quality" else rid for rid in ev["deliverable"]["verifies"]
        ]
        qual = next(o for o in dec["obligations"] if o["id"] == "O6")
        qual["from"]["requirement"] = renamed_req

    def build_reply(round_no: int) -> str:
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        dec = _load_bluezone_decision(meta["request_id"])
        _rewire_to_renamed(dec)
        if round_no == 1:
            # Drop EVIDENCE (O4) and the sole obligation covering renamed_req (O6).
            kept: list[dict[str, Any]] = []
            for ob in dec["obligations"]:
                if ob["id"] in {"O4", "O6"}:
                    continue
                if "depends_on" in ob:
                    ob["depends_on"] = ["O3" if d == "O4" else d for d in ob["depends_on"]]
                kept.append(ob)
            dec["obligations"] = kept
        return req.dump_yaml(dec)

    invoke, prompts = _make_invoke(build_reply, session_capable=session_capable)
    status = asyncio.run(
        intent_compiler.compile_intent(
            _bluezone_input(),
            run_dir,
            target="bluezone-sm89",
            ontology_dir=temp_onto,
            delivery_mode="source_only",
            delivery_count=1,
            invoke=invoke,
            rounds=2,
        )
    )
    assert status["state"] == "succeeded", status
    assert status["round"] == 2
    assert prompts[1]["is_delta"] is session_capable

    r1_result = json.loads((run_dir / "rounds" / "1" / "result.json").read_text(encoding="utf-8"))
    assert "[KIND]" in r1_result["errors"]
    assert "[COVER]" in r1_result["errors"]
    assert "EVIDENCE" in r1_result["errors"]
    assert renamed_req in r1_result["errors"]

    inventory = _extract_inventory_section(prompts[1]["prompt"])
    assert inventory, f"missing Retry Preservation Inventory in round 2 prompt:\n{prompts[1]['prompt']}"
    assert "EVIDENCE" in inventory
    assert renamed_req in inventory
    assert "DECLARE" in inventory and "IMPLEMENT" in inventory and "AIM" in inventory
    # Valid existing obligations and unresolved findings must be carried forward.
    for oid in ("O1", "O2", "O3", "O5", "O7", "O8", "O9", "O10"):
        assert oid in inventory, f"expected preserved obligation {oid} in inventory:\n{inventory}"
    assert "[KIND]" in inventory and "[COVER]" in inventory


@pytest.mark.parametrize("session_capable", [False, True], ids=["full-retry", "delta-retry"])
def test_unknown_arbitrary_root_key_names_key_and_valid_schema_keys(tmp_path: Path, session_capable: bool):
    run_dir = tmp_path / "bogus-root"

    def build_reply(round_no: int) -> str:
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        dec = _load_bluezone_decision(meta["request_id"])
        if round_no == 1:
            dec["bogus_key"] = 1
        return req.dump_yaml(dec)

    invoke, prompts = _make_invoke(build_reply, session_capable=session_capable)
    status = asyncio.run(
        intent_compiler.compile_intent(
            _bluezone_input(),
            run_dir,
            target="bluezone-sm89",
            ontology_dir=ONTO_ROOT,
            delivery_mode="source_only",
            delivery_count=1,
            invoke=invoke,
            rounds=2,
        )
    )
    assert status["state"] == "succeeded", status
    assert status["round"] == 2
    assert prompts[1]["is_delta"] is session_capable

    r1_result = json.loads((run_dir / "rounds" / "1" / "result.json").read_text(encoding="utf-8"))
    assert r1_result["passed"] is False
    assert "[DECISION-SHAPE]" in r1_result["errors"]
    assert "bogus_key" in r1_result["errors"]

    r2_guidance = _extract_targeted_section(prompts[1]["prompt"])
    assert r2_guidance, f"missing targeted repair guidance in round 2 prompt:\n{prompts[1]['prompt']}"
    assert "bogus_key" in r2_guidance
    assert "/" in r2_guidance
    for top_key in DECISION_SCHEMA["properties"]:
        assert top_key in r2_guidance, f"expected valid root key {top_key!r} in guidance:\n{r2_guidance}"


def test_hyphenated_finding_tags_match_and_survive_error_compaction():
    lines = [
        "[DECISION-SHAPE] /: Additional properties are not allowed ('stays' was unexpected)",
        "[TASK-INPUT-SCHEMA] /execution_constraints: unexpected property",
        *[f"[USED] /scope/parts/{i}: part p-{i} unused" for i in range(40)],
        "summary line",
    ]
    raw = "\n".join(lines)
    for tag in ("DECISION-SHAPE", "TASK-INPUT-SCHEMA", "USED"):
        assert any(
            m.group(1) == tag for ln in lines if (m := intent_compiler._FINDING_LINE_RE.match(ln))
        )
    compacted = intent_compiler._format_verifier_errors(raw, limit=900)
    assert "[DECISION-SHAPE]" in compacted
    assert "[TASK-INPUT-SCHEMA]" in compacted
    assert "stays" in compacted
    assert len(compacted) <= 900


# ---------------------------------------------------------------------------
# Wave 3.5 (T8) negative controls: M2 (malformed decision repair) & H2 (pinned route)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_round1",
    [
        "schema: intent.decision/1\nobjective:\n  kind: improve\n  in_target_terms:\n    aims_at: [bad]\nobligations: oops\n",
        "schema: intent.decision/1\narms: 123\nobligations:\n  - id: O1\n    from: oops\n    deliverable:\n      verifies: 123\n",
        "schema: intent.decision/1\nscope: []\nnot_observed: 99\nobligations: 42\n",
        "schema: intent.decision/1\nobligations: [unclosed\n",
    ],
    ids=["obligations-str", "arms-int-bad-ob", "scope-list-obs-int", "syntax-error"],
)
@pytest.mark.parametrize("session_capable", [False, True], ids=["full-retry", "delta-retry"])
def test_m2_malformed_decision_does_not_crash_repair_loop(
    tmp_path: Path, bad_round1: str, session_capable: bool,
):
    run_dir = tmp_path / "m2-repair"

    def build_reply(round_no: int) -> str:
        if round_no == 1:
            return bad_round1
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        return req.dump_yaml(_load_bluezone_decision(meta["request_id"]))

    invoke, prompts = _make_invoke(build_reply, session_capable=session_capable)
    status = asyncio.run(
        intent_compiler.compile_intent(
            _bluezone_input(),
            run_dir,
            target="bluezone-sm89",
            ontology_dir=ONTO_ROOT,
            delivery_mode="source_only",
            delivery_count=1,
            invoke=invoke,
            rounds=2,
        )
    )
    assert status["state"] == "succeeded", status
    assert status["round"] == 2
    assert len(prompts) == 2


def test_m2_retry_inventory_handles_malformed_subtrees_directly():
    inventory = intent_compiler._build_retry_preservation_inventory(
        decision_doc={
            "objective": {"kind": "improve", "in_target_terms": {"aims_at": ["not-str"], "requirements": "bad"}},
            "obligations": "oops",
            "arms": 123,
            "scope": [],
            "not_observed": 99,
        },
        ground_doc={"target": {"requirements": [{"id": "c-ttft", "kind": "bound"}]}},
        checks_doc={"kinds": {"improve": {"owes": "bad"}}},
        findings=[{"tag": "DECISION-SHAPE", "path": "/", "message": "malformed"}],
    )
    assert "c-ttft" in inventory
    assert "DECISION-SHAPE" in inventory

    inventory_bad_ob = intent_compiler._build_retry_preservation_inventory(
        decision_doc={
            "objective": {"kind": "improve", "in_target_terms": {"aims_at": "c-ttft"}},
            "obligations": [{"id": "O1", "from": "oops", "deliverable": {"verifies": 123}}],
            "arms": {"list": "bad"},
            "scope": {"parts": "bad"},
            "not_observed": [{"requirement": 123}],
        },
        ground_doc={"target": {"requirements": [{"id": "c-ttft", "kind": "bound"}]}},
        checks_doc={"kinds": {"improve": {"owes": [{"item": "AIM"}]}}},
        findings=[],
    )
    assert "O1" in inventory_bad_ob


def test_h2_intent_compiler_fails_closed_on_pinned_provider_and_agy_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    for key in (
        "FACTORY_PINNED_PROVIDER",
        "FACTORY_AGENT_OPENAI_BASE_URL",
        "FACTORY_PLANNER_MODEL",
        "FACTORY_INTENT_MODEL",
        "FACTORY_AGENT_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)

    # 1. Explicit FACTORY_PINNED_PROVIDER=agy without endpoint must fail closed (never Codex).
    monkeypatch.setenv("FACTORY_PINNED_PROVIDER", "agy")
    with pytest.raises(ValueError, match="pinned|agy|FACTORY_AGENT_OPENAI_BASE_URL"):
        intent_compiler.default_model_invoke()

    # 2. Explicit agy/ model prefix without endpoint must fail closed (never Codex).
    monkeypatch.delenv("FACTORY_PINNED_PROVIDER", raising=False)
    monkeypatch.setenv("FACTORY_PLANNER_MODEL", "agy/gemini-4")
    with pytest.raises(ValueError, match="agy|FACTORY_AGENT_OPENAI_BASE_URL"):
        intent_compiler.default_model_invoke()

    # 3. Contradictory FACTORY_PINNED_PROVIDER=codex + FACTORY_PLANNER_MODEL=agy/gemini-4 fails closed.
    monkeypatch.setenv("FACTORY_PINNED_PROVIDER", "codex")
    monkeypatch.setenv("FACTORY_AGENT_OPENAI_BASE_URL", "http://127.0.0.1:19207/v1")
    with pytest.raises(ValueError, match="conflict|contradict|agy|codex"):
        intent_compiler.default_model_invoke()

    # 4. Explicit FACTORY_INTENT_MODEL=agy/gemini-4 must not silently delegate to different FACTORY_PLANNER_MODEL.
    monkeypatch.delenv("FACTORY_PINNED_PROVIDER", raising=False)
    monkeypatch.setenv("FACTORY_INTENT_MODEL", "agy/gemini-4")
    monkeypatch.setenv("FACTORY_PLANNER_MODEL", "gpt-5")
    with pytest.raises(ValueError, match="FACTORY_INTENT_MODEL|FACTORY_PLANNER_MODEL|agy"):
        intent_compiler.default_model_invoke()

    # 5. compile_intent(invoke=None) with FACTORY_PINNED_PROVIDER=agy fails cleanly and never calls codex_invoke.
    monkeypatch.delenv("FACTORY_INTENT_MODEL", raising=False)
    monkeypatch.delenv("FACTORY_PLANNER_MODEL", raising=False)
    monkeypatch.delenv("FACTORY_AGENT_OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("FACTORY_PINNED_PROVIDER", "agy")
    codex_called = False

    async def _forbidden_codex(*_a, **_kw):
        nonlocal codex_called
        codex_called = True
        raise AssertionError("codex_invoke must not be called when FACTORY_PINNED_PROVIDER=agy")

    monkeypatch.setattr(ai_planner, "codex_invoke", _forbidden_codex)
    status = asyncio.run(
        intent_compiler.compile_intent(
            _bluezone_input(),
            tmp_path / "h2-pinned",
            target="bluezone-sm89",
            ontology_dir=ONTO_ROOT,
            delivery_mode="source_only",
            delivery_count=1,
            invoke=None,
            rounds=1,
        )
    )
    assert status["state"] == "failed", status
    assert codex_called is False
