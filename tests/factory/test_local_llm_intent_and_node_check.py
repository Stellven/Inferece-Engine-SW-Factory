"""Regression tests for local-LLM Intent Compiler and Node Check hardening (#497, #508)."""
from __future__ import annotations

import pytest

from jiuwenswarm.factory import intent_compiler
from jiuwenswarm.factory.node_check import CheckError


def test_quote_yaml11_arms_preserves_quoted_strings():
    """_quote_yaml11_arms must quote bare off/on scalars without corrupting quoted prose."""
    assert intent_compiler._quote_yaml11_arms("arms: [reference, off, on]") == 'arms: [reference, "off", "on"]'
    assert intent_compiler._quote_yaml11_arms("  - id: off\n  - id: on\n") == '  - id: "off"\n  - id: "on"\n'
    quoted_choices = 'choices: ["what is recorded by default and what on request"]'
    assert intent_compiler._quote_yaml11_arms(quoted_choices) == quoted_choices
    quoted_arm = 'arms: [{id: reference, is: "baseline on Bluezone"}]'
    assert intent_compiler._quote_yaml11_arms(quoted_arm) == quoted_arm


def test_configured_max_rounds_allows_up_to_15(monkeypatch):
    monkeypatch.setenv("FACTORY_INTENT_MAX_ROUNDS", "14")
    assert intent_compiler.configured_max_rounds() == 14
    monkeypatch.setenv("FACTORY_INTENT_MAX_ROUNDS", "99")
    assert intent_compiler.configured_max_rounds() == 15


def test_intent_normalizer_cleans_relied_on_evidence_declare_and_withheld(tmp_path):
    raw = """```yaml
schema: intent.decision/1
request_id: test-req
objective:
  kind: improve
scope:
  parts:
    - node_type: memory-planning
      role: relied_on
      stays: {forms: [x], choices: [y], because_quote: "z"}
    - node_type: model-loading
      role: relied_on
      why: keep weights
      stays: {forms: [a], choices: [b], because_quote: "c"}
arms:
  list:
    - id: stock
      role: stock
    - id: cand
      role: candidate
obligations:
  - id: O1
    form: provide
    from: {origin: kind, item: DECLARE}
  - id: O2
    form: provide
    from: {origin: kind, item: EVIDENCE}
  - id: O3
    form: invariant
    statement: Keep parity
    verdict:
      withheld:
        until_then: report
        rule_once_decided: Exact parity
        instrument: parity harness
```"""
    yaml_text, parsed, lookup, err = intent_compiler.parse_decision_reply(raw)
    assert err is None and lookup is None and parsed is not None
    # Both relied_on parts preserved (no unconditional memory-planning drop); stays/change stripped
    parts = parsed["scope"]["parts"]
    assert [p["node_type"] for p in parts] == ["memory-planning", "model-loading"]
    assert all("stays" not in p and "change" not in p for p in parts)
    # DECLARE does not silently inject N-desc; EVIDENCE gets per_arm=True and declared arms
    obs = {o["id"]: o for o in parsed["obligations"]}
    assert "depends_on" not in obs["O1"]
    assert obs["O2"]["deliverable"]["per_arm"] is True
    assert obs["O2"]["arms"] == ["stock", "cand"]
    # O3 gets observe and judged_by, and preserves withheld verdict without flattening to an unconditional rule
    assert obs["O3"]["observe"] == "Keep parity"
    assert obs["O3"]["judged_by"] == "comparison"
    assert obs["O3"]["verdict"] == {
        "withheld": {
            "until_then": "report",
            "rule_once_decided": "Exact parity",
            "instrument": "parity harness",
        }
    }

    # Downstream verify/check_core rejects malformed dict verdict.withheld instead of accepting it.
    import json
    import subprocess
    import sys

    import yaml

    onto = intent_compiler.ontology_root()
    cli = onto / "compiler" / "intent_compile.py"
    preload = onto / "compiler" / "examples" / "muse-nvfp4-preload"
    req_desc = json.loads((preload / "request.json").read_text(encoding="utf-8"))["description"]
    work = tmp_path / "withheld-check"
    g = subprocess.run(
        [
            sys.executable, "-B", str(cli), "ground",
            "--text", req_desc, "--id", "muse-nvfp4-preload",
            "--repo", "https://github.com/ggml-org/llama.cpp",
            "--revision", "9048bad8d6e3a0f9f1726e238e451181c7e02613",
            "--out-dir", str(work),
        ],
        capture_output=True, text=True, check=False,
    )
    assert g.returncode == 0, g.stdout + g.stderr
    dec = yaml.safe_load((preload / "decision.yaml").read_text(encoding="utf-8"))
    for ob in dec["obligations"]:
        if "withheld" in (ob.get("verdict") or {}):
            ob["verdict"] = {
                "withheld": {
                    "until_then": "report",
                    "rule_once_decided": "Exact parity",
                    "instrument": "parity harness",
                }
            }
            break
    dec_text = yaml.safe_dump(dec, sort_keys=False)
    _, norm_dec, _, n_err = intent_compiler.parse_decision_reply(dec_text)
    assert n_err is None and norm_dec is not None
    assert any(isinstance((o.get("verdict") or {}).get("withheld"), dict) for o in norm_dec["obligations"])
    (work / "decision.yaml").write_text(yaml.safe_dump(norm_dec, sort_keys=False), encoding="utf-8")
    v = subprocess.run(
        [sys.executable, "-B", str(cli), "verify", "--work-dir", str(work)],
        capture_output=True, text=True, check=False,
    )
    assert v.returncode != 0
    assert "withheld" in (v.stdout + v.stderr).lower()
