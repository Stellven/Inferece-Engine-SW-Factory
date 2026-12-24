"""A queued diagnostic references a verified report without copying its launch plan."""
import hashlib
import json

import pytest

from deploy.lab_agent import spark_command_adapter as adapter
from jiuwenswarm.factory.lab_agent import LabAgent
from jiuwenswarm.factory.store import Store
from test_lab_device_experiments import lab  # noqa: F401
from test_lab_forwarded_http_e2e import _report
from test_lab_rsi_features import _write_mock_llama_server


def _reported(lab, *, valid=True):
    start, workers, _ = lab
    manager = start()
    submitted = manager.submit_experiment(dict(
        wait=False, target_profile="spark-gb10", target_affinity="a",
        prompts=["Original workload"], auto_request_diagnosis=False,
    ))
    record = manager.runs[submitted["run_id"]]
    manager._publish_experiment(record)
    manager.dispatcher.tick()
    manager._publish_experiment(record)
    request_id = record["request_id"]
    worker = workers["a"]
    if valid:
        _report(worker, request_id, worker.package(request_id))
    else:
        LabAgent(worker).accept(request_id)
        worker.post(request_id, "lab", "report", dict(outcome="completed", results=[]))
    manager._collect_experiment(record)
    manager.dispatcher.tick()
    assert record["state"] == "reported" and record["report_valid"] is valid
    return manager, manager.run(record["run_id"])


def _followup(report):
    return dict(wait=False, target_profile="spark-gb10", target_affinity="b", idem_key="linked",
                diagnostic_tests=["streaming_latency", "repeat_variance"],
                source_request_id=report["request_id"], source_report_sha256=report["report_sha256"],
                diagnostic_question="Is the first token delay reproducible?")


def test_queued_diagnostic_preserves_admitted_plan_and_private_question_across_restart(lab):
    start, workers, busy = lab
    manager, report = _reported(lab)
    payload = _followup(report)
    admitted = manager.submit_experiment(payload)
    assert admitted["target_id"] is None and admitted["request_id"] is None
    assert admitted["source_request_id"] == report["request_id"]
    assert admitted["source_report_sha256"] == report["report_sha256"]
    assert payload["diagnostic_question"] not in json.dumps(manager.list_experiments())
    manager.close()

    # Restart before publication with different defaults. Only future admissions should change.
    config = json.loads(manager.config_path.read_text())
    config["optional_diagnostics"] = {"streaming_latency": {"default_params": {"n_predict": 24}}}
    manager.config_path.write_text(json.dumps(config))
    manager = start()
    assert manager.optional_diagnostics_catalog()["streaming_latency"]["default_params"]["n_predict"] == 24
    assert manager.submit_experiment(payload) == admitted
    with pytest.raises(ValueError, match="different inputs"):
        manager.submit_experiment(dict(payload, diagnostic_question="What changed?"))

    busy.add("b")
    record = manager.runs[admitted["run_id"]]
    manager._publish_experiment(record)
    manager.dispatcher.tick()
    assert not workers["b"].requests()
    assert payload["diagnostic_question"] not in json.dumps(manager.list_delivery_queue())
    busy.clear()
    manager.dispatcher.tick()
    manager._publish_experiment(record)
    replayed = manager.submit_experiment(payload)
    assert replayed["target_id"] == "b" and replayed["request_id"] != report["request_id"]
    assert payload["diagnostic_question"] not in json.dumps(manager.list_runs())
    package = workers["b"].package(replayed["request_id"])
    loop = package["contract"]["document"]["extensions"]["factory.lab-loop"]
    assert "prompts" not in loop
    assert loop["diagnostic_source"] == {
        "request_id": report["request_id"],
        "report_sha256": report["report_sha256"],
        "question": payload["diagnostic_question"],
    }
    assert [probe["id"] for probe in loop["diagnostic_tests"]] == payload["diagnostic_tests"]
    assert loop["diagnostic_tests"][0]["params"]["n_predict"] == 12


def test_link_requires_complete_verified_reference_and_bounded_plan(lab):
    manager, report = _reported(lab)
    payload = _followup(report)
    for key in ("source_request_id", "source_report_sha256", "diagnostic_question"):
        incomplete = payload.copy()
        incomplete.pop(key)
        with pytest.raises(ValueError, match="source_request_id"):
            manager.submit_experiment(incomplete)

    three = payload["diagnostic_tests"] + ["prefill_sweep"]
    for changes, reason in (
        (dict(source_request_id="not-a-request"), "source_request_id"),
        (dict(source_report_sha256="bad-digest"), "source_report_sha256"),
        (dict(diagnostic_question=" "), "question"),
        (dict(diagnostic_question="x" * 601), "question"),
        (dict(diagnostic_question="Send timings to operator@example.org"), "sensitive"),
        (dict(source_request_id="labreq-" + "1" * 24), "Unknown"),
        (dict(source_report_sha256="1" * 64), "verified"),
        (dict(purpose="acceptance_validation"), "one or two"),
        (dict(diagnostic_tests=[]), "one or two"),
        (dict(diagnostic_tests=three), "one or two"),
        (dict(diagnostic_source={"question": "forged"}), "source report fields"),
        (dict(lab_loop_ext={"diagnostic_source": {"question": "forged"}}), "source report fields"),
    ):
        with pytest.raises(ValueError, match=reason):
            manager.submit_experiment({**payload, **changes})
    assert manager.list_runs() == [report]
    standalone = manager.submit_experiment(dict(wait=False, target_profile="spark-gb10", diagnostic_tests=three))
    assert standalone["diagnostic_tests"] == three and "source_request_id" not in standalone


def test_invalid_report_is_ineligible_even_when_its_digest_matches(lab):
    manager, report = _reported(lab, valid=False)
    with pytest.raises(ValueError, match="verified"):
        manager.submit_experiment(_followup(report))


def test_matching_digest_does_not_authorize_a_corrupted_report(lab):
    manager, report = _reported(lab)
    with Store(manager.factory_home) as store:
        envelope = store.read_artifact(report["task_id"], report["request_id"] + ":report.json")
        (store.home / envelope["location"]).write_bytes(b"{}")
    with pytest.raises(ValueError, match="damaged"):
        manager.submit_experiment(_followup(report))


def _linked_report(lab, tmp_path, monkeypatch, *, probe="streaming_latency", outcome="completed", prompt=None):
    _, workers, _ = lab
    manager, source = _reported(lab)
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"gguf-placeholder")
    payload = dict(_followup(source), diagnostic_tests=[probe], prompts=["baseline"], stream=True, n_predict=2,
                   simulate_failure=outcome == "failed",
                   llama_server=str(_write_mock_llama_server(tmp_path)), model_path=str(model))
    if probe == "repeat_variance":
        payload["diagnostic_params"] = {probe: dict(repeats=3, n_predict=4, prompt="variance fixture")}
    elif probe == "nsys_profile":
        # Stand in for the profiler but let the real adapter run the mock server and emit its evidence.
        nsys = tmp_path / "nsys"
        nsys.write_text('#!/bin/sh\nwhile [ "$1" != -o ]; do shift; done\necho fixture > "$2.nsys-rep"\nshift 2\nexec "$@"\n')
        nsys.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    elif prompt:
        payload["diagnostic_params"] = {probe: dict(prompt=prompt)}
    record = manager.runs[manager.submit_experiment(payload)["run_id"]]
    manager._publish_experiment(record)
    manager.dispatcher.tick()
    manager._publish_experiment(record)
    rid, box = record["request_id"], workers["b"]
    agent = LabAgent(box)
    agent.accept(rid)
    # Keep report completeness independent of whether this host exposes /proc/<pid>/status.
    peak = (None, "unavailable") if outcome == "partial" else (4096, "host_process_vmhwm")
    monkeypatch.setattr(adapter, "_read_proc_vmhwm", lambda pid: peak)
    monkeypatch.setattr(adapter, "gpu_telemetry", lambda: {})
    monkeypatch.delenv("FACTORY_LAB_RELEASE", raising=False)
    monkeypatch.delenv("FACTORY_LAB_EXECUTION_MODE", raising=False)
    output = tmp_path / rid / "output"
    assert adapter._run_package(box.package(rid), output.parent / "package.json", output, None, "spark-gb10") == 0
    result = json.loads((output / "report.json").read_text())
    assert result["outcome"] == outcome, result
    files = {p.name: p for p in (output / "files").iterdir() if p.is_file()}
    return manager, source, record, agent, result, files


def _post_report(manager, record, agent, result, files):
    # A stale worker can bypass its local checker and post freshly hashed, inconsistent evidence.
    rid = record["request_id"]
    refs = agent._attach(rid, files)
    agent.mailbox.post(rid, "lab", "report", agent.complete_report(rid, result, refs), refs)
    manager._collect_experiment(record)


@pytest.mark.parametrize("probe,outcome,change,expected_rows", [
    ("streaming_latency", "completed", None, 3),
    ("streaming_latency", "completed", "id_only", 0),
    ("streaming_latency", "completed", "missing", 0),
    ("streaming_latency", "partial", "missing", 0),
    ("streaming_latency", "partial", None, 3),
    ("streaming_latency", "completed", "n_predict", 0),
    ("streaming_latency", "completed", "timing", 0),
    ("streaming_latency", "completed", "row_sample", 0),
    ("streaming_latency", "completed", "not_run", 0),
    ("streaming_latency", "failed", None, 0),
    ("streaming_latency", "failed", "missing_reason", 0),
    ("repeat_variance", "completed", None, 4),
    ("repeat_variance", "completed", "id_only", 0),
    ("repeat_variance", "completed", "repeats", 0),
    ("repeat_variance", "completed", "row_sample", 0),
    ("repeat_variance", "completed", "run_sample", 0),
    ("repeat_variance", "completed", "forged_decode_cv", 0),
    ("repeat_variance", "completed", "forged_timing_cv", 0),
    ("long_context_probe", "completed", None, 5),
    ("long_context_probe", "completed", "status_only", 0),
    ("prefill_sweep", "completed", None, 4),
    ("prefill_sweep", "completed", "status_only", 0),
    ("nsys_profile", "completed", None, 1),
    ("nsys_profile", "completed", "status_only", 0),
])
def test_linked_evidence_at_worker_collection_and_rebuild(lab, tmp_path, monkeypatch, probe, outcome, change, expected_rows):
    manager, source, record, agent, result, files = _linked_report(
        lab, tmp_path, monkeypatch, probe=probe, outcome=outcome,
    )
    rid = record["request_id"]
    workload = "diagnostic:" + probe
    evidence = json.loads(files["diagnostics.json"].read_text())
    diagnostic = evidence["diagnostics"][probe]
    assert diagnostic["status"] == ("not_run" if outcome == "failed" else "completed")
    if change == "missing":
        del files["diagnostics.json"]
    elif change == "row_sample":
        rows = json.loads(files["measurement-record.json"].read_text())
        row = next(row for row in rows["measurements"] if row["workload"] == workload)
        row["samples"][0] += 1
        files["measurement-record.json"].write_text(json.dumps(rows))
    elif change:
        if change in ("id_only", "status_only"):
            # Remove matching rows too, so only the empty evidence can trigger rejection.
            diagnostic.clear()
            diagnostic["id"] = probe
            if change == "status_only":
                diagnostic.update(status="completed", metrics={})
            rows = json.loads(files["measurement-record.json"].read_text())
            rows["measurements"] = [row for row in rows["measurements"] if row["workload"] != workload]
            files["measurement-record.json"].write_text(json.dumps(rows))
        elif change == "missing_reason":
            del diagnostic["reason"]
        elif change == "n_predict":
            assert diagnostic["params"]["n_predict"] == 12
            diagnostic["params"]["n_predict"] = 32
        elif change == "timing":
            diagnostic["metrics"]["server_prompt_eval_ms"]["value"] += 10
        elif change == "repeats":
            diagnostic["params"]["repeats"] += 1
        elif change == "run_sample":
            diagnostic["runs"][0]["server_prompt_eval_ms"] += 1
        elif change in ("forged_decode_cv", "forged_timing_cv"):
            # All three summaries agree, but the recorded repeats do not support the value.
            if change == "forged_decode_cv":
                name, series = "decode_rate_cv_pct", "decode_tokens_per_second"
                assert diagnostic["metrics"][name]["value"] == 0.0
            else:
                name, series = "server_prompt_eval_cv_pct", "server_prompt_eval_ms"
                assert diagnostic["metrics"][name]["value"] == 50.0
            diagnostic["metrics"][name]["value"] = diagnostic["stats"][series]["cv_pct"] = 42.0
            rows = json.loads(files["measurement-record.json"].read_text())
            row = next(r for r in rows["measurements"] if r["original_metric"] == name)
            row["value"] = 42.0
            files["measurement-record.json"].write_text(json.dumps(rows))
        elif change == "not_run":
            diagnostic["status"] = "not_run"
        files["diagnostics.json"].write_text(json.dumps(evidence))

    problems = agent.check_report(rid, result, files)
    _post_report(manager, record, agent, result, files)
    filters = {"request_id": rid, "workload": workload, "measurement_status": "measured"}
    before = manager.index.query(filters)["count"]
    manager.index.rebuild_from_store()
    after = manager.index.query(filters)["count"]
    valid = change is None
    assert (not problems, record["report_valid"], before, after) == (valid, valid, expected_rows, expected_rows), (
        problems, record["problems"],
    )
    assert record["diagnosis_request"] is None
    if not valid:
        assert record["indexed_measurements"] == 0
        assert manager.index.query({"request_id": rid})["count"] == 0
    assert manager.index.query({"request_id": source["request_id"]})["count"] > 0


def test_unavailable_probe_keeps_only_the_observed_timings(lab, tmp_path, monkeypatch):
    manager, _, record, agent, result, files = _linked_report(lab, tmp_path, monkeypatch, prompt="empty stream")
    rid = record["request_id"]
    assert agent.check_report(rid, result, files) == []
    _post_report(manager, record, agent, result, files)
    assert record["report_valid"] is True
    manager.index.rebuild_from_store()
    rows = manager.index.query({"request_id": rid, "workload": "diagnostic:streaming_latency"})["measurements"]
    assert {(row["original_metric"], row["measurement_status"]) for row in rows} == {
        ("total_request_duration_ms", "measured"), ("server_prompt_eval_ms", "measured"),
        ("streaming_latency", "missing"),
    }


def test_skipped_probe_without_measurements_needs_no_attachment(lab, tmp_path, monkeypatch):
    manager, _, record, agent, result, files = _linked_report(lab, tmp_path, monkeypatch, outcome="failed")
    rid = record["request_id"]
    del files["diagnostics.json"]
    assert agent.check_report(rid, result, files) == []
    _post_report(manager, record, agent, result, files)
    assert record["report_valid"] is True
    manager.index.rebuild_from_store()
    assert manager.index.query({"request_id": rid, "measurement_status": "measured"})["count"] == 0


def test_wrong_source_stays_invalid_even_after_reindexing(lab, tmp_path, monkeypatch):
    manager, report, record, agent, result, files = _linked_report(lab, tmp_path, monkeypatch)
    rid = record["request_id"]
    assert agent.check_report(rid, result, files) == []
    attachment = files["diagnostics.json"]
    evidence = json.loads(attachment.read_text())
    for fields in (dict(requested=["repeat_variance"]), dict(diagnostics={}),
                   dict(source=dict(evidence["source"], question="Different question")),
                   dict(source=dict(evidence["source"], report_sha256="c" * 64))):
        attachment.write_text(json.dumps({**evidence, **fields}))
        assert any("sealed request" in e for e in agent.check_report(rid, result, files))

    _post_report(manager, record, agent, result, files)
    assert record["report_valid"] is False and "sealed request" in record["problems"][0]
    assert record["indexed_measurements"] == 0 and record["diagnosis_request"] is None
    manager.index.rebuild_from_store()
    assert manager.index.query({"request_id": rid})["count"] == 0
    assert manager.index.query({"request_id": report["request_id"]})["count"] > 0


def test_linked_measurements_must_match_one_probe_and_one_pointer(lab, tmp_path, monkeypatch):
    _, _, record, agent, result, files = _linked_report(lab, tmp_path, monkeypatch)
    rid = record["request_id"]
    attachment = files["measurement-record.json"]
    original = attachment.read_text()
    for change in ("wrong_pointer", "wrong_workload", "wrong_count", "duplicate", "shadow", "omitted", "overflow"):
        doc = json.loads(original)
        rows = doc["measurements"]
        row = next(r for r in rows if r["workload"] == "diagnostic:streaming_latency")
        if change == "wrong_pointer":
            row["report_pointer"] = "/body/results/0"
        elif change == "wrong_workload":
            row["workload"] = "short-2"
        elif change == "wrong_count":
            row["sample_count"] = 2
        elif change == "duplicate":
            rows.append(row)
        elif change == "shadow":
            rows.append(dict(row, measurement_status="missing", value=None, samples=None, sample_count=0))
        elif change == "omitted":
            rows.remove(row)
        else:
            # Both files agree but the claimed timing cannot be represented in the index.
            evidence = json.loads(files["diagnostics.json"].read_text())
            metric = evidence["diagnostics"]["streaming_latency"]["metrics"][row["original_metric"]]
            metric["value"] = row["value"] = 10 ** 400
            metric["samples"] = row["samples"] = [metric["value"]]
            files["diagnostics.json"].write_text(json.dumps(evidence))
        attachment.write_text(json.dumps(doc))
        assert any("diagnostics.json" in issue for issue in agent.check_report(rid, result, files)), change


def test_reindex_reads_only_accepted_report_files_and_rechecks_their_bytes(lab, tmp_path, monkeypatch):
    manager, source, record, agent, result, files = _linked_report(lab, tmp_path, monkeypatch)
    task, rid = record["task_id"], record["request_id"]
    assert agent.check_report(rid, result, files) == []
    _post_report(manager, record, agent, result, files)
    filters = {"request_id": rid, "workload": "diagnostic:streaming_latency"}
    original = manager.index.query(filters)
    assert original["count"] == 3
    with Store(manager.factory_home) as store:
        # A later answer can attach an unrelated file of the same name in this request.
        other = b'{"schema":"factory.lab-measurement-record/1","measurements":[]}'
        aid = f"{rid}:file:{hashlib.sha256(other).hexdigest()[:16]}:measurement-record.json"
        store.put_artifact(task, aid, other, "application/json", None)
        ref = next(f for f in record["files"] if f["name"] == "diagnostics.json")
        path = store.home / store.read_artifact(task, ref["artifact_id"])["location"]
    manager.index.rebuild_from_store()
    assert manager.index.query(filters)["measurements"] == original["measurements"]

    path.write_bytes(b"{}")
    assert manager.index.index_request(task, rid) == 0
    assert manager.index.query({"request_id": rid})["count"] == 0
    manager.index.rebuild_from_store()
    assert manager.index.query({"request_id": rid})["count"] == 0
    assert manager.index.query({"request_id": source["request_id"]})["count"] > 0
