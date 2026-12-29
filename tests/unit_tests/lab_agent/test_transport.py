"""Real IPv4-loopback client/server exchange with a fake workload and temporary storage."""

import http.client
import hashlib
import json
import secrets
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from deploy.lab_agent.offline_demo import FixtureBackend, setup
from jiuwenswarm.lab_agent.assets import digest
from jiuwenswarm.lab_agent.client import Client
from jiuwenswarm.lab_agent.evidence import manifest_digest
from jiuwenswarm.lab_agent.receiver import FixtureReceiver
from jiuwenswarm.lab_agent.service import verify_received_report
from jiuwenswarm.lab_agent.transport import ControlServer, MAX_BODY


class TransportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.backend = FixtureBackend()
        self.request, self.cfg, self.agent = setup(self.root, self.backend)
        self.attempt = self.request["attempt_id"]
        self.tokens = {role: secrets.token_hex(32) for role in ("reader", "control", "receipt")}
        self.server = ControlServer(0, self.agent, self.tokens)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_port
        self.control = Client(self.port, self.tokens["control"])
        self.reader = Client(self.port, self.tokens["reader"])
        self.receipt = Client(self.port, self.tokens["receipt"])
        self.base = "jobs/" + self.attempt

    def submit_error(self, request, status, code):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            headers = {"Authorization": "Bearer " + self.tokens["control"]}
            conn.request("POST", "/v1/jobs", json.dumps(request), headers)
            with conn.getresponse() as response:
                self.assertEqual(response.status, status)
                self.assertEqual(json.load(response)["code"], code)
                if status == 503:
                    self.assertGreater(int(response.getheader("Retry-After")), 0)
        finally:
            conn.close()

    def test_invalid_work_never_pins_or_enters_the_queue(self):
        for arms in ([], self.request["arms"] * 2, self.request["arms"] * 3):
            self.submit_error(dict(self.request, arms=arms), 400, "invalid_arm_count")
        self.submit_error(dict(self.request, runtime=[]), 400, "invalid_runtime_schema")
        case = self.request["cases"][0]
        case["config"]["max_tokens"] = 0
        self.cfg["grants"][self.request["authorization"]]["request_sha256"] = digest(self.request)
        self.submit_error(self.request, 400, "invalid_runtime_schema")
        self.assertEqual(self.agent.cache.pin_owners(), [])
        self.assertFalse(self.agent.once())
        self.assertEqual(self.backend.launches, 0)

    def test_queued_replay_and_conflicts_before_admission(self):
        initial = self.control.json("jobs", self.request)
        self.cfg["grants"].clear()
        self.agent.journal.quarantine("fixture")
        self.assertEqual(self.control.json("jobs", self.request), initial)
        changed = dict(self.request, package_sha256="f" * 64)
        for request in (
            changed,
            dict(changed, attempt_id="new", request_id="new"),
            dict(changed, attempt_id="new", idempotency_key="new"),
            dict(self.request, authorization="changed"),
        ):
            self.submit_error(request, 409, "idempotency_conflict")
        self.assertEqual(self.agent.cache.pin_owners(), [self.attempt])

    def test_three_distinct_jobs_replay_in_fifo_order_and_launch_once_each(self):
        requests = []
        grants = self.cfg["grants"]
        for i in (3, 1, 2):
            request = dict(
                self.request, attempt_id=f"attempt-{i}", request_id=f"request-{i}",
                idempotency_key=f"key-{i}", package_sha256=digest(i), authorization=f"grant-{i}",
            )
            grants[request["authorization"]] = {
                **grants[self.request["authorization"]], "request_sha256": digest(request),
            }
            requests.append(request)
            queued = self.control.json("jobs", request)
            self.assertEqual(queued["stage"], "queued")
            self.assertEqual(self.control.json("jobs", request), queued)
        for generation, request in enumerate(requests, 1):
            self.assertTrue(self.agent.once())
            job = self.control.json("jobs", request)
            self.assertEqual(job["generation"], generation)
            self.assertEqual(job["execution_outcome"], "completed")
        self.assertFalse(self.agent.once())
        self.assertEqual(self.backend.launches, 3)

    def test_transient_host_is_retryable_and_does_not_own_assets(self):
        with patch.object(self.server.slots, "acquire", return_value=False):
            self.submit_error(self.request, 503, "target_busy")
        self.agent.stopping.set()
        self.submit_error(self.request, 503, "target_busy")
        self.agent.stopping.clear()
        with patch.object(self.backend, "doctor", return_value={"ready": False}):
            self.submit_error(self.request, 503, "preflight_unready")
        with patch.object(self.backend, "catalog", side_effect=TimeoutError):
            self.submit_error(self.request, 503, "preflight_unready")
        self.agent.journal.quarantine("fixture")
        self.submit_error(self.request, 503, "target_quarantined")
        self.assertEqual(self.agent.cache.pin_owners(), [])
        with self.assertRaises(KeyError):
            self.agent.journal.get(self.attempt)

    def test_authentication_role_separation_and_malformed_requests(self):
        with self.assertRaisesRegex(ValueError, "401"):
            Client(self.port, secrets.token_hex(32)).json("capabilities")
        with self.assertRaisesRegex(ValueError, "403"):
            self.reader.json("jobs", self.request)
        with self.assertRaisesRegex(ValueError, "403"):
            self.control.json("capabilities")
        with self.assertRaisesRegex(ValueError, "403"):
            self.receipt.json(self.base + "/cancel", {})
        for body, headers, expected in [
            (b'{"v":1,"v":2}', {}, 400),
            (b'{"missing":', {}, 400),
            (b"{}", {"Content-Length": str(MAX_BODY + 1)}, 413),
        ]:
            with self.subTest(expected=expected):
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
                try:
                    conn.request(
                        "POST",
                        "/v1/jobs",
                        body,
                        {"Authorization": "Bearer " + self.tokens["control"], **headers},
                    )
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, expected)
                finally:
                    conn.close()
        with self.assertRaises(KeyError):
            self.agent.journal.get(self.attempt)

    def test_submit_disconnect_range_resume_receipt_and_replay(self):
        # Close the submitting TCP session immediately after dispatch, before reading the acceptance.
        raw = json.dumps(self.request).encode()
        headers = (
            f"POST /v1/jobs HTTP/1.0\r\nContent-Length: {len(raw)}\r\n"
            f"Authorization: Bearer {self.tokens['control']}\r\n\r\n"
        ).encode()
        with socket.create_connection(("127.0.0.1", self.port), timeout=2) as channel:
            channel.sendall(headers + raw)
        deadline = time.monotonic() + 2
        while True:
            try:
                self.agent.journal.get(self.attempt)
                break
            except KeyError:
                if time.monotonic() >= deadline:
                    self.fail("submission did not commit after disconnect")
                time.sleep(0.01)
        self.assertEqual(self.control.json("jobs", self.request)["attempt_id"], self.attempt)
        with self.assertRaisesRegex(ValueError, "409"):
            self.reader.json(self.base + "/manifest")
        self.assertTrue(self.agent.once())
        manifest = self.reader.json(self.base + "/manifest")
        meta = next(f for f in manifest["artifacts"] if f["name"] == "report.json")
        with self.reader.artifact(self.attempt, "report.json") as src:
            prefix = src.read(12)
        with self.reader.artifact(self.attempt, "report.json", offset=12) as src:
            self.assertEqual(src.status, 206)
            self.assertEqual(src.getheader("Content-Range"), f"bytes 12-{meta['size'] - 1}/{meta['size']}")
            body = prefix + src.read()
        self.assertEqual(json.loads(body)["attempt_id"], self.attempt)
        self.assertEqual(hashlib.sha256(body).hexdigest(), meta["sha256"])
        with self.assertRaisesRegex(ValueError, "HTTP 4"):
            self.reader.artifact(self.attempt, "../report.json")
        for requested in [str(meta["size"]) + "-", str(meta["size"] + 1) + "-", "4-2", "0-2,4-"]:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
            try:
                conn.request(
                    "GET",
                    "/v1/" + self.base + "/files/report.json",
                    headers={
                        "Authorization": "Bearer " + self.tokens["reader"],
                        "Range": "bytes=" + requested,
                    },
                )
                with conn.getresponse() as response:
                    self.assertEqual(response.status, 416)
                    self.assertEqual(response.getheader("Content-Range"), f"bytes */{meta['size']}")
            finally:
                conn.close()
        receiver = FixtureReceiver(self.root / "receiver")
        ack = receiver.receive(
            self.attempt,
            manifest,
            self.reader.artifact,
            verify_report=lambda report: verify_received_report(
                self.request, report, manifest, receiver.objects
            ),
        )
        self.assertEqual(ack["manifest_sha256"], manifest_digest(manifest))
        for mutation in [dict(ack, attempt_id="other"), dict(ack, manifest_sha256="0" * 64)]:
            with self.assertRaisesRegex(ValueError, "400"):
                self.receipt.json(self.base + "/ack", mutation)
        with self.assertRaisesRegex(ValueError, "403"):
            self.control.json(self.base + "/ack", ack)
        self.receipt.json(self.base + "/ack", ack)
        replay = self.receipt.json(self.base + "/ack", ack)
        self.assertEqual(replay["receipt_sha256"], ack["receipt_sha256"])
        receiver.mark_delivered(ack)
        self.assertEqual(receiver.pending_acks(), [])
        summary = self.reader.json(self.base + "/transfers")
        self.assertEqual(summary["receipt_sha256"], ack["receipt_sha256"])
        self.assertIsNotNone(summary["acknowledged_at"])
        row = next(r for r in summary["artifacts"] if r["name"] == "report.json")
        self.assertEqual(row["connections"], 3)
        self.assertEqual(row["max_written_end"], meta["size"])
        self.assertGreaterEqual(row["socket_bytes"], 2 * meta["size"] - 12)
        self.assertFalse(self.agent.once())
        self.assertEqual(self.backend.launches, 1)

    def test_event_ack_cannot_skip_unoffered_page_and_cancel_returns_durable_report(self):
        self.control.json("jobs", self.request)
        with self.assertRaisesRegex(ValueError, "400"):
            self.receipt.json(self.base + "/ack-events", {"seq": 7})
        self.control.json(self.base + "/cancel", {})
        self.assertTrue(self.agent.once())
        page = self.reader.json(self.base + "/events")
        seqs = [r["seq"] for r in page["events"]]
        self.assertEqual(seqs, list(range(1, len(seqs) + 1)))
        self.receipt.json(self.base + "/ack-events", {"seq": seqs[-1]})
        self.assertEqual(self.reader.json(self.base + "/events?after=" + str(seqs[-1])), {"events": []})
        self.assertEqual(self.reader.json(self.base)["execution_outcome"], "cancelled")
        self.assertEqual(self.backend.launches, 0)

    def test_receipt_verifies_large_sealed_report_and_replays_after_retirement(self):
        self.control.json("jobs", self.request)
        journal = self.agent.journal
        journal.next_job()
        report = dict(
            schema="spark-agent.report/1",
            attempt_id=self.attempt,
            report_validity="valid",
            detail="X" * MAX_BODY,
        )
        manifest = self.agent.evidence.seal(self.attempt, report, max_bytes=2 * MAX_BODY)
        digest = manifest_digest(manifest)
        journal.seal(self.attempt, digest, "partial", "clean", True, validity="valid")
        ack = dict(
            schema="spark-agent.ack/1",
            attempt_id=self.attempt,
            manifest_sha256=digest,
            receipt_sha256="1" * 64,
        )
        path = self.agent.evidence.root / self.attempt / "report.json"
        content = path.read_bytes()
        path.chmod(0o600)
        path.write_bytes(content.replace(b"XXX", b"xXX", 1))
        with self.assertRaisesRegex(ValueError, "no longer matches seal"):
            self.receipt.json(self.base + "/ack", ack)
        self.assertIsNone(journal.get(self.attempt)["receipt_sha256"])
        path.write_bytes(content)
        self.receipt.json(self.base + "/ack", ack)
        self.agent.evidence.retire(journal, self.attempt)
        replay = self.receipt.json(self.base + "/ack", ack)
        self.assertEqual(replay["transfer_state"], "retired")
