"""Four-layer Cockpit UX audit for a built SPA or the observed Bluezone deployment.

Set UX_AUDIT_DIR to keep offline artifacts outside pytest's temporary directory.
BLUEZONE_LIVE=1 writes its evidence to the sprint's live audit directory.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from time import monotonic
from urllib.parse import urlsplit

import pytest

from ux_harness import UxAudit, Human, above_fold

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "jiuwenswarm/channels/web/frontend/dist"
OFFLINE_ORIGIN = "http://cockpit.test"
OFFLINE_TRACK_B = "http://cockpit.test:18400"
LIVE_ORIGIN = "http://100.95.174.50:19210"
LIVE_OUTPUT = Path("/home/tcpuser01/studio-runs/tdd-sprint-2026-12-14/ux-audit-live")
RUNS = "/api/factory/cockpit/continuous-runs"
PROMPT = "Improve text generation speed while keeping the same answers."
VIEWPORTS = {"desktop": (1440, 900), "laptop": (1280, 800)}
READ_METHODS = {"GET", "HEAD", "OPTIONS"}


@pytest.fixture(scope="module")
def browser():
    playwright = pytest.importorskip("playwright.sync_api")
    if not hasattr(playwright.BrowserContext, "route_web_socket"):
        pytest.skip("Cockpit UX audits require Playwright 1.48+ for WebSocket interception")
    with playwright.sync_playwright() as runtime:
        if not Path(runtime.chromium.executable_path).is_file():
            pytest.skip("Install the Playwright Chromium browser to run the Cockpit UX audit")
        with runtime.chromium.launch() as browser:
            yield browser


@pytest.fixture
def cockpit_client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from deploy.factory.cockpit_tailnet_server import create_cockpit_app
    from jiuwenswarm.factory.cockpit_adapters import ContinuousRunController, LabBridgeAdapter, RsiBridgeAdapter

    wave = tmp_path / "fixture-wave"
    wave.mkdir()
    (wave / "wave-handoff.json").write_text(json.dumps({
        "campaign_id": wave.name, "target_profile": "bluezone-sm89", "model": "Granite-4.0-H-Tiny", "deliveries": [{}],
    }))
    (wave / "fixture-leaderboard.json").write_text(json.dumps({
        "results": [{
            "id": "fixture-candidate", "quant": "Q2_K", "fresh_decode_mean": 314.1,
            "stage1_ok": True, "parity_vs_quant_stock": True, "client_ttft_ms": 93.0,
        }],
    }))
    for key in tuple(os.environ):
        if key.startswith(("FACTORY_", "RSI_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(LabBridgeAdapter, "collect", lambda *args, **kwargs: {
        "status": "live", "source": "UX fixture", "summary": {}, "requests": [],
    })
    monkeypatch.setattr(RsiBridgeAdapter, "get_status", lambda _: {
        "status": "live", "source": "UX fixture", "summary": {}, "diagnoses": [],
        "report_handoffs": [],
    })
    monkeypatch.setattr(ContinuousRunController, "status", lambda _: {
        "active_campaign_id": None,
        "campaigns": [{
            "campaign_id": "ux-previous-run", "status": "completed",
            "current_iteration": 1, "iterations_k": 1, "deliveries_per_run": 1,
            "completed_iterations": 1, "stop_after_current": False, "iterations": [], "updated_at": 1,
        }],
    })
    # Register the setting with monkeypatch even if it was absent before the app adds its wave root.
    monkeypatch.setenv("FACTORY_EXTRA_SCHEDULER_HOMES", "")
    app = create_cockpit_app(dist_dir=DIST, extra_stores=[tmp_path])
    with TestClient(app, base_url=OFFLINE_ORIGIN) as client:
        yield client


class OfflineCockpit:
    def __init__(self, client):
        self.client = client
        self.submissions = []
        self.rejection = None
        self.pending_run = None

    def route(self, route):
        request = route.request
        url = urlsplit(request.url)
        if request.url == f"{OFFLINE_ORIGIN}{RUNS}" and request.method == "POST":
            data = request.post_data_json
            self.submissions.append(data)
            if self.rejection:
                status, detail = self.rejection
                route.fulfill(status=status, json={"detail": detail})
            else:
                self.pending_run = route
        elif request.method == "GET" and request.url == f"{OFFLINE_TRACK_B}/api/v1/runs":
            route.fulfill(json={"runs": []}, headers={"access-control-allow-origin": OFFLINE_ORIGIN})
        elif request.method == "GET" and request.url == f"{OFFLINE_TRACK_B}/api/v1/target/preflight":
            route.fulfill(json={
                "reachable": True, "target_id": "ux-fixture", "display_name": "UX fixture", "staged_models": [],
            }, headers={"access-control-allow-origin": OFFLINE_ORIGIN})
        elif request.url.startswith(f"{OFFLINE_ORIGIN}/") and request.method in READ_METHODS:
            response = self.client.request(request.method, url.path + (f"?{url.query}" if url.query else ""))
            route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)
        else:
            route.abort()

    def accept_run(self):
        assert self.pending_run is not None, "The launcher showed progress without submitting"
        self.pending_run.fulfill(status=200, json={
            **self.submissions[-1], "campaign_id": "ux-fixture-run", "current_iteration": 1,
            "status": "running", "stop_after_current": False,
            "completed_iterations": 0, "iterations": [], "updated_at": 2,
        })
        self.pending_run = None


def test_cockpit_ux(request, browser, tmp_path):
    from playwright.sync_api import expect

    live = os.environ.get("BLUEZONE_LIVE") == "1"
    if not live and not (DIST / "index.html").is_file():
        pytest.skip("Build the Cockpit SPA in jiuwenswarm/channels/web/frontend first")

    origin = LIVE_ORIGIN if live else OFFLINE_ORIGIN
    output = LIVE_OUTPUT if live else Path(os.environ.get("UX_AUDIT_DIR", str(tmp_path / "ux-audit")))
    client = None if live else request.getfixturevalue("cockpit_client")
    audit = UxAudit(output, origin, live=live)
    started = monotonic()
    try:
        for viewport, (width, height) in VIEWPORTS.items():
            with browser.new_context(
                viewport={"width": width, "height": height}, service_workers="block",
            ) as context:
                backend = OfflineCockpit(client) if client else None

                def guard(route):
                    if route.request.method in READ_METHODS:
                        route.continue_()
                    else:
                        audit.blocked_writes.append(f"{route.request.method} {route.request.url}")
                        route.abort()

                context.route("**/*", guard if live else backend.route)
                context.route_web_socket("**/*", audit.blocked_websocket)
                page = context.new_page()
                page.set_default_timeout(3000)
                human = Human(page)
                nav = Human(human.role("navigation", "3-Loop Cockpit Navigation"))
                audit.attach(page, viewport)
                landing_cta = human.role("button", "Start a run")
                factory = nav.role("button", "Software Factory")

                def land():
                    launch = monotonic()
                    page.goto(f"{origin}/?view=cockpit", wait_until="domcontentloaded", timeout=4500)
                    brand = human.text("Software Factory Lab RSI Cockpit")
                    velocity = human.role("button", re.compile(r"^VERIFIED VELOCITY", re.I))
                    waves = human.role("button", re.compile(r"^ROOFLINE.*\b[1-9]\d* C.?D.?R waves?", re.I))
                    guardrail = human.role("button", re.compile(r"^HARDWARE GUARD", re.I))
                    for item in (brand, velocity, waves, guardrail, factory):
                        expect(item).to_be_visible(timeout=3000)
                        assert above_fold(item, width, height), f"Landing content must fit above the fold: {item}"
                    assert re.search(r"\d+(?:\.\d+)? tok/s", waves.inner_text())
                    if not live:
                        assert above_fold(landing_cta, width, height), "Run launcher must fit above the fold"
                    elapsed = monotonic() - launch
                    audit.timings[f"{viewport}/landing"] = round(elapsed, 3)
                    assert elapsed < 5, f"Landing ready in {elapsed:.2f}s (limit 5s)"

                audit.run(page, viewport, "landing", land, cta=landing_cta)

                def inspect():
                    nav.role("button", re.compile(r"^Live Benchmarking")).click()
                    expect(human.text(re.compile(r"^Roofline Coordinates"))).to_be_visible(timeout=3000)
                    expect(human.text(re.compile(r"^\d+(?:\.\d+)? tok/s \(")).first).to_be_visible(timeout=2500)
                    expect(human.text(re.compile(r"lower is better · floor \d+ ms"))).to_be_visible(timeout=2500)

                audit.run(page, viewport, "benchmark", inspect, reject_raw_json=True)

                def wave_detail():
                    detail = human.text(re.compile(r"^Wave Detail:"))
                    detail.scroll_into_view_if_needed()
                    throughput = human.role("columnheader", "Fresh Decode")
                    expect(throughput).to_be_visible(timeout=2500)
                    expect(human.role("columnheader", "Stage 1 & Parity")).to_be_visible(timeout=2500)

                audit.run(page, viewport, "wave-detail", wave_detail, reject_raw_json=True)
                if viewport == "desktop":
                    audit.notes.append("Kernel profiles have no dedicated Cockpit view in this build.")

                prompt = human.role("textbox", "Plain-English Optimization Prompt")
                launch_run = human.role("button", re.compile(r"^Start Continuous Run"))
                stop_run = human.role("button", "Stop After Current Run")

                def prepare():
                    nav.role("button", "Overview").click()
                    if landing_cta.count():
                        landing_cta.click()
                    else:
                        factory.click()
                        human.role("button", "1. Intent (Contract)").click()
                    prompt.fill(PROMPT)
                    expect(prompt).to_have_value(PROMPT)
                    if live and launch_run.is_disabled():
                        expect(stop_run).to_be_visible()
                    else:
                        expect(launch_run).to_be_enabled()

                audit.run(page, viewport, "launcher", prepare, cta=launch_run, reject_raw_json=not live)

                def recover():
                    if live and launch_run.is_disabled():
                        pytest.skip("An active live campaign disables validation")
                    prompt.fill("")
                    launch_run.click()
                    expect(human.text("Enter a plain-English optimization prompt first.")).to_be_visible()
                    if backend:
                        assert not backend.submissions, "Empty input reached the mock backend"

                audit.run(page, viewport, "validation", recover, cta=launch_run)

                if backend:
                    for state, status, detail, guidance in (
                        ("authorization", 401, "Cockpit operator authentication required.", r"operator access.*sign in"),
                        ("read-only", 403, "This Cockpit is running in read-only mode.", r"read-only.*copy run request"),
                        ("java", 400, {"code": "planner_java_unavailable"}, r"FACTORY_JAVA.*Java 11"),
                        ("tlc", 400, {"code": "planner_tlc_unavailable"}, r"FACTORY_TLA2TOOLS.*tla2tools.jar"),
                        ("busy", 400, "Continuous run ux-active is already running; stop it before starting another.",
                         r"active.*try again"),
                    ):
                        def rejected():
                            backend.rejection = (status, detail)
                            prompt.fill(PROMPT)
                            with audit.expected_rejection(page, f"{origin}{RUNS}", status):
                                launch_run.click()
                                expect(human.text(re.compile(guidance, re.I))).to_be_visible()
                            assert backend.submissions[-1]["prompt"] == PROMPT

                        audit.run(page, viewport, state, rejected, cta=launch_run)

                    def submit():
                        backend.rejection = None
                        prompt.fill(PROMPT)
                        launch_run.click()
                        expect(human.role("status").filter(has_text="Submitting")).to_be_visible(timeout=1500)
                        expect(launch_run).to_be_disabled(timeout=1500)

                    audit.run(page, viewport, "submitting", submit, cta=launch_run, pending=True)

                    def act():
                        backend.accept_run()
                        expect(human.text(re.compile(r"^Continuous Run ux-fixture-run started:.*running"))).to_be_visible(timeout=1500)
                        expect(stop_run).to_be_enabled(timeout=1500)
                        stop_run.scroll_into_view_if_needed()
                        assert backend.submissions[-1]["prompt"] == PROMPT

                    audit.run(page, viewport, "running", act, cta=stop_run)
                else:
                    audit.notes.append(
                        f"{viewport}: verified prompt entry and launcher/active-run controls. "
                        "Valid submission and server rejection exercised only with the offline mock."
                    )
    finally:
        audit.timings["total"] = round(monotonic() - started, 3)
        if audit.timings["total"] >= 30:
            audit.failures.append("The audit exceeded its 30 second budget")
        if audit.blocked_writes:
            audit.failures.append("The live page attempted writes blocked by the audit")
        audit.write()

    assert not audit.failures, f"See {output / 'ux-audit-report.md'}\n" + "\n".join(audit.failures)


def test_harness_detects_browser_and_layout_regressions(browser, tmp_path):
    """Sentinels exercise the gate without depending on a broken Cockpit build."""
    audit = UxAudit(tmp_path, OFFLINE_ORIGIN, live=False)
    with browser.new_context(viewport={"width": 320, "height": 240}, service_workers="block") as context:
        context.route("**/*", lambda route: route.fulfill(status=503))
        context.route_web_socket("**/*", audit.blocked_websocket)
        page = context.new_page()
        audit.attach(page, "sentinel")

        def defects():
            page.set_content("""
                <main style="width: 500px">
                  <p role="alert">Unable to connect</p>
                  <p role="alert">Something went wrong</p>
                  <pre>{"internal_key": 1}</pre>
                  <div role="progressbar" style="width: 20px; height: 20px"></div>
                  <button style="position: absolute; left: 20px; width: 80px; height: 30px"></button>
                  <button style="position: absolute; left: 25px; width: 80px; height: 30px">Retry</button>
                </main>
                <script>setTimeout(() => { throw new Error('sentinel exception'); }, 0);</script>
            """, timeout=1500)
            page.evaluate("""() => {
                console.error('sentinel console error');
                new WebSocket('ws://cockpit.test/events');
            }""")
            with page.expect_response(f"{OFFLINE_ORIGIN}/probe", timeout=1500):
                page.evaluate("(url) => { void fetch(url).catch(() => {}); }", f"{OFFLINE_ORIGIN}/probe")

        audit.run(page, "sentinel", "regressions", defects, reject_raw_json=True)
        state = audit.states[0]
        assert state.journey == "pass", audit.failures
        assert state.layout["unnamed_controls"] == 1
        assert state.layout["horizontal_overflow"]
        assert state.layout["overlapping_controls"]
        assert "Raw JSON is visible without opening an artifact" in state.findings
        assert "2 simultaneous alert banners" in state.findings
        for expected in ("sentinel exception", "sentinel console error", "HTTP 503",
                         "Unexpected WebSocket", "Unable to connect", "persisted for over three seconds"):
            assert any(expected in issue for issue in state.health), state.health


@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_issue_281_audit_fixes(browser, cockpit_client, width, height):
    from playwright.sync_api import expect

    from jiuwenswarm.factory.cockpit_schema import build_live_benchmark_series

    if not (DIST / "index.html").is_file():
        pytest.skip("Build the Cockpit SPA in jiuwenswarm/channels/web/frontend first")

    snapshot_path = "/api/factory/cockpit/snapshot"
    snapshot = cockpit_client.get(snapshot_path).json()
    blocked_request = {
        "request_id": "blocked-fixture", "state": "blocked", "diagnosis_count": 1,
        "hardware": "Fixture GPU hardware identifiers and execution provenance " * 5,
    }
    snapshot["loops"]["lab"]["requests"] = [blocked_request]
    series = build_live_benchmark_series(deliveries=[
        {"delivery_id": "bluezone-fixture", "lab_state": "reported", "report_sha256": "a" * 64,
         "metrics": {"decode_tok_s": 291.23, "client_ttft_ms": 58.67}},
        {"delivery_id": "spark-fixture"},
    ])["series"]
    series[0].update(target_profile="bluezone-sm89", model="Granite-4.0-H-Tiny", generation_label="Bluezone fixture row")
    series[1].update(target_profile="spark-gb10", model="MiMo", generation_label="Spark fixture row")
    snapshot["live_benchmark"]["series"] = series
    studio_reads = {
        "/api/factory/intent/environment": {"ready": True},
        "/api/factory/intent/presets": {"presets": []},
        "/api/factory/intent/runs": {"runs": [], "busy": []},
    }
    backend = OfflineCockpit(cockpit_client)

    def serve(route):
        path = urlsplit(route.request.url).path
        if path == snapshot_path:
            route.fulfill(json=snapshot)
        elif path == "/api/factory/cockpit/lab/requests/blocked-fixture":
            route.fulfill(json={**blocked_request, "status": "live", "messages": [], "diagnoses": []})
        elif path in studio_reads:
            route.fulfill(json=studio_reads[path])
        else:
            backend.route(route)

    with browser.new_context(viewport={"width": width, "height": height}) as context:
        context.route("**/*", serve)
        page = context.new_page()
        console_errors = []
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.goto(f"{OFFLINE_ORIGIN}/?view=cockpit")
        nav = page.get_by_role("navigation", name="3-Loop Cockpit Navigation")
        expect(nav.get_by_role("button")).to_have_count(7)
        assert nav.evaluate("""nav => [...nav.querySelectorAll('button')].every(button => {
            const bounds = nav.getBoundingClientRect();
            const rect = button.getBoundingClientRect();
            return rect.left >= bounds.left && rect.right <= bounds.right &&
                   rect.top >= bounds.top && rect.bottom <= bounds.bottom;
        })""")

        page.get_by_test_id("cockpit-nav-benchmark").click()
        ledger = page.get_by_test_id("benchmark-ledger-table")
        scope = ledger.get_by_test_id("factory-runs-benchmark-ledger-scope")
        expect(scope).to_contain_text("BLUEZONE sm_89")
        expect(ledger).to_contain_text("Bluezone fixture row")
        expect(ledger).to_contain_text("291.2 tok/s")
        expect(ledger).to_contain_text("58.67 ms")
        expect(ledger).not_to_contain_text("Spark fixture row")
        page.get_by_role("button", name=re.compile("^SPARK GB10")).click()
        expect(scope).to_contain_text("SPARK GB10")
        expect(ledger).to_contain_text("Spark fixture row")
        expect(ledger).not_to_contain_text("Bluezone fixture row")

        page.get_by_test_id("factory-runs-benchmark-continuous-run").click()
        target = page.get_by_role("combobox", name="Target Profile", exact=True)
        objective = page.get_by_test_id("factory-runs-wave-intake-prompt")
        page.get_by_test_id("cdr-advanced-overrides-toggle").click()
        starting_point = page.get_by_label("Starting point")
        expect(target).to_have_value("spark-gb10")
        expect(objective).to_have_value(re.compile("MiMo.*spark-gb10"))
        expect(starting_point.locator("option")).to_have_count(1)
        target.select_option("bluezone-sm89")
        expect(objective).to_have_value(re.compile("Granite.*bluezone-sm89"))
        starting_point.select_option("fixture-wave:fixture-candidate")
        target.select_option("spark-gb10")
        expect(starting_point).to_have_value("")
        expect(starting_point.locator("option")).to_have_count(1)

        targets_url = f"{OFFLINE_ORIGIN}/api/factory/intent/targets"
        with page.expect_response(targets_url) as catalog:
            page.get_by_role("button", name="Classic View ↗").click()
        assert catalog.value.ok and catalog.value.json()["targets"]
        expect(page.get_by_text("Classic Studio Stage Inspector (intent)")).to_be_visible()
        assert not console_errors

        page.get_by_role("button", name="← Back to Cockpit View").click()
        page.get_by_role("button", name="2. Planner (TaskGraph)").click()
        topology_badge = page.locator(
            '[data-testid="factory-runs-planner-topology-empty"], [data-testid="factory-runs-planner-topology-live"]'
        ).first
        expect(topology_badge).to_be_visible()
        expect(page.locator("body")).not_to_contain_text(re.compile("prepare_env|pack_weights|Play Orchestration"))

        page.get_by_test_id("cockpit-nav-lab").click()
        blocked = page.get_by_role("button", name="Blocked/Failed (1)", exact=True)
        blocked.click()
        diagnosis = page.get_by_test_id("factory-runs-lab-diagnosis")
        diagnosis.focus()
        expect(diagnosis).to_be_in_viewport()
        diagnosis.press("Enter")
        expect(page.get_by_test_id("lab-request-detail-drawer")).to_be_visible()
        assert blocked.evaluate("""button => {
            const rect = button.getBoundingClientRect();
            return rect.left >= 0 && rect.right <= innerWidth;
        }""")


@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_issue_286_benchmark_and_campaign(browser, cockpit_client, width, height):
    from playwright.sync_api import expect

    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    upstream = cockpit_client.get("/api/factory/cockpit/snapshot").json()
    wave = upstream["cdr_waves"]["waves"][0]
    candidate = wave["candidates"][0]
    candidate.update(decode_tok_s=999.9, ttft_ms=99.9, vram_peak_mib=5158, is_pareto=True)
    wave["candidates"].extend([
        dict(candidate, id=f"history-{index}", decode_tok_s=298 + index, is_pareto=False)
        for index in range(32)
    ])
    wave.update(best_decode_tok_s=999.9, best_vram_mib=5158)
    upstream["cdr_waves"]["waves"].insert(0, dict(
        wave, wave_id="prior", label="prior", best_decode_tok_s=450, best_vram_mib=4700,
        candidates=[dict(candidate, id="prior-q4", quant="Q4_K_M", decode_tok_s=450, vram_peak_mib=4700)],
    ))
    active = {"campaign_id": "crun-012345abcdef", "status": "running", "current_iteration": 3,
              "iterations_k": 5, "phase": "Intent · Model", "iterations": [], "updated_at": 1}
    upstream["continuous_runs"] = {"active_campaign_id": active["campaign_id"], "campaigns": [active]}
    upstream["kernel_profile"] = {
        "schema": "factory.kernel-profile/1", "profiler_tier": "tier3a_nsys", "achieved_gbps": 412,
        "bottleneck_class": "memory_bw", "provenance": {"target_profile": "bluezone-sm89"},
        "top_kernels": [{"name": "mul_mat", "op_type": "MUL_MAT", "pct_of_decode": 60}],
        "recommended_cc_targets": [{"cc_id": "backend.build_quantized_matmul_kernel", "slot": "C_compute"}],
    }

    def serve(route):
        path = urlsplit(route.request.url).path
        if route.request.url.startswith(OFFLINE_TRACK_B):
            route.fulfill(json=[])
        elif path == "/api/factory/cockpit/snapshot":
            route.fulfill(json=upstream)
        else:
            response = cockpit_client.get(path)
            route.fulfill(status=response.status_code, body=response.content,
                          content_type=response.headers.get("content-type"))

    context.route("**/*", serve)
    try:
        page.goto(f"{OFFLINE_ORIGIN}/?view=cockpit")
        tile = page.get_by_test_id("factory-runs-active-campaign")
        expect(tile).to_contain_text("crun-012345abcdef")
        expect(tile).to_contain_text("Iter 3/5")
        expect(tile).to_contain_text("Intent · Model")
        tile.click()
        expect(page.get_by_test_id("continuous-run-progress-banner")).to_contain_text("crun-012345abcdef")
        page.get_by_role("button", name=re.compile(r"^Live Benchmarking")).click()
        expect(page.get_by_role("button", name="Running iter 3/5", exact=True)).to_have_count(2)
        gate = page.get_by_test_id("factory-runs-latency-memory-gate")
        expect(gate).to_contain_text("PASS ✓")
        expect(gate).to_contain_text("99.90 ms")
        expect(gate).to_contain_text("5,158")
        profile = page.get_by_test_id("factory-runs-kernel-profile")
        for value in ("tier3a_nsys", "412", "736", "MUL_MAT", "60.0%", "backend.build_quantized_matmul_kernel"):
            expect(profile).to_contain_text(value)
        expect(page.get_by_test_id("factory-runs-roofline-calibration")).to_contain_text("tier3a_nsys")
        expect(page.get_by_role("button", name="Q4_K_M", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name="Q2_K", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name="Smoke / Ref", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name=re.compile(r"^Track B x86")).first).to_be_visible()
        expect(page.get_by_role("button", name="IQ2_XS (2-bit)", exact=True)).to_have_count(0)

        for pane in ("throughput", "ttft"):
            chart = page.get_by_test_id(f"{pane}-roofline-pane")
            label = chart.get_by_test_id("factory-runs-roofline-callout")
            expect(label).to_be_visible()
            assert label.evaluate("""label => {
                const box = label.getBBox();
                const plot = label.ownerSVGElement.querySelector('[data-roofline-plot]').getBBox();
                const markers = label.ownerSVGElement.querySelectorAll('[data-roofline-marker]');
                return box.x >= plot.x && box.y >= plot.y &&
                    box.x + box.width <= plot.x + plot.width &&
                    box.y + box.height <= plot.y + plot.height &&
                    [...markers].every(marker => {
                        const dot = marker.getBBox();
                        return box.x + box.width <= dot.x || dot.x + dot.width <= box.x ||
                            box.y + box.height <= dot.y || dot.y + dot.height <= box.y;
                    });
            }""")
            expect(chart.locator('[data-roofline-marker][opacity="0.35"]').first).to_be_visible()

        # P2 #281: TTFT modeled floor label never collides with plotted markers
        ttft_floor_label = page.get_by_test_id("ttft-roofline-pane").get_by_test_id("ttft-floor-label")
        expect(ttft_floor_label).to_be_visible()
        assert ttft_floor_label.evaluate("""label => {
            const box = label.getBBox();
            const plot = label.ownerSVGElement.querySelector('[data-roofline-plot]').getBBox();
            const markers = label.ownerSVGElement.querySelectorAll('[data-roofline-marker]');
            return box.x >= plot.x && box.y >= plot.y &&
                box.x + box.width <= plot.x + plot.width &&
                box.y + box.height <= plot.y + plot.height &&
                [...markers].every(marker => {
                    const dot = marker.getBBox();
                    return box.x + box.width <= dot.x || dot.x + dot.width <= box.x ||
                        box.y + box.height <= dot.y || dot.y + dot.height <= box.y;
                });
        }""")

        expect(page.get_by_test_id("hill-climb-runs-table").get_by_text("5,158 MiB", exact=True)).to_be_visible()
        expect(page.get_by_test_id("factory-runs-hillclimb-memory-envelope")).to_have_attribute("d", re.compile(r"M .+ L "))
        page.get_by_role("button", name="Q4_K_M", exact=True).click()
        expect(page.get_by_test_id("throughput-roofline-pane").get_by_test_id("factory-runs-roofline-callout")).to_have_text(
            "450.00 tok/s (Q4_K_M)"
        )
        page.get_by_role("button", name=re.compile(r"SPARK GB10")).click()
        expect(page.get_by_role("button", name="IQ2_XS (2-bit)", exact=True).first).to_be_visible()
        expect(page.get_by_role("button", name="Q4_K_M", exact=True)).to_have_count(0)

        page.get_by_role("button", name="All Strata", exact=True).click()
        candidate["vram_peak_mib"] = 16377
        upstream["continuous_runs"]["active_campaign_id"] = None
        page.reload()
        expect(page.get_by_role("button", name="Start Continuous Run →", exact=True)).to_have_count(2)
        expect(gate).to_contain_text("FAIL")
        candidate["vram_peak_mib"] = None
        page.reload()
        expect(gate).to_contain_text("UNMEASURED")
    finally:
        context.close()


@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_issue_281_p2_cc_factory_inputs_and_track_b_demo_toast(browser, cockpit_client, width, height):
    from playwright.sync_api import expect

    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()

    def serve(route):
        path = urlsplit(route.request.url).path
        if route.request.url.startswith(OFFLINE_TRACK_B):
            route.fulfill(json={"runs": []} if path.endswith("/runs") else {"status": "ok"})
        else:
            response = cockpit_client.get(path)
            route.fulfill(
                status=response.status_code,
                body=response.content,
                content_type=response.headers.get("content-type"),
            )

    context.route("**/*", serve)
    try:
        # 1) CC Factory External-Repo Intake long inputs span full width without truncation at 1280px & 1440px
        page.goto(f"{OFFLINE_ORIGIN}/software-factory#factory/cockpit?loop=cc_factory&sub=ingest")
        locator_input = page.get_by_test_id("cc-ingest-locator")
        expect(locator_input).to_be_visible()
        for tid in ("cc-ingest-locator", "cc-ingest-revision", "cc-ingest-local-path", "cc-ingest-file"):
            box = page.get_by_test_id(tid).bounding_box()
            assert box is not None and box["width"] >= 420, f"{tid} too narrow at {width}px: {box}"
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth")

        # 2) Track B Launch Demo toast clearly identifies simulated offline demo preview
        page.goto(f"{OFFLINE_ORIGIN}/software-factory#factory/cockpit?loop=track_b")
        demo_btn = page.get_by_role("button", name=re.compile(r"Launch Demo", re.I)).first
        expect(demo_btn).to_be_visible()
        demo_btn.click()
        toast = page.locator(".ck-toast")
        expect(toast).to_contain_text("simulated Track B demo")
        expect(toast).not_to_contain_text("Launched Track B run")
    finally:
        context.close()


@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_issue_425_quant_kv_batch_progress_and_bridge_quota_banner(browser, cockpit_client, width, height):
    from playwright.sync_api import expect

    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    upstream = cockpit_client.get("/api/factory/cockpit/snapshot").json()
    posted_payloads: list[dict] = []

    campaign = {
        "schema": "factory.continuous-run/1",
        "campaign_id": "crun-425000abcdef",
        "prompt": "Optimize Granite 4.0 H Tiny decode throughput",
        "target_profile": "bluezone-sm89",
        "dimension_shape": "16x1x4",
        "iterations_k": 4,
        "deliveries_per_run": 16,
        "total_deliveries_budget": 64,
        "weight_quant": "Q4_K_M",
        "kv_cache": "f16",
        "carry_over_best": True,
        "initial_parent_winner": None,
        "status": "running",
        "phase": "Planner · Batch",
        "current_iteration": 1,
        "completed_iterations": 0,
        "stop_after_current": False,
        "created_at": 100,
        "created_at_iso": "2026-12-16T16:00:00Z",
        "updated_at": 120,
        "updated_at_iso": "2026-12-16T16:01:00Z",
        "iterations": [
            {"iteration": 1, "status": "running", "parent_winner": None, "resolved_parent_winner": None, "deliveries_budget": 16, "intent_id": None, "best_candidate_id": None, "best_decode_tok_s": None, "started_at": 100, "finished_at": None, "note": ""},
        ],
        "batch_progress": {
            "planning_batch_current": 7,
            "planning_batch_total": 16,
            "active_parallel_builders": 4,
            "build_completed": 3,
            "build_total": 16,
            "warm_build_cache_hits": 3,
            "tier1_completed": 5,
            "tier1_total": 16,
            "tier2_completed": 2,
            "tier2_total": 16,
            "stage_label": "Planning batch 7/16 · 4 active builders · 3 warm cache hits · Lab T1 5/16 · T2 2/16",
        },
        "bridge_diagnostic": {
            "code": "model_bridge_quota_depleted",
            "severity": "error",
            "endpoint": "http://127.0.0.1:18768",
            "failure_count": 3,
            "summary": "Local model bridge (:18768) reported workspace credit/quota depletion (provider_error:TURN_FAILED).",
            "guidance": "Replenish workspace credits or switch the active model route on :18768 (studio-route.env).",
            "raw_error": "provider_error:TURN_FAILED",
        },
    }
    upstream["continuous_runs"] = {"active_campaign_id": campaign["campaign_id"], "campaigns": [campaign]}

    def serve(route):
        path = urlsplit(route.request.url).path
        if route.request.url.startswith(OFFLINE_TRACK_B):
            route.fulfill(json={"runs": []} if path.endswith("/runs") else {"status": "ok"})
        elif path == RUNS and route.request.method == "POST":
            body = json.loads(route.request.post_data or "{}")
            posted_payloads.append(body)
            route.fulfill(json={**campaign, "weight_quant": body.get("weight_quant"), "kv_cache": body.get("kv_cache")})
        elif path == "/api/factory/cockpit/snapshot":
            route.fulfill(json=upstream)
        else:
            response = cockpit_client.get(path)
            route.fulfill(status=response.status_code, body=response.content, content_type=response.headers.get("content-type"))

    context.route("**/*", serve)
    try:
        page.goto(f"{OFFLINE_ORIGIN}/software-factory#factory/cockpit?loop=factory&sub=intent")
        # 1) Live batch/stage progress breakdown visible
        bp = page.get_by_test_id("continuous-run-batch-progress")
        expect(bp).to_be_visible()
        expect(bp).to_contain_text("Planning batch 7/16")
        expect(bp).to_contain_text("Active builders: 4")
        expect(bp).to_contain_text("Warm build cache hits: 3")
        expect(bp).to_contain_text("Lab Tier 1: 5/16")

        # 2) Model-bridge quota alert banner visible with actionable guidance
        banner = page.get_by_test_id("model-bridge-quota-banner")
        expect(banner).to_be_visible()
        expect(banner).to_contain_text("18768")
        expect(banner).to_contain_text("3× TURN_FAILED")
        expect(banner).to_contain_text("studio-route.env")

        # 3) Quant & KV selectors inside Advanced Overrides lock Q4_K_M + f16 on standard continuous-run submission
        page.get_by_test_id("cdr-advanced-overrides-toggle").click()
        page.get_by_test_id("cdr-weight-quant-select").select_option("Q4_K_M")
        page.get_by_test_id("cdr-kv-cache-select").select_option("f16")
        upstream["continuous_runs"]["active_campaign_id"] = None
        campaign["status"] = "completed"
        page.get_by_role("button", name=re.compile(r"Start Continuous Run", re.I)).first.click()
        assert posted_payloads and posted_payloads[-1]["weight_quant"] == "Q4_K_M"
        assert posted_payloads[-1]["kv_cache"] == "f16"
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth")
    finally:
        context.close()


@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_issue_430_cdr_heatmap_reveal_and_filter_funnel(browser, cockpit_client, width, height):
    """Issue #430: Scene 5 Predicted vs Actual C x (D x R) heatmap reveal & 3-stage filter funnel."""
    from playwright.sync_api import expect

    if not (DIST / "index.html").is_file():
        pytest.skip("Build the Cockpit SPA in jiuwenswarm/channels/web/frontend first")

    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    page_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))

    upstream = cockpit_client.get("/api/factory/cockpit/snapshot").json()
    wave_id = "wave-round-2-scene5"
    def _cand(cid, c, d, r, tok, sx):
        return {
            "id": cid, "quant": d, "source": "lab_report", "gpu": None,
            "target_profile": "bluezone-sm89", "model": "Granite-4.0-H-Tiny",
            "stack": {"C": c, "D": d, "R": r},
            "decode_tok_s": tok, "ttft_ms": 62.0, "vram_peak_mib": 3200.0, "speedup_x": sx,
            "ci95": None, "comparison_baseline": "stock-q4km", "comparison_text": f"{sx:.2f}x vs stock",
            "control": False, "evaluated": True, "parity": True, "stage1": True,
            "eligible": True, "is_pareto": cid == "cdr-01",
        }

    wave_summary = {
        "wave_id": wave_id,
        "label": "Round 2 · Granite SM89 CDR",
        "objective": "Optimize Granite-4.0-H-Tiny decode throughput on bluezone-sm89",
        "target_profile": "bluezone-sm89",
        "model": "Granite-4.0-H-Tiny",
        "dimension_shape": "4 × 4 × 4",
        "parent_winner": None,
        "disjoint": True,
        "tlc_passed": True,
        "updated_at": 1796900000,
        "updated_at_iso": "2026-12-16T12:00:00Z",
        "files": ["cdr-filter-report.json", "predicted-heatmap.json"],
        "stock_baseline_decode": 298.6,
        "best_candidate_id": "cdr-01",
        "best_quant": "Q4_K_M",
        "best_decode_tok_s": 496.8,
        "best_speedup_x": 1.664,
        "best_vram_mib": 3200.0,
        "evaluated_count": 3,
        "total_candidates": 3,
        "pruned_count": 1,
        "pruned_decisions": [],
        "candidates": [
            _cand("cdr-01", "c-gemv-v2", "Q4_K_M", "cuda_graph", 496.8, 1.664),
            _cand("cdr-02", "c-gemv-v2", "Q2_K", "cuda_graph", 462.1, 1.548),
            _cand("cdr-03", "stock", "Q4_K_M", "eager", 304.2, 1.019),
        ],
    }
    upstream["cdr_waves"] = {
        "active_profile": {"target_profile": "bluezone-sm89", "model": "Granite-4.0-H-Tiny", "source": "wave_receipt"},
        "waves": [wave_summary],
        "carryover_progression": [],
    }

    cdr_report = {
        "schema": "cdr_filter_report.v1",
        "source": "cdr_report",
        "wave_id": wave_id,
        "target_profile": "bluezone-sm89",
        "status": "completed",
        "deliveries_budget": 32,
        "dimension_shape": "4 × 4 × 4",
        "disjoint_globs_verified": True,
        "slots": [
            {"dimension": "C", "slot_id": "C_compute", "option_count": 2, "options": ["c-gemv-v2", "stock"]},
            {"dimension": "D", "slot_id": "D_data", "option_count": 2, "options": ["Q4_K_M", "Q2_K"]},
            {"dimension": "R", "slot_id": "R_runtime", "option_count": 2, "options": ["cuda_graph", "eager"]},
        ],
        "funnel": {
            "raw_total": 64,
            "rejected_traits": 16,
            "after_traits": 48,
            "rejected_ledger": 8,
            "rejected_memory": 4,
            "after_ledger": 36,
            "rejected_scorer": 4,
            "selected_top_k": 32,
            "unique_source_builds": 4,
            "rejection_samples": [
                {"combo_id": "cdr-rej-1", "stage": "trait_admissibility", "reason": "sm89_conflict", "choices": {"C_compute": "c-warp-v3", "D_data": "Q4_K_M", "R_runtime": "eager"}},
            ],
        },
        "heatmap": {
            "schema": "cdr_predicted_heatmap.v1",
            "wave_id": wave_id,
            "cells": [
                {"combo_id": "cdr-01", "choices": {"C_compute": "c-gemv-v2", "D_data": "Q4_K_M", "R_runtime": "cuda_graph"}, "predicted_tok_s": 485.0, "actual_tok_s": None, "parity": None, "status": "selected"},
                {"combo_id": "cdr-02", "choices": {"C_compute": "c-gemv-v2", "D_data": "Q2_K", "R_runtime": "cuda_graph"}, "predicted_tok_s": 470.0, "actual_tok_s": None, "parity": None, "status": "selected"},
                {"combo_id": "cdr-03", "choices": {"C_compute": "stock", "D_data": "Q4_K_M", "R_runtime": "eager"}, "predicted_tok_s": 310.0, "actual_tok_s": None, "parity": None, "status": "selected"},
            ],
        },
        "matrix": [
            {"combo_id": "cdr-01", "choices": {"C_compute": "c-gemv-v2", "D_data": "Q4_K_M", "R_runtime": "cuda_graph"}, "predicted_tok_s": 485.0, "actual_tok_s": 496.8, "speedup_x": 1.664, "parity": True, "status": "measured"},
            {"combo_id": "cdr-02", "choices": {"C_compute": "c-gemv-v2", "D_data": "Q2_K", "R_runtime": "cuda_graph"}, "predicted_tok_s": 470.0, "actual_tok_s": 462.1, "speedup_x": 1.548, "parity": True, "status": "measured"},
            {"combo_id": "cdr-03", "choices": {"C_compute": "stock", "D_data": "Q4_K_M", "R_runtime": "eager"}, "predicted_tok_s": 310.0, "actual_tok_s": 304.2, "speedup_x": 1.019, "parity": True, "status": "measured"},
        ],
        "effectiveness": {
            "measured_count": 3,
            "spearman_rho": 0.985,
            "mae_tok_s": 8.5,
            "top_3_hit": True,
            "unique_builds": 4,
            "delivered_combos": 32,
            "compile_dedup_ratio": 8.0,
            "filtered_out_combos": 32,
            "winner_combo_id": "cdr-01",
            "winner_actual_tok_s": 496.8,
        },
    }

    def serve(route):
        path = urlsplit(route.request.url).path
        if route.request.url.startswith(OFFLINE_TRACK_B):
            route.fulfill(json={"runs": []} if path.endswith("/runs") else {"status": "ok"})
        elif path == "/api/factory/cockpit/snapshot":
            route.fulfill(json=upstream)
        elif path == f"/api/factory/cockpit/waves/{wave_id}/cdr":
            route.fulfill(json=cdr_report)
        else:
            response = cockpit_client.get(path)
            route.fulfill(status=response.status_code, body=response.content, content_type=response.headers.get("content-type"))

    context.route("**/*", serve)
    try:
        page.goto(f"{OFFLINE_ORIGIN}/software-factory#factory/cockpit?loop=benchmark", wait_until="domcontentloaded")
        # 1) 3-stage pre-compile filter funnel counts
        expect(page.get_by_test_id("cdr-funnel-raw-count")).to_have_text("64")
        expect(page.get_by_test_id("cdr-funnel-traits-count")).to_have_text("48")
        expect(page.get_by_test_id("cdr-funnel-ledger-count")).to_have_text("36")
        expect(page.get_by_test_id("cdr-funnel-topk-count")).to_contain_text("32 / 32")

        # 2) Predicted vs Actual 2D heatmap grid & #1 verified winner highlight
        grid = page.get_by_test_id("cdr-heatmap-grid")
        expect(grid).to_be_visible()
        expect(grid).to_contain_text("C: c-gemv-v2")
        expect(grid).to_contain_text("D: Q4_K_M")
        winner_cell = page.get_by_test_id("cdr-heatmap-winner-cell")
        expect(winner_cell).to_be_visible()
        expect(winner_cell).to_contain_text("#1 WINNER")
        expect(winner_cell).to_contain_text("496.8")
        expect(winner_cell).to_contain_text("Pred: 485.0")

        # 3) Round N+1 baseline promotion indicator
        promo = page.get_by_test_id("cdr-round-promotion-badge")
        expect(promo).to_be_visible()
        expect(promo).to_contain_text("#1 VERIFIED WINNER")
        expect(promo).to_contain_text("cdr-01")
        expect(promo).to_contain_text("Promoted to Round 3 Baseline")

        # 4) Mode toggle works cleanly (Predicted -> Actual -> Split)
        page.get_by_test_id("cdr-heatmap-mode-predicted").click()
        expect(winner_cell).to_contain_text("485.0")
        page.get_by_test_id("cdr-heatmap-mode-actual").click()
        expect(winner_cell).to_contain_text("496.8")
        page.get_by_test_id("cdr-heatmap-mode-split").click()

        assert not page_errors, page_errors
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")
    finally:
        context.close()

@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_issue_442_dynamic_model_catalog_and_registration(browser, cockpit_client, width, height):
    """Issue #442: dynamic model & target discovery, UI GGUF registration, and zero-hardcode launch."""
    from playwright.sync_api import expect

    if not (DIST / "index.html").is_file():
        pytest.skip("Build the Cockpit SPA in jiuwenswarm/channels/web/frontend first")

    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    page_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))

    upstream = cockpit_client.get("/api/factory/cockpit/snapshot").json()
    posted_runs: list[dict] = []
    registered_payloads: list[dict] = []

    catalog_state = {
        "schema": "factory.model-catalog/1",
        "generated_at_iso": "2026-12-16T18:00:00Z",
        "targets": [
            {"target_profile": "bluezone-sm89", "label": "Bluezone sm_89 (2x RTX 4080 SUPER · 16 GiB/card)", "short_name": "BLUEZONE sm_89"},
            {"target_profile": "spark-gb10", "label": "DGX Spark GB10 (Blackwell · 108 GiB unified)", "short_name": "SPARK GB10"},
        ],
        "models": [
            {
                "model_id": "model/granite-4.0-h-tiny",
                "label": "IBM Granite-4.0-H-Tiny",
                "architecture": "hybrid-moe",
                "source": "pack_catalog",
                "vram_gb": 4.2,
                "compatible_targets": ["bluezone-sm89"],
                "packs": [
                    {"pack_id": "granite-q4-k-m", "label": "Granite Q4_K_M", "quant": "Q4_K_M", "target_profile": "bluezone-sm89", "compatible_targets": ["bluezone-sm89"], "vram_gb": 4.2, "verification_status": "local_gguf_verified", "staged_locally": True, "source": "local_gguf"},
                ],
            },
        ],
    }

    def serve(route):
        path = urlsplit(route.request.url).path
        if route.request.url.startswith(OFFLINE_TRACK_B):
            route.fulfill(json={"runs": []} if path.endswith("/runs") else {"status": "ok"})
        elif path == "/api/factory/cockpit/snapshot":
            route.fulfill(json=upstream)
        elif path == "/api/factory/cockpit/models":
            route.fulfill(json=catalog_state)
        elif path == "/api/factory/cockpit/models/register" and route.request.method == "POST":
            body = json.loads(route.request.post_data or "{}")
            registered_payloads.append(body)
            new_entry = {
                "model_id": "model/lfm2.5-24b-a2b",
                "pack_id": "lfm2.5-24b-a2b-q4_k_m",
                "label": body.get("label") or "LiquidAI LFM2.5-24B-A2B",
                "architecture": "hybrid-moe",
                "quant": body.get("quant") or "Q4_K_M",
                "vram_gb": 14.2,
                "gguf_inspection": {"is_moe": True, "architecture": "hybrid-moe", "size_gb": 12.6, "groups": {"routed_moe_experts": 64, "dense_ffn": 0, "sensitive_core": 28, "other": 2}},
            }
            catalog_state["models"].insert(0, {
                "model_id": new_entry["model_id"],
                "label": new_entry["label"],
                "architecture": "hybrid-moe",
                "source": "registered_gguf",
                "vram_gb": 14.2,
                "compatible_targets": ["bluezone-sm89"],
                "packs": [
                    {"pack_id": new_entry["pack_id"], "label": new_entry["label"], "quant": new_entry["quant"], "target_profile": "bluezone-sm89", "compatible_targets": ["bluezone-sm89"], "vram_gb": 14.2, "verification_status": "local_gguf_verified", "staged_locally": True, "source": "registered_gguf"},
                ],
            })
            route.fulfill(json={"ok": True, "entry": new_entry, "catalog": catalog_state})
        elif path == RUNS and route.request.method == "POST":
            body = json.loads(route.request.post_data or "{}")
            posted_runs.append(body)
            route.fulfill(json={
                "schema": "factory.continuous-run/1", "campaign_id": "crun-442000abcdef",
                "prompt": body.get("prompt", ""), "target_profile": body.get("target_profile", "bluezone-sm89"),
                "model_id": body.get("model_id"), "pack_id": body.get("pack_id"),
                "dimension_shape": body.get("dimension_shape", "4x2x4"), "iterations_k": 4,
                "deliveries_per_run": 16, "total_deliveries_budget": 64, "carry_over_best": True,
                "initial_parent_winner": None, "status": "running", "current_iteration": 1,
                "completed_iterations": 0, "stop_after_current": False, "created_at": 100,
                "created_at_iso": "2026-12-16T18:00:00Z", "updated_at": 120,
                "updated_at_iso": "2026-12-16T18:00:05Z", "iterations": [{"iteration": 1, "status": "running", "note": ""}],
            })
        else:
            response = cockpit_client.get(path)
            route.fulfill(status=response.status_code, body=response.content, content_type=response.headers.get("content-type"))

    context.route("**/*", serve)
    try:
        page.goto(f"{OFFLINE_ORIGIN}/software-factory#factory/cockpit?loop=factory&sub=intent", wait_until="domcontentloaded")
        model_select = page.get_by_test_id("cdr-model-select")
        expect(model_select).to_be_visible()
        expect(model_select).to_contain_text("IBM Granite-4.0-H-Tiny")

        # Register a new GGUF model via UI without code changes
        page.get_by_test_id("cdr-register-model-toggle").click()
        page.get_by_test_id("cdr-register-local-path-input").fill("/home/tcpuser01/models/LFM2.5-24B-A2B-Q4_K_M.gguf")
        page.get_by_test_id("cdr-register-label-input").fill("LiquidAI LFM2.5-24B-A2B")
        page.get_by_test_id("cdr-register-quant-input").fill("Q4_K_M")
        page.get_by_test_id("cdr-register-model-submit").click()

        status = page.get_by_test_id("cdr-register-model-status")
        expect(status).to_be_visible()
        expect(status).to_contain_text("LiquidAI LFM2.5-24B-A2B")
        expect(status).to_contain_text("hybrid-moe")
        expect(model_select).to_have_value("model/lfm2.5-24b-a2b")

        # Start continuous run and confirm model_id + pack_id propagated dynamically
        page.get_by_role("button", name=re.compile(r"Start Continuous Run", re.I)).first.click()
        assert registered_payloads and registered_payloads[-1]["local_path"].endswith("LFM2.5-24B-A2B-Q4_K_M.gguf")
        assert posted_runs and posted_runs[-1]["model_id"] == "model/lfm2.5-24b-a2b"
        assert posted_runs[-1]["pack_id"] == "lfm2.5-24b-a2b-q4_k_m"
        assert not page_errors, page_errors
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")
    finally:
        context.close()


@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_issue_448_cdr_truthfulness_funnel_and_launcher_ux(browser, cockpit_client, width, height):
    """Issue #448: #Patches, 1st/2nd/3rd Filter, Live vs Historical separation, and Delivery Size (N) UX."""
    from playwright.sync_api import expect

    if not (DIST / "index.html").is_file():
        pytest.skip("Build the Cockpit SPA in jiuwenswarm/channels/web/frontend first")

    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    page_errors: list[str] = []
    console_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    upstream = cockpit_client.get("/api/factory/cockpit/snapshot").json()
    hist_id = "run5-49-evolver"
    live_id = "cdr-wave2-lfm25-closedloop"

    def _cand(cid, c, d, r, tok, sx):
        return {
            "id": cid, "quant": d, "source": "lab_report", "gpu": None,
            "target_profile": "bluezone-sm89", "model": "Granite-4.0-H-Tiny",
            "stack": {"C": c, "D": d, "R": r},
            "decode_tok_s": tok, "ttft_ms": 60.0, "vram_peak_mib": 3200.0, "speedup_x": sx,
            "ci95": None, "comparison_baseline": "stock-q4km", "comparison_text": f"{sx:.2f}x",
            "control": False, "evaluated": True, "parity": True, "stage1": True,
            "eligible": True, "is_pareto": True,
        }

    upstream["cdr_waves"] = {
        "active_profile": {"target_profile": "bluezone-sm89", "model": "Granite-4.0-H-Tiny", "source": "wave_receipt"},
        "waves": [
            {
                "wave_id": hist_id, "status": "completed", "label": "run5-49-evolver (Historical)",
                "objective": "Historical Granite run", "target_profile": "bluezone-sm89", "model": "Granite-4.0-H-Tiny",
                "dimension_shape": "4 × 2 × 2", "parent_winner": None, "disjoint": True, "tlc_passed": True,
                "updated_at": 1796800000, "updated_at_iso": "2026-12-14T12:00:00Z", "files": [],
                "stock_baseline_decode": 298.6, "best_candidate_id": "hist-01", "best_quant": "Q4_K_M",
                "best_decode_tok_s": 440.0, "best_speedup_x": 1.47, "best_vram_mib": 3200.0,
                "evaluated_count": 1, "total_candidates": 1, "pruned_count": 0, "pruned_decisions": [],
                "candidates": [_cand("hist-01", "c-old", "Q4_K_M", "eager", 440.0, 1.47)],
            },
            {
                "wave_id": live_id, "status": "running", "label": "cdr-wave2-lfm25-closedloop",
                "objective": "Live LFM2.5 closed-loop CDR wave", "target_profile": "bluezone-sm89", "model": "LFM2.5-24B-A2B",
                "dimension_shape": "4 × 4 × 4", "parent_winner": None, "disjoint": True, "tlc_passed": True,
                "updated_at": 1796950000, "updated_at_iso": "2026-12-16T18:00:00Z", "files": ["cdr-filter-report.json"],
                "stock_baseline_decode": 298.6, "best_candidate_id": "cdr-01", "best_quant": "Q4_K_M",
                "best_decode_tok_s": 512.4, "best_speedup_x": 1.716, "best_vram_mib": 14100.0,
                "evaluated_count": 2, "total_candidates": 2, "pruned_count": 12, "pruned_decisions": [],
                "candidates": [_cand("cdr-01", "c-gemv-v2", "Q4_K_M", "cuda_graph", 512.4, 1.716)],
            },
        ],
        "carryover_progression": [],
    }

    def _cdr_payload(wid, status):
        return {
            "schema": "cdr_filter_report.v1", "source": "cdr_report", "wave_id": wid,
            "target_profile": "bluezone-sm89", "status": status, "deliveries_budget": 16,
            "dimension_shape": "4 × 4 × 4", "disjoint_globs_verified": True,
            "slots": [
                {"dimension": "C", "slot_id": "C_compute", "option_count": 4, "options": ["stock", "c-gemv-v2", "c-mmq-v1", "c-fused"]},
                {"dimension": "D", "slot_id": "D_data", "option_count": 2, "options": ["stock", "q3k-hybrid"]},
                {"dimension": "R", "slot_id": "R_runtime", "option_count": 2, "options": ["stock", "cuda_graph"]},
            ],
            "funnel": {
                "patch_count": 5, "raw_total": 64, "rejected_traits": 16, "after_traits": 48,
                "rejected_ledger": 12, "rejected_memory": 4, "after_ledger": 32,
                "rejected_scorer": 16, "selected_top_k": 16, "unique_source_builds": 4, "rejection_samples": [],
            },
            "matrix": [
                {"combo_id": "cdr-01", "choices": {"C_compute": "c-gemv-v2", "D_data": "q3k-hybrid", "R_runtime": "cuda_graph"}, "predicted_tok_s": 502.0, "actual_tok_s": 512.4, "parity": True, "status": "measured"},
            ],
            "effectiveness": {
                "measured_count": 1, "spearman_rho": 0.99, "mae_tok_s": 10.4, "top_3_hit": True,
                "unique_builds": 4, "delivered_combos": 16, "compile_dedup_ratio": 4.0, "filtered_out_combos": 48,
                "winner_combo_id": "cdr-01", "winner_actual_tok_s": 512.4,
            },
        }

    def serve(route):
        path = urlsplit(route.request.url).path
        if route.request.url.startswith(OFFLINE_TRACK_B):
            route.fulfill(json={"runs": []} if path.endswith("/runs") else {"status": "ok"})
        elif path == "/api/factory/cockpit/snapshot":
            route.fulfill(json=upstream)
        elif path == f"/api/factory/cockpit/waves/{live_id}/cdr":
            route.fulfill(json=_cdr_payload(live_id, "running"))
        elif path == f"/api/factory/cockpit/waves/{hist_id}/cdr":
            route.fulfill(json=_cdr_payload(hist_id, "completed"))
        else:
            response = cockpit_client.get(path)
            route.fulfill(status=response.status_code, body=response.content, content_type=response.headers.get("content-type"))

    context.route("**/*", serve)
    try:
        page.goto(f"{OFFLINE_ORIGIN}/software-factory#factory/cockpit?loop=benchmark", wait_until="domcontentloaded")
        # 1) Live wave selected by default & clearly badged as LIVE WAVE
        expect(page.get_by_test_id("cdr-wave-freshness-badge")).to_contain_text("LIVE WAVE")
        expect(page.get_by_test_id("cdr-funnel-patches-count")).to_have_text("5")
        expect(page.get_by_test_id("cdr-funnel-raw-count")).to_have_text("64")
        expect(page.get_by_test_id("cdr-funnel-traits-count")).to_have_text("48")
        expect(page.get_by_test_id("cdr-funnel-ledger-count")).to_have_text("32")
        expect(page.get_by_test_id("cdr-funnel-topk-count")).to_contain_text("16 / 16")
        expect(page.get_by_test_id("cdr-inspector-explainer")).to_contain_text("1st Filter")

        # 2) Switching to historical wave unmistakably surfaces HISTORICAL WAVE badge & separation banner
        page.get_by_test_id("cdr-inspector-wave-select").select_option(hist_id)
        expect(page.get_by_test_id("cdr-wave-freshness-badge")).to_contain_text("HISTORICAL WAVE")
        expect(page.get_by_test_id("cdr-historical-separation-banner")).to_contain_text(hist_id)

        # 3) Launcher Delivery Size (N) explainer visible & Advanced Overrides collapsed by default
        page.goto(f"{OFFLINE_ORIGIN}/software-factory#factory/cockpit?loop=factory&sub=intent", wait_until="domcontentloaded")
        expect(page.get_by_test_id("cdr-delivery-size-explainer")).to_be_visible()
        expect(page.get_by_test_id("cdr-delivery-size-explainer")).to_contain_text("1st Filter")
        expect(page.get_by_test_id("cdr-pack-select")).to_have_count(0)
        expect(page.get_by_test_id("cdr-weight-quant-select")).not_to_be_visible()
        expect(page.get_by_test_id("cdr-prompt-scope-hint")).to_be_visible()
        # Expand Advanced Overrides -> Starting point populated with Bluezone winners & conflict warning works
        page.get_by_test_id("cdr-advanced-overrides-toggle").click()
        expect(page.get_by_test_id("cdr-weight-quant-select")).to_be_visible()
        expect(page.get_by_test_id("factory-runs-wave-intake-starting-point")).to_contain_text(hist_id)
        page.get_by_test_id("factory-runs-wave-intake-prompt").fill("Keep weights at Q4_K_M and exact greedy parity.")
        page.get_by_test_id("cdr-weight-quant-select").select_option("Q2_K")
        expect(page.get_by_test_id("cdr-override-conflict-warning")).to_be_visible()
        assert not page_errors and not console_errors, (page_errors, console_errors)
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")
    finally:
        context.close()


@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_issue_453_truthful_taskgraph_contract_and_human_labels(browser, cockpit_client, width, height):
    from playwright.sync_api import expect

    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    page_errors, console_errors = [], []
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    upstream = cockpit_client.get("/api/factory/cockpit/snapshot").json()
    upstream["loops"]["factory"]["active_graph"] = {
        "source": "planner_handoff",
        "plan_id": "gui-wave-crun-04db60dd2349-iter1-batch2-plan-20261216T102416Z-ea5af8",
        "task_id": "gui-wave-crun-04db60dd2349-iter1-batch2",
        "intent_run_id": "intent-20261216T102000Z-abc123",
        "schema": "factory.taskgraph/1",
        "tlc_verified": True,
        "node_count": 3,
        "nodes": [
            {"node_id": "inspect_engine", "kind": "inspect", "title": "Inventory llama.cpp checkout", "state": "done", "depends_on": []},
            {"node_id": "integrate_moe", "kind": "integrate", "title": "Fuse MoE expert GEMV", "state": "proposed", "depends_on": ["inspect_engine"]},
            {"node_id": "deliver_1", "kind": "deliver", "title": "Deliver sealed candidate", "state": "proposed", "depends_on": ["integrate_moe"]},
        ],
    }
    upstream["loops"]["factory"]["active_contract"] = {
        "source": "planner_handoff",
        "intent_id": "gui-wave-crun-04db60dd2349-iter1-batch2",
        "task_id": "gui-wave-crun-04db60dd2349-iter1-batch2",
        "wave_id": None,
        "filename": "task_input.yaml",
        "schema": "intent.contract/2",
        "content": "schema: intent.contract/2\ncontract: {id: gui-wave-crun-04db60dd2349-iter1-batch2, state: accepted}\n",
        "files": [
            {"name": "task_input.yaml", "role": "intent.contract/2", "size_bytes": 2048},
            {"name": "graph.json", "role": "factory.taskgraph/1", "size_bytes": 4096},
        ],
    }

    def serve(route):
        path = urlsplit(route.request.url).path
        if route.request.url.startswith(OFFLINE_TRACK_B):
            route.fulfill(json={"runs": []} if path.endswith("/runs") else {"status": "ok"})
        elif path == "/api/factory/cockpit/snapshot":
            route.fulfill(json=upstream)
        else:
            response = cockpit_client.get(path)
            route.fulfill(status=response.status_code, body=response.content, content_type=response.headers.get("content-type"))

    context.route("**/*", serve)
    try:
        page.goto(f"{OFFLINE_ORIGIN}/software-factory#factory/cockpit?loop=factory&sub=summary", wait_until="domcontentloaded")
        expect(page.get_by_test_id("factory-runs-compiled-taskgraph-svg")).to_be_visible()
        expect(page.get_by_test_id("taskgraph-node-inspect_engine")).to_be_visible()
        expect(page.get_by_test_id("taskgraph-node-integrate_moe")).to_be_visible()
        expect(page.get_by_test_id("taskgraph-node-deliver_1")).to_be_visible()
        expect(page.get_by_test_id("summary-planner-play-btn")).to_have_count(0)
        expect(page.locator("body")).not_to_contain_text(re.compile("prepare_env|pack_weights|Play Orchestration|PlannerDemoPlayer"))

        page.get_by_role("button", name="2. Planner (TaskGraph)").click()
        expect(page.get_by_test_id("planner-orchestration-play-btn")).to_have_count(0)
        expect(page.get_by_test_id("factory-runs-planner-topology-live")).to_contain_text("3 nodes")
        page.get_by_test_id("taskgraph-node-integrate_moe").click()
        expect(page.get_by_test_id("taskgraph-node-inspector")).to_contain_text("Fuse MoE expert GEMV")
        expect(page.get_by_test_id("cockpit-factory-planner")).to_contain_text("Iter 1 · Batch 2")

        page.get_by_role("button", name="1. Intent (Contract)").click()
        expect(page.get_by_test_id("factory-intent-contract-preview")).to_contain_text("gui-wave-crun-04db60dd2349-iter1-batch2")
        expect(page.get_by_test_id("factory-intent-workspace-files")).to_contain_text("task_input.yaml")
        expect(page.get_by_test_id("factory-intent-workspace-files")).not_to_contain_text("spark-target-spec.md")
        expect(page.get_by_test_id("factory-intent-workspace-files")).not_to_contain_text("bluezone-sm89-target-spec.md")
        assert not page_errors and not console_errors, (page_errors, console_errors)
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")
    finally:
        context.close()


@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_issue_459_clean_checkout_all_tabs_zero_errors(browser, cockpit_client, width, height):
    from playwright.sync_api import expect

    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    page_errors, console_errors, bad_responses, track_b_hits = [], [], [], []
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    empty_snap = cockpit_client.get("/api/factory/cockpit/snapshot").json()
    empty_snap["cdr_waves"] = {"waves": [], "carryover_progression": [], "active_profile": None}
    empty_snap["live_benchmark"]["series"] = []
    empty_snap["deliveries"] = []
    empty_snap["loops"]["factory"]["intents"] = []
    empty_snap["loops"]["factory"]["plans"] = []
    empty_snap["loops"]["factory"]["scheduler_runs"] = []
    empty_snap["loops"]["factory"]["active_graph"] = None
    empty_snap["loops"]["factory"]["active_contract"] = None
    empty_snap["continuous_runs"] = {
        "active_campaign_id": None,
        "blocker": {"code": "reviewer_model_missing", "message": "Set FACTORY_REVIEW_MODEL (gpt-6.2-sol on Bluezone)."},
        "campaigns": [],
    }

    def serve(route):
        url = route.request.url
        path = urlsplit(url).path
        if url.startswith(OFFLINE_TRACK_B):
            track_b_hits.append(url)
            route.abort("connectionrefused")
            return
        if path == "/api/factory/cockpit/snapshot":
            route.fulfill(json=empty_snap)
            return
        response = cockpit_client.get(path)
        if response.status_code >= 400:
            bad_responses.append((response.status_code, path))
        route.fulfill(status=response.status_code, body=response.content, content_type=response.headers.get("content-type"))

    context.route("**/*", serve)
    try:
        page.goto(f"{OFFLINE_ORIGIN}/?view=cockpit", wait_until="domcontentloaded")
        for nav_id in ("cockpit-nav-overview", "cockpit-nav-benchmark", "cockpit-nav-factory", "cockpit-nav-lab", "cockpit-nav-cc_factory"):
            page.get_by_test_id(nav_id).click()
            assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1"), nav_id

        page.get_by_test_id("cockpit-nav-factory").click()
        expect(page.get_by_test_id("factory-runs-planner-topology-empty")).to_be_visible()
        page.get_by_role("button", name="1. Intent (Contract)").click()
        expect(page.get_by_role("combobox", name="Target Profile", exact=True)).to_have_value("bluezone-sm89")
        expect(page.get_by_test_id("factory-runs-launch-blocker")).to_contain_text("FACTORY_REVIEW_MODEL")
        expect(page.get_by_test_id("factory-runs-continuous-run-submit")).to_be_disabled()
        expect(page.get_by_test_id("factory-intent-contract-empty")).to_be_visible()
        expect(page.get_by_test_id("factory-intent-files-empty")).to_be_visible()
        page.get_by_role("button", name="2. Planner (TaskGraph)").click()
        expect(page.get_by_test_id("factory-runs-planner-topology-empty")).to_be_visible()
        page.get_by_role("button", name="3. Scheduler (Build & Seal)").click()
        expect(page.get_by_test_id("cockpit-factory-scheduler")).to_be_visible()

        assert not track_b_hits, f"Unexpected Track B polling outside track_b tab: {track_b_hits}"
        assert not bad_responses, bad_responses
        assert not page_errors and not console_errors, (page_errors, console_errors)
    finally:
        context.close()


@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_issue_471_connect_lab_modal_and_default_model_ordering(browser, cockpit_client, width, height):
    from playwright.sync_api import expect

    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    page_errors, console_errors = [], []
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    saved_calls = []

    def serve(route):
        req = route.request
        path = urlsplit(req.url).path
        if req.url.startswith(OFFLINE_TRACK_B):
            route.fulfill(json={"runs": []})
            return
        if path == "/api/factory/cockpit/models":
            # Deliberately put 350m BEFORE Granite-4.0-H-Tiny to prove UI + sorting fixes default selection
            route.fulfill(json={
                "schema": "factory.model-catalog/1",
                "targets": [{"target_profile": "bluezone-sm89", "label": "Bluezone sm_89"}],
                "models": [
                    {
                        "model_id": "model/granite-4.0-h-350m",
                        "label": "Granite 4.0 H 350m",
                        "architecture": "hybrid",
                        "source": "local_gguf",
                        "compatible_targets": ["bluezone-sm89"],
                        "packs": [{"pack_id": "granite-350m", "label": "granite-350m.gguf", "quant": "Q4_K_M", "target_profile": "bluezone-sm89", "compatible_targets": ["bluezone-sm89"], "size_gb": 0.21, "vram_gb": 0.23, "staged_locally": True, "source": "local_gguf"}],
                    },
                    {
                        "model_id": "model/granite-4.0-h-tiny",
                        "label": "IBM Granite-4.0-H-Tiny",
                        "architecture": "hybrid-moe",
                        "source": "pack_catalog",
                        "compatible_targets": ["bluezone-sm89"],
                        "packs": [{"pack_id": "granite-tiny-q4", "label": "granite-tiny.gguf", "quant": "Q4_K_M", "target_profile": "bluezone-sm89", "compatible_targets": ["bluezone-sm89"], "size_gb": 4.05, "vram_gb": 4.53, "staged_locally": True, "source": "local_gguf"}],
                    },
                ],
            })
            return
        if path == "/api/factory/cockpit/remote-lab/config" and req.method == "GET":
            route.fulfill(json={"lab_url": "http://100.95.174.50:19225/", "has_token": True, "model_endpoint": "", "review_model": ""})
            return
        if path == "/api/factory/cockpit/remote-lab/test" and req.method == "POST":
            body = req.post_data_json or {}
            url_val = str(body.get("lab_url") or "")
            tok_val = str(body.get("token") or "")
            if "19999" in url_val:
                route.fulfill(json={"ok": False, "reachable": False, "auth_ok": False, "status": "unreachable", "error": "Connection refused by 127.0.0.1:19999. Verify Lab Manager / Mailbox is running on that port."})
            elif tok_val == "bad-token":
                route.fulfill(json={"ok": False, "reachable": True, "auth_ok": False, "status": "auth_failed", "http_status": 401, "error": "Authentication rejected (HTTP 401). Verify your Lab Bearer token and try again."})
            else:
                route.fulfill(json={"ok": True, "reachable": True, "auth_ok": True, "status": "connected", "summary": "Connected · 2x RTX 4080 SUPER (sm_89)", "targets_count": 1, "latency_ms": 14.2})
            return
        if path == "/api/factory/cockpit/remote-lab/config" and req.method == "POST":
            saved_calls.append(req.post_data_json)
            route.fulfill(json={"ok": True, "config": {"lab_url": (req.post_data_json or {}).get("lab_url", ""), "has_token": True, "model_endpoint": "", "review_model": ""}})
            return
        response = cockpit_client.get(path)
        route.fulfill(status=response.status_code, body=response.content, content_type=response.headers.get("content-type"))

    context.route("**/*", serve)
    try:
        # 1) Default model dropdown selects IBM Granite-4.0-H-Tiny (never 350m draft)
        page.goto(f"{OFFLINE_ORIGIN}/software-factory#factory/cockpit?loop=factory&sub=intent", wait_until="domcontentloaded")
        model_select = page.get_by_test_id("cdr-model-select")
        expect(model_select).to_have_value("model/granite-4.0-h-tiny")

        # 2) Connect Lab modal: unreachable Lab failure-bait -> human-readable error, 0 console errors
        page.get_by_test_id("cockpit-connect-lab-btn").click()
        expect(page.get_by_test_id("connect-lab-modal")).to_be_visible()
        url = page.get_by_test_id("connect-lab-url-input")
        token = page.get_by_test_id("connect-lab-token-input")
        expect(url).to_have_value("http://100.95.174.50:19225/")
        expect(token).to_have_attribute("placeholder", "Leave blank to keep existing token")
        token.fill("pasted-token")
        url.fill("http://100.95.174.50:19225")
        expect(token).to_have_value("pasted-token")
        expect(token).to_have_attribute("placeholder", "Leave blank to keep existing token")
        url.fill("http://100.95.174.50:19225/other")
        expect(token).to_have_value("")
        expect(token).to_have_attribute("placeholder", "Enter the Factory token for this Lab")
        url.fill("http://127.0.0.1:19999")
        page.get_by_test_id("connect-lab-test-btn").click()
        banner = page.get_by_test_id("connect-lab-status-banner")
        expect(banner).to_contain_text("Connection refused")
        expect(banner).not_to_contain_text("Unclassified")

        # 3) Bad token failure-bait -> clear HTTP 401 auth error, 0 console errors
        page.get_by_test_id("connect-lab-url-input").fill("http://100.95.174.50:19225")
        page.get_by_test_id("connect-lab-token-input").fill("bad-token")
        page.get_by_test_id("connect-lab-test-btn").click()
        expect(banner).to_contain_text("Authentication rejected")

        # 4) Editing connection details clears the last verdict before another test.
        token.fill("valid-token")
        expect(banner).to_have_count(0)
        page.get_by_test_id("connect-lab-test-btn").click()
        expect(banner).to_contain_text("Connected · 2x RTX 4080 SUPER")
        page.get_by_test_id("connect-lab-url-input").fill("http://127.0.0.1:19220")
        expect(banner).to_have_count(0)
        expect(token).to_have_value("")
        token.fill("valid-token")
        page.get_by_test_id("connect-lab-test-btn").click()
        expect(banner).to_contain_text("Connected · 2x RTX 4080 SUPER")
        page.get_by_test_id("connect-lab-save-btn").click()
        expect(page.get_by_test_id("connect-lab-modal")).to_have_count(0)
        assert len(saved_calls) == 1
        assert not page_errors and not console_errors, (page_errors, console_errors)
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")
    finally:
        context.close()


@pytest.mark.parametrize("status,code,guidance", [
    (401, "desktop_factory_auth", r"HTTP 401.*COCKPIT_OPERATOR_TOKEN_FILE.*restart"),
    (502, "desktop_factory_unreachable", r"HTTP 502.*Factory address and network.*run history"),
    (503, None, r"HTTP 503.*Factory address and network.*run history"),
    (504, "desktop_factory_unreachable", r"HTTP 504.*Factory address and network.*run history"),
])
def test_issue_472_desktop_factory_errors(browser, cockpit_client, status, code, guidance):
    from playwright.sync_api import expect

    backend = OfflineCockpit(cockpit_client)
    submissions = []

    def serve(route):
        request = route.request
        path = urlsplit(request.url).path
        if path == RUNS and request.method == "POST":
            submissions.append(request.post_data_json)
            # A gateway can also answer the browser directly without the desktop error code.
            if status in (502, 503, 504):
                route.fulfill(status=status, json={"detail": "private-upstream-diagnostic"})
                return
        elif path not in ("/api/factory/cockpit/models", "/api/factory/cockpit/snapshot"):
            return backend.route(route)
        payload = {"detail": "private-upstream-diagnostic"}
        if code:
            payload["code"] = code
        route.fulfill(status=status, json=payload)

    with browser.new_context() as context:
        context.route("**/*", serve)
        page = context.new_page()
        page.set_default_timeout(6000)
        page.goto(OFFLINE_ORIGIN)
        telemetry = page.get_by_role("alert").filter(has_text="Cockpit telemetry")
        expect(telemetry).to_contain_text(re.compile(guidance))
        expect(page.get_by_test_id("optimize-server-error-banner")).to_contain_text(re.compile(guidance))
        expect(page.locator("body")).not_to_contain_text("private-upstream-diagnostic")
        page.get_by_test_id("optimize-start-btn").click()
        expect(page.get_by_test_id("optimize-error-banner")).to_contain_text(re.compile(guidance))
        expect(page.locator("body")).not_to_contain_text("private-upstream-diagnostic")
        assert len(submissions) == 1

        page.get_by_test_id("cockpit-nav-factory").click()
        page.get_by_role("button", name="1. Intent (Contract)", exact=True).click()
        page.get_by_test_id("factory-runs-wave-intake-prompt").fill(PROMPT)
        page.get_by_test_id("factory-runs-continuous-run-submit").click()
        expect(page.get_by_test_id("factory-runs-wave-intake-feedback")).to_contain_text(re.compile(guidance))
        expect(page.locator("body")).not_to_contain_text("private-upstream-diagnostic")
        assert len(submissions) == 2 and submissions[-1]["prompt"] == PROMPT


@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_issue_477_simple_3step_optimize_my_model(browser, cockpit_client, width, height):
    from playwright.sync_api import expect

    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    page_errors, console_errors = [], []
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    upstream = cockpit_client.get("/api/factory/cockpit/snapshot").json()
    upstream["cdr_waves"] = {
        "waves": [
            {
                "wave_id": "wave-simple-1",
                "label": "Granite Verified",
                "objective": "Speed up Granite",
                "dimension_shape": "4x1x2",
                "target_profile": "bluezone-sm89",
                "model": "IBM Granite-4.0-H-Tiny",
                "parent_winner": None,
                "disjoint": True,
                "tlc_passed": True,
                "updated_at": 1797450000,
                "updated_at_iso": "2026-12-16T12:00:00Z",
                "files": [],
                "stock_baseline_decode": 298.6,
                "best_candidate_id": "cand-win",
                "best_quant": "Q2_K",
                "best_decode_tok_s": 586.0,
                "best_speedup_x": 1.96,
                "best_vram_mib": 3200,
                "evaluated_count": 8,
                "total_candidates": 8,
                "pruned_count": 0,
                "candidates": [{"id": "cand-win", "quant": "Q2_K", "control": False, "evaluated": True, "decode_tok_s": 586.0, "ttft_ms": 42.0, "vram_peak_mib": 3200, "speedup_x": 1.96, "ci95": None, "comparison_baseline": None, "comparison_text": "", "parity": True, "stage1": True, "eligible": True, "is_pareto": True, "stack": {"C": "", "D": "", "R": ""}, "source": "lab"}],
                "pruned_decisions": [],
            }
        ],
        "carryover_progression": [],
        "active_profile": {"target_profile": "bluezone-sm89", "model": "IBM Granite-4.0-H-Tiny", "source": "cdr_waves"},
    }
    upstream["continuous_runs"] = {"active_campaign_id": None, "campaigns": []}
    submissions = []

    def serve(route):
        req = route.request
        path = urlsplit(req.url).path
        if req.url.startswith(OFFLINE_TRACK_B):
            route.fulfill(json={"runs": []})
            return
        if path == "/api/factory/cockpit/snapshot":
            route.fulfill(json=upstream)
            return
        if path == "/api/factory/cockpit/models":
            route.fulfill(json={
                "schema": "factory.model-catalog/1",
                "targets": [{"target_profile": "bluezone-sm89", "label": "Bluezone sm_89"}],
                "models": [
                    {"model_id": "model/granite-4.0-h-tiny", "label": "IBM Granite-4.0-H-Tiny", "architecture": "hybrid-moe", "source": "pack_catalog", "compatible_targets": ["bluezone-sm89"], "packs": []},
                    {"model_id": "model/lfm2.5-24b-a2b", "label": "LFM2.5-24B-A2B", "architecture": "hybrid-moe", "source": "pack_catalog", "compatible_targets": ["bluezone-sm89"], "packs": []},
                ],
            })
            return
        if path == "/api/factory/cockpit/continuous-runs" and req.method == "POST":
            body = req.post_data_json or {}
            submissions.append(body)
            camp = {
                "schema": "factory.continuous-run/1",
                "campaign_id": "crun-simple-477",
                "prompt": body.get("prompt", ""),
                "target_profile": body.get("target_profile", "bluezone-sm89"),
                "dimension_shape": body.get("dimension_shape", {"C": 4, "D": 1, "R": 2}),
                "iterations_k": body.get("iterations_k", 1),
                "deliveries_per_run": body.get("deliveries_per_run", 8),
                "total_deliveries_budget": 8,
                "carry_over_best": True,
                "initial_parent_winner": None,
                "status": "running",
                "phase": "Planner",
                "current_iteration": 1,
                "completed_iterations": 0,
                "stop_after_current": False,
                "created_at": 1797450000,
                "created_at_iso": "2026-12-16T12:00:00Z",
                "updated_at": 1797450001,
                "updated_at_iso": "2026-12-16T12:00:01Z",
                "iterations": [],
            }
            upstream["continuous_runs"] = {"active_campaign_id": camp["campaign_id"], "campaigns": [camp]}
            route.fulfill(json=camp)
            return
        response = cockpit_client.get(path)
        route.fulfill(status=response.status_code, body=response.content, content_type=response.headers.get("content-type"))

    context.route("**/*", serve)
    try:
        # 1) Default landing route '/' opens Simple Mode (Optimize My Model) directly (#478)
        page.goto(OFFLINE_ORIGIN, wait_until="domcontentloaded")
        expect(page.get_by_test_id("optimize-my-model-view")).to_be_visible()
        # Verify 1-click round-trip to Dev Cockpit and back to Simple Mode
        page.get_by_test_id("optimize-open-dev-cockpit").click()
        expect(page.get_by_test_id("unified-cockpit-shell")).to_be_visible()
        page.get_by_test_id("cockpit-simple-mode-btn").click()
        expect(page.get_by_test_id("optimize-my-model-view")).to_be_visible()
        expect(page.get_by_test_id("optimize-model-select")).to_have_value("model/granite-4.0-h-tiny")
        expect(page.get_by_test_id("optimize-target-select")).to_have_value("bluezone-sm89")
        # Zero C/D/R jargon or mock SVGs
        body_text = page.locator("body").inner_text()
        assert "prepare_env" not in body_text and "C × D × R" not in body_text

        # 2) Chat-driven Intent Compiler clarification on conflicting quants -> 1-click resolve
        page.get_by_test_id("optimize-chat-input").fill("Speed up Granite with Q4_K_M and Q2_K on Bluezone")
        page.get_by_test_id("optimize-chat-send-btn").click()
        expect(page.get_by_test_id("optimize-clarification-choices")).to_be_visible()
        page.get_by_test_id("optimize-clarification-choices").locator("button").first.click()

        # 3) Verified Before vs After results card (Step 3)
        expect(page.get_by_test_id("optimize-before-toks")).to_contain_text("298.6")
        expect(page.get_by_test_id("optimize-after-toks")).to_contain_text("586.0")
        expect(page.get_by_test_id("optimize-speedup-x")).to_contain_text("1.96×")
        expect(page.get_by_test_id("optimize-parity-badge")).to_contain_text("Parity Verified")

        # 4) Start Optimization button has visible non-transparent background (--ck-l2 theme token resolved) & submits run
        start_btn = page.get_by_test_id("optimize-start-btn")
        start_bg = start_btn.evaluate("el => getComputedStyle(el).backgroundColor")
        assert start_bg not in ("rgba(0, 0, 0, 0)", "transparent", "rgb(255, 255, 255)"), f"Start Optimization button invisible: {start_bg}"
        start_btn.click()
        expect(page.get_by_test_id("optimize-launch-status")).to_be_visible()
        expect(page.get_by_test_id("optimize-progress-badge")).to_contain_text("Designing Optimizations")
        assert len(submissions) == 1 and submissions[0]["model_id"] == "model/granite-4.0-h-tiny"

        # 5) Open Developer Cockpit link navigates cleanly back to Dev Cockpit
        page.get_by_test_id("optimize-open-dev-cockpit").click()
        expect(page.get_by_test_id("cockpit-nav-overview")).to_be_visible()
        assert not page_errors and not console_errors, (page_errors, console_errors)
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")
    finally:
        context.close()


@pytest.mark.parametrize("width,height", VIEWPORTS.values())
def test_pr2_cockpit_settings_codex_and_gemini_login_flow(browser, cockpit_client, width, height):
    """PR 2: Non-technical user opens Cockpit Settings, signs into Gemini or Codex, selects active model, and launches Factory."""
    from playwright.sync_api import expect

    if not (DIST / "index.html").is_file():
        pytest.skip("Build the Cockpit SPA in jiuwenswarm/channels/web/frontend first")

    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    page_errors: list[str] = []
    console_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    upstream = cockpit_client.get("/api/factory/cockpit/snapshot").json()
    pool_state = {
        "schema": "factory.model-pool/1",
        "providers": {
            "codex": {
                "provider": "codex",
                "display_name": "Codex CLI (OpenAI / ChatGPT)",
                "enabled": True,
                "installed": True,
                "cli_version": "codex-cli 0.178.0",
                "state": "ready",
                "auth_mode": "oauth",
                "logged_in": True,
                "account_hint": "ChatGPT Subscription",
                "key_hint": None,
                "login_attempt_id": None,
                "auth_url": None,
                "error": None,
                "quota_status": "ok",
                "models": ["gpt-6.2-sol", "gpt-5.4"],
            },
            "gemini": {
                "provider": "gemini",
                "display_name": "Gemini CLI (Google)",
                "enabled": True,
                "installed": True,
                "cli_version": "0.14.0",
                "state": "signed_out",
                "auth_mode": "none",
                "logged_in": False,
                "account_hint": None,
                "key_hint": None,
                "login_attempt_id": None,
                "auth_url": None,
                "error": None,
                "quota_status": "unknown",
                "models": ["gemini-2.5-pro", "gemini-2.5-flash"],
            },
        },
        "models": [
            {"id": "gpt-6.2-sol", "provider": "codex", "ready": True, "state": "ready"},
            {"id": "gpt-5.4", "provider": "codex", "ready": True, "state": "ready"},
            {"id": "gemini-2.5-pro", "provider": "gemini", "ready": False, "state": "signed_out"},
            {"id": "gemini-2.5-flash", "provider": "gemini", "ready": False, "state": "signed_out"},
        ],
        "routing": {
            "default_provider": "codex",
            "default_model": "gpt-6.2-sol",
            "failover_enabled": False,
            "role_models": {},
            "gemini_models": ["gemini-2.5-pro", "gemini-2.5-flash"],
            "codex_models": ["gpt-6.2-sol", "gpt-5.4"],
        },
        "summary": {
            "ready_count": 1,
            "total_count": 2,
            "active_default_provider": "codex",
            "active_default_model": "gpt-6.2-sol",
            "failover_enabled": False,
        },
    }
    routing_saves = []

    def serve(route):
        req = route.request
        path = urlsplit(req.url).path
        if req.url.startswith(OFFLINE_TRACK_B):
            route.fulfill(json={"runs": []})
            return
        if path == "/api/factory/cockpit/snapshot":
            route.fulfill(json=upstream)
            return
        if path == "/api/factory/cockpit/model-providers" and req.method == "GET":
            route.fulfill(json=pool_state)
            return
        if path == "/api/factory/cockpit/model-providers/gemini/login" and req.method == "POST":
            pool_state["providers"]["gemini"]["state"] = "signing_in"
            pool_state["providers"]["gemini"]["login_attempt_id"] = "gemini-login-1"
            pool_state["providers"]["gemini"]["auth_url"] = "https://accounts.google.com/o/oauth2/v2/auth?state=test"
            route.fulfill(json={"ok": True, "provider": "gemini", "status": pool_state["providers"]["gemini"]})
            return
        if path == "/api/factory/cockpit/model-providers/gemini/complete" and req.method == "POST":
            pool_state["providers"]["gemini"]["state"] = "ready"
            pool_state["providers"]["gemini"]["logged_in"] = True
            pool_state["providers"]["gemini"]["auth_mode"] = "oauth"
            pool_state["providers"]["gemini"]["account_hint"] = "al***@example.com"
            pool_state["providers"]["gemini"]["auth_url"] = None
            pool_state["providers"]["gemini"]["login_attempt_id"] = None
            pool_state["summary"]["ready_count"] = 2
            route.fulfill(json={"ok": True, "provider": "gemini", "status": pool_state["providers"]["gemini"]})
            return
        if path == "/api/factory/cockpit/model-providers/gemini/test" and req.method == "POST":
            route.fulfill(json={"ok": True, "provider": "gemini", "model": "gemini-2.5-pro", "latency_ms": 142})
            return
        if path == "/api/factory/cockpit/model-providers/routing" and req.method == "POST":
            body = req.post_data_json or {}
            routing_saves.append(body)
            if body.get("default_provider"):
                pool_state["routing"]["default_provider"] = body["default_provider"]
                pool_state["summary"]["active_default_provider"] = body["default_provider"]
            if body.get("default_model"):
                pool_state["routing"]["default_model"] = body["default_model"]
                pool_state["summary"]["active_default_model"] = body["default_model"]
            route.fulfill(json={"ok": True, "routing": pool_state["routing"], "snapshot": pool_state})
            return
        response = cockpit_client.get(path)
        route.fulfill(status=response.status_code, body=response.content, content_type=response.headers.get("content-type"))

    context.route("**/*", serve)
    try:
        # 1) Land on Simple Mode (/optimize) -> click Settings right in topbar
        page.goto(f"{OFFLINE_ORIGIN}/optimize", wait_until="domcontentloaded")
        page.get_by_test_id("optimize-model-settings-btn").click()
        expect(page.get_by_test_id("cockpit-settings-panel")).to_be_visible()
        expect(page.get_by_test_id("provider-card-codex")).to_be_visible()
        expect(page.get_by_test_id("provider-card-gemini")).to_be_visible()
        expect(page.get_by_test_id("settings-active-model-line")).to_contain_text("gpt-6.2-sol")

        # 2) Sign in with Google / Gemini OAuth -> finish -> auto-activates Gemini for Software Factory
        page.get_by_test_id("provider-login-gemini").click()
        expect(page.get_by_test_id("provider-auth-url-gemini")).to_be_visible()
        page.get_by_test_id("provider-oauth-code-gemini").fill("http://localhost:8085/cb?code=auth-ok")
        page.get_by_test_id("provider-complete-gemini").click()
        expect(page.get_by_test_id("provider-badge-gemini")).to_contain_text("Connected")
        expect(page.get_by_test_id("provider-active-pill-gemini")).to_be_visible()
        expect(page.get_by_test_id("settings-active-model-line")).to_contain_text("gemini-2.5-pro")

        # 3) Test Gemini connection -> OK banner shown
        page.get_by_test_id("provider-test-gemini").click()
        expect(page.get_by_test_id("provider-test-result-gemini")).to_contain_text("Connection OK")

        # 4) 1-click switch back to Codex -> active model updates immediately
        page.get_by_test_id("provider-use-codex").click()
        expect(page.get_by_test_id("provider-active-pill-codex")).to_be_visible()
        expect(page.get_by_test_id("settings-active-model-line")).to_contain_text("gpt-6.2-sol")
        assert len(routing_saves) >= 2

        # 5) Click Run Software Factory -> jumps cleanly to Factory intake
        page.get_by_test_id("settings-run-factory-btn").click()
        expect(page.get_by_test_id("factory-runs-wave-intake-prompt")).to_be_visible()

        assert not page_errors and not console_errors, (page_errors, console_errors)
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")
    finally:
        context.close()


def test_all_cockpit_tabs_never_blank_screen_on_dict_shape_and_degraded_payloads(browser, cockpit_client):
    """Every Cockpit tab must render cleanly (zero React #31/#310 or white screens) under hostile/degraded payloads."""
    from playwright.sync_api import expect

    if not (DIST / "index.html").is_file():
        pytest.skip("Build the Cockpit SPA in jiuwenswarm/channels/web/frontend first")

    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    page_errors: list[str] = []
    console_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

    base_snap = cockpit_client.get("/api/factory/cockpit/snapshot").json()
    snapshot_calls = {"count": 0}

    hostile_wave = {
        "wave_id": "gui-wave-crun-deadbeef1234-iter1",
        "status": "completed",
        "label": "Hostile CDR Wave",
        "objective": "Verify dict dimension_shape never crashes React #31",
        "dimension_shape": {"C": 4, "D": 1, "R": 2},
        "target_profile": "bluezone-sm89",
        "model": "granite-4.0-h-tiny",
        "parent_winner": None,
        "disjoint": True,
        "tlc_passed": True,
        "updated_at": 1766500000,
        "updated_at_iso": "2026-12-23T15:00:00Z",
        "files": ["wave-handoff.json", "cdr-filter-report.json"],
        "stock_baseline_decode": 250.0,
        "best_candidate_id": "cand-1",
        "best_quant": "Q4_K_M",
        "best_decode_tok_s": 310.0,
        "best_speedup_x": 1.24,
        "best_vram_mib": 6400.0,
        "evaluated_count": 1,
        "total_candidates": 1,
        "pruned_count": 0,
        "candidates": [
            {
                "id": "cand-1",
                "quant": "Q4_K_M",
                "source": "wave",
                "gpu": None,
                "target_profile": "bluezone-sm89",
                "model": "granite-4.0-h-tiny",
                "stack": {"C": "flash_attn", "D": "Q4_K_M", "R": "ngram"},
                "decode_tok_s": 310.0,
                "ttft_ms": 18.2,
                "vram_peak_mib": 6400.0,
                "speedup_x": 1.24,
                "ci95": [1.21, 1.27],
                "comparison_baseline": "stock",
                "comparison_text": "1.24x vs stock",
                "control": False,
                "evaluated": True,
                "parity": True,
                "stage1": True,
                "eligible": True,
                "is_pareto": True,
                "stock_comparison": {"decode_tok_s": 250.0, "row": 0},
            }
        ],
        "pruned_decisions": [],
    }

    hostile_cdr_report = {
        "schema": "cdr_filter_report.v1",
        "source": "cdr_report",
        "wave_id": hostile_wave["wave_id"],
        "target_profile": "bluezone-sm89",
        "status": "completed",
        "deliveries_budget": 2,
        "dimension_shape": {"C": 4, "D": 1, "R": 2},
        "slots": [{"dimension": "compute", "slot_id": "C_compute", "options": ["flash_attn"]}],
        "funnel": {
            "raw_total": 8,
            "after_traits": 6,
            "rejected_traits": 2,
            "after_ledger": 4,
            "rejected_ledger": 2,
            "selected_top_k": 2,
            "unique_source_builds": 1,
            "rejection_samples": [
                {"stage": "traits", "combo_id": "rej-1", "reason": {"code": "INCOMPAT", "message": "conflict"}}
            ],
        },
        "matrix": [
            {
                "combo_id": "cand-1",
                "choices": {"compute": "flash_attn", "data": "Q4_K_M", "runtime": "ngram"},
                "predicted_tok_s": 300.0,
                "actual_tok_s": 310.0,
                "parity": True,
                "status": "measured",
            }
        ],
        "effectiveness": {
            "delivered_combos": 2,
            "measured_count": 1,
            "compile_dedup_ratio": 2.0,
            "filtered_out_combos": 6,
            "winner_combo_id": "cand-1",
            "winner_actual_tok_s": 310.0,
        },
    }

    def serve(route):
        req = route.request
        path = urlsplit(req.url).path
        if req.url.startswith(OFFLINE_TRACK_B):
            route.fulfill(json={"runs": []})
            return
        if path == "/api/factory/cockpit/snapshot":
            snapshot_calls["count"] += 1
            snap = json.loads(json.dumps(base_snap))
            # First poll returns empty waves, second+ poll returns hostile dict-shape wave
            # to exercise CdrMatrixInspectorPanel hooks order (React #310) + dict shape (React #31).
            waves_list = [] if snapshot_calls["count"] == 1 else [hostile_wave]
            snap["cdr_waves"] = {
                "active_profile": {"target_profile": "bluezone-sm89", "model": "granite-4.0-h-tiny", "source": "wave"},
                "waves": waves_list,
                "carryover_progression": [],
            }
            route.fulfill(json=snap)
            return
        if path == f"/api/factory/cockpit/waves/{hostile_wave['wave_id']}/cdr":
            route.fulfill(json=hostile_cdr_report)
            return
        if path == "/api/factory/cockpit/cc-factory/catalog":
            route.fulfill(json={
                "schema": "factory.cc-catalog/1",
                "entries": [],
                "presets": [],
                "receipts": [{
                    "receipt_id": "rcpt-null-parity",
                    "cc_id": "engine.test",
                    "version": "1.0.0",
                    "ok": False,
                    "outcome": "failed",
                    "parity_summary": None,
                    "sealed_sha256": "a" * 64,
                    "recorded_at": "2026-12-23T15:00:00Z",
                }],
                "summary": {"total": 0, "admitted": 0, "receipts": 1},
            })
            return
        if path == "/api/factory/cockpit/model-providers" and req.method == "GET":
            route.fulfill(json={"schema": "factory.model-pool/1", "providers": {}, "routing": {}, "summary": {}})
            return
        if path == "/api/factory/cockpit/models":
            route.fulfill(json={
                "schema": "factory.cockpit-models/1",
                "targets": [{"target_profile": "bluezone-sm89", "label": "Bluezone SM89", "short_name": "Bluezone"}],
                "models": [{"model_id": "model/granite-4.0-h-tiny", "label": "Granite-4.0-H-Tiny", "compatible_targets": ["bluezone-sm89"], "packs": []}],
            })
            return
        response = cockpit_client.get(path)
        route.fulfill(status=response.status_code, body=response.content, content_type=response.headers.get("content-type"))

    context.route("**/*", serve)
    try:
        # 1) Exact failing URL from production: /software-factory#factory/cockpit?loop=benchmark
        page.goto(f"{OFFLINE_ORIGIN}/software-factory#factory/cockpit?loop=benchmark", wait_until="domcontentloaded")
        expect(page.get_by_test_id("unified-cockpit-shell")).to_be_visible()
        # Trigger second snapshot poll so CdrMatrixInspectorPanel transitions from 0 -> 1 waves
        page.get_by_test_id("cockpit-refresh-btn").click()
        expect(page.get_by_test_id("cdr-matrix-inspector-panel")).to_be_visible()
        expect(page.get_by_test_id("cdr-funnel-combinations")).to_contain_text("4×1×2")
        expect(page.get_by_test_id("cdr-wave-carryover-panel")).to_contain_text("4×1×2")

        # 2) Visit EVERY Cockpit loop tab and verify none crashes or blanks
        for loop_id in ["optimize", "overview", "factory", "lab", "rsi", "cc_factory", "track_b", "settings"]:
            page.get_by_test_id(f"cockpit-nav-{loop_id}").click()
            expect(page.get_by_test_id("unified-cockpit-shell")).to_be_visible()
            expect(page.get_by_test_id("cockpit-error-boundary")).to_have_count(0)
            if loop_id == "cc_factory":
                page.get_by_role("button", name="Qualification Receipts").click()
                expect(page.get_by_test_id("cc-factory-receipts-card")).to_be_visible()

        assert not page_errors, f"Uncaught page errors across Cockpit tabs: {page_errors}"
        react_errors = [e for e in console_errors if "Minified React error" in e or "React Error" in e or "CockpitErrorBoundary" in e]
        assert not react_errors, f"React console errors: {react_errors}"
    finally:
        context.close()

