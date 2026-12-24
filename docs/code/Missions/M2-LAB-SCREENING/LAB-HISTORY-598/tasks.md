# Lab history checks · 2026-12-24

Base [#606](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/606) at `9ccffb541` includes [#602](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/602) at `6a7808f28` and M2 at `de24d162c`.

- [x] **AC-1** The HTTP tests cover exact intersections before limits, opaque IDs, authorization, staged visibility, conflicting origin pins, restart and bounded worker index calls. The tests reject remote detail lookups for filtering. Scoped entries include the public identity fields the Cockpit uses to check membership.
- [x] **AC-2** The measurement and device tests rebuild the index and verify that filtering a campaign's receipts preserves both live leases. The history and measurement tests run in Factory CI.
- [x] **AC-3, Lab** Open the built Cockpit Lab tab in Chromium with two authenticated mailboxes, the scheduler and two synthetic worker heartbeats. A test relay supplies query strings only. All shows two requests. Campaign, wave plus profile, and Spark target each show one request, one matching receipt and three distinct detail paths. Unrelated requests receive zero detail probes. Both devices remain busy in the campaign and wave views. No GPU benchmark ran.
- [ ] **AC-3, Cockpit** On [#608](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/608) at `d5c5e5346`, use opaque task IDs and open `/api/factory/cockpit/lab/requests?campaign_id=crun-bbbbbbbbbbbb` directly. The Manager returns one match and the adapter probes only that request. The final projection drops campaign and wave metadata, and the queue read omits the query. The browser receives zero rows and two receipts. Retaining the verified fields through aggregation and forwarding the filters to the queue restored one row and one receipt in a temporary copy. The Cockpit owner still needs to integrate these changes and supply the active scope from the UI.

## Reproduce the branch regression

With the Cockpit SPA built, Playwright Chromium installed, and the project dependencies available on Linux with Python 3.12, the following Bash command passed 443 tests with no skips.

```bash
COCKPIT_TEST_BUILT_SPA=1 BLUEZONE_LIVE_E2E=0 python -m pytest -o addopts="" -q -rs \
  tests/factory/test_{lab_history_scope,lab_measurement_index,lab_async_gateway,lab_device_dispatch}.py \
  tests/factory/test_{lab_device_experiments,lab_resource_lifecycle,lab_manager_readiness,lab_forwarded_http_e2e}.py \
  tests/factory/test_{cockpit_stop_persisted_campaign,factory_cockpit_http,cockpit_tailnet_server,lab_manager}.py \
  tests/factory/test_{lab_manager_e2e_issues,lab_report_context,lab_model_routing,lab_rsi_features}.py \
  tests/factory/test_{lab_sol_integration,cockpit_device_queue,lab_discord_notifications,lab_build}.py \
  tests/factory/test_{lab_delivery_queue,lab_lane_probe,bluezone_wave_verification}.py
```

## Integration check

A temporary merge with [#607](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/607) at `fa9d42b9c` and #608 passed 47 of 48 focused tests. The sole failing test used a valid batch size of 16 as a negative case. Both launch paths accept 16 and reject 0 under #596. With that example set to 0 and the Cockpit changes described above, all 48 passed. Neither peer change is part of this branch.
