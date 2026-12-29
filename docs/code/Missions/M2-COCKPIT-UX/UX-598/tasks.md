# Verification · 2026-12-29

- [x] AC-001. On M2 `6057bf2a3` with #610, the API returned one request and one matching receipt. The panel showed another campaign's delivery as an unindexed receipt. The DOM test also reproduced this on the original panel. With the change, Chromium showed 1 → 2 → 1 requests and zero spurious receipts. The separate DOM fixture retained genuine unindexed receipts in the selected scope.
- [x] AC-002. A pending query and a failed campaign fetch showed no snapshot rows. Unmount aborted the in-flight query. Both `test:cockpit-crash-safety` (12) and `test:cockpit-day5` (28) passed. The Vite production build succeeded.

The browser ran against local HTTP services with synthetic worker heartbeats. No live worker was reassigned or deployed.
