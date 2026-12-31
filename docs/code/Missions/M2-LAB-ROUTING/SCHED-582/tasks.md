# Checks · 2026-12-29

- [x] AC-1. Reproduced both failures in the [#607 Factory run](https://github.com/Stellven/Inferece-Engine-SW-Factory/actions/runs/52551497401/job/162594751370) on M2 `6057bf2a3` plus #607 `57a5a5d67`. With one request per native candidate, both passed. Four runtime variants retained their distinct launch settings, alternating contract slots and four unique keys on one sealed source.
- [x] AC-2. The original M2 producer also failed the new native readback checks. The corrected producer retained two runtime-only variants and omitted the no-op. A mismatched stock tree produced no requests. The #578 test now checks the emitted packages and rejects an explicitly repacked pair through the native selector.
- [x] AC-3. Linux Python 3.12 passed all 29 tests on code tree `26d45be09247` across the three suites below, including interrupted delivery and replay. No CUDA work or deployment.

```sh
python -m pytest -o addopts="" -q tests/factory/test_direct_source_deliver_multicandidate.py \
  tests/factory/test_planner_revisable_work_orders_578.py \
  tests/factory/test_scheduler_delivery_and_runtime_boundary.py
```

Coordinate the #578 test with #607. Its earlier version expects rejection of Scheduler's grouped output. The new Scheduler emits valid separate requests. The Lab-side admission tests for malformed packages remain necessary.
