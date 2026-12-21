# Implementation and verification

1. Reserve the normalized Start in `.campaigns/<id>.start.json`. Bind the nonterminal `factory.fresh-pause/1` result to the admission, request, inputs and native state. Only the measured Fresh Bluezone path can publish this result.
2. Use the existing continuous run history for the operator view. In **Software Factory → Intent**, choose **Review pause**, check the campaign, task and checkpoint, then choose **Confirm resume**. Cancellation makes no change.
3. Recheck the wave, request, Controller and GPU leases and read the checkpoint under the native write transaction. Archive the exact pause as `wave-result.paused.json` and persist `.campaigns/<id>.cockpit-recovery.json` with its native release ID. Fail closed on incomplete or changed evidence.
4. Hand the locked files to the worker, reuse prior source custody and skip admission for the current task. Keep later batches and completion certification on the normal path.
5. Build the Cockpit and run `npm run test:fresh-recovery` in the frontend. Run `COCKPIT_TEST_BUILT_SPA=1 pytest -o addopts="" -q tests/factory/test_fresh_recovery.py` from the repository root with Chromium installed. Use temporary campaign homes and substitute only fixture inputs and external services.
