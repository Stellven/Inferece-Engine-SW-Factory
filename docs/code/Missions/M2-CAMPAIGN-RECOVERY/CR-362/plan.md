# Implementation and verification

## Operator procedure

1. Use the current native operator pause observation ID and the digest of the one active frozen dispatch for its task. Keep the original campaign directory and the two copies of its first recovery receipt intact.
2. Apply the correction to the affected runtime and verify it on the deployed code. Keep the real verification receipt and evidence reference. For a Source Workbench correction, use `inspect_engine` on the inspection node. For a Scheduler correction, use `scheduler_integration`.
3. Use a host-controlled component registry outside the campaign tree. Set `FACTORY_RECOVERY_SEALS_FILE` to its absolute path for Cockpit and the worker. The default is `jiuwenswarm/factory/component-seals.json`. Only the host verifier may write the registry. After a successful verification, record its result on the corrected checkout, for example for Source Workbench.

```sh
python -m jiuwenswarm.factory.component_seals --registry "$FACTORY_RECOVERY_SEALS_FILE" \
  record inspect_engine --passed --receipt "$VERIFIED_RECEIPT" --evidence "$EVIDENCE" \
  --kind "correction:$PAUSE_ID:$DISPATCH_DIGEST"
```

This command records the verifier's result. It does not run the verification. The latest receipt for that component must cover this pause and dispatch, include evidence and match the current owning files. A generic pass or historical seal is insufficient. Registry times have one-second precision.

4. In **Software Factory → Intent**, choose **Review follow-up**. Check the prior release, task, pause, node and dispatch. Choose **Confirm follow-up** once. If review fails, check the retained records and verification scope before trying again.

## Execution

Reuse the CR-357 wave, request, Controller and GPU leases and the native write transaction. Archive the second marker in `wave-result.follow-up.paused.json` and persist `.campaigns/<id>.cockpit-recovery.follow-up.json`. Keep both releases in the original journal and both receipts in the same campaign. The worker validates the full chain before continuing and writes `follow-up-worker-result.json`.

## Reproduction

Use disposable campaign homes. In the frontend, run `npm run test:fresh-recovery`, `npm run test:cockpit-day5`, `npm run test:paired-lab` and build the SPA. From the repository root on Linux with Chromium installed, run the following.

```sh
PYTHONPATH=. COCKPIT_TEST_BUILT_SPA=1 pytest -o addopts="" -q \
  tests/factory/test_fresh_recovery.py tests/factory/test_fresh_followup.py
```

The browser must send a separate preview and confirmation without another Start. The Controller should continue the same admitted task, then stop at the fixture pause before model work.
