# LAB-597 · Acceptance

[Agreement](TASK.md#lab-if-597-r1) · [Plan](plan.md) · [Evidence](tasks.md)

1. Reject malformed arms and runtime before build or GPU reservation. Return
   400 with `invalid_arm_count` or `invalid_runtime_schema`. Admit three
   separate candidates in receipt order. Return 200 on identical replay,
   409 with `idempotency_conflict` on identity reuse and 503 with
   `Retry-After` on transient target unavailability.
2. End an owned process group on timeout, cancellation or wrapper exit.
   Signal a live or unreaped leader only. Release locks on failure.
3. Checkpoint failed commands even if recovery fails. Retire repeated local
   failures with a terminal receipt and let the next request run.
4. Release unreferenced asset pins only after successful ownership checks.
   Keep ambiguous evidence, scratch or container state quarantined.
5. Reject incompatible runtime settings before dispatch. Stop waiting on
   a stuck wave, including synchronous builds and measurements. Stop owned
   work before freeing the reservation. Never steal another worker’s locks.
