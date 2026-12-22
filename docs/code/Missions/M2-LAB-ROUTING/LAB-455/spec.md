# LAB-455 · Acceptance

[Task](TASK.md) · Revision 1 · 2026-12-17

- AC1. The Factory can submit and collect a sealed remote Bluezone wave without
  querying GPUs or using local physical GPU locks. Cancellation must preserve
  the original request identity and prevent promotion of an abandoned wave.
- AC2. Cockpit discovery returns enabled and disabled targets, hardware,
  normalized health and queue depth when known. It exposes public metadata
  without mailbox URLs, credentials or GPU UUIDs.
- AC3. Remote configuration, authentication, connection and evidence failures
  expose a safe reason in the worker log and wave result.
- AC4. A thin GUI starts a live Linux Factory wave. The external Bluezone
  Agent returns a verified paired report with evidence of released leases.
  Attach the receipt to the PR and check GitHub CI. Spark package dispatch
  remains separate from this built-in Bluezone wave.
