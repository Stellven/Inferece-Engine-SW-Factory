# LAB-597 · Implementation and checks

[Agreement](TASK.md#lab-if-597-r1) · [Acceptance](spec.md) · [Evidence](tasks.md)

1. Exercise the actual Manager, HTTP mailboxes, SQLite FIFO and Spark journal.
   Include concurrent replay, payload mutations and sealed paired launches.
2. In `lab_build`, use `run_process_group(argv, timeout=...)` for captured
   commands and `process_group(argv, stdout=..., stderr=..., env=..., grace=...)`
   for servers. Its `poll()` leaves the leader waitable until teardown.
   Seed a two-second build timeout and verify child exit and lock reacquisition.
   Repeat for a profiler wrapper. Configure and compile each default to
   1,200 seconds through `FACTORY_LAB_BUILD_TIMEOUT_S`.
3. Run a timed-out command with failing recovery and inspect the persisted
   checkpoint and mailbox. Exercise repeated faults and retryable outages.
4. Seed an orphan pin with and without retained host objects. Test an
   operator-configured local Unix Docker socket and absolute tool paths.
5. Set `FACTORY_BLUEZONE_WAVE_TIMEOUT_S=2` for a stuck poll and for a slow
   native build. The six-hour default covers queueing, retry backoff and the
   synchronous native worker. The dispatcher keeps the original GPU locks
   while the worker reuses them via inherited descriptors. Stop and reap the
   worker group before recording failure and releasing the pair. Check a
   successful worker and a sandbox child that ignores SIGTERM.
   For hardware verification, use the authorized shared lane, check GPU
   processes after cancellation and run Granite and LFM through the GUI and
   four-arm parity gate on a frozen revision.
