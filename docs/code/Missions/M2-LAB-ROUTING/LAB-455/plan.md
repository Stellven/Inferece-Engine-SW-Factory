# LAB-455 · Plan

[Task](TASK.md) · Revision 1 · 2026-12-17

1. Stage the delivered bundle hashes and pin the manifest when sealing the
   existing Lab package. Keep dispatcher retry and cancellation tied to the
   same request, package, mailbox and Agent name.
2. Let the independent Bluezone worker validate the pins, acquire both GPU
   locks, run the native build and benchmark, and publish the report. Reuse
   report custody validation and fail closed on changed inputs or evidence.
3. Read targets and queue status through the authenticated Lab client. Give
   Cockpit the safe fields and indicate which profiles the current executor
   can run. Map known remote failures to actionable diagnostics.
4. Record loopback HTTP tests with fixture measurement, coverage from the built
   SPA, then a real isolated Bluezone run from a GPU-free client. Track the
   separate work to transfer wave files across hosts and launch Spark from the
   built-in executor.
