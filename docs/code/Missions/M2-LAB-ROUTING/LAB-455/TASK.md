# LAB-455 · External Lab handoff

[Register](../TASKS.md) · [Spec](spec.md) · [Plan](plan.md) · [Work and evidence](tasks.md)

Saket / Codex · Revision 2 · 2026-12-21 · `fix/455-http-handoff` · [Issue #455](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/455)

The [December 17 scope update](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/455#issuecomment-7822568011)
uses a thin desktop GUI connected to a Linux Factory. The Linux Factory can
discover Labs and submit work to the independent Linux Agent without physical
GPU access. Build on the shared dispatcher and sealed comparison contract
from [LAB-420](../LAB-420/TASK.md). Hosting the backend on Windows is deferred.

## LAB-IF-455 r1

The Factory sends the sealed Bluezone package over the authenticated Lab mailbox
and checks the expected Agent name and report identity before accepting a wave.
Only the independent Agent acquires the physical GPU pair and measures it. The
two services use a configured operator-owned directory for pinned wave files.
The Cockpit publishes sanitized target metadata at `GET /api/lab/targets`.
