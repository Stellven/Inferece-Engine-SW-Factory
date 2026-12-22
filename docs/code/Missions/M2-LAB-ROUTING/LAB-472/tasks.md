# LAB-472 · Work and evidence

[Task](TASK.md) · [Acceptance](spec.md) · [Checks](plan.md)

2026-12-22 · M2 `1071f242d` with the local changes · Linux aarch64,
Python 3.12, Node 22 and Chromium.

| Acceptance | Result |
| --- | --- |
| AC1 | Installed the Linux Agent with a fresh CPU-only state and the desktop in separate environments. Preflight and command reprint passed. The desktop selected the remote Factory even with a saved Lab address. Inspection compatibility and invalid URL checks passed. |
| AC2 | The authenticated desktop replay submitted a campaign and checked the returned report bytes, SHA-256, campaign and wave IDs. The direct replay also passed. A separate Chromium smoke test used the command printed by the installer for fixture wave `gui-wave-crun-007e4e898f4d-iter1`. |
| AC3 | Both launch screens showed fixed guidance for missing access and an unreachable Factory. Requests with a missing cookie or a foreign origin failed before forwarding. An upstream 401 prompted no browser authentication challenge. |
| AC4 | Open. Windows packaging, live Bluezone GPU execution, a verified production receipt and GitHub CI on this revision remain unverified. |

The local Factory CI selection passed 555 checks under `/tmp`. An earlier
run under `/run/user` failed the catalog path redaction assertion, also
reproduced on unchanged M2. The replay selection passed five checks and
skipped the opt-in paid Bluezone gate. The focused desktop, installer,
browser and desktop replay selection passed 54 checks. TypeScript, Vite
and both frontend test scripts passed (21 Cockpit and two paired Lab tests).

A temporary integration with #439 `fdbdeebf3`, #520 `458116562` and
#531 `79a6a0a62` passed 164 checks and a production frontend build. After
adding a same-origin header to the test clients, the 23 launch and replay
checks passed again. A separate build with #527 `98ae23bc7` passed 42
desktop and replay checks. These selections overlap. All model output and
GPU measurements in the replays came from fixtures.
