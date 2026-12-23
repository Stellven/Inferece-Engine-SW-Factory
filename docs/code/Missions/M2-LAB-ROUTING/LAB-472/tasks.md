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

## 2026-12-23 · Desktop regression checks for #557

Tested the change on `37122b76a` and in a local preview with M2
`c450c8601` on Linux aarch64 with Python 3.12, Node 22 and Chromium.
The SHA-256 of `git diff --binary 37122b76a HEAD -- deploy jiuwenswarm tests`
at this revision was `3d6daddebf0dfea6ee67af254e14252e9b17496d40507bc7caa766ecb2ffbd00`.

- AC1. CPU-only initialization, preflight and command reprint passed for
  HTTP on port 80 and HTTPS on port 443. The Factory origin check accepted
  the headers sent over a local socket pair. Saved and environment URLs
  received no operator token on GET or POST. Explicit launches passed with
  both file and environment credentials.
- AC2 and AC3. The [planned tests](plan.md) plus
  `tests/factory/test_cockpit_tailnet_server.py` passed together with
  `COCKPIT_TEST_BUILT_SPA=1 BLUEZONE_LIVE_E2E=0` (106 tests per run).
  Both launchers hid gateway diagnostics, recommended checking run history
  and sent one POST per click for HTTP 502, 503 and 504. The offline replay
  used its own mailbox, independent of the remote Lab address test.
- TypeScript and Vite passed on both revisions. The frontend scripts passed
  23 tests on the branch and 27 in the M2 preview. The preview also passed
  the 612 tests selected by the Factory CI job.
- AC4 remains open. The checks used local fixtures and Chromium. Native
  Windows, live TLS and GPU execution were outside this run.

## 2026-12-23 · Integration with M2 after #520 and #590

Rebased `b467bec60` on M2 `bed491b35`. Preserved both the read-only queue
credential checks and the explicit Studio selection during conflict resolution.
The SHA-256 of `git diff --binary bed491b35 HEAD -- deploy jiuwenswarm tests`
is `b8f181c726f2545f0535bf509a7b359d74b575281da3a3ab6563f6e5c8e2da6d`.

- AC1. Regression tests reproduced browser credentials reaching a saved
  Studio. The desktop now isolates cookies and browser authentication on
  both read-only and writable sessions, with and without a local Lab.
- AC2. The desktop connected to a loopback read-only HTTP viewer backed by
  a Manager and four simulated devices. The viewer reported one active
  lease, withheld protected history and rejected writes with HTTP 403.
- AC3. Chromium reproduced a gateway diagnostic in the telemetry banner on
  a snapshot GET without a proxy code. The banner and both launchers now
  show fixed guidance. Each launch click still sends one POST.
- The Factory workflow selection passed 619 tests locally. The checks in
  the plan passed 150 tests, including the desktop report replay, and
  skipped the paid live run. TypeScript, Vite and 30 frontend checks passed.
- AC4 remains open. These checks cover a Linux desktop with simulated
  devices. They do not establish native Windows or live GPU results.
