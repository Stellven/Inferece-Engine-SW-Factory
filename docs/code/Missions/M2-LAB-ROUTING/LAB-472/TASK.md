# LAB-472 · Laptop wave submission

[Register](../TASKS.md) · [Acceptance](spec.md) · [Plan](plan.md) · [Evidence](tasks.md)

Lab · 2026-12-23 · M2 `bed491b35` · [Issue #472](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/472)

## LAB-IF-472 r1

Under the [December 17 scope](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/472#issuecomment-7822568676),
the desktop submits waves to the Linux Factory. The existing Factory owns
the Agent route, GPU leases and report verification. Installation with
`--studio-url` saves a public address for `--print-connect-cmd`. An explicit
print-time override is temporary. Existing installations keep their direct
read-only mailbox command.

The printed launch command selects only the named Factory. The browser
uses its local session. Studio receives no browser cookies or cached browser
credentials, including on reads when a local Lab is configured.
The desktop proxy reads the operator credential only
for a writable remote session with an explicit `--studio-url`. The desktop
gives fixed guidance for HTTP 401, 502, 503 and 504 responses. It never
retries a launch automatically.
