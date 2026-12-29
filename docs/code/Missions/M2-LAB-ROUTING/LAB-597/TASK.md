# LAB-597 · Candidate admission and Lab process ownership

[Register](../TASKS.md) · [Acceptance](spec.md) · [Plan](plan.md) · [Evidence](tasks.md)

Lab / Saket / Codex · 2026-12-24 · M2 `d7b89baf2` · [Issue #597](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/597)

## LAB-IF-597 r1

The Scheduler calls `LabManager.compose(..., origin=dict(campaign_id=..., wave_id=..., combo_id=...))`
once per candidate. It passes the returned `idempotency_key` to `send`.
The Manager derives runtime from the selected arm and seals it alongside
the origin and key. Hash the UTF-8 concatenation of wave ID, combo ID, Git
head tree and canonical runtime JSON with SHA-256. Keep the first 32 hex
digits. The package digest binds the campaign and the rest of the payload.
Legacy non-wave calls and Spark operator grants retain their existing identities.

Native source has one candidate and implicit host stock. A compiled CUDA
comparison has two ordered launches, separate executable pins and matching
`compare.base` and `compare.candidate`. The existing Stage 1 verification
contract can select a subset of its pinned arms per correctness check.
An OCI manifest may carry source provenance. Pack staging and the existing
Bluezone report over prior custody references are separate from native builds.

Scheduler fan-out belongs to #582. The wave owner retains the existing
#420 dispatch path. The GUI process-runner migration belongs to #596.
