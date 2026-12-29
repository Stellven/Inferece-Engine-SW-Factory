# ACTIVATION-588 · Formal Lab activation and cold decode

PennXue owns the Lab gates for [#588](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/588), based on [#602](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/602). The three phases verify activation, measure cold decode and isolate failures by candidate. Preserve [source custody](../../../../architecture/factory/INTEGRATION.md), isolated builds, executable checks, device pairing, exact parity and independent quality review.

## SCREENING-IF-007@r1

Consume [runtime declarations](../RUNTIME-596/TASK.md) and the [screening contract](../SCREENING-431/TASK.md). Every formal GPU visit with declared markers needs evidence from the candidate and its stock control. A missing marker, a hit on stock or a logging-only source change makes a candidate inactive. Keep measured parity separate. Ranking and replay must both reject inactive candidates.

Use the same server, screen validator and log reader as the [#562 lane probe](../LANE-PROBE/TASK.md). The short probe cannot certify a formal result. #597 owns the Lab build runner and dispatch. The executor consumes the eligibility check in its ranking function. Reports keep inactive measurements visible for diagnostics and exclude them from winner selection. Worker control and campaign queries stay with #582 and #598.

## Cold measurements

The Lab issues one streaming completion for each formal prompt, GPU and repeat. A request supplies both the exact output and its speed. The previous non-streaming request had populated the speculative lookup table before the timed request. Disabling the prompt cache alone left that table intact.

For #588 the independent cold controls supersede the single stock process used by #431. Run a fresh stock round before each round of finalists. Only a non-speculative resident process may retain weights across prompts, with a verified context reset for each one. A speculative arm starts a new process for every prompt. No formal measurement uses a warmup or a fallback request. This change leaves the separate RSI experiment runner and the kernel profiler's workload payload contract in place.

## Candidate failures

The managed Controller serves the optional `factory.lab_manager.lane_probe` while an integration Actor can still revise its checkout. A poll refers to one immutable source and runtime on the active dispatch. Only Lab builds it and leases a GPU. A short comparison needs two complete 32-token windows, matching outputs, and valid activation evidence before it can return a speed ratio. Shutdown retires the session. The formal wave receives its own source bundle and performs independent verification.

A failed source tree produces a `build_failed` row with the compiler diagnostic for every affected arm. A differing formal output gives `parity_failed` and a missing measurement gives `validation_failed`. Keep completed mismatches as negative parity evidence for the scorecard. Charge incomplete work without granting a score. Valid siblings can still win a partially successful Lab dispatch. Scheduler admission and combination stay source-only.

[Acceptance](spec.md) · [Plan](plan.md) · [Verification](tasks.md)
