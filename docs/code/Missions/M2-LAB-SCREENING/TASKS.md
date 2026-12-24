# M2 Bluezone Lab screening

This program implements the screening funnel in [issue #226](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/226) on M2. The existing Factory-to-Lab delivery contracts and the [Factory integration architecture](../../../architecture/factory/INTEGRATION.md) govern custody. Issues #231 and #225 supply traits and statistics. Issue #228 governs quality certification.

| Task | Owner | Outcome | Evidence |
| --- | --- | --- | --- |
| [LAB-HISTORY-598](LAB-HISTORY-598/TASK.md) | Lab | [#598](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/598) scope Lab history before Cockpit fetches details. The Cockpit owner forwards selectors. | [Checks](LAB-HISTORY-598/tasks.md) |
| [ACTIVATION-588](ACTIVATION-588/TASK.md) | Lab | [#588](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/588) phases 1–3. Verify activation and cold decode, integrate the lane probe and isolate failures. | [Checks](ACTIVATION-588/tasks.md) |
| [LANE-PROBE](LANE-PROBE/TASK.md) | Bluezone Lab | Compile one integration checkout and return short decode timings to the Actor before delivery (SCREENING-IF-004@r1) | [Checks](LANE-PROBE/tasks.md) |
| [RUNTIME-596](RUNTIME-596/TASK.md) | Lab | [#596](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/596) phases 1–3 on M2 `d7b89baf2`. Validate runtime settings before compilation, bind measurements to hardware and protect leases, processes and Manager state. | [Checks](RUNTIME-596/tasks.md) |
| [SCREENING-431](SCREENING-431/TASK.md) | Bluezone Lab | [#431](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/431) paired CDR sweeps and resident measurements for managed waves (SCREENING-IF-003@r4) | [Checks](SCREENING-431/tasks.md) |
| [RESIDENT-285](RESIDENT-285/TASK.md) | Lab Manager | [#285](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/285) opt-in GB10 resident A/B under the existing GPU job, optional prior #284 screening (RESIDENT-IF-001@r1) | [Checks](RESIDENT-285/tasks.md) |
| [SCREENING-226](SCREENING-226/TASK.md) | Lab Manager | Stage 1 and 2A screening, held-out Stage 2B, verified pack staging, and pinned Scheduler exclusions (`SCREENING-IF-001@r2`) | [Work and verification](SCREENING-226/tasks.md) |
| [SCREENING-284](SCREENING-284/TASK.md) | Lab Manager | [Issue #284](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/284) reuses the Stage 1 checks from SCREENING-226 for a bounded, opt-in llama.cpp decode screen (`SCREENING-IF-002@r1`) | [Work and verification](SCREENING-284/tasks.md) |
| [WAVE-FILTER](WAVE-FILTER/TASK.md) | Factory / Codex | Post-Cartesian ranking, history filtering, and capsule verification repairs requested for `feat/improve-filtering-and-ccs` | [Work and verification](WAVE-FILTER/tasks.md) |

AC-001 covers issue scope 1 and both acceptance criteria. AC-002 covers issue scope 2. AC-003 covers issue scope 3 and the Scheduler consumer for screened-out options. The integrated journey covers the prepared delivery, Manager, Agent, report and Scheduler handoff.

The December 15 mission allocates filtering and prediction to WAVE-FILTER/AC-001 and the capsule audit and repairs to WAVE-FILTER/AC-002. The [wave and verifier interfaces](WAVE-FILTER/TASK.md#4-embedded-cross-module-agreements) are local Factory boundaries. Live Lab measurement remains in SCREENING-226.
